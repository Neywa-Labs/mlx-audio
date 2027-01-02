"""Pure-MLX Mili-TTS model (4.5M bilingual ZH+EN Source-Filter Transformer)."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_audio.tts.models.base import GenerationResult

from .config import ModelConfig

PHASE_STEPS = 1 << 24
CALIBRATED_DEFAULT_SPEEDS = {"zh": 0.98, "en": 0.92, "cs": 0.95}
_HANZI_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_MIXED_SEG_RE = re.compile(
    r"[A-Za-z]+(?:['-][A-Za-z]+)*(?:\s+[A-Za-z]+(?:['-][A-Za-z]+)*)*|[^A-Za-z]+"
)
_SPACE_RE = re.compile(r"[\t\n\x0b\x0c\r \xa0\u3000]+")
_ENDS = "。！？!?…"
_OPENING = "「『（(【〈《“‘"
_CLOSING = "」』）)】〉》\"'”’"
_CLAUSE_END = re.compile(r"(?<=[、，,；;：:—])")
_EN_VOWEL_SET = frozenset(
    {
        "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER",
        "EY", "IH", "IY", "OW", "OY", "UH", "UW",
    }
)


def _detect_language(text: str) -> str:
    has_zh = bool(_HANZI_RE.search(text))
    has_en = bool(_LATIN_RE.search(text))
    if has_zh and has_en:
        return "cs"
    if has_en:
        return "en"
    return "zh"


def _split_sentences(text: str) -> List[str]:
    body = text.rstrip()
    if body and body.rstrip(_CLOSING)[-1:] not in tuple(_ENDS + "、，,."):
        end_mark = "." if _detect_language(body) == "en" else "。"
        text = body + end_mark

    parts: List[str] = []
    for line in re.split(r"[\r\n]+", text):
        chars = list(_SPACE_RE.sub(" ", line).strip(" "))
        current, depth, ended = "", 0, False
        for char in chars:
            if ended and (char in _CLOSING or char in _ENDS or char == "."):
                parts[-1] += char
                continue
            ended = False
            current += char
            if char in _OPENING:
                depth += 1
            elif char in _CLOSING and depth:
                depth -= 1
            elif char in _ENDS and not depth:
                parts.append(current)
                current, ended = "", True
        if current.strip(" "):
            parts.append(current)

    merged: List[str] = []
    for part in parts:
        if merged and not any(ch.isalnum() for ch in part):
            merged[-1] += part
        else:
            merged.append(part)
    return [p.strip(" ") for p in merged if any(ch.isalnum() for ch in p)]


def _shorter(text: str) -> List[str]:
    pieces = [p for p in _CLAUSE_END.split(text) if p]
    if len(pieces) > 1:
        return pieces
    if len(text) < 2:
        return []
    half = (len(text) + 1) // 2
    return [text[:half], text[half:]]


def _hann_window(n: int) -> mx.array:
    idx = mx.arange(n, dtype=mx.float32)
    return 0.5 - 0.5 * mx.cos(2.0 * math.pi * idx / float(n))


def _pulse_train_np(
    f0_np: np.ndarray, sample_rate: int, hop: int, limit: float = 0.47
) -> np.ndarray:
    """Matches Mili-TTS `pulse_train` with 2^24 phase-step wrapping."""
    knots = np.log(np.maximum(f0_np.astype(np.float32), 1.0))
    knots = np.concatenate([knots, knots[:, -1:]], axis=1)
    ramp = np.arange(hop, dtype=np.float32) / float(hop)
    freq = np.exp(knots[:, :-1, None] * (1.0 - ramp) + knots[:, 1:, None] * ramp)
    within = np.cumsum(freq / float(sample_rate), axis=2, dtype=np.float32)
    frame_cycles = within[:, :, -1]
    steps = np.round((frame_cycles - np.floor(frame_cycles)) * PHASE_STEPS).astype(np.int64)
    start = ((np.cumsum(steps, axis=1) - steps) % PHASE_STEPS).astype(np.float32) / PHASE_STEPS
    cycles = (within + start[:, :, None]).reshape(f0_np.shape[0], -1)
    theta = 2.0 * math.pi * (cycles - np.floor(cycles))
    freq_flat = freq.reshape(f0_np.shape[0], -1)
    harmonics = np.maximum(limit * float(sample_rate) / freq_flat, 1.0)
    whole = np.floor(harmonics)
    denom = 2.0 * np.sin(theta / 2.0)
    tiny = np.abs(denom) < 1e-6
    safe_denom = np.where(tiny, 1.0, denom)
    core = np.where(tiny, whole, np.sin((whole + 0.5) * theta) / safe_denom - 0.5)
    wave = core + (harmonics - whole) * np.cos((whole + 1.0) * theta)
    return (wave * np.sqrt(2.0 / harmonics)).astype(np.float32)


def _stft_filter_mlx(
    source: mx.array, response: mx.array, fft: int, hop: int, window: mx.array
) -> mx.array:
    bsz, src_len = source.shape
    half_fft = fft // 2
    padded = mx.pad(source, [(0, 0), (half_fft, half_fft)])
    n_frames = 1 + (padded.shape[1] - fft) // hop

    offsets = mx.arange(n_frames, dtype=mx.int32)[:, None] * hop + mx.arange(
        fft, dtype=mx.int32
    )[None, :]
    frames = padded[:, offsets] * window[None, None, :]
    spec = mx.fft.rfft(frames, n=fft, axis=-1)
    y_frames = mx.fft.irfft(spec * response, n=fft, axis=-1) * window[None, None, :]

    q_y = y_frames.reshape(bsz, n_frames, 4, hop)
    z3 = mx.zeros((bsz, 3, 4, hop), dtype=mx.float32)
    pad_y = mx.concatenate([z3, q_y, z3], axis=1)
    total_hops = n_frames + 3
    ola = (
        pad_y[:, 3 : 3 + total_hops, 0, :]
        + pad_y[:, 2 : 2 + total_hops, 1, :]
        + pad_y[:, 1 : 1 + total_hops, 2, :]
        + pad_y[:, 0 : total_hops, 3, :]
    ).reshape(bsz, total_hops * hop)

    w2 = (window * window).reshape(1, 1, 4, hop)
    w2_frames = mx.broadcast_to(w2, (1, n_frames, 4, hop))
    zw3 = mx.zeros((1, 3, 4, hop), dtype=mx.float32)
    pad_w2 = mx.concatenate([zw3, w2_frames, zw3], axis=1)
    denom = (
        pad_w2[:, 3 : 3 + total_hops, 0, :]
        + pad_w2[:, 2 : 2 + total_hops, 1, :]
        + pad_w2[:, 1 : 1 + total_hops, 2, :]
        + pad_w2[:, 0 : total_hops, 3, :]
    ).reshape(1, total_hops * hop)
    return (ola / mx.maximum(denom, 1e-8))[:, half_fft : half_fft + src_len]


def _cepstrum_response(
    causal: mx.array, anticausal: Optional[mx.array], fft: int
) -> mx.array:
    bsz, n_frames, n_c = causal.shape
    if anticausal is not None:
        n_a = anticausal.shape[-1]
        mid_zeros = mx.zeros((bsz, n_frames, fft - n_c - n_a), dtype=mx.float32)
        buf = mx.concatenate([causal, mid_zeros, anticausal[..., ::-1]], axis=-1)
    else:
        tail_zeros = mx.zeros((bsz, n_frames, fft - n_c), dtype=mx.float32)
        buf = mx.concatenate([causal, tail_zeros], axis=-1)
    spec = mx.fft.rfft(buf, n=fft, axis=-1)
    mag = mx.exp(mx.clip(mx.real(spec), -14.0, 6.0))
    phase = mx.imag(spec)
    return mag * mx.cos(phase) + 1j * (mag * mx.sin(phase))


def _phase_field_mlx(
    white: mx.array, depth: float, cfg: ModelConfig
) -> mx.array:
    width = 2 * cfg.phase_noise_smooth + 1
    k_idx = np.arange(width + 2, dtype=np.float64)
    hann = (0.5 - 0.5 * np.cos(2.0 * math.pi * k_idx / float(width + 2)))[1:-1]
    kernel = (hann / np.linalg.norm(hann)).tolist()
    steps = white.shape[1] - (width - 1)
    smoothed = mx.zeros((white.shape[0], steps, white.shape[2]), dtype=mx.float32)
    for j, w in enumerate(kernel):
        smoothed = smoothed + float(w) * white[:, j : j + steps, :]
    hz = mx.arange(white.shape[-1], dtype=mx.float32) * (
        float(cfg.sample_rate) / float(cfg.synth_fft)
    )
    ramp = mx.clip(
        (hz - cfg.phase_noise_start)
        / max(cfg.phase_noise_full - cfg.phase_noise_start, 1e-6),
        0.0,
        1.0,
    )
    return smoothed * float(depth) * ramp


def _edge_fade_np(
    wave: np.ndarray, lead_frames: int, trail_frames: int, total_frames: int, hop: int
) -> np.ndarray:
    samples = len(wave)
    pos = np.arange(samples, dtype=np.float32)
    q_lead = float(lead_frames) * hop / 4.0
    q_trail = float(trail_frames) * hop / 4.0
    end = float(total_frames) * hop
    up = (
        np.clip((pos - q_lead) / max(q_lead, 1.0), 0.0, 1.0)
        if q_lead > 0
        else np.ones_like(pos)
    )
    down = (
        np.clip((end - q_trail - pos) / max(q_trail, 1.0), 0.0, 1.0)
        if q_trail > 0
        else np.clip(end - pos, 0.0, 1.0)
    )
    gain = (0.5 - 0.5 * np.cos(math.pi * up)) * (0.5 - 0.5 * np.cos(math.pi * down))
    return (wave * gain).astype(np.float32)


class Attention(nn.Module):
    def __init__(self, channels: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = channels // heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = nn.Linear(channels, 3 * channels, bias=True)
        self.out = nn.Linear(channels, channels, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        b, t, c = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, dims=self.head_dim, traditional=True, base=10000.0, scale=1.0, offset=0)
        k = mx.fast.rope(k, dims=self.head_dim, traditional=True, base=10000.0, scale=1.0, offset=0)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.out(y.transpose(0, 2, 1, 3).reshape(b, t, c))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.channels, eps=1e-5)
        self.attention = Attention(cfg.channels, cfg.heads)
        self.norm2 = nn.LayerNorm(cfg.channels, eps=1e-5)
        self.depthwise = nn.Conv1d(
            cfg.channels,
            cfg.channels,
            kernel_size=cfg.kernel,
            padding=cfg.kernel // 2,
            groups=cfg.channels,
            bias=True,
        )
        self.expand = nn.Linear(cfg.channels, cfg.feedforward, bias=True)
        self.project = nn.Linear(cfg.feedforward, cfg.channels, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attention(self.norm1(x))
        y = self.depthwise(self.norm2(x))
        return x + self.project(nn.gelu(self.expand(y)))


class Stack(nn.Module):
    def __init__(self, cfg: ModelConfig, layers: int):
        super().__init__()
        self.blocks = [Block(cfg) for _ in range(layers)]
        self.norm = nn.LayerNorm(cfg.channels, eps=1e-5)

    def __call__(self, x: mx.array) -> mx.array:
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


class Predictor(nn.Module):
    def __init__(self, cfg: ModelConfig, outputs: int):
        super().__init__()
        p = cfg.predictor_channels
        self.conv1 = nn.Conv1d(cfg.channels, p, kernel_size=3, padding=1, bias=True)
        self.conv2 = nn.Conv1d(p, p, kernel_size=3, padding=1, bias=True)
        self.norm1 = nn.LayerNorm(p, eps=1e-5)
        self.norm2 = nn.LayerNorm(p, eps=1e-5)
        self.out = nn.Linear(p, outputs, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.norm1(nn.gelu(self.conv1(x)))
        x = self.norm2(nn.gelu(self.conv2(x)))
        return self.out(x)


class SourceFilter(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.harmonic_steps = cfg.hop // cfg.synth_hop
        self.noise_steps = cfg.hop // cfg.noise_hop
        self.harmonic = nn.Linear(
            cfg.channels, cfg.cep_causal + cfg.cep_anti + self.harmonic_steps, bias=True
        )
        self.noise = nn.Linear(cfg.channels, cfg.noise_cep + self.noise_steps, bias=True)

        def _lifter(size: int, first: int) -> mx.array:
            arr = 1.0 / (1.0 + np.arange(first, first + size, dtype=np.float32) / 4.0)
            if first == 0:
                arr[0] = 2.0
            return mx.array(arr)

        self._causal_lifter = _lifter(cfg.cep_causal, 0)
        self._anti_lifter = _lifter(cfg.cep_anti, 1)
        self._noise_lifter = _lifter(cfg.noise_cep, 0)
        self._synth_window = _hann_window(cfg.synth_fft)
        self._noise_window = _hann_window(cfg.noise_fft)

    def _shape(
        self, source: mx.array, response: mx.array, fft: int, hop: int, window: mx.array
    ) -> mx.array:
        padded = mx.pad(source, [(0, 0), (0, fft // 2)])
        return _stft_filter_mlx(padded, response, fft, hop, window)[:, : source.shape[-1]]

    def __call__(
        self,
        hidden: mx.array,
        f0: mx.array,
        noise: Optional[mx.array] = None,
        harmonic_phase: Optional[mx.array] = None,
    ) -> mx.array:
        c = self.cfg
        bsz, frames, _ = hidden.shape
        samples = frames * c.hop
        last = frames - 1

        h = self.harmonic(hidden.astype(mx.float32))
        split = c.cep_causal + c.cep_anti
        sub_h = mx.minimum(
            mx.arange(self.harmonic_steps * frames + 3, dtype=mx.int32),
            self.harmonic_steps * frames - 1,
        )
        here = sub_h // self.harmonic_steps
        nxt = mx.minimum((sub_h + 1) // self.harmonic_steps, last)
        causal = (
            0.5 * (h[:, here, : c.cep_causal] + h[:, nxt, : c.cep_causal])
            * self._causal_lifter
        )
        anti = (
            0.5 * (h[:, here, c.cep_causal : split] + h[:, nxt, c.cep_causal : split])
            * self._anti_lifter
        )
        h_gains = h[:, :, split:].reshape(bsz, frames * self.harmonic_steps)[:, sub_h]
        causal = mx.concatenate([causal[..., :1] + h_gains[..., None], causal[..., 1:]], axis=-1)
        harmonic_resp = _cepstrum_response(causal, anti, c.synth_fft)
        if harmonic_phase is not None:
            rot = mx.cos(harmonic_phase) + 1j * mx.sin(harmonic_phase)
            harmonic_resp = harmonic_resp * rot

        n = self.noise(hidden.astype(mx.float32))
        sub_n = mx.minimum(
            mx.arange(self.noise_steps * frames + 3, dtype=mx.int32),
            self.noise_steps * frames - 1,
        )
        n_shape = n[:, sub_n // self.noise_steps, : c.noise_cep] * self._noise_lifter
        n_gains = n[:, :, c.noise_cep :].reshape(bsz, frames * self.noise_steps)[:, sub_n]
        n_shape = mx.concatenate([n_shape[..., :1] + n_gains[..., None], n_shape[..., 1:]], axis=-1)
        noise_resp = _cepstrum_response(n_shape, None, c.noise_fft)

        mx.eval(f0)
        pulses = mx.array(
            _pulse_train_np(
                np.asarray(f0, dtype=np.float32), c.sample_rate, c.hop, c.harmonic_limit
            )
        )
        if noise is None:
            noise = mx.random.normal((bsz, samples), dtype=mx.float32)

        harm_wav = self._shape(pulses, harmonic_resp, c.synth_fft, c.synth_hop, self._synth_window)
        noise_wav = self._shape(noise, noise_resp, c.noise_fft, c.noise_hop, self._noise_window)
        return harm_wav + noise_wav


class MiliFrontend:
    """Bilingual ZH+EN frontend routing through `zh-frontend` and `en-frontend` binaries."""

    def __init__(
        self,
        symbol_to_id: Dict[str, int],
        zh_bin: Optional[Path] = None,
        en_bin: Optional[Path] = None,
        yomi_gguf: Optional[Path] = None,
    ):
        self.symbol_to_id = symbol_to_id
        self.zh_bin = zh_bin
        self.en_bin = en_bin
        self.yomi_gguf = yomi_gguf

    def _run_zh(self, text: str) -> Tuple[List[str], List[int]]:
        if self.zh_bin is None or not self.zh_bin.is_file():
            raise FileNotFoundError(
                "Mili-TTS requires `zh-frontend` binary (set MILI_ZH_FRONTEND_BIN or install on PATH)."
            )
        cmd = [str(self.zh_bin)]
        use_yomi = self.yomi_gguf is not None and self.yomi_gguf.is_file()
        if use_yomi:
            cmd.extend(["--yomi-gguf", str(self.yomi_gguf)])
        cmd.append("--batch-jsonl")
        payload = json.dumps({"text": text}, ensure_ascii=False) + "\n"
        proc = subprocess.run(
            cmd, input=payload, capture_output=True, text=True, encoding="utf-8"
        )
        if proc.returncode != 0 and use_yomi and "neural-yomi" in (proc.stderr or ""):
            self.yomi_gguf = None
            proc = subprocess.run(
                [str(self.zh_bin), "--batch-jsonl"],
                input=payload,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
        elif proc.returncode != 0:
            raise subprocess.CalledProcessError(
                proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr
            )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return [], []
        obj = json.loads(lines[0])
        return list(obj["symbols"]), [int(t) for t in obj["tones"]]

    def _run_en(self, text: str) -> Tuple[List[str], List[int]]:
        if self.en_bin is None or not self.en_bin.is_file():
            raise FileNotFoundError(
                "Mili-TTS English requires `en-frontend` binary (set MILI_EN_FRONTEND_BIN or install on PATH)."
            )
        payload = json.dumps({"id": "0", "text": text}, ensure_ascii=False) + "\n"
        proc = subprocess.run(
            [str(self.en_bin), "--batch-jsonl"],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return [], []
        obj = json.loads(lines[0])
        syms = list(obj["symbols"])
        # Offset EN vowel stress (1..3 -> 6..8) for zh-en-l1-1 unified pitch table
        stress = [
            int(s) + 5 if (sym in _EN_VOWEL_SET and int(s) > 0) else 0
            for sym, s in zip(syms, obj["stress"])
        ]
        return syms, stress

    def encode(self, text: str) -> Tuple[List[int], List[int]]:
        lang = _detect_language(text)
        if lang == "en" and self.en_bin is not None and self.en_bin.is_file():
            syms, pitch = self._run_en(text)
        elif lang == "zh" or self.en_bin is None or not self.en_bin.is_file():
            syms, pitch = self._run_zh(text)
        else:
            # Bilingual code-switching: route English spans via en-frontend and ZH spans via zh-frontend
            syms = ["<bos>"]
            pitch = [0]
            for seg in _MIXED_SEG_RE.findall(text):
                if not seg.strip():
                    continue
                if _LATIN_RE.search(seg) and not _HANZI_RE.search(seg):
                    s_sub, p_sub = self._run_en(seg)
                else:
                    s_sub, p_sub = self._run_zh(seg)
                if len(s_sub) >= 2 and s_sub[0] == "<bos>" and s_sub[-1] == "<eos>":
                    s_sub = s_sub[1:-1]
                    p_sub = p_sub[1:-1]
                if syms[-1] not in ("<bos>", "#1", "#2", ",", ".", "?", "!", "—", "…") and s_sub and s_sub[0] not in ("#1", "#2", ",", ".", "?", "!", "—", "…"):
                    syms.append("#1")
                    pitch.append(0)
                syms.extend(s_sub)
                pitch.extend(p_sub)
            syms.append("<eos>")
            pitch.append(0)

        ids: List[int] = []
        tones: List[int] = []
        for s, p in zip(syms, pitch):
            tid = self.symbol_to_id.get(s)
            if tid is not None:
                ids.append(tid)
                tones.append(p)
        if len(ids) <= 2:
            return [], []
        return ids, tones


class Model(nn.Module):
    """Pure-MLX Mili-TTS model (4.5M params, 24 kHz bilingual ZH+EN)."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        c = config
        self.tokens = nn.Embedding(len(c.symbols), c.channels)
        self.stress = nn.Embedding(c.pitch_values, c.channels)
        self.voices = nn.Embedding(len(c.voices), c.channels)
        self.encoder = Stack(c, c.encoder_layers)
        self.duration = Predictor(c, 2)
        self.frame_voices = nn.Embedding(len(c.voices), c.channels)
        self.frame_position = nn.Linear(3, c.channels, bias=True)
        self.prosody_stack = Stack(c, c.prosody_layers)
        self.prosody_head = nn.Linear(c.channels, 3, bias=True)
        self.prosody_projection = nn.Linear(3, c.channels, bias=True)
        self.acoustic_stack = Stack(c, c.acoustic_layers)
        self.vocoder = SourceFilter(c)

        self.symbol_to_id = {s: i for i, s in enumerate(c.symbols)}
        not_phone_set = frozenset(c.not_phones)
        self.phone_ids = frozenset(
            i for i, s in enumerate(c.symbols) if s not in not_phone_set
        )
        self.vowel_ids = frozenset(
            self.symbol_to_id[v] for v in c.vowels if v in self.symbol_to_id
        )
        self.edge_ids = frozenset(
            self.symbol_to_id[s] for s in ("<bos>", "<eos>") if s in self.symbol_to_id
        )
        self.frontend: Optional[MiliFrontend] = None

    @property
    def sample_rate(self) -> int:
        return int(self.config.sample_rate)

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {}
        for k, v in weights.items():
            if v.ndim == 3 and k.endswith(".weight"):
                if k.endswith(".depthwise.weight") and v.shape[2] == self.config.kernel and v.shape[1] != self.config.kernel:
                    v = v.transpose(0, 2, 1)
                elif k.endswith(("conv1.weight", "conv2.weight")) and v.shape[2] == 3 and v.shape[1] != 3:
                    v = v.transpose(0, 2, 1)
            out[k] = v
        return out

    @classmethod
    def post_load_hook(
        cls, model: "Model", model_path: Path, lazy: bool = False
    ) -> "Model":
        model_path = Path(model_path)

        def _find_bin(env_key: str, exe: str) -> Optional[Path]:
            env_v = os.environ.get(env_key)
            if env_v and Path(env_v).is_file():
                return Path(env_v)
            for cand in (model_path / exe, model_path.parent / exe, model_path.parent.parent / exe):
                if cand.is_file():
                    return cand
            found = shutil.which(exe)
            return Path(found) if found else None

        zh_bin = _find_bin("MILI_ZH_FRONTEND_BIN", "zh-frontend")
        en_bin = _find_bin("MILI_EN_FRONTEND_BIN", "en-frontend")

        yomi_gguf: Optional[Path] = None
        env_yomi = os.environ.get("MILI_YOMI_GGUF")
        if env_yomi and Path(env_yomi).is_file():
            yomi_gguf = Path(env_yomi)
        else:
            for base in (model_path, model_path.parent, model_path.parent.parent, model_path.parent.parent.parent):
                for name in ("mili-yomi-zh/mili-yomi-zh-q8_0.gguf", "mili-yomi-zh-q8_0.gguf"):
                    cand = base / name
                    if cand.is_file():
                        yomi_gguf = cand
                        break
                if yomi_gguf is not None:
                    break

        model.frontend = MiliFrontend(
            model.symbol_to_id, zh_bin=zh_bin, en_bin=en_bin, yomi_gguf=yomi_gguf
        )
        return model

    def list_voices(self) -> List[str]:
        return list(self.config.voices)

    def synthesize_ids(
        self,
        token_ids: List[int],
        pitch_ids: List[int],
        voice_idx: int = 0,
        *,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        pitch_range: float = 1.0,
        seed: int = 0,
        noise_override: Optional[mx.array] = None,
        phase_white_override: Optional[mx.array] = None,
    ) -> mx.array:
        c = self.config
        toks = mx.array([token_ids], dtype=mx.int32)
        st = mx.array([pitch_ids], dtype=mx.int32)
        v_idx = mx.array([voice_idx], dtype=mx.int32)

        x = self.tokens(toks) + self.stress(st) + self.voices(v_idx)[:, None, :]
        hidden = self.encoder(x)
        dur_out = self.duration(hidden).astype(mx.float32)
        mx.eval(dur_out)

        dur_np = np.asarray(dur_out[0], dtype=np.float32)
        frames_pred = np.maximum(
            np.round(np.expm1(np.clip(dur_np[:, 0], 0.0, math.log1p(400.0))) / float(speed)),
            1.0,
        ).astype(np.int64)
        present = np.array(
            [
                (tid in self.phone_ids) or (tid in self.edge_ids) or (dur_np[i, 1] > 0.0)
                for i, tid in enumerate(token_ids)
            ],
            dtype=bool,
        )
        durs = np.where(present, frames_pred, 0)
        total_frames = int(durs.sum())
        if total_frames < 1:
            return mx.zeros((0,), dtype=mx.float32)

        owner_np = np.repeat(np.arange(len(durs), dtype=np.int32), durs)
        starts_np = np.cumsum(durs) - durs
        owned_np = np.maximum(durs[owner_np], 1).astype(np.float32)
        offset_np = np.arange(total_frames, dtype=np.float32) - starts_np[owner_np].astype(np.float32)
        rel = (offset_np + 0.5) / owned_np
        pos_feats = np.stack([rel, 1.0 - rel, np.log1p(owned_np) / 4.0], axis=-1)[None, :, :].astype(np.float32)

        owner_mx = mx.array(owner_np, dtype=mx.int32)
        frames = (
            hidden[:, owner_mx, :]
            + self.frame_position(mx.array(pos_feats))
            + self.frame_voices(v_idx)[:, None, :]
        )
        prosody_hidden = self.prosody_stack(frames)
        prosody = self.prosody_head(prosody_hidden)

        is_vowel = mx.array(
            [token_ids[int(o)] in self.vowel_ids for o in owner_np], dtype=mx.bool_
        )[None, :]
        v_logit = mx.where(is_vowel, mx.maximum(prosody[..., 1], 2.0), prosody[..., 1])
        prosody = mx.concatenate([prosody[..., :1], v_logit[..., None], prosody[..., 2:]], axis=-1)

        if pitch_range != 1.0:
            voiced = (prosody[..., 1] > 0).astype(mx.float32)
            mean_p = mx.sum(prosody[..., 0] * voiced, axis=1, keepdims=True) / mx.maximum(
                mx.sum(voiced, axis=1, keepdims=True), 1.0
            )
            p_scaled = mean_p + (prosody[..., 0] - mean_p) * float(pitch_range)
            prosody = mx.concatenate([p_scaled[..., None], prosody[..., 1:]], axis=-1)

        hard_cond = mx.stack(
            [
                mx.clip(prosody[..., 0], -2.0, 1.8),
                (prosody[..., 1] > 0).astype(mx.float32),
                mx.clip(prosody[..., 2], -4.5, 3.0),
            ],
            axis=-1,
        )
        acoustic = self.acoustic_stack(prosody_hidden + self.prosody_projection(hard_cond))
        f0 = mx.clip(
            c.pitch_reference_hz * mx.exp((prosody[..., 0] + float(pitch_shift)).astype(mx.float32)),
            c.f0_min,
            c.f0_max,
        )

        if noise_override is None:
            mx.random.seed(int(seed))
            noise = mx.random.normal((1, total_frames * c.hop), dtype=mx.float32)
        else:
            noise = noise_override

        depth = float(c.phase_noise[voice_idx]) if voice_idx < len(c.phase_noise) else 0.0
        harm_phase: Optional[mx.array] = None
        if depth > 0.0:
            steps = c.hop // c.synth_hop
            bins = c.synth_fft // 2 + 1
            if phase_white_override is None:
                mx.random.seed(int(seed) + 104729)
                white = mx.random.normal(
                    (1, steps * total_frames + 3 + 2 * c.phase_noise_smooth, bins),
                    dtype=mx.float32,
                )
            else:
                white = phase_white_override
            harm_phase = _phase_field_mlx(white, depth, c)

        raw = self.vocoder(acoustic, f0, noise=noise, harmonic_phase=harm_phase)[0]
        mx.eval(raw)
        wav_np = np.asarray(raw, dtype=np.float32)

        lead = int(durs[0]) if token_ids[0] in self.edge_ids else 0
        trail = int(durs[-1]) if token_ids[-1] in self.edge_ids else 0
        faded = _edge_fade_np(wav_np, lead, trail, total_frames, c.hop)
        return mx.array(faded, dtype=mx.float32)

    def generate(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: Optional[float] = None,
        lang_code: str = "auto",
        pitch_shift: float = 0.0,
        pitch_range: float = 1.0,
        seed: int = 0,
        verbose: bool = False,
        **kwargs: Any,
    ) -> Generator[GenerationResult, None, None]:
        if self.frontend is None:
            raise RuntimeError("MiliFrontend not initialized; load via mlx_audio.tts.load()")

        t0 = time.perf_counter()
        v_name = (voice or self.config.voices[0]).strip()
        v_idx = self.config.voices.index(v_name) if v_name in self.config.voices else 0

        eff_speed = (
            float(speed)
            if speed is not None
            else CALIBRATED_DEFAULT_SPEEDS.get(
                lang_code if lang_code in CALIBRATED_DEFAULT_SPEEDS else _detect_language(text),
                0.98,
            )
        )

        limit = self.config.max_tokens - 12
        waves: List[np.ndarray] = []
        total_tokens = 0

        def _say(piece: str) -> None:
            nonlocal total_tokens
            ids, tones = self.frontend.encode(piece)
            if not ids:
                return
            if len(ids) <= limit:
                w = self.synthesize_ids(
                    ids,
                    tones,
                    v_idx,
                    speed=eff_speed,
                    pitch_shift=float(pitch_shift),
                    pitch_range=float(pitch_range),
                    seed=int(seed) + len(waves),
                )
                waves.append(np.asarray(w, dtype=np.float32))
                total_tokens += len(ids)
                return
            subs = _shorter(piece)
            if not subs:
                return
            for part in subs:
                _say(part)

        for sent in _split_sentences(text):
            _say(sent)

        wav_np = np.concatenate(waves) if waves else np.empty(0, dtype=np.float32)
        if len(wav_np):
            loudest = float(np.max(np.abs(wav_np)))
            if loudest > 0.99:
                wav_np = wav_np * (0.99 / loudest)

        audio = mx.array(wav_np, dtype=mx.float32)
        elapsed = time.perf_counter() - t0
        n_samples = int(audio.shape[0])
        dur_s = n_samples / float(self.sample_rate)
        rtf = elapsed / max(dur_s, 1e-6)
        mins = int(dur_s // 60)
        secs = dur_s - 60 * mins
        peak_gb = mx.get_peak_memory() / 1e9 if hasattr(mx, "get_peak_memory") else 0.0

        yield GenerationResult(
            audio=audio,
            samples=n_samples,
            sample_rate=self.sample_rate,
            segment_idx=0,
            token_count=total_tokens,
            audio_duration=f"00:{mins:02d}:{secs:06.3f}",
            real_time_factor=rtf,
            prompt={
                "tokens": total_tokens,
                "tokens-per-sec": total_tokens / max(elapsed, 1e-6),
            },
            audio_samples={
                "samples": n_samples,
                "samples-per-sec": n_samples / max(elapsed, 1e-6),
            },
            processing_time_seconds=elapsed,
            peak_memory_usage=peak_gb,
        )
