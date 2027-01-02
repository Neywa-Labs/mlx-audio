"""Pure-MLX Tiny-Voca TTS model (4.5M Source-Filter Transformer + dizione frontend)."""

from __future__ import annotations

import math
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_audio.tts.models.base import GenerationResult
from mlx_audio.utils import load_weights as _default_load_weights

from .config import ModelConfig

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS = (PAD, BOS, EOS, SP, UNK)
PUNCTUATION = (",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…")
CONSONANTS = (
    "p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h",
    "m", "n", "ŋ", "l", "ɹ", "j", "w", "tʃ", "dʒ", "ɾ", "ʔ",
)
VOWELS = (
    "ə", "ɐ", "ɚ", "ᵻ", "ɪ", "i", "iː", "ɛ", "æ", "ʌ", "ɑː", "ɔ", "ɔː", "ʊ", "uː", "ɜː",
    "eɪ", "aɪ", "ɔɪ", "oʊ", "aʊ", "iə", "oː",
    "ɑːɹ", "ɔːɹ", "oːɹ", "ɪɹ", "ɛɹ", "ʊɹ", "aɪɚ", "aɪə", "əl", "n̩",
)
PHONES = CONSONANTS + VOWELS
SYMBOLS = SPECIALS + PUNCTUATION + PHONES
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
PHONE_SET = frozenset(PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
VOWEL_SET = frozenset(VOWELS)
VOWEL_IDS = frozenset(SYMBOL_TO_ID[v] for v in VOWELS)

_FALLBACK = {
    "r": ("ɹ",), "ɻ": ("ɹ",), "ʁ": ("ɹ",), "x": ("k",), "ç": ("h",),
    "ɬ": ("l",), "ɫ": ("l",), "ɲ": ("n", "j"), "ts": ("t", "s"), "dz": ("d", "z"),
    "β": ("v",), "ɣ": ("ɡ",), "ʎ": ("l", "j"),
    "a": ("æ",), "aː": ("ɑː",), "ɑ": ("ɑː",), "ɒ": ("ɑː",), "ɑ̃": ("ɑː",),
    "ɔ̃": ("ɔː",), "ɛ̃": ("æ",), "e": ("eɪ",), "eː": ("eɪ",), "o": ("oʊ",),
    "u": ("uː",), "y": ("uː",), "yː": ("uː",), "ø": ("ɜː",), "øː": ("ɜː",),
    "œ": ("ɜː",), "ɜ": ("ɜː",), "ɛː": ("ɛ",), "ɪː": ("ɪ",),
    "əʊ": ("oʊ",), "eə": ("ɛɹ",), "ɪə": ("iə",), "ʊə": ("ʊɹ",),
    "aʊɚ": ("aʊ", "ɚ"), "l̩": ("əl",), "m̩": ("ə", "m"),
}

_SPACE = re.compile("[\\s" + chr(0xFEFF) + "]+")
_SENTENCE_END = re.compile(
    r"""(?:(?<=[.!?…])|(?<=[.!?…]["')\]]))\s+(?=["'(\[]?[A-Z0-9])"""
)
_NOT_AN_END = re.compile(
    r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$",
    re.IGNORECASE | re.ASCII,
)
_CLAUSE_END = re.compile(r"(?<=[,;:—])\s+")
_TEXT_END = re.compile("[\\s" + chr(0xFEFF) + "]+$")
_CLOSING = "\"'”’)]»"


def _canonical(phone: str) -> Optional[Tuple[str, ...]]:
    if phone in PHONE_SET:
        return (phone,)
    if phone in _FALLBACK:
        return _FALLBACK[phone]
    stripped = "".join(
        c for c in unicodedata.normalize("NFD", phone) if not unicodedata.combining(c)
    )
    for cand in (stripped, stripped.replace("ː", ""), stripped + "ː"):
        if cand != phone and cand in PHONE_SET:
            return (cand,)
        if cand != phone and cand in _FALLBACK:
            return _FALLBACK[cand]
    return None


def _tokenize_pieces(pieces) -> Tuple[List[int], List[int]]:
    symbols: List[str] = [BOS]
    stress: List[int] = [0]
    for is_punct, value in pieces:
        if is_punct:
            if symbols[-1] != value and value in SYMBOL_TO_ID:
                symbols.append(value)
                stress.append(0)
            continue
        for word in value:
            if symbols[-1] in PHONE_SET or symbols[-1] == UNK:
                symbols.append(SP)
                stress.append(0)
            for phone, level in word:
                mapped = _canonical(phone) or (UNK,)
                carrier = next(
                    (i for i, item in enumerate(mapped) if item in VOWEL_SET), 0
                )
                for idx, item in enumerate(mapped):
                    symbols.append(item)
                    stress.append(int(level) if idx == carrier else 0)
    symbols.append(EOS)
    stress.append(0)
    if not any(s in PHONE_SET or s == UNK for s in symbols):
        return [], []
    return [SYMBOL_TO_ID[s] for s in symbols], stress


def _split_sentences(text: str) -> List[str]:
    body = _TEXT_END.sub("", text)
    if body:
        last = _SPACE.split(body)[-1]
        if any(c.isalnum() for c in last):
            marked = last.rstrip(_CLOSING)[-1:] in tuple(".!?…,;:")
        else:
            marked = any(c in ".!?…" for c in last) or last in (",", ";", ":")
        if not marked:
            text = body + "."

    parts: List[str] = []
    current = ""
    for piece in _SENTENCE_END.split(_SPACE.sub(" ", text).strip()):
        current = f"{current} {piece}" if current else piece
        if not _NOT_AN_END.search(current):
            parts.append(current)
            current = ""
    if current:
        parts.append(current)
    return [p for p in parts if any(c.isalnum() for c in p)]


def _shorter(text: str) -> List[str]:
    pieces = _CLAUSE_END.split(text)
    if len(pieces) > 1:
        return pieces
    words = text.split(" ")
    if len(words) < 2:
        return []
    half = (len(words) + 1) // 2
    return [" ".join(words[:half]), " ".join(words[half:])]


def _hann_window(n: int) -> mx.array:
    idx = mx.arange(n, dtype=mx.float32)
    return 0.5 - 0.5 * mx.cos(2.0 * math.pi * idx / float(n))


def _pulse_train_np(
    f0_np: np.ndarray, sample_rate: int, hop: int, limit: float = 0.47
) -> np.ndarray:
    """Float64 band-limited pulse train matching PyTorch `pulse_train` bit-closely."""
    frames = f0_np.shape[1]
    knots = np.log(np.maximum(f0_np.astype(np.float64), 1.0))
    knots = np.concatenate([knots, knots[:, -1:]], axis=1)
    pos = np.arange(frames * hop, dtype=np.float64) / float(hop)
    low = np.floor(pos).astype(np.int64)
    w = pos - low
    freq = np.exp(knots[:, low] * (1.0 - w) + knots[:, low + 1] * w)
    theta = np.mod(2.0 * math.pi * np.cumsum(freq / float(sample_rate), axis=1), 2.0 * math.pi)
    harmonics = np.maximum(limit * float(sample_rate) / freq, 1.0)
    whole = np.floor(harmonics)
    denom = 2.0 * np.sin(theta / 2.0)
    tiny = np.abs(denom) < 1e-7
    safe_denom = np.where(tiny, 1.0, denom)
    core = np.where(tiny, whole, np.sin((whole + 0.5) * theta) / safe_denom - 0.5)
    wave = core + (harmonics - whole) * np.cos((whole + 1.0) * theta)
    return (wave * np.sqrt(2.0 / harmonics)).astype(np.float32)


def _stft_filter_mlx(
    source: mx.array, response: mx.array, fft: int, hop: int, window: mx.array
) -> mx.array:
    """Centered constant-padded STFT -> spectral filter -> COLA iSTFT (fft == 4*hop)."""
    bsz, src_len = source.shape
    half_fft = fft // 2
    padded = mx.pad(source, [(0, 0), (half_fft, half_fft)])
    n_frames = 1 + (padded.shape[1] - fft) // hop

    # Gather frames [B, n_frames, fft]
    offsets = mx.arange(n_frames, dtype=mx.int32)[:, None] * hop + mx.arange(
        fft, dtype=mx.int32
    )[None, :]
    frames = padded[:, offsets] * window[None, None, :]
    spec = mx.fft.rfft(frames, n=fft, axis=-1)
    y_frames = mx.fft.irfft(spec * response, n=fft, axis=-1) * window[None, None, :]

    # Exact COLA overlap-add for 4x overlap (fft == 4 * hop), matching torch.istft(center=True).
    # Padded output has total_hops = n_frames + 3 hops; quarter q of frame f lands at hop f + q.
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

    # Exact window-squared normalization envelope (matches torch.istft even at edge samples)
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

    out = ola / mx.maximum(denom, 1e-8)
    return out[:, half_fft : half_fft + src_len]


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
        self, hidden: mx.array, f0: mx.array, noise: Optional[mx.array] = None
    ) -> mx.array:
        c = self.cfg
        bsz, frames, _ = hidden.shape
        samples = frames * c.hop
        last = frames - 1

        h = self.harmonic(hidden.astype(mx.float32))
        split = c.cep_causal + c.cep_anti
        sub_h = mx.minimum(mx.arange(self.harmonic_steps * frames + 3, dtype=mx.int32), self.harmonic_steps * frames - 1)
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

        n = self.noise(hidden.astype(mx.float32))
        sub_n = mx.minimum(mx.arange(self.noise_steps * frames + 3, dtype=mx.int32), self.noise_steps * frames - 1)
        n_shape = n[:, sub_n // self.noise_steps, : c.noise_cep] * self._noise_lifter
        n_gains = n[:, :, c.noise_cep :].reshape(bsz, frames * self.noise_steps)[:, sub_n]
        n_shape = mx.concatenate([n_shape[..., :1] + n_gains[..., None], n_shape[..., 1:]], axis=-1)
        noise_resp = _cepstrum_response(n_shape, None, c.noise_fft)

        mx.eval(f0)
        pulses = mx.array(
            _pulse_train_np(np.asarray(f0, dtype=np.float32), c.sample_rate, c.hop, c.harmonic_limit)
        )
        if noise is None:
            noise = mx.random.normal((bsz, samples), dtype=mx.float32)

        harm_wav = self._shape(pulses, harmonic_resp, c.synth_fft, c.synth_hop, self._synth_window)
        noise_wav = self._shape(noise, noise_resp, c.noise_fft, c.noise_hop, self._noise_window)
        return harm_wav + noise_wav


def load_runtime_weights(model_path: Path) -> Dict[str, mx.array]:
    """Load Tiny-Voca weights from `.safetensors` or upstream `tiny-voca.pt`."""
    model_path = Path(model_path)
    st_files = [p for p in model_path.glob("*.safetensors") if not p.name.startswith("._")]
    if st_files:
        return _default_load_weights(model_path)
    pt_files = [p for p in sorted(model_path.glob("*.pt")) if not p.name.startswith("._")]
    if not pt_files:
        raise FileNotFoundError(f"No .safetensors or .pt checkpoint found in {model_path}")
    import torch

    ckpt = torch.load(str(pt_files[0]), map_location="cpu", weights_only=True)
    sd = ckpt["model"] if "model" in ckpt else ckpt
    return {k: mx.array(v.detach().cpu().numpy()) for k, v in sd.items()}


class Model(nn.Module):
    """Pure-MLX Tiny-Voca TTS model (4.5M params, 24 kHz English, F2/M2)."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        c = config
        self.tokens = nn.Embedding(c.vocab_size, c.channels)
        self.stress = nn.Embedding(3, c.channels)
        self.voices = nn.Embedding(len(c.speakers), c.channels)
        self.encoder = Stack(c, c.encoder_layers)
        self.duration = Predictor(c, 2)
        self.frame_voices = nn.Embedding(len(c.speakers), c.channels)
        self.frame_position = nn.Linear(3, c.channels, bias=True)
        self.prosody_stack = Stack(c, c.prosody_layers)
        self.prosody_head = nn.Linear(c.channels, 3, bias=True)
        self.prosody_projection = nn.Linear(3, c.channels, bias=True)
        self.acoustic_stack = Stack(c, c.acoustic_layers)
        self.vocoder = SourceFilter(c)

        self._phonemizer = None

    @property
    def sample_rate(self) -> int:
        return int(self.config.sample_rate)

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {}
        for k, v in weights.items():
            # Transpose PyTorch Conv1d [O, I, K] -> MLX [O, K, I]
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
        phon_dir = Path(model_path) / "phonemizer"
        if phon_dir.is_dir():
            from dizione.engine import Phonemizer

            model._phonemizer = Phonemizer(str(phon_dir))
        return model

    def list_voices(self) -> List[str]:
        return list(self.config.speakers)

    def phonemize(self, text: str) -> Tuple[List[int], List[int]]:
        if self._phonemizer is None:
            import dizione

            pieces = dizione.pieces(text)
        else:
            pieces = self._phonemizer.pieces(text)
        return _tokenize_pieces(pieces)

    def synthesize_ids(
        self,
        token_ids: List[int],
        stress_ids: List[int],
        speaker_idx: int = 0,
        *,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        pitch_range: float = 1.0,
        voiced_vowels: bool = True,
        seed: int = 0,
        noise_override: Optional[mx.array] = None,
    ) -> mx.array:
        c = self.config
        toks = mx.array([token_ids], dtype=mx.int32)
        st = mx.array([stress_ids], dtype=mx.int32)
        spk = mx.array([speaker_idx], dtype=mx.int32)

        x = self.tokens(toks) + self.stress(st) + self.voices(spk)[:, None, :]
        hidden = self.encoder(x)
        dur_out = self.duration(hidden).astype(mx.float32)
        mx.eval(dur_out)

        dur_np = np.asarray(dur_out[0], dtype=np.float32)
        frames_pred = np.maximum(
            np.round(np.expm1(np.clip(dur_np[:, 0], 0.0, math.log1p(400.0))) / float(speed)),
            1.0,
        ).astype(np.int64)
        present = np.array(
            [(tid in PHONE_IDS) or (dur_np[i, 1] > 0.0) for i, tid in enumerate(token_ids)],
            dtype=bool,
        )
        durs = np.where(present, frames_pred, 0)
        total_frames = int(durs.sum())
        if total_frames < 1:
            return mx.zeros((0,), dtype=mx.float32)

        owner_np = np.repeat(np.arange(len(durs), dtype=np.int32), durs)
        starts_np = np.cumsum(durs) - durs
        owned_np = np.maximum(durs[owner_np], 1).astype(np.float32)
        offset_np = (np.arange(total_frames, dtype=np.float32) - starts_np[owner_np].astype(np.float32))
        rel = (offset_np + 0.5) / owned_np
        pos_feats = np.stack([rel, 1.0 - rel, np.log1p(owned_np) / 4.0], axis=-1)[None, :, :].astype(np.float32)

        owner_mx = mx.array(owner_np, dtype=mx.int32)
        frames = (
            hidden[:, owner_mx, :]
            + self.frame_position(mx.array(pos_feats))
            + self.frame_voices(spk)[:, None, :]
        )
        prosody_hidden = self.prosody_stack(frames)
        prosody = self.prosody_head(prosody_hidden)

        if voiced_vowels:
            is_vowel = mx.array(
                [token_ids[int(o)] in VOWEL_IDS for o in owner_np], dtype=mx.bool_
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
                mx.clip(prosody[..., 0], -2.0, 1.5),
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
        wave = self.vocoder(acoustic, f0, noise=noise)[0]
        mx.eval(wave)
        return wave

    def generate(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.0,
        lang_code: str = "en",
        pitch_shift: float = 0.0,
        pitch_range: float = 1.0,
        seed: int = 0,
        verbose: bool = False,
        **kwargs: Any,
    ) -> Generator[GenerationResult, None, None]:
        t0 = time.perf_counter()
        v_name = (voice or self.config.speakers[0]).strip()
        spk_idx = (
            self.config.speakers.index(v_name)
            if v_name in self.config.speakers
            else 0
        )

        limit = self.config.max_tokens - 12
        waves: List[np.ndarray] = []
        total_tokens = 0

        def _read(piece: str) -> None:
            nonlocal total_tokens
            ids, st = self.phonemize(piece)
            if not ids:
                return
            if len(ids) <= limit:
                w = self.synthesize_ids(
                    ids,
                    st,
                    spk_idx,
                    speed=float(speed),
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
                _read(part)

        for sent in _split_sentences(text):
            _read(sent)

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
