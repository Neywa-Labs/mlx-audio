"""Pure-MLX Pokka 1.1 TTS model (Prefix-LM + 1-step LSD Flow + Lookahead Vocos + Mimi)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_audio.tts.models.base import GenerationResult

from .config import ArchConfig, ModelConfig
from .flow import FlowNet
from .frontend import PokkaFrontend, detect_language
from .mimi import MimiEncoder
from .transformer import V4Transformer
from .vocos import LookaheadVocos


def _adjust_speed_1d(audio: mx.array, speed: float) -> mx.array:
    """1D linear-interpolation speed adjustment (avoids base.adjust_speed 2D broadcast)."""
    if abs(speed - 1.0) < 1e-6 or audio.shape[0] <= 1:
        return audio
    old_length = int(audio.shape[0])
    new_length = max(1, int(old_length / speed))
    positions = mx.linspace(0, old_length - 1, new_length)
    left = mx.floor(positions).astype(mx.int32)
    right = mx.minimum(left + 1, old_length - 1)
    right_weight = positions - left
    left_weight = 1.0 - right_weight
    return left_weight * audio[left] + right_weight * audio[right]


def _apply_edge_fade(pcm: np.ndarray, fade_samples: int = 120) -> np.ndarray:
    n = len(pcm)
    k = min(fade_samples, n // 4)
    if k <= 1:
        return pcm
    out = pcm.copy()
    idx = np.arange(k, dtype=np.float32)
    ramp = 0.5 - 0.5 * np.cos(math.pi * idx / float(k - 1))
    out[:k] *= ramp
    out[n - k :] *= ramp[::-1]
    return out


def _collapse_long_silence(
    pcm: np.ndarray, max_pause_samples: Optional[int] = 14400
) -> np.ndarray:
    if max_pause_samples is None:
        return pcm
    hop = 240
    thr = 0.005
    max_hops = max(1, max_pause_samples // hop)
    n_frames = len(pcm) // hop
    if n_frames <= max_hops:
        return pcm
    frames = pcm[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    silent = rms <= thr

    head_s = (max_hops // 2) * hop
    tail_s = (max_hops - max_hops // 2) * hop
    cuts: List[Tuple[int, int]] = []
    i = 0
    while i < n_frames:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < n_frames and silent[j]:
            j += 1
        if j - i > max_hops:
            cs = i * hop + head_s
            ce = j * hop - tail_s
            if ce > cs:
                cuts.append((cs, ce))
        i = j
    if not cuts:
        return pcm

    parts: List[np.ndarray] = []
    prev = 0
    for cs, ce in cuts:
        fade = min(240, max(0, cs - prev), max(0, ce - cs))
        if fade > 1:
            parts.append(pcm[prev : cs - fade])
            w = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            parts.append(pcm[cs - fade : cs] * (1.0 - w) + pcm[ce - fade : ce] * w)
        else:
            parts.append(pcm[prev:cs])
        prev = ce
    parts.append(pcm[prev:])
    return np.concatenate(parts) if parts else pcm


def _trim_chunk_silence(
    pcm: np.ndarray, max_pause_seconds: Optional[float] = 0.6
) -> np.ndarray:
    hop = 240
    lead_pad = 720
    trail_pad = 1200
    n = len(pcm)
    n_frames = n // hop
    if n_frames == 0:
        return pcm
    frames = pcm[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    thr = max(0.005, float(np.max(rms)) * 0.015)
    active = np.nonzero(rms > thr)[0]
    if len(active) == 0:
        return pcm
    start = max(0, int(active[0]) * hop - lead_pad)
    end = min(n, (int(active[-1]) + 1) * hop + trail_pad)
    if start >= end:
        return pcm
    max_pause = (
        max(240, round(max_pause_seconds * 24000))
        if max_pause_seconds is not None and max_pause_seconds > 0
        else None
    )
    return _collapse_long_silence(pcm[start:end], max_pause)


def _vad_pack_voice(pcm: np.ndarray, max_samples: int) -> np.ndarray:
    """VAD-pack active speech from a 24 kHz reference waveform (matches Pokka Rust)."""
    win = 600
    hop = 240
    min_vad = 12000
    pad_frames = 12
    fade_n = 240
    if len(pcm) == 0 or max_samples <= 0:
        return np.empty(0, dtype=np.float32)
    if len(pcm) <= min_vad or len(pcm) <= win:
        return pcm[: min(len(pcm), max_samples)].astype(np.float32, copy=False)

    n_frames = 1 + (len(pcm) - win) // hop
    rms = np.empty(n_frames, dtype=np.float32)
    for f in range(n_frames):
        sl = pcm[f * hop : f * hop + win]
        rms[f] = math.sqrt(float(np.mean(sl * sl)))
    p95 = float(np.sort(rms)[((n_frames - 1) * 95) // 100])
    thr = max(0.008, 0.08 * p95)

    keep = np.zeros(n_frames, dtype=bool)
    active_idx = np.nonzero(rms > thr)[0]
    if len(active_idx) == 0:
        return pcm[: min(len(pcm), max_samples)].astype(np.float32, copy=False)
    for f in active_idx:
        lo = max(0, int(f) - pad_frames)
        hi = min(n_frames, int(f) + pad_frames + 1)
        keep[lo:hi] = True

    out = np.empty(0, dtype=np.float32)
    i = 0
    while i < n_frames and len(out) < max_samples:
        if not keep[i]:
            i += 1
            continue
        j = i
        while j < n_frames and keep[j]:
            j += 1
        s0 = i * hop
        s1 = min(len(pcm), (j - 1) * hop + win)
        seg = pcm[s0:s1]
        if len(out) == 0:
            out = seg[: min(len(seg), max_samples)].copy()
        else:
            fade = min(fade_n, len(out), len(seg))
            if fade > 1:
                w = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                out[-fade:] = out[-fade:] * (1.0 - w) + seg[:fade] * w
                rem = max_samples - len(out)
                if rem > 0 and len(seg) > fade:
                    out = np.concatenate([out, seg[fade : fade + rem]])
            else:
                rem = max_samples - len(out)
                if rem > 0:
                    out = np.concatenate([out, seg[:rem]])
        i = j
    return out if len(out) else pcm[: min(len(pcm), max_samples)].astype(np.float32)


def _default_chunk_max_steps(token_count: int) -> int:
    return max(32, min(300, token_count * 4 + 20))


class PokkaConditioner(nn.Module):
    def __init__(self, n_bins: int, d_model: int):
        super().__init__()
        self.embed = nn.Embedding(n_bins + 1, d_model)


class PokkaFlowLM(nn.Module):
    """Matches checkpoint `flow_lm.*` hierarchy."""

    def __init__(self, arch: ArchConfig):
        super().__init__()
        self.arch = arch
        self.conditioner = PokkaConditioner(arch.n_bins, arch.d_model)
        self.bos_before_voice = mx.zeros((1, 1, arch.d_model), dtype=mx.float16)
        self.speaker_proj_weight = mx.zeros((arch.d_model, 32), dtype=mx.float32)
        self.input_linear = nn.Linear(arch.ldim, arch.d_model, bias=False)
        self.transformer = V4Transformer(arch)
        self.out_norm = nn.RMSNorm(arch.d_model, eps=1e-6)
        if arch.z_dim is not None:
            self.z_proj = nn.Linear(arch.d_model, arch.z_dim, bias=False)
        self.out_eos = nn.Linear(arch.cond_dim, 1, bias=True)
        self.flow_net = FlowNet(arch)
        self.bos_emb = mx.zeros((arch.ldim,), dtype=mx.float32)
        self.emb_mean = mx.zeros((arch.ldim,), dtype=mx.float32)
        self.emb_std = mx.ones((arch.ldim,), dtype=mx.float32)


class Model(nn.Module):
    """Pure-MLX Pokka 1.1 TTS model compatible with `mlx_audio.tts.load`."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.flow_lm = PokkaFlowLM(config.arch)
        self.vocos = LookaheadVocos(config.vocos)
        self.mimi = MimiEncoder()

        self.frontend: Optional[PokkaFrontend] = None
        self.voices_registry: Optional[Dict[str, Any]] = None
        self.preset_voices: Dict[str, mx.array] = {}

    @property
    def sample_rate(self) -> int:
        return int(self.config.sample_rate)

    @staticmethod
    def prepare_model_path(
        model_path: Path,
        *,
        source: Optional[str] = None,
        revision: Optional[str] = None,
        force_download: bool = False,
    ) -> Path:
        """Auto-resolve multi-bundle `bgub/pokka` root directory to `pokka-q8`."""
        model_path = Path(model_path)
        if (model_path / "config.json").is_file():
            return model_path
        for sub in ("pokka-q8", "pokka-mini-q8"):
            if (model_path / sub / "config.json").is_file():
                return model_path / sub
        return model_path

    @classmethod
    def post_load_hook(
        cls, model: "Model", model_path: Path, lazy: bool = False
    ) -> "Model":
        model_path = Path(model_path)
        tok_path = model_path / model.config.tokenizer_file
        assets_dir = model_path / model.config.frontend_assets_dir
        if tok_path.is_file():
            model.frontend = PokkaFrontend(
                tokenizer_path=tok_path,
                assets_dir=assets_dir if assets_dir.is_dir() else None,
            )

        voices_dir = model_path / model.config.voices_dir
        if voices_dir.is_dir():
            reg_path = voices_dir / "voices.json"
            if reg_path.is_file():
                model.voices_registry = json.loads(
                    reg_path.read_text(encoding="utf-8")
                )
            presets_dir = (
                voices_dir / "presets"
                if (voices_dir / "presets").is_dir()
                else voices_dir
            )
            for sf_path in sorted(presets_dir.glob("*.safetensors")):
                if sf_path.name.startswith("._"):
                    continue
                tensors = mx.load(str(sf_path))
                arr = tensors.get("voice_latents")
                if arr is None and len(tensors) == 1:
                    arr = next(iter(tensors.values()))
                if arr is not None:
                    if arr.ndim == 3 and arr.shape[0] == 1:
                        arr = arr[0]
                    model.preset_voices[sf_path.stem] = arr.astype(mx.float32)
        return model

    def list_voices(self) -> List[str]:
        if self.voices_registry and self.voices_registry.get("voices"):
            return [v["id"] for v in self.voices_registry["voices"]]
        return sorted(self.preset_voices.keys())

    def _lookup_ci(self, mapping: Dict[str, Any], key: str) -> Optional[Any]:
        if key in mapping:
            return mapping[key]
        low = key.lower()
        for k, v in mapping.items():
            if k.lower() == low:
                return v
        return None

    def resolve_voice(
        self, voice: Optional[str], lang: str, variety: Optional[str] = None
    ) -> mx.array:
        key = (voice or lang or "en").strip()
        # Direct file path to .safetensors / .npy voice latent
        p = Path(key)
        if p.is_file() and p.suffix in (".safetensors", ".npy"):
            if p.suffix == ".npy":
                arr = mx.array(np.load(p).astype(np.float32))
            else:
                tensors = mx.load(str(p))
                arr = tensors.get("voice_latents", next(iter(tensors.values())))
                arr = arr.astype(mx.float32)
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            return arr

        direct = self._lookup_ci(self.preset_voices, key)
        if direct is not None:
            return direct

        if self.voices_registry:
            by_var = self.voices_registry.get("default_by_variety", {})
            by_lang = self.voices_registry.get("default_by_lang", {})
            resolved_id = None
            if variety:
                resolved_id = self._lookup_ci(by_var, variety)
            if resolved_id is None:
                resolved_id = self._lookup_ci(by_var, key) or self._lookup_ci(
                    by_lang, key
                )
            if resolved_id is None:
                resolved_id = self._lookup_ci(by_lang, lang)
            if resolved_id is not None:
                found = self._lookup_ci(self.preset_voices, resolved_id)
                if found is not None:
                    return found

        if self.preset_voices:
            return next(iter(self.preset_voices.values()))
        raise ValueError(f"Unknown Pokka voice preset: {key!r}")

    def encode_voice(
        self,
        ref_audio: Union[str, Path, np.ndarray, mx.array],
        *,
        sample_rate: Optional[int] = None,
        max_seconds: float = 10.0,
        trim_silence: bool = True,
    ) -> mx.array:
        """Encode reference audio to `[T, 32]` voice latents via pure-MLX MimiEncoder."""
        if isinstance(ref_audio, (str, Path)):
            import soundfile as sf

            wav, sr = sf.read(str(ref_audio), dtype="float32")
        elif isinstance(ref_audio, mx.array):
            wav = np.asarray(ref_audio, dtype=np.float32)
            sr = int(sample_rate or self.sample_rate)
        else:
            wav = np.asarray(ref_audio, dtype=np.float32)
            sr = int(sample_rate or self.sample_rate)

        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        in_seconds = max(30.0, max_seconds * 3.0) if trim_silence else (max_seconds + 0.25)
        max_in = round(in_seconds * sr)
        if len(wav) > max_in:
            wav = wav[:max_in]
        if sr != self.sample_rate:
            from scipy.signal import resample_poly

            g = math.gcd(self.sample_rate, sr)
            wav = resample_poly(wav, self.sample_rate // g, sr // g).astype(np.float32)

        max_samples = round(max_seconds * self.sample_rate)
        if trim_silence:
            wav = _vad_pack_voice(wav, max_samples)
        else:
            wav = wav[:max_samples]

        latents = self.mimi.encode(mx.array(wav, dtype=mx.float32))[0]
        mx.eval(latents)
        return latents

    def synthesize_tokens(
        self,
        token_ids: List[int],
        voice_latents: mx.array,
        *,
        temperature: float = 0.25,
        eos_threshold: float = -4.0,
        steps_after_eos: int = 2,
        min_steps_before_eos: int = 6,
        max_steps: int = 300,
        seed: Optional[int] = None,
        noise_override: Optional[mx.array] = None,
    ) -> Tuple[mx.array, int]:
        """Run Prefix-LM prefill, 1-step LSD flow decode, and LookaheadVocos synthesis."""
        flm = self.flow_lm
        arch = self.config.arch
        compute_dtype = flm.bos_before_voice.dtype

        if voice_latents.ndim == 2:
            v_lat = voice_latents[None, :, :]
        else:
            v_lat = voice_latents

        voice_proj = mx.matmul(
            v_lat.astype(mx.float32), flm.speaker_proj_weight.astype(mx.float32).T
        ).astype(compute_dtype)

        tok_arr = mx.array(token_ids, dtype=mx.int32)[None, :]
        tok_emb = flm.conditioner.embed(tok_arr).astype(compute_dtype)
        bos = flm.bos_before_voice.astype(compute_dtype)

        cond_prefix = mx.concatenate([bos, voice_proj, tok_emb], axis=1)
        caches, p_c = flm.transformer.prefill(
            cond_prefix, bidirectional=arch.prefix_lm
        )
        mx.eval([c for pair in caches for c in pair])

        if seed is not None:
            mx.random.seed(int(seed))

        std_dev = math.sqrt(max(float(temperature), 0.0))
        prev = flm.bos_emb.astype(mx.float32).reshape(1, 1, arch.ldim)
        eos_trigger: Optional[int] = None
        latents_list: List[mx.array] = []

        for step in range(max_steps):
            if eos_trigger is not None and step >= eos_trigger + steps_after_eos:
                break

            if noise_override is not None:
                noise = noise_override[step : step + 1].reshape(1, 1, arch.ldim)
            elif std_dev > 0.0:
                noise = mx.random.normal((1, 1, arch.ldim), dtype=mx.float32) * std_dev
            else:
                noise = mx.zeros((1, 1, arch.ldim), dtype=mx.float32)

            x = flm.input_linear(prev.astype(compute_dtype))
            x, caches = flm.transformer.step(x, caches, offset=p_c + step)
            h_norm = flm.out_norm(x)
            z = flm.z_proj(h_norm) if hasattr(flm, "z_proj") else h_norm
            eos_logit = flm.out_eos(z).reshape(())
            next_lat = flm.flow_net.step_1(z, noise)
            mx.eval(next_lat, eos_logit)

            latents_list.append(next_lat)
            prev = next_lat

            if (
                eos_trigger is None
                and step >= min_steps_before_eos
                and float(eos_logit.item()) > eos_threshold
            ):
                eos_trigger = step

        if not latents_list:
            return mx.zeros((0,), dtype=mx.float32), 0

        latents = mx.concatenate(latents_list, axis=1)
        denorm = latents * flm.emb_std.astype(mx.float32) + flm.emb_mean.astype(
            mx.float32
        )
        pcm = self.vocos(denorm.astype(compute_dtype))[0].astype(mx.float32)
        mx.eval(pcm)
        return pcm, len(latents_list)

    def generate(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.0,
        lang_code: str = "en",
        ref_audio: Optional[Union[str, Path, np.ndarray, mx.array]] = None,
        ref_text: Optional[str] = None,
        temperature: Optional[float] = None,
        eos_threshold: Optional[float] = None,
        steps_after_eos: Optional[int] = None,
        min_steps_before_eos: Optional[int] = None,
        max_steps: Optional[int] = None,
        variety: Optional[str] = None,
        trim_silence: bool = True,
        max_pause_seconds: Optional[float] = 0.6,
        pause_seconds: float = 0.22,
        paragraph_pause_seconds: float = 0.45,
        seed: Optional[int] = None,
        verbose: bool = False,
        **kwargs: Any,
    ) -> Generator[GenerationResult, None, None]:
        """Generate speech audio from text with preset voice or zero-shot `ref_audio`."""
        if self.frontend is None:
            raise RuntimeError(
                "PokkaFrontend not initialized; load model via mlx_audio.tts.load()"
            )

        t0 = time.perf_counter()
        defs = self.config.defaults
        temp = float(defs.temp if temperature is None else temperature)
        eos_thr = float(defs.eos_threshold if eos_threshold is None else eos_threshold)
        after_eos = int(
            defs.steps_after_eos if steps_after_eos is None else steps_after_eos
        )
        min_eos = int(
            defs.min_steps_before_eos
            if min_steps_before_eos is None
            else min_steps_before_eos
        )

        lang = (lang_code or "auto").strip()
        if lang == "auto":
            lang = detect_language(text)
        if "-" in lang and variety is None:
            variety = lang
            lang = lang.split("-", 1)[0].lower()
        else:
            lang = lang.lower()

        if ref_audio is not None:
            voice_latents = self.encode_voice(ref_audio)
        else:
            voice_latents = self.resolve_voice(voice, lang, variety=variety)

        chunks = self.frontend.split_chunks(text, lang, variety=variety)
        if not chunks:
            return

        total_tokens = sum(len(cids) for _, cids, _ in chunks)
        parts: List[np.ndarray] = []

        for idx, (chunk_text, token_ids, is_para_end) in enumerate(chunks):
            c_max = (
                int(max_steps)
                if max_steps is not None
                else _default_chunk_max_steps(len(token_ids))
            )
            c_seed = None if seed is None else int(seed) + idx
            pcm_mx, _steps = self.synthesize_tokens(
                token_ids,
                voice_latents,
                temperature=temp,
                eos_threshold=eos_thr,
                steps_after_eos=after_eos,
                min_steps_before_eos=min_eos,
                max_steps=c_max,
                seed=c_seed,
            )
            pcm = np.asarray(pcm_mx, dtype=np.float32)
            if len(pcm):
                if trim_silence:
                    pcm = _trim_chunk_silence(
                        pcm, max_pause_seconds=max_pause_seconds
                    )
                pcm = _apply_edge_fade(pcm, fade_samples=120)
                parts.append(pcm)
            if idx + 1 < len(chunks):
                gap_s = paragraph_pause_seconds if is_para_end else pause_seconds
                gap_n = max(0, round(gap_s * self.sample_rate))
                if gap_n > 0:
                    parts.append(np.zeros(gap_n, dtype=np.float32))

        wav_np = (
            np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)
        )
        audio = mx.array(wav_np, dtype=mx.float32)
        if abs(float(speed) - 1.0) > 1e-3 and audio.shape[0] > 0:
            audio = _adjust_speed_1d(audio, float(speed))
            mx.eval(audio)

        elapsed = time.perf_counter() - t0
        n_samples = int(audio.shape[0])
        dur_s = n_samples / float(self.sample_rate)
        rtf = elapsed / max(dur_s, 1e-6)
        mins = int(dur_s // 60)
        secs = dur_s - 60 * mins
        dur_str = f"00:{mins:02d}:{secs:06.3f}"

        peak_gb = mx.get_peak_memory() / 1e9 if hasattr(mx, "get_peak_memory") else 0.0
        yield GenerationResult(
            audio=audio,
            samples=n_samples,
            sample_rate=self.sample_rate,
            segment_idx=0,
            token_count=total_tokens,
            audio_duration=dur_str,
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
