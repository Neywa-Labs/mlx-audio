"""Pure-MLX Chotu-TTS v0.3 model compatible with `mlx_audio.tts.load`."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_audio.tts.models.base import GenerationResult
from mlx_audio.utils import load_weights as _default_load_weights

from .config import ModelConfig
from .predictor import ChotuV03Predictor
from .vocoder import ChotuV03Vocoder

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def load_runtime_weights(model_path: Path) -> Dict[str, mx.array]:
    """Load Chotu-TTS weights from `.safetensors` or upstream `.pt` checkpoint."""
    model_path = Path(model_path)
    st_files = [p for p in model_path.glob("*.safetensors") if not p.name.startswith("._")]
    if st_files:
        return _default_load_weights(model_path)

    pt_files = [p for p in sorted(model_path.glob("*.pt")) if not p.name.startswith("._")]
    if not pt_files:
        raise FileNotFoundError(f"No .safetensors or .pt checkpoint found in {model_path}")

    import torch

    ckpt = torch.load(str(pt_files[0]), map_location="cpu", weights_only=False)
    weights: Dict[str, mx.array] = {}
    for k, v in ckpt["pred_state_dict"].items():
        weights[f"predictor.{k}"] = mx.array(v.detach().cpu().numpy())
    for k, v in ckpt["vocoder_state_dict"].items():
        weights[f"vocoder.{k}"] = mx.array(v.detach().cpu().numpy())
    return weights


def convert_checkpoint(pt_path: Path, out_safetensors: Path) -> Path:
    """Convert upstream `chotu_tts_v0_3.pt` into a standalone MLX `.safetensors` file."""
    import torch

    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    tensors: Dict[str, mx.array] = {}
    for k, v in ckpt["pred_state_dict"].items():
        tensors[f"predictor.{k}"] = mx.array(v.detach().cpu().numpy())
    for k, v in ckpt["vocoder_state_dict"].items():
        arr = v.detach().cpu().numpy()
        if arr.ndim == 3 and k.endswith(".weight"):
            if k.endswith(("norm.weight", "stem.1.weight")):
                arr = np.transpose(arr, (0, 2, 1))
            else:
                arr = np.transpose(arr, (0, 2, 1))
        elif arr.ndim == 3 and k.endswith(".bias"):
            arr = np.transpose(arr, (0, 2, 1))
        tensors[f"vocoder.{k}"] = mx.array(arr)
    mx.save_safetensors(str(out_safetensors), tensors)
    return out_safetensors


class Model(nn.Module):
    """Pure-MLX Chotu-TTS v0.3 (~806K params, 24 kHz English, 8 voices)."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.predictor = ChotuV03Predictor(config.predictor_config)
        self.vocoder = ChotuV03Vocoder(config.vocoder_config)
        self.vocab: Dict[str, int] = {}
        self.voice_vectors: Dict[str, mx.array] = {}

    @property
    def sample_rate(self) -> int:
        return int(self.config.sample_rate)

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {}
        scalar_keys = (
            "predictor.lf0_mean",
            "predictor.lf0_std",
            "vocoder.min_phase_scale",
        )
        for k, v in weights.items():
            if k in scalar_keys and v.ndim == 1 and v.shape[0] == 1:
                v = v.reshape(())
            # Transpose PyTorch Conv1d [O, I, K] -> MLX [O, K, I] and ChannelNorm1d [1, C, 1] -> [1, 1, C]
            elif k.startswith("vocoder.") and v.ndim == 3:
                if k.endswith(("norm.weight", "norm.bias", "stem.1.weight", "stem.1.bias")):
                    if v.shape[1] == self.config.vocoder_config.dim and v.shape[2] == 1:
                        v = v.transpose(0, 2, 1)
                elif k.endswith("stem.0.weight") and v.shape[2] == 5 and v.shape[1] != 5:
                    v = v.transpose(0, 2, 1)
                elif k.endswith("dwconv.weight") and v.shape[2] == 7 and v.shape[1] != 7:
                    v = v.transpose(0, 2, 1)
                elif k.endswith(("pw1.weight", "pw2.weight")) and v.shape[2] == 1 and v.shape[1] != 1:
                    v = v.transpose(0, 2, 1)
            out[k] = v
        return out

    @classmethod
    def post_load_hook(
        cls, model: "Model", model_path: Path, lazy: bool = False
    ) -> "Model":
        model_path = Path(model_path)
        vocab_path = model_path / "vocab.json"
        if vocab_path.is_file():
            model.vocab = json.loads(vocab_path.read_text(encoding="utf-8"))

        voice_dim = model.config.predictor_config.voice_dim
        voices_dir = model_path / "voices"
        if voices_dir.is_dir():
            for bin_p in sorted(voices_dir.glob("*.bin")):
                if bin_p.name.startswith("._"):
                    continue
                arr = np.fromfile(bin_p, dtype=np.float32)
                if arr.size == voice_dim:
                    model.voice_vectors[bin_p.stem] = mx.array(
                        arr.reshape(1, voice_dim), dtype=mx.float32
                    )
        # Fallback to predictor.voice_table for any configured voice without a .bin file
        for idx, name in enumerate(model.config.voices):
            if name not in model.voice_vectors and idx < model.predictor.voice_table.shape[0]:
                model.voice_vectors[name] = model.predictor.voice_table[idx : idx + 1]
        return model

    def list_voices(self) -> List[str]:
        return list(self.config.voices)

    def _resolve_voice(self, voice: Optional[str]) -> Tuple[str, mx.array]:
        name = (voice or self.config.voices[0]).strip()
        if name in self.voice_vectors:
            return name, self.voice_vectors[name]
        if name in self.config.voices:
            idx = self.config.voices.index(name)
            return name, self.predictor.voice_table[idx : idx + 1]
        first = self.config.voices[0]
        return first, self.voice_vectors.get(first, self.predictor.voice_table[0:1])

    def text_to_phoneme_ids(self, text: str, voice_name: str) -> List[int]:
        import uccharan

        clean = " ".join(text.strip().split())
        if not clean:
            return []
        lang = "en-gb" if voice_name.startswith(("bf_", "bm_")) else "en-us"
        ipa = uccharan.phonemize(clean, lang, profile="kokoro")
        ids = [0]
        for ch in ipa:
            tid = self.vocab.get(ch)
            if tid is not None:
                ids.append(int(tid))
        ids.append(0)
        return ids

    def synthesize_ids(
        self, phoneme_ids: List[int], voice_vec: mx.array, speed: float = 1.0
    ) -> mx.array:
        ids_mx = mx.array([phoneme_ids], dtype=mx.int32)
        _, lf0, voi, mcep, bap, lat, energy = self.predictor.infer_from_voice(
            ids_mx, voice_vec, speed=speed
        )
        dec_spk = voice_vec[:, self.predictor.enc_dim :]
        wav = self.vocoder(lf0, voi, mcep, bap, lat, energy, dec_spk)[0]
        mx.eval(wav)
        return wav

    def generate(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.0,
        lang_code: str = "en",
        verbose: bool = False,
        **kwargs: Any,
    ) -> Generator[GenerationResult, None, None]:
        t0 = time.perf_counter()
        v_name, v_vec = self._resolve_voice(voice)
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
        if not sentences:
            return

        parts: List[np.ndarray] = []
        total_tokens = 0
        pause_n = int(0.15 * self.sample_rate)

        for idx, sent in enumerate(sentences):
            ids = self.text_to_phoneme_ids(sent, v_name)
            if len(ids) <= 2:
                continue
            total_tokens += len(ids)
            wav = self.synthesize_ids(ids, v_vec, speed=float(speed))
            parts.append(np.asarray(wav, dtype=np.float32))
            if idx + 1 < len(sentences):
                parts.append(np.zeros(pause_n, dtype=np.float32))

        wav_np = np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)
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
