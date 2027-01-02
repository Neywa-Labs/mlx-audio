"""Configuration dataclass for Tiny-Voca (4.5M Source-Filter Transformer TTS)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from mlx_audio.tts.models.base import BaseModelArgs


@dataclass
class ModelConfig(BaseModelArgs):
    model_type: str = "tiny_voca"
    sample_rate: int = 24000
    hop: int = 256
    n_fft: int = 1024
    n_mels: int = 80
    f0_min: float = 50.0
    f0_max: float = 600.0
    speakers: List[str] = field(default_factory=lambda: ["F2", "M2"])
    vocab_size: int = 76
    channels: int = 192
    heads: int = 4
    feedforward: int = 640
    kernel: int = 7
    encoder_layers: int = 4
    prosody_layers: int = 2
    acoustic_layers: int = 5
    dropout: float = 0.0
    predictor_channels: int = 128
    synth_fft: int = 512
    synth_hop: int = 128
    noise_fft: int = 256
    noise_hop: int = 64
    cep_causal: int = 80
    cep_anti: int = 16
    noise_cep: int = 32
    harmonic_limit: float = 0.47
    max_tokens: int = 512
    max_frames: int = 3000
    pitch_reference_hz: float = 200.0
    model_path: Optional[str] = None

    @classmethod
    def from_dict(cls, params: Dict[str, Any]) -> "ModelConfig":
        raw = dict(params)
        nested = raw.get("model") if isinstance(raw.get("model"), dict) else {}
        merged = {**nested, **{k: v for k, v in raw.items() if k != "model"}}
        if "voices" in merged and "speakers" not in merged:
            merged["speakers"] = list(merged["voices"])
        merged.setdefault("model_type", "tiny_voca")
        return super().from_dict(merged)
