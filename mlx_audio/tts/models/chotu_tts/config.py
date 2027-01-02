"""Configuration dataclasses for Chotu-TTS v0.3."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from mlx_audio.tts.models.base import BaseModelArgs


@dataclass
class PredictorConfig(BaseModelArgs):
    vocab_size: int = 179
    pad_id: int = 178
    bos_id: int = 0
    eos_id: int = 0
    num_speakers: int = 8
    voice_dim: int = 224
    enc_dim: int = 96
    enc_heads: int = 4
    enc_loops: int = 4
    enc_sinks: int = 2
    enc_window: int = 60
    enc_lookahead: int = 2
    dec_dim: int = 160
    dec_heads: int = 4
    dec_loops: int = 4
    dec_sinks: int = 2
    dec_window: int = 122
    dec_lookahead: int = 4
    film_hidden: int = 16
    n_mcep: int = 48
    n_bap: int = 5
    n_latent: int = 32

    @property
    def dec_spk_dim(self) -> int:
        return self.voice_dim - self.enc_dim


@dataclass
class VocoderConfig(BaseModelArgs):
    dim: int = 120
    mid_dim: int = 240
    head_mid: int = 48
    spk_dim: int = 128
    film_hidden: int = 16
    latent_dim: int = 32
    lookahead: int = 1
    silence_gate_thresh: float = -9.0
    silence_gate_slope: float = 1.5


@dataclass
class ModelConfig(BaseModelArgs):
    model_type: str = "chotu_tts"
    sample_rate: int = 24000
    predictor_config: PredictorConfig = field(default_factory=PredictorConfig)
    vocoder_config: VocoderConfig = field(default_factory=VocoderConfig)
    voices: List[str] = field(
        default_factory=lambda: [
            "af_heart",
            "af_bella",
            "af_nicole",
            "am_adam",
            "am_fenrir",
            "am_michael",
            "bf_emma",
            "bm_lewis",
        ]
    )
    model_path: Optional[str] = None

    @classmethod
    def from_dict(cls, params: Dict[str, Any]) -> "ModelConfig":
        raw = dict(params)
        pred_raw = raw.get("predictor_config")
        pred_cfg = (
            PredictorConfig.from_dict(pred_raw)
            if isinstance(pred_raw, dict)
            else PredictorConfig()
        )
        voc_raw = raw.get("vocoder_config")
        voc_cfg = (
            VocoderConfig.from_dict(voc_raw)
            if isinstance(voc_raw, dict)
            else VocoderConfig()
        )
        voices = raw.get("voices")
        return cls(
            model_type=str(raw.get("model_type", "chotu_tts")),
            sample_rate=int(raw.get("sample_rate", 24000)),
            predictor_config=pred_cfg,
            vocoder_config=voc_cfg,
            voices=list(voices) if isinstance(voices, list) else cls().voices,
            model_path=raw.get("model_path"),
        )
