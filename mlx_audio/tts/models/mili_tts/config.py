"""Configuration dataclass for Mili-TTS (4.5M bilingual ZH+EN Source-Filter TTS)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from mlx_audio.tts.models.base import BaseModelArgs

DEFAULT_ZH_EN_SYMBOLS: Tuple[str, ...] = (
    "<pad>", "<bos>", "<eos>", "<sp>", "<unk>", "#1", "#2", ",", ".", "?", "!", "—", "…",
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x",
    "zh", "ch", "sh", "r", "z", "c", "s",
    "a", "o", "e", "i", "u", "ü", "ai", "ei", "ao", "ou", "ia", "ie", "iao", "iu",
    "ua", "uo", "uai", "ui", "üe", "an", "en", "ang", "eng", "ong",
    "ian", "in", "iang", "ing", "iong", "uan", "un", "uang", "ueng", "üan", "ün",
    "er", "ir", "iz",
    "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG",
    "P", "R", "S", "SH", "T", "TH", "V", "W", "Y", "Z", "ZH",
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
)

DEFAULT_NOT_PHONES: List[str] = [
    "<pad>", "<bos>", "<eos>", "<sp>", "#1", "#2", ",", ".", "?", "!", "—", "…",
]

DEFAULT_VOWELS: List[str] = [
    "a", "o", "e", "i", "u", "ü", "ai", "ei", "ao", "ou", "ia", "ie", "iao", "iu",
    "ua", "uo", "uai", "ui", "üe", "an", "en", "ang", "eng", "ong",
    "ian", "in", "iang", "ing", "iong", "uan", "un", "uang", "ueng", "üan", "ün",
    "er", "ir", "iz",
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
]


@dataclass
class ModelConfig(BaseModelArgs):
    model_type: str = "mili_tts"
    layout: str = "zh-en-l1-1"
    symbols: List[str] = field(default_factory=lambda: list(DEFAULT_ZH_EN_SYMBOLS))
    pitch_values: int = 9
    not_phones: List[str] = field(default_factory=lambda: list(DEFAULT_NOT_PHONES))
    vowels: List[str] = field(default_factory=lambda: list(DEFAULT_VOWELS))
    voices: List[str] = field(default_factory=lambda: ["suqing", "linxi"])
    sample_rate: int = 24000
    hop: int = 256
    n_fft: int = 1024
    n_mels: int = 80
    f0_min: float = 50.0
    f0_max: float = 1100.0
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
    phase_noise: List[float] = field(default_factory=lambda: [1.0, 1.0])
    phase_noise_start: float = 500.0
    phase_noise_full: float = 2000.0
    phase_noise_smooth: int = 2
    max_tokens: int = 512
    max_frames: int = 3000
    pitch_reference_hz: float = 200.0
    model_path: Optional[str] = None

    @classmethod
    def from_dict(cls, params: Dict[str, Any]) -> "ModelConfig":
        raw = dict(params)
        inp = raw.get("input") if isinstance(raw.get("input"), dict) else {}
        merged = {**raw}
        for key in ("layout", "symbols", "pitch_values", "not_phones", "vowels"):
            if key in inp and key not in merged:
                merged[key] = inp[key]
        merged.setdefault("model_type", "mili_tts")
        return super().from_dict(merged)
