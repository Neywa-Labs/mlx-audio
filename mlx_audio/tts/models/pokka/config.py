"""Configuration dataclasses for Pokka 1.1 TTS."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from mlx_audio.tts.models.base import BaseModelArgs


@dataclass
class ArchConfig(BaseModelArgs):
    frames_per_step: int = 1
    d_model: int = 1024
    num_layers: int = 28
    num_heads: int = 16
    num_kv_heads: int = 4
    dim_feedforward: int = 3072
    flow_dim: int = 768
    flow_depth: int = 6
    z_dim: Optional[int] = None
    n_bins: int = 12160
    rotary_dim_fraction: float = 1.0
    four_norm: bool = True
    prefix_lm: bool = True

    @property
    def head_dim(self) -> int:
        return self.d_model // self.num_heads

    @property
    def rope_dims(self) -> int:
        if abs(self.rotary_dim_fraction - 1.0) < 1e-6:
            return self.head_dim
        return int(round(self.head_dim * self.rotary_dim_fraction))

    @property
    def cond_dim(self) -> int:
        return self.z_dim if self.z_dim is not None else self.d_model

    @property
    def ldim(self) -> int:
        return 32 * self.frames_per_step


@dataclass
class VocosConfig(BaseModelArgs):
    in_dim: int = 32
    dim: int = 640
    num_layers: int = 10
    mult: int = 3
    pre_kernel_size: int = 3
    kernel_size: int = 7
    upsample_factor: int = 8
    n_fft: int = 960
    hop_length: int = 240
    log_mag_min: float = -12.0
    log_mag_max: float = 6.0
    sample_rate: int = 24000
    pre_right_pad: int = 1
    block_right_pads: List[int] = field(
        default_factory=lambda: [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
    )
    istft_lookahead_hops: int = 2
    lookahead_frames: int = 2


@dataclass
class DefaultsConfig(BaseModelArgs):
    cfg_coef: float = 1.0
    temp: float = 0.3
    eos_threshold: float = -4.0
    steps_after_eos: int = 2
    min_steps_before_eos: int = 6
    lsd_decode_steps: int = 1
    mimi_chunk_frames: int = 4
    sample_rate: int = 24000


@dataclass
class ModelConfig(BaseModelArgs):
    model_type: str = "pokka"
    version: str = "pokka-1.1-q8"
    arch: ArchConfig = field(default_factory=ArchConfig)
    vocos: VocosConfig = field(default_factory=VocosConfig)
    defaults: DefaultsConfig = field(default_factory=DefaultsConfig)
    quantization: Optional[Dict[str, Any]] = None
    flow_quantization: Optional[Dict[str, Any]] = None
    mimi_fp16: bool = True
    mimi_encoder_only: bool = True
    tokenizer_file: str = "tokenizer-v5.json"
    voices_dir: str = "voices"
    frontend_assets_dir: str = "assets"
    sample_rate: int = 24000
    model_path: Optional[str] = None

    @classmethod
    def from_dict(cls, params: Dict[str, Any]) -> "ModelConfig":
        raw = dict(params)
        arch_raw = raw.get("arch")
        arch = (
            ArchConfig.from_dict(arch_raw)
            if isinstance(arch_raw, dict)
            else ArchConfig()
        )
        vocos_raw = raw.get("vocos")
        if isinstance(vocos_raw, dict):
            vocos_cfg = vocos_raw.get("config", vocos_raw)
            vocos = VocosConfig.from_dict(vocos_cfg)
        else:
            vocos = VocosConfig()
        defaults_raw = raw.get("defaults")
        defaults = (
            DefaultsConfig.from_dict(defaults_raw)
            if isinstance(defaults_raw, dict)
            else DefaultsConfig()
        )
        sr = int(raw.get("sample_rate", defaults.sample_rate or vocos.sample_rate))
        return cls(
            model_type=str(raw.get("model_type", "pokka")),
            version=str(raw.get("version", "pokka-1.1-q8")),
            arch=arch,
            vocos=vocos,
            defaults=defaults,
            quantization=raw.get("quantization"),
            flow_quantization=raw.get("flow_quantization"),
            mimi_fp16=bool(raw.get("mimi_fp16", True)),
            mimi_encoder_only=bool(raw.get("mimi_encoder_only", True)),
            tokenizer_file=str(raw.get("tokenizer_file", "tokenizer-v5.json")),
            voices_dir=str(raw.get("voices_dir", "voices")),
            frontend_assets_dir=str(raw.get("frontend_assets_dir", "assets")),
            sample_rate=sr,
            model_path=raw.get("model_path"),
        )
