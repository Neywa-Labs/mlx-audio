# Copyright © 2026 Neywa Labs Inc.
# Adapted from inclusionAI/GroovaMusic (GroovaMusic Academic Research License).

"""Configuration and checkpoint layout for GroovaMusic Producer."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from mlx_audio.tts.models.base import BaseModelArgs

MODEL_ID = "inclusionAI/GroovaMusic"
MODEL_TYPE = "groovamusic"
SAMPLE_RATE = 48_000
FRAME_RATE = 25
AUDIO_CHANNELS = 2
DOWNLOAD_PATTERNS = [
    "config.json",
    "LICENSE*",
    "README.md",
    "groova/config.json",
    "groova/model.safetensors",
    "groova/tokenizer.json",
    "groova/tokenizer_config.json",
    "msvae/bigvgan_v2_48khz_25hz_base_vae64.json",
    "msvae/model.safetensors",
]


@dataclass
class Qwen25Config:
    model_type: str = "qwen2"
    vocab_size: int = 151936
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 28
    num_attention_heads: int = 12
    num_key_value_heads: int = 2
    head_dim: Optional[int] = None
    max_position_embeddings: int = 131072
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    attention_bias: bool = True
    attention_dropout: float = 0.0
    bos_token_id: Optional[int] = None
    eos_token_id: int = 151643
    pad_token_id: Optional[int] = 151643
    tie_word_embeddings: bool = True
    no_rope: bool = False

    def __post_init__(self) -> None:
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dict(cls, data: dict) -> "Qwen25Config":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class CfmConfig:
    history_noise_enabled: bool = False
    history_noise_amax: float = 0.3
    history_noise_mean: tuple[float, ...] = (0.0,)
    history_noise_std: tuple[float, ...] = (1.0,)

    def __post_init__(self) -> None:
        if not 0.0 <= self.history_noise_amax < 1.0:
            raise ValueError("history_noise_amax must be in [0, 1)")
        self.history_noise_mean = tuple(float(v) for v in self.history_noise_mean)
        self.history_noise_std = tuple(float(v) for v in self.history_noise_std)

    @classmethod
    def from_dict(cls, data: dict) -> "CfmConfig":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class AudioEncoderConfig:
    hidden_dim: int = 1024
    ffn_dim: int = 4096
    num_heads: int = 16
    num_layers: int = 4
    kv_channels: Optional[int] = None

    @classmethod
    def from_dict(cls, data: dict) -> "AudioEncoderConfig":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class DiTConfig:
    hidden_dim: int = 1024
    ffn_dim: int = 4096
    num_heads: int = 16
    num_layers: int = 4
    kv_channels: Optional[int] = None
    dit_mean_mode: bool = False
    cond_history_patches: int = 4
    cond_free_layers: int = 0
    cfm_config: CfmConfig = field(default_factory=CfmConfig)

    @classmethod
    def from_dict(cls, data: dict) -> "DiTConfig":
        known = {
            k: v
            for k, v in data.items()
            if k in cls.__dataclass_fields__ and k != "cfm_config"
        }
        cfm_raw = data.get("cfm_config") or {}
        known["cfm_config"] = (
            cfm_raw if isinstance(cfm_raw, CfmConfig) else CfmConfig.from_dict(cfm_raw)
        )
        return cls(**known)


@dataclass
class GroovaConfig:
    lm_config: Qwen25Config
    encoder_config: AudioEncoderConfig
    dit_config: DiTConfig
    model_type: str = "qwen2"
    patch_size: int = 4
    feat_dim: int = 64
    residual_lm_num_layers: int = 8
    residual_lm_no_rope: bool = False
    scalar_quantization_latent_dim: int = 512
    scalar_quantization_scale: int = 9
    abc_enabled: bool = False
    abc_max_tokens: int = 8192
    max_length: int = 8192
    dtype: str = "bfloat16"

    @classmethod
    def from_dict(cls, data: dict) -> "GroovaConfig":
        lm = data["lm_config"]
        enc = data["encoder_config"]
        dit = data["dit_config"]
        return cls(
            model_type=data.get("model_type", "qwen2"),
            lm_config=(
                lm if isinstance(lm, Qwen25Config) else Qwen25Config.from_dict(lm)
            ),
            patch_size=int(data.get("patch_size", 4)),
            feat_dim=int(data.get("feat_dim", 64)),
            residual_lm_num_layers=int(data.get("residual_lm_num_layers", 8)),
            residual_lm_no_rope=bool(data.get("residual_lm_no_rope", False)),
            scalar_quantization_latent_dim=int(
                data.get("scalar_quantization_latent_dim", 512)
            ),
            scalar_quantization_scale=int(data.get("scalar_quantization_scale", 9)),
            encoder_config=(
                enc
                if isinstance(enc, AudioEncoderConfig)
                else AudioEncoderConfig.from_dict(enc)
            ),
            dit_config=dit if isinstance(dit, DiTConfig) else DiTConfig.from_dict(dit),
            abc_enabled=bool(data.get("abc_enabled", False)),
            abc_max_tokens=int(data.get("abc_max_tokens", 8192)),
            max_length=int(data.get("max_length", 8192)),
            dtype=str(data.get("dtype", "bfloat16")),
        )


@dataclass
class MiniCPM4Config:
    hidden_size: int
    intermediate_size: int
    max_position_embeddings: int
    num_attention_heads: int
    num_hidden_layers: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    kv_channels: Optional[int] = None
    cond_free_layers: int = 0

    def __post_init__(self) -> None:
        if self.cond_free_layers < 0 or self.cond_free_layers > self.num_hidden_layers:
            raise ValueError("cond_free_layers must be between 0 and num_hidden_layers")


@dataclass
class ModelConfig(BaseModelArgs):
    model_type: str = MODEL_TYPE
    model_path: str = ""
    sampling_rate: int = SAMPLE_RATE
    audio_channels: int = AUDIO_CHANNELS
    weight_bits: Optional[int] = None
    dtype: Optional[str] = None
    groova: dict = field(default_factory=dict)
    msvae: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.weight_bits is not None and self.weight_bits not in (4, 8, 16):
            raise ValueError("weight_bits must be 4, 8, or 16")
        if self.dtype is not None and self.dtype not in (
            "bfloat16",
            "float16",
            "float32",
        ):
            raise ValueError("dtype must be 'bfloat16', 'float16', or 'float32'")

    @classmethod
    def from_dict(cls, params: dict) -> "ModelConfig":
        known = {k: v for k, v in params.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def validate_generation_options(
    *,
    min_len: int,
    max_len: int,
    steps: int,
    cfg_scale: float,
    streaming_chunk_seconds: float,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> None:
    del progress_callback
    if max_len < 1 or min_len < 0 or min_len >= max_len:
        raise ValueError("Require 0 <= min_len < max_len")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not math.isfinite(cfg_scale) or cfg_scale <= 0:
        raise ValueError("cfg_scale must be finite and positive")
    if not math.isfinite(streaming_chunk_seconds) or streaming_chunk_seconds <= 0:
        raise ValueError("streaming_chunk_seconds must be finite and positive")


def prepare_model_path(model_path, **kwargs) -> Path:
    """Validate the official GroovaMusic two-directory layout."""
    del kwargs
    path = Path(model_path).expanduser()
    config_file = path / "config.json"
    if not config_file.is_file():
        raise FileNotFoundError(f"Missing GroovaMusic config.json in {path}")
    config = json.loads(config_file.read_text(encoding="utf-8"))
    if config.get("model_type") not in (MODEL_TYPE, None):
        raise ValueError(f"{path} is not a GroovaMusic checkpoint")
    required = (
        "groova/config.json",
        "groova/model.safetensors",
        "groova/tokenizer.json",
        "groova/tokenizer_config.json",
        "msvae/bigvgan_v2_48khz_25hz_base_vae64.json",
        "msvae/model.safetensors",
    )
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete GroovaMusic checkpoint: {', '.join(missing)}"
        )
    return path
