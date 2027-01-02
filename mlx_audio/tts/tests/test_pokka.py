"""Unit tests for the pure-MLX Pokka 1.1 TTS port."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from mlx_audio.tts.models.pokka import ArchConfig, Model, ModelConfig, VocosConfig
from mlx_audio.tts.models.pokka.mimi import MimiEncoder
from mlx_audio.tts.models.pokka.vocos import LookaheadVocos


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        model_type="pokka",
        version="pokka-test",
        arch=ArchConfig(
            frames_per_step=1,
            d_model=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            dim_feedforward=128,
            flow_dim=64,
            flow_depth=2,
            n_bins=128,
            four_norm=True,
            prefix_lm=True,
        ),
        vocos=VocosConfig(
            in_dim=32,
            dim=64,
            num_layers=2,
            mult=2,
            pre_kernel_size=3,
            kernel_size=7,
            upsample_factor=8,
            n_fft=960,
            hop_length=240,
            pre_right_pad=1,
            block_right_pads=[1, 0],
            istft_lookahead_hops=2,
            lookahead_frames=2,
        ),
    )


def test_config_from_dict_nested_vocos():
    cfg = ModelConfig.from_dict(
        {
            "model_type": "pokka",
            "arch": {"d_model": 640, "num_layers": 12, "num_heads": 10, "num_kv_heads": 2},
            "vocos": {"arch": "vocos", "config": {"dim": 640, "num_layers": 10}},
            "defaults": {"temp": 0.3, "eos_threshold": -4.0},
        }
    )
    assert cfg.arch.d_model == 640
    assert cfg.arch.head_dim == 64
    assert cfg.vocos.dim == 640
    assert cfg.defaults.temp == 0.3
    assert cfg.sample_rate == 24000


def test_lookahead_vocos_output_length_and_finite():
    cfg = _tiny_config().vocos
    vocos = LookaheadVocos(cfg)
    latents = mx.random.normal((1, 5, 32))
    pcm = vocos(latents)
    mx.eval(pcm)
    assert pcm.shape == (1, 5 * 1920)
    assert np.all(np.isfinite(np.asarray(pcm)))


def test_mimi_encoder_frame_rate():
    mimi = MimiEncoder()
    wav = mx.zeros((1, 24000), dtype=mx.float32)
    lat = mimi.encode(wav)
    mx.eval(lat)
    # 24000 -> padded to 24960 (13 * 1920) -> 13 frames at 12.5 Hz
    assert lat.shape == (1, 13, 32)
    assert np.all(np.isfinite(np.asarray(lat)))


def test_synthesize_tokens_smoke():
    model = Model(_tiny_config())
    voice = mx.zeros((8, 32), dtype=mx.float32)
    pcm, steps = model.synthesize_tokens(
        [1, 2, 3, 4],
        voice,
        temperature=0.2,
        min_steps_before_eos=2,
        max_steps=6,
        seed=42,
    )
    assert 1 <= steps <= 6
    assert pcm.shape == (steps * 1920,)
    assert np.all(np.isfinite(np.asarray(pcm)))


def test_adjust_speed_1d_linear():
    from mlx_audio.tts.models.pokka.pokka import _adjust_speed_1d

    wav = mx.linspace(0.0, 1.0, 1000, dtype=mx.float32)
    fast = _adjust_speed_1d(wav, 1.25)
    slow = _adjust_speed_1d(wav, 0.8)
    mx.eval(fast, slow)
    assert fast.ndim == 1 and fast.shape == (800,)
    assert slow.ndim == 1 and slow.shape == (1250,)
    assert np.all(np.isfinite(np.asarray(fast))) and np.all(np.isfinite(np.asarray(slow)))
