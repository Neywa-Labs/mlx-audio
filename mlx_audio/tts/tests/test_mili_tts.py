"""Unit tests for pure-MLX Mili-TTS."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from mlx_audio.tts.models.mili_tts import Model, ModelConfig


def test_mili_tts_smoke():
    cfg = ModelConfig(
        channels=32,
        heads=2,
        feedforward=64,
        encoder_layers=1,
        prosody_layers=1,
        acoustic_layers=1,
        predictor_channels=32,
    )
    model = Model(cfg)
    wav = model.synthesize_ids([1, 24, 59, 18, 58, 2], [0, 0, 1, 0, 1, 0], voice_idx=0, seed=42)
    mx.eval(wav)
    arr = np.asarray(wav)
    assert arr.ndim == 1 and arr.size > 0 and arr.size % cfg.hop == 0
    assert np.all(np.isfinite(arr))
