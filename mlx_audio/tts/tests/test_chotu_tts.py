"""Unit tests for pure-MLX Chotu-TTS v0.3."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from mlx_audio.tts.models.chotu_tts import Model, ModelConfig


def test_chotu_config_and_smoke():
    cfg = ModelConfig()
    model = Model(cfg)
    voice = mx.zeros((1, cfg.predictor_config.voice_dim), dtype=mx.float32)
    wav = model.synthesize_ids([0, 10, 20, 30, 0], voice)
    mx.eval(wav)
    arr = np.asarray(wav)
    assert arr.ndim == 1 and arr.size > 0 and arr.size % 300 == 0
    assert np.all(np.isfinite(arr))
    assert float(np.max(np.abs(arr))) <= 0.99 + 1e-6
