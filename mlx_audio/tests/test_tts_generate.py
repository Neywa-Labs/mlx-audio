"""Tests for mlx_audio.tts.generate.generate_audio file output paths."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_audio.audio_io import read
from mlx_audio.tts.audio_player import AudioPlayer
from mlx_audio.tts.generate import detect_speech_boundaries, generate_audio


@pytest.mark.parametrize("play, stream", [(False, False), (True, False), (False, True)])
def test_generate_audio_writes_bfloat16_output(tmp_path, monkeypatch, play, stream):
    # Exercise the player's sample conversion without opening an output device.
    monkeypatch.setattr(AudioPlayer, "start_stream", lambda self: None)
    sample_rate = 16000
    t = np.arange(1600) / sample_rate
    audio = mx.array(0.5 * np.sin(2 * np.pi * 440 * t), dtype=mx.bfloat16)
    model = SimpleNamespace(
        sample_rate=sample_rate,
        generate=lambda **kwargs: [
            SimpleNamespace(audio=audio, sample_rate=sample_rate, segment_idx=0)
        ],
    )

    assert generate_audio(
        "hello",
        model=model,
        output_path=str(tmp_path),
        file_prefix="out",
        audio_format="wav",
        play=play,
        stream=stream,
        save=True,
        verbose=False,
    )

    written, rate = read(tmp_path / "out_000.wav", dtype="int16")
    assert rate == sample_rate
    assert np.abs(written.astype(np.int32)).max() > 1000


def test_detect_speech_boundaries_includes_last_window():
    sample_rate = 16000
    wav = np.zeros(sample_rate * 2, dtype=np.float32)
    wav[8000:8160] = 0.5

    start, end = detect_speech_boundaries(
        wav, sample_rate, window_duration=0.1, energy_threshold=0.01, margin_factor=0
    )
    assert start <= 8000 and end >= 8160
    assert np.max(np.abs(wav[start:end])) == 0.5

    wav_long = np.zeros(sample_rate * 2, dtype=np.float32)
    wav_long[8000:12800] = 0.5
    s0, e0 = detect_speech_boundaries(
        wav_long,
        sample_rate,
        window_duration=0.1,
        energy_threshold=0.01,
        margin_factor=0,
    )
    assert s0 <= 8000 and e0 >= 12800
    assert 8000 - s0 == e0 - 12800


def test_spark_detect_speech_boundaries_includes_last_window():
    pytest.importorskip("soxr")
    from mlx_audio.tts.models.spark.utils.audio import (
        detect_speech_boundaries as spark_detect_speech_boundaries,
    )

    sample_rate = 16000
    wav = np.zeros(sample_rate * 2, dtype=np.float32)
    wav[8000:8160] = 0.5

    start, end = spark_detect_speech_boundaries(
        wav, sample_rate, window_duration=0.1, energy_threshold=0.01, margin_factor=0
    )
    assert start <= 8000 and end >= 8160
    assert np.max(np.abs(wav[start:end])) == 0.5
