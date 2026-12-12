"""Native MLX Kaldi fbank: 25 ms Povey windows, 10 ms hop, snip_edges=True."""

from __future__ import annotations

from typing import Optional

import mlx.core as mx
import numpy as np
from numpy.typing import ArrayLike, NDArray

from mlx_audio.dsp import get_mel_banks_kaldi


class Frontend:
    frame_length = 400
    frame_shift = 160

    def __init__(
        self,
        mean: Optional[ArrayLike | mx.array] = None,
        inverse_std: Optional[ArrayLike | mx.array] = None,
    ):
        self.mean = mx.array(np.zeros(80) if mean is None else mean, mx.float32)
        self.inverse_std = mx.array(
            np.ones(80) if inverse_std is None else inverse_std, mx.float32
        )
        if self.mean.shape != (80,) or self.inverse_std.shape != (80,):
            raise ValueError("CMVN mean and inverse_std must each contain 80 values")
        if (
            not np.all(np.isfinite(np.array(self.mean)))
            or not np.all(np.isfinite(np.array(self.inverse_std)))
            or np.any(np.array(self.inverse_std) <= 0)
        ):
            raise ValueError(
                "CMVN must be finite with positive inverse standard deviations"
            )
        n = mx.arange(self.frame_length, dtype=mx.float32)
        self.window = (0.5 - 0.5 * mx.cos(2 * mx.pi * n / 399)) ** 0.85
        mel, _ = get_mel_banks_kaldi(80, 512, 16000.0, 20.0, 0.0)
        self.mel = mx.pad(mel, [(0, 0), (0, 1)])
        mx.eval(self.mean, self.inverse_std, self.window, self.mel)

    def __call__(self, pcm: np.ndarray) -> mx.array:
        """Extract complete frames from mono samples in the int16 amplitude range."""
        count = max(0, 1 + (len(pcm) - self.frame_length) // self.frame_shift)
        if count == 0:
            return mx.zeros((0, 80))
        waveform = mx.array(pcm, mx.float32)
        indices = mx.arange(count)[:, None] * self.frame_shift + mx.arange(400)
        frames = waveform[indices]
        frames = frames - mx.mean(frames, axis=-1, keepdims=True)
        # Kaldi replicates the first sample before preemphasis.
        frames = mx.concatenate(
            [frames[:, :1] * 0.03, frames[:, 1:] - 0.97 * frames[:, :-1]], axis=1
        )
        spectrum = mx.abs(mx.fft.rfft(frames * self.window, n=512, axis=-1)) ** 2
        features = mx.log(mx.maximum(spectrum @ self.mel.T, np.finfo(np.float32).eps))
        return (features - self.mean) * self.inverse_std


def to_pcm(audio: ArrayLike | mx.array) -> NDArray[np.float32]:
    """Accept normalized floating point or signed 16-bit PCM mono audio."""
    array = np.asarray(audio)
    if array.ndim != 1:
        raise ValueError(
            f"Expected mono audio with shape (samples,), got {array.shape}"
        )
    if array.dtype == np.int16:
        return array.astype(np.float32)
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError("Audio must be normalized floating point or int16 PCM")
    if not np.all(np.isfinite(array)) or np.any(np.abs(array) > 1):
        raise ValueError("Floating point audio must be finite and in [-1, 1]")
    return array.astype(np.float32) * 32768.0
