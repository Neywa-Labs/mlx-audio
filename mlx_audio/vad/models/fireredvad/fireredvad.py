"""FireRed Stream-VAD with explicit, independent streaming states."""

# Timestamp/event semantics adapted from FireRedTeam/FireRedVAD.
# Copyright 2026 Xiaohongshu (Kaituo Xu, Wenpeng Li, Kai Huang, Kun Liu).
# Licensed under Apache-2.0; see LICENSE in this directory.

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NotRequired, Optional, SupportsFloat, TypedDict, List

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from numpy.typing import ArrayLike, NDArray

from .config import ModelConfig
from .encoder import DFSMN
from .frontend import Frontend, to_pcm
from .postprocess import StreamVadFrameResult, StreamVadPostprocessor


class SpeechTimestamp(TypedDict):
    start: int | float
    end: int | float


class DetectionSummary(TypedDict):
    duration: float
    timestamps: List[tuple[float, float]]
    wav_path: NotRequired[str]


@dataclass
class StreamingState:
    """Mutable state for one 16 kHz mono stream; do not share between streams."""

    postprocessor: StreamVadPostprocessor
    pending: NDArray[np.float32] = field(
        default_factory=lambda: np.empty(0, np.float32)
    )
    caches: Optional[List[mx.array]] = None
    finalized: bool = False
    last_result: Optional[StreamVadFrameResult] = None


@dataclass
class VADOutput:
    timestamps: List[SpeechTimestamp]
    probabilities: mx.array
    sample_rate: int


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.sample_rate = config.sample_rate
        self.model_type = config.model_type
        self.dfsmn = DFSMN(config)
        self.out = nn.Linear(config.hidden_dim, config.odim)
        self._frontend = Frontend()
        self._stream_state: Optional[StreamingState] = None

    def __call__(
        self,
        features: mx.array,
        caches: Optional[Sequence[Optional[mx.array]]] = None,
    ) -> tuple[mx.array, List[mx.array]]:
        """Normalized features (batch, frames, 80) -> probabilities and caches.

        Caches use MLX layout (batch, history, projection_dim). Evaluate returned
        arrays between calls to bound the lazy graph when using this low-level API.
        """
        if features.ndim != 3 or features.shape[-1] != self.config.idim:
            raise ValueError("Expected features of shape (batch, frames, 80)")
        if features.shape[1] == 0:
            raise ValueError("At least one feature frame is required")
        features, caches = self.dfsmn(features, caches)
        return mx.sigmoid(self.out(features)), caches

    @staticmethod
    def post_load_hook(model: "Model", model_path: str | Path) -> "Model":
        path = Path(model_path) / "cmvn.json"
        with path.open() as f:
            cmvn = json.load(f)
        model._frontend = Frontend(cmvn["mean"], cmvn["inverse_std"])
        return model

    def initial_state(self) -> StreamingState:
        c = self.config
        return StreamingState(
            StreamVadPostprocessor(
                c.smooth_window_size,
                c.speech_threshold,
                c.pad_start_frame,
                c.min_speech_frame,
                c.max_speech_frame,
                c.min_silence_frame,
            )
        )

    def reset(self):
        """Reset the state used by detect_chunk."""
        self._stream_state = None

    def _infer_chunk(
        self, pcm: NDArray[np.float32], state: StreamingState
    ) -> NDArray[np.float32]:
        if state.finalized:
            raise ValueError("Stream is finalized; create a new initial_state()")
        pending = np.concatenate([state.pending, pcm])
        count = max(0, 1 + (len(pending) - 400) // 160)
        outputs = []
        # Limit both feature extraction and network graphs for large inputs.
        for start in range(0, count, self.config.chunk_max_frame):
            end = min(count, start + self.config.chunk_max_frame)
            features = self._frontend(pending[start * 160 : (end - 1) * 160 + 400])
            probabilities, caches = self(features[None], state.caches)
            mx.eval(probabilities, caches)
            state.caches = caches
            outputs.append(np.array(probabilities).reshape(-1))
        # Copy to release storage backing a large input chunk.
        state.pending = pending[count * 160 :].copy()
        return np.concatenate(outputs) if outputs else np.empty(0, np.float32)

    @staticmethod
    def _process(
        probabilities: Iterable[SupportsFloat], state: StreamingState
    ) -> List[StreamVadFrameResult]:
        results = [state.postprocessor.process_one_frame(p) for p in probabilities]
        if results:
            state.last_result = results[-1]
        return results

    def feed(
        self,
        chunk: ArrayLike | mx.array,
        state: Optional[StreamingState] = None,
        sample_rate: int = 16000,
    ) -> tuple[List[StreamVadFrameResult], StreamingState]:
        """Return (frame_results, state) for an arbitrary-size audio chunk.

        Float audio is normalized to [-1, 1]; int16 audio is PCM. The first result
        needs 400 samples (25 ms), then each 160 samples (10 ms) adds one result.
        Streaming input must already be mono at 16 kHz.
        """
        if sample_rate != self.sample_rate:
            raise ValueError(
                "Streaming input must be 16000 Hz; resample before feeding"
            )
        pcm = to_pcm(chunk)
        state = self.initial_state() if state is None else state
        return self._process(self._infer_chunk(pcm, state), state), state

    def detect_chunk(
        self, audio_chunk: ArrayLike | mx.array, sample_rate: int = 16000
    ) -> List[StreamVadFrameResult]:
        """Stateful convenience API. Call reset() before starting a new stream."""
        results, self._stream_state = self.feed(
            audio_chunk, self._stream_state, sample_rate
        )
        return results

    def flush(
        self, state: Optional[StreamingState] = None
    ) -> List[StreamVadFrameResult]:
        """Close an active segment at the last complete frame; discard partial audio.

        Returns zero or one end event. Call once after the final chunk. This does
        not synthesize silence or add a feature frame. Repeated flushes are empty.
        """
        state = self._stream_state if state is None else state
        if state is None or state.finalized:
            return []
        state.finalized = True
        state.pending = np.empty(0, np.float32)
        state.caches = None
        post = state.postprocessor
        if post.last_speech_start_frame == -1:
            return []
        last = state.last_result
        result = StreamVadFrameResult(
            frame_idx=post.frame_cnt,
            is_speech=last.is_speech,
            raw_prob=last.raw_prob,
            smoothed_prob=last.smoothed_prob,
            is_speech_end=True,
            speech_start_frame=post.last_speech_start_frame,
            speech_end_frame=post.frame_cnt,
        )
        post.last_speech_start_frame = -1
        return [result]

    def _prepare_audio(
        self, audio: str | Path | ArrayLike | mx.array, sample_rate: Optional[int]
    ) -> NDArray[np.float32]:
        if isinstance(audio, (str, Path)):
            from mlx_audio.audio_io import read

            audio, sample_rate = read(str(audio), dtype="float32")
            if audio.ndim == 2:
                audio = np.mean(audio, axis=-1)
        sample_rate = self.sample_rate if sample_rate is None else sample_rate
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        pcm = to_pcm(audio)
        if sample_rate != self.sample_rate:
            from mlx_audio.utils import resample_audio

            pcm = resample_audio(pcm, sample_rate, self.sample_rate)
        return pcm

    def _detect(
        self, audio: str | Path | ArrayLike | mx.array, sample_rate: Optional[int]
    ) -> tuple[List[StreamVadFrameResult], NDArray[np.float32], int]:
        pcm = self._prepare_audio(audio, sample_rate)
        state = self.initial_state()
        probabilities = self._infer_chunk(pcm, state)
        results = self._process(probabilities, state)
        return results, probabilities, len(pcm)

    @staticmethod
    def results_to_timestamps(
        results: Iterable[StreamVadFrameResult],
    ) -> List[tuple[float, float]]:
        """Convert 1-based frame events to (start, end) seconds, as in FireRedVAD."""
        timestamps = []
        start = None
        last_frame = 0
        for result in results:
            last_frame = result.frame_idx
            if result.is_speech_start:
                start = max(0, result.speech_start_frame - 1)
            if result.is_speech_end and start is not None:
                timestamps.append(
                    (start / 100, max(0, result.speech_end_frame - 1) / 100)
                )
                start = None
        if start is not None:
            timestamps.append((start / 100, max(0, last_frame - 1) / 100))
        return timestamps

    def detect_full(
        self,
        audio: str | Path | ArrayLike | mx.array,
        sample_rate: Optional[int] = None,
    ) -> tuple[List[StreamVadFrameResult], DetectionSummary]:
        """Return (frame_results, {duration, timestamps[, wav_path]}) in upstream format.

        Uses an independent state and preserves context across internal chunks.
        Timestamps are seconds on the 10 ms frame grid; incomplete end windows
        are discarded, following Kaldi snip_edges=True.
        """
        results, _, samples = self._detect(audio, sample_rate)
        output: DetectionSummary = {
            "duration": round(samples / self.sample_rate, 3),
            "timestamps": self.results_to_timestamps(results),
        }
        if isinstance(audio, (str, Path)):
            output["wav_path"] = str(audio)
        return results, output

    def predict_proba(
        self,
        audio: str | Path | ArrayLike | mx.array,
        sample_rate: Optional[int] = None,
    ) -> mx.array:
        """Return unrounded probabilities, one per complete 10 ms feature frame."""
        _, probabilities, _ = self._detect(audio, sample_rate)
        return mx.array(probabilities)

    def generate(
        self,
        audio: str | Path | ArrayLike | mx.array,
        sample_rate: Optional[int] = None,
        return_seconds: bool = False,
    ) -> VADOutput:
        results, probabilities, samples = self._detect(audio, sample_rate)
        timestamps = self.results_to_timestamps(results)
        scale = 1 if return_seconds else self.sample_rate
        return VADOutput(
            timestamps=[
                {
                    "start": s if return_seconds else min(samples, round(s * scale)),
                    "end": e if return_seconds else min(samples, round(e * scale)),
                }
                for s, e in timestamps
            ],
            probabilities=mx.array(probabilities),
            sample_rate=self.sample_rate,
        )

    def get_speech_timestamps(
        self,
        audio: str | Path | ArrayLike | mx.array,
        sample_rate: Optional[int] = None,
        return_seconds: bool = False,
    ) -> List[SpeechTimestamp]:
        return self.generate(audio, sample_rate, return_seconds).timestamps
