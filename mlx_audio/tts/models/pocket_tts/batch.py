"""Static batches of independent Phonon utterances."""

import math
import time
from collections import deque
from dataclasses import dataclass, field

import mlx.core as mx

from mlx_audio.tts.models.base import BatchGenerationResult

from .conditioners import TokenizedText
from .pocket_tts import (
    _AudioChunkBuffer,
    _AudioPrompt,
    _format_duration,
    _SamplingParams,
    _Sentence,
    _Speaker,
)


@dataclass(slots=True)
class _Request:
    index: int
    text: str
    voice: str | None
    ref_audio: str | mx.array | None
    sampling: _SamplingParams
    sentences: deque[_Sentence] = field(default_factory=deque)
    source: _AudioPrompt | _Speaker | None = None
    speaker: _Speaker | None = None
    buffer: _AudioChunkBuffer | None = None
    finished: bool = False
    token_count: int = field(init=False)

    def __post_init__(self):
        self.token_count = len(self.text.split())

    @property
    def sentence(self):
        return self.sentences[0]

    @property
    def prompt_length(self):
        return self.sentence.prompt.shape[1] + self.speaker.length


def _prefill(pipeline, rows, capacity):
    # Right padding is invisible to causal attention. Each decoder row
    # resumes at its real text length, including its own speaker prefix.
    tokens = [row.sentence.prompt for row in rows]
    prefixes = [row.speaker.prefix for row in rows]
    lengths = [x.shape[1] for x in tokens]
    offsets = {row.speaker.length for row in rows}

    def embed(ids):
        return pipeline.conditioner(TokenizedText(ids)).astype(mx.float32)

    # Very short prompts use a different attention implementation. Preserve
    # their exact shape and never pad between different speaker prefixes.
    if len(offsets) != 1 or min(lengths) <= 8:
        caches = [
            pipeline.prefill(embed(x), capacity, p) for x, p in zip(tokens, prefixes)
        ]
        return [mx.concatenate(layer, axis=0) for layer in zip(*caches)]

    # MLX can change FP32 accumulation order at 512 flattened tokens.
    # Limit the prompt projections only. All rows still decode together.
    width = max(lengths)
    group = max(1, 511 // width)
    if len(rows) > group:
        caches = [
            _prefill(pipeline, rows[i : i + group], capacity)
            for i in range(0, len(rows), group)
        ]
        return [mx.concatenate(layer) for layer in zip(*caches)]

    def combine(parts):
        if all(x is parts[0] for x in parts):
            return mx.broadcast_to(parts[0], (len(parts), *parts[0].shape[1:]))
        return mx.concatenate(parts, axis=0)

    prefix = tuple(
        tuple(combine(pair) for pair in zip(*layer)) for layer in zip(*prefixes)
    )
    ids = mx.concatenate(
        [
            mx.pad(x, [(0, 0), (0, width - n)]) if n < width else x
            for x, n in zip(tokens, lengths)
        ]
    )
    return pipeline.prefill(embed(ids), capacity, prefix)


def _packets(model, pipeline, rows):
    from .phonon import _TILE_FRAMES, _capacity, _condition

    conditions, controls, noises = [], [], []
    size = len(rows)
    limit = max(row.sentence.limit for row in rows)
    capacity = _capacity(max(row.prompt_length + row.sentence.limit for row in rows))
    cache = _prefill(pipeline, rows, capacity)
    for row in rows:
        s = row.sentence
        conditions.append(_condition(model, row.speaker.embedding))
        controls.append(
            [0, row.prompt_length, s.limit, s.tail, row.sampling.eos_threshold]
        )
        # Each row consumes one independent random draw. Padding after the
        # draw keeps the samples independent of other rows' lengths and EOS.
        noises.append(
            mx.pad(mx.random.normal((s.limit, 32)), [(0, limit - s.limit), (0, 0)])
        )
    std = mx.array([math.sqrt(row.sampling.temperature) for row in rows], mx.float32)
    noise = mx.stack(noises) * std[:, None, None]
    cond = mx.stack(conditions)
    ctl = mx.array(controls, mx.float32)
    raw = mx.broadcast_to(pipeline.bos, (size, 32))
    previous = mx.broadcast_to(pipeline.silence, (size, 32))
    state = [mx.broadcast_to(x, (size,) + x.shape) for x in pipeline.empty]
    mx.async_eval(cache, noise, cond, ctl)
    # A decoded frame needs 1,920 x 32 FP32 values before the final
    # convolution. Aim for at most 256 frames (60 MiB) per activation,
    # retaining at least one four-step tile for large batches.
    tile = _TILE_FRAMES
    group = min(pipeline.count, max(1, 256 // (size * tile)) * tile)
    start = 0
    while start < limit:
        count = 1 if start == 0 else group
        pcm, ctl, raw, previous, cache, state = pipeline.batch_block(
            cond, noise, ctl, raw, previous, cache, state, count
        )
        mx.eval(pcm, state, ctl, cache, raw, previous)
        stops = [int(x) for x in ctl[:, 2].tolist()]
        yield start, pcm, stops
        start += count
        limit = max(stops)


def _prepare_batch(model, requests, tail, verbose, kwargs):
    # A single row and sampling overrides use the single-request decoder.
    if (
        len(requests) == 1
        or not model._can_accelerate()
        or kwargs.get("noise_clamp") is not None
        or kwargs.get("lsd_decode_steps") not in (None, 1)
        or kwargs.get("eos_threshold") is not None
    ):
        return None
    for req in requests:
        req.sentences.extend(model._sentences(req.text, tail))
        if any(not s.supported for s in req.sentences):
            return None

    # A rejected batch must not wait for compilation or prefill speculative
    # speaker caches. Keep any loaded prompts for the serial requests.
    defaults = {}
    for req in requests:
        req.source = model._resolve_speaker(
            req.voice, req.ref_audio, verbose, defaults=defaults
        )
        if not req.source.supported:
            return None

    job = model._ensure_phonon_warmup()
    pipeline = job.pipeline or job.wait()
    if pipeline is None:
        return None
    for req in requests:
        req.speaker = model._prepare_speaker(req.source, pipeline)
        # Only explicit audio prompts consume prefill draws in a true batch.
        if req.speaker.prefix and req.speaker.default_key is None:
            mx.random.normal((1, model.flow_lm.ldim))
        req.source = None
    return pipeline


def _normalize_inputs(model, texts, voices, ref_audios, temperature, kwargs):
    if isinstance(texts, str):
        raise TypeError("Pass a list of strings to batch_generate.")
    n = len(texts)
    if voices is None:
        voices = [None] * n
    if ref_audios is None:
        ref_audios = [None] * n
    if (
        isinstance(voices, str)
        or isinstance(ref_audios, str)
        or len(voices) != n
        or len(ref_audios) != n
    ):
        raise ValueError("voices and ref_audios must have the same length as texts.")
    if isinstance(temperature, (list, tuple)):
        temperatures = list(temperature)
        if len(temperatures) != n:
            raise ValueError("temperature must have the same length as texts.")
    else:
        temperatures = [model.temp if temperature is None else temperature] * n
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Each prompt must be a nonempty string.")
    return [
        _Request(i, text, voice, ref, model._sampling_params(temp, **kwargs))
        for i, (text, voice, ref, temp) in enumerate(
            zip(texts, voices, ref_audios, temperatures)
        )
    ]


def generate(
    model,
    texts,
    voices,
    ref_audios,
    temperature,
    stream,
    streaming_interval,
    frames_after_eos,
    verbose,
    kwargs,
):
    requests = _normalize_inputs(model, texts, voices, ref_audios, temperature, kwargs)
    if not requests:
        return
    start = time.perf_counter()
    rate = model.sample_rate

    def result(req, audio, final):
        return BatchGenerationResult(
            audio=audio,
            sequence_idx=req.index,
            samples=audio.size,
            sample_rate=rate,
            token_count=req.token_count,
            audio_duration=_format_duration(audio.size / rate),
            processing_time_seconds=time.perf_counter() - start,
            peak_memory_usage=mx.get_peak_memory() / 1e9,
            is_streaming_chunk=stream,
            is_final_chunk=final,
        )

    pipeline = _prepare_batch(model, requests, frames_after_eos, verbose, kwargs)
    if pipeline is None:
        for req in requests:
            source = req.source
            if source is None:
                source = model._resolve_speaker(req.voice, req.ref_audio, verbose)
            for part in model._generate_request(
                req.text,
                source,
                req.sampling,
                stream,
                streaming_interval,
                frames_after_eos,
            ):
                yield BatchGenerationResult(
                    audio=part.audio,
                    sequence_idx=req.index,
                    samples=part.samples,
                    sample_rate=part.sample_rate,
                    token_count=part.token_count,
                    audio_duration=part.audio_duration,
                    processing_time_seconds=part.processing_time_seconds,
                    peak_memory_usage=part.peak_memory_usage,
                    is_streaming_chunk=part.is_streaming_chunk,
                    is_final_chunk=not stream or part.is_final_chunk,
                )

        return

    for req in requests:
        req.buffer = _AudioChunkBuffer(rate, streaming_interval if stream else None)

    active = [req for req in requests if req.sentences]
    while active:
        for offset, pcm, stops in _packets(model, pipeline, active):
            for i, (req, stop) in enumerate(zip(active, stops, strict=True)):
                if req.finished:
                    continue
                count = min(pcm.shape[1], stop - offset)
                if count > 0:
                    audio = pcm[i, :count].reshape(-1)
                    if not stream:
                        req.buffer.push(audio)
                        continue
                    for frame in mx.split(audio, count):
                        chunk = req.buffer.push(frame)
                        if chunk is not None:
                            yield result(req, chunk, False)
                # EOS may fall at the first position of a new block.
                # Deliver each final marker once, even for an empty tail.
                if stream and stop <= offset + pcm.shape[1] and len(req.sentences) == 1:
                    req.finished = True
                    yield result(req, req.buffer.flush(), True)
        for req in active:
            req.sentences.popleft()
        active = [req for req in active if req.sentences]
    if not stream:
        for req in requests:
            yield result(req, req.buffer.flush(), True)
