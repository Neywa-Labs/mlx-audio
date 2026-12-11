# FireRed Stream-VAD

Native MLX port of the causal DFSMN in [FireRedVAD](https://github.com/FireRedTeam/FireRedVAD),
using the official [Stream-VAD checkpoint](https://huggingface.co/FireRedTeam/FireRedVAD/tree/main/Stream-VAD).
The released model has 567,937 parameters, eight memory layers and no lookahead.
Only Stream-VAD is supported; non-streaming VAD and AED checkpoints are rejected.

## Convert and load

Conversion needs the optional `torch` and `kaldiio` packages. Inference needs only
mlx-audio's core dependencies; it does not import PyTorch or Kaldi extensions.

```bash
uv pip install "torch>=2.6" kaldiio
uv run --no-sync python -m mlx_audio.vad.models.fireredvad.convert \
    --model-dir /path/to/FireRedVAD/Stream-VAD \
    --output-dir ./fireredvad-mlx
```

The converter reads `model.pth.tar` and `cmvn.ark`, validates all weight shapes,
and writes `model.safetensors`, `config.json`, `cmvn.json`, README and license.
Keep the CMVN file with the weights. Conversion preserves float32 precision.

```python
from mlx_audio.vad import load

model = load("./fireredvad-mlx", strict=True)
result = model.generate("speech.wav", return_seconds=True)
print(result.timestamps)     # [{"start": 0.28, "end": 1.83}, ...]
print(result.probabilities)  # unrounded probabilities, one per complete frame

frames, summary = model.detect_full("speech.wav")
print(summary)              # {"dur": ..., "timestamps": [(start_s, end_s), ...], ...}
```

`generate()` and `get_speech_timestamps()` return sample indices by default;
`return_seconds=True` selects seconds. `detect_full()` always uses seconds.
File input is downmixed and resampled to 16 kHz. Array input must be mono:
normalized floating point in `[-1, 1]`, or signed int16 PCM. Pass `sample_rate`
for arrays at another rate. All returned sample indices refer to 16 kHz audio.

## Live streaming

Feed contiguous, non-overlapping mono chunks at **16 kHz**. Chunk lengths may vary,
including chunks shorter than a frame. The frontend retains unfinished windows;
the network retains a bounded history per layer. The first probability needs
400 samples (25 ms); each subsequent 160 samples (10 ms) adds one probability.

```python
state = model.initial_state()
for chunk in microphone_chunks():
    frames, state = model.feed(chunk, state, sample_rate=16000)
    for frame in frames:
        if frame.is_speech_start:
            print("start", (frame.speech_start_frame - 1) / 100)
        if frame.is_speech_end:
            print("end", (frame.speech_end_frame - 1) / 100)

for frame in model.flush(state):
    print("final end", (frame.speech_end_frame - 1) / 100)
```

Each `initial_state()` is independent. `feed()` mutates and returns that state;
create a new state for a new stream. `flush()` closes an active segment at the
last complete frame, discards the unfinished window and releases caches. It is
idempotent; feeding a finalized state raises an error. End events from `flush()`
reuse the final frame index and do not represent new predictions.

Alternatively, `detect_chunk(chunk)` manages one internal stream; call `reset()`
between streams and `flush()` at its end. Whole-file methods use independent
states and do not disturb an ongoing stream.

## Detection settings

Configure `model.config` before creating a state:

| Setting | Default | Meaning |
|---|---:|---|
| `speech_threshold` | 0.5 | Threshold after probability smoothing |
| `smooth_window_size` | 5 | Causal averaging window in frames |
| `pad_start_frame` | 5 | Start padding (at least the smoothing window) |
| `min_speech_frame` | 8 | Consecutive positive frames to confirm speech |
| `min_silence_frame` | 20 | Consecutive negative frames to end speech |
| `max_speech_frame` | 2000 | Split continuous speech after about 20 s |
| `chunk_max_frame` | 30000 | Internal processing limit; caches persist across chunks |

A frame step is 10 ms. Frame indices are 1-based, matching upstream, and
reported event probabilities are rounded to three decimals. `predict_proba()`
and `generate().probabilities` retain full precision. Timing follows the
upstream frame grid: a frame at index `i` maps to `(i - 1) * 0.01` seconds.
Incomplete final windows are discarded (`snip_edges=True`); no silence is added.
Smoothing and minimum durations introduce additional event confirmation latency.

Unlike the upstream chunk wrapper, overlapping feature windows are preserved
across calls. Whole-file inference also preserves network caches across its
internal processing limit. One-frame speech and silence minima are handled immediately.

## Validation

```bash
uv run --no-sync pytest mlx_audio/vad/tests/test_fireredvad.py
```

Optional reference/real-weight tests require `torch`, `kaldiio`,
`kaldi-native-fbank`, an upstream checkout, and a local Stream-VAD directory:

```bash
FIREREDVAD_SOURCE=/path/to/FireRedVAD \
FIREREDVAD_MODEL=/path/to/FireRedVAD/Stream-VAD \
uv run --no-sync pytest mlx_audio/vad/tests/test_fireredvad.py
```

The port adapts upstream network and postprocessing code from commit
`c30ec49e8cc69642b0ee65362eba11b9d11c6e54`.
Copyright 2026 Xiaohongshu (Kaituo Xu, Wenpeng Li, Kai Huang, Kun Liu).
Adapted code is licensed under Apache-2.0; see [upstream license](https://github.com/FireRedTeam/FireRedVAD/blob/main/LICENSE).
