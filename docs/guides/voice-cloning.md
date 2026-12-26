# Voice Cloning

Several MLX Audio models can clone a speaker's voice from a short reference audio sample. This guide covers the supported models and how to use them.

## Overview

| Model | Method | Reference Audio Required | Notes |
|-------|--------|--------------------------|-------|
| **CSM / MisoTTS** | `--ref_audio` CLI / `ref_audio` kwarg | Yes (WAV) | Sesame-style conversational speech models |
| **Qwen3-TTS Base** | `ref_audio` + `ref_text` kwargs | Yes | Include the full transcript for in-context cloning |
| **OmniVoice** | `ref_audio` + `ref_text` kwargs | Yes (WAV) + transcript recommended | 646+ language zero-shot cloning, best with prompt preprocessing |
| **Spark** | `ref_audio` kwarg | Yes | SparkTTS voice cloning |
| **Chatterbox** | `ref_audio` kwarg | Yes | Expressive multilingual TTS |
| **OuteTTS** | `ref_audio` kwarg | Yes | Efficient TTS with cloning |
| **Ming Omni TTS** | `ref_audio` kwarg | Yes | Multimodal with voice cloning |

## CSM (Conversational Speech Model)

CSM is the simplest path to voice cloning. Provide a WAV file of the target voice and CSM will match it:

### CLI

```bash
mlx_audio.tts.generate \
    --model mlx-community/csm-1b \
    --text "Hello from Sesame." \
    --ref_audio ./reference_voice.wav \
    --play
```

### Python

```python
from mlx_audio.tts.utils import load_model
from mlx_audio.utils import load_audio

model = load_model("mlx-community/csm-1b")

for result in model.generate(
    text="Hello from Sesame.",
    ref_audio="./reference_voice.wav",
):
    audio = result.audio
```

!!! tip "Automatic transcription"
    If you do not provide `--ref_text`, MLX Audio will automatically transcribe the reference audio using a Whisper model. You can specify which STT model to use with `--stt_model`.

## Qwen3-TTS

Choose a [Qwen3-TTS variant](../models/tts/qwen3-tts.md#model-variants) based on how you want to control the voice.

| Goal | Variant | Python method | Voice controls |
|------|---------|---------------|----------------|
| Clone a recorded speaker | Base | `generate()` | One `ref_audio` clip and its matching `ref_text` |
| Direct a preset speaker's delivery | CustomVoice | `generate_custom_voice()` | `speaker` and optional `instruct` (1.7B only) |
| Describe a new voice | VoiceDesign | `generate_voice_design()` | `instruct` |

### Base: Clone a recorded speaker

Record yourself saying “The rain stopped just before noon. We took the long way home.” Save just those two sentences as `reference.wav`. Set `ref_text` to the full transcript. A file path is treated as literal text. Use `text` for the new words you want to hear.

```python
from mlx_audio.tts.utils import load_model

model = load_model("mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16")
results = list(model.generate(
    text="By the time we got home, the sun was out.",
    ref_audio="reference.wav",
    ref_text="The rain stopped just before noon. We took the long way home.",
))
audio = results[0].audio
```

!!! warning "Keep the clip and transcript in sync"
    A partial transcript can cause unusually long or repetitive output. If you trim the clip to the first sentence, also shorten `ref_text` to `"The rain stopped just before noon."`.

With a speech tokenizer that has an encoder, Base uses the clip and transcript for in-context learning (ICL). If you omit `ref_text` in a direct `model.generate()` call, Base can use the speaker encoder to extract a speaker embedding from the clip. It does not run Whisper.

Base has no preset voices. Passing `voice` or `instruct` with `ref_audio` raises `ValueError`. For an expressive clone, record the reference in the style you want.

### CustomVoice: Direct a preset speaker

Choose a [preset speaker](../models/tts/qwen3-tts.md#available-speakers) such as `Ryan` or `Aiden` with `speaker` (`--voice` on the CLI). Use the 1.7B model for emotion or style instructions. The 0.6B model ignores `instruct`. CustomVoice and VoiceDesign do not support reference cloning.

```python
from mlx_audio.tts.utils import load_model

model = load_model("mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16")
results = list(model.generate_custom_voice(
    text="I'm so excited to meet you!",
    speaker="Ryan",
    language="English",
    instruct="Speak with a bright, excited tone.",
))
audio = results[0].audio
```

### VoiceDesign: Describe a new voice

Describe the speaker and delivery in `instruct` without choosing a preset or supplying audio.

```python
from mlx_audio.tts.utils import load_model

model = load_model("mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16")
results = list(model.generate_voice_design(
    text="Welcome back. It's good to see you.",
    language="English",
    instruct="A warm, low-pitched voice with a gentle, unhurried delivery.",
))
audio = results[0].audio
```

## Ming Omni TTS

Ming Omni TTS supports voice cloning and style control:

```bash
mlx_audio.tts.generate \
    --model mlx-community/Ming-omni-tts-16.8B-A3B-bf16 \
    --text "This is a Ming Omni voice cloning test." \
    --ref_audio ./reference_voice.wav \
    --lang_code en \
    --verbose
```

See the [Ming Omni TTS model page](../models/tts/index.md) for detailed cookbook examples.

## Best Practices

### Preparing Reference Audio

!!! warning "Quality matters"
    The quality of your cloned voice depends heavily on the reference audio.

- **Duration** -- 5 to 15 seconds of clean speech works best. Very short clips lack enough speaker information; very long clips may confuse the model.
- **Format** -- Use WAV at 16 kHz or higher. The library will resample automatically, but starting with a good sample rate avoids artifacts.
- **Noise** -- Record in a quiet environment. Background noise will be cloned along with the voice. Consider using MossFormer2 or DeepFilterNet to enhance noisy recordings first.
- **Content** -- Natural, conversational speech produces the best results. Avoid whispering or shouting unless that is the target style.

### Providing Reference Text

For Qwen3-TTS Base, the CLI and the Python `generate_audio()` wrapper transcribe the clip when you supply `ref_audio` without `ref_text` and an STT model is configured. The default is Whisper large-v3-turbo. This example uses Whisper tiny with the same `reference.wav` as above.

```bash
mlx_audio.tts.generate \
    --model mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16 \
    --text "Cloned speech output." \
    --ref_audio reference.wav \
    --stt_model mlx-community/whisper-tiny-asr-fp16
```

To skip transcription and ensure an exact match, pass `--ref_text "The rain stopped just before noon. We took the long way home."` for the full clip.

## OmniVoice

OmniVoice supports multilingual zero-shot voice cloning with a HiggsAudioV2 acoustic tokenizer and iterative masked generation.

!!! warning "ref_text must match preprocessed audio"
    OmniVoice preprocessing removes silence and trims the reference clip. If you transcribe the **original** file, the ASR transcript may be longer than the preprocessed audio, causing the extra text to leak into generation. Always transcribe the **preprocessed** audio, not the raw recording. See `examples/omnivoice_clone_demo.py` for the correct workflow.

```python
from mlx_audio.tts.utils import load_model as load_tts
from mlx_audio.tts.models.omnivoice.utils import create_voice_clone_prompt
from mlx_audio.stt.utils import load_model as load_stt
from mlx_audio.audio_io import write as audio_write
import mlx.core as mx, numpy as np, tempfile, os

tts = load_tts("mlx-community/OmniVoice-bf16")

# Preprocess → encode → decode → transcribe (matches original pipeline)
ref_tokens = create_voice_clone_prompt("reference.wav", tokenizer=tts.audio_tokenizer)
mx.eval(ref_tokens)

preprocessed = np.array(tts.audio_tokenizer.decode(ref_tokens).astype(mx.float32))
tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
audio_write(tmp.name, preprocessed, 24000); tmp.close()

ref_text = load_stt("mlx-community/Qwen3-ASR-0.6B-8bit").generate(tmp.name).text
os.unlink(tmp.name)

results = list(tts.generate(
    text="Hello from OmniVoice.",
    language="english",
    ref_tokens=ref_tokens,
    ref_text=ref_text,
))

audio_write("output.wav", np.array(results[0].audio), results[0].sample_rate)
```

### OmniVoice-specific notes

- **Reference text is required for stable cloning.** Without it, output quality degrades significantly — garbled speech, wrong language, or missing words.
- **Transcribe after preprocessing, not before.** The original k2-fsa/OmniVoice runs Whisper on audio after silence removal. This demo replicates that approach.
- **Prompt preprocessing matters.** MLX Audio mirrors the original Python pipeline with RMS normalization, silence removal, trimming at silence gaps, and torchaudio-compatible resampling before reference encoding.
- **Best reference length:** roughly 5–15 seconds of actual speech after silence trimming.
- **Supported inline controls:** nonverbal tags such as `[laughter]`, `[sigh]`, and pronunciation overrides for English CMU dictionary forms and Chinese pinyin forms.

### Example: English CMU pronunciation control

```python
results = list(model.generate(
    text="He plays the [B EY1 S] guitar while catching a [B AE1 S] fish.",
    language="english",
))
```

### Example: Nonverbal tags

```python
results = list(model.generate(
    text="I just heard the funniest joke [laughter] that was incredible.",
    language="english",
))
```

### Combining Cloning with Streaming

Voice cloning and streaming work together. Add `--stream` to any cloning command:

```bash
mlx_audio.tts.generate \
    --model mlx-community/csm-1b \
    --text "Streaming with a cloned voice." \
    --ref_audio reference.wav \
    --stream
```
