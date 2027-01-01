# MMS ASR

MLX implementation of Meta's Massively Multilingual Speech (MMS) ASR model, supporting 1000+ languages through language-specific adapter layers on top of a shared wav2vec2 backbone.

## Available Models

| Model | Parameters | Languages | Description |
|-------|------------|-----------|-------------|
| [facebook/mms-1b-fl102](https://huggingface.co/facebook/mms-1b-fl102) | 1B | 102 | Finetuned on FLEURS |
| [facebook/mms-1b-all](https://huggingface.co/facebook/mms-1b-all) | 1B | 1162 | All supported languages |

## Python Usage

```python
from mlx_audio.stt import load

model = load("facebook/mms-1b-fl102")

result = model.generate("audio.wav")
print(result.text)
```

### Choosing a language

The model transcribes English unless you pass a language:

```python
result = model.generate("audio.wav", language="ara")
```

`language` takes the codes MMS uses, which are ISO 639-3 (`eng`, `ara`, `fra`). Common two-letter codes such as `ar` work too. A few languages have one adapter per script, for example `urd-script_arabic`. The keys of the checkpoint's `vocab.json` list every code, and an unknown one raises a `ValueError`.

The language applies to that call only, so one loaded model can transcribe several languages. MMS does not detect the language of the audio.

## CLI Usage

```bash
mlx_audio.stt.generate --model facebook/mms-1b-fl102 --audio audio.wav --output-path transcript --language ara
```

## Architecture

- Wav2Vec2 encoder with convolutional feature extractor
- Per-layer attention adapter modules for language adaptation
- CTC head with language-specific vocabulary
- Adapter weights loaded automatically from `adapter.{lang}.safetensors`
- 16kHz audio input with zero-mean unit-variance normalization
