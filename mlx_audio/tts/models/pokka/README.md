# Pokka 1.1 (Pure MLX)

Pure-MLX port of [Pokka 1.1](https://github.com/bgub/pokka) (`bgub/pokka`, Apache-2.0):
multilingual Prefix-LM + 1-step LSD flow matching + bounded-lookahead Vocos-iSTFT + Mimi voice encoder.

## Supported Variants

- **Pokka 1.1 Q8 (`pokka-q8`, 421M, 25 languages)**: `en`, `cs`, `es`, `ar`, `ru`, `fr`, `pt`, `de`, `it`, `zh`, `ja`, `ko`, `hi`, `tr`, `id`, `pl`, `nl`, `vi`, `fa`, `uk`, `yue`, `sv`, `ur`, `th`, `bn` + 40 studio preset voices + zero-shot voice cloning.
- **Pokka 1.1 Mini Q8 (`pokka-mini-q8`, 91M, 15 languages)**: ultra-fast edge variant with voice cloning.

## Usage

```python
from mlx_audio.tts import load

model = load("/path/to/bgub/pokka/pokka-q8")
for result in model.generate("Hello from Pokka on Apple Silicon.", lang_code="en", voice="en-us-f"):
    audio = result.audio  # 24 kHz float32 mx.array
```

Zero-shot voice cloning:

```python
for result in model.generate(
    "This is cloned directly through the pure-MLX Mimi encoder.",
    lang_code="en",
    ref_audio="reference.wav",
):
    audio = result.audio
```
