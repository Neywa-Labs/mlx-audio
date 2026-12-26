# Kokoro

Kokoro is a fast, lightweight (82M parameter) multilingual TTS model with 54 built-in voice presets. It delivers high-quality speech synthesis with minimal resource usage, making it ideal for quick generation tasks on Apple Silicon.

## Model Variants

| Model | Format | HuggingFace |
|-------|--------|-------------|
| `mlx-community/Kokoro-82M-bf16` | bfloat16 | [:octicons-link-external-16: Model Card](https://huggingface.co/mlx-community/Kokoro-82M-bf16) |

## Installation

Misaki is optional for MLX-Audio. Kokoro loads the Misaki module for the
selected language when you create a pipeline. The base `misaki` package alone
doesn't install the language dependencies. Each extra includes the base package.

To enable both Mandarin and Japanese, choose one of the following setups.
Keep the quotes so zsh treats the brackets literally.

**Activated Python virtual environment**

```bash
python -m pip install mlx-audio 'misaki[zh,ja]'
python -m unidic download
```

**uv tool**

```bash
uv tool install --with 'misaki[zh,ja]' mlx-audio
"$(uv tool dir)/mlx-audio/bin/python" -m unidic download
```

The `--with` option installs Misaki inside the isolated tool environment.
Japanese needs the UniDic dictionary once per environment. For Mandarin only,
use `'misaki[zh]'` and skip the dictionary download. For Japanese only, use
`'misaki[ja]'` and keep the download step.

## Usage

Use `--lang_code z --voice zf_xiaobei` for Mandarin or
`--lang_code j --voice jf_alpha` for Japanese. The English examples below
require `'misaki[en]'`.

=== "CLI"

    ```bash
    # Basic generation (American English)
    mlx_audio.tts.generate \
        --model mlx-community/Kokoro-82M-bf16 \
        --text "Hello, world!" \
        --lang_code a

    # Choose a voice and adjust speed
    mlx_audio.tts.generate \
        --model mlx-community/Kokoro-82M-bf16 \
        --text "Welcome to MLX-Audio!" \
        --voice af_heart \
        --speed 1.2 \
        --lang_code a

    # Play audio immediately
    mlx_audio.tts.generate \
        --model mlx-community/Kokoro-82M-bf16 \
        --text "Hello!" \
        --play \
        --lang_code a
    ```

=== "Python"

    ```python
    from mlx_audio.tts.utils import load_model

    model = load_model("mlx-community/Kokoro-82M-bf16")

    for result in model.generate(
        text="Welcome to MLX-Audio!",
        voice="af_heart",  # American female
        speed=1.0,
        lang_code="a",     # American English
    ):
        audio = result.audio  # mx.array waveform
    ```

## Language Codes

| Code | Language | Misaki requirement |
|------|----------|--------------------|
| `a` | American English (default) | `'misaki[en]'` |
| `b` | British English | `'misaki[en]'` |
| `j` | Japanese | `'misaki[ja]'` + UniDic dictionary |
| `z` | Mandarin Chinese | `'misaki[zh]'` |
| `e` | Spanish | `'misaki[en]'` (eSpeak) |
| `f` | French | `'misaki[en]'` (eSpeak) |

## Available Voices

Named voices are loaded from `voices/<name>.safetensors` in the loaded model
snapshot when present, preserving the model's pinned revision and allowing
offline use. Explicit voice file paths take precedence; missing local voices
use the existing Hub lookup.

### American English

| Female | Male |
|--------|------|
| `af_heart` | `am_adam` |
| `af_bella` | `am_echo` |
| `af_nova` | |
| `af_sky` | |

### British English

| Female | Male |
|--------|------|
| `bf_alice` | `bm_daniel` |
| `bf_emma` | `bm_george` |

### Japanese

| Female | Male |
|--------|------|
| `jf_alpha` | `jm_kumo` |

### Chinese

| Female | Male |
|--------|------|
| `zf_xiaobei` | `zm_yunxi` |

!!! note
    Kokoro ships with 54 voice presets total. The voices listed above are a representative sample. Check the [model card](https://huggingface.co/mlx-community/Kokoro-82M-bf16) for the full list.

## Links

- [:octicons-mark-github-16: Source code](https://github.com/Blaizzy/mlx-audio/tree/main/mlx_audio/tts/models/kokoro)
- [🤗 mlx-community/Kokoro-82M-bf16](https://huggingface.co/mlx-community/Kokoro-82M-bf16)
