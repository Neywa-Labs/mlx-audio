# Tiny-Voca (Pure MLX)

Pure-MLX port of [Tiny-Voca](https://github.com/n4ze3m/tiny-voca) (`n4ze3m/tiny-voca`, Apache-2.0):
4.5M-parameter feed-forward RoPE Transformer + pitch-driven Source-Filter vocoder at 24 kHz English (`F2`, `M2`), using the Apache-2.0 `dizione` phonemizer (zero eSpeak dependency).

```python
from mlx_audio.tts import load

model = load("/path/to/tiny-voca")
for result in model.generate("Hello from Tiny-Voca on Apple Silicon.", voice="F2"):
    audio = result.audio
```
