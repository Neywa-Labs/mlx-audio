# Mili-TTS (Pure MLX)

Pure-MLX port of [Mili-TTS](https://github.com/kevinzhow/mili-tts) (`kevinzhow/mili-tts`, Apache-2.0):
4.5M-parameter bilingual Mandarin + English Source-Filter Transformer at 24 kHz (`suqing`, `linxi`).

Set `MILI_ZH_FRONTEND_BIN` and `MILI_EN_FRONTEND_BIN` (or place `zh-frontend` / `en-frontend` on `PATH`) for text-to-phoneme conversion.

```python
from mlx_audio.tts import load

model = load("/path/to/mili-tts-zh-en/trunk/model")
for result in model.generate("今天天气真不错，我们去公园散步吧。", voice="suqing"):
    audio = result.audio
```
