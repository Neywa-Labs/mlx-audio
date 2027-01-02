# Chotu-TTS v0.3 (Pure MLX)

Pure-MLX port of [Chotu-TTS v0.3](https://github.com/KingNish24/chotu-tts) (`KingNish/Chotu-TTS-v0.3`, Apache-2.0):
ultra-compact ~806K parameter looped XSA-SWA predictor + DSP harmonic/noise vocoder at 24 kHz with 8 English voices (`af_heart`, `af_bella`, `af_nicole`, `am_adam`, `am_fenrir`, `am_michael`, `bf_emma`, `bm_lewis`).

Requires `uccharan` (`pip install uccharan`) for English G2P.

```python
from mlx_audio.tts import load

model = load("/path/to/Chotu-TTS-v0.3")
for result in model.generate("Hello from Chotu-TTS on Apple Silicon.", voice="af_heart"):
    audio = result.audio
```
