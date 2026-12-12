# ACE Music V1 Flash

Native MLX inference for [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
on Apple silicon. A looped Qwen3.5 language model generates a plan, an optional ABC
score, and 25 music tokens per second. The diffusion model and spectral decoder
produce 48 kHz stereo audio. Empty lyrics produce an instrumental.

## Install and load

From this checkout:

```sh
pip install -e '.[music]'
```

Loading downloads only the native `lm/`, `dit/`, and `decoder/` components into the
Hugging Face cache (about 10.5 GB). A local snapshot directory can also be used.
The original BF16 checkpoint loads directly without conversion or remote Python
code. By default, the loader quantizes the LM and both DiT text encoders to 8 bits
in memory. The diffusion backbone stays in BF16 and the audio decoder uses FP16.

The runtime reuses MLX-Audio's own Qwen3.5 layers, caches, recurrent kernels, and
token generator under `mlx_audio.lm`. Neither `mlx-lm` nor `mlx-vlm` is required.

## CLI

```sh
python -m mlx_audio.music.generate \
  --model ACE-Music/ACE-Music-V1-Flash \
  --caption "Warm acoustic guitar, brushed drums, and a gentle piano melody" \
  --duration 30 --seed 42 \
  --output outputs/acoustic.wav --verbose
```

Add `--lyrics-file lyrics.txt` or `--lyrics` for vocals. The planner usually
selects the vocal language; `--language en` overrides it. The optional language
identifier supplies a language when the plan omits one.

- `--duration`: 1–600 seconds, default 30. This is a token ceiling; the model can
  finish sooner. Duration is rounded down to the 25 Hz music-token grid.
- `--steps`: AB3 solver intervals, default 15 (16 model evaluations).
- `--cfg-scale`: diffusion guidance scale, default 1.0.
- `--weight-bits`: 4, 8 (default), or 16 for BF16 LM and text-encoder weights.
- `--loop-depth`: 1, 2, or 3 recurrent visits; default 2 from the checkpoint.
- `--generate-score`: generate an ABC score before the music tokens.
- `--score-file score.abc`: condition music on a supplied ABC score.
- `--metadata-output result.json`: save the plan, score, conditions, music tokens,
  seed, and elapsed generation time.

The shared audio writer supports WAV and, with ffmpeg, FLAC and other formats.
For the upstream decoder's recommended direct-convolution path, prefix the command
with `MLX_CONV_WINOGRAD=0`. Negative prompts are not supported.

## Python and streaming

```python
from mlx_audio.music import load
from mlx_audio.music.generate import generate_music

model = load("ACE-Music/ACE-Music-V1-Flash", weight_bits=8, loop_depth=2)
path = generate_music(
    caption="A mellow jazz trio with upright bass, piano, and brushed drums",
    lyrics="",
    model=model,
    duration=35,
    seed=42,
    output_path="outputs/jazz.wav",
)
```

For streaming, iterate over the standard `GenerationResult` objects:

```python
for result in model.generate(text="Warm acoustic guitar", duration=35, seed=42):
    # Each [samples, 2] float32 chunk follows the preceding chunk exactly once.
    print(result.audio_samples["start_sample"], result.audio.shape)
    print(result.sample_rate, result.is_final_chunk)
```

`result.prompt` contains the plan, score, conditions, seed, and music-token metadata.
Generation runs sequentially on one GPU. The first diffusion window contains up to
30.72 seconds; later windows overlap by 10.24 seconds, retaining a locked latent
prefix and crossfading decoded audio. The API supports one active request per
model. Close the generator to cancel before reusing the model.

## Validation

Checked on an Apple M3 Ultra with MLX 0.32.5, using checkpoint
revision `5d871e92f030e22ff9f2f8b1c61c78ffc7de6549` and the upstream code revision
linked below:

- 8-bit LM logits matched upstream exactly over 15 aligned token positions at
  each of depths 1, 2, and 3, including chunked prefill and subsequent cached steps
  (0/45 argmax disagreements).
- BF16 DiT latents with 8-bit text encoders matched exactly for a 64-frame,
  fixed-noise, three-interval AB3 comparison at guidance 1.0.
- The FP16 decoder matched exactly for those latents (122,880 stereo samples),
  with `MLX_CONV_WINOGRAD=0`.
- The public CLI produced a 35-second 8-bit instrumental WAV across two diffusion
  windows, and an 8-second 4-bit FLAC using lyrics and a generated ABC score,
  in an environment without `mlx-lm` or `mlx-vlm`.

These are component parity and execution checks; they do not establish perceptual
quality across prompts or identical sampled songs between different runtimes.

## Scope and implementation

This port includes the LM's orthogonal loop injection, independent caches for
logical layer visits, stage-specific vocabulary and repetition penalties, both
text encoders, the bidirectional DiT with its required six-layer refiner, AB3
sampling, and the chunked spectral decoder. The original weights remain unchanged.
Do not save the expanded LM parameter tree: it contains multiple paths to shared
physical layers.

DSpark acceleration, audio-cover encoding, and the upstream service/UI are not
integrated. The `drafter/` weights are optional and are not loaded by this API.

The MLX inference components are adapted from the
[upstream implementation](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/54cc0996633b726a1d01c7cec9e05816ef9b758e)
under Apache-2.0; see [NOTICE](NOTICE) and [the code license](https://www.apache.org/licenses/LICENSE-2.0).
The checkpoint carries the separate ACE Music V1 Flash Community License.
