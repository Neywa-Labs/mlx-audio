# GroovaMusic

Native Apple Silicon MLX inference for
[`inclusionAI/GroovaMusic`](https://huggingface.co/inclusionAI/GroovaMusic)
(Producer): an autoregressive Qwen2.5 + residual acoustic LM with continuous
acoustic patches, a MiniCPM4-style flow-matching head (CFG-Zero* + APG + history
noise), optional ABC score chain-of-thought (`--cot` / `--generate-score`), and
a streaming 48 kHz stereo BigVGAN v2 MSVAE decoder.

> **Pure MLX Runtime**: No PyTorch, CUDA, FlashAttention 2, or SGLang is
> required at inference time.

## Install

From this checkout:

```sh
pip install -e '.[music]'
```

Loading downloads the official Producer checkpoint (`groova/` and `msvae/`,
~12.4 GB decimal / 11.55 GiB total — stored in `F32` on Hugging Face) from
`inclusionAI/GroovaMusic` into the Hugging Face cache, or loads a local
checkpoint directory containing `config.json`, `groova/`, and `msvae/`.

## CLI

```sh
python -m mlx_audio.music.generate \
  --model inclusionAI/GroovaMusic \
  --caption "A smooth and soulful R&B track with warm electric piano chords and soft bassline." \
  --lyrics-file lyrics.txt \
  --cfg-scale 1.5 \
  --output outputs/song.wav \
  --verbose
```

Key flags:

- `--weight-bits {4,8,16}`: optionally quantize transformer Linear layers in
  `base_lm`, `residual_lm`, `feat_encoder`, and `feat_decoder` in memory
  (`group_size=64`), keeping embeddings, `abc_head`, `stop_head`, projections,
  and the 48 kHz `msvae` decoder unquantized (MSVAE stays in FP32 with source
  dtype pre-fusion rounding matching the reference).
- `--cfg-scale`: guidance scale (CLI default is `1.0`; pass `1.5` to match the
  upstream Producer default used in the Python API and benchmarks below).
- `--generate-score`: enable ABC score chain-of-thought planning before audio
  generation (equivalent to `cot=True` in Python).
- `--streaming`: decode and append 48 kHz stereo PCM chunks incrementally as
  they are generated (10 s core chunks with 2 s overlap context by default).
- `--duration`: maximum song duration ceiling in seconds (rounded to the 4-frame
  25 Hz patch grid; 1 patch = 0.16 s). Omit for natural `stop_head` EOS.
- `--steps`: flow-matching Euler integration steps (default `40`; `20` runs
  ~2× faster for quick previews).
- `--metadata-output result.json`: save generated ABC score and run metadata.

## Python API

```python
from mlx_audio.music import load

model = load("inclusionAI/GroovaMusic", weight_bits=8)

# Whole song (peak-normalized float32 stereo [samples, 2] at 48 kHz)
result = next(
    model.generate(
        text="Warm indie acoustic pop song, fingerpicked guitar, brushed snare.",
        lyrics="[verse]\nCoffee cools beside the windowpane\n[chorus]\nHold the line until the morning breaks",
        cot=True,
        seed=42,
    )
)

# Streaming chunked decode (unnormalized clipped [-1, 1] stereo chunks)
for chunk in model.generate(
    text="Warm indie acoustic pop song",
    lyrics="[verse]\nMorning light",
    streaming=True,
    streaming_chunk_seconds=10.0,
    seed=42,
):
    print(chunk.segment_idx, chunk.audio.shape, chunk.is_final_chunk)
```

## M3 Max 128GB Benchmarks

Measured on Apple M3 Max (128 GB unified memory), Python 3.13, `mlx 0.31.0`,
`seed=42`, `cfg_scale=1.5`, with `compile_estimator()` enabled on `FlowHead`
and polyphase `UpSample1d` enabled in `msvae.py`. All outputs are 48 kHz stereo
16-bit PCM with `clip_frac = 0.0`.

> **Important Weight-Format Finding**: `groova/model.safetensors` on Hugging
> Face is stored in **`F32` (11.93 GB decimal)** even though `groova/config.json`
> declares `"dtype": "bfloat16"`. Loading directly from the raw HF checkpoint
> creates a transient **`12.47–12.56 GB` MLX load peak** (`12.61 GB` max RSS,
> `18.09–20.23 GB` macOS `phys_footprint` via `/usr/bin/time -l`) before weights
> are cast or quantized. Post-cast resident weights are only **`6.42 GB` (BF16)**,
> **`4.08 GB` (8-bit)**, and **`2.84 GB` (4-bit)** (all including the `0.454 GB`
> FP32 MSVAE decoder).

### Polyphase `UpSample1d` MSVAE Win (`800` frames / 32 s, FP32)

Replacing grouped `mx.conv_transpose1d` in `UpSample1d` (`ratio=2`, `k=12`) with
an exact 2-phase polyphase `mx.conv1d` decomposition, plus per-block `mx.eval`
in `AMPBlock1` and `mx.clear_cache()` at decode end:

| Metric | Grouped `conv_transpose1d` | Polyphase `conv1d` + eval | Change |
|---|---:|---:|---|
| 32 s decode time | `6.59 s` | `3.04 s` | **2.17× faster** |
| 32 s end-to-end gen MLX peak (BF16) | `13.45 GB` | `9.71 GB` | **−3.74 GB** |
| MLX buffer cache after 32 s decode | `45.87 GB` | `12.67 GB` → `0 GB` | **−33.2 GB** |
| macOS `phys_footprint` (BF16 32 s) | `53.31 GB` | `20.23 GB` | **−33.08 GB** |

### Generation Performance & Memory

| Run | Mode / Steps | Audio Dur | Gen Time | RTF | Speed | Resident Weights | Gen MLX Peak | `phys_footprint` | Est. BPM (audio QC) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `zh_default` (R&B) | BF16 / 40 | `32.00 s` | `92.14 s` | `2.879` | `0.347×` | `6.42 GB` | `9.71 GB` | `20.23 GB` | `93.8` (clean vocal & wide stereo) |
| `zh_default` (R&B) | 8-bit / 40 | `32.00 s` | `94.09 s` | `2.940` | `0.340×` | `4.08 GB` | `7.38 GB` | `19.03 GB` | `95.3` (matches BF16 closely) |
| `zh_default` (R&B) | 4-bit / 40 | `32.00 s` | `91.05 s` | `2.845` | `0.351×` | `2.84 GB` | `6.13 GB` | `18.09 GB` | `106.1` (coherent; brighter/faster) |
| `zh_default` `--streaming` | BF16 / 40 | `32.00 s` | `91.93 s` (`TTFA 33.43 s`) | `2.873` | `0.348×` | `6.42 GB` | `8.42 GB` | `20.23 GB` | `93.8` (4 chunks, no audible seam) |
| `zh_default` `--cot` | BF16 / 40 | `48.00 s` | `159.98 s` | `3.333` | `0.300×` | `6.42 GB` | `9.71 GB` | — | `Q:1/4=68` (`librosa` 137.2 double-time); valid 2-voice `K:Bb` `4/4` ABC (truncated at test cap `1200`) |
| `en_indie` (100 BPM req) | BF16 / 40 | `48.00 s` | `140.19 s` | `2.921` | `0.342×` | `6.42 GB` | `9.71 GB` | — | `100.4` (crisp EN vocal & guitar) |
| `en_indie` natural EOS | BF16 / 40 | `73.12 s` | `213.27 s` | `2.917` | `0.343×` | `6.42 GB` | `9.96 GB` | — | `100.4` (complete intro→outro fade) |
| `en_indie` preview | BF16 / 20 | `32.00 s` | `47.49 s` | `1.484` | `0.674×` | `6.42 GB` | `9.71 GB` | — | `100.4` (near-40-step quality) |
| `ja_citypop` (112 BPM req) | BF16 / 40 | `48.00 s` | `138.73 s` | `2.890` | `0.346×` | `6.42 GB` | `9.71 GB` | — | `110.3` (groove strong; minor kanji slur) |

Speed across `BF16` / `8-bit` / `4-bit` is flat at 40 steps because `FlowHead`
at `batch=2, seq=22` is dispatch/small-batch bound rather than weight-bandwidth
bound (~96% of generation time is the 40-step CFM ODE loop).

### Numerical Parity vs PyTorch CPU Reference

All 12 modules match PyTorch CPU at `cos = 1.000000` (with pre-fusion BF16
rounding in `msvae.py` matching upstream `msvae.to(bfloat16).to(torch.float32)`):

| Module | `max_abs` | `mean_abs` | `rmse` | `cos` |
|---|---:|---:|---:|---:|
| `msvae_decode_30f` | `1.651e-03` | `4.518e-05` | `9.015e-05` | `1.000000` |
| `msvae_stream_30f` | `1.130e-03` | `3.763e-05` | `7.364e-05` | `1.000000` |
| `feat_encoder+proj` | `3.815e-06` | `3.618e-07` | `4.837e-07` | `1.000000` |
| `fsq_layer` | `1.192e-07` | `1.633e-08` | `2.375e-08` | `1.000000` |
| `base_lm_prefill` | `2.349e-04` | `9.837e-06` | `2.448e-05` | `1.000000` |
| `residual_lm_prefill` | `2.048e-04` | `4.849e-06` | `1.040e-05` | `1.000000` |
| `abc_head_logits` | `1.907e-05` | `1.285e-06` | `1.448e-06` | `1.000000` |
| `stop_head_logits` | `1.144e-05` | `1.001e-05` | `1.012e-05` | `1.000000` |
| `base_lm_step1` | `8.564e-06` | `1.479e-06` | `1.861e-06` | `1.000000` |
| `residual_lm_step1` | `2.599e-05` | `6.352e-06` | `7.945e-06` | `1.000000` |
| `flow_head_single_step` | `4.172e-06` | `7.982e-07` | `1.033e-06` | `1.000000` |
| `cfm_solve_euler_40steps` | `8.047e-07` | `2.373e-07` | `2.931e-07` | `1.000000` |

### Mac Unified Memory Tier Verdicts

- **16 GB (Chrome open)**: **Swaps during initial load** from the raw 11.93 GB
  `F32` HF checkpoint (`12.56 GB` MLX peak / `18.1–20.2 GB` `phys_footprint`).
  Once loaded, `4-bit` (`6.13 GB` gen peak) and `8-bit` (`7.38 GB`) fit steady-state;
  pre-cast BF16/quantized checkpoints would remove the load spike.
- **24 GB**: **Runs cleanly** in `4-bit` (`6.13 GB` gen peak) and `8-bit`
  (`7.38 GB`), and runs `BF16` (`9.71–9.96 GB` gen peak, `8.42 GB` streaming)
  with light background apps.
- **32–36 GB**: **Comfortable** in `BF16` (including full 73 s+ songs and
  `--cot` ABC planning) alongside a browser or DAW.
- **48–64 GB**: **Effortless** with full headroom for `BF16` multitasking.
- **128 GB+**: **Full headroom** (generation speed remains ~`0.34–0.35×`
  realtime at 40 steps or `0.67×` at 20 steps on M3 Max).

### Honest Caveats

- **Not realtime at 40 steps**: ~`2.85–2.94×` RTF (`~3 min` per minute of audio
  on M3 Max). Use `--steps 20` (`1.48×` RTF) for rapid drafting.
- **Long `--cot` scores**: Full multi-chorus songs exceed 1,200 ABC tokens; keep
  the default `abc_max_tokens=3000` to avoid mid-score truncation.
- **Japanese pronunciation**: `ja_citypop` captures retro groove and tempo well
  (`110.3` vs `112 BPM`), though careful Japanese listeners will notice minor
  kanji/kana slurring.
- **`mlx 0.31.0` test note**: All 22 `test_groovamusic.py` + `test_generate.py`
  tests pass on `mlx 0.31.0`; `test_ace_music.py` has 3 pre-existing failures on
  `mlx < 0.32.5` (`mx.new_thread_local_stream`), which GroovaMusic does not use.

## License & Third-Party Notices

GroovaMusic weights, configs, tokenizer, and original Ant Group code are
licensed under the
[GroovaMusic Academic Research License](https://huggingface.co/inclusionAI/GroovaMusic/blob/main/LICENSE.txt):

- **Non-commercial academic research only.**
- Commercial use, production deployment, hosted endpoints / self-serve APIs, and
  using materials or outputs to train, distill, or improve other AI models
  (except AI-audio detection, provenance, or anti-spoofing) are prohibited.

Third-party components retain their respective upstream licenses: BigVGAN and
HiFi-GAN (MIT), Snake (MIT), alias-free-torch (Apache-2.0), julius (MIT),
VoxCPM (Apache-2.0), and Qwen2 / Transformers (Apache-2.0).
