# Copyright © 2026 Neywa Labs Inc.
# Adapted from inclusionAI/GroovaMusic (GroovaMusic Academic Research License),
# NVIDIA/BigVGAN & jik876/hifi-gan (MIT), EdwardDixon/snake (MIT),
# junjun3518/alias-free-torch (Apache-2.0), and adefossez/julius (MIT).

"""Pure MLX BigVGAN v2 48 kHz stereo MSVAE waveform decoder."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterator, Mapping

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import AUDIO_CHANNELS, FRAME_RATE, SAMPLE_RATE

STRIP_CKPT_PREFIXES = (
    "module.",
    "model.",
    "generator.",
    "ema_generator.",
    "ema_model.",
    "online_model.",
)


def strip_ckpt_prefixes(key: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in STRIP_CKPT_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


def kaiser_sinc_filter1d(
    cutoff: float, half_width: float, kernel_size: int
) -> np.ndarray:
    """Compute a normalized Kaiser-windowed sinc filter with shape [1, 1, kernel_size]."""
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2

    delta_f = 4 * half_width
    attenuation = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if attenuation > 50.0:
        beta = 0.1102 * (attenuation - 8.7)
    elif attenuation >= 21.0:
        beta = 0.5842 * (attenuation - 21.0) ** 0.4 + 0.07886 * (attenuation - 21.0)
    else:
        beta = 0.0
    window = np.kaiser(kernel_size, beta).astype(np.float64)

    if even:
        time = np.arange(-half_size, half_size, dtype=np.float64) + 0.5
    else:
        time = np.arange(kernel_size, dtype=np.float64) - half_size
    if cutoff == 0.0:
        filt = np.zeros_like(time)
    else:
        # np.sinc(x) is sin(pi*x)/(pi*x), matching torch.sinc.
        filt = 2.0 * cutoff * window * np.sinc(2.0 * cutoff * time)
        filt = filt / filt.sum()
    return filt.astype(np.float32).reshape(1, 1, kernel_size)


class SnakeBeta(nn.Module):
    """Periodic activation with independent frequency (alpha) and magnitude (beta)."""

    def __init__(self, in_features: int, alpha_logscale: bool = False):
        super().__init__()
        self.alpha_logscale = bool(alpha_logscale)
        init = mx.zeros if self.alpha_logscale else mx.ones
        self.alpha = init((in_features,))
        self.beta = init((in_features,))

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, T, C]
        alpha = self.alpha.astype(x.dtype)[None, None, :]
        beta = self.beta.astype(x.dtype)[None, None, :]
        if self.alpha_logscale:
            alpha = mx.exp(alpha)
            beta = mx.exp(beta)
        return x + mx.reciprocal(beta + 1e-9) * mx.square(mx.sin(alpha * x))


class LowPassFilter1d(nn.Module):
    def __init__(
        self,
        cutoff: float = 0.5,
        half_width: float = 0.6,
        stride: int = 1,
        padding: bool = True,
        kernel_size: int = 12,
    ):
        super().__init__()
        if cutoff < 0.0 or cutoff > 0.5:
            raise ValueError("cutoff must be in [0.0, 0.5]")
        self.kernel_size = kernel_size
        even = kernel_size % 2 == 0
        self.pad_left = kernel_size // 2 - int(even)
        self.pad_right = kernel_size // 2
        self.stride = stride
        self.padding = padding
        filt = kaiser_sinc_filter1d(cutoff, half_width, kernel_size)  # [1, 1, K]
        # MLX conv1d grouped weight shape: [O=C, K, I/groups=1]
        self._filter_base = mx.array(filt.transpose(0, 2, 1))  # [1, K, 1]

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, T, C]
        channels = x.shape[-1]
        if self.padding:
            x = mx.pad(
                x, [(0, 0), (self.pad_left, self.pad_right), (0, 0)], mode="edge"
            )
        weight = mx.broadcast_to(
            self._filter_base.astype(x.dtype), (channels, self.kernel_size, 1)
        )
        return mx.conv1d(x, weight, stride=self.stride, groups=channels)


class UpSample1d(nn.Module):
    def __init__(self, ratio: int = 2, kernel_size: int | None = None):
        super().__init__()
        self.ratio = ratio
        self.kernel_size = (
            int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        )
        self.stride = ratio
        self.pad = self.kernel_size // ratio - 1
        self.pad_left = self.pad * self.stride + (self.kernel_size - self.stride) // 2
        self.pad_right = (
            self.pad * self.stride + (self.kernel_size - self.stride + 1) // 2
        )
        filt = kaiser_sinc_filter1d(
            cutoff=0.5 / ratio, half_width=0.6 / ratio, kernel_size=self.kernel_size
        )  # [1, 1, K]
        self._filter_base = mx.array(filt.transpose(0, 2, 1))  # [1, K, 1]

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, T, C]
        batch, length, channels = x.shape
        x = mx.pad(x, [(0, 0), (self.pad, self.pad), (0, 0)], mode="edge")
        if self.ratio == 2 and self.kernel_size % 4 == 0:
            # Exact 2-phase polyphase decomposition avoids MLX's heavy grouped
            # conv_transpose1d workspace (~15x memory overhead, ~5x slower).
            m_half = self.kernel_size // 2
            filt = self._filter_base[0, :, 0].astype(x.dtype)
            w_odd = mx.broadcast_to(
                (2.0 * filt[1::2][::-1]).reshape(1, m_half, 1), (channels, m_half, 1)
            )
            w_even = mx.broadcast_to(
                (2.0 * filt[0::2][::-1]).reshape(1, m_half, 1), (channels, m_half, 1)
            )
            s0 = (m_half - 2) // 2
            s1 = m_half // 2
            win = length + m_half - 1
            y0 = mx.conv1d(x[:, s0 : s0 + win, :], w_odd, stride=1, groups=channels)
            y1 = mx.conv1d(x[:, s1 : s1 + win, :], w_even, stride=1, groups=channels)
            return mx.stack([y0, y1], axis=2).reshape(batch, 2 * length, channels)

        weight = mx.broadcast_to(
            self._filter_base.astype(x.dtype), (channels, self.kernel_size, 1)
        )
        x = self.ratio * mx.conv_transpose1d(
            x, weight, stride=self.stride, groups=channels
        )
        return x[:, self.pad_left : x.shape[1] - self.pad_right, :]


class DownSample1d(nn.Module):
    def __init__(self, ratio: int = 2, kernel_size: int | None = None):
        super().__init__()
        self.ratio = ratio
        self.kernel_size = (
            int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        )
        self.lowpass = LowPassFilter1d(
            cutoff=0.5 / ratio,
            half_width=0.6 / ratio,
            stride=ratio,
            kernel_size=self.kernel_size,
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.lowpass(x)


class Activation1d(nn.Module):
    def __init__(
        self,
        activation: nn.Module,
        up_ratio: int = 2,
        down_ratio: int = 2,
        up_kernel_size: int = 12,
        down_kernel_size: int = 12,
    ):
        super().__init__()
        self.act = activation
        self.upsample = UpSample1d(up_ratio, up_kernel_size)
        self.downsample = DownSample1d(down_ratio, down_kernel_size)

    def __call__(self, x: mx.array) -> mx.array:
        return self.downsample(self.act(self.upsample(x)))


class AMPBlock1(nn.Module):
    """Anti-aliased residual block with paired dilated and regular convolutions."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: tuple[int, ...] = (1, 3, 5),
        snake_logscale: bool = True,
    ):
        super().__init__()
        self.convs1 = [
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                stride=1,
                dilation=d,
                padding=get_padding(kernel_size, d),
            )
            for d in dilation
        ]
        self.convs2 = [
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                stride=1,
                dilation=1,
                padding=get_padding(kernel_size, 1),
            )
            for _ in dilation
        ]
        num_layers = len(self.convs1) + len(self.convs2)
        self.activations = [
            Activation1d(SnakeBeta(channels, alpha_logscale=snake_logscale))
            for _ in range(num_layers)
        ]

    def __call__(self, x: mx.array) -> mx.array:
        acts1, acts2 = self.activations[::2], self.activations[1::2]
        for c1, c2, a1, a2 in zip(self.convs1, self.convs2, acts1, acts2):
            xt = c2(a2(c1(a1(x))))
            x = xt + x
            mx.eval(x)
        return x


class BigVGAN(nn.Module):
    """Stereo waveform generator for 64-channel acoustic latents (NLC layout)."""

    def __init__(self, h: dict):
        super().__init__()
        if h.get("resblock") != "1" or h.get("attn_proj", False):
            raise ValueError("Expected the 48 kHz MSVAE BigVGAN decoder, resblock 1")
        if h.get("activation") != "snakebeta":
            raise ValueError("Expected the SnakeBeta MSVAE decoder")

        self.h = h
        self.num_kernels = len(h["resblock_kernel_sizes"])
        self.num_upsamples = len(h["upsample_rates"])
        init_ch = int(h["upsample_initial_channel"])
        snake_logscale = bool(h.get("snake_logscale", True))

        self.conv_pre = nn.Conv1d(int(h["num_mels"]), init_ch, 7, stride=1, padding=3)

        self.ups = []
        for i, (u, k) in enumerate(
            zip(h["upsample_rates"], h["upsample_kernel_sizes"])
        ):
            self.ups.append(
                [
                    nn.ConvTranspose1d(
                        init_ch // (2**i),
                        init_ch // (2 ** (i + 1)),
                        k,
                        stride=u,
                        padding=(k - u) // 2,
                    )
                ]
            )

        self.resblocks = []
        for i in range(self.num_upsamples):
            ch = init_ch // (2 ** (i + 1))
            for k, d in zip(h["resblock_kernel_sizes"], h["resblock_dilation_sizes"]):
                self.resblocks.append(
                    AMPBlock1(ch, k, tuple(d), snake_logscale=snake_logscale)
                )

        final_ch = init_ch // (2**self.num_upsamples)
        self.activation_post = Activation1d(
            SnakeBeta(final_ch, alpha_logscale=snake_logscale)
        )
        self.use_bias_at_final = bool(h.get("use_bias_at_final", True))
        self.conv_post = nn.Conv1d(
            final_ch,
            int(h.get("out_channels", 2)),
            7,
            stride=1,
            padding=3,
            bias=self.use_bias_at_final,
        )
        self.use_tanh_at_final = bool(h.get("use_tanh_at_final", True))

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, T, C]
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            for up in self.ups[i]:
                x = up(x)
            xs = self.resblocks[i * self.num_kernels](x)
            for j in range(1, self.num_kernels):
                xs = xs + self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels
        x = self.activation_post(x)
        x = self.conv_post(x)
        if self.use_tanh_at_final:
            return mx.tanh(x)
        return mx.clip(x, -1.0, 1.0)


def fuse_weight_norm_and_sanitize(
    raw_weights: Mapping[str, mx.array],
    *,
    round_dtype: mx.Dtype | None = None,
) -> dict[str, mx.array]:
    """Extract decoder tensors, fuse weight_norm (PyTorch 2.x & legacy), and transpose to MLX NLC."""
    state: dict[str, mx.array] = {}
    for key, value in raw_weights.items():
        name = strip_ckpt_prefixes(key)
        if not name.startswith("decoder."):
            continue
        if name in state:
            raise ValueError(f"Duplicate decoder weight {name}")
        state[name] = value

    fused: dict[str, mx.array] = {}
    consumed: set[str] = set()
    # Match PyTorch reference: msvae.to(round_dtype).to(float32) rounds raw
    # weight_norm factors, biases, and SnakeBeta parameters BEFORE fusion.
    if round_dtype is not None:
        state = {
            k: (
                v.astype(round_dtype).astype(mx.float32)
                if v.dtype in (mx.float32, mx.float16, mx.bfloat16)
                else v
            )
            for k, v in state.items()
        }
    for key, val in state.items():
        if key in consumed:
            continue
        # Drop precomputed non-trainable buffers (rebuilt deterministically in numpy/MLX).
        if (
            key.endswith(".alpha_logscale")
            or key.endswith(".filter")
            or ".lowpass.filter" in key
        ):
            continue
        if key.endswith(".parametrizations.weight.original0"):
            base = key[: -len(".parametrizations.weight.original0")]
            v_key = f"{base}.parametrizations.weight.original1"
            g = val.astype(mx.float32)
            v = state[v_key].astype(mx.float32)
            axes = tuple(range(1, v.ndim))
            norm = mx.sqrt(mx.sum(mx.square(v), axis=axes, keepdims=True))
            w = g * v / mx.maximum(norm, 1e-12)
            fused[f"{base}.weight"] = w
            consumed.update((key, v_key))
            continue
        if key.endswith(".parametrizations.weight.original1"):
            continue
        if key.endswith(".weight_g"):
            base = key[: -len(".weight_g")]
            v_key = f"{base}.weight_v"
            if v_key in state:
                g = val.astype(mx.float32)
                v = state[v_key].astype(mx.float32)
                axes = tuple(range(1, v.ndim))
                norm = mx.sqrt(mx.sum(mx.square(v), axis=axes, keepdims=True))
                fused[f"{base}.weight"] = g * v / mx.maximum(norm, 1e-12)
                consumed.update((key, v_key))
                continue
        if key.endswith(".weight_v"):
            continue
        fused[key] = val.astype(mx.float32)

    out: dict[str, mx.array] = {}
    for key, w in fused.items():
        if w.ndim == 3 and key.endswith(".weight"):
            if ".ups." in key:
                # PyTorch ConvTranspose1d [I, O, K] -> MLX [O, K, I]
                w = w.transpose(1, 2, 0)
            else:
                # PyTorch Conv1d [O, I, K] -> MLX [O, K, I]
                w = w.transpose(0, 2, 1)
        out[key] = w
    return out


class MsvaeDecoder(nn.Module):
    sample_rate = SAMPLE_RATE
    frame_rate = FRAME_RATE
    decode_chunk_size = SAMPLE_RATE // FRAME_RATE
    latent_dim = 64
    channels = AUDIO_CHANNELS

    def __init__(self, h: dict):
        super().__init__()
        if (
            int(h["num_mels"]) != self.latent_dim
            or math.prod(h["upsample_rates"]) != self.decode_chunk_size
        ):
            raise ValueError("Expected 64 latents at 25 Hz for the 48 kHz decoder")
        cfg = dict(h)
        cfg["out_channels"] = self.channels
        self.decoder = BigVGAN(cfg)

    @classmethod
    def from_pretrained(
        cls,
        path: str | Path,
        *,
        round_dtype: mx.Dtype | None = mx.bfloat16,
    ) -> "MsvaeDecoder":
        root = Path(path)
        h = json.loads(
            (root / "bigvgan_v2_48khz_25hz_base_vae64.json").read_text(encoding="utf-8")
        )
        model = cls(h)
        raw = mx.load(str(root / "model.safetensors"))
        weights = fuse_weight_norm_and_sanitize(raw, round_dtype=round_dtype)
        model.load_weights(list(weights.items()), strict=True)
        # Match reference rounding of non-trainable Kaiser-sinc resampling filters.
        if round_dtype is not None:
            for mod in model.modules():
                if hasattr(mod, "_filter_base"):
                    mod._filter_base = mod._filter_base.astype(round_dtype).astype(
                        mx.float32
                    )
        model.eval()
        mx.eval(model.parameters())
        return model

    def _synthesize(self, z_btc: mx.array) -> mx.array:
        # Input: [B, T, D] -> output: [B, 2, T * 1920]
        return self.decoder(z_btc.astype(mx.float32)).transpose(0, 2, 1)

    def decode(self, latents: mx.array) -> mx.array:
        """Decode [B, D, T] (or [D, T]) acoustic latents to [B, 2, samples] float32 audio."""
        if latents.ndim == 2:
            latents = latents[None, :, :]
        _, _, total_frames = latents.shape
        chunk_size = 750  # ~30 s @ 25 Hz
        overlap = 50  # ~2 s @ 25 Hz

        if total_frames <= chunk_size:
            audio = self._synthesize(latents.transpose(0, 2, 1))
            mx.eval(audio)
            mx.clear_cache()
            return audio

        stride = chunk_size - 2 * overlap
        num_steps = math.ceil(total_frames / stride)
        chunks = []
        upsample_factor = None

        for i in range(num_steps):
            core_start = i * stride
            core_end = min(core_start + stride, total_frames)
            win_start = max(0, core_start - overlap)
            win_end = min(total_frames, core_end + overlap)

            z_chunk = latents[:, :, win_start:win_end].transpose(0, 2, 1)
            audio_chunk = self._synthesize(z_chunk)
            mx.eval(audio_chunk)

            if upsample_factor is None:
                upsample_factor = audio_chunk.shape[-1] / (win_end - win_start)

            trim_start = int(round((core_start - win_start) * upsample_factor))
            trim_end = int(round((win_end - core_end) * upsample_factor))
            end_idx = (
                audio_chunk.shape[-1] - trim_end
                if trim_end > 0
                else audio_chunk.shape[-1]
            )
            chunks.append(audio_chunk[:, :, trim_start:end_idx])

        out = mx.concatenate(chunks, axis=-1)
        mx.eval(out)
        mx.clear_cache()
        return out

    def decode_stream(
        self,
        latent_chunks: Iterator[mx.array],
        chunk_seconds: float = 10.0,
        overlap_frames: int = 50,
    ) -> Iterator[tuple[mx.array, bool]]:
        """Yield (audio [B, 2, samples], is_final) using bounded overlap and right lookahead."""
        core_frames = int(round(chunk_seconds * self.frame_rate))
        if core_frames < 1 or overlap_frames < 0:
            raise ValueError("Invalid streaming chunk size or overlap")

        buffer: mx.array | None = None
        buffer_start = 0
        total_frames = 0
        core_start = 0

        def decode_core(core_end: int) -> mx.array:
            assert buffer is not None
            win_start = max(0, core_start - overlap_frames)
            win_end = min(total_frames, core_end + overlap_frames)
            window = buffer[:, :, win_start - buffer_start : win_end - buffer_start]
            audio = self._synthesize(window.transpose(0, 2, 1))
            spf = self.decode_chunk_size
            if audio.shape[-1] != window.shape[-1] * spf:
                raise ValueError("Unexpected VAE output length for streaming window")
            start = (core_start - win_start) * spf
            stop = (core_end - win_start) * spf
            chunk = audio[:, :, start:stop]
            mx.eval(chunk)
            return chunk

        try:
            for latent in latent_chunks:
                if latent.ndim != 3 or latent.shape[-1] == 0:
                    raise ValueError("Expected nonempty streaming latent [B, D, T]")
                buffer = (
                    latent
                    if buffer is None
                    else mx.concatenate([buffer, latent], axis=-1)
                )
                total_frames += latent.shape[-1]
                while total_frames >= core_start + core_frames + overlap_frames:
                    core_end = core_start + core_frames
                    chunk = decode_core(core_end)
                    core_start = core_end
                    keep_start = max(0, core_start - overlap_frames)
                    buffer = buffer[:, :, keep_start - buffer_start :]
                    buffer_start = keep_start
                    yield chunk, False
            while core_start < total_frames:
                core_end = min(core_start + core_frames, total_frames)
                chunk = decode_core(core_end)
                core_start = core_end
                yield chunk, core_start == total_frames
        finally:
            close = getattr(latent_chunks, "close", None)
            if close is not None:
                close()
