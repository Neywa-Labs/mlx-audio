"""Pure-MLX Mimi reference voice encoder for Pokka 1.1 zero-shot voice cloning."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn


class _InnerConv1d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel: int,
        stride: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, stride=stride, bias=bias)


class MimiCausalConv1d(nn.Module):
    """Matches checkpoint key path `*.conv.conv.{weight,bias}` with left-causal or edge pad."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel: int,
        stride: int = 1,
        bias: bool = True,
        edge_pad: bool = False,
    ):
        super().__init__()
        self.left_pad = kernel - stride
        self.edge_pad = edge_pad
        self.conv = _InnerConv1d(in_ch, out_ch, kernel, stride=stride, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        if self.left_pad > 0:
            if self.edge_pad:
                pad_v = mx.repeat(x[:, :1, :], self.left_pad, axis=1)
                x = mx.concatenate([pad_v, x], axis=1)
            else:
                x = mx.pad(x, [(0, 0), (self.left_pad, 0), (0, 0)])
        return self.conv.conv(x)


class MimiResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.block = [
            MimiCausalConv1d(dim, dim // 2, kernel=3, stride=1, bias=True),
            MimiCausalConv1d(dim // 2, dim, kernel=1, stride=1, bias=True),
        ]

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.elu(self.block[0](nn.elu(x)))
        return nn.elu(x + self.block[1](h))


class MimiEncoderStage(nn.Module):
    def __init__(self, dim: int, stride: int):
        super().__init__()
        self.residuals = [MimiResBlock(dim)]
        self.downsample = MimiCausalConv1d(
            dim, dim * 2, kernel=2 * stride, stride=stride, bias=True
        )

    def __call__(self, x: mx.array) -> mx.array:
        x = self.residuals[0](x)
        return self.downsample(x)


class MimiSeanetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.init_conv1d = MimiCausalConv1d(1, 64, kernel=7, stride=1, bias=True)
        self.layers = [
            MimiEncoderStage(64, stride=4),
            MimiEncoderStage(128, stride=5),
            MimiEncoderStage(256, stride=6),
        ]
        self.final_conv1d = MimiCausalConv1d(512, 512, kernel=3, stride=1, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.init_conv1d(x)
        for stage in self.layers:
            x = stage(x)
        return self.final_conv1d(nn.elu(x))


class _LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return x * self.scale


class _MimiSelfAttn(nn.Module):
    def __init__(self, dim: int = 512, heads: int = 8, context: int = 250):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.context = context
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.in_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        bsz, t_len, dim = x.shape
        qkv = self.in_proj(x)
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(bsz, t_len, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, t_len, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, t_len, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(
            q, dims=self.head_dim, traditional=True, base=10000.0, scale=1.0, offset=0
        )
        k = mx.fast.rope(
            k, dims=self.head_dim, traditional=True, base=10000.0, scale=1.0, offset=0
        )
        pos = mx.arange(t_len)
        diff = pos[:, None] - pos[None, :]
        mask = mx.where((diff >= 0) & (diff < self.context), 0.0, -1e9).astype(q.dtype)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(bsz, t_len, dim)
        return self.out_proj(out)


class _MimiGating(nn.Module):
    def __init__(self, dim: int = 512, hidden: int = 2048):
        super().__init__()
        self.linear1 = nn.Linear(dim, hidden, bias=False)
        self.linear2 = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear2(nn.gelu(self.linear1(x)))


class _MimiTransformerLayer(nn.Module):
    def __init__(self, dim: int = 512):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.self_attn = _MimiSelfAttn(dim, heads=8, context=250)
        self.layer_scale_1 = _LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.gating = _MimiGating(dim, 2048)
        self.layer_scale_2 = _LayerScale(dim)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.layer_scale_1(self.self_attn(self.norm1(x)))
        x = x + self.layer_scale_2(self.gating(self.norm2(x)))
        return x


class _MimiTransformerContainer(nn.Module):
    def __init__(self, num_layers: int = 2):
        super().__init__()
        self.layers = [_MimiTransformerLayer(512) for _ in range(num_layers)]

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
        return x


class _MimiEncoderTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = _MimiTransformerContainer(2)

    def __call__(self, x: mx.array) -> mx.array:
        return self.transformer(x)


class _MimiDownsampleWrap(nn.Module):
    """Matches checkpoint key `mimi.downsample.conv.conv.conv.weight`."""

    def __init__(self):
        super().__init__()
        self.conv = MimiCausalConv1d(
            512, 32, kernel=32, stride=16, bias=False, edge_pad=True
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.conv(x)


class MimiEncoder(nn.Module):
    """Pure-MLX Mimi encoder: 24 kHz mono PCM [B, S] -> 12.5 Hz latents [B, M, 32]."""

    def __init__(self):
        super().__init__()
        self.encoder = MimiSeanetEncoder()
        self.encoder_transformer = _MimiEncoderTransformer()
        self.downsample = _MimiDownsampleWrap()

    def encode(self, wav: mx.array) -> mx.array:
        # wav: [S] or [B, S] at 24 kHz
        if wav.ndim == 1:
            wav = wav[None, :]
        bsz, n_samp = wav.shape
        rem = n_samp % 1920
        if rem != 0:
            wav = mx.pad(wav, [(0, 0), (0, 1920 - rem)])
        dtype = self.encoder.init_conv1d.conv.conv.weight.dtype
        x = wav[:, :, None].astype(dtype)
        x = self.encoder(x)
        x = self.encoder_transformer(x)
        latents = self.downsample(x)
        return latents.astype(mx.float32)
