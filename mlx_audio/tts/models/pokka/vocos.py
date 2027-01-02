"""Bounded-lookahead ConvNeXt1d Vocos-iSTFT v2 decoder for Pokka 1.1 (pure MLX)."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from .config import VocosConfig


class LookaheadConv1d(nn.Module):
    """Asymmetric Conv1d with (left_pad, right_pad) matching `*.conv.{weight,bias}` keys."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        right_pad: int = 0,
        groups: int = 1,
    ):
        super().__init__()
        self.right_pad = int(right_pad)
        self.left_pad = int(kernel_size - 1 - right_pad)
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            groups=groups,
            bias=True,
        )

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, T, C]
        if self.left_pad > 0 or self.right_pad > 0:
            x = mx.pad(x, [(0, 0), (self.left_pad, self.right_pad), (0, 0)])
        return self.conv(x)


class ConvNeXtBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        kernel_size: int = 7,
        right_pad: int = 0,
    ):
        super().__init__()
        self.dwconv = LookaheadConv1d(
            dim, dim, kernel_size=kernel_size, right_pad=right_pad, groups=dim
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim, bias=True)
        self.pwconv2 = nn.Linear(intermediate_dim, dim, bias=True)
        self.gamma = mx.ones((dim,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pwconv2(nn.gelu(self.pwconv1(h)))
        return x + h * self.gamma


class LookaheadVocos(nn.Module):
    """Pokka v5 Vocos v2: 12.5 Hz latents [B, M, 32] -> 24 kHz mono PCM [B, M*1920]."""

    def __init__(self, cfg: VocosConfig):
        super().__init__()
        self.cfg = cfg
        pads = (
            list(cfg.block_right_pads)
            if len(cfg.block_right_pads) == cfg.num_layers
            else [0] * cfg.num_layers
        )
        self.pre_conv = LookaheadConv1d(
            cfg.in_dim,
            cfg.dim,
            kernel_size=cfg.pre_kernel_size,
            right_pad=cfg.pre_right_pad,
            groups=1,
        )
        self.pre_norm = nn.LayerNorm(cfg.dim, eps=1e-6)
        self.up_proj = nn.Linear(cfg.dim, cfg.dim * cfg.upsample_factor, bias=True)
        self.up_norm = nn.LayerNorm(cfg.dim, eps=1e-6)
        self.blocks = [
            ConvNeXtBlock(
                cfg.dim,
                cfg.dim * cfg.mult,
                kernel_size=cfg.kernel_size,
                right_pad=rp,
            )
            for rp in pads
        ]
        self.final_norm = nn.LayerNorm(cfg.dim, eps=1e-6)
        self.head = nn.Linear(cfg.dim, cfg.n_fft + 2, bias=True)

        # Periodic Hann window / 1.5 (mx.fft.irfft already includes 1 / n_fft scaling).
        idx = mx.arange(cfg.n_fft, dtype=mx.float32)
        self._window_norm = (
            0.5 - 0.5 * mx.cos(2.0 * math.pi * idx / float(cfg.n_fft))
        ) / 1.5

    def _istft_centered_ola(self, spec_params: mx.array) -> mx.array:
        # spec_params: [B, S, n_fft + 2]
        bsz, n_frames, _ = spec_params.shape
        n_fft = self.cfg.n_fft
        hop = self.cfg.hop_length
        half = n_fft // 2 + 1

        log_mag = mx.clip(
            spec_params[..., :half].astype(mx.float32),
            self.cfg.log_mag_min,
            self.cfg.log_mag_max,
        )
        phase = spec_params[..., half : 2 * half].astype(mx.float32)
        mag = mx.exp(log_mag)
        re = mag * mx.cos(phase)
        im = mag * mx.sin(phase)
        # Zero imaginary parts at DC and Nyquist to match realfft / torch.irfft.
        mask_dc_nyq = mx.ones((half,), dtype=mx.float32)
        mask_dc_nyq = mx.where(
            (mx.arange(half) == 0) | (mx.arange(half) == half - 1), 0.0, mask_dc_nyq
        )
        im = im * mask_dc_nyq
        spectrum = re + 1j * im

        frames = mx.fft.irfft(spectrum, n=n_fft, axis=-1) * self._window_norm
        # Reshape into 4 quarters [B, S, 4, hop], prepend 3 zero frames and append lookahead zeros
        look = self.cfg.istft_lookahead_hops
        q_frames = frames.reshape(bsz, n_frames, 4, hop)
        zeros_lead = mx.zeros((bsz, 3, 4, hop), dtype=mx.float32)
        zeros_tail = mx.zeros((bsz, look, 4, hop), dtype=mx.float32)
        pad_q = mx.concatenate([zeros_lead, q_frames, zeros_tail], axis=1)

        total_hops = n_frames + look
        q0 = pad_q[:, 3 : 3 + total_hops, 0, :]
        q1 = pad_q[:, 2 : 2 + total_hops, 1, :]
        q2 = pad_q[:, 1 : 1 + total_hops, 2, :]
        q3 = pad_q[:, 0 : total_hops, 3, :]
        pcm = (q0 + q1 + q2 + q3).reshape(bsz, total_hops * hop)
        if look > 0:
            pcm = pcm[:, look * hop :]
        return pcm

    def __call__(self, latents: mx.array) -> mx.array:
        # latents: [B, M, 32]
        bsz, m_frames, _ = latents.shape
        h = self.pre_norm(self.pre_conv(latents))
        h = self.up_proj(h).reshape(
            bsz, m_frames * self.cfg.upsample_factor, self.cfg.dim
        )
        h = self.up_norm(h)
        for blk in self.blocks:
            h = blk(h)
        spec_params = self.head(self.final_norm(h))
        return self._istft_centered_ola(spec_params)
