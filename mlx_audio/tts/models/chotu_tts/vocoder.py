"""Pure-MLX Chotu-TTS v0.3 DSP neural vocoder (80 Hz -> 24 kHz)."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import VocoderConfig

FS = 24000
HOP_80HZ = 300
WIN_OUT = 512
OLA_TAIL = 212
N_BINS = 257
N_MCEP = 48
N_BAP = 5
BLK_DILATIONS = (1, 2, 4, 8)


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _make_mel_basis(n_bins: int = N_BINS, n_mcep: int = N_MCEP, fs: int = FS) -> np.ndarray:
    freqs = np.linspace(0.0, fs / 2.0, n_bins, dtype=np.float64)
    u = _hz_to_mel(freqs) / _hz_to_mel(np.array(fs / 2.0, dtype=np.float64))
    m = np.arange(n_mcep, dtype=np.float64)[:, None]
    return np.cos(np.pi * m * u[None, :]).astype(np.float32)


def _make_phi_min(phi_syn: np.ndarray, n_fft: int = WIN_OUT) -> np.ndarray:
    n_bins = n_fft // 2 + 1
    eye = np.eye(n_bins, dtype=np.float64)
    ceps = np.fft.irfft(eye, n=n_fft, axis=1)
    win = np.zeros(n_fft, dtype=np.float64)
    win[0] = 1.0
    win[1 : n_fft // 2] = 2.0
    win[n_fft // 2] = 1.0
    spec_min = np.fft.rfft(ceps * win[None, :], n=n_fft, axis=1)
    phi_min_mat = (-spec_min.imag).astype(np.float64)
    return (phi_syn.astype(np.float64) @ phi_min_mat).astype(np.float32)


def _make_bap_matrix(n_bins: int = N_BINS, fs: int = FS) -> np.ndarray:
    edges = (0.0, 1000.0, 2000.0, 4000.0, 8000.0, fs / 2.0)
    freqs = np.linspace(0.0, fs / 2.0, n_bins, dtype=np.float64)
    centers = np.array([0.5 * (edges[i] + edges[i + 1]) for i in range(N_BAP)], dtype=np.float64)
    mat = np.zeros((N_BAP, n_bins), dtype=np.float64)
    for i in range(N_BAP):
        left = centers[i - 1] if i > 0 else -1.0
        mid = centers[i]
        right = centers[i + 1] if i + 1 < N_BAP else fs
        up = np.ones(n_bins) if i == 0 else np.clip((freqs - left) / max(mid - left, 1e-8), 0.0, 1.0)
        dn = (
            np.ones(n_bins)
            if i == N_BAP - 1
            else np.clip((right - freqs) / max(right - mid, 1e-8), 0.0, 1.0)
        )
        mat[i] = np.minimum(up, dn)
    mat = mat / np.maximum(mat.sum(axis=0, keepdims=True), 1e-8)
    return mat.astype(np.float32)


class ChannelNorm1d(nn.Module):
    """LayerNorm over the channel axis of `[B, T, C]`."""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.weight = mx.ones((1, 1, channels), dtype=mx.float32)
        self.bias = mx.zeros((1, 1, channels), dtype=mx.float32)
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        mean = mx.mean(x, axis=-1, keepdims=True)
        var = mx.mean((x - mean) ** 2, axis=-1, keepdims=True)
        return (x - mean) * mx.rsqrt(var + self.eps) * self.weight + self.bias


class CausalConvNeXt1dBlockFiLM(nn.Module):
    def __init__(
        self, dim: int, mid_dim: int, kernel_size: int = 7, dilation: int = 1
    ):
        super().__init__()
        self.pad_left = (kernel_size - 1) * dilation
        self.dwconv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, dilation=dilation, groups=dim, bias=True
        )
        self.norm = ChannelNorm1d(dim)
        self.pw1 = nn.Conv1d(dim, mid_dim, kernel_size=1, bias=True)
        self.pw2 = nn.Conv1d(mid_dim, dim, kernel_size=1, bias=True)

    def __call__(
        self, x: mx.array, scale: mx.array, shift: mx.array
    ) -> mx.array:
        # x: [B, T, C], scale/shift: [B, 1, C]
        h = self.dwconv(mx.pad(x, [(0, 0), (self.pad_left, 0), (0, 0)]))
        h = self.norm(h) * (1.0 + scale) + shift
        h = self.pw2(nn.silu(self.pw1(h)))
        return x + h


class ChotuV03Vocoder(nn.Module):
    """Chotu-TTS v0.3 DSP neural vocoder matching `vocoder_state_dict`."""

    def __init__(self, cfg: VocoderConfig):
        super().__init__()
        self.cfg = cfg
        self.dim = cfg.dim
        self.la = cfg.lookahead
        self.stem_pad_left = 4 - self.la
        self.in_dim = 1 + 1 + N_MCEP + N_BAP + cfg.latent_dim + 1  # 88

        self.stem = [
            nn.Conv1d(self.in_dim, cfg.dim, kernel_size=5, bias=True),
            ChannelNorm1d(cfg.dim),
        ]
        self.blocks = [
            CausalConvNeXt1dBlockFiLM(cfg.dim, cfg.mid_dim, kernel_size=7, dilation=d)
            for d in BLK_DILATIONS
        ]
        self.voc_film = [
            nn.Linear(cfg.spk_dim, cfg.film_hidden, bias=True),
            nn.SiLU(),
            nn.Linear(cfg.film_hidden, len(self.blocks) * 2 * cfg.dim, bias=True),
        ]
        self.out_norm = ChannelNorm1d(cfg.dim)
        self.head0 = nn.Linear(cfg.dim, cfg.head_mid, bias=True)
        self.head2 = nn.Linear(cfg.head_mid, 3 * N_BINS, bias=True)
        self.tilt_head = nn.Linear(cfg.dim, 1, bias=True)
        self.creak_head = nn.Linear(cfg.head_mid, 1, bias=True)
        self.min_phase_scale = mx.array(0.5, dtype=mx.float32)

        w = np.ones(WIN_OUT, dtype=np.float32)
        ov = OLA_TAIL
        ramp = 0.5 * (1.0 - np.cos(np.pi * (np.arange(ov, dtype=np.float32) + 0.5) / ov))
        w[:ov] = ramp
        w[-ov:] = ramp[::-1]
        w_sqrt = np.sqrt(w).astype(np.float32)

        phi_syn = _make_mel_basis(N_BINS, N_MCEP, FS)
        phi_min = _make_phi_min(phi_syn, WIN_OUT)
        phi_fused = np.concatenate([phi_syn, phi_min], axis=1).astype(np.float32)
        bap_mat = _make_bap_matrix(N_BINS, FS)

        self.w_sqrt = mx.array(w_sqrt)
        self.win_n = mx.arange(WIN_OUT, dtype=mx.float32)
        self.phi_fused = mx.array(phi_fused)
        self.bap_mat = mx.array(bap_mat)

        rng = np.random.default_rng(12345)
        n_frames = 64
        noise_spec = np.fft.rfft(
            rng.standard_normal((n_frames, WIN_OUT)).astype(np.float32) * w_sqrt[None, :],
            axis=-1,
        )
        self.noise_re = mx.array(noise_spec.real.astype(np.float32))
        self.noise_im = mx.array(noise_spec.imag.astype(np.float32))

        creak_wavs = np.zeros((n_frames, WIN_OUT), dtype=np.float32)
        for fi in range(n_frames):
            x = np.fft.rfft(rng.standard_normal(WIN_OUT).astype(np.float32))
            x[int(3000.0 * WIN_OUT / FS) + 1 :] = 0.0
            cr = np.fft.irfft(x, WIN_OUT).astype(np.float32)
            cr = cr / max(float(np.sqrt(np.mean(cr**2))), 1e-6)
            creak_wavs[fi] = cr * w_sqrt
        creak_spec = np.fft.rfft(creak_wavs, axis=-1)
        self.creak_re = mx.array(creak_spec.real.astype(np.float32))
        self.creak_im = mx.array(creak_spec.imag.astype(np.float32))

    def _film(self, dec_spk: mx.array) -> mx.array:
        bsz = dec_spk.shape[0]
        h = self.voc_film[2](nn.silu(self.voc_film[0](dec_spk)))
        return h.reshape(bsz, len(self.blocks), 2, self.dim)

    def _synth_frames(
        self,
        f0_s: mx.array,
        p_start: mx.array,
        raw_r: mx.array,
        h48: mx.array,
        v_c: mx.array,
        mcep_80: mx.array,
        bap_80: mx.array,
        idx: mx.array,
    ) -> mx.array:
        two_pi = 2.0 * math.pi
        omega = (two_pi / FS) * f0_s[:, :, None]
        theta = p_start[:, :, None] + omega * self.win_n[None, None, :]
        k_nyq = mx.maximum(mx.floor((0.45 * FS) / f0_s), 1.0)[:, :, None]
        r = 0.55 + 0.435 * mx.sigmoid(raw_r + 1.5)
        r2 = r * r
        rk = mx.power(r, k_nyq)
        cos_t = mx.cos(theta)
        num = (
            r * cos_t
            - r2
            - (rk * r) * mx.cos((k_nyq + 1.0) * theta)
            + (rk * r2) * mx.cos(k_nyq * theta)
        )
        denom = 1.0 - 2.0 * r * cos_t + r2
        rms = mx.sqrt(0.5 * r2 * (1.0 - rk * rk) / (1.0 - r2) + 1e-8)
        v_scaled = v_c[:, :, None] / rms
        h_frames = ((num / denom) * v_scaled) * self.w_sqrt[None, None, :]

        xh = mx.fft.rfft(h_frames, n=WIN_OUT, axis=-1)
        xh_re = mx.real(xh)
        xh_im = mx.imag(xh)

        xn_re = self.noise_re[idx][None, :, :]
        xn_im = self.noise_im[idx][None, :, :]
        creak_g = 0.15 * mx.sigmoid(self.creak_head(h48)) * v_c[:, :, None]
        xh_re = xh_re + creak_g * self.creak_re[idx][None, :, :]
        xh_im = xh_im + creak_g * self.creak_im[idx][None, :, :]

        raw = self.head2(h48)
        g_re_d = raw[:, :, :N_BINS]
        g_im_d = raw[:, :, N_BINS : 2 * N_BINS]
        log_n_d = raw[:, :, 2 * N_BINS :]

        mcep_proj = mx.matmul(mcep_80, self.phi_fused)
        log_env = mx.clip(mcep_proj[:, :, :N_BINS], -12.0, 6.0)
        phi_min = mcep_proj[:, :, N_BINS:] * self.min_phase_scale
        gate = mx.sigmoid(
            (mcep_80[:, :, 0:1] - self.cfg.silence_gate_thresh)
            * self.cfg.silence_gate_slope
        )
        env_mag = mx.exp(log_env) * gate

        g_re = env_mag * (1.0 + g_re_d)
        g_im = env_mag * g_im_d
        cp = mx.cos(phi_min)
        sp = mx.sin(phi_min)
        g_re, g_im = g_re * cp - g_im * sp, g_re * sp + g_im * cp

        aper = mx.clip(mx.matmul(bap_80, self.bap_mat), 0.03, 1.0)
        n_mag = (
            env_mag
            * (1.0 - v_c[:, :, None] * (1.0 - aper))
            * mx.exp(mx.clip(log_n_d, -4.0, 3.0))
        )

        y_re = xh_re * g_re - xh_im * g_im + xn_re * n_mag
        y_im = xh_re * g_im + xh_im * g_re + xn_im * n_mag
        y_spec = y_re + 1j * y_im
        return mx.fft.irfft(y_spec, n=WIN_OUT, axis=-1) * self.w_sqrt[None, None, :]

    def __call__(
        self,
        log_f0_80: mx.array,
        v_80: mx.array,
        mcep_80: mx.array,
        bap_80: mx.array,
        lat_80: mx.array,
        energy_80: mx.array,
        dec_spk: mx.array,
    ) -> mx.array:
        bsz, t_syn = log_f0_80.shape
        v_c = mx.clip(v_80, 0.0, 1.0)
        feat = mx.concatenate(
            [
                ((log_f0_80 - 5.2) * 2.5)[:, :, None],
                v_c[:, :, None],
                mcep_80 * 0.25,
                bap_80,
                lat_80,
                energy_80[:, :, None],
            ],
            axis=-1,
        )

        film = self._film(dec_spk)
        h = self.stem[1](
            self.stem[0](mx.pad(feat, [(0, 0), (self.stem_pad_left, self.la), (0, 0)]))
        )
        for bi, blk in enumerate(self.blocks):
            h = blk(h, film[:, bi, 0][:, None, :], film[:, bi, 1][:, None, :])
        h_norm = self.out_norm(h)
        raw_r = self.tilt_head(h_norm)
        h48 = nn.gelu(self.head0(h_norm))

        n_samples = t_syn * HOP_80HZ
        two_pi = 2.0 * math.pi
        f0_s = mx.exp(mx.clip(log_f0_80, 3.85, 6.2))
        dphi = (two_pi / FS) * f0_s * HOP_80HZ
        dphi = dphi - two_pi * mx.floor(dphi / two_pi)
        p_end = mx.cumsum(dphi, axis=1)
        p_start = mx.concatenate(
            [mx.zeros((bsz, 1), dtype=mx.float32), p_end[:, :-1]], axis=1
        )
        p_start = p_start - two_pi * mx.floor(p_start / two_pi)

        idx = (mx.arange(t_syn, dtype=mx.int32) * 7) % 64
        y_frames = self._synth_frames(
            f0_s, p_start, raw_r, h48, v_c, mcep_80, bap_80, idx
        )
        prev_tails = mx.concatenate(
            [
                mx.zeros((bsz, 1, OLA_TAIL), dtype=mx.float32),
                y_frames[:, :-1, HOP_80HZ:],
            ],
            axis=1,
        )
        out = mx.concatenate(
            [
                y_frames[:, :, :OLA_TAIL] + prev_tails,
                y_frames[:, :, OLA_TAIL:HOP_80HZ],
            ],
            axis=2,
        ).reshape(bsz, n_samples)
        return mx.clip(out, -0.99, 0.99)
