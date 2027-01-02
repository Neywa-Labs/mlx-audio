"""Pure-MLX Chotu-TTS v0.3 looped XSA-SWA acoustic predictor (80 Hz)."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import PredictorConfig

N_POS_FEAT = 6


def _apply_rope_split(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return mx.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


def _exclusive_self_attention_proj(y: mx.array, v: mx.array) -> mx.array:
    """XSA: remove the self-value direction from attention output."""
    s = mx.sqrt(mx.sum(v * v, axis=-1, keepdims=True)) + 1e-6
    return y - (mx.sum(y * v, axis=-1, keepdims=True) / (s * s)) * v


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, ffn_mult: int = 2):
        super().__init__()
        self.hidden_dim = int(dim * ffn_mult)
        self.w_gate_up = nn.Linear(dim, 2 * self.hidden_dim, bias=True)
        self.w_down = nn.Linear(self.hidden_dim, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        gate, up = mx.split(self.w_gate_up(x), 2, axis=-1)
        return self.w_down(nn.silu(gate) * up)


class LoopedXSASWABlock(nn.Module):
    """Weight-tied K-loop XSA-SWA block with pinned NoPE attention sinks."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_loops: int = 4,
        window: int = 60,
        lookahead: int = 2,
        num_sinks: int = 2,
        ffn_mult: int = 2,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.num_loops = int(num_loops)
        self.window = int(window)
        self.lookahead = int(lookahead)
        self.num_sinks = int(num_sinks)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self._rope_base = float(rope_base)

        self.loop_emb = mx.zeros((self.num_loops, 1, 1, self.dim), dtype=mx.float32)
        self.sink_k = mx.zeros(
            (self.num_loops, 1, self.num_heads, self.num_sinks, self.head_dim),
            dtype=mx.float32,
        )
        self.sink_v = mx.zeros(
            (self.num_loops, 1, self.num_heads, self.num_sinks, self.head_dim),
            dtype=mx.float32,
        )

        self.norm1 = nn.LayerNorm(self.dim, eps=1e-5)
        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=True)
        self.out_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.norm2 = nn.LayerNorm(self.dim, eps=1e-5)
        self.ffn = SwiGLUFFN(self.dim, ffn_mult=ffn_mult)

        self._inv_freq = 1.0 / (
            self._rope_base
            ** (mx.arange(0, self.head_dim, 2, dtype=mx.float32) / self.head_dim)
        )

    def _rope_cos_sin(self, seq_len: int) -> Tuple[mx.array, mx.array]:
        pos = mx.arange(seq_len, dtype=mx.float32)
        freqs = pos[:, None] * self._inv_freq[None, :]
        return (
            mx.cos(freqs)[None, None, :, :],
            mx.sin(freqs)[None, None, :, :],
        )

    def _film(
        self, h: mx.array, loop_idx: int, film: Optional[mx.array]
    ) -> mx.array:
        if film is None:
            return h
        scale = film[:, loop_idx, 0][:, None, :]
        shift = film[:, loop_idx, 1][:, None, :]
        return h * (1.0 + scale) + shift

    def __call__(
        self, x: mx.array, film: Optional[mx.array] = None
    ) -> mx.array:
        bsz, seq_len, _ = x.shape
        cos, sin = self._rope_cos_sin(seq_len)

        block_q = 64 if seq_len <= 256 else 128
        h = x
        for loop_idx in range(self.num_loops):
            h_in = self._film(self.norm1(h + self.loop_emb[loop_idx]), loop_idx, film)
            qkv = self.qkv(h_in).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
            q = _apply_rope_split(qkv[:, :, 0].transpose(0, 2, 1, 3), cos, sin)
            k = _apply_rope_split(qkv[:, :, 1].transpose(0, 2, 1, 3), cos, sin)
            v = qkv[:, :, 2].transpose(0, 2, 1, 3)

            sk = mx.broadcast_to(
                self.sink_k[loop_idx], (bsz, self.num_heads, self.num_sinks, self.head_dim)
            )
            sv = mx.broadcast_to(
                self.sink_v[loop_idx], (bsz, self.num_heads, self.num_sinks, self.head_dim)
            )

            y_chunks = []
            for q0 in range(0, seq_len, block_q):
                q1 = min(seq_len, q0 + block_q)
                k0 = max(0, q0 - self.window + 1)
                k1 = min(seq_len, q1 + self.lookahead)
                q_pos = mx.arange(q0, q1, dtype=mx.int32)[:, None]
                k_pos = mx.arange(k0, k1, dtype=mx.int32)[None, :]
                win_valid = (k_pos >= (q_pos - self.window + 1)) & (
                    k_pos <= (q_pos + self.lookahead)
                )
                sink_valid = mx.ones((q1 - q0, self.num_sinks), dtype=mx.bool_)
                valid = mx.concatenate([sink_valid, win_valid], axis=1)[None, None, :, :]
                bias = mx.where(valid, 0.0, -1e9).astype(x.dtype)

                k_full = mx.concatenate([sk, k[:, :, k0:k1, :]], axis=2)
                v_full = mx.concatenate([sv, v[:, :, k0:k1, :]], axis=2)
                scores = mx.matmul(q[:, :, q0:q1, :], k_full.transpose(0, 1, 3, 2)) * self.scale
                attn = mx.softmax(scores + bias, axis=-1)
                y_chunks.append(mx.matmul(attn, v_full))

            y = y_chunks[0] if len(y_chunks) == 1 else mx.concatenate(y_chunks, axis=2)
            z = _exclusive_self_attention_proj(y, v)
            z = z.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.dim)
            h = h + self.out_proj(z)
            h = h + self.ffn(self.norm2(h))
        return h


class ChotuV03Predictor(nn.Module):
    """Chotu-TTS v0.3 acoustic predictor matching `pred_state_dict`."""

    def __init__(self, cfg: PredictorConfig):
        super().__init__()
        self.cfg = cfg
        self.enc_dim = cfg.enc_dim
        self.dec_dim = cfg.dec_dim
        self.dec_loops = cfg.dec_loops
        self.n_mcep = cfg.n_mcep
        self.n_bap = cfg.n_bap
        self.n_latent = cfg.n_latent

        self.emb = nn.Embedding(cfg.vocab_size, cfg.enc_dim)
        self.voice_table = mx.zeros((cfg.num_speakers, cfg.voice_dim), dtype=mx.float32)

        self.encoder = LoopedXSASWABlock(
            cfg.enc_dim,
            cfg.enc_heads,
            cfg.enc_loops,
            window=cfg.enc_window,
            lookahead=cfg.enc_lookahead,
            num_sinks=cfg.enc_sinks,
        )
        self.dur_head = [
            nn.Linear(cfg.enc_dim, 32, bias=True),
            nn.SiLU(),
            nn.Linear(32, 1, bias=True),
        ]

        self.dec_in = nn.Linear(cfg.enc_dim + N_POS_FEAT, cfg.dec_dim, bias=True)
        self.dec_spk_proj = nn.Linear(cfg.dec_spk_dim, cfg.dec_dim, bias=True)
        self.dec_film = [
            nn.Linear(cfg.dec_spk_dim, cfg.film_hidden, bias=True),
            nn.SiLU(),
            nn.Linear(cfg.film_hidden, cfg.dec_loops * 2 * cfg.dec_dim, bias=True),
        ]
        self.decoder = LoopedXSASWABlock(
            cfg.dec_dim,
            cfg.dec_heads,
            cfg.dec_loops,
            window=cfg.dec_window,
            lookahead=cfg.dec_lookahead,
            num_sinks=cfg.dec_sinks,
        )
        out_dim = 2 + cfg.n_mcep + cfg.n_bap + cfg.n_latent + 1
        self.out_head = nn.Linear(cfg.dec_dim, out_dim, bias=True)

        self.lf0_mean = mx.array(5.0, dtype=mx.float32)
        self.lf0_std = mx.array(0.35, dtype=mx.float32)
        self.mcep_mean = mx.zeros((cfg.n_mcep,), dtype=mx.float32)
        self.mcep_std = mx.ones((cfg.n_mcep,), dtype=mx.float32)

    def _run_dur_head(self, enc: mx.array) -> mx.array:
        return self.dur_head[2](nn.silu(self.dur_head[0](enc))).squeeze(-1)

    def _film_from_voice(self, dec_spk: mx.array) -> mx.array:
        bsz = dec_spk.shape[0]
        h = self.dec_film[2](nn.silu(self.dec_film[0](dec_spk)))
        return h.reshape(bsz, self.dec_loops, 2, self.dec_dim)

    @staticmethod
    def build_expansion_single(
        enc_1: mx.array, durs_np: np.ndarray, frame_offset: int = 0
    ) -> Tuple[mx.array, mx.array]:
        durs_i = np.maximum(durs_np.astype(np.int64), 1)
        t_len = int(durs_i.sum())
        idx_np = np.repeat(np.arange(len(durs_i), dtype=np.int32), durs_i)
        starts_np = np.cumsum(durs_i) - durs_i
        j_within = (np.arange(t_len, dtype=np.float32) - starts_np[idx_np].astype(np.float32))
        dur_f = durs_i[idx_np].astype(np.float32)
        frac = np.where(dur_f > 1.0, j_within / np.maximum(dur_f - 1.0, 1.0), 0.5)
        pos_start = np.minimum(j_within, 10.0) / 10.0
        pos_end = np.minimum(dur_f - 1.0 - j_within, 10.0) / 10.0
        log_dur = np.log(dur_f)
        t_abs = np.arange(t_len, dtype=np.float32) + float(frame_offset)
        stream_pos = np.tanh(t_abs / 300.0)
        pos_feats = np.stack(
            [frac, frac * frac, pos_start, pos_end, log_dur, stream_pos], axis=-1
        )[None, :, :].astype(np.float32)
        idx_mx = mx.array(idx_np, dtype=mx.int32)
        return enc_1[:, idx_mx, :], mx.array(pos_feats, dtype=mx.float32)

    def infer_from_voice(
        self, phoneme_ids: mx.array, voice_vec: mx.array, speed: float = 1.0
    ) -> Tuple[np.ndarray, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
        enc_spk = voice_vec[:, : self.enc_dim]
        dec_spk = voice_vec[:, self.enc_dim :]

        x = self.emb(phoneme_ids) + enc_spk[:, None, :]
        enc = self.encoder(x, film=None)
        log_dur = self._run_dur_head(enc)
        mx.eval(log_dur)

        durs_f = np.exp(np.clip(np.asarray(log_dur[0], dtype=np.float32), 0.0, 4.5))
        if abs(speed - 1.0) > 1e-4:
            durs_f = durs_f / float(speed)
        durs_np = np.maximum(np.round(durs_f), 1.0).astype(np.int64)

        exp_enc, pos_feats = self.build_expansion_single(enc, durs_np)
        h = self.dec_in(mx.concatenate([exp_enc, pos_feats], axis=-1)) + self.dec_spk_proj(
            dec_spk
        )[:, None, :]
        h = self.decoder(h, film=self._film_from_voice(dec_spk))
        out = self.out_head(h)

        lf0 = mx.clip(out[:, :, 0] * self.lf0_std + self.lf0_mean, 3.85, 6.2)
        voi = mx.sigmoid(out[:, :, 1])
        mcep = out[:, :, 2 : 2 + self.n_mcep] * self.mcep_std + self.mcep_mean
        bap = 0.03 + 0.97 * mx.sigmoid(
            out[:, :, 2 + self.n_mcep : 2 + self.n_mcep + self.n_bap]
        )
        lat_s = 2 + self.n_mcep + self.n_bap
        lat = out[:, :, lat_s : lat_s + self.n_latent]
        energy = out[:, :, -1]
        return durs_np, lf0, voi, mcep, bap, lat, energy
