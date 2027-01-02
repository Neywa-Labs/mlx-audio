"""Pure-MLX V4/V5 Prefix-LM Transformer for Pokka 1.1."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from .config import ArchConfig


class V4Attention(nn.Module):
    """GQA with QK-Norm, Gated Attention, Value Residual, and interleaved partial/full RoPE."""

    def __init__(self, arch: ArchConfig, layer_idx: int, gated_attn: bool = True):
        super().__init__()
        self.d_model = arch.d_model
        self.num_heads = arch.num_heads
        self.num_kv_heads = arch.num_kv_heads
        self.head_dim = arch.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.rope_dims = arch.rope_dims
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.gated_attn = gated_attn
        self.layer_idx = layer_idx

        proj_out = (2 * self.d_model if gated_attn else self.d_model) + 2 * self.kv_dim
        self.in_proj = nn.Linear(self.d_model, proj_out, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        if layer_idx > 0:
            self.v_res_logit = mx.zeros((1, 1, self.num_kv_heads, 1))

    def _apply_rope(self, x: mx.array, offset: int) -> mx.array:
        # x: [B, H, T, head_dim]; Pokka uses traditional interleaved RoPE.
        return mx.fast.rope(
            x,
            dims=self.rope_dims,
            traditional=True,
            base=10000.0,
            scale=1.0,
            offset=offset,
        )

    def __call__(
        self,
        x: mx.array,
        *,
        offset: int = 0,
        kv_cache: Optional[Tuple[mx.array, mx.array]] = None,
        v0: Optional[mx.array] = None,
        bidirectional: bool = False,
        kv_only: bool = False,
    ) -> Tuple[Optional[mx.array], Tuple[mx.array, mx.array], Optional[mx.array]]:
        bsz, t_len, _ = x.shape
        proj = self.in_proj(x)
        if self.gated_attn:
            q = proj[..., : self.d_model]
            gate = proj[..., self.d_model : 2 * self.d_model]
            k = proj[..., 2 * self.d_model : 2 * self.d_model + self.kv_dim]
            v = proj[..., 2 * self.d_model + self.kv_dim :]
        else:
            q = proj[..., : self.d_model]
            gate = None
            k = proj[..., self.d_model : self.d_model + self.kv_dim]
            v = proj[..., self.d_model + self.kv_dim :]

        k = k.reshape(bsz, t_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, t_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v_raw = v if self.layer_idx == 0 else None

        k = self._apply_rope(self.k_norm(k), offset)

        if self.layer_idx > 0 and v0 is not None and hasattr(self, "v_res_logit"):
            lam = mx.sigmoid(self.v_res_logit.astype(mx.float32)).reshape(
                1, self.num_kv_heads, 1, 1
            )
            v = ((1.0 - lam) * v.astype(mx.float32) + lam * v0.astype(mx.float32)).astype(
                v.dtype
            )

        if kv_cache is not None:
            k = mx.concatenate([kv_cache[0], k], axis=2)
            v = mx.concatenate([kv_cache[1], v], axis=2)
        new_cache = (k, v)

        if kv_only:
            return None, new_cache, v_raw

        q = q.reshape(bsz, t_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = self._apply_rope(self.q_norm(q), offset)

        mask = None if (bidirectional or t_len == 1) else "causal"
        attn_out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=mask
        )
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(bsz, t_len, self.d_model)
        if gate is not None:
            attn_out = attn_out * mx.sigmoid(gate)
        return self.out_proj(attn_out), new_cache, v_raw


class V4TransformerLayer(nn.Module):
    """Gemma-3 style 4-norm RMSNorm + SwiGLU block."""

    def __init__(self, arch: ArchConfig, layer_idx: int):
        super().__init__()
        self.four_norm = arch.four_norm
        self.norm1 = nn.RMSNorm(arch.d_model, eps=1e-6)
        if arch.four_norm:
            self.norm1_post = nn.RMSNorm(arch.d_model, eps=1e-6)
        self.self_attn = V4Attention(arch, layer_idx=layer_idx, gated_attn=True)
        self.norm2 = nn.RMSNorm(arch.d_model, eps=1e-6)
        if arch.four_norm:
            self.norm2_post = nn.RMSNorm(arch.d_model, eps=1e-6)
        self.linear1 = nn.Linear(arch.d_model, 2 * arch.dim_feedforward, bias=False)
        self.linear2 = nn.Linear(arch.dim_feedforward, arch.d_model, bias=False)

    def __call__(
        self,
        x: mx.array,
        *,
        offset: int = 0,
        kv_cache: Optional[Tuple[mx.array, mx.array]] = None,
        v0: Optional[mx.array] = None,
        bidirectional: bool = False,
        kv_only: bool = False,
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array], Optional[mx.array]]:
        attn_out, new_cache, v_raw = self.self_attn(
            self.norm1(x),
            offset=offset,
            kv_cache=kv_cache,
            v0=v0,
            bidirectional=bidirectional,
            kv_only=kv_only,
        )
        if kv_only or attn_out is None:
            return x, new_cache, v_raw
        if self.four_norm:
            attn_out = self.norm1_post(attn_out)
        x = x + attn_out
        ff_in = self.linear1(self.norm2(x))
        gate, up = mx.split(ff_in, 2, axis=-1)
        ff_out = self.linear2(nn.silu(gate) * up)
        if self.four_norm:
            ff_out = self.norm2_post(ff_out)
        return x + ff_out, new_cache, v_raw


class V4Transformer(nn.Module):
    def __init__(self, arch: ArchConfig):
        super().__init__()
        self.arch = arch
        self.layers = [
            V4TransformerLayer(arch, layer_idx=i) for i in range(arch.num_layers)
        ]

    def prefill(
        self, x: mx.array, bidirectional: bool = True
    ) -> Tuple[List[Tuple[mx.array, mx.array]], int]:
        caches: List[Tuple[mx.array, mx.array]] = []
        v0: Optional[mx.array] = None
        n_layers = len(self.layers)
        for idx, layer in enumerate(self.layers):
            kv_only = bidirectional and (idx + 1 == n_layers)
            x, kv, v_raw = layer(
                x,
                offset=0,
                kv_cache=None,
                v0=v0,
                bidirectional=bidirectional,
                kv_only=kv_only,
            )
            if idx == 0:
                v0 = v_raw
            caches.append(kv)
        return caches, x.shape[1]

    def step(
        self,
        x: mx.array,
        caches: List[Tuple[mx.array, mx.array]],
        offset: int,
    ) -> Tuple[mx.array, List[Tuple[mx.array, mx.array]]]:
        new_caches: List[Tuple[mx.array, mx.array]] = []
        v0: Optional[mx.array] = None
        for idx, layer in enumerate(self.layers):
            x, kv, v_raw = layer(
                x,
                offset=offset,
                kv_cache=caches[idx],
                v0=v0,
                bidirectional=False,
                kv_only=False,
            )
            if idx == 0:
                v0 = v_raw
            new_caches.append(kv)
        return x, new_caches
