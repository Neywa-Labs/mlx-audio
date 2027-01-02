"""1-step LSD FlowNet for Pokka 1.1 (pure MLX)."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .config import ArchConfig


class FlowResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.in_ln = nn.LayerNorm(dim, eps=1e-6)
        # Indexed list matches checkpoint keys: mlp.0 and mlp.2
        self.mlp = [
            nn.Linear(dim, dim, bias=True),
            nn.SiLU(),
            nn.Linear(dim, dim, bias=True),
        ]

    def __call__(
        self, x: mx.array, shift: mx.array, scale: mx.array, gate: mx.array
    ) -> mx.array:
        u = self.in_ln(x) * (1.0 + scale) + shift
        h = self.mlp[2](nn.silu(self.mlp[0](u)))
        return x + gate * h


class FlowFinalLayer(nn.Module):
    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, out_dim, bias=True)

    def __call__(self, x: mx.array, shift: mx.array, scale: mx.array) -> mx.array:
        mean = mx.mean(x, axis=-1, keepdims=True)
        var = mx.mean((x - mean) ** 2, axis=-1, keepdims=True)
        u = (x - mean) * mx.rsqrt(var + 1e-6)
        u = u * (1.0 + scale) + shift
        return self.linear(u)


class FlowNet(nn.Module):
    """Pre-fused 1-step LSD flow matching head matching Pokka Q8/FP32 safetensors."""

    def __init__(self, arch: ArchConfig):
        super().__init__()
        c = arch.flow_dim
        depth = arch.flow_depth
        self.model_channels = c
        self.depth = depth
        self.in_channels = arch.ldim

        self.input_proj = nn.Linear(arch.ldim, c, bias=True)
        self.cond_embed = nn.Linear(arch.cond_dim, c, bias=True)
        self.t_const = mx.zeros((c,), dtype=mx.float32)
        self.fused_adaln = nn.Linear(c, (3 * depth + 2) * c, bias=True)
        self.res_blocks = [FlowResBlock(c) for _ in range(depth)]
        self.final_layer = FlowFinalLayer(c, arch.ldim)

    def step_1(self, z: mx.array, noise: mx.array) -> mx.array:
        c = self.model_channels
        noise_f = noise.astype(mx.float32)
        hf = self.input_proj(noise_f).astype(mx.float32)
        yf_act = nn.silu(
            self.cond_embed(z).astype(mx.float32) + self.t_const.astype(mx.float32)
        )
        mods = self.fused_adaln(yf_act).astype(mx.float32)

        off = 0
        for blk in self.res_blocks:
            sh = mods[..., off : off + c]
            sc = mods[..., off + c : off + 2 * c]
            gt = mods[..., off + 2 * c : off + 3 * c]
            off += 3 * c
            hf = blk(hf, sh, sc, gt)

        f_sh = mods[..., off : off + c]
        f_sc = mods[..., off + c : off + 2 * c]
        vel = self.final_layer(hf, f_sh, f_sc).astype(mx.float32)
        return noise_f + vel
