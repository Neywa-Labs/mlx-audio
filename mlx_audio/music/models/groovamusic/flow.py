# Copyright © 2026 Neywa Labs Inc.
# Adapted from inclusionAI/GroovaMusic (GroovaMusic Academic Research License)
# and OpenBMB/VoxCPM (Apache-2.0).

"""Flow-matching acoustic head (MiniCPM4 bidirectional DiT + CFG-Zero* + APG)."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import CfmConfig, MiniCPM4Config


def _rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    return mx.fast.rms_norm(x, weight.astype(x.dtype), eps)


class MiniCPMRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((hidden_size,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return _rms_norm(x, self.weight, self.eps)


class MiniCPMAttention(nn.Module):
    def __init__(self, config: MiniCPM4Config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = (
            config.hidden_size // config.num_attention_heads
            if config.kv_channels is None
            else config.kv_channels
        )
        self.rope_theta = float(config.rope_theta)
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=False
        )

    def __call__(
        self,
        x: mx.array,
        attention_mask: mx.array | None = None,
    ) -> mx.array:
        bsz, q_len, _ = x.shape
        q = (
            self.q_proj(x)
            .reshape(bsz, q_len, self.num_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        k = (
            self.k_proj(x)
            .reshape(bsz, q_len, self.num_kv_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        v = (
            self.v_proj(x)
            .reshape(bsz, q_len, self.num_kv_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )

        q = mx.fast.rope(
            q,
            self.head_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=0,
        )
        k = mx.fast.rope(
            k,
            self.head_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=0,
        )

        attn = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=attention_mask
        )
        attn = attn.transpose(0, 2, 1, 3).reshape(
            bsz, q_len, self.num_heads * self.head_dim
        )
        return self.o_proj(attn)


class MiniCPMMLP(nn.Module):
    def __init__(self, config: MiniCPM4Config):
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class MiniCPMDecoderLayer(nn.Module):
    def __init__(self, config: MiniCPM4Config):
        super().__init__()
        self.self_attn = MiniCPMAttention(config)
        self.mlp = MiniCPMMLP(config)
        self.input_layernorm = MiniCPMRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = MiniCPMRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def __call__(
        self,
        x: mx.array,
        attention_mask: mx.array | None = None,
    ) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x), attention_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class MiniCPMModel(nn.Module):
    """Bidirectional transformer used by FlowHead with optional cond_free_layers."""

    def __init__(self, config: MiniCPM4Config):
        super().__init__()
        self.config = config
        self.layers = [
            MiniCPMDecoderLayer(config) for _ in range(config.num_hidden_layers)
        ]
        self.norm = MiniCPMRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._mask_cache: dict[tuple[int, int, int], mx.array] = {}

    def _history_mask(self, length: int, start: int, end: int) -> mx.array:
        key = (length, start, end)
        mask = self._mask_cache.get(key)
        if mask is None:
            m = np.ones((length, length), dtype=bool)
            m[:start, start:end] = False
            m[end:, start:end] = False
            mask = mx.array(m)
            self._mask_cache[key] = mask
        return mask

    def __call__(
        self,
        x: mx.array,
        cond_key_range: tuple[int, int] | None = None,
    ) -> mx.array:
        length = x.shape[1]
        history_mask = None
        if cond_key_range is not None and self.config.cond_free_layers:
            start, end = cond_key_range
            if not 0 <= start <= end <= length:
                raise ValueError("Invalid history token range")
            history_mask = self._history_mask(length, start, end)
        for idx, layer in enumerate(self.layers):
            layer_mask = history_mask if idx < self.config.cond_free_layers else None
            x = layer(x, attention_mask=layer_mask)
        return self.norm(x)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("SinusoidalPosEmb requires even dim")
        self.dim = dim
        half_dim = dim // 2
        emb = math.log(10000.0) / (half_dim - 1)
        self._inv_freq = mx.exp(mx.arange(half_dim, dtype=mx.float32) * -emb)

    def __call__(self, x: mx.array, scale: float = 1000.0) -> mx.array:
        if x.ndim < 1:
            x = x[None]
        emb = scale * x.astype(mx.float32)[:, None] * self._inv_freq[None, :]
        return mx.concatenate([mx.sin(emb), mx.cos(emb)], axis=-1)


class TimestepEmbedding(nn.Module):
    def __init__(
        self, in_channels: int, time_embed_dim: int, out_dim: int | None = None
    ):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, bias=True)
        self.linear_2 = nn.Linear(time_embed_dim, out_dim or time_embed_dim, bias=True)

    def __call__(self, sample: mx.array) -> mx.array:
        return self.linear_2(nn.silu(self.linear_1(sample)))


class FlowHead(nn.Module):
    """Velocity estimator predicting the next acoustic patch."""

    def __init__(self, config: MiniCPM4Config, in_channels: int = 64):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.config = config

        self.in_proj = nn.Linear(in_channels, config.hidden_size, bias=True)
        self.cond_proj = nn.Linear(in_channels, config.hidden_size, bias=True)
        self.out_proj = nn.Linear(config.hidden_size, in_channels, bias=True)

        self.time_embeddings = SinusoidalPosEmb(config.hidden_size)
        self.time_mlp = TimestepEmbedding(config.hidden_size, config.hidden_size)
        self.delta_time_mlp = TimestepEmbedding(config.hidden_size, config.hidden_size)
        self.decoder = MiniCPMModel(config)

    def __call__(
        self,
        x: mx.array,
        mu: mx.array,
        t: mx.array,
        cond: mx.array,
        dt: mx.array,
    ) -> mx.array:
        # x: [N, C, T], mu: [N, hidden] or [N, 2*hidden], cond: [N, C, T']
        x_h = self.in_proj(x.transpose(0, 2, 1))
        cond_h = self.cond_proj(cond.transpose(0, 2, 1))
        prefix = cond_h.shape[1]

        t_emb = self.time_mlp(self.time_embeddings(t).astype(x_h.dtype))
        dt_emb = self.delta_time_mlp(self.time_embeddings(dt).astype(x_h.dtype))
        t_h = (t_emb + dt_emb)[:, None, :]

        mu_h = mu.reshape(x_h.shape[0], -1, x_h.shape[-1]).astype(x_h.dtype)
        seq = mx.concatenate([mu_h, t_h, cond_h, x_h], axis=1)

        cond_start = mu_h.shape[1] + 1
        hidden = self.decoder(seq, cond_key_range=(cond_start, cond_start + prefix))
        target = hidden[:, prefix + cond_start :, :]
        return self.out_proj(target).transpose(0, 2, 1)


class _MomentumBuffer:
    def __init__(self, momentum: float):
        self.momentum = momentum
        self.running_average: mx.array | float = 0.0

    def update(self, value: mx.array) -> None:
        self.running_average = value + self.momentum * self.running_average


class ConditionalFlowMatching(nn.Module):
    """Euler solver with history noise injection, CFG-Zero*, and APG."""

    def __init__(
        self,
        in_channels: int,
        cfm_params: CfmConfig,
        estimator: FlowHead,
        mean_mode: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.mean_mode = mean_mode
        self.estimator = estimator
        self.history_noise_enabled = bool(cfm_params.history_noise_enabled)
        self.history_noise_amax = float(cfm_params.history_noise_amax)

        for name, values_tuple in (
            ("mean", cfm_params.history_noise_mean),
            ("std", cfm_params.history_noise_std),
        ):
            arr = np.asarray(values_tuple, dtype=np.float32)
            if arr.size not in (1, in_channels) or not np.isfinite(arr).all():
                raise ValueError(
                    f"history_noise_{name} must contain 1 or {in_channels} finite values"
                )
            if name == "std" and not (arr > 0).all():
                raise ValueError("history_noise_std must be strictly positive")
            setattr(self, f"_history_noise_{name}", mx.array(arr.reshape(1, -1, 1)))

        self._compiled_estimator = None

    def compile_estimator(self) -> None:
        """Optionally compile single-step FlowHead execution for lower Python overhead."""
        if self._compiled_estimator is None:
            self._compiled_estimator = mx.compile(self.estimator)

    def history_condition(
        self,
        cond: mx.array,
        t: mx.array,
        noise: mx.array | None,
        cond_mask: mx.array | None = None,
    ) -> mx.array:
        if not self.history_noise_enabled:
            return cond
        assert noise is not None
        orig_dtype = cond.dtype
        mean = self._history_noise_mean
        std = self._history_noise_std
        t_clamped = mx.clip(t.astype(mx.float32).reshape(-1, 1, 1), 0.0, 1.0)
        a = self.history_noise_amax * t_clamped
        cond_f = cond.astype(mx.float32)
        noisy = cond_f + (mx.sqrt(1.0 - mx.square(a)) - 1.0) * (cond_f - mean)
        noisy = noisy + a * std * noise.astype(mx.float32)
        if cond_mask is None:
            cond_mask = mx.any(cond != 0, axis=1, keepdims=True)
        noisy = mx.where(cond_mask.astype(mx.bool_), noisy, mx.zeros_like(noisy))
        return noisy.astype(orig_dtype)

    @staticmethod
    def optimized_scale(pos_flat: mx.array, neg_flat: mx.array) -> mx.array:
        dot = mx.sum(pos_flat * neg_flat, axis=1, keepdims=True)
        sq = mx.sum(mx.square(neg_flat), axis=1, keepdims=True) + 1e-8
        return dot / sq

    @staticmethod
    def apg_guidance(
        pred_cond: mx.array,
        pred_uncond: mx.array,
        guidance_scale: float,
        momentum_buffer: _MomentumBuffer | None = None,
        eta: float = 0.0,
        norm_threshold: float = 0.0,
    ) -> mx.array:
        axes = tuple(range(1, pred_cond.ndim))
        diff = pred_cond - pred_uncond
        if momentum_buffer is not None:
            momentum_buffer.update(diff)
            diff = momentum_buffer.running_average
        if norm_threshold > 0.0:
            diff_norm = mx.sqrt(mx.sum(mx.square(diff), axis=axes, keepdims=True))
            diff = diff * mx.minimum(norm_threshold / (diff_norm + 1e-8), 1.0)

        guidance = diff.astype(mx.float32)
        cond_dir = pred_cond.astype(mx.float32)
        cond_norm = (
            mx.sqrt(mx.sum(mx.square(cond_dir), axis=axes, keepdims=True)) + 1e-8
        )
        cond_dir = cond_dir / cond_norm
        proj = mx.sum(guidance * cond_dir, axis=axes, keepdims=True) * cond_dir
        orth = guidance - proj
        update = (orth + eta * proj).astype(pred_cond.dtype)
        return pred_cond + (guidance_scale - 1.0) * update

    def __call__(
        self,
        mu: mx.array,
        n_timesteps: int,
        patch_size: int,
        cond: mx.array,
        temperature: float = 1.0,
        cfg_value: float = 1.0,
        sway_sampling_coef: float = 1.0,
        use_cfg_zero_star: bool = True,
        apg_switch_ratio: float = 1.0,
        apg_cfg_value: float | None = None,
        apg_eta: float = 0.0,
        apg_momentum: float = -0.5,
        apg_norm_threshold: float = 0.0,
        cond_mask: mx.array | None = None,
    ) -> mx.array:
        bsz = mu.shape[0]
        dtype = mu.dtype
        z = (
            mx.random.normal((bsz, self.in_channels, patch_size)).astype(dtype)
            * temperature
        )

        t_span_np = np.linspace(1.0, 0.0, n_timesteps + 1, dtype=np.float32)
        t_span_np = t_span_np + sway_sampling_coef * (
            np.cos(np.pi / 2.0 * t_span_np) - 1.0 + t_span_np
        )
        t_span = mx.array(t_span_np, dtype=dtype)

        return self.solve_euler(
            x=z,
            t_span=t_span,
            mu=mu,
            cond=cond,
            cfg_value=cfg_value,
            use_cfg_zero_star=use_cfg_zero_star,
            apg_switch_ratio=apg_switch_ratio,
            apg_cfg_value=apg_cfg_value,
            apg_eta=apg_eta,
            apg_momentum=apg_momentum,
            apg_norm_threshold=apg_norm_threshold,
            cond_mask=cond_mask,
        )

    def solve_euler(
        self,
        x: mx.array,
        t_span: mx.array,
        mu: mx.array,
        cond: mx.array,
        cfg_value: float = 1.0,
        use_cfg_zero_star: bool = True,
        apg_switch_ratio: float = 1.0,
        apg_cfg_value: float | None = None,
        apg_eta: float = 0.0,
        apg_momentum: float = -0.5,
        apg_norm_threshold: float = 0.0,
        cond_mask: mx.array | None = None,
    ) -> mx.array:
        t = t_span[0]
        dt = t_span[0] - t_span[1]
        num_t = t_span.shape[0]
        total_steps = num_t - 1
        last_cfg_step = (
            total_steps
            if apg_switch_ratio >= 1.0
            else max(0, int(total_steps * apg_switch_ratio))
        )
        apg_scale = cfg_value if apg_cfg_value is None else apg_cfg_value
        momentum_buffer = (
            _MomentumBuffer(apg_momentum) if last_cfg_step < total_steps else None
        )

        history_noise = (
            mx.random.normal(cond.shape).astype(cond.dtype)
            if self.history_noise_enabled
            else None
        )
        zero_init_steps = (
            min(total_steps - 1, max(1, int(num_t * 0.04))) if total_steps > 1 else 0
        )
        estimator_fn = self._compiled_estimator or self.estimator
        bsz = x.shape[0]
        zeros_mu = mx.zeros_like(mu)
        zeros_dt = mx.zeros((2 * bsz,), dtype=x.dtype)

        for step in range(1, num_t):
            if use_cfg_zero_star and step <= zero_init_steps:
                dphi_dt = mx.zeros_like(x)
            else:
                x_in = mx.concatenate([x, x], axis=0)
                mu_in = mx.concatenate([mu, zeros_mu], axis=0)
                t_vec = mx.broadcast_to(t.reshape((1,)), (2 * bsz,)).astype(x.dtype)
                if self.mean_mode:
                    dt_vec = mx.broadcast_to(dt.reshape((1,)), (2 * bsz,)).astype(
                        x.dtype
                    )
                else:
                    dt_vec = zeros_dt
                cond_t = self.history_condition(cond, t, history_noise, cond_mask)
                cond_in = mx.concatenate([cond_t, cond_t], axis=0)

                pred_both = estimator_fn(x_in, mu_in, t_vec, cond_in, dt_vec)
                pred_cond = pred_both[:bsz]
                pred_uncond = pred_both[bsz:]

                if step > last_cfg_step:
                    dphi_dt = self.apg_guidance(
                        pred_cond,
                        pred_uncond,
                        guidance_scale=apg_scale,
                        momentum_buffer=momentum_buffer,
                        eta=apg_eta,
                        norm_threshold=apg_norm_threshold,
                    )
                else:
                    if use_cfg_zero_star:
                        st_star = self.optimized_scale(
                            pred_cond.reshape(bsz, -1), pred_uncond.reshape(bsz, -1)
                        ).reshape((bsz,) + (1,) * (pred_cond.ndim - 1))
                    else:
                        st_star = 1.0
                    dphi_dt = pred_uncond * st_star + cfg_value * (
                        pred_cond - pred_uncond * st_star
                    )

            x = x - dt * dphi_dt
            t = t - dt
            if step < num_t - 1:
                dt = t - t_span[step + 1]
        return x
