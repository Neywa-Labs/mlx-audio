# Copyright © 2026 Neywa Labs Inc.
# Adapted from inclusionAI/GroovaMusic (GroovaMusic Academic Research License).

"""Pure MLX implementation of inclusionAI/GroovaMusic Producer."""

from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path
from typing import Iterator, Mapping

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_map

from mlx_audio.lm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_audio.lm.models.cache import KVCache
from mlx_audio.lm.models.qwen2 import ModelArgs as Qwen2Args
from mlx_audio.lm.models.qwen2 import TransformerBlock as Qwen2Block
from mlx_audio.tts.models.base import GenerationResult

from .config import (
    FRAME_RATE,
    SAMPLE_RATE,
    GroovaConfig,
    MiniCPM4Config,
    ModelConfig,
    Qwen25Config,
    validate_generation_options,
)
from .flow import ConditionalFlowMatching, FlowHead
from .msvae import MsvaeDecoder

_DTYPE_MAP = {
    "bfloat16": mx.bfloat16,
    "float16": mx.float16,
    "float32": mx.float32,
}


def _to_qwen2_args(cfg: Qwen25Config) -> Qwen2Args:
    return Qwen2Args(
        model_type="qwen2",
        hidden_size=cfg.hidden_size,
        num_hidden_layers=cfg.num_hidden_layers,
        intermediate_size=cfg.intermediate_size,
        num_attention_heads=cfg.num_attention_heads,
        rms_norm_eps=cfg.rms_norm_eps,
        vocab_size=max(cfg.vocab_size, 1),
        num_key_value_heads=cfg.num_key_value_heads,
        max_position_embeddings=cfg.max_position_embeddings,
        rope_theta=cfg.rope_theta,
        tie_word_embeddings=cfg.tie_word_embeddings,
    )


class _NoRopeAttention(nn.Module):
    """Qwen2-compatible attention without rotary embeddings (for residual LM)."""

    def __init__(self, args: Qwen2Args):
        super().__init__()
        dim = args.hidden_size
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        head_dim = args.hidden_size // self.n_heads
        self.scale = head_dim**-0.5
        self.q_proj = nn.Linear(dim, self.n_heads * head_dim, bias=True)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * head_dim, bias=True)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * head_dim, bias=True)
        self.o_proj = nn.Linear(self.n_heads * head_dim, dim, bias=False)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: KVCache | None = None,
    ) -> mx.array:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(bsz, seq_len, self.n_heads, -1).transpose(0, 2, 1, 3)
        k = (
            self.k_proj(x)
            .reshape(bsz, seq_len, self.n_kv_heads, -1)
            .transpose(0, 2, 1, 3)
        )
        v = (
            self.v_proj(x)
            .reshape(bsz, seq_len, self.n_kv_heads, -1)
            .transpose(0, 2, 1, 3)
        )
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = scaled_dot_product_attention(
            q, k, v, cache=cache, scale=self.scale, mask=mask
        )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, -1))


class _Qwen2Backbone(nn.Module):
    """Qwen2.5 decoder stack supporting optional embedding omission and no_rope."""

    def __init__(
        self,
        cfg: Qwen25Config,
        *,
        has_embed: bool = True,
        causal: bool = True,
    ):
        super().__init__()
        args = _to_qwen2_args(cfg)
        self.causal = causal
        self.no_rope = bool(cfg.no_rope)
        self.embed_tokens = (
            nn.Embedding(cfg.vocab_size, cfg.hidden_size) if has_embed else None
        )
        self.layers = [Qwen2Block(args) for _ in range(cfg.num_hidden_layers)]
        if self.no_rope:
            for layer in self.layers:
                layer.self_attn = _NoRopeAttention(args)
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def make_cache(self) -> list[KVCache]:
        return [KVCache() for _ in self.layers]

    def __call__(
        self,
        input_embeddings: mx.array,
        cache: list[KVCache] | None = None,
    ) -> mx.array:
        h = input_embeddings
        if cache is None:
            cache = [None] * len(self.layers)
        if self.causal:
            mask = create_attention_mask(h, cache[0])
        else:
            mask = None
        for layer, layer_cache in zip(self.layers, cache):
            h = layer(h, mask, layer_cache)
        return self.norm(h)


class AudioFeatureEncoder(nn.Module):
    """Bidirectional patch encoder mapping [B, T, P, D] acoustic frames to [B, T, hidden]."""

    def __init__(self, cfg: Qwen25Config, input_dim: int = 64, causal: bool = False):
        super().__init__()
        self.causal = causal
        self.special_token = mx.random.normal((1, 1, 1, cfg.hidden_size))
        self.in_proj = nn.Linear(input_dim, cfg.hidden_size, bias=True)
        self.encoder = _Qwen2Backbone(cfg, has_embed=False, causal=causal)

    def __call__(self, x: mx.array) -> mx.array:
        bsz, num_patches, patch_len, _ = x.shape
        h = self.in_proj(x.astype(self.in_proj.weight.dtype))
        cls = mx.broadcast_to(
            self.special_token.astype(h.dtype), (bsz, num_patches, 1, h.shape[-1])
        )
        h = mx.concatenate([cls, h], axis=2)
        h = h.reshape(bsz * num_patches, patch_len + 1, h.shape[-1])
        out = self.encoder(h, cache=None)
        return out[:, 0, :].reshape(bsz, num_patches, -1)


class ScalarQuantizationLayer(nn.Module):
    """Finite scalar quantization bottleneck between base LM steps."""

    def __init__(
        self, in_dim: int, out_dim: int, latent_dim: int = 512, scale: int = 9
    ):
        super().__init__()
        self.scale = scale
        self.in_proj = nn.Linear(in_dim, latent_dim, bias=True)
        self.out_proj = nn.Linear(latent_dim, out_dim, bias=True)

    def __call__(self, hidden: mx.array) -> mx.array:
        h = mx.tanh(self.in_proj(hidden))
        h = mx.round(h * self.scale) / self.scale
        return self.out_proj(h)


def sanitize_groova_weights(raw_weights: Mapping[str, mx.array]) -> dict[str, mx.array]:
    """Remap PyTorch GroovaModel safetensors keys to MLX module hierarchy."""
    out: dict[str, mx.array] = {}
    for key, value in raw_weights.items():
        if (
            key.endswith(".rotary_emb.inv_freq")
            or key.endswith(".rope_emb.cos_cached")
            or key.endswith(".rope_emb.sin_cached")
        ):
            continue
        if key.startswith("base_lm._model."):
            new_key = "base_lm." + key[len("base_lm._model.") :]
        elif key.startswith("residual_lm._model."):
            new_key = "residual_lm." + key[len("residual_lm._model.") :]
        else:
            new_key = key
        out[new_key] = value
    return out


def _sample_top_p(logits: mx.array, temperature: float, top_p: float) -> int:
    """Exact nucleus sampling matching GroovaModel.generate_abc."""
    if temperature == 0.0:
        return int(mx.argmax(logits, axis=-1).item())
    scaled = logits.astype(mx.float32) / float(temperature)
    probs = mx.softmax(scaled, axis=-1)
    probs_np = np.asarray(probs, dtype=np.float64)
    order = np.argsort(probs_np)[::-1]
    sorted_probs = probs_np[order]
    cumsum = np.cumsum(sorted_probs)
    keep = cumsum <= top_p
    keep[1:] = keep[:-1]
    keep[0] = True
    filtered = sorted_probs[keep]
    filtered_sum = filtered.sum()
    if filtered_sum <= 0.0 or not np.isfinite(filtered_sum):
        return int(order[0])
    filtered = filtered / filtered_sum
    u = float(mx.random.uniform(shape=()).item())
    idx = int(np.searchsorted(np.cumsum(filtered), u, side="right"))
    idx = min(idx, len(filtered) - 1)
    return int(order[idx])


def _format_duration(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    whole = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{whole:02d}.{millis:03d}"


def load_runtime_weights(model_path: str | Path) -> dict[str, mx.array]:
    """Load Producer weights from ``groova/model.safetensors``."""
    return mx.load(str(Path(model_path) / "groova" / "model.safetensors"))


class Model(nn.Module):
    """Native MLX GroovaMusic Producer (48 kHz stereo autoregressive text-to-music)."""

    model_type = "groovamusic"
    sample_rate = SAMPLE_RATE
    DEFAULT_SEED = 42
    DEFAULT_MAX_LEN = 2500
    DEFAULT_CHUNK_SECONDS = 10.0

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_path = (
            Path(config.model_path).expanduser() if config.model_path else None
        )
        self.weight_bits = config.weight_bits

        if self.model_path and (self.model_path / "groova" / "config.json").is_file():
            raw_cfg = json.loads(
                (self.model_path / "groova" / "config.json").read_text(encoding="utf-8")
            )
            self.groova_config = GroovaConfig.from_dict(raw_cfg)
        elif config.groova:
            self.groova_config = GroovaConfig.from_dict(config.groova)
        else:
            raise ValueError(
                "GroovaMusic requires groova/config.json or ModelConfig.groova"
            )

        gc = self.groova_config
        target_dtype_name = config.dtype or gc.dtype
        self._runtime_dtype = _DTYPE_MAP.get(target_dtype_name, mx.bfloat16)

        self.feat_dim = gc.feat_dim
        self.patch_size = gc.patch_size
        self.cond_history_patches = gc.dit_config.cond_history_patches

        # Base autoregressive language model (+ separate ABC score head).
        self.base_lm = _Qwen2Backbone(gc.lm_config, has_embed=True, causal=True)
        self.abc_head = nn.Linear(
            gc.lm_config.hidden_size, gc.lm_config.vocab_size, bias=False
        )

        # Residual acoustic LM (no token embeddings, optional no_rope).
        res_cfg = Qwen25Config.from_dict(
            {
                **gc.lm_config.__dict__,
                "num_hidden_layers": gc.residual_lm_num_layers,
                "vocab_size": 0,
                "no_rope": gc.residual_lm_no_rope,
            }
        )
        self.residual_lm = _Qwen2Backbone(res_cfg, has_embed=False, causal=True)

        # Bidirectional patch encoder.
        enc_cfg = Qwen25Config(
            model_type="qwen2",
            vocab_size=1,
            hidden_size=gc.encoder_config.hidden_dim,
            intermediate_size=gc.encoder_config.ffn_dim,
            num_hidden_layers=gc.encoder_config.num_layers,
            num_attention_heads=gc.encoder_config.num_heads,
            num_key_value_heads=gc.encoder_config.num_heads,
            max_position_embeddings=gc.max_length,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            tie_word_embeddings=False,
            eos_token_id=0,
            pad_token_id=None,
        )
        self.feat_encoder = AudioFeatureEncoder(
            enc_cfg, input_dim=gc.feat_dim, causal=False
        )

        # Flow-matching head for continuous acoustic patches.
        dit_cfg = MiniCPM4Config(
            hidden_size=gc.dit_config.hidden_dim,
            intermediate_size=gc.dit_config.ffn_dim,
            max_position_embeddings=gc.max_length,
            num_attention_heads=gc.dit_config.num_heads,
            num_hidden_layers=gc.dit_config.num_layers,
            num_key_value_heads=gc.dit_config.num_heads,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            kv_channels=gc.dit_config.kv_channels,
            cond_free_layers=gc.dit_config.cond_free_layers,
        )
        self.feat_decoder = ConditionalFlowMatching(
            in_channels=gc.feat_dim,
            cfm_params=gc.dit_config.cfm_config,
            estimator=FlowHead(dit_cfg, in_channels=gc.feat_dim),
            mean_mode=gc.dit_config.dit_mean_mode,
        )

        # Projections and stop predictor.
        lm_h = gc.lm_config.hidden_size
        self.fsq_layer = ScalarQuantizationLayer(
            lm_h,
            lm_h,
            gc.scalar_quantization_latent_dim,
            gc.scalar_quantization_scale,
        )
        self.enc_to_lm_proj = nn.Linear(gc.encoder_config.hidden_dim, lm_h, bias=True)
        self.lm_to_dit_proj = nn.Linear(lm_h, gc.dit_config.hidden_dim, bias=True)
        self.res_to_dit_proj = nn.Linear(lm_h, gc.dit_config.hidden_dim, bias=True)
        self.fusion_concat_proj = nn.Linear(lm_h * 2, lm_h, bias=True)
        self.stop_proj = nn.Linear(lm_h, lm_h, bias=True)
        self.stop_head = nn.Linear(lm_h, 2, bias=False)

        # Populated in post_load_hook (or attached directly in unit tests).
        self.text_tokenizer = None
        self.msvae: MsvaeDecoder | None = None
        self.lyrics_start_token: int = 0
        self.lyrics_end_token: int = 0
        self.audio_start_token: int = 0
        self.style_start_token: int = 0
        self.style_end_token: int = 0
        self.abc_start_token: int | None = None
        self.abc_end_token: int | None = None
        self.last_abc_tokens: list[int] = []
        self.last_abc_truncated: bool = False
        self._is_quantized: bool = False

    def sanitize(self, weights: Mapping[str, mx.array]) -> dict[str, mx.array]:
        return sanitize_groova_weights(weights)

    @staticmethod
    def model_quant_predicate(path: str, module: nn.Module) -> bool:
        """Quantize transformer Linear layers while preserving embeddings, heads, and stop predictor."""
        if not isinstance(module, nn.Linear):
            return False
        if path == "abc_head" or path.startswith(("stop_", "fsq_layer.")):
            return False
        if path.endswith(("in_proj", "out_proj", "cond_proj", "linear_1", "linear_2")):
            return False
        return path.startswith(
            (
                "base_lm.layers.",
                "residual_lm.layers.",
                "feat_encoder.encoder.layers.",
                "feat_decoder.estimator.decoder.layers.",
            )
        )

    def _set_special_tokens(self, ids: Mapping[str, int]) -> None:
        self.lyrics_start_token = int(ids["lyrics_start_token"])
        self.lyrics_end_token = int(ids["lyrics_end_token"])
        self.audio_start_token = int(ids["audio_start_token"])
        self.style_start_token = int(ids["style_start_token"])
        self.style_end_token = int(ids["style_end_token"])
        self.abc_start_token = (
            int(ids["abc_start_token"]) if "abc_start_token" in ids else None
        )
        self.abc_end_token = (
            int(ids["abc_end_token"]) if "abc_end_token" in ids else None
        )
        if self.groova_config.abc_enabled and (
            self.abc_start_token is None or self.abc_end_token is None
        ):
            raise ValueError("ABC boundary tokens are required")

    def cast_backbone_dtype(self, dtype: mx.Dtype) -> None:
        """Cast Producer weights to target precision without modifying MSVAE."""
        self._runtime_dtype = dtype
        self.update(
            tree_map(
                lambda a: (
                    a.astype(dtype)
                    if isinstance(a, mx.array)
                    and a.dtype in (mx.float32, mx.float16, mx.bfloat16)
                    else a
                ),
                self.parameters(),
            )
        )

    @staticmethod
    def post_load_hook(model: "Model", model_path: str | Path) -> "Model":
        from tokenizers import Tokenizer

        root = Path(model_path)
        groova_dir = root / "groova"
        tokenizer = Tokenizer.from_file(str(groova_dir / "tokenizer.json"))
        tok_cfg = json.loads(
            (groova_dir / "tokenizer_config.json").read_text(encoding="utf-8")
        )
        model.text_tokenizer = tokenizer
        model._set_special_tokens(tok_cfg["groova_special_tokens"])

        # Cast floating weights to target dtype (defaults to checkpoint dtype, e.g. bf16)
        # before optional quantization.
        model.cast_backbone_dtype(model._runtime_dtype)

        # Quantize backbone linears on demand when requested via weight_bits (4 or 8).
        groova_cfg_raw = json.loads(
            (groova_dir / "config.json").read_text(encoding="utf-8")
        )
        already_quantized = bool(groova_cfg_raw.get("quantization"))
        if model.weight_bits in (4, 8) and not already_quantized:
            nn.quantize(
                model,
                group_size=64,
                bits=model.weight_bits,
                class_predicate=model.model_quant_predicate,
            )
            model._is_quantized = True
            mx.eval(model.parameters())
        else:
            model._is_quantized = already_quantized
            mx.eval(model.parameters())

        # Keep MSVAE decoder in fp32 (with source dtype rounding matching reference).
        src_dtype = _DTYPE_MAP.get(model.groova_config.dtype, mx.bfloat16)
        model.msvae = MsvaeDecoder.from_pretrained(
            root / "msvae", round_dtype=src_dtype
        )
        model.eval()
        mx.clear_cache()
        return model

    def _tokenize_style_prompt(self, style_prompt: str) -> list[int]:
        ids = self.text_tokenizer.encode(style_prompt).ids if style_prompt else []
        return [self.style_start_token] + list(ids) + [self.style_end_token]

    def _validate_audio_budget(
        self, text_length: int, style_prompt: str, max_len: int
    ) -> None:
        prefix_len = len(self._tokenize_style_prompt(style_prompt))
        total = prefix_len + text_length + max_len
        if total > self.groova_config.max_length:
            raise ValueError(
                f"Prompt + score + audio generation ({total}) exceeds combined "
                f"max_length ({self.groova_config.max_length})"
            )

    def generate_abc(
        self,
        lyrics_ids: list[int],
        style_prompt: str,
        *,
        max_tokens: int | None = 3000,
        temperature: float = 0.8,
        top_p: float = 0.95,
        audio_budget: int = DEFAULT_MAX_LEN,
        progress_callback=None,
    ) -> list[int]:
        """Generate internal ABC score tokens with the base language model."""
        self.last_abc_truncated = False
        gc = self.groova_config
        if (
            not gc.abc_enabled
            or self.abc_start_token is None
            or self.abc_end_token is None
        ):
            raise ValueError("This checkpoint was not trained with ABC")
        limit = gc.abc_max_tokens if max_tokens is None else int(max_tokens)
        if (
            not 1 <= limit <= gc.abc_max_tokens
            or not math.isfinite(temperature)
            or temperature < 0.0
            or not math.isfinite(top_p)
            or not 0.0 < top_p <= 1.0
        ):
            raise ValueError("Invalid ABC generation limit/temperature/top_p")
        ids = (
            self._tokenize_style_prompt(style_prompt)
            + list(lyrics_ids)
            + [self.abc_start_token]
        )
        if len(ids) + limit + 2 + audio_budget > gc.max_length:
            raise ValueError(
                "ABC + prompt + requested audio budget exceeds combined max_length"
            )

        cache = self.base_lm.make_cache()
        embeds = self.base_lm.embed_tokens(mx.array([ids], dtype=mx.int32))
        states = self.base_lm(embeds, cache=cache)
        hidden = states[:, -1, :]
        tokens: list[int] = []

        vocab = self.abc_head.weight.shape[0]
        allowed_np = np.arange(vocab) < 151643
        allowed_np[self.abc_end_token] = True
        allowed_mask = mx.array(allowed_np)
        first_allowed_np = allowed_np.copy()
        first_allowed_np[self.abc_end_token] = False
        first_allowed_mask = mx.array(first_allowed_np)

        for step in range(limit):
            logits = self.abc_head(hidden)[0].astype(mx.float32)
            mask = first_allowed_mask if not tokens else allowed_mask
            logits = mx.where(mask, logits, mx.array(-mx.inf, dtype=mx.float32))
            value = _sample_top_p(logits, temperature=temperature, top_p=top_p)
            if value == self.abc_end_token:
                return tokens
            tokens.append(value)
            if progress_callback and (step % 50 == 0 or step + 1 == limit):
                progress_callback("abc", step + 1, limit)
            if len(tokens) < limit:
                next_embed = self.base_lm.embed_tokens(
                    mx.array([[value]], dtype=mx.int32)
                )
                hidden = self.base_lm(next_embed, cache=cache)[:, -1, :]

        self.last_abc_truncated = True
        warnings.warn(
            f"ABC reached {limit} content tokens; forcing abc_end and continuing audio generation",
            RuntimeWarning,
            stacklevel=2,
        )
        return tokens

    def _run_ar_latents(
        self,
        text_ids: list[int],
        style_prompt: str,
        *,
        min_len: int,
        max_len: int,
        inference_timesteps: int,
        cfg_value: float,
        streaming: bool,
        use_cfg_zero_star: bool,
        apg_switch_ratio: float,
        apg_eta: float,
        apg_momentum: float,
        apg_norm_threshold: float,
        progress_callback=None,
    ) -> Iterator[mx.array]:
        bsz = 1
        n_hist, patch_sz, feat_dim = (
            self.cond_history_patches,
            self.patch_size,
            self.feat_dim,
        )
        dtype = self._runtime_dtype

        style_ids = self._tokenize_style_prompt(style_prompt)
        all_ids = mx.array([style_ids + text_ids], dtype=mx.int32)
        combined_embed = self.base_lm.embed_tokens(all_ids).astype(dtype)

        base_cache = self.base_lm.make_cache()
        enc_out = self.base_lm(combined_embed, cache=base_cache)
        lm_hidden = enc_out[:, -1, :]

        res_in = self.fusion_concat_proj(
            mx.concatenate([enc_out, mx.zeros_like(enc_out)], axis=-1)
        )
        res_cache = self.residual_lm.make_cache()
        res_out = self.residual_lm(res_in, cache=res_cache)
        res_hidden = res_out[:, -1, :]
        mx.eval(lm_hidden, res_hidden)

        cond_history = mx.zeros((bsz, n_hist, patch_sz, feat_dim), dtype=dtype)
        history_valid = mx.zeros((bsz, n_hist), dtype=mx.bool_)
        pred_feat_seq: list[mx.array] = []

        for step in range(max_len):
            dit_hidden = mx.concatenate(
                [self.lm_to_dit_proj(lm_hidden), self.res_to_dit_proj(res_hidden)],
                axis=-1,
            )
            cond = cond_history.reshape(bsz, n_hist * patch_sz, feat_dim).transpose(
                0, 2, 1
            )
            cond_mask = mx.repeat(history_valid, patch_sz, axis=1)[:, None, :]

            pred_feat = self.feat_decoder(
                mu=dit_hidden,
                patch_size=patch_sz,
                cond=cond,
                cond_mask=cond_mask,
                n_timesteps=inference_timesteps,
                cfg_value=cfg_value,
                use_cfg_zero_star=use_cfg_zero_star,
                apg_switch_ratio=apg_switch_ratio,
                apg_eta=apg_eta,
                apg_momentum=apg_momentum,
                apg_norm_threshold=apg_norm_threshold,
            ).transpose(
                0, 2, 1
            )  # [B, P, D]

            patch_4d = pred_feat[:, None, :, :]  # [B, 1, P, D]
            curr_embed = self.enc_to_lm_proj(self.feat_encoder(patch_4d))
            cond_history = mx.concatenate([cond_history[:, 1:], patch_4d], axis=1)
            history_valid = mx.concatenate(
                [history_valid[:, 1:], mx.ones((bsz, 1), dtype=mx.bool_)], axis=1
            )
            stop_logits = self.stop_head(nn.silu(self.stop_proj(lm_hidden)))
            mx.eval(pred_feat, curr_embed, cond_history, history_valid, stop_logits)

            if progress_callback and (step % 10 == 0 or step + 1 == max_len):
                progress_callback("acoustic", step + 1, max_len)

            if streaming:
                yield pred_feat.transpose(0, 2, 1)  # [B, D, P]
            else:
                pred_feat_seq.append(patch_4d)

            stop_flag = int(mx.argmax(stop_logits, axis=-1)[0].item())
            if step > min_len and stop_flag == 1:
                break

            lm_hidden = self.base_lm(curr_embed, cache=base_cache)[:, -1, :]
            lm_hidden = self.fsq_layer(lm_hidden)
            res_step_in = self.fusion_concat_proj(
                mx.concatenate([lm_hidden, curr_embed[:, 0, :]], axis=-1)
            )[:, None, :]
            res_hidden = self.residual_lm(res_step_in, cache=res_cache)[:, -1, :]
            mx.eval(lm_hidden, res_hidden)

        if not streaming:
            seq = mx.concatenate(pred_feat_seq, axis=1)  # [B, T, P, D]
            b, t, p, d = seq.shape
            yield seq.reshape(b, t * p, d).transpose(0, 2, 1)

    def generate(
        self,
        text: str,
        *,
        lyrics: str = "",
        duration: float | None = None,
        steps: int | None = None,
        seed: int = DEFAULT_SEED,
        cfg_scale: float = 1.5,
        cot: bool = False,
        generate_score: bool = False,
        streaming: bool = False,
        streaming_chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
        min_len: int = 10,
        max_len: int | None = None,
        abc_max_tokens: int | None = 3000,
        abc_temperature: float = 0.8,
        abc_top_p: float = 0.95,
        use_cfg_zero_star: bool = True,
        apg_switch_ratio: float = 0.5,
        apg_eta: float = 0.0,
        apg_momentum: float = -0.5,
        apg_norm_threshold: float = 0.0,
        progress_callback=None,
        negative_prompt: str | None = None,
        **_: object,
    ) -> Iterator[GenerationResult]:
        """Yield 48 kHz stereo ``GenerationResult`` chunks (whole song or streaming)."""
        if negative_prompt:
            raise ValueError("GroovaMusic does not support a negative prompt")
        if self.text_tokenizer is None or self.msvae is None:
            raise RuntimeError(
                "Model tokenizer/MSVAE not initialized; load via mlx_audio.music.load"
            )
        if not isinstance(text, str) or not isinstance(lyrics, str):
            raise TypeError("text (style_prompt) and lyrics must be strings")

        use_cot = bool(cot or generate_score)
        n_steps = 40 if steps is None else int(steps)
        target_samples: int | None = None
        if duration is not None:
            req_duration = float(duration)
            if not math.isfinite(req_duration) or req_duration <= 0:
                raise ValueError("duration must be finite and positive")
            target_samples = max(1, round(req_duration * self.sample_rate))
        if max_len is None:
            if duration is not None:
                patches = max(
                    1, math.ceil(float(duration) * FRAME_RATE / self.patch_size)
                )
                max_len = min(self.DEFAULT_MAX_LEN, patches)
            else:
                max_len = self.DEFAULT_MAX_LEN
        effective_min_len = (
            min(min_len, max_len - 1) if duration is not None else min_len
        )

        validate_generation_options(
            min_len=effective_min_len,
            max_len=max_len,
            steps=n_steps,
            cfg_scale=float(cfg_scale),
            streaming_chunk_seconds=float(streaming_chunk_seconds),
            progress_callback=progress_callback,
        )

        started = time.perf_counter()
        mx.random.seed(int(seed))
        self.last_abc_tokens = []
        self.last_abc_truncated = False

        lyrics_ids = list(self.text_tokenizer.encode(lyrics).ids)
        if not lyrics_ids or lyrics_ids[0] != self.lyrics_start_token:
            lyrics_ids = [self.lyrics_start_token] + lyrics_ids
        if lyrics_ids[-1] != self.lyrics_end_token:
            lyrics_ids.append(self.lyrics_end_token)

        abc_text = None
        if use_cot:
            self.last_abc_tokens = self.generate_abc(
                lyrics_ids,
                text,
                max_tokens=abc_max_tokens,
                temperature=abc_temperature,
                top_p=abc_top_p,
                audio_budget=max_len,
                progress_callback=progress_callback,
            )
            abc_text = self.text_tokenizer.decode(self.last_abc_tokens)
            lyrics_ids.append(self.abc_start_token)
            lyrics_ids.extend(self.last_abc_tokens)
            lyrics_ids.append(self.abc_end_token)

        lyrics_ids.append(self.audio_start_token)
        self._validate_audio_budget(len(lyrics_ids), text, max_len)

        latent_iter = self._run_ar_latents(
            lyrics_ids,
            text,
            min_len=effective_min_len,
            max_len=max_len,
            inference_timesteps=n_steps,
            cfg_value=float(cfg_scale),
            streaming=streaming,
            use_cfg_zero_star=use_cfg_zero_star,
            apg_switch_ratio=apg_switch_ratio,
            apg_eta=apg_eta,
            apg_momentum=apg_momentum,
            apg_norm_threshold=apg_norm_threshold,
            progress_callback=progress_callback,
        )

        def _make_metadata(total_samples: int, elapsed: float) -> dict:
            return {
                "text": text,
                "lyrics": lyrics,
                "seed": seed,
                "steps": n_steps,
                "cfg_scale": float(cfg_scale),
                "cot": use_cot,
                "abc_tokens": list(self.last_abc_tokens),
                "abc_text": abc_text,
                "abc_truncated": self.last_abc_truncated,
                "weight_bits": self.weight_bits,
                "samples": total_samples,
                "seconds": elapsed,
            }

        if streaming:

            def _f32_chunks() -> Iterator[mx.array]:
                try:
                    for chunk in latent_iter:
                        yield chunk.astype(mx.float32)
                finally:
                    latent_iter.close()

            total_samples = 0
            decoded = self.msvae.decode_stream(
                _f32_chunks(), chunk_seconds=streaming_chunk_seconds
            )
            try:
                for index, (audio_b2t, is_final) in enumerate(decoded):
                    wave = mx.clip(
                        audio_b2t[0].transpose(1, 0).astype(mx.float32), -1.0, 1.0
                    )
                    if target_samples is not None:
                        remaining = target_samples - total_samples
                        if remaining <= 0:
                            break
                        if int(wave.shape[0]) > remaining:
                            wave = wave[:remaining]
                            is_final = True
                    samples = int(wave.shape[0])
                    start_sample = total_samples
                    total_samples += samples
                    elapsed = time.perf_counter() - started
                    dur = total_samples / self.sample_rate
                    yield GenerationResult(
                        audio=wave,
                        samples=samples,
                        sample_rate=self.sample_rate,
                        segment_idx=index,
                        token_count=samples // (self.sample_rate // FRAME_RATE),
                        audio_duration=_format_duration(samples / self.sample_rate),
                        real_time_factor=elapsed / max(dur, 1e-9),
                        prompt=_make_metadata(total_samples, elapsed),
                        audio_samples={
                            "samples": samples,
                            "start_sample": start_sample,
                        },
                        processing_time_seconds=elapsed,
                        peak_memory_usage=mx.get_peak_memory() / 1e9,
                        is_streaming_chunk=True,
                        is_final_chunk=is_final,
                    )
                    if target_samples is not None and total_samples >= target_samples:
                        break
            finally:
                decoded.close()
        else:
            try:
                latents = next(latent_iter)
            finally:
                latent_iter.close()
            audio_b2t = self.msvae.decode(latents.astype(mx.float32))
            wave = audio_b2t[0].transpose(1, 0).astype(mx.float32)
            if target_samples is not None and int(wave.shape[0]) > target_samples:
                wave = wave[:target_samples]
            # Peak-normalize whole-song output to match reference infer.py.
            peak = float(mx.max(mx.abs(wave)).item())
            if not math.isfinite(peak):
                raise RuntimeError("GroovaMusic produced non-finite audio")
            wave = wave / peak if peak > 1e-8 else mx.zeros_like(wave)
            mx.eval(wave)
            samples = int(wave.shape[0])
            elapsed = time.perf_counter() - started
            dur = samples / self.sample_rate
            yield GenerationResult(
                audio=wave,
                samples=samples,
                sample_rate=self.sample_rate,
                segment_idx=0,
                token_count=int(latents.shape[-1]),
                audio_duration=_format_duration(dur),
                real_time_factor=elapsed / max(dur, 1e-9),
                prompt=_make_metadata(samples, elapsed),
                audio_samples={"samples": samples, "start_sample": 0},
                processing_time_seconds=elapsed,
                peak_memory_usage=mx.get_peak_memory() / 1e9,
            )


__all__ = [
    "AudioFeatureEncoder",
    "Model",
    "ModelConfig",
    "ScalarQuantizationLayer",
    "load_runtime_weights",
    "sanitize_groova_weights",
]
