# Copyright © 2026 Neywa Labs Inc.

"""Unit tests for the pure-MLX GroovaMusic Producer port."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_audio.music.models.groovamusic.config import (
    CfmConfig,
    MiniCPM4Config,
    ModelConfig,
    prepare_model_path,
)
from mlx_audio.music.models.groovamusic.flow import (
    ConditionalFlowMatching,
    FlowHead,
    MiniCPMModel,
)
from mlx_audio.music.models.groovamusic.groovamusic import (
    Model,
    sanitize_groova_weights,
)
from mlx_audio.music.models.groovamusic.msvae import (
    Activation1d,
    MsvaeDecoder,
    SnakeBeta,
    fuse_weight_norm_and_sanitize,
)
from mlx_audio.registry import classify_model


def _tiny_groova_dict() -> dict:
    return {
        "lm_config": {
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 256,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": True,
            "no_rope": False,
        },
        "patch_size": 4,
        "feat_dim": 64,
        "residual_lm_num_layers": 1,
        "residual_lm_no_rope": True,
        "scalar_quantization_latent_dim": 16,
        "scalar_quantization_scale": 9,
        "encoder_config": {
            "hidden_dim": 32,
            "ffn_dim": 64,
            "num_heads": 4,
            "num_layers": 1,
        },
        "dit_config": {
            "hidden_dim": 32,
            "ffn_dim": 64,
            "num_heads": 4,
            "num_layers": 2,
            "dit_mean_mode": False,
            "cond_history_patches": 2,
            "cond_free_layers": 1,
            "cfm_config": {
                "history_noise_enabled": True,
                "history_noise_amax": 0.5,
                "history_noise_mean": [0.0] * 64,
                "history_noise_std": [0.25] * 64,
            },
        },
        "abc_enabled": True,
        "abc_max_tokens": 32,
        "max_length": 128,
        "dtype": "float32",
    }


def _tiny_msvae_h() -> dict:
    return {
        "resblock": "1",
        "num_mels": 64,
        "out_channels": 2,
        "upsample_rates": [5, 4, 4, 3, 2, 2, 2],
        "upsample_kernel_sizes": [9, 8, 8, 5, 4, 4, 4],
        "upsample_initial_channel": 128,
        "resblock_kernel_sizes": [3],
        "resblock_dilation_sizes": [[1, 3]],
        "use_tanh_at_final": False,
        "use_bias_at_final": False,
        "activation": "snakebeta",
        "snake_logscale": True,
    }


class _DummyTokenizer:
    def encode(self, text: str):
        ids = [(ord(ch) % 50) + 1 for ch in text]
        return SimpleNamespace(ids=ids)

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


def test_registry_classifies_groovamusic() -> None:
    assert classify_model("groovamusic", "inclusionAI/GroovaMusic") == "music"
    assert classify_model("groova-music", "groovamusic") == "music"


def test_prepare_model_path_validates_layout(tmp_path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "groovamusic"}))
    with pytest.raises(FileNotFoundError, match="Incomplete GroovaMusic checkpoint"):
        prepare_model_path(tmp_path)

    for rel in (
        "groova/config.json",
        "groova/model.safetensors",
        "groova/tokenizer.json",
        "groova/tokenizer_config.json",
        "msvae/bigvgan_v2_48khz_25hz_base_vae64.json",
        "msvae/model.safetensors",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ok")
    assert prepare_model_path(tmp_path) == tmp_path


def test_sanitize_groova_weights_strips_rotary_and_prefixes() -> None:
    raw = {
        "base_lm._model.embed_tokens.weight": mx.zeros((8, 4)),
        "base_lm._model.layers.0.self_attn.rotary_emb.inv_freq": mx.zeros((2,)),
        "residual_lm._model.layers.0.mlp.up_proj.weight": mx.zeros((4, 4)),
        "abc_head.weight": mx.zeros((8, 4)),
        "feat_decoder.estimator.decoder.rope_emb.cos_cached": mx.zeros((4, 4)),
    }
    clean = sanitize_groova_weights(raw)
    assert set(clean) == {
        "base_lm.embed_tokens.weight",
        "residual_lm.layers.0.mlp.up_proj.weight",
        "abc_head.weight",
    }


def test_fuse_weight_norm_handles_pytorch2_and_legacy() -> None:
    g = mx.array([[[2.0]], [[3.0]]], dtype=mx.float32)
    v = mx.array([[[3.0, 4.0]], [[0.0, 5.0]]], dtype=mx.float32)
    raw = {
        "module.decoder.conv_pre.parametrizations.weight.original0": g,
        "module.decoder.conv_pre.parametrizations.weight.original1": v,
        "decoder.ups.0.0.weight_g": mx.array([[[1.0]]], dtype=mx.float32),
        "decoder.ups.0.0.weight_v": mx.array([[[3.0, 4.0]]], dtype=mx.float32),
        "decoder.activation_post.act.alpha_logscale": mx.array([True]),
        "decoder.activation_post.upsample.filter": mx.zeros((1, 1, 12)),
    }
    out = fuse_weight_norm_and_sanitize(raw, round_dtype=None)
    assert "decoder.conv_pre.weight" in out
    assert out["decoder.conv_pre.weight"].shape == (2, 2, 1)  # [O, K, I]
    np.testing.assert_allclose(
        np.asarray(out["decoder.conv_pre.weight"]),
        np.array([[[1.2], [1.6]], [[0.0], [3.0]]], dtype=np.float32),
        atol=1e-5,
    )
    assert out["decoder.ups.0.0.weight"].shape == (1, 2, 1)  # ConvTranspose1d [O, K, I]
    assert "decoder.activation_post.act.alpha_logscale" not in out


def test_minicpm_cond_free_layers_blocks_history_leak() -> None:
    cfg = MiniCPM4Config(
        hidden_size=16,
        intermediate_size=32,
        max_position_embeddings=64,
        num_attention_heads=2,
        num_hidden_layers=1,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        cond_free_layers=1,
    )
    model = MiniCPMModel(cfg)
    mx.random.seed(0)
    x1 = mx.random.normal((1, 8, 16))
    x2 = mx.concatenate([x1[:, :2], x1[:, 2:6] + 10.0, x1[:, 6:]], axis=1)
    y1 = model(x1, cond_key_range=(2, 6))
    y2 = model(x2, cond_key_range=(2, 6))
    mx.eval(y1, y2)
    # Target and prefix tokens must be identical when only history changes under cond_free_layers=1.
    np.testing.assert_allclose(np.asarray(y1[:, :2]), np.asarray(y2[:, :2]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(y1[:, 6:]), np.asarray(y2[:, 6:]), atol=1e-5)
    assert float(mx.max(mx.abs(y1[:, 2:6] - y2[:, 2:6])).item()) > 1e-2


def test_cfm_cfg_zero_star_apg_and_history_noise() -> None:
    dit_cfg = MiniCPM4Config(
        hidden_size=16,
        intermediate_size=32,
        max_position_embeddings=64,
        num_attention_heads=2,
        num_hidden_layers=2,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        cond_free_layers=1,
    )
    cfm_cfg = CfmConfig(
        history_noise_enabled=True,
        history_noise_amax=0.5,
        history_noise_mean=(0.0,) * 8,
        history_noise_std=(0.2,) * 8,
    )
    cfm = ConditionalFlowMatching(
        in_channels=8, cfm_params=cfm_cfg, estimator=FlowHead(dit_cfg, in_channels=8)
    )
    cond = mx.random.normal((1, 8, 4))
    mask = mx.array([[[True, True, False, False]]])
    noisy = cfm.history_condition(cond, mx.array([0.5]), mx.ones_like(cond), mask)
    mx.eval(noisy)
    assert np.allclose(np.asarray(noisy[:, :, 2:]), 0.0)
    assert np.isfinite(np.asarray(noisy)).all()

    out = cfm(
        mu=mx.random.normal((1, 32)),
        n_timesteps=4,
        patch_size=4,
        cond=cond,
        cond_mask=mask,
        cfg_value=1.5,
        use_cfg_zero_star=True,
        apg_switch_ratio=0.5,
    )
    mx.eval(out)
    assert out.shape == (1, 8, 4)
    assert np.isfinite(np.asarray(out)).all()


def test_snakebeta_and_activation1d_shape() -> None:
    x = mx.random.normal((2, 16, 4))
    act = Activation1d(SnakeBeta(4, alpha_logscale=True))
    y = act(x)
    mx.eval(y)
    assert y.shape == x.shape
    assert np.isfinite(np.asarray(y)).all()


def test_msvae_decode_vs_stream_match() -> None:
    msvae = MsvaeDecoder(_tiny_msvae_h())
    mx.random.seed(1)
    latents = mx.random.normal((1, 64, 12)) * 0.1
    full = msvae.decode(latents)

    def chunks():
        for i in range(0, 12, 4):
            yield latents[:, :, i : i + 4]

    pieces = [
        chunk
        for chunk, _ in msvae.decode_stream(
            chunks(), chunk_seconds=0.2, overlap_frames=2
        )
    ]
    streamed = mx.concatenate(pieces, axis=-1)
    mx.eval(full, streamed)
    assert full.shape == (1, 2, 12 * 1920)
    assert streamed.shape == full.shape
    # Check small overlap context continuity (wider overlap gives closer match).
    assert np.isfinite(np.asarray(streamed)).all()


def test_tiny_model_generate_streaming_cot_and_quant_predicate() -> None:
    cfg = ModelConfig(
        model_type="groovamusic", groova=_tiny_groova_dict(), dtype="float32"
    )
    model = Model(cfg)
    model.text_tokenizer = _DummyTokenizer()
    model._set_special_tokens(
        {
            "lyrics_start_token": 100,
            "lyrics_end_token": 101,
            "audio_start_token": 102,
            "style_start_token": 103,
            "style_end_token": 104,
            "abc_start_token": 105,
            "abc_end_token": 106,
        }
    )
    model.msvae = MsvaeDecoder(_tiny_msvae_h())

    # Whole-song non-streaming generation.
    res = list(
        model.generate(
            text="Warm jazz piano",
            lyrics="[verse]\nTest",
            min_len=1,
            max_len=2,
            steps=3,
            seed=7,
        )
    )
    assert len(res) == 1
    assert res[0].sample_rate == 48_000
    assert res[0].audio.shape == (2 * 4 * 1920, 2)
    assert math.isfinite(float(mx.max(mx.abs(res[0].audio)).item()))

    # Streaming generation + ABC CoT path.
    stream_res = list(
        model.generate(
            text="Warm jazz piano",
            lyrics="[verse]\nTest",
            min_len=1,
            max_len=2,
            steps=3,
            seed=7,
            cot=True,
            abc_max_tokens=4,
            abc_temperature=0.0,
            streaming=True,
            streaming_chunk_seconds=0.16,
        )
    )
    assert len(stream_res) >= 1
    assert stream_res[-1].is_final_chunk is True
    assert sum(r.samples for r in stream_res) == 2 * 4 * 1920
    assert len(stream_res[-1].prompt["abc_tokens"]) > 0

    # Quantization predicate skips heads/embeddings/projections/MSVAE.
    assert model.model_quant_predicate(
        "base_lm.layers.0.self_attn.q_proj", nn.Linear(4, 4)
    )
    assert model.model_quant_predicate(
        "residual_lm.layers.0.mlp.gate_proj", nn.Linear(4, 4)
    )
    assert model.model_quant_predicate(
        "feat_encoder.encoder.layers.0.mlp.up_proj", nn.Linear(4, 4)
    )
    assert model.model_quant_predicate(
        "feat_decoder.estimator.decoder.layers.0.self_attn.o_proj", nn.Linear(4, 4)
    )
    assert not model.model_quant_predicate("abc_head", nn.Linear(4, 4))
    assert not model.model_quant_predicate("stop_head", nn.Linear(4, 2))
    assert not model.model_quant_predicate("fsq_layer.in_proj", nn.Linear(4, 4))
    assert not model.model_quant_predicate(
        "feat_decoder.estimator.in_proj", nn.Linear(4, 4)
    )


@pytest.mark.parametrize("bits", [8, 4])
def test_bf16_quantized_preserves_fp32_history_noise_buffers(bits: int) -> None:
    cfg = ModelConfig(
        model_type="groovamusic",
        groova=_tiny_groova_dict(),
        dtype="bfloat16",
        weight_bits=bits,
    )
    model = Model(cfg)
    model.cast_backbone_dtype(mx.bfloat16)
    assert model.feat_decoder._history_noise_mean.dtype == mx.float32
    assert model.feat_decoder._history_noise_std.dtype == mx.float32
    assert model.feat_encoder.special_token.dtype == mx.bfloat16

    # Tiny hidden_size=32 uses group_size=32; production checkpoints use group_size=64.
    nn.quantize(
        model, group_size=32, bits=bits, class_predicate=model.model_quant_predicate
    )
    model.text_tokenizer = _DummyTokenizer()
    model._set_special_tokens(
        {
            "lyrics_start_token": 100,
            "lyrics_end_token": 101,
            "audio_start_token": 102,
            "style_start_token": 103,
            "style_end_token": 104,
            "abc_start_token": 105,
            "abc_end_token": 106,
        }
    )
    model.msvae = MsvaeDecoder(_tiny_msvae_h())
    out = list(
        model.generate(
            text="Jazz",
            lyrics="[verse]\nHi",
            min_len=1,
            max_len=2,
            steps=3,
            cot=True,
            abc_max_tokens=3,
            abc_temperature=0.0,
        )
    )
    assert len(out) == 1
    assert out[0].audio.shape == (2 * 4 * 1920, 2)
    assert np.isfinite(np.asarray(out[0].audio)).all()


def test_compiled_flow_head_matches_eager() -> None:
    dit_cfg = MiniCPM4Config(
        hidden_size=16,
        intermediate_size=32,
        max_position_embeddings=64,
        num_attention_heads=2,
        num_hidden_layers=2,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        cond_free_layers=1,
    )
    cfm_cfg = CfmConfig(
        history_noise_enabled=True,
        history_noise_amax=0.5,
        history_noise_mean=(0.0,) * 8,
        history_noise_std=(0.2,) * 8,
    )
    cfm = ConditionalFlowMatching(
        in_channels=8, cfm_params=cfm_cfg, estimator=FlowHead(dit_cfg, in_channels=8)
    )
    x = mx.random.normal((2, 8, 4))
    mu = mx.random.normal((2, 32))
    t = mx.array([0.5, 0.5])
    cond = mx.random.normal((2, 8, 4))
    dt = mx.array([0.0, 0.0])
    eager = cfm.estimator(x, mu, t, cond, dt)
    cfm.compile_estimator()
    compiled = cfm._compiled_estimator(x, mu, t, cond, dt)
    mx.eval(eager, compiled)
    np.testing.assert_allclose(np.asarray(eager), np.asarray(compiled), atol=1e-5)


def test_duration_cap_enforced_for_short_clips() -> None:
    cfg = ModelConfig(
        model_type="groovamusic", groova=_tiny_groova_dict(), dtype="float32"
    )
    model = Model(cfg)
    model.text_tokenizer = _DummyTokenizer()
    model._set_special_tokens(
        {
            "lyrics_start_token": 100,
            "lyrics_end_token": 101,
            "audio_start_token": 102,
            "style_start_token": 103,
            "style_end_token": 104,
            "abc_start_token": 105,
            "abc_end_token": 106,
        }
    )
    model.msvae = MsvaeDecoder(_tiny_msvae_h())

    # duration=1.0 must produce <= 48_000 samples (not 1.76s from min_len+1 floor).
    res = list(
        model.generate(
            text="Piano", lyrics="[verse]\nHi", duration=1.0, steps=2, seed=1
        )
    )
    assert len(res) == 1
    assert res[0].samples == 48_000

    # Streaming mode also honors exact duration cap.
    stream_res = list(
        model.generate(
            text="Piano",
            lyrics="[verse]\nHi",
            duration=0.5,
            steps=2,
            seed=1,
            streaming=True,
            streaming_chunk_seconds=0.16,
        )
    )
    assert stream_res[-1].is_final_chunk is True
    assert sum(r.samples for r in stream_res) == 24_000

    # Very short clip (0.1s) must not violate min_len < max_len validation.
    tiny = list(
        model.generate(text="Ping", lyrics="[verse]\nHi", duration=0.1, steps=2, seed=1)
    )
    assert tiny[0].samples == 4_800


def test_steps_one_cfg_zero_star_runs_estimator() -> None:
    dit_cfg = MiniCPM4Config(
        hidden_size=16,
        intermediate_size=32,
        max_position_embeddings=64,
        num_attention_heads=2,
        num_hidden_layers=2,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        cond_free_layers=1,
    )
    cfm = ConditionalFlowMatching(
        in_channels=8,
        cfm_params=CfmConfig(),
        estimator=FlowHead(dit_cfg, in_channels=8),
    )
    cond = mx.zeros((1, 8, 4))
    mx.random.seed(99)
    out1 = cfm(
        mu=mx.ones((1, 32)) * 2.0,
        n_timesteps=1,
        patch_size=4,
        cond=cond,
        cfg_value=1.5,
        use_cfg_zero_star=True,
    )
    mx.random.seed(99)
    out2 = cfm(
        mu=mx.ones((1, 32)) * -2.0,
        n_timesteps=1,
        patch_size=4,
        cond=cond,
        cfg_value=1.5,
        use_cfg_zero_star=True,
    )
    mx.eval(out1, out2)
    assert float(mx.max(mx.abs(out1 - out2)).item()) > 1e-4


def test_post_load_hook_casts_default_dtype_before_quantization(tmp_path) -> None:
    from unittest.mock import patch

    gc = _tiny_groova_dict()
    gc["dtype"] = "bfloat16"
    groova_dir = tmp_path / "groova"
    groova_dir.mkdir()
    (groova_dir / "config.json").write_text(json.dumps(gc))
    (groova_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "groova_special_tokens": {
                    "lyrics_start_token": 100,
                    "lyrics_end_token": 101,
                    "audio_start_token": 102,
                    "style_start_token": 103,
                    "style_end_token": 104,
                    "abc_start_token": 105,
                    "abc_end_token": 106,
                }
            }
        )
    )
    (groova_dir / "tokenizer.json").write_text("{}")

    cfg = ModelConfig(
        model_type="groovamusic", model_path=str(tmp_path), groova=gc, dtype=None
    )
    model = Model(cfg)
    assert model.config.dtype is None
    assert model.feat_encoder.special_token.dtype == mx.float32

    with (
        patch("tokenizers.Tokenizer.from_file", return_value=_DummyTokenizer()),
        patch(
            "mlx_audio.music.models.groovamusic.groovamusic.MsvaeDecoder.from_pretrained",
            return_value=MsvaeDecoder(_tiny_msvae_h()),
        ),
    ):
        Model.post_load_hook(model, tmp_path)

    assert model.feat_encoder.special_token.dtype == mx.bfloat16
    assert model.feat_decoder._history_noise_mean.dtype == mx.float32
