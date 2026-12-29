import mlx.core as mx
import pytest

from mlx_audio.lm.generate import generate_step
from mlx_audio.stt.models.moss_transcribe_diarize.config import (
    AudioConfig,
    ModelConfig,
    TextConfig,
)
from mlx_audio.stt.models.moss_transcribe_diarize.moss_transcribe_diarize import Model


@pytest.mark.parametrize("stream", [False, True])
def test_generation_matches_before_cache_growth_clearing(monkeypatch, stream):
    mx.random.seed(0)
    model = Model(
        ModelConfig(
            text_config=TextConfig(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
            ),
            audio_config=AudioConfig(
                d_model=32,
                encoder_layers=1,
                encoder_attention_heads=4,
                encoder_ffn_dim=64,
                max_source_positions=16,
            ),
        )
    )
    mx.eval(model.parameters())
    ids = mx.arange(250, dtype=mx.int32) % 32
    embeds = model.model.language_model.embed_tokens(ids)
    mx.eval(embeds)
    # Use the real decoder and KV cache, without a model download or tokenizer.
    monkeypatch.setattr(
        Model, "_prepare_generation_inputs", lambda *_: (ids, embeds, len(ids), 1.0)
    )

    class Tokenizer:
        eos_token_id = None

        def decode(self, tokens, **kwargs):
            return " ".join(str(token) for token in tokens)

    model._tokenizer = Tokenizer()
    reference = list(generate_step(ids, model, input_embeddings=embeds, max_tokens=16))
    original_make_cache = Model.make_cache
    original_clear_cache = mx.clear_cache
    caches = []
    clear_offsets = []

    def make_cache(self):
        caches[:] = original_make_cache(self)
        return caches

    def clear_cache():
        if caches:
            clear_offsets.append(caches[0].offset)
        original_clear_cache()

    monkeypatch.setattr(Model, "make_cache", make_cache)
    monkeypatch.setattr(mx, "clear_cache", clear_cache)
    if stream:
        actual = list(model.stream_generate(mx.zeros(16), max_tokens=16))
        assert [int(t) for t, _ in actual] == [int(t) for t, _ in reference]
        for (_, a), (_, b) in zip(actual, reference):
            assert mx.array_equal(a, b).item()
    else:
        result = model.generate(mx.zeros(16), max_tokens=16)
        assert result.text == model._tokenizer.decode([int(t) for t, _ in reference])
        assert result.generation_tokens == 16
    assert 257 in clear_offsets
