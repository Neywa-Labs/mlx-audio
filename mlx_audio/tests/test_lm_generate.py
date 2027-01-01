import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_audio.lm.generate import StreamingDetokenizer, generate_step, stream_generate

VOCAB = 17
EOS = 5


class _Cache:
    state = []


class CycleModel(nn.Module):
    """Emits token (t + 1) % VOCAB, so a prompt of EOS-1 produces EOS first."""

    layers = [object()]

    def make_cache(self):
        return [_Cache()]

    def __call__(self, tokens, cache=None, input_embeddings=None):
        del cache, input_embeddings
        return mx.eye(VOCAB)[(tokens + 1) % VOCAB]


class Tok:
    eos_token_ids = {EOS}
    eos_token_id = EOS
    bos_token = None
    clean_up_tokenization_spaces = False

    def encode(self, text, **kwargs):
        return [1]

    def decode(self, ids, **kwargs):
        return " ".join(str(i) for i in ids)


def responses(prompt, **kwargs):
    return list(stream_generate(CycleModel(), Tok(), mx.array(prompt), **kwargs))


class IntEosTok(Tok):
    """transformers>=5 exposes eos_token_ids as a single int, not a collection."""

    eos_token_ids = EOS


class NoEosTok(Tok):
    eos_token_ids = None
    eos_token_id = None


def test_final_response_carries_eos_token_and_stop_reason():
    out = responses([EOS - 1], max_tokens=10)
    assert out, "expected at least the terminal response"
    assert out[-1].finish_reason == "stop"
    assert out[-1].token == EOS


def test_first_token_eos_still_yields_a_final_response():
    """A caller reading finish_reason off the last response must get one."""
    out = responses([EOS - 1], max_tokens=10)
    assert len(out) == 1
    assert out[-1].finish_reason == "stop"


def test_length_finish_reason_when_eos_never_reached():
    out = responses([EOS + 1], max_tokens=3)
    assert out[-1].finish_reason == "length"
    assert out[-1].token != EOS


def test_eos_token_is_not_a_duplicate_of_the_previous_token():
    """Re-emitting the last audio code instead of EOS shifts codec framing."""
    out = responses([EOS - 3], max_tokens=10)
    assert out[-1].token == EOS
    if len(out) > 1:
        assert out[-1].token != out[-2].token


@pytest.mark.parametrize("max_tokens", [1, 2, 5])
def test_generate_step_respects_max_tokens(max_tokens):
    toks = [
        int(t)
        for t, _ in generate_step(mx.array([1, 2]), CycleModel(), max_tokens=max_tokens)
    ]
    assert len(toks) == max_tokens


@pytest.mark.parametrize("prefill", [1, 2, 4, 4096])
def test_logits_processors_receive_full_prompt(prefill):
    seen = []

    def processor(tokens, logits):
        seen.append(tokens.tolist())
        return logits

    generated = list(
        generate_step(
            mx.array([1, 2, 3, 4]),
            CycleModel(),
            max_tokens=2,
            prefill_step_size=prefill,
            logits_processors=[processor],
        )
    )

    assert [token for token, _ in generated] == [5, 6]
    assert seen[:2] == [[1, 2, 3, 4], [1, 2, 3, 4, 5]]


def test_logits_processors_receive_integer_ids_with_embedding_only_prompt():
    class EmbeddingModel(CycleModel):
        def __call__(self, tokens, cache=None, input_embeddings=None):
            if input_embeddings is not None:
                return input_embeddings
            return super().__call__(tokens, cache=cache)

    seen = []

    def processor(tokens, logits):
        assert tokens.dtype in (mx.int32, mx.uint32)
        seen.append(tokens.tolist())
        return logits

    generated = list(
        generate_step(
            mx.array([]),
            EmbeddingModel(),
            input_embeddings=mx.eye(VOCAB)[mx.array([1, 2, 3])],
            max_tokens=2,
            prefill_step_size=1,
            logits_processors=[processor],
        )
    )

    assert [token for token, _ in generated] == [3, 4]
    assert seen[0] == [3]


def test_generate_step_negative_max_tokens_is_unbounded():
    stream = generate_step(mx.array([1, 2]), CycleModel(), max_tokens=-1)
    produced = [int(pair[0]) for pair, _ in zip(stream, range(40))]
    assert len(produced) == 40


@pytest.mark.parametrize(
    ("pieces", "tokens", "expected"),
    [
        (
            {1: b"hello ", 2: b"\xe4", 3: b"\xb8", 4: b"\x96"},
            [1, 2, 3, 4],
            "hello \u4e16",
        ),
        (
            {1: b"hi", 2: b"\n\xe4\xb8", 3: b"\x96"},
            [1, 2, 3],
            "hi\n\u4e16",
        ),
    ],
)
def test_streaming_detokenizer_buffers_split_utf8_codepoints(pieces, tokens, expected):
    class ByteTokenizer:
        clean_up_tokenization_spaces = False

        def decode(self, token_ids, **kwargs):
            del kwargs
            encoded = b"".join(pieces[token_id] for token_id in token_ids)
            return encoded.decode("utf-8", errors="replace")

    detokenizer = StreamingDetokenizer(ByteTokenizer())
    deltas = []
    for token in tokens:
        detokenizer.add_token(token)
        deltas.append(detokenizer.last_segment)
    detokenizer.finalize()
    deltas.append(detokenizer.last_segment)

    assert "".join(deltas) == expected
    assert "\ufffd" not in "".join(deltas)
    assert detokenizer.text == expected


def test_streaming_detokenizer_last_segment_decodes_once():
    class CountingTokenizer:
        clean_up_tokenization_spaces = False

        def __init__(self):
            self.decode_calls = 0

        def decode(self, token_ids, **kwargs):
            del kwargs
            self.decode_calls += 1
            return "".join(str(token_id) for token_id in token_ids)

    tokenizer = CountingTokenizer()
    detokenizer = StreamingDetokenizer(tokenizer)
    detokenizer.add_token(1)

    assert detokenizer.last_segment == "1"
    assert tokenizer.decode_calls == 1


@pytest.mark.parametrize(
    ("pieces", "expected"),
    [
        (["▁hello", "<0x0A>", "▁world"], "hello\n world"),
        (["▁hello", "<0x0A>", "▁", "▁ind", "ented"], "hello\n  indented"),
        (
            ["▁hello", "▁", "<0xF0>", "<0x9F>", "<0xAB>", "<0xA0>"],
            "hello 🫠",
        ),
        (
            ["▁hello", "<0x0A>", "▁", "<0xF0>", "<0x9F>", "<0xAB>", "<0xA0>"],
            "hello\n 🫠",
        ),
        (
            ["x"] * 63 + ["<0xF0>", "<0x9F>", "<0xAB>", "<0xA0>"],
            "x" * 63 + "🫠",
        ),
        (["▁hello", "<0x0A>"] + ["▁world"] * 100, "hello\n" + " world" * 100),
    ],
)
def test_backendless_sentencepiece_preserves_context_and_split_bytes(pieces, expected):
    from tokenizers import decoders

    # SentencePiece strips the initial space and renders each incomplete byte
    # as U+FFFD. Exercise those decoder semantics without a downloaded model.
    decoder = decoders.Sequence(
        [
            decoders.Replace("▁", " "),
            decoders.ByteFallback(),
            decoders.Fuse(),
            decoders.Strip(" ", 1, 0),
        ]
    )

    class Tokenizer:
        def decode(self, token_ids):
            return decoder.decode([pieces[token_id] for token_id in token_ids])

    tokenizer = Tokenizer()
    token_ids = list(range(len(pieces)))
    assert tokenizer.decode(token_ids) == expected
    detokenizer = StreamingDetokenizer(tokenizer)
    text = ""
    for token_id in token_ids:
        detokenizer.add_token(token_id)
        segment = detokenizer.last_segment
        assert "\ufffd" not in segment
        text += segment
        assert expected.startswith(text)
    detokenizer.finalize()
    text += detokenizer.last_segment

    assert text == expected
    assert detokenizer.text == expected


def test_stream_generate_accepts_scalar_eos_token_ids():
    """A plain transformers tokenizer reports eos_token_ids as an int."""
    out = list(
        stream_generate(CycleModel(), IntEosTok(), mx.array([EOS - 1]), max_tokens=8)
    )
    assert out[-1].token == EOS
    assert out[-1].finish_reason == "stop"


def test_stream_generate_without_any_eos_runs_to_max_tokens():
    out = list(
        stream_generate(CycleModel(), NoEosTok(), mx.array([EOS - 1]), max_tokens=4)
    )
    assert len(out) == 4
    assert out[-1].finish_reason == "length"


def test_fast_streaming_detokenizer_is_linear_and_matches_batch_decode():
    from tokenizers import Tokenizer, models

    backend = Tokenizer(models.WordLevel({"世": 0, "[EOS]": 1}, unk_token="[EOS]"))
    backend.add_special_tokens(["[EOS]"])

    class FastTokenizer:
        backend_tokenizer = backend
        clean_up_tokenization_spaces = False

        def __init__(self):
            self.decode_calls = 0

        def decode(self, token_ids, **kwargs):
            self.decode_calls += 1
            return backend.decode(token_ids, **kwargs)

    tokenizer = FastTokenizer()
    token_ids = [0, 1] * 500
    detokenizer = StreamingDetokenizer(tokenizer, skip_special_tokens=True)
    deltas = []
    for token_id in token_ids:
        detokenizer.add_token(token_id)
        deltas.append(detokenizer.last_segment)
    detokenizer.finalize()
    deltas.append(detokenizer.last_segment)

    expected = backend.decode(token_ids, skip_special_tokens=True)
    assert "".join(deltas) == expected
    assert detokenizer.text == expected
    assert tokenizer.decode_calls == 0

    detokenizer.reset()
    assert detokenizer.text == ""
    detokenizer.add_token(0)
    assert detokenizer.last_segment == "世"


def test_backendless_fallback_bounds_total_decode_work():
    class CountingTokenizer:
        clean_up_tokenization_spaces = False

        def __init__(self):
            self.decoded_ids = 0
            self.max_decode_size = 0

        def decode(self, token_ids, **kwargs):
            del kwargs
            self.decoded_ids += len(token_ids)
            self.max_decode_size = max(self.max_decode_size, len(token_ids))
            return "".join("x" for _ in token_ids)

    tokenizer = CountingTokenizer()
    detokenizer = StreamingDetokenizer(tokenizer)
    deltas = []
    for token_id in range(1_000):
        detokenizer.add_token(token_id)
        deltas.append(detokenizer.last_segment)
    detokenizer.finalize()
    deltas.append(detokenizer.last_segment)

    assert "".join(deltas) == "x" * 1_000
    assert tokenizer.max_decode_size <= 65
    assert tokenizer.decoded_ids < 70_000


def test_backendless_fallback_keeps_unsplittable_output_pending():
    class LeadingSpaceTokenizer:
        clean_up_tokenization_spaces = False

        def __init__(self):
            self.decoded_ids = 0

        def decode(self, token_ids, **kwargs):
            del kwargs
            self.decoded_ids += len(token_ids)
            # Like SentencePiece, drop the leading space of every decoded
            # sequence, so no split point reproduces the joint decode.
            return "".join(f" w{token_id}" for token_id in token_ids).lstrip()

    tokenizer = LeadingSpaceTokenizer()
    detokenizer = StreamingDetokenizer(tokenizer)
    token_ids = list(range(300))
    deltas = []
    for token_id in token_ids:
        detokenizer.add_token(token_id)
        deltas.append(detokenizer.last_segment)
    detokenizer.finalize()
    deltas.append(detokenizer.last_segment)

    assert "".join(deltas) == " ".join(f"w{token_id}" for token_id in token_ids)
    # Split-point searches back off as pending tokens double instead of
    # repeating on every token.
    assert tokenizer.decoded_ids < 250_000


def test_stream_generate_warns_when_model_is_near_the_wired_limit(monkeypatch):
    from mlx_audio.lm import generate as lm_generate

    if not mx.metal.is_available():
        pytest.skip("wired limit is only managed on Metal")

    # 4 GiB of weights against a 4 GiB recommended working set.
    gib = 1 << 30
    monkeypatch.setattr(
        lm_generate,
        "tree_reduce",
        lambda fn, tree, initial: 4 * gib,
    )
    monkeypatch.setattr(
        lm_generate.mx,
        "device_info",
        lambda: {"max_recommended_working_set_size": 4 * gib},
    )
    limits = []
    monkeypatch.setattr(
        lm_generate.mx, "set_wired_limit", lambda limit: limits.append(limit) or 0
    )

    with pytest.warns(UserWarning, match=r"requires 4\.00 GB.*size of 4\.00 GB"):
        responses = list(
            stream_generate(CycleModel(), Tok(), mx.array([1]), max_tokens=3)
        )

    assert [r.token for r in responses] == [2, 3, 4]
    assert limits == [4 * gib, 0]


def test_generate_step_clears_cache_when_kv_cache_grows_mid_window(monkeypatch):
    from mlx_audio.lm import generate as lm_generate
    from mlx_audio.lm.models.cache import KVCache

    class GrowingKVModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [None, None]

        def make_cache(self):
            return [KVCache() for _ in self.layers]

        def __call__(self, tokens, cache=None, input_embeddings=None):
            del input_embeddings
            seq_len = tokens.shape[1]
            kv = mx.ones((1, 2, seq_len, 16), mx.float16)
            anchor = mx.array(0.0, mx.float16)
            for layer_cache in cache:
                keys, values = layer_cache.update_and_fetch(kv, kv)
                anchor = anchor + keys[0, 0, 0, 0] * 0 + values[0, 0, 0, 0] * 0
            eye = mx.eye(VOCAB, dtype=mx.float32)[(tokens + 1) % VOCAB]
            return eye + anchor.astype(mx.float32)

    clear_steps = []
    current_step = ["prefill"]
    real_clear = lm_generate.mx.clear_cache

    def record_clear():
        clear_steps.append(current_step[0])
        real_clear()

    monkeypatch.setattr(lm_generate.mx, "clear_cache", record_clear)

    # Prompt of 255 tokens leaves KVCache at offset 255 / capacity 256 after prefill.
    # Decode token 0 fills slot 256, and decode token 1 triggers KVCache growth (256 -> 512)
    # far away from the fixed count % 256 == 0 boundary.
    prompt = mx.arange(255, dtype=mx.int32) % VOCAB
    produced = []
    for idx, (tok, _) in enumerate(
        generate_step(prompt, GrowingKVModel(), max_tokens=6, prefill_step_size=2048)
    ):
        produced.append(int(tok))
        current_step[0] = f"after_yield_{idx}"

    expected = [int((254 + 1 + i) % VOCAB) for i in range(6)]
    assert produced == expected
    assert "after_yield_0" in clear_steps


def test_generate_step_bounds_mlx_buffer_cache_across_kv_growth():
    from mlx_audio.lm.models.cache import KVCache

    layers, heads, dim, prompt_len, new_tokens = 28, 4, 64, 4000, 700

    class DummyKVModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [None] * layers

        def make_cache(self):
            return [KVCache() for _ in range(layers)]

        def __call__(self, x, cache=None, input_embeddings=None):
            del input_embeddings
            kv = mx.ones((1, heads, x.shape[1], dim), mx.float16)
            anchor = 0
            for layer_cache in cache:
                keys, values = layer_cache.update_and_fetch(kv, kv)
                anchor = anchor + keys.sum() * 0 + values.sum() * 0
            return mx.zeros((1, x.shape[1], 8)) + anchor

    mx.clear_cache()
    peak_cache = 0
    for _ in generate_step(
        mx.zeros(prompt_len, mx.int32),
        DummyKVModel(),
        max_tokens=new_tokens,
        prefill_step_size=2048,
    ):
        peak_cache = max(peak_cache, mx.get_cache_memory())

    final_kv_bytes = 2 * layers * heads * dim * 2 * (prompt_len + new_tokens)
    # Without growth-triggered cache clearing, retired pre-growth KV slabs stay in
    # MLX's buffer cache alongside active double-buffered slabs (> 4x final KV).
    assert peak_cache < 2.5 * final_kv_bytes
