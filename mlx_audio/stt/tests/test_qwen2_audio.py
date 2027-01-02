import math
from unittest.mock import Mock, patch

import mlx.core as mx
import pytest

from mlx_audio.stt.models.qwen2_audio import Model


@pytest.fixture
def model():
    model = Model.__new__(Model)
    model._processor = Mock()
    model._processor.tokenizer.eos_token_id = 2
    model._processor.tokenizer.decode.return_value = "test"
    model.get_input_embeddings = Mock(
        return_value=(mx.array([1]), mx.zeros((1, 1, 1)), 1)
    )
    return model


@pytest.mark.parametrize(
    "audio, duration",
    [
        (mx.zeros(160000), 10.0),
        (mx.zeros((160000, 2)), 10.0),
        (mx.zeros((2, 160000)), 10.0),
        (mx.zeros((0, 2)), 0.0),
        ([mx.zeros(64000), mx.zeros(96000)], 10.0),
    ],
)
def test_segment_end_matches_audio_duration(model, audio, duration):
    with patch("mlx_audio.lm.generate.generate_step", return_value=[]):
        result = model.generate(audio)

    assert result.segments[0]["end"] == pytest.approx(duration)


def test_selected_scores_are_opt_in_and_exclude_eos(model):
    steps = [
        (1, mx.log(mx.array([0.75, 0.25, 0.0]))),
        (0, mx.log(mx.array([0.5, 0.25, 0.25]))),
        (2, mx.log(mx.array([0.1, 0.1, 0.8]))),
    ]
    audio = mx.zeros(16000)
    with patch("mlx_audio.lm.generate.generate_step", return_value=steps):
        plain = model.generate(audio)
        scored = model.generate(audio, return_logprobs=True)

    assert plain.segments == [{"start": 0.0, "end": 1.0, "text": "test"}]
    assert plain.generation_tokens == scored.generation_tokens == 2
    assert plain.text == scored.text
    segment = scored.segments[0]
    assert segment["token_ids"] == [1, 0]
    expected = [math.log(0.25), math.log(0.5)]
    assert segment["token_logprobs"] == pytest.approx(expected)
    assert segment["avg_logprob"] == pytest.approx(sum(expected) / 2)
    assert segment["min_logprob"] == pytest.approx(min(expected))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_corrects_rounded_logprobs_without_eos(model, dtype):
    steps = [(0, mx.array([0, -4], dtype=dtype))]
    with patch("mlx_audio.lm.generate.generate_step", return_value=steps):
        result = model.generate(mx.zeros(16000), return_logprobs=True)

    assert result.segments[0]["token_logprobs"] == pytest.approx(
        [-math.log1p(math.exp(-4))], abs=1e-6
    )


def test_immediate_eos_has_empty_scores(model):
    with patch("mlx_audio.lm.generate.generate_step", return_value=[(2, None)]):
        result = model.generate(mx.zeros(16000), return_logprobs=True)

    segment = result.segments[0]
    assert segment["token_ids"] == segment["token_logprobs"] == []
    assert segment["avg_logprob"] is None
    assert segment["min_logprob"] is None


def test_streaming_rejects_segment_scores(model):
    with pytest.raises(ValueError, match="return_logprobs"):
        model.generate(mx.zeros(16000), stream=True, return_logprobs=True)
