"""Streaming invariants plus optional parity with the official implementation."""

import importlib
import os
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mlx_audio.vad import load
from mlx_audio.vad.models.fireredvad import Model, ModelConfig
from mlx_audio.vad.models.fireredvad.convert import config_from_args
from mlx_audio.vad.models.fireredvad.frontend import Frontend, to_pcm
from mlx_audio.vad.models.fireredvad.postprocess import StreamVadPostprocessor


def make_model(**kwargs):
    return Model(
        ModelConfig.from_dict(
            {
                "num_layers": 2,
                "num_dnn_layers": 2,
                "hidden_dim": 16,
                "projection_dim": 8,
                "lookback_order": 4,
                **kwargs,
            }
        )
    )


def test_config_defaults_and_filtering():
    config = ModelConfig.from_dict({"irrelevant": True})
    assert config.model_type == "fireredvad"
    assert config.num_layers == 8
    assert config.num_dnn_layers == 1
    assert sum(v.size for _, v in tree_flatten(Model(config).parameters())) == 567937


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_rate": 8000},
        {"idim": 40},
        {"odim": 3},
        {"lookback_order": 0},
        {"lookback_stride": 0},
        {"num_layers": 0},
        {"speech_threshold": float("nan")},
        {"speech_threshold": 1.1},
        {"min_speech_frame": 0},
        {"min_silence_frame": 0},
        {"chunk_max_frame": 0},
        {"pad_start_frame": -1},
        {"max_speech_frame": 2},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)


def test_reject_non_streaming_checkpoint():
    with pytest.raises(ValueError, match="causal"):
        config_from_args({"N2": 1})


@pytest.mark.parametrize("order,stride", [(1, 1), (4, 1), (4, 2)])
def test_feature_forward_matches_arbitrary_chunks(order, stride):
    model = make_model(lookback_order=order, lookback_stride=stride)
    features = mx.array(
        np.random.default_rng(2).normal(size=(2, 31, 80)).astype("float32")
    )
    full, _ = model(features)
    caches, outputs = None, []
    for start, end in [(0, 1), (1, 3), (3, 14), (14, 15), (15, 31)]:
        out, caches = model(features[:, start:end], caches)
        mx.eval(out, caches)
        outputs.append(out)
        assert all(c.shape == (2, (order - 1) * stride, 8) for c in caches)
    np.testing.assert_allclose(
        np.array(mx.concatenate(outputs, axis=1)), np.array(full), atol=2e-6
    )


@pytest.mark.parametrize(
    "size,frames", [(0, 0), (159, 0), (399, 0), (400, 1), (559, 1), (560, 2)]
)
def test_short_input_and_frame_counts(size, frames):
    model = make_model()
    audio = np.zeros(size, np.float32)
    results, state = model.feed(audio)
    assert len(results) == frames
    assert len(state.pending) < 400
    assert len(model.predict_proba(audio)) == frames
    assert model.generate(audio).probabilities.shape == (frames,)
    assert model.flush(state) == []


def test_audio_chunking_and_bounded_storage():
    model = make_model(chunk_max_frame=7)
    audio = np.random.default_rng(3).uniform(-0.1, 0.1, 19013).astype("float32")
    full, _ = model.detect_full(audio)
    state, results = model.initial_state(), []
    cursor = 0
    for size in [0, 1, 99, 300, 160, 1600, 4, 57, 7000, len(audio)]:
        chunk = audio[cursor : cursor + size]
        out, state = model.feed(chunk, state)
        results.extend(out)
        cursor += len(chunk)
        assert len(state.pending) < 400
        if state.caches:
            assert all(c.shape == (1, 3, 8) for c in state.caches)
    assert results == full
    # The processing limit must not reset caches.
    probabilities = model.predict_proba(audio)
    model.config.chunk_max_frame = 1000
    np.testing.assert_allclose(
        np.array(model.predict_proba(audio)), np.array(probabilities), atol=2e-6
    )


def test_independent_streams_reset_and_whole_file_methods():
    model = make_model()
    audio = np.random.default_rng(4).uniform(-0.1, 0.1, 4000).astype("float32")
    a, b = model.initial_state(), model.initial_state()
    first, a = model.feed(audio[:731], a)
    model.detect_full(audio)
    model.predict_proba(audio)
    second, a = model.feed(audio[731:], a)
    other, b = model.feed(audio, b)
    assert first + second == other
    assert a is not b and a.postprocessor is not b.postprocessor
    stateful = model.detect_chunk(audio[:731]) + model.detect_chunk(audio[731:])
    assert stateful == other
    model.reset()
    assert model.detect_chunk(audio) == other


def test_pcm_and_float_input_match():
    model = make_model()
    pcm = np.random.default_rng(5).integers(-3000, 3000, 3200, dtype=np.int16)
    np.testing.assert_array_equal(
        np.array(model.predict_proba(pcm)),
        np.array(model.predict_proba(pcm.astype("float32") / 32768)),
    )


@pytest.mark.parametrize(
    "audio",
    [np.zeros((2, 400)), np.zeros(400, np.int32), np.array([np.nan]), np.array([1.1])],
)
def test_invalid_audio(audio):
    with pytest.raises(ValueError):
        to_pcm(audio)


def test_streaming_rejects_other_sample_rates():
    with pytest.raises(ValueError, match="16000"):
        make_model().feed(np.zeros(400, np.float32), sample_rate=8000)


def test_postprocessor_events_and_finalization():
    model = make_model(
        smooth_window_size=1, pad_start_frame=0, min_speech_frame=2, min_silence_frame=2
    )
    state = model.initial_state()
    frames = model._process([0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0], state)
    assert [
        (r.frame_idx, r.speech_start_frame) for r in frames if r.is_speech_start
    ] == [(3, 1), (8, 7)]
    assert [(r.frame_idx, r.speech_end_frame) for r in frames if r.is_speech_end] == [
        (6, 6)
    ]
    assert model.results_to_timestamps(frames) == [(0.0, 0.05), (0.06, 0.07)]
    ending = model.flush(state)
    assert len(ending) == 1 and ending[0].is_speech_end
    assert ending[0].speech_start_frame == 7 and ending[0].speech_end_frame == 8
    assert model.results_to_timestamps(frames + ending) == [(0.0, 0.05), (0.06, 0.07)]
    assert model.flush(state) == []
    assert state.caches is None and len(state.pending) == 0
    with pytest.raises(ValueError, match="finalized"):
        model.feed(np.empty(0, np.float32), state)


def test_reject_short_speech_and_split_long_speech():
    post = StreamVadPostprocessor(1, 0.5, 0, 3, 6, 2)
    short = [post.process_one_frame(p) for p in [1.0, 1.0, 0.0, 0.0]]
    assert not any(r.is_speech_start for r in short)
    post.reset()
    frames = [post.process_one_frame(1.0) for _ in range(14)]
    assert [r.frame_idx for r in frames if r.is_speech_end] == [6, 12]
    assert [r.frame_idx for r in frames if r.is_speech_start] == [3, 7, 13]


def test_one_frame_speech_minimum():
    post = StreamVadPostprocessor(1, 0.5, 0, 1, 10, 2)
    assert post.process_one_frame(1.0).is_speech_start


def test_frontend_silence_and_cmvn():
    front = Frontend(np.ones(80), np.full(80, 2.0))
    result = np.array(front(np.zeros(400, np.float32)))
    expected = (np.log(np.finfo(np.float32).eps) - 1) * 2
    np.testing.assert_allclose(result, expected, atol=2e-6)


def test_frontend_matches_kaldi_native():
    knf = pytest.importorskip("kaldi_native_fbank")
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.mel_opts.num_bins = 80
    rng = np.random.default_rng(6)
    for audio in [
        np.zeros(1600, np.float32),
        rng.normal(0, 3000, 16000).astype("float32"),
    ]:
        fbank = knf.OnlineFbank(opts)
        fbank.accept_waveform(16000, audio.tolist())
        reference = np.stack(
            [fbank.get_frame(i) for i in range(fbank.num_frames_ready)]
        )
        np.testing.assert_allclose(np.array(Frontend()(audio)), reference, atol=5e-4)


def test_strict_loader_and_missing_cmvn(tmp_path):
    import json

    model = make_model()
    (tmp_path / "config.json").write_text(json.dumps(asdict(model.config)))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    with pytest.raises(FileNotFoundError, match="cmvn.json"):
        load(tmp_path, strict=True)
    (tmp_path / "cmvn.json").write_text(
        json.dumps({"mean": [0.0] * 80, "inverse_std": [1.0] * 80})
    )
    loaded = load(tmp_path, strict=True)
    audio = np.zeros(800, np.float32)
    np.testing.assert_array_equal(
        np.array(loaded.predict_proba(audio)), np.array(model.predict_proba(audio))
    )


@pytest.fixture(scope="module")
def real_models(tmp_path_factory):
    source, weights = os.environ.get("FIREREDVAD_SOURCE"), os.environ.get(
        "FIREREDVAD_MODEL"
    )
    if not source or not weights:
        pytest.skip("Set FIREREDVAD_SOURCE and FIREREDVAD_MODEL for real-weight parity")
    pytest.importorskip("torch")
    pytest.importorskip("kaldiio")
    pytest.importorskip("kaldi_native_fbank")
    import sys

    from mlx_audio.vad.models.fireredvad.convert import convert

    sys.path.insert(0, source)
    try:
        upstream = importlib.import_module("fireredvad")
    finally:
        sys.path.remove(source)
    reference = upstream.FireRedStreamVad.from_pretrained(weights)
    destination = tmp_path_factory.mktemp("fireredvad")
    convert(weights, destination)
    return reference, load(destination, strict=True), Path(source), destination


@pytest.mark.requires_weights
@pytest.mark.parametrize("filename", ["hello_en.wav", "hello_zh.wav", "event.wav"])
def test_real_weight_probability_timestamp_and_streaming_parity(real_models, filename):
    reference, model, source, _ = real_models
    from mlx_audio.audio_io import read

    path = str(source / "assets" / filename)
    features, _ = reference.audio_feat.extract(path)
    reference_probs, _ = reference.vad_model(features[None])
    actual, _ = model(mx.array(features.numpy()[None]))
    np.testing.assert_allclose(np.array(actual), reference_probs.numpy(), atol=3e-6)
    full_probs = np.array(model.predict_proba(path))
    np.testing.assert_allclose(
        full_probs, reference_probs.numpy().reshape(-1), atol=3e-5
    )
    ref_frames, ref_summary = reference.detect_full(path)
    frames, summary = model.detect_full(path)
    assert summary == ref_summary
    assert [asdict(r) for r in frames] == [asdict(r) for r in ref_frames]
    audio, sr = read(path, dtype="float32")
    state, streaming = model.initial_state(), []
    for start in range(0, len(audio), 173):
        results, state = model.feed(audio[start : start + 173], state, sr)
        streaming.extend(results)
    assert streaming == frames
    np.testing.assert_allclose(
        np.array(model._frontend(audio * 32768)), features.numpy(), atol=5e-4
    )


def test_one_frame_silence_minimum():
    post = StreamVadPostprocessor(1, 0.5, 0, 1, 10, 1)
    assert post.process_one_frame(1.0).is_speech_start
    assert post.process_one_frame(0.0).is_speech_end


@pytest.mark.parametrize(
    "mean,inverse_std",
    [
        ([0.0] * 79, [1.0] * 80),
        ([float("nan")] * 80, [1.0] * 80),
        ([0.0] * 80, [0.0] * 80),
        ([0.0] * 80, [float("inf")] * 80),
    ],
)
def test_invalid_cmvn(mean, inverse_std):
    with pytest.raises(ValueError, match="CMVN"):
        Frontend(mean, inverse_std)


def test_file_downmix_resampling_and_timestamp_units(tmp_path):
    from mlx_audio.audio_io import write
    from mlx_audio.utils import resample_audio

    model = make_model(min_speech_frame=2, smooth_window_size=1)
    model.out.weight = mx.zeros_like(model.out.weight)
    model.out.bias = mx.full(model.out.bias.shape, 10.0)
    audio = np.random.default_rng(7).uniform(-0.1, 0.1, 8000).astype("float32")
    mono16 = resample_audio(audio, 8000, 16000)
    np.testing.assert_array_equal(
        np.array(model.predict_proba(audio, sample_rate=8000)),
        np.array(model.predict_proba(mono16)),
    )
    path = tmp_path / "stereo.wav"
    write(str(path), np.column_stack([audio, audio]), 8000)
    assert len(model.predict_proba(path)) == len(
        model.predict_proba(audio, sample_rate=8000)
    )
    seconds = model.generate(mono16, return_seconds=True)
    samples = model.generate(mono16)
    assert seconds.timestamps == [{"start": 0.0, "end": 0.97}]
    assert samples.timestamps == [{"start": 0, "end": 15520}]
    assert model.get_speech_timestamps(mono16) == samples.timestamps


@pytest.mark.requires_weights
def test_runtime_does_not_need_conversion_dependencies(real_models):
    import subprocess
    import sys

    _, _, _, path = real_models
    code = """import sys
sys.modules['torch'] = None
sys.modules['kaldiio'] = None
sys.modules['kaldi_native_fbank'] = None
import numpy as np
from mlx_audio.vad import load
model = load(sys.argv[1], strict=True)
assert len(model.predict_proba(np.zeros(16000, np.float32))) == 98
"""
    subprocess.run(
        [sys.executable, "-c", code, str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
