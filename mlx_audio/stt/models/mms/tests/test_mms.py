import dataclasses
import inspect
import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from transformers import (
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Processor,
)

from mlx_audio.stt.models.mms.mms import Model
from mlx_audio.stt.models.wav2vec.wav2vec import ModelConfig


def _small_config():
    return ModelConfig(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        conv_dim=(16, 16),
        conv_stride=(2, 2),
        conv_kernel=(4, 3),
        num_feat_extract_layers=2,
        num_conv_pos_embeddings=8,
        num_conv_pos_embedding_groups=4,
    )


class TestConfig(unittest.TestCase):

    def test_defaults(self):
        config = ModelConfig()
        self.assertEqual(config.model_type, "wav2vec2")
        self.assertEqual(config.hidden_size, 768)

    def test_from_dict(self):
        d = {"hidden_size": 1024, "num_hidden_layers": 24}
        config = ModelConfig.from_dict(d)
        self.assertEqual(config.hidden_size, 1024)


class TestCTCDecode(unittest.TestCase):

    def test_greedy_decode(self):
        config = _small_config()
        model = Model(config)
        logits = mx.zeros((1, 10, 32))
        logits = logits.at[0, 0, 5].add(10.0)
        logits = logits.at[0, 1, 5].add(10.0)
        logits = logits.at[0, 2, 8].add(10.0)
        logits = logits.at[0, 3, 0].add(10.0)  # blank
        logits = logits.at[0, 4, 8].add(10.0)
        decoded = model._ctc_decode(logits)
        self.assertEqual(decoded[0], [5, 8, 8])

    def test_all_blanks(self):
        config = _small_config()
        model = Model(config)
        logits = mx.zeros((1, 5, 32))
        decoded = model._ctc_decode(logits)
        self.assertEqual(decoded[0], [])


class TestTokensToText(unittest.TestCase):

    def test_with_vocab(self):
        config = _small_config()
        model = Model(config)
        model._vocab = {1: "h", 2: "e", 3: "l", 4: "o", 5: "|"}
        text = model._tokens_to_text([1, 2, 3, 3, 4, 5, 1, 2])
        self.assertEqual(text, "hello he")

    def test_without_vocab(self):
        config = _small_config()
        model = Model(config)
        text = model._tokens_to_text([1, 2, 3])
        self.assertEqual(text, "1 2 3")


class TestProcessorDecode(unittest.TestCase):

    VOCAB = {
        "<pad>": 0,
        "<s>": 1,
        "</s>": 2,
        "<unk>": 3,
        "|": 4,
        "h": 5,
        "e": 6,
        "l": 7,
        "o": 8,
        "w": 9,
        "r": 10,
        "d": 11,
    }

    def setUp(self):
        with tempfile.TemporaryDirectory() as tmp:
            vocab_path = Path(tmp) / "vocab.json"
            vocab_path.write_text(json.dumps(self.VOCAB))
            tokenizer = Wav2Vec2CTCTokenizer(str(vocab_path))
        self.processor = Wav2Vec2Processor(
            feature_extractor=Wav2Vec2FeatureExtractor(), tokenizer=tokenizer
        )
        self.model = Model(_small_config())

    def _transcribe(self, frames, processor):
        logits = mx.zeros((1, len(frames), 32))
        for t, token in enumerate(frames):
            logits = logits.at[0, t, self.VOCAB[token]].add(10.0)
        self.model._processor = processor
        self.model._vocab = {v: k for k, v in self.VOCAB.items()}
        return self.model._tokens_to_text(self.model._ctc_decode(logits)[0])

    def test_decode(self):
        cases = [
            ("h h e l <pad> l o o", "hello"),
            ("h e l <pad> l o | w o r l d", "hello world"),
            (
                "<pad> <pad> h h <pad> e e e l l <pad> <pad> l l o <pad> <pad>",
                "hello",
            ),
            ("<pad> <pad> <pad>", ""),
        ]
        for frames, expected in cases:
            for processor in (self.processor, None):
                with self.subTest(frames=frames, processor=processor is not None):
                    text = self._transcribe(frames.split(), processor)
                    self.assertEqual(text.strip(), expected)


class TestModelSanitize(unittest.TestCase):

    def setUp(self):
        self.config = _small_config()
        self.model = Model(self.config)

    def test_keeps_lm_head(self):
        weights = {"lm_head.weight": mx.zeros((32, 32))}
        sanitized = self.model.sanitize(weights)
        self.assertIn("lm_head.weight", sanitized)

    def test_keeps_wav2vec2_prefix(self):
        weights = {
            "wav2vec2.encoder.layers.0.attention.q_proj.weight": mx.zeros((32, 32))
        }
        sanitized = self.model.sanitize(weights)
        self.assertIn("wav2vec2.encoder.layers.0.attention.q_proj.weight", sanitized)

    def test_conv_transpose(self):
        weights = {
            "wav2vec2.feature_extractor.conv_layers.0.conv.weight": mx.zeros((16, 1, 4))
        }
        sanitized = self.model.sanitize(weights)
        key = "wav2vec2.feature_extractor.conv_layers.0.conv.weight"
        self.assertEqual(sanitized[key].shape, (16, 4, 1))

    def test_skips_quantizer(self):
        weights = {"quantizer.weight_proj.weight": mx.zeros((32, 32))}
        sanitized = self.model.sanitize(weights)
        self.assertEqual(len(sanitized), 0)

    def test_skips_masked_spec(self):
        weights = {"masked_spec_embed": mx.zeros((32,))}
        sanitized = self.model.sanitize(weights)
        self.assertEqual(len(sanitized), 0)


class TestModel(unittest.TestCase):

    def setUp(self):
        self.config = _small_config()
        self.model = Model(self.config)

    def test_init(self):
        self.assertIsNotNone(self.model.wav2vec2)
        self.assertIsNotNone(self.model.lm_head)

    def test_segment_duration_uses_sample_axis(self):
        for shape in [(320,), (1, 320)]:
            with self.subTest(shape=shape):
                result = self.model.generate(mx.zeros(shape))
                self.assertEqual(result.segments[0]["end"], 320 / 16000)

    def test_sample_rate(self):
        self.assertEqual(self.model.sample_rate, 16000)

    def test_forward(self):
        audio = mx.random.normal((1, 320))
        logits = self.model(audio)
        mx.eval(logits)
        self.assertEqual(logits.shape[0], 1)
        self.assertEqual(logits.shape[2], 32)


class TestLanguage(unittest.TestCase):

    # The vocabularies differ in size, and each adapter below always predicts the
    # last letter of its own vocabulary.
    LETTERS = {
        "eng": "abc",
        "ara": "ابتثج",
        "rus": "эюя",
        "cmn-script_simplified": "的一是不了人",
        "urd-script_arabic": "پٹ",
        "urd-script_latin": "xyz",
    }
    SPECIAL = ["<pad>", "<s>", "</s>", "<unk>", "|"]

    def _load(self, adapters=None, languages=None, processor=True, flat=False):
        """Run the load hook on a small checkpoint with MMS's file layout."""
        languages = list(self.LETTERS) if languages is None else languages
        adapters = languages if adapters is None else adapters
        vocab = {
            name: {
                token: i
                for i, token in enumerate(self.SPECIAL + list(self.LETTERS[name]))
            }
            for name in languages
        }
        base = "eng" if "eng" in languages else languages[0]
        config = dataclasses.replace(
            _small_config(),
            vocab_size=len(vocab[base]),
            do_stable_layer_norm=True,
            adapter_attn_dim=4,
        )
        model = Model(config)
        self.adapters = {}

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)

        for name in languages:
            size = len(vocab[name])
            weights = {
                key: mx.random.normal(value.shape)
                for key, value in tree_flatten(model.parameters())
                if ".adapter_layer." in key
            }
            weights["lm_head.weight"] = mx.zeros((size, config.hidden_size))
            weights["lm_head.bias"] = mx.arange(size).astype(mx.float32)
            self.adapters[name] = weights
            if name in adapters:
                mx.save_safetensors(str(path / f"adapter.{name}.safetensors"), weights)
        # The base weights hold one language too.
        model.load_weights(list(self.adapters[base].items()), strict=False)

        (path / "vocab.json").write_text(
            json.dumps(vocab[base] if flat else vocab), encoding="utf-8"
        )
        if processor:
            tokenizer = Wav2Vec2CTCTokenizer(
                str(path / "vocab.json"), target_lang=None if flat else base
            )
            Wav2Vec2Processor(
                feature_extractor=Wav2Vec2FeatureExtractor(), tokenizer=tokenizer
            ).save_pretrained(path)
        model = Model.post_load_hook(model, path)
        self.assertEqual(model._processor is not None, processor)
        return model

    def _text(self, model, **kwargs):
        return model.generate(mx.random.normal((3200,)), **kwargs).text

    def _assert_uses(self, model, name, **kwargs):
        self.assertEqual(self._text(model, **kwargs), self.LETTERS[name][-1])
        parameters = dict(tree_flatten(model.parameters()))
        for key, value in self.adapters[name].items():
            self.assertTrue(mx.array_equal(parameters[key], value), key)

    def test_switches_language_on_one_model(self):
        cases = [
            (None, "eng"),
            ("ara", "ara"),
            ("rus", "rus"),
            ("eng", "eng"),
            ("urd-script_latin", "urd-script_latin"),
            ("ara", "ara"),
            # A request without a language must not inherit the previous one.
            (None, "eng"),
            ("ara", "ara"),
            ("", "eng"),
        ]
        for processor in (True, False):
            model = self._load(processor=processor)
            for language, name in cases:
                with self.subTest(processor=processor, language=language):
                    self._assert_uses(model, name, language=language)

    def test_maps_two_letter_codes(self):
        model = self._load()
        for language, name in [
            ("en", "eng"),
            ("ar", "ara"),
            ("RU", "rus"),
            ("ar-IQ", "ara"),
            ("ru_RU", "rus"),
            ("zh", "cmn-script_simplified"),
        ]:
            with self.subTest(language=language):
                self._assert_uses(model, name, language=language)

    def test_unknown_language_is_an_error(self):
        model = self._load()
        self._text(model, language="ara")
        for language in ["xyz", "xx", "Klingon"]:
            with self.subTest(language=language):
                with self.assertRaisesRegex(ValueError, language):
                    self._text(model, language=language)
        self._assert_uses(model, "ara", language="ara")

    def test_language_with_several_scripts_lists_them(self):
        model = self._load()
        with self.assertRaisesRegex(ValueError, "urd-script_arabic, urd-script_latin"):
            self._text(model, language="ur")

    def test_missing_adapter_file_is_an_error(self):
        model = self._load(adapters=["eng", "ara"])
        with self.assertRaisesRegex(ValueError, "adapter.rus.safetensors"):
            self._text(model, language="rus")

    def test_default_vocabulary_matches_default_adapter(self):
        model = self._load(adapters=["rus"])
        self._assert_uses(model, "rus")

    def test_checkpoint_without_adapters_keeps_its_language(self):
        model = self._load(adapters=[])
        self._assert_uses(model, "eng")
        self._assert_uses(model, "eng", language="en")
        with self.assertRaisesRegex(ValueError, "adapter.ara.safetensors"):
            self._text(model, language="ar")

    def test_single_language_checkpoint_ignores_language(self):
        # The CLI sends "en" when --language is not given.
        for flat in (False, True):
            with self.subTest(flat=flat):
                model = self._load(languages=["rus"], flat=flat)
                self._assert_uses(model, "rus")
                self._assert_uses(model, "rus", language="en")

    def test_language_is_a_named_parameter(self):
        # The server forwards only the options that generate() names.
        self.assertIn("language", inspect.signature(Model.generate).parameters)


if __name__ == "__main__":
    unittest.main()
