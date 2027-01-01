import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from ..base import STTOutput
from ..wav2vec.wav2vec import ModelConfig, Wav2Vec2Model

# The CLI and OpenAI-style clients send ISO 639-1 codes ("en", "pt-BR"), while MMS
# names its languages with ISO 639-3 codes. Covers the languages Whisper supports.
_ISO_639_1_TO_3 = dict(pair.split(":") for pair in """
    af:afr am:amh ar:ara as:asm az:azj ba:bak be:bel bg:bul bn:ben bo:bod br:bre
    bs:bos ca:cat cs:cez cy:cym da:dan de:deu el:ell en:eng es:spa et:est eu:eus
    fa:fas fi:fin fo:fao fr:fra gl:glg gu:guj ha:hau he:heb hi:hin hr:hrv ht:hat
    hu:hun hy:hye id:ind is:isl it:ita ja:jpn jv:jav jw:jav ka:kat kk:kaz km:khm
    kn:kan ko:kor la:lat lb:ltz ln:lin lo:lao lt:lit lv:lav mg:mlg mi:mri mk:mkd
    ml:mal mn:mon mr:mar ms:zlm mt:mlt my:mya ne:npi nl:nld nn:nno no:nob oc:oci
    pa:pan pl:pol ps:pus pt:por ro:ron ru:rus sa:san sd:snd si:sin sk:slk sl:slv
    sn:sna so:som sq:sqi sr:srp su:sun sv:swe sw:swh ta:tam te:tel tg:tgk th:tha
    tk:tuk tl:tgl tr:tur tt:tat uk:ukr ur:urd uz:uzb vi:vie yi:yid yo:yor zh:cmn
    """.split())


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        if isinstance(config, dict):
            config = ModelConfig.from_dict(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)
        self._vocab = None
        self._processor = None
        self._vocabs = {}
        self._adapters = {}
        self._language = None
        self._default_language = None

    @property
    def sample_rate(self) -> int:
        return 16000

    def __call__(self, input_values: mx.array) -> mx.array:
        outputs = self.wav2vec2(input_values)
        logits = self.lm_head(outputs.last_hidden_state)
        return logits

    def _ctc_decode(self, logits: mx.array) -> List[List[int]]:
        predictions = mx.argmax(logits, axis=-1)
        batch_tokens = []
        for b in range(predictions.shape[0]):
            tokens = []
            prev = -1
            for t in range(predictions.shape[1]):
                token = int(predictions[b, t])
                if token != prev and token != 0:
                    tokens.append(token)
                prev = token
            batch_tokens.append(tokens)
        return batch_tokens

    def _tokens_to_text(self, tokens: List[int]) -> str:
        if self._processor is not None:
            return self._processor.decode(tokens, group_tokens=False)
        if self._vocab is None:
            return " ".join(str(t) for t in tokens)
        return "".join(self._vocab.get(t, "") for t in tokens).replace("|", " ")

    def _resolve_language(self, language: str) -> str:
        """Map a language code to the name the checkpoint uses for it."""
        code = language.strip().lower()
        if code in self._vocabs:
            return code
        code = _ISO_639_1_TO_3.get(re.split("[-_]", code, maxsplit=1)[0], code)
        if code in self._vocabs:
            return code

        # Some languages have one adapter per script, e.g. "urd-script_arabic".
        scripts = [name for name in self._vocabs if name.startswith(f"{code}-script_")]
        if len(scripts) == 1:
            return scripts[0]
        if scripts:
            raise ValueError(
                f"Language '{language}' is available in several scripts. "
                f"Choose one of: {', '.join(sorted(scripts))}"
            )
        raise ValueError(
            f"Unsupported language: '{language}'. MMS uses ISO 639-3 codes such as "
            "'eng' or 'ara'; the keys of the checkpoint's vocab.json list them all."
        )

    def set_language(self, language: Optional[str] = None) -> None:
        """Load the adapter, CTC head and vocabulary of a language.

        ``None`` selects the language the model was loaded with. A checkpoint with
        a single vocabulary has nothing to select, so ``language`` is ignored.
        """
        if len(self._vocabs) < 2:
            return
        language = (
            self._resolve_language(language) if language else self._default_language
        )
        if language == self._language:
            return
        if language not in self._adapters:
            raise ValueError(
                f"The checkpoint has no adapter.{language}.safetensors file, "
                f"which language '{language}' needs."
            )
        self._load_adapter(self._adapters[language])
        self._use_vocab(language)

    def _load_adapter(self, path: Path) -> None:
        weights = self.sanitize(mx.load(str(path)))
        self.load_weights(list(weights.items()), strict=False)

    def _use_vocab(self, language: str) -> None:
        self._vocab = {v: k for k, v in self._vocabs[language].items()}
        if self._processor is not None:
            self._processor.tokenizer.set_target_lang(language)
        self._language = language

    def generate(
        self,
        audio,
        *,
        language: Optional[str] = None,
        verbose: bool = False,
        dtype: mx.Dtype = mx.float32,
        **kwargs,
    ) -> STTOutput:
        kwargs.pop("generation_stream", None)
        kwargs.pop("max_tokens", None)
        kwargs.pop("temperature", None)
        kwargs.pop("source_lang", None)
        kwargs.pop("target_lang", None)
        kwargs.pop("stream", None)

        self.set_language(language)

        start_time = time.time()

        if isinstance(audio, (str, Path)):
            from mlx_audio.stt.utils import load_audio

            audio = load_audio(str(audio), sr=self.sample_rate, dtype=dtype)
        elif not isinstance(audio, mx.array):
            audio = mx.array(audio)

        if audio.ndim == 1:
            audio = audio[None, :]

        if audio.dtype != dtype:
            audio = audio.astype(dtype)

        audio = (audio - mx.mean(audio, axis=-1, keepdims=True)) / (
            mx.std(audio, axis=-1, keepdims=True) + 1e-7
        )

        logits = self(audio)
        mx.eval(logits)

        decoded = self._ctc_decode(logits)
        text = self._tokens_to_text(decoded[0])

        duration = audio.shape[-1] / self.sample_rate
        end_time = time.time()
        total_time = end_time - start_time

        if verbose:
            print(f"Text: {text}")

        return STTOutput(
            text=text.strip(),
            segments=[{"text": text.strip(), "start": 0.0, "end": duration}],
            total_time=total_time,
        )

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        sanitized = {}
        for k, v in weights.items():
            if k.endswith(".conv.weight"):
                v = v.swapaxes(1, 2)
            if k.endswith(".conv.weight_v") or k.endswith(".conv.weight_g"):
                v = v.swapaxes(1, 2)
            if k.endswith(".parametrizations.weight.original0"):
                k = k.replace(".parametrizations.weight.original0", ".weight_g")
                v = v.swapaxes(1, 2)
            if k.endswith(".parametrizations.weight.original1"):
                k = k.replace(".parametrizations.weight.original1", ".weight_v")
                v = v.swapaxes(1, 2)
            if (
                k.startswith("quantizer.")
                or k.startswith("project_")
                or k == "masked_spec_embed"
            ):
                continue

            sanitized[k] = v
        return sanitized

    @classmethod
    def post_load_hook(cls, model: "Model", model_path: Path) -> "Model":
        model_path = Path(model_path)

        vocab_path = model_path / "vocab.json"
        if vocab_path.exists():
            with open(vocab_path) as f:
                vocab = json.load(f)
            if isinstance(next(iter(vocab.values())), dict):
                model._vocabs = vocab
            else:
                model._vocab = {v: k for k, v in vocab.items()}

        try:
            from transformers import AutoProcessor

            model._processor = AutoProcessor.from_pretrained(str(model_path))
        except Exception:
            model._processor = None

        adapters = {
            path.name[len("adapter.") : -len(".safetensors")]: path
            for path in sorted(model_path.glob("adapter.*.safetensors"))
        }
        # The base weights hold a single language. Without adapters, keep it.
        languages = [name for name in adapters if name in model._vocabs]
        languages = languages or list(model._vocabs)
        default = next((n for n in ("eng", "en", *languages) if n in languages), None)

        adapter_path = adapters.get(
            default or "eng", next(iter(adapters.values()), None)
        )
        if adapter_path is not None:
            model._load_adapter(adapter_path)
        if default is not None:
            model._adapters = adapters
            model._default_language = default
            model._use_vocab(default)
        return model
