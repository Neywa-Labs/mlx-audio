"""Pure-Python Pokka v5 multilingual text frontend (25 languages, 12,160-ID BPE).

Supports English (US/GB/AU Misaki IPA), French (IPA), Russian (lexical stress),
Mandarin (phrase-segmented pypinyin), Korean (Hangul Jamo), Japanese (kana /
optional pyopenjtalk), Cantonese (optional ToJyutping), and direct BPE across
all 25 Pokka languages with zero Rust runtime dependency.
"""

from __future__ import annotations

import gzip
import json
import re
import unicodedata as ud
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tokenizers import Tokenizer

LANGUAGES: Tuple[str, ...] = (
    "en", "cs", "es", "ar", "ru",
    "fr", "pt", "de", "it", "zh",
    "ja", "ko", "hi", "tr", "id",
    "pl", "nl", "vi", "fa", "uk",
    "yue", "sv", "ur", "th", "bn",
)

VARIETIES: Tuple[str, ...] = (
    "pt-BR", "pt-PT",
    "ar-MSA", "ar-EG", "ar-LEV", "ar-GLF", "ar-MAG",
    "en-US", "en-GB", "en-AU",
)
VARIETY_TO_LANG: Dict[str, str] = {v: v.split("-", 1)[0] for v in VARIETIES}

ASSET_FILES: Dict[str, str] = {
    "en_us": "en_us.json.gz",
    "en_gb": "en_gb.json.gz",
    "fr_ipa": "fr_ipa.json.gz",
    "ru_stress": "ru_stress.json.gz",
    "zh_phrases": "zh_phrases.json.gz",
}

EN_IPA_SYMBOLS: Tuple[str, ...] = (
    "A", "I", "O", "Q", "W", "Y",
    "a", "b", "d", "f", "h", "i", "j", "k", "l", "m", "n", "p", "s", "t", "u",
    "v", "w", "z",
    "æ", "ð", "ŋ", "ɑ", "ɒ", "ɔ", "ə", "ɛ", "ɜ", "ɡ", "ɪ", "ɹ", "ɾ", "ʃ",
    "ʊ", "ʌ", "ʒ", "ʔ", "ʤ", "ʧ", "ˈ", "ˌ", "ː", "θ", "ᵊ", "ᵻ",
)
EN_IPA_SET = frozenset(EN_IPA_SYMBOLS)

FR_IPA_SYMBOLS: Tuple[str, ...] = (
    "a", "ɑ", "e", "ɛ", "ə", "i", "o", "ɔ", "ø", "œ", "u", "y",
    "ɑ\u0303", "ɛ\u0303", "ɔ\u0303", "œ\u0303",
    "j", "w", "ɥ",
    "p", "b", "t", "d", "k", "g", "f", "v", "s", "z", "ʃ", "ʒ",
    "m", "n", "ɲ", "ŋ", "l", "ʁ",
    "ː", "ʔ",
)
FR_IPA_SET = frozenset(FR_IPA_SYMBOLS)

PINYIN: Tuple[str, ...] = tuple(
    """a ai an ang ao ba bai ban bang bao bei ben beng bi bian biang biao bie bin bing bo bong bu ca
cai can cang cao ce cei cen ceng cha chai chan chang chao che chen cheng chi chong chou chu
chua chuai chuan chuang chui chun chuo ci cong cou cu cuan cui cun cuo da dai dan dang dao de
dei den deng di dia dian diao die din ding diu dong dou du duan dui dun duo e ei en eng er fa
fan fang fei fen feng fiao fo fou fu ga gai gan gang gao ge gei gen geng gong gou gu gua guai
guan guang gui gun guo ha hai han hang hao he hei hen heng hm hng hong hou hu hua huai huan
huang hui hun huo ji jia jian jiang jiao jie jin jing jiong jiu ju juan jue jun ka kai kan kang
kao ke kei ken keng kong kou ku kua kuai kuan kuang kui kun kuo la lai lan lang lao le lei len
leng li lia lian liang liao lie lin ling liu lo long lou lu luan lun luo lü lüe m ma mai man
mang mao me mei men meng mi mian miao mie min ming miu mo mou mu n na nai nan nang nao ne nei
nen neng ng ni nia nian niang niao nie nin ning niu nong nou nu nuan nun nuo nü nüe o ou pa pai
pan pang pao pei pen peng pi pian piao pie pin ping po pou pu qi qia qian qiang qiao qie qin
qing qiong qiu qu quan que qun ran rang rao re ren reng ri rong rou ru rua ruan rui run ruo sa
sai san sang sao se sen seng sha shai shan shang shao she shei shen sheng shi shou shu shua
shuai shuan shuang shui shun shuo si song sou su suan sui sun suo ta tai tan tang tao te tei
teng ti tian tiao tie ting tong tou tu tuan tui tun tuo wa wai wan wang wei wen weng wo wong wu
xi xia xian xiang xiao xie xin xing xiong xiu xu xuan xue xun ya yan yang yao ye yi yin ying yo
yong you yu yuan yue yun za zai zan zang zao ze zei zen zeng zha zhai zhan zhang zhao zhe zhei
zhen zheng zhi zhong zhou zhu zhua zhuai zhuan zhuang zhui zhun zhuo zi zong zou zu zuan zui
zun zuo ê""".split()
)

ONSETS: Tuple[str, ...] = tuple("gw kw ng b p m f d t n l g k w h z c s j".split())
RIMES: Tuple[str, ...] = tuple(
    """aa aai aau aam aan aang aap aat aak
a ai au am an ang ap at ak
e ei eu em en eng ep et ek i iu im in ing ip it ik
o oi ou on ong ot ok oe oeng oet oek eoi eon eot
u ui um un ung up ut uk yu yun yut m ng""".split()
)

JAMO: Dict[str, str] = {
    chr(n): pos
    for pos, start, size in (("L", 0x1100, 19), ("V", 0x1161, 21), ("T", 0x11A8, 27))
    for n in range(start, start + size)
}

_RESERVED_RE = re.compile(r"<(?:\||zh:|ja:|ko:|yue:|en:|fr:)")
_HAN_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々]+")
_JA_RUN_RE = re.compile(
    r"[\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaffー々]+"
)
_KO_RUN_RE = re.compile(r"[가-힣\u1100-\u11ffㄱ-ㅣ]+")

_EN_SIBILANTS = frozenset(("s", "z", "ʃ", "ʒ", "ʧ", "ʤ"))
_EN_VOICELESS = frozenset(("p", "t", "k", "f", "θ"))
_EN_ITEM_RE = re.compile(
    r"\[[^\[\]]+\]\(/[^/]+/\)"
    r"|<[^>\s]{1,32}>"
    r"|[A-Za-zÀ-ÖØ-öø-ÿ]+(?:['-][A-Za-zÀ-ÖØ-öø-ÿ]+)*"
    r"|[^A-Za-zÀ-ÖØ-öø-ÿ\[<]+"
    r"|."
)
_FR_ITEM_RE = re.compile(
    r"\[[^\[\]]+\]\(/[^/]+/\)"
    r"|<[^>\s]{1,32}>"
    r"|[A-Za-zÀ-ÖØ-öø-ÿŒœÆæ]+(?:['-][A-Za-zÀ-ÖØ-öø-ÿŒœÆæ]+)*"
    r"|[^A-Za-zÀ-ÖØ-öø-ÿŒœÆæ\[<]+"
    r"|."
)
_RU_PIECE_RE = re.compile(
    r"(?: ?[А-Яа-яЁё]+(?:\u0301[А-Яа-яЁё]*)*)|(?:[^А-Яа-яЁё]+)"
)
_FR_ELISIONS: Tuple[Tuple[str, str], ...] = (
    ("jusqu'", "ʒysk"),
    ("lorsqu'", "lɔʁsk"),
    ("puisqu'", "pɥisk"),
    ("quelqu'", "kɛlk"),
    ("qu'", "k"),
    ("l'", "l"),
    ("d'", "d"),
    ("j'", "ʒ"),
    ("n'", "n"),
    ("s'", "s"),
    ("c'", "s"),
    ("t'", "t"),
    ("m'", "m"),
)
_FR_SKIP = frozenset(
    {
        "les", "des", "ces", "mes", "tes", "ses", "nos", "vos", "leurs",
        "un", "aux", "en", "on", "est", "sont", "était", "étaient",
        "nous", "vous", "ils", "elles", "très", "tout", "tous",
        "dans", "sans", "sous", "chez", "mais", "plus", "moins", "bien",
        "trop", "quand", "dont", "deux", "trois", "six", "dix",
        "grand", "petit", "bon",
        "fils", "sens", "os", "but", "soit", "as", "vis", "fier", "fiers", "lions",
        "couvent", "président", "résident", "parent", "violent", "négligent",
        "excellent", "content", "absent", "urgent", "portions", "éditions",
        "mentions", "convient", "affluent", "influent", "équivalent",
        "coïncident", "expédient",
    }
)
_FR_EUPHONIC_T_FOLLOWERS = frozenset({"il", "ils", "elle", "elles", "on"})

_ZH_SINGLE_OVERRIDES: Dict[str, str] = {
    "谁": "shei2",
    "长": "chang2",
    "得": "de5",
    "脏": "zang1",
    "似": "si4",
    "切": "qie1",
    "弹": "tan2",
    "嚼": "jiao2",
}
_ZH_EXTRA_PHRASES: Dict[str, List[str]] = {
    "没还": ["mei2", "huan2"],
    "还鞘": ["huan2", "qiao4"],
    "还我": ["huan2", "wo3"],
    "还你": ["huan2", "ni3"],
    "还他": ["huan2", "ta1"],
    "还她": ["huan2", "ta1"],
    "白切": ["bai2", "qie1"],
    "弹吉他": ["tan2", "ji2", "ta1"],
}

_SMART_TRANS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2014": " — ",
        "\u2013": "-",
        "\u00a0": " ",
        "\u200b": "",
    }
)


def detect_language(text: str) -> str:
    """Lightweight script-based language detector for lang_code='auto'."""
    if not text:
        return "en"
    hiragana_katakana = sum(1 for c in text if "\u3040" <= c <= "\u30ff")
    if hiragana_katakana >= 2:
        return "ja"
    hangul = sum(1 for c in text if "가" <= c <= "힣")
    if hangul >= 2:
        return "ko"
    han = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    if han >= 2:
        return "zh"
    cyrillic = sum(1 for c in text if "\u0400" <= c <= "\u04ff")
    if cyrillic >= 3:
        if any(c in "іїєґІЇЄҐ" for c in text):
            return "uk"
        return "ru"
    arabic = sum(1 for c in text if "\u0600" <= c <= "\u06ff")
    if arabic >= 3:
        if any(c in "پچژگ" for c in text):
            return "fa"
        return "ar"
    devanagari = sum(1 for c in text if "\u0900" <= c <= "\u097f")
    if devanagari >= 2:
        return "hi"
    thai = sum(1 for c in text if "\u0e00" <= c <= "\u0e7f")
    if thai >= 2:
        return "th"
    bengali = sum(1 for c in text if "\u0980" <= c <= "\u09ff")
    if bengali >= 2:
        return "bn"
    return "en"


def _en_plural_or_possessive_suffix(stem_ipa: str) -> str:
    if not stem_ipa:
        return "z"
    last = stem_ipa[-1]
    if last in _EN_SIBILANTS:
        return "ɪz"
    if last in _EN_VOICELESS:
        return "s"
    return "z"


def _split_fr_ipa_symbols(ipa: str) -> List[str]:
    out: List[str] = []
    i = 0
    n = len(ipa)
    while i < n:
        if i + 1 < n and ipa[i + 1] == "\u0303":
            sym = ipa[i : i + 2]
            if sym in FR_IPA_SET:
                out.append(sym)
            i += 2
        else:
            if ipa[i] in FR_IPA_SET:
                out.append(ipa[i])
            i += 1
    return out


def _jyutping_tokens(reading: str) -> List[str]:
    if not reading or not re.fullmatch(r"[a-z]+[1-6]", reading):
        return []
    body, tone = reading[:-1], reading[-1]
    onset = next(
        (s for s in ONSETS if body.startswith(s) and body[len(s) :] in RIMES), ""
    )
    rime = body[len(onset) :]
    if rime not in RIMES:
        return []
    return [f"<yue:o:{onset or 'none'}>", f"<yue:r:{rime}>", f"<yue:t{tone}>"]


def _kana_tokens(reading: str) -> List[str]:
    return [
        f"<ja:{chr(ord(c) + 96) if 'ぁ' <= c <= 'ゖ' else c}>"
        for c in reading
    ]


def _all_phonetic_tokens() -> List[str]:
    tokens: List[str] = []
    tokens.extend(f"<zh:{s}>" for s in PINYIN)
    tokens.extend(f"<zh:t{i}>" for i in range(1, 6))
    tokens.extend(f"<yue:o:{s}>" for s in ("none", *ONSETS))
    tokens.extend(f"<yue:r:{s}>" for s in RIMES)
    tokens.extend(f"<yue:t{i}>" for i in range(1, 7))
    tokens.extend(
        f"<ja:{chr(n)}>" for n in (*range(0x30A1, 0x30FB), 0x30FC, 0x30FD, 0x30FE)
    )
    tokens.extend(("<ja:↓>", "<ja:/>"))
    tokens.extend(f"<ko:{pos}:{ch}>" for ch, pos in JAMO.items())
    tokens.extend(f"<en:{s}>" for s in EN_IPA_SYMBOLS)
    tokens.extend(f"<fr:{s}>" for s in FR_IPA_SYMBOLS)
    return tokens


@lru_cache(maxsize=16)
def _load_gz_json(path_str: str) -> dict:
    with gzip.open(path_str, "rt", encoding="utf-8") as f:
        return json.load(f)


def clean_text(text: str) -> str:
    text = ud.normalize("NFC", text).translate(_SMART_TRANS)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return text.strip()


# Lightweight English number-to-words normalizer for standalone integers/decimals/currencies.
_EN_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_EN_TENS = (
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
)


def _int_to_en(n: int) -> str:
    if n < 0:
        return "minus " + _int_to_en(-n)
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _EN_TENS[t] if r == 0 else f"{_EN_TENS[t]}-{_EN_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_EN_ONES[h]} hundred" + ("" if r == 0 else f" {_int_to_en(r)}")
    for scale, name in ((10**9, "billion"), (10**6, "million"), (10**3, "thousand")):
        if n >= scale:
            q, r = divmod(n, scale)
            return f"{_int_to_en(q)} {name}" + ("" if r == 0 else f" {_int_to_en(r)}")
    return str(n)


def _normalize_en_numbers(text: str) -> str:
    def _currency(m: re.Match) -> str:
        sym, raw = m.group(1), m.group(2).replace(",", "")
        unit = {"$": "dollar", "£": "pound", "€": "euro"}[sym]
        if "." in raw:
            whole_s, frac_s = raw.split(".", 1)
            whole = int(whole_s or "0")
            cents = int(frac_s[:2].ljust(2, "0"))
            parts = []
            if whole > 0 or cents == 0:
                parts.append(f"{_int_to_en(whole)} {unit}{'' if whole == 1 else 's'}")
            if cents > 0:
                sub = "penny" if (sym == "£" and cents == 1) else (
                    "pence" if sym == "£" else ("cent" if cents == 1 else "cents")
                )
                parts.append(f"{_int_to_en(cents)} {sub}")
            return " and ".join(parts)
        val = int(raw)
        return f"{_int_to_en(val)} {unit}{'' if val == 1 else 's'}"

    text = re.sub(r"([$£€])(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)", _currency, text)
    text = re.sub(
        r"(\d+(?:\.\d+)?)%",
        lambda m: f"{_normalize_en_decimal(m.group(1))} percent",
        text,
    )
    text = re.sub(
        r"\b(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\b",
        lambda m: _normalize_en_decimal(m.group(1).replace(",", "")),
        text,
    )
    return text


def _normalize_en_decimal(raw: str) -> str:
    if "." in raw:
        w, f = raw.split(".", 1)
        digits = " ".join(_EN_ONES[int(c)] for c in f if c.isdigit())
        return f"{_int_to_en(int(w))} point {digits}"
    n = int(raw)
    if 1900 <= n <= 2099 and len(raw) == 4:
        hi, lo = divmod(n, 100)
        if lo == 0:
            return f"{_int_to_en(hi)} hundred"
        if 2000 <= n <= 2009:
            return f"two thousand {_EN_ONES[lo]}"
        if lo < 10:
            return f"{_int_to_en(hi)} oh {_EN_ONES[lo]}"
        return f"{_int_to_en(hi)} {_int_to_en(lo)}"
    if n <= 10**12:
        return _int_to_en(n)
    return " ".join(_EN_ONES[int(c)] for c in raw)


_ZH_DIGITS = "零一二三四五六七八九"


def _int_to_zh(n: int) -> str:
    if n == 0:
        return "零"
    if n < 0:
        return "负" + _int_to_zh(-n)
    if n < 10:
        return _ZH_DIGITS[n]
    if n < 20:
        return "十" + ("" if n == 10 else _ZH_DIGITS[n % 10])
    if n < 100:
        t, r = divmod(n, 10)
        return _ZH_DIGITS[t] + "十" + ("" if r == 0 else _ZH_DIGITS[r])
    if n < 1000:
        h, r = divmod(n, 100)
        if r == 0:
            return _ZH_DIGITS[h] + "百"
        return _ZH_DIGITS[h] + "百" + ("零" if r < 10 else "") + (
            "一十" + ("" if r == 10 else _ZH_DIGITS[r % 10]) if 10 <= r < 20 else _int_to_zh(r)
        )
    if n < 10000:
        th, r = divmod(n, 1000)
        if r == 0:
            return _ZH_DIGITS[th] + "千"
        return _ZH_DIGITS[th] + "千" + ("零" if r < 100 else "") + _int_to_zh(r)
    if n < 10**8:
        w, r = divmod(n, 10000)
        if r == 0:
            return _int_to_zh(w) + "万"
        return _int_to_zh(w) + "万" + ("零" if r < 1000 else "") + _int_to_zh(r)
    return "".join(_ZH_DIGITS[int(c)] for c in str(n))


def _normalize_zh_numbers(text: str) -> str:
    text = re.sub(
        r"(\d+(?:\.\d+)?)%",
        lambda m: "百分之" + _zh_num_str(m.group(1)),
        text,
    )
    text = re.sub(
        r"(?<!\d)(\d{4})年",
        lambda m: "".join(_ZH_DIGITS[int(c)] for c in m.group(1)) + "年",
        text,
    )
    text = re.sub(
        r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)(?![A-Za-z0-9])",
        lambda m: _zh_num_str(m.group(1)),
        text,
    )
    return text


def _zh_num_str(raw: str) -> str:
    if "." in raw:
        w, f = raw.split(".", 1)
        return _int_to_zh(int(w)) + "点" + "".join(_ZH_DIGITS[int(c)] for c in f)
    return _int_to_zh(int(raw))


def normalize_text(text: str, language: str) -> str:
    text = clean_text(text)
    if not text:
        return ""
    if language == "en":
        return _normalize_en_numbers(text)
    if language == "zh":
        return _normalize_zh_numbers(text)
    return text


def default_max_tokens_per_chunk(language: str) -> int:
    return 110 if language == "yue" else 280


class PokkaFrontend:
    """Pure-Python Pokka v5 multilingual tokenizer & phonetic frontend."""

    def __init__(self, tokenizer_path: Path, assets_dir: Optional[Path] = None):
        self.tokenizer_path = Path(tokenizer_path)
        self.assets_dir = (
            Path(assets_dir)
            if assets_dir is not None
            else self.tokenizer_path.parent / "assets"
        )
        tok = Tokenizer.from_file(str(self.tokenizer_path))
        self.tokenizer = tok
        self.vocab_size = self.tokenizer.get_vocab_size()
        vocab = self.tokenizer.get_vocab()
        self.lang_token_ids = {lang: vocab[f"<|lang:{lang}|>"] for lang in LANGUAGES}
        self.variety_token_ids = {v: vocab[f"<|var:{v}|>"] for v in VARIETIES}
        self.units = {u: vocab[u] for u in _all_phonetic_tokens() if u in vocab}

        self._en_us: Optional[dict] = None
        self._en_gb: Optional[dict] = None
        self._en_us_multi: Optional[Dict[str, str]] = None
        self._en_gb_multi: Optional[Dict[str, str]] = None
        self._fr_ipa: Optional[Dict[str, str]] = None
        self._ru_stress: Optional[Dict[str, int]] = None
        self._zh_phrases: Optional[Dict[str, str]] = None
        self._zh_max_len: int = 5

    def _load_asset(self, key: str) -> dict:
        path = self.assets_dir / ASSET_FILES[key]
        if not path.is_file():
            return {}
        return _load_gz_json(str(path.resolve()))

    def _get_en_dict(self, variety: Optional[str]) -> Tuple[dict, Dict[str, str]]:
        if variety in ("en-GB", "en-AU"):
            if self._en_gb is None or self._en_gb_multi is None:
                d = self._load_asset("en_gb")
                self._en_gb = d
                self._en_gb_multi = {
                    k.lower(): v for k, v in d.items() if " " in k and isinstance(v, str)
                }
            return self._en_gb, self._en_gb_multi
        if self._en_us is None or self._en_us_multi is None:
            d = self._load_asset("en_us")
            self._en_us = d
            self._en_us_multi = {
                k.lower(): v for k, v in d.items() if " " in k and isinstance(v, str)
            }
        return self._en_us, self._en_us_multi

    def _get_fr_dict(self) -> Dict[str, str]:
        if self._fr_ipa is None:
            self._fr_ipa = self._load_asset("fr_ipa")
        return self._fr_ipa

    def _get_ru_dict(self) -> Dict[str, int]:
        if self._ru_stress is None:
            self._ru_stress = self._load_asset("ru_stress")
        return self._ru_stress

    def _get_zh_phrases(self) -> Dict[str, str]:
        if self._zh_phrases is None:
            self._zh_phrases = self._load_asset("zh_phrases")
            self._zh_max_len = max((len(k) for k in self._zh_phrases), default=5)
        return self._zh_phrases

    def _literal(self, text: str) -> List[int]:
        if not text:
            return []
        parts = re.split("(<)", text) if _RESERVED_RE.search(text) else [text]
        out: List[int] = []
        for part in parts:
            if part:
                out.extend(self.tokenizer.encode(part, add_special_tokens=False).ids)
        return out

    def _ipa_syms_to_ids(
        self, syms, valid_set: frozenset, prefix: str
    ) -> List[int]:
        ids: List[int] = []
        space_ids: Optional[List[int]] = None
        for sym in syms:
            if sym == " ":
                if space_ids is None:
                    space_ids = self._literal(" ")
                ids.extend(space_ids)
            elif sym in valid_set:
                ids.append(self.units[f"<{prefix}:{sym}>"])
        return ids

    def _pack_chunks(
        self, chunks: List[Tuple[str, Optional[List[int]]]]
    ) -> List[int]:
        out: List[int] = []
        lit_buf: List[str] = []

        def flush_lit() -> None:
            if lit_buf:
                out.extend(self._literal("".join(lit_buf)))
                lit_buf.clear()

        for raw_txt, phon_ids in chunks:
            if phon_ids is None:
                lit_buf.append(raw_txt)
            else:
                if lit_buf and lit_buf[-1].endswith(" "):
                    if lit_buf[-1] == " ":
                        lit_buf.pop()
                    else:
                        lit_buf[-1] = lit_buf[-1][:-1]
                    flush_lit()
                    out.extend(self._literal(" "))
                    out.extend(phon_ids)
                else:
                    flush_lit()
                    out.extend(phon_ids)
        flush_lit()
        return out

    def _lookup_en_word(self, word: str, lex: dict) -> Optional[str]:
        val = lex.get(word)
        low = word.lower()
        entry = val if val is not None else (lex.get(low) if low != word else None)
        if isinstance(entry, str):
            return entry
        if isinstance(entry, dict):
            # Leave heteronyms as raw BPE for Prefix-LM contextual disambiguation.
            return None
        if low.endswith("'s") and len(low) > 2:
            stem_ipa = self._lookup_en_word(word[:-2], lex)
            if stem_ipa is not None:
                return stem_ipa + _en_plural_or_possessive_suffix(stem_ipa)
            return None
        for suf, phone in (("'ll", "l"), ("'d", "d"), ("'ve", "v")):
            if low.endswith(suf) and len(low) > len(suf):
                stem_ipa = self._lookup_en_word(word[: -len(suf)], lex)
                if stem_ipa is not None:
                    return stem_ipa + phone
                return None
        if "-" in word:
            parts = word.split("-")
            if all(parts):
                sub_ipas = [self._lookup_en_word(p, lex) for p in parts]
                if all(s is not None for s in sub_ipas):
                    return " ".join(sub_ipas)  # type: ignore[arg-type]
        return None

    def _encode_en(self, text: str, variety: Optional[str]) -> List[int]:
        lex, multi = self._get_en_dict(variety)
        norm = normalize_text(text, "en")
        if not norm:
            return []
        tokens = _EN_ITEM_RE.findall(norm)
        n = len(tokens)
        chunks: List[Tuple[str, Optional[List[int]]]] = []
        i = 0
        while i < n:
            tok = tokens[i]
            if tok[0].isalpha():
                matched_multi = False
                for k_words in (3, 2):
                    end_idx = i + 2 * k_words - 1
                    if end_idx <= n:
                        span_toks = tokens[i:end_idx]
                        if all(
                            span_toks[j] == " " for j in range(1, len(span_toks), 2)
                        ) and all(
                            span_toks[j][0].isalpha()
                            for j in range(0, len(span_toks), 2)
                        ):
                            phrase = "".join(span_toks)
                            ipa = multi.get(phrase.lower())
                            if ipa:
                                chunks.append(
                                    (phrase, self._ipa_syms_to_ids(ipa, EN_IPA_SET, "en"))
                                )
                                i = end_idx
                                matched_multi = True
                                break
                if matched_multi:
                    continue
                ipa = self._lookup_en_word(tok, lex)
                if ipa:
                    chunks.append((tok, self._ipa_syms_to_ids(ipa, EN_IPA_SET, "en")))
                else:
                    chunks.append((tok, None))
            else:
                chunks.append((tok, None))
            i += 1
        return self._pack_chunks(chunks)

    def _lookup_fr_word(self, word: str, lex: Dict[str, str]) -> Optional[List[str]]:
        if len(word) == 1:
            ipa = lex.get(word)
            return _split_fr_ipa_symbols(ipa) if ipa else None
        low = word.lower()
        if low in _FR_SKIP:
            return None
        ipa = lex.get(low)
        if ipa:
            return _split_fr_ipa_symbols(ipa)
        for prefix, pref_ipa in _FR_ELISIONS:
            if low.startswith(prefix) and len(low) > len(prefix):
                stem = low[len(prefix) :]
                if stem in _FR_SKIP:
                    return None
                stem_ipa = lex.get(stem)
                if stem_ipa:
                    return _split_fr_ipa_symbols(pref_ipa) + _split_fr_ipa_symbols(
                        stem_ipa
                    )
                return None
        if "-" in low:
            parts = low.split("-")
            if all(parts) and not any(p in _FR_SKIP for p in parts):
                sub: List[Optional[List[str]]] = []
                for idx, p in enumerate(parts):
                    if (
                        p == "t"
                        and 0 < idx < len(parts) - 1
                        and parts[idx + 1] in _FR_EUPHONIC_T_FOLLOWERS
                    ):
                        sub.append(["t"])
                    else:
                        sub.append(self._lookup_fr_word(p, lex))
                if all(s is not None for s in sub):
                    out: List[str] = []
                    for idx, s in enumerate(sub):
                        if idx > 0:
                            out.append(" ")
                        out.extend(s)  # type: ignore[arg-type]
                    return out
        return None

    def _encode_fr(self, text: str) -> List[int]:
        lex = self._get_fr_dict()
        norm = normalize_text(text, "fr")
        if not norm:
            return []
        chunks: List[Tuple[str, Optional[List[int]]]] = []
        for tok in _FR_ITEM_RE.findall(norm):
            if tok[0].isalpha():
                syms = self._lookup_fr_word(tok, lex)
                if syms:
                    chunks.append((tok, self._ipa_syms_to_ids(syms, FR_IPA_SET, "fr")))
                    continue
            chunks.append((tok, None))
        return self._pack_chunks(chunks)

    def _encode_ru(self, text: str) -> List[int]:
        norm = normalize_text(text, "ru")
        if not norm:
            return []
        stress_dict = self._get_ru_dict()
        out: List[int] = []
        for piece in _RU_PIECE_RE.findall(norm):
            lead = " " if piece.startswith(" ") else ""
            word = piece[1:] if lead else piece
            if (
                word
                and word[0].isalpha()
                and "\u0301" not in word
                and "ё" not in word.lower()
            ):
                idx = stress_dict.get(word.lower())
                if idx is not None and 0 <= idx < len(word):
                    stressed = lead + word[: idx + 1] + "\u0301" + word[idx + 1 :]
                    out.extend(self._literal(stressed))
                    continue
            out.extend(self._literal(piece))
        return out

    def _zh_phrase_segment(self, span: str) -> List[str]:
        try:
            from pypinyin import Style, lazy_pinyin
            from pypinyin.constants import PHRASES_DICT
        except ImportError:
            return []

        phrases = self._get_zh_phrases()
        max_len = self._zh_max_len
        out: List[str] = []
        i = 0
        n = len(span)
        unmatched_start = -1

        def flush_unmatched(end: int) -> None:
            nonlocal unmatched_start
            if unmatched_start >= 0:
                sub = span[unmatched_start:end]
                k = 0
                m = len(sub)
                while k < m:
                    hit = None
                    for j in range(min(m, k + 4), k + 1, -1):
                        cand = sub[k:j]
                        if cand in _ZH_EXTRA_PHRASES:
                            hit = (j, _ZH_EXTRA_PHRASES[cand])
                            break
                        if cand in PHRASES_DICT:
                            py_list = lazy_pinyin(
                                cand,
                                style=Style.TONE3,
                                neutral_tone_with_five=True,
                                errors=lambda s: list(s),
                            )
                            if len(py_list) == j - k:
                                hit = (j, py_list)
                                break
                    if hit is not None:
                        j, py_list = hit
                        out.extend(py_list)
                        k = j
                    else:
                        ch = sub[k]
                        ov = _ZH_SINGLE_OVERRIDES.get(ch)
                        if ov is not None:
                            out.append(ov)
                        else:
                            out.extend(
                                lazy_pinyin(
                                    ch,
                                    style=Style.TONE3,
                                    neutral_tone_with_five=True,
                                    errors=lambda s: list(s),
                                )
                            )
                        k += 1
                unmatched_start = -1

        while i < n:
            matched = None
            upper = min(max_len, n - i)
            for length in range(upper, 1, -1):
                cand = span[i : i + length]
                py = phrases.get(cand)
                if py is not None:
                    matched = (length, py)
                    break
            if matched is not None:
                flush_unmatched(i)
                length, py = matched
                out.extend(py.split())
                i += length
            else:
                if unmatched_start < 0:
                    unmatched_start = i
                i += 1
        flush_unmatched(n)
        return out

    def _encode_zh(self, text: str) -> List[int]:
        norm = normalize_text(text, "zh")
        if not norm:
            return []
        ids: List[int] = []
        cursor = 0
        for m in _HAN_RUN_RE.finditer(norm):
            if m.start() > cursor:
                ids.extend(self._literal(norm[cursor : m.start()]))
            span = m.group(0)
            readings = self._zh_phrase_segment(span)
            if len(readings) == len(span):
                for ch, rd in zip(span, readings):
                    clean_rd = (rd or "").replace("u:", "ü").replace("v", "ü")
                    rm = re.fullmatch(r"([a-züê]+)([1-5])", clean_rd)
                    if rm:
                        u1, u2 = f"<zh:{rm.group(1)}>", f"<zh:t{rm.group(2)}>"
                        if u1 in self.units and u2 in self.units:
                            ids.append(self.units[u1])
                            ids.append(self.units[u2])
                            continue
                    ids.extend(self._literal(ch))
            else:
                ids.extend(self._literal(span))
            cursor = m.end()
        if cursor < len(norm):
            ids.extend(self._literal(norm[cursor:]))
        return ids

    def _encode_ko(self, text: str) -> List[int]:
        norm = normalize_text(text, "ko")
        if not norm:
            return []
        ids: List[int] = []
        cursor = 0
        for m in _KO_RUN_RE.finditer(norm):
            if m.start() > cursor:
                ids.extend(self._literal(norm[cursor : m.start()]))
            for ch in ud.normalize("NFKD", m.group(0)):
                pos = JAMO.get(ch)
                if pos is not None:
                    tok = f"<ko:{pos}:{ch}>"
                    if tok in self.units:
                        ids.append(self.units[tok])
                        continue
                ids.extend(self._literal(ch))
            cursor = m.end()
        if cursor < len(norm):
            ids.extend(self._literal(norm[cursor:]))
        return ids

    def _encode_ja(self, text: str) -> List[int]:
        norm = normalize_text(text, "ja")
        if not norm:
            return []
        ids: List[int] = []
        cursor = 0
        try:
            import pyopenjtalk
        except ImportError:
            pyopenjtalk = None

        for m in _JA_RUN_RE.finditer(norm):
            if m.start() > cursor:
                ids.extend(self._literal(norm[cursor : m.start()]))
            span = m.group(0)
            if pyopenjtalk is not None:
                kana = pyopenjtalk.g2p(span, kana=True)
                units = _kana_tokens(kana)
                if units and all(u in self.units for u in units):
                    ids.extend(self.units[u] for u in units)
                else:
                    ids.extend(self._literal(span))
            else:
                # Emit phonetic kana tokens for kana characters; literal BPE for kanji.
                for ch in span:
                    if "\u3040" <= ch <= "\u30ff" or ch == "ー":
                        tok = _kana_tokens(ch)[0]
                        if tok in self.units:
                            ids.append(self.units[tok])
                            continue
                    ids.extend(self._literal(ch))
            cursor = m.end()
        if cursor < len(norm):
            ids.extend(self._literal(norm[cursor:]))
        return ids

    def _encode_yue(self, text: str) -> List[int]:
        norm = normalize_text(text, "yue")
        if not norm:
            return []
        try:
            from ToJyutping import get_jyutping_list
        except ImportError:
            return self._literal(norm)
        ids: List[int] = []
        cursor = 0
        for m in _HAN_RUN_RE.finditer(norm):
            if m.start() > cursor:
                ids.extend(self._literal(norm[cursor : m.start()]))
            for raw, reading in get_jyutping_list(m.group(0)):
                units = [_jyutping_tokens(s) for s in (reading or "").split()]
                if units and all(units) and all(
                    u in self.units for syl in units for u in syl
                ):
                    ids.extend(self.units[u] for syl in units for u in syl)
                else:
                    ids.extend(self._literal(raw))
            cursor = m.end()
        if cursor < len(norm):
            ids.extend(self._literal(norm[cursor:]))
        return ids

    def encode(
        self,
        text: str,
        language: str = "en",
        *,
        variety: Optional[str] = None,
    ) -> List[int]:
        lang = language.strip() if language else "auto"
        if lang in VARIETY_TO_LANG:
            variety = variety or lang
            lang = VARIETY_TO_LANG[lang]
        if lang == "auto":
            lang = detect_language(text)
            if variety is not None and VARIETY_TO_LANG.get(variety) != lang:
                variety = None
        lang = lang.lower()
        if lang not in self.lang_token_ids:
            lang = "en"
        if lang == "ar" and variety is None:
            variety = "ar-MSA"

        prefix = [self.lang_token_ids[lang]]
        if variety is not None and VARIETY_TO_LANG.get(variety) == lang:
            prefix.append(self.variety_token_ids[variety])

        if lang == "en":
            body = self._encode_en(text, variety)
        elif lang == "fr":
            body = self._encode_fr(text)
        elif lang == "ru":
            body = self._encode_ru(text)
        elif lang == "zh":
            body = self._encode_zh(text)
        elif lang == "ko":
            body = self._encode_ko(text)
        elif lang == "ja":
            body = self._encode_ja(text)
        elif lang == "yue":
            body = self._encode_yue(text)
        else:
            body = self._literal(normalize_text(text, lang))
        return prefix + body

    def split_chunks(
        self,
        text: str,
        language: str,
        *,
        variety: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> List[Tuple[str, List[int], bool]]:
        """Split text into sentence/clause chunks bounded by `max_tokens`.

        Returns list of `(chunk_text, token_ids, is_paragraph_end)`.
        """
        eff_max = (
            default_max_tokens_per_chunk(language)
            if max_tokens is None
            else int(max_tokens)
        )
        sent_re = re.compile(r"(?<=[.!?。！？؟।])\s+|\n+")
        clause_re = re.compile(r"(?<=[,;:，；：、—–])\s*")

        paragraphs = [p.strip() for p in text.splitlines() if p.strip()]
        if not paragraphs:
            return []

        result: List[Tuple[str, List[int], bool]] = []
        for p_idx, para in enumerate(paragraphs):
            raw_sents = [s.strip() for s in sent_re.split(para) if s.strip()]
            para_chunks: List[Tuple[str, List[int]]] = []
            cur_text = ""

            for sent in raw_sents:
                pieces = [sent]
                if len(self.encode(sent, language, variety=variety)) > eff_max:
                    pieces = [c.strip() for c in clause_re.split(sent) if c.strip()]

                for piece in pieces:
                    if not cur_text:
                        cur_text = piece
                        continue
                    sep = "" if _is_cjk_join(cur_text, piece) else " "
                    cand = cur_text + sep + piece
                    if len(self.encode(cand, language, variety=variety)) <= eff_max:
                        cur_text = cand
                    else:
                        para_chunks.append(
                            (cur_text, self.encode(cur_text, language, variety=variety))
                        )
                        cur_text = piece

            if cur_text:
                para_chunks.append(
                    (cur_text, self.encode(cur_text, language, variety=variety))
                )

            for c_idx, (ct, cids) in enumerate(para_chunks):
                is_para_end = (c_idx == len(para_chunks) - 1) and (
                    p_idx < len(paragraphs) - 1
                )
                result.append((ct, cids, is_para_end))
        return result


def _is_cjk_join(left: str, right: str) -> bool:
    if not left or not right:
        return False
    return _is_cjk_char(left[-1]) and _is_cjk_char(right[0])


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x3000 <= cp <= 0x30FF
        or 0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0xFF01 <= cp <= 0xFF60
    )
