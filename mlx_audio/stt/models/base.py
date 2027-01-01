import unicodedata
from dataclasses import dataclass
from typing import List, Optional

# Languages written without spaces between words.
_NO_SPACE_LANGUAGES = {"Chinese", "Cantonese", "Japanese"}


def _is_latin_letter(char: str) -> bool:
    return char.isalpha() and "LATIN" in unicodedata.name(char, "")


def join_chunk_texts(texts: List[str], languages: List[Optional[str]]) -> str:
    """Join chunks, preserving spaces between Latin words even in CJK speech."""
    out = ""
    prev_language = None
    for text, language in zip(texts, languages):
        text = text.strip()
        if not text:
            continue
        if out:
            cjk_boundary = (
                prev_language in _NO_SPACE_LANGUAGES or language in _NO_SPACE_LANGUAGES
            )
            if not cjk_boundary or (
                _is_latin_letter(out[-1]) and _is_latin_letter(text[0])
            ):
                out += " "
        out += text
        prev_language = language
    return out


@dataclass
class STTOutput:
    text: str
    segments: List[dict] = None
    language: str = None
    prompt_tokens: int = 0
    generation_tokens: int = 0
    total_tokens: int = 0
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    total_time: float = 0.0
    # word timestamps that could not be timed (cohere v2 alignment); None-safe for
    # every other model
    unaligned_words: list = None
    alignment_error: str = None
