import re
from typing import Dict, List, Tuple

CHAR_MAP = {
    "：": ",",
    "；": ",",
    ";": ",",
    "，": ",",
    "。": ".",
    "！": "!",
    "？": "?",
    "\n": " ",
    "·": "-",
    "、": ",",
    "...": "…",
    ",,,": "…",
    "，，，": "…",
    "……": "…",
    "“": "'",
    "”": "'",
    '"': "'",
    "'": "'",
    "（": "'",
    "）": "'",
    "(": "'",
    ")": "'",
    "《": "'",
    "》": "'",
    "【": "'",
    "】": "'",
    "[": "'",
    "]": "'",
    "—": "-",
    "～": "-",
    "~": "-",
    "「": "'",
    "」": "'",
    ":": ",",
}

ZH_CHAR_MAP = {"$": ".", **CHAR_MAP}

PINYIN_PATTERN = r"(?<![a-z])((?:[bpmfdtnlgkhjqxzcsryw]|[zcs]h)?(?:[aeiouüv]|[ae]i|u[aio]|ao|ou|i[aue]|[uüv]e|[uvü]ang?|uai|[aeiuv]n|[aeio]ng|ia[no]|i[ao]ng)|ng|er)([1-5])(?!\.?\d)"
NAME_PATTERN = r"[\u4e00-\u9fff]+(?:[-·—][\u4e00-\u9fff]+){1,2}"
CONTRACTION_PATTERN = r"(what|where|who|which|how|t?here|it|s?he|that|this)'s"
EMAIL_PATTERN = r"^[a-zA-Z0-9]+@[a-zA-Z0-9]+\.[a-zA-Z]+$"
# A comma belongs to a number only in a complete thousands group.
ENGLISH_INTEGER_PATTERN = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?!\d)"
SCALE_SUFFIXES = {"k": "thousand", "m": "million", "b": "billion", "bn": "billion"}

ZH_DIGITS = "零一二三四五六七八九"
ZH_UNITS = ((10**8, "亿"), (10**4, "万"), (1000, "千"), (100, "百"), (10, "十"))
ZH_CURRENCIES = {
    "US$": "美元",
    "HK$": "港元",
    "$": "美元",
    "€": "欧元",
    "£": "英镑",
    "¥": "元",
    "￥": "元",
}
ZH_WIDTH_MAP = str.maketrans("０１２３４５６７８９％～–−—", "0123456789%~---")
ZH_NUMBER_PATTERN = rf"{ENGLISH_INTEGER_PATTERN}(?:\.\d+)?"
ZH_YEAR_PATTERN = r"(?:1[1-9]|20)\d{2}"
# 2 is read 两 before these, and 二 in ordinals, dates and labels (第2次, 2月, 2号).
ZH_MEASURE_PATTERN = (
    r"(?:[个只位名条件张本天周岁倍米人家台辆点块份种杯瓶盒包双套遍秒吨克斤元百千万亿]"
    r"|次(?![方元])|年(?!级)|小时|分钟|公里|公斤|美元|欧元|港元|英镑)"
)


def is_email(text: str) -> bool:
    return bool(re.match(EMAIL_PATTERN, text))


def has_chinese(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def has_alpha(text: str) -> bool:
    return bool(re.search(r"[a-zA-Z]", text))


def has_pinyin(text: str) -> bool:
    return bool(re.search(PINYIN_PATTERN, text, re.IGNORECASE))


def use_chinese(text: str) -> bool:
    return (
        has_chinese(text) or not has_alpha(text) or is_email(text) or has_pinyin(text)
    )


def replace_chars(text: str, char_map: Dict[str, str]) -> str:
    pattern = re.compile("|".join(re.escape(p) for p in char_map.keys()))
    return pattern.sub(lambda x: char_map[x.group()], text)


def extract_all_digits(text):
    return "".join(filter(str.isdigit, text))


def expand_contractions(text: str) -> str:
    return re.sub(CONTRACTION_PATTERN, r"\1 is", text, flags=re.IGNORECASE)


def correct_pinyin(pinyin: str) -> str:
    if pinyin[0] not in "jqxJQX":
        return pinyin
    return re.sub(
        r"([jqx])[uü](n|e|an)*(\d)", r"\g<1>v\g<2>\g<3>", pinyin, flags=re.IGNORECASE
    ).upper()


def extract_patterns(text: str, pattern: str) -> List[str]:
    matches = re.findall(re.compile(pattern, re.IGNORECASE), text)
    return list(set("".join(m) for m in matches))


def create_placeholders(items: List[str], prefix: str) -> Dict[str, str]:
    return {item: f"<{prefix}_{chr(ord('a') + i)}>" for i, item in enumerate(items)}


def apply_placeholders(text: str, placeholders: Dict[str, str]) -> str:
    result = text
    for original, placeholder in placeholders.items():
        result = result.replace(original, placeholder)
    return result


def restore_placeholders(
    text: str, placeholders: Dict[str, str], transform_fn=None
) -> str:
    result = text
    for original, placeholder in placeholders.items():
        replacement = transform_fn(original) if transform_fn else original
        result = result.replace(placeholder, replacement)
    return result


def save_and_replace(
    text: str, pattern: str, prefix: str
) -> Tuple[str, Dict[str, str]]:
    items = extract_patterns(text, pattern)
    if not items:
        return text, {}
    placeholders = create_placeholders(items, prefix)
    return apply_placeholders(text, placeholders), placeholders


# number normalizers
def number_to_words(n: int):
    ones = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    teens = [
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ]
    tens = [
        "",
        "",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
    ]
    thousands = [
        "",
        "thousand",
        "million",
        "billion",
        "trillion",
        "quadrillion",
        "quintillion",
    ]

    def convert_hundreds(num):
        if num == 0:
            return ""
        elif num < 10:
            return ones[num]
        elif num < 20:
            return teens[num - 10]
        elif num < 100:
            return tens[num // 10] + (" " + ones[num % 10] if num % 10 else "")
        else:
            return (
                ones[num // 100]
                + " hundred"
                + (" " + convert_hundreds(num % 100) if num % 100 else "")
            )

    def convert_number(num: int):
        if num == 0:
            return "zero"
        if num >= 10**21:
            return " ".join("zero" if d == "0" else ones[int(d)] for d in str(num))

        groups = []
        group_idx = 0

        while num > 0:
            group = num % 1000
            if group != 0:
                group_words = convert_hundreds(group)
                if thousands[group_idx]:
                    group_words += " " + thousands[group_idx]
                groups.append(group_words)
            num //= 1000
            group_idx += 1

        return " ".join(reversed(groups))

    return convert_number(n)


def number_to_chinese(n: int) -> str:
    def convert(num):
        if num < 10:
            return ZH_DIGITS[num]
        base, unit = next(u for u in ZH_UNITS if num >= u[0])
        high, low = divmod(num, base)
        words = ("两" if high == 2 and base >= 1000 else convert(high)) + unit
        if low:
            words += ("零" if low < base // 10 else "") + convert(low)
        return words

    words = convert(n)
    return words[1:] if words.startswith("一十") else words


def spell_digits(text: str, one: str = "一") -> str:
    digits = (ZH_DIGITS[int(d)] for d in extract_all_digits(text))
    return "".join(digits).replace("一", one)


def read_chinese_numbers(text: str) -> str:
    """Spell the digits of Chinese text, which the tokenizer does not know."""
    number, year = ZH_NUMBER_PATTERN, ZH_YEAR_PATTERN

    def read_number(match):
        whole, _, fraction = match.group(0).partition(".")
        digits = extract_all_digits(whole)
        # 007 and very long runs are labels, not quantities.
        if len(digits) > 12 or (len(digits) > 1 and digits[0] == "0"):
            words = spell_digits(digits)
        else:
            words = number_to_chinese(int(digits))
        return f"{words}点{spell_digits(fraction)}" if fraction else words

    def read_range(match):
        low, unit, dash, high = match.groups()
        # 3-2 and 10-5=5 are a score and a subtraction.
        if dash == "-" and not unit and ":" not in low + high:
            if float(low.replace(",", "")) >= float(high.replace(",", "")):
                return match.group(0)
        return f"{low}{unit}到"

    def read_clock(match):
        hour, minute, second = (int(g) if g else 0 for g in match.groups())
        words = ("两" if hour == 2 else number_to_chinese(hour)) + "点"
        if minute or second:
            words += (
                ("零" if 0 < minute < 10 else "") + number_to_chinese(minute) + "分"
            )
        return words + (number_to_chinese(second) + "秒" if second else "")

    def read_currency(match):
        symbol, amount, scale = match.groups()
        return re.sub(r"\.0+(?!\d)", "", amount) + (scale or "") + ZH_CURRENCIES[symbol]

    def read_fraction(match):
        above, below = match.groups()
        return f"{below}分之{above}" if int(above) < int(below) else match.group(0)

    text = text.translate(ZH_WIDTH_MAP)
    text = re.sub(r"(?<=\d)：(?=[0-5]\d(?!\d))", ":", text)

    # Codes and phone numbers are spelled here. The rules up to read_number
    # rewrite what surrounds the other numbers and leave their digits to it.
    text = re.sub(
        r"[A-Za-z\d_.-]+@[A-Za-z\d.-]+|(?<=[A-Za-z])\d{4,}",
        lambda m: re.sub(r"\d", lambda d: ZH_DIGITS[int(d.group(0))], m.group(0)),
        text,
    )
    text = re.sub(
        r"((?:[编单卡账证尾]号|号码|验证码|密码|邮编|QQ)[是为:：\s]*)(\d{3,})(?![\d-])",
        lambda m: m.group(1) + spell_digits(m.group(2), one="幺"),
        text,
    )
    text = re.sub(
        r"(?<![\d.])(?:(?:\+?86[- ]?)?1[3-9]\d([- ]?)\d{4}\1\d{4}"
        r"|0\d{2,3}-\d{7,8}|[48]00-\d{3,4}-\d{3,4})(?![\d-])",
        lambda m: spell_digits(m.group(0), one="幺"),
        text,
    )
    text = re.sub(
        r"(?<![\d.])(\d{4})([-/.])(0?[1-9]|1[0-2])\2(0?[1-9]|[12]\d|3[01])(?!\2?\d)",
        r"\1年\3月\4日",
        text,
    )
    text = re.sub(r"(?<!\d)0(?=[1-9][月日点])", "", text)
    text = re.sub(
        rf"(?<![A-Za-z])(US\$|HK\$|[$€£¥￥])\s*((?:{number}[-~])?{number})"
        r"(?:\s*([百千]?[万亿]亿?))?(?:\s*(?:[美欧港]?元|英镑))?",
        read_currency,
        text,
    )

    text = re.sub(
        r"(比分\D{0,2}\d+(?=[-:])|比例\D{0,2}\d+(?=:))[-:](?=\d)"
        r"|(?<![\d:-])(\d{1,3})[-:](?=\d{1,3}\s*(?:的?比分|获胜|取胜|战胜|击败|领先|落后|战平))",
        lambda m: (m.group(1) or m.group(2)) + "比",
        text,
    )
    operand = rf"{ENGLISH_INTEGER_PATTERN}(?:[.:]\d+)?"
    text = re.sub(
        rf"(?<![\d.:])(?<!\d-)({operand})"
        rf"([百千万亿]{{0,2}}(?:{ZH_MEASURE_PATTERN}|°C|[%℃月日号点时分])?)"
        rf"(--?|~)(?=-?({operand})(?!-?\d))",
        read_range,
        text,
    )
    # A hyphen after a word joins it to the number (GPT-4, 东风-41).
    text = re.sub(
        r"(?:(?<![\w%℃°>)）-])|(?<=[为是到约达]))-(?=\d)"
        rf"|(?<=[\u4e00-\u9fff])-(?={number}(?:到-?{number})?\s*[%℃°度])",
        "负",
        text,
    )
    text = re.sub(rf"({number})(?=到负?{number}%)", r"\1%", text)
    text = re.sub(rf"({number})\s*%", r"百分之\1", text)

    text = re.sub(
        r"(?<!\d)(?<!\d:)([01]?\d|2[0-4]):([0-5]\d)(?::([0-5]\d))?(?![\d:])(?:分(?!钟))?",
        read_clock,
        text,
    )
    text = re.sub(r"(?<=\d):(?=\d)", "比", text)
    text = re.sub(r"(?<![\d/.])(\d{1,3})/(\d{1,5})(?!\.?\d|/)", read_fraction, text)
    text = re.sub(r"(?<=\d)\s*(?:℃|°C)", "摄氏度", text)
    text = re.sub(r"(?<=\d)°", "度", text)
    text = re.sub(
        rf"(?<![\d.])(?:{year}(?=到{year}年|\s*(?:年|届|财年|赛季))|[05-9]0(?=后))",
        lambda m: spell_digits(m.group(0)),
        text,
    )
    text = re.sub(
        rf"(?<![A-Za-z\d.第])(?<!第\d到)2(?=(?:到\d+)?\s*{ZH_MEASURE_PATTERN})",
        "两",
        text,
    )
    text = re.sub(
        r"\d+(?:\.\d+){2,}",
        lambda m: re.sub(r"\d+", read_number, m.group(0)).replace(".", "点"),
        text,
    )
    return re.sub(number, read_number, text)


# @lru_cache(maxsize=1)
# def get_normalizers():
#     """Lazy load normalizers"""
#     from wetext import Normalizer  # type: ignore

#     return (
#         Normalizer(remove_erhua=False, lang="zh", operator="tn"),
#         Normalizer(lang="en", operator="tn"),
#     )


def normalize_chinese(text: str) -> str:
    # zh_normalizer, _ = get_normalizers()

    text = expand_contractions(text.rstrip())
    # English with a pinyin lookalike ("the A4 paper") also gets here.
    is_english = has_pinyin(text) and not has_chinese(text)
    text, pinyin_map = save_and_replace(text, PINYIN_PATTERN, "pinyin")
    text, name_map = save_and_replace(text, NAME_PATTERN, "n")

    result = text if is_english else read_chinese_numbers(text)
    result = restore_placeholders(result, name_map)
    result = restore_placeholders(result, pinyin_map, correct_pinyin)
    result = replace_chars(result, ZH_CHAR_MAP)

    return result


def normalize_english(text: str) -> str:
    # _, en_normalizer = get_normalizers()

    text = expand_contractions(text)

    try:
        # Supply the missing zero in .25 and $.25 before reading either form.
        text = re.sub(r"(?<![\w.])\.(?=\d+\b(?!\.\d))", "0.", text)

        def read_decimal(whole, fraction):
            words = number_to_words(int(extract_all_digits(whole)))
            if fraction:
                digits = " ".join(number_to_words(int(d)) for d in fraction)
                words += f" point {digits}"
            return words

        # "$1.5 billion" is 1.5 billion dollars, not $1.50 followed by "billion".
        def process_scaled_currency(match):
            whole, fraction, scale, suffix, unit = match.groups()
            scale = (scale or SCALE_SUFFIXES[suffix.lower()]).lower()
            amount = f"{read_decimal(whole, fraction)} {scale}"
            # Keep a unit the text already spells ("a $3 million-dollar home").
            return f"{amount}{unit.lower()}" if unit else f"{amount} dollars"

        text = re.sub(
            rf"\$\s*({ENGLISH_INTEGER_PATTERN})(?:\.(\d+))?"
            r"(?:(?:\s+|-)(thousand|million|billion|trillion)\b|(k|m|bn?)\b)"
            r"((?:\s+|-)dollars?\b)?",
            process_scaled_currency,
            text,
            flags=re.IGNORECASE,
        )

        # currently dollar only
        def process_currency(match):
            dollars = int(extract_all_digits(match.group(1)))
            cents = int(match.group(2)[:2].ljust(2, "0")) if match.group(2) else 0
            words = []
            if dollars or not cents:
                words.append(
                    f"{number_to_words(dollars)} dollar{'s' if dollars != 1 else ''}"
                )
            if cents:
                words.append(
                    f"{number_to_words(cents)} cent{'s' if cents != 1 else ''}"
                )
            return " ".join(words)

        # The cents follow a decimal point; a period with no digits after it
        # ends the sentence.
        text = re.sub(
            rf"\$\s*({ENGLISH_INTEGER_PATTERN})(?:\.(\d+))?", process_currency, text
        )

        def process_decimal(match):
            return read_decimal(match.group(1), match.group(2))

        # A single decimal point only: dotted runs such as versions, IP
        # addresses and dates keep their existing reading.
        text = re.sub(
            rf"(?<!\d\.)\b({ENGLISH_INTEGER_PATTERN})\.(\d+)\b(?!\.\d)",
            process_decimal,
            text,
        )

        def process_digits(match):
            parts = match.group(0).split()
            if all(len(part) == 1 and part.isdigit() for part in parts):
                return " ".join(number_to_words(int(digit)) for digit in parts)
            return number_to_words(int(extract_all_digits(match.group(0))))

        text = re.sub(r"\b\d(\s+\d)+\b", process_digits, text)

        def process_number(match):
            digits = extract_all_digits(match.group(0))
            if digits:
                return number_to_words(int(digits))
            return match.group(0)

        text = re.sub(rf"\b{ENGLISH_INTEGER_PATTERN}\b", process_number, text)

        result = re.sub(r"\s+", " ", text).strip()
    except Exception:
        result = text

    return replace_chars(result, CHAR_MAP)


def normalize(text: str) -> str:
    normalize_fn = normalize_chinese if use_chinese(text) else normalize_english
    return normalize_fn(text)


def tokenize_by_CJK_char(line: str, do_upper_case=True) -> str:
    """
    Tokenize a line of text with CJK char.

    Note: All return charaters will be upper case.

    Example:
      input = "你好世界是 hello world 的中文"
      output = "你 好 世 界 是 HELLO WORLD 的 中 文"

    Args:
      line:
        The input text.

    Return:
      A new string tokenize by CJK char.
    """
    # The CJK ranges is from https://github.com/alvations/nltk/blob/79eed6ddea0d0a2c212c1060b477fc268fec4d4b/nltk/tokenize/util.py
    CJK_RANGE_PATTERN = r"([\u1100-\u11ff\u2e80-\ua4cf\ua840-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F\uFF65-\uFFDC\U00020000-\U0002FFFF])"
    chars = re.split(CJK_RANGE_PATTERN, line.strip())
    return " ".join(
        [w.strip().upper() if do_upper_case else w.strip() for w in chars if w.strip()]
    )
