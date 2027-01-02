"""Tests for the IndexTTS text normalizer character map.

The module is imported by file path so these tests do not pull in the heavy
``mlx_audio.tts.models.indextts`` package ``__init__`` (which imports model
weights / sentencepiece).
"""

import importlib.util
from pathlib import Path

import pytest

_NORMALIZE_PATH = (
    Path(__file__).resolve().parents[2] / "tts" / "models" / "indextts" / "normalize.py"
)
_spec = importlib.util.spec_from_file_location(
    "indextts_normalize_under_test", _NORMALIZE_PATH
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

CHAR_MAP = _mod.CHAR_MAP
normalize = _mod.normalize


def test_curly_double_quotes_are_mapped_to_apostrophe():
    # U+201C / U+201D must fold to a straight apostrophe like every other
    # quote/bracket variant in CHAR_MAP. They were previously absent because
    # the source line `""": "'", """: "'",` parsed as a triple-quoted string
    # literal, creating one bogus 7-char key and zero curly-quote entries.
    assert CHAR_MAP.get("“") == "'"
    assert CHAR_MAP.get("”") == "'"


def test_no_spurious_multichar_quote_key():
    # The accidental triple-quote produced a bogus key `: "'", ` (7 chars) that
    # could swallow unrelated text. The longest legitimate keys are the 3-char
    # dot/comma runs, so no key longer than that should exist.
    long_keys = {k for k in CHAR_MAP if len(k) > 3}
    assert long_keys == set()
    # And the specific bogus key must be gone.
    assert ': "\'", ' not in CHAR_MAP


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("She said “best” option", "She said 'best' option"),
        ("“quoted”", "'quoted'"),
    ],
)
def test_normalize_folds_curly_quotes(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It costs $2.50 today.", "It costs two dollars fifty cents today."),
        (
            "Pay $1,299.99 now.",
            "Pay one thousand two hundred ninety nine dollars ninety nine cents now.",
        ),
        ("It costs $0.99 each.", "It costs ninety nine cents each."),
        ("It costs $.25 each.", "It costs twenty five cents each."),
        ("Only $1 left.", "Only one dollar left."),
        ("It costs $5.", "It costs five dollars."),
        ("I have $5 10 apples.", "I have five dollars ten apples."),
    ],
)
def test_dollar_amounts_read_cents_separately(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Prices: $5,$10,$20.",
            "Prices, five dollars,ten dollars,twenty dollars.",
        ),
        ("Pay $5,then leave.", "Pay five dollars,then leave."),
        ("Pay $5, or $10.", "Pay five dollars, or ten dollars."),
        (
            "Prices: $1,000,$2,500.25.",
            "Prices, one thousand dollars,"
            "two thousand five hundred dollars twenty five cents.",
        ),
    ],
)
def test_dollar_amounts_preserve_following_commas(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Value 1000000000000000.", "Value one quadrillion."),
        (
            "Value 999999999999999999999.",
            "Value nine hundred ninety nine quintillion "
            "nine hundred ninety nine quadrillion "
            "nine hundred ninety nine trillion "
            "nine hundred ninety nine billion "
            "nine hundred ninety nine million "
            "nine hundred ninety nine thousand "
            "nine hundred ninety nine.",
        ),
        (
            "Value 1000000000000000000000.",
            "Value one zero zero zero zero zero zero zero zero zero zero "
            "zero zero zero zero zero zero zero zero zero zero zero.",
        ),
        (
            "I have 1000000000000000000000 coins and 7 apples.",
            "I have one zero zero zero zero zero zero zero zero zero zero "
            "zero zero zero zero zero zero zero zero zero zero zero coins "
            "and seven apples.",
        ),
    ],
)
def test_large_integers_are_read_without_stopping_normalization(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The rate is 3.5 percent.", "The rate is three point five percent."),
        ("It weighs 0.25 kg.", "It weighs zero point two five kg."),
        ("The probability is .25.", "The probability is zero point two five."),
        (".05 is small.", "zero point zero five is small."),
        ("Plot (1,2.5).", "Plot 'one,two point five'."),
        ("Plot (1,2,.5).", "Plot 'one,two,zero point five'."),
        ("Plot (1,2000.5).", "Plot 'one,two thousand point five'."),
        ("He scored 98.6, then left.", "He scored ninety eight point six, then left."),
        ("Version 2.0.", "Version two point zero."),
        (
            "About 1,234.5 units",
            "About one thousand two hundred thirty four point five units",
        ),
        ("About 1,000,000.5 units", "About one million point five units"),
        ("I have 3. Then 4.", "I have three. Then four."),
    ],
)
def test_decimal_numbers_are_read_with_point(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Version 1.2.3.", "Version one.two.three."),
        ("IP 10.0.0.1.", "IP ten.zero.zero.one."),
        ("Date 12.05.2024.", "Date twelve.five.two thousand twenty four."),
    ],
)
def test_dotted_runs_keep_their_integer_readings(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It costs $1.5 billion.", "It costs one point five billion dollars."),
        ("A $1.25 million grant", "A one point two five million dollars grant"),
        ("Only $1.05 billion", "Only one point zero five billion dollars"),
        ("They raised $2 million.", "They raised two million dollars."),
        ("About $.5 million", "About zero point five million dollars"),
        ("$1,500 thousand", "one thousand five hundred thousand dollars"),
        ("A $2.5M budget", "A two point five million dollars budget"),
        ("Sales hit $4bn.", "Sales hit four billion dollars."),
        ("Save $5K now", "Save five thousand dollars now"),
        ("a $3 million-dollar home", "a three million-dollar home"),
        ("$2 million dollars", "two million dollars"),
        ("Pay $5 more.", "Pay five dollars more."),
    ],
)
def test_scaled_dollar_amounts_keep_the_scale(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("今天有25个人报名", "今天有二十五个人报名"),
        ("每人交了3.5元。", "每人交了三点五元."),
        ("一共1,234,567人", "一共一百二十三万四千五百六十七人"),
        ("共10万人", "共十万人"),
        ("库存100010件", "库存十万零一十件"),
        ("库存20050件", "库存两万零五十件"),
        ("市值200002000元", "市值两亿零两千元"),
        ("人口1400000000", "人口十四亿"),
        ("气温-5℃", "气温负五摄氏度"),
        ("零下5°C", "零下五摄氏度"),
        ("北纬39.9°", "北纬三十九点九度"),
        ("代号007", "代号零零七"),
        ("身份证号110101199003077777", "身份证号幺幺零幺零幺幺九九零零三零七七七七七"),
        ("验证码是482913", "验证码是四八二九幺三"),
        ("显卡是RTX4090", "显卡是RTX四零九零"),
        ("发到foo123@163.com", "发到foo一二三@一六三.com"),
        ("１２个苹果", "十二个苹果"),
        ("选项1,2,3", "选项一,二,三"),
        ("2024", "两千零二十四"),
    ],
)
def test_chinese_text_reads_numbers(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2个人等了2小时", "两个人等了两小时"),
        ("2-3个人", "两到三个人"),
        ("第2个", "第二个"),
        ("12个", "十二个"),
        ("2月2日", "二月二日"),
        ("2年级上了2年", "二年级上了两年"),
        ("2次方算了2次", "二次方算了两次"),
    ],
)
def test_chinese_two_before_a_measure_word(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2027年1月2日", "二零二七年一月二日"),
        ("2024-05-02发布", "二零二四年五月二日发布"),
        ("2024年05月02日", "二零二四年五月二日"),
        ("2024/1/2-2024/1/5", "二零二四年一月二日到二零二四年一月五日"),
        ("2024-2025年", "二零二四到二零二五年"),
        ("5000年文明", "五千年文明"),
        ("90后和00后", "九零后和零零后"),
        ("下午2:00见", "下午两点见"),
        ("时间：8：05", "时间,八点零五分"),
        ("9:00-18:30", "九点到十八点三十分"),
        ("用时1:30:25", "用时一点三十分二十五秒"),
    ],
)
def test_chinese_dates_and_times(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("上涨了12%", "上涨了百分之十二"),
        ("打折10-20%", "打折百分之十到百分之二十"),
        ("-5%~-3%", "负百分之五到负百分之三"),
        ("一共$5", "一共五美元"),
        ("价格¥1,299.00", "价格一千二百九十九元"),
        ("融资$1.5亿", "融资一点五亿美元"),
        ("门票¥100-200元", "门票一百到二百元"),
        ("3/4的人", "四分之三的人"),
        ("比分3:2", "比分三比二"),
        ("比分21:15", "比分二十一比十五"),
        ("比分2-3", "比分二比三"),
        ("以3-2获胜", "以三比二获胜"),
        ("16:9的屏幕", "十六比九的屏幕"),
    ],
)
def test_chinese_percentages_money_and_ratios(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("电话13800138000", "电话幺三八零零幺三八零零零"),
        ("电话+86 138-0013-8000", "电话八六幺三八零零幺三八零零零"),
        ("电话010-62345678", "电话零幺零六二三四五六七八"),
        ("客服400-820-8820", "客服四零零八二零八八二零"),
        ("地址192.168.1.1", "地址一百九十二点一百六十八点一点一"),
        ("版本2.0.1", "版本二点零点一"),
    ],
)
def test_chinese_phone_numbers_and_dotted_runs(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("气温-3~5℃", "气温负三到五摄氏度"),
        ("气温-5到-3℃", "气温负五到负三摄氏度"),
        ("3—5岁", "三到五岁"),
        ("2020年——2024年", "二零二零年到二零二四年"),
        ("他走了——25岁", "他走了--二十五岁"),
        ("3月-5月", "三月到五月"),
        ("10-5=5", "十-五=五"),
        ("1万-2万元", "一万到两万元"),
        ("3天-5天", "三天到五天"),
        ("战绩3-5-2", "战绩三-五-二"),
        ("东风-41和GPT-4", "东风-四十一和GPT-四"),
        ("北京-2024年", "北京-二零二四年"),
    ],
)
def test_chinese_hyphens_next_to_numbers(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("读作ni3 hao3，共2个字", "读作ni3 hao3,共两个字"),
        ("晕XUAN4，第12课", "晕XVAN4,第十二课"),
        ("V12发动机", "V十二发动机"),
        ("The A10 chip has 25 cores", "The A10 chip has twenty five cores"),
        ("The A4 paper has 25 lines", "The A4 paper has 25 lines"),
    ],
)
def test_pinyin_tones_are_not_read_as_numbers(text, expected):
    assert normalize(text) == expected
