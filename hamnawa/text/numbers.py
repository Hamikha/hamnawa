from __future__ import annotations

import re
from hamnawa.text.normalize import normalize_urdu_target


URDU_0_TO_99: tuple[str, ...] = (
    "صفر",
    "ایک",
    "دو",
    "تین",
    "چار",
    "پانچ",
    "چھ",
    "سات",
    "آٹھ",
    "نو",
    "دس",
    "گیارہ",
    "بارہ",
    "تیرہ",
    "چودہ",
    "پندرہ",
    "سولہ",
    "سترہ",
    "اٹھارہ",
    "انیس",
    "بیس",
    "اکیس",
    "بائیس",
    "تئیس",
    "چوبیس",
    "پچیس",
    "چھبیس",
    "ستائیس",
    "اٹھائیس",
    "انتیس",
    "تیس",
    "اکتیس",
    "بتیس",
    "تینتیس",
    "چونتیس",
    "پینتیس",
    "چھتیس",
    "سینتیس",
    "اڑتیس",
    "انتالیس",
    "چالیس",
    "اکتالیس",
    "بیالیس",
    "تینتالیس",
    "چوالیس",
    "پینتالیس",
    "چھیالیس",
    "سینتالیس",
    "اڑتالیس",
    "انچاس",
    "پچاس",
    "اکیاون",
    "باون",
    "ترپن",
    "چون",
    "پچپن",
    "چھپن",
    "ستاون",
    "اٹھاون",
    "انسٹھ",
    "ساٹھ",
    "اکسٹھ",
    "باسٹھ",
    "ترسٹھ",
    "چونسٹھ",
    "پینسٹھ",
    "چھیاسٹھ",
    "سڑسٹھ",
    "اڑسٹھ",
    "انہتر",
    "ستر",
    "اکہتر",
    "بہتر",
    "تہتر",
    "چوہتر",
    "پچہتر",
    "چھہتر",
    "ستتر",
    "اٹھہتر",
    "اناسی",
    "اسی",
    "اکیاسی",
    "بیاسی",
    "تراسی",
    "چوراسی",
    "پچاسی",
    "چھیاسی",
    "ستاسی",
    "اٹھاسی",
    "نواسی",
    "نوے",
    "اکیانوے",
    "بانوے",
    "ترانوے",
    "چورانوے",
    "پچانوے",
    "چھیانوے",
    "ستانوے",
    "اٹھانوے",
    "ننانوے",
)


_SOUTH_ASIAN_SCALES: tuple[tuple[int, str], ...] = (
    (10**11, "کھرب"),
    (10**9, "ارب"),
    (10**7, "کروڑ"),
    (10**5, "لاکھ"),
    (10**3, "ہزار"),
    (10**2, "سو"),
)


_DIGIT_UNIFY_TABLE = str.maketrans(
    {
        "\u06F0": "0",
        "\u06F1": "1",
        "\u06F2": "2",
        "\u06F3": "3",
        "\u06F4": "4",
        "\u06F5": "5",
        "\u06F6": "6",
        "\u06F7": "7",
        "\u06F8": "8",
        "\u06F9": "9",
        "\u0660": "0",
        "\u0661": "1",
        "\u0662": "2",
        "\u0663": "3",
        "\u0664": "4",
        "\u0665": "5",
        "\u0666": "6",
        "\u0667": "7",
        "\u0668": "8",
        "\u0669": "9",
        "\u066B": ".",
        "\u066C": ",",
        "\u2080": "0",
        "\u2081": "1",
        "\u2082": "2",
        "\u2083": "3",
        "\u2084": "4",
        "\u2085": "5",
        "\u2086": "6",
        "\u2087": "7",
        "\u2088": "8",
        "\u2089": "9",
    }
)


_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d)[,،](?=(?:\d{2,3}[,،])*\d{3}(?!\d))")


_PHONE_CODE_RE = re.compile(r"(?<!\d)(0\d{2,4})(?:[-–—](\d{2,8}))+(?![\d\-–—])")


_ISO_DATE_RE = re.compile(r"(?<![\d.\-])(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?![\d.\-])")


_DMY_DATE_RE = re.compile(r"(?<![\d.\-])(\d{1,2})[-/](\d{1,2})[-/](\d{4})(?![\d.\-])")


_PCT_RANGE_RE = re.compile(r"(?<![\d.\-])(\d+(?:\.\d+)?)\s*[-–—]\s*(\d+(?:\.\d+)?)\s*[%٪]")


_PCT_SUFFIX_RE = re.compile(r"(?<!\d)(-?\d+(?:\.\d+)?)\s*[%٪]")


_PCT_PREFIX_RTL_RE = re.compile(r"[%٪]\s*(-?\d+(?:\.\d+)?)(?!\d)")


_RANGE_RE = re.compile(r"(?<![\d.\-])(\d{1,7})\s*[-–—]\s*(\d{1,7})(?![\d.\-])")


_YEAR_RE = re.compile(r"(?<![\d,،\.\-])(1[1-9]\d{2})(?![\d]|[,،\.]\d)")


_DECIMAL_RE = re.compile(r"(?<!\d)(-?)(\d+)\.(\d+)(?!\d)")


_LEADING_ZERO_CODE_RE = re.compile(r"(?<![\d\-])(0\d+)(?![A-Za-z0-9])")


_INT_RE = re.compile(r"(?<![A-Za-z0-9])(-?)(\d+)(?![A-Za-z0-9])")


_DOLLAR_PRE_RE = re.compile(r"\$\s*(\d+(?:[,،]\d+)*(?:\.\d+)?)")


_DOLLAR_POST_RE = re.compile(r"(\d+(?:[,،]\d+)*(?:\.\d+)?)\s*\$")


_EURO_PRE_RE = re.compile(r"€\s*(\d+(?:[,،]\d+)*(?:\.\d+)?)")


_EURO_POST_RE = re.compile(r"(\d+(?:[,،]\d+)*(?:\.\d+)?)\s*€")


_POUND_PRE_RE = re.compile(r"£\s*(\d+(?:[,،]\d+)*(?:\.\d+)?)")


_POUND_POST_RE = re.compile(r"(\d+(?:[,،]\d+)*(?:\.\d+)?)\s*£")


_PKR_PRE_RE = re.compile(r"(?i)\b(?:rs\.?|pkr)\s*(\d+(?:[,،]\d+)*(?:\.\d+)?)")


_PKR_POST_RE = re.compile(r"(?i)(\d+(?:[,،]\d+)*(?:\.\d+)?)\s*(?:rs\.?|pkr)\b")


_UNIT_SUBS: tuple[tuple[re.Pattern[str], Any], ...] = (
    (re.compile(r"(?i)\bcovid-19\b"), " کووڈ 19 "),
    (re.compile(r"(?i)\bcovid\b"), " کووڈ "),
    (re.compile(r"(?i)\b5g\b"), " فائیو جی "),
    (re.compile(r"(?i)\b4g\b"), " فور جی "),
    (re.compile(r"(?i)\b4k\b"), " فور کے "),
    (re.compile(r"(?i)\bco2\b"), " سی او ٹو "),
    (re.compile(r"(?i)\bh2o\b"), " ایچ ٹو او "),
    (re.compile(r"(?i)\bwi-?fi\b"), " وائی فائی "),
    (re.compile(r"(?i)\bai\b"), " اے آئی "),
    (re.compile(r"(?i)\btv\b"), " ٹی وی "),
    (re.compile(r"(?i)\busb\b"), " یو ایس بی "),
    (re.compile(r"(?i)\bgps\b"), " جی پی ایس "),
    (re.compile(r"(?i)\bsms\b"), " ایس ایم ایس "),
    (re.compile(r"(?i)\bpdf\b"), " پی ڈی ایف "),
    (re.compile(r"(?i)\bcpu\b"), " سی پی یو "),
    (re.compile(r"(?i)\bgpu\b"), " جی پی یو "),
    (re.compile(r"(?i)(\d+(?:\.\d+)?)\s*kg\b"), r"\1 کلوگرام"),
    (re.compile(r"(?i)(\d+(?:\.\d+)?)\s*km\b"), r"\1 کلومیٹر"),
    (re.compile(r"(?i)(\d+(?:\.\d+)?)\s*gb\b"), r"\1 جی بی"),
    (re.compile(r"(?i)(\d+(?:\.\d+)?)\s*mb\b"), r"\1 ایم بی"),
    (
        re.compile(r"(?i)\b(\d{1,2}(?::\d{2})?)\s*(am|pm)\b"),
        lambda m: f"{'صبح' if m.group(2).lower() == 'am' else 'شام'} {m.group(1)}",
    ),
)


_MARKDOWN_STRIP_RE = re.compile(r"[*#`_~•]")


_BULLET_LINE_RE = re.compile(r"(?m)^\s*[-*•]\s+")


_ORDINAL_SUFFIX_RE = re.compile(r"^(?:ویں|واں|وے)(?![\u0600-\u06FF])")


_WHITESPACE_RE = re.compile(r"\s+")


_UNARY_PREV_CHARS = frozenset(
    (" ", "\t", "\n", "\r", "(", "[", "{", "،", ",", ":", "؛", "=", "<", ">", "%", "٪")
)


def unify_digits(text: str) -> str:
    return text.translate(_DIGIT_UNIFY_TABLE)


def digits_to_urdu(digit_str: str) -> str:
    clean = unify_digits(digit_str)
    return " ".join(URDU_0_TO_99[int(ch)] for ch in clean if ch.isdigit())


def int_to_urdu(n: int) -> str:
    if n < 0:
        return f"منفی {int_to_urdu(-n)}"
    if n < 100:
        return URDU_0_TO_99[n]
    if n >= 10**13:
        return digits_to_urdu(str(n))

    parts: list[str] = []
    rem = n
    for scale_val, scale_word in _SOUTH_ASIAN_SCALES:
        if rem >= scale_val:
            quot = rem // scale_val
            rem = rem % scale_val
            parts.append(f"{int_to_urdu(quot)} {scale_word}")
    if rem > 0:
        parts.append(URDU_0_TO_99[rem])
    return " ".join(parts)


def year_or_int_to_urdu(num_str: str) -> str:
    s = unify_digits(num_str).strip()
    if s.startswith("0") and len(s) > 1:
        return digits_to_urdu(s)
    if len(s) == 4 and s.isdigit():
        n = int(s)
        if 1100 <= n <= 1999:
            century = n // 100
            rem = n % 100
            if rem == 0:
                return f"{URDU_0_TO_99[century]} سو"
            return f"{URDU_0_TO_99[century]} سو {URDU_0_TO_99[rem]}"
    return digits_to_urdu(s) if len(s) > 13 else int_to_urdu(int(s))


def _is_unary_minus(full_str: str, sign_idx: int) -> bool:
    if sign_idx <= 0:
        return True
    return full_str[sign_idx - 1] in _UNARY_PREV_CHARS


def _is_urdu_letter(ch: str) -> bool:
    return bool(ch) and ch.isalpha() and ("\u0600" <= ch <= "\u06FF" or "\u0750" <= ch <= "\u077F")


def _pad_urdu_neighbors(
    full_str: str,
    start: int,
    end: int,
    spoken: str,
    allow_ordinal: bool = True,
) -> str:
    left_pad = " " if (start > 0 and _is_urdu_letter(full_str[start - 1])) else ""
    right_pad = ""
    if end < len(full_str) and _is_urdu_letter(full_str[end]):
        if not (allow_ordinal and _ORDINAL_SUFFIX_RE.match(full_str[end:])):
            right_pad = " "
    return f"{left_pad}{spoken}{right_pad}"


def _decimal_to_urdu(sign: str, int_part: str, frac_part: str, use_minus: bool = True) -> str:
    prefix = "منفی " if (sign == "-" and use_minus) else (" " if sign == "-" else "")
    whole = digits_to_urdu(int_part) if len(int_part) > 13 else int_to_urdu(int(int_part))
    frac = digits_to_urdu(frac_part)
    return f"{prefix}{whole} اعشاریہ {frac}".rstrip()


def _num_str_to_urdu(raw_num: str, allow_minus: bool = True) -> str:
    sign = "-" if raw_num.startswith("-") else ""
    unsigned = raw_num[1:] if sign else raw_num
    if "." in unsigned:
        whole_p, frac_p = unsigned.split(".", 1)
        return _decimal_to_urdu(sign, whole_p, frac_p, use_minus=allow_minus)
    prefix = "منفی " if (sign and allow_minus) else (" " if sign else "")
    val = (
        digits_to_urdu(unsigned)
        if (len(unsigned) > 13 or (unsigned.startswith("0") and len(unsigned) > 1))
        else int_to_urdu(int(unsigned))
    )
    return f"{prefix}{val}".rstrip()


def normalize_numbers_to_urdu(text: str) -> str:
    if not text:
        return ""

    s = unify_digits(text)

    s = _THOUSANDS_COMMA_RE.sub("", s)


    s = _PHONE_CODE_RE.sub(lambda m: f" {digits_to_urdu(m.group(0))} ", s)


    def _iso_date_repl(m: re.Match[str]) -> str:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if not (1 <= mo <= 12 and 1 <= d <= 31):
            return m.group(0)
        return f"{year_or_int_to_urdu(m.group(1))}، {int_to_urdu(mo)}، {int_to_urdu(d)}"

    def _dmy_date_repl(m: re.Match[str]) -> str:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if not (1 <= mo <= 12 and 1 <= d <= 31):
            return m.group(0)
        return f"{int_to_urdu(d)}، {int_to_urdu(mo)}، {year_or_int_to_urdu(m.group(3))}"

    s = _ISO_DATE_RE.sub(_iso_date_repl, s)
    s = _DMY_DATE_RE.sub(_dmy_date_repl, s)


    def _clock_repl(m: re.Match[str], full: str) -> str:
        h, mins = int(m.group(1)), int(m.group(2))
        if not ((0 <= h <= 23 and 0 <= mins <= 59) or (h == 24 and mins == 0)):
            return m.group(0)
        if mins == 0:
            return f"{int_to_urdu(h)} بجے"
        return f"{int_to_urdu(h)} بج کر {int_to_urdu(mins)} منٹ"

    s = re.sub(
        r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])(?:\s*بجے)?",
        lambda m: _clock_repl(m, s),
        s,
    )


    def _pct_range_repl(m: re.Match[str]) -> str:
        return f"{_num_str_to_urdu(m.group(1))} سے {_num_str_to_urdu(m.group(2))} فیصد"

    def _pct_repl(m: re.Match[str], full: str) -> str:
        raw = m.group(1)
        allow_minus = (not raw.startswith("-")) or _is_unary_minus(full, m.start(1))
        return _pad_urdu_neighbors(full, m.start(), m.end(), f"{_num_str_to_urdu(raw, allow_minus)} فیصد", allow_ordinal=False)

    s = _PCT_RANGE_RE.sub(_pct_range_repl, s)
    s = _PCT_SUFFIX_RE.sub(lambda m: _pct_repl(m, s), s)
    s = _PCT_PREFIX_RTL_RE.sub(lambda m: _pct_repl(m, s), s)


    s = re.sub(
        r"(?<=[\d\u0600-\u06FF])\s*[\-\u2212]\s*(?=\d+(?:\.\d+)?(?:\s*(?:=|[+\u2212×÷]|برابر)))",
        " منفی ",
        s,
    )
    s = re.sub(r"(?<=[\d\s])\u2212(?=[\d\s])", " منفی ", s)


    s = _RANGE_RE.sub(
        lambda m: _pad_urdu_neighbors(
            s,
            m.start(),
            m.end(),
            f"{year_or_int_to_urdu(m.group(1))} سے {year_or_int_to_urdu(m.group(2))}",
        ),
        s,
    )


    s = _YEAR_RE.sub(
        lambda m: _pad_urdu_neighbors(s, m.start(), m.end(), year_or_int_to_urdu(m.group(1))),
        s,
    )


    def _decimal_repl(m: re.Match[str], full: str) -> str:
        sign, a, b = m.group(1), m.group(2), m.group(3)
        use_minus = (sign == "-") and _is_unary_minus(full, m.start(1))
        spoken = _decimal_to_urdu(sign, a, b, use_minus=use_minus)
        return _pad_urdu_neighbors(full, m.start(), m.end(), spoken, allow_ordinal=False)

    s = _DECIMAL_RE.sub(lambda m: _decimal_repl(m, s), s)


    s = _LEADING_ZERO_CODE_RE.sub(
        lambda m: _pad_urdu_neighbors(s, m.start(), m.end(), digits_to_urdu(m.group(1)), allow_ordinal=False),
        s,
    )


    def _int_repl(m: re.Match[str], full: str) -> str:
        sign, d = m.group(1), m.group(2)
        if sign == "-" and _is_unary_minus(full, m.start(1)):
            prefix = "منفی "
        elif sign == "-":
            prefix = " "
        else:
            prefix = ""
        if len(d) > 13 or (d.startswith("0") and len(d) > 1):
            val = digits_to_urdu(d)
        else:
            val = int_to_urdu(int(d))
        return _pad_urdu_neighbors(full, m.start(), m.end(), f"{prefix}{val}")

    s = _INT_RE.sub(lambda m: _int_repl(m, s), s)
    return _WHITESPACE_RE.sub(" ", s).strip()


def prepare_urdu_for_tts(text: str) -> str:
    if not text:
        return ""
    s = unify_digits(text)
    s = _THOUSANDS_COMMA_RE.sub("", s)
    s = _BULLET_LINE_RE.sub("", s)
    s = _MARKDOWN_STRIP_RE.sub(" ", s)

    s = _DOLLAR_PRE_RE.sub(r"\1 ڈالر", s)
    s = _DOLLAR_POST_RE.sub(r"\1 ڈالر", s)
    s = _EURO_PRE_RE.sub(r"\1 یورو", s)
    s = _EURO_POST_RE.sub(r"\1 یورو", s)
    s = _POUND_PRE_RE.sub(r"\1 پاؤنڈ", s)
    s = _POUND_POST_RE.sub(r"\1 پاؤنڈ", s)
    s = _PKR_PRE_RE.sub(r"\1 روپے", s)
    s = _PKR_POST_RE.sub(r"\1 روپے", s)

    for pat, repl in _UNIT_SUBS:
        s = pat.sub(repl, s)

    s = re.sub(r"(?<=[\d\u0600-\u06FF\s])\+(?=[\d\u0600-\u06FF\s])", " جمع ", s)
    s = s.replace("=", " برابر ")
    s = s.replace("×", " ضرب ").replace("÷", " تقسیم ")

    s = normalize_numbers_to_urdu(s)

    s = re.sub(r"\d+", lambda m: f" {digits_to_urdu(m.group(0))} ", s)
    s = normalize_urdu_target(s)
    return _WHITESPACE_RE.sub(" ", s).strip()
