from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from hamnawa.text.numbers import URDU_0_TO_99, int_to_urdu, unify_digits


@dataclass(frozen=True)
class Calculation:
    action: str
    route: str
    text: str


_UNITS = {word: i for i, word in enumerate(URDU_0_TO_99)}
_UNITS.update({"تریسٹھ": 63, "تیسے": 30})


_SCALES = {"سو": 100, "ہزار": 1000, "لاکھ": 100000, "کروڑ": 10000000}


_WORD = "(?:" + "|".join(sorted(_UNITS | _SCALES, key=len, reverse=True)) + ")"


_N = rf"(?:[0-9]{{1,9}}|{_WORD}(?: {_WORD})*)"


_MONEY = r"(?: روپ(?:ے|یہ))?"


_ASK = r"(?: (?:تو |اب )?(?:کتن[ےای]|کیا|کتنا).*| (?:تو )?(?:کی رقم|جواب|وقت).*)?"


_OP = r"(?:جمع|ملائیں|جوڑیں|نکالیں|کم کریں|ضرب|زرب|تقسیم|خرچ ہو)"


_CLOCK = r"(?:بج کر|بچ کر|بجے|\d:\d)"


_UNIT_Q = r"(?:کلو|درجن|عدد|لیٹر)"


def _integer(words: str) -> int:
    if words.isascii() and words.isdigit():
        return int(words)
    tokens = words.split()

    for scale, multiplier in reversed(tuple(_SCALES.items())):
        if scale in tokens:
            split = tokens.index(scale)
            before, after = tokens[:split], tokens[split + 1:]
            if scale in after:
                raise ValueError("repeated scale")
            left = _integer(" ".join(before)) if before else 1
            right = _integer(" ".join(after)) if after else 0
            if not 0 < left < multiplier or right >= multiplier:
                raise ValueError("invalid compound number")
            return left * multiplier + right
    if len(tokens) == 1 and tokens[0] in _UNITS:
        return _UNITS[tokens[0]]
    raise ValueError("unrecognized operand")


def _clarify(clock: bool = False) -> Calculation:
    return Calculation("clarify", "clock_clarify" if clock else "operand_clarify",
                       "شروع کا وقت اور وقفہ دوبارہ بتا دیں؟" if clock else "دونوں عدد دوبارہ بتا دیں؟")


def _answer(value: Fraction | int, route: str, money: bool = False) -> Calculation:
    value = Fraction(value)
    if value.denominator == 1:
        label = int_to_urdu(value.numerator)
    else:
        label = f"{int_to_urdu(value.numerator)} بٹا {int_to_urdu(value.denominator)}"
    return Calculation("calc", route, f"کل {label} روپے ہیں۔" if money else f"جواب {label} ہے۔")


def _last_total(history: list[dict[str, str]] | None) -> int | None:
    if not history or history[-1].get("role") != "assistant":
        return None
    m = re.fullmatch(rf"کل ({_N}) روپے ہیں۔", history[-1].get("content", ""))
    return _integer(m[1]) if m else None


def calculation_for(heard: str, history: list[dict[str, str]] | None = None) -> Calculation | None:
    s = " ".join(unify_digits(heard).strip(" ۔؟?!").replace("،", " ").split())
    s = re.sub(r"^(?:اگر |اور اگر |اور )", "", s)
    if re.search(r"(?:نہیں|نہ کریں|فیصد|اعشاریہ|منفی|\d[.,]\d)", s):
        return None

    if re.search(r"[؟?].+|[-−]\s*\d|(?:بتائیں|بتاؤ|اور پھر|اور یہ بھی|اور کیوں|اور کیسے) .+", s):
        return None
    if len(re.findall(_OP, s)) > 1:
        return None
    try:
        if re.search(_CLOCK, s) and re.search(r"(?:بعد|جوڑیں|شامل|جمع)", s):
            clock = re.fullmatch(
                rf"(?:(\d{{1,2}}):(\d{{2}})|({_N}) (?:بج کر|بچ کر) ({_N}) منٹ|({_N}) بجے)"
                rf"(?: (?:میں|سے))? ({_N}) (منٹ|گھنٹے|گھنٹہ) (?:بعد|جوڑیں|جمع کریں|شامل کریں){_ASK}", s)
            if not clock:
                return _clarify(True)
            digital = clock[1] is not None
            hour = int(clock[1]) if digital else _integer(clock[3] or clock[5])
            minute = int(clock[2]) if digital else (_integer(clock[4]) if clock[4] else 0)
            if hour > 23 or minute >= 60 or (not digital and hour == 0):
                return _clarify(True)
            total = hour * 60 + minute + _integer(clock[6]) * (1 if clock[7] == "منٹ" else 60)
            h, m = divmod(total % 1440, 60)
            if 1 <= hour <= 12 and not (digital and clock[1].startswith("0")):
                h = h % 12 or 12
            when = f"{int_to_urdu(h)} بج کر {int_to_urdu(m)} منٹ" if m else f"{int_to_urdu(h)} بجے"
            return Calculation("calc", "clock", f"{when} ہوں گے۔")

        price = re.fullmatch(rf"({_N}) ({_UNIT_Q}) [\w ]+? ({_N}) روپے (?:کے |کا |کی )?(?:ہیں|ہے) (?:تو )?"
                             rf"({_N}|آدھا|آدھی) \2 کتنے (?:کے |کی )?ہوں گے", s)
        if price:
            quantity = Fraction(1, 2) if price[4] in ("آدھا", "آدھی") else _integer(price[4])
            base = _integer(price[1])
            if base == 0:
                return _clarify()
            return _answer(Fraction(_integer(price[3]), base) * quantity, "unit_price", True)

        prev = _last_total(history)
        if prev is not None:
            cut = re.fullmatch(rf"(?:دکاندار )?({_N}) روپے (?:کی )?رعایت (?:دے|دیں){_ASK}", s)
            change = re.fullmatch(rf"(?:میں )?({_N}) (?:روپے )?کا نوٹ (?:دوں|دیں){_ASK}", s)
            if cut or change:
                value = prev - _integer(cut[1]) if cut else _integer(change[1]) - prev
                if value < 0:
                    return _clarify()
                return _answer(value, "discount" if cut else "change", True)

        if not re.search(_OP, s):
            return None
        match = re.fullmatch(
            rf"({_N}){_MONEY} (میں سے|میں|اور|کو|سے) ({_N}){_MONEY}"
            rf"(?: (?:سے|پر))? ({_OP})(?: (?:کریں|دیں|جائیں))?{_ASK}", s)
        if not match:

            if re.match(rf"^{_N}{_MONEY} (?:میں سے|میں|اور|کو|سے) ", s) and re.search(r"کتن|جواب|باقی", s):
                return _clarify()
            return None
        a, connector, b, op = _integer(match[1]), match[2], _integer(match[3]), match[4]
        if op in ("زرب", "ضرب"):
            return _answer(a * b, "multiply")
        if op == "تقسیم":
            if b == 0:
                return Calculation("clarify", "zero_divisor", "صفر پر تقسیم نہیں ہو سکتی۔ دوسرا عدد بتائیں؟")
            return _answer(Fraction(a, b), "divide")
        subtract = op in ("نکالیں", "کم کریں", "خرچ ہو")
        if connector == "میں سے" and not subtract:
            return _clarify()
        return _answer(a - b if subtract else a + b, "subtract" if subtract else "add", "روپ" in s)
    except ValueError:
        return _clarify(bool(re.search(_CLOCK, s)))
