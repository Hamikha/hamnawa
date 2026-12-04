from __future__ import annotations

import re
import unicodedata
from typing import Any
from hamnawa.text.numbers import URDU_0_TO_99, prepare_urdu_for_tts
from hamnawa.text.normalize import normalize_urdu_target


VOICE_NORM_VERSION = "v1.3"


_THINK_BLOCK_RE = re.compile(
    r"(?is)(?:<(?:think|thought|\|thought\|)>.*?(?:</(?:think|thought|\|thought\|)>|$)|"
    r"<\|channel>thought.*?(?:<channel\|>|$))"
)


_COT_ANSWER_RE = re.compile(r"(?is)^.*?reasoning\s*:.*?answer\s*:\s*")


_COT_PREFIX_RE = re.compile(r"(?i)^\s*(?:reasoning|answer|response|reply)\s*:\s*")


_URL_RE = re.compile(r"(?i)(?:https?://|www\.)[A-Za-z0-9\-._~:/?#\[\]@!$&'*+,;=%]+(?<![.,;:!?)])")


_LATIN_LEXICON: dict[str, str] = {

    "html": "ایچ ٹی ایم ایل",
    "css": "سی ایس ایس",
    "sql": "ایس کیو ایل",
    "api": "اے پی آئی",
    "apis": "اے پی آئیز",
    "http": "ایچ ٹی ٹی پی",
    "https": "ایچ ٹی ٹی پی ایس",
    "url": "یو آر ایل",
    "urls": "یو آر ایل",
    "pdf": "پی ڈی ایف",
    "usb": "یو ایس بی",
    "gps": "جی پی ایس",
    "atm": "اے ٹی ایم",
    "sms": "ایس ایم ایس",
    "otp": "او ٹی پی",
    "cnic": "سی این آئی سی",
    "nic": "این آئی سی",
    "psl": "پی ایس ایل",
    "pcb": "پی سی بی",
    "pia": "پی آئی اے",
    "ptv": "پی ٹی وی",
    "ptcl": "پی ٹی سی ایل",
    "fbr": "ایف بی آر",
    "sbp": "ایس بی پی",
    "hec": "ایچ ای سی",
    "ppsc": "پی پی ایس سی",
    "fpsc": "ایف پی ایس سی",
    "ispr": "آئی ایس پی آر",
    "ai": "اے آئی",
    "ml": "ایم ایل",
    "llm": "ایل ایل ایم",
    "llms": "ایل ایل ایمز",
    "nlp": "این ایل پی",
    "asr": "اے ایس آر",
    "tts": "ٹی ٹی ایس",
    "cpu": "سی پی یو",
    "gpu": "جی پی یو",
    "ssd": "ایس ایس ڈی",
    "hdd": "ایچ ڈی ڈی",
    "led": "ایل ای ڈی",
    "lcd": "ایل سی ڈی",
    "tv": "ٹی وی",
    "usa": "یو ایس اے",
    "us": "یو ایس",
    "uk": "یو کے",
    "uae": "یو اے ای",
    "un": "یو این",
    "who": "ڈبلیو ایچ او",
    "imf": "آئی ایم ایف",
    "gdp": "جی ڈی پی",
    "it": "آئی ٹی",
    "cs": "سی ایس",
    "bs": "بی ایس",
    "ms": "ایم ایس",
    "phd": "پی ایچ ڈی",
    "mbbs": "ایم بی بی ایس",
    "cv": "سی وی",
    "hr": "ایچ آر",
    "ceo": "سی ای او",
    "cto": "سی ٹی او",
    "vip": "وی آئی پی",
    "ac": "اے سی",
    "dc": "ڈی سی",
    "am": "اے ایم",
    "pm": "پی ایم",
    "cctv": "سی سی ٹی وی",
    "vpn": "وی پی این",
    "dns": "ڈی این ایس",
    "ip": "آئی پی",
    "os": "او ایس",
    "ui": "یو آئی",
    "ux": "یو ایکس",
    "qa": "کیو اے",
    "pr": "پی آر",
    "ram": "ریم",
    "rom": "روم",
    "pin": "پن",
    "sim": "سم",
    "json": "جے سن",
    "bbq": "باربی کیو",

    "nasa": "ناسا",
    "nadra": "نادرا",
    "wapda": "واپڈا",
    "nato": "نیٹو",
    "unesco": "یونیسکو",
    "unicef": "یونیسیف",
    "saarc": "سارک",
    "covid": "کووڈ",

    "python": "پائتھن",
    "java": "جاوا",
    "javascript": "جاوا اسکرپٹ",
    "typescript": "ٹائپ اسکرپٹ",
    "react": "ری ایکٹ",
    "reactjs": "ری ایکٹ جے ایس",
    "nextjs": "نیکسٹ جے ایس",
    "nodejs": "نوڈ جے ایس",
    "node": "نوڈ",
    "php": "پی ایچ پی",
    "ruby": "روبی",
    "rust": "رسٹ",
    "kotlin": "کوٹلن",
    "swift": "سوئفٹ",
    "flutter": "فلٹر",
    "django": "جینگو",
    "fastapi": "فاسٹ اے پی آئی",
    "pytorch": "پائی ٹارچ",
    "tensorflow": "ٹینسر فلو",
    "linux": "لینکس",
    "windows": "ونڈوز",
    "android": "اینڈرائیڈ",
    "ios": "آئی او ایس",
    "apple": "ایپل",
    "google": "گوگل",
    "youtube": "یوٹیوب",
    "whatsapp": "واٹس ایپ",
    "facebook": "فیس بک",
    "instagram": "انسٹاگرام",
    "chatgpt": "چیٹ جی پی ٹی",
    "openai": "اوپن اے آئی",
    "gemini": "جیمینی",
    "claude": "کلاڈ",
    "github": "گٹ ہب",
    "git": "گٹ",
    "docker": "ڈوکر",
    "chrome": "کروم",
    "internet": "انٹرنیٹ",
    "website": "ویب سائٹ",
    "websites": "ویب سائٹس",
    "web": "ویب",
    "app": "ایپ",
    "apps": "ایپس",
    "software": "سافٹ ویئر",
    "hardware": "ہارڈ ویئر",
    "computer": "کمپیوٹر",
    "laptop": "لیپ ٹاپ",
    "mobile": "موبائل",
    "phone": "فون",
    "email": "ای میل",
    "password": "پاس ورڈ",
    "database": "ڈیٹا بیس",
    "server": "سرور",
    "cloud": "کلاؤڈ",
    "code": "کوڈ",
    "coding": "کوڈنگ",
    "programming": "پروگرامنگ",
    "developer": "ڈیولپر",
    "frontend": "فرنٹ اینڈ",
    "backend": "بیک اینڈ",
    "fullstack": "فل اسٹیک",
    "language": "لینگویج",
    "languages": "لینگویجز",
    "framework": "فریم ورک",
    "model": "ماڈل",
    "data": "ڈیٹا",
    "file": "فائل",
    "video": "ویڈیو",
    "videos": "ویڈیوز",
    "audio": "آڈیو",
    "voice": "وائس",
    "online": "آن لائن",
    "offline": "آف لائن",
    "update": "اپ ڈیٹ",
    "download": "ڈاؤن لوڈ",
    "upload": "اپ لوڈ",
    "account": "اکاؤنٹ",
    "message": "میسج",
    "card": "کارڈ",
    "bank": "بینک",
    "cricket": "کرکٹ",
    "match": "میچ",
    "vitamin": "وٹامن",
    "vitamins": "وٹامنز",
    "protein": "پروٹین",
    "doctor": "ڈاکٹر",
    "hospital": "ہسپتال",
    "school": "اسکول",
    "college": "کالج",
    "university": "یونیورسٹی",
    "fridge": "فریج",
    "pakistan": "پاکستان",
    "islamabad": "اسلام آباد",
    "karachi": "کراچی",
    "lahore": "لاہور",
    "peshawar": "پشاور",
    "quetta": "کوئٹہ",
    "rawalpindi": "راولپنڈی",
    "multan": "ملتان",
    "faisalabad": "فیصل آباد",
    "qalb": "قلب",
    "systems": "سسٹمز",
    "limited": "لمیٹڈ",
    "netsol": "نیٹ سول",
    "arbisoft": "آربی سافٹ",
    "devsinc": "دیو سنک",
    "10pearls": "ٹین پرلز",
    "ok": "اوکے",
    "okay": "اوکے",
    "yes": "یس",
    "no": "نو",
    "hello": "ہیلو",
    "please": "پلیز",
    "thanks": "تھینکس",
    "sorry": "سوری",
    "billion": "بلین",
    "million": "ملین",
    "percent": "فیصد",
    "c++": "سی پلس پلس",
    "c#": "سی شارپ",
    "wi-fi": "وائی فائی",
    "wifi": "وائی فائی",

    "slow": "سلو",
    "fast": "فاسٹ",
    "document": "ڈاکومنٹ",
    "documents": "ڈاکومنٹس",
    "solution": "سولیوشن",
    "safety": "سیفٹی",
    "tips": "ٹپس",
    "tip": "ٹپ",
    "size": "سائز",
    "scam": "اسکیم",
    "scams": "اسکیمز",
    "shopping": "شاپنگ",
    "online": "آن لائن",
    "offline": "آف لائن",
    "drive": "ڈرائیو",
    "backup": "بیک اپ",
    "time": "ٹائم",
    "battery": "بیٹری",
    "health": "ہیلتھ",
    "freelancing": "فری لانسنگ",
    "start": "اسٹارٹ",
    "skill": "اسکل",
    "skills": "اسکلز",
    "demand": "ڈیمانڈ",
    "strong": "اسٹرانگ",
    "best": "بیسٹ",
    "job": "جاب",
    "jobs": "جابز",
    "interview": "انٹرویو",
    "preparation": "پریپریشن",
    "safe": "سیف",
    "tool": "ٹول",
    "tools": "ٹولز",
    "study": "اسٹڈی",
    "use": "یوز",
    "maps": "میپس",
    "screen": "اسکرین",
    "router": "راؤٹر",
    "charger": "چارجر",
    "link": "لنک",
    "links": "لنکس",
    "heat": "ہیٹ",
    "beginner": "بگنر",
    "beginners": "بگنرز",
    "load": "لوڈ",
    "shedding": "شیڈنگ",
    "mode": "موڈ",
    "modes": "موڈز",
    "hamnawa": "ہمنوا",
    "guftaar": "گفتار",
    "khushgo": "خوش گو",
}


_LETTER_NAMES_UR: dict[str, str] = {
    "A": "اے",
    "B": "بی",
    "C": "سی",
    "D": "ڈی",
    "E": "ای",
    "F": "ایف",
    "G": "جی",
    "H": "ایچ",
    "I": "آئی",
    "J": "جے",
    "K": "کے",
    "L": "ایل",
    "M": "ایم",
    "N": "این",
    "O": "او",
    "P": "پی",
    "Q": "کیو",
    "R": "آر",
    "S": "ایس",
    "T": "ٹی",
    "U": "یو",
    "V": "وی",
    "W": "ڈبلیو",
    "X": "ایکس",
    "Y": "وائی",
    "Z": "زیڈ",
}


_LATIN_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])(?:[Cc]\+\+|[Cc]#|[Ww][Ii]-[Ff][Ii]|[A-Za-z][A-Za-z0-9']*)(?![A-Za-z0-9])")


_STRIP_BRACKETS_RE = re.compile(r"""[()\[\]{}"'«»“”‘’*#`_~•|]""")


_COLON_SEMI_RE = re.compile(r"[:;؛]+")


_ASCII_PERIOD_AFTER_URDU_RE = re.compile(r"(?<=[\u0600-\u06FF])\s*\.(?!\d)")


_MULTI_COMMA_RE = re.compile(r"(?:\s*،\s*){2,}")


_MULTI_STOP_RE = re.compile(r"(?:\s*۔\s*){2,}")


_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([،۔؟!])")


_WHITESPACE_RE = re.compile(r"\s+")


_PRE_TTS_ALNUM_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![A-Za-z0-9])[Cc]\+\+(?![A-Za-z0-9])"), " سی پلس پلس "),
    (re.compile(r"(?<![A-Za-z0-9])[Cc]#(?![A-Za-z0-9])"), " سی شارپ "),
    (re.compile(r"(?i)(?<![A-Za-z0-9])10pearls(?![A-Za-z0-9])"), " ٹین پرلز "),
    (re.compile(r"(?i)(?<![A-Za-z0-9])5g(?![A-Za-z0-9])"), " فائیو جی "),
    (re.compile(r"(?i)(?<![A-Za-z0-9])4g(?![A-Za-z0-9])"), " فور جی "),
    (re.compile(r"(?i)(?<![A-Za-z0-9])3g(?![A-Za-z0-9])"), " تھری جی "),
    (re.compile(r"(?i)(?<![A-Za-z0-9])2g(?![A-Za-z0-9])"), " ٹو جی "),
    (re.compile(r"(?i)(?<![A-Za-z0-9])mp3(?![A-Za-z0-9])"), " ایم پی تھری "),
    (re.compile(r"(?i)(?<![A-Za-z0-9])mp4(?![A-Za-z0-9])"), " ایم پی فور "),
    (re.compile(r"(?i)(?<![A-Za-z0-9])b2b(?![A-Za-z0-9])"), " بی ٹو بی "),
    (re.compile(r"(?i)(?<![A-Za-z0-9])b2c(?![A-Za-z0-9])"), " بی ٹو سی "),
    (re.compile(r"(?i)(?<![A-Za-z0-9])g20(?![A-Za-z0-9])"), " جی ٹوئنٹی "),
)


def _replace_latin_token(m: re.Match[str]) -> str:
    raw = m.group(0)
    low = raw.lower()
    if low in _LATIN_LEXICON:
        return _LATIN_LEXICON[low]

    if raw.isalpha() and raw.isupper() and 1 <= len(raw) <= 5:
        return " ".join(_LETTER_NAMES_UR[ch] for ch in raw if ch in _LETTER_NAMES_UR)
    return raw


def strip_cot_wrappers(text: str) -> str:
    s = str(text or "").strip()
    if not s:
        return ""
    if "<" in s:
        s = _THINK_BLOCK_RE.sub("", s).strip()
    if _COT_ANSWER_RE.match(s):
        s = _COT_ANSWER_RE.sub("", s, count=1).strip()
    else:
        s = _COT_PREFIX_RE.sub("", s).strip()
    return s


_DEV_NUMBERS = """
शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस
बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस
चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ
साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी
अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे
""".split()


_DEV_WORDS = dict(zip(_DEV_NUMBERS, URDU_0_TO_99, strict=True))
_DEV_WORDS.update({"सौ": "سو", "हज़ार": "ہزار", "हजार": "ہزار", "लाख": "لاکھ",
                   "करोड़": "کروڑ", "अरब": "ارب", "रुपये": "روپے", "रुपए": "روپے",
                   "पांच": "پانچ", "छः": "چھ", "पन्द्रह": "پندرہ", "सिफ़र": "صفر"})


_DEV_DIGITS = str.maketrans("०१२३४५६७८९।॥", "0123456789۔۔")


_DEV_CHARS = dict(zip(
    "अ आ इ ई उ ऊ ऋ ए ऐ ओ औ क ख ग घ ङ च छ ज झ ञ ट ठ ड ढ ण त थ द ध न प फ ब भ म य र ल व श ष स ह".split(),
    "ا آ اِ ای اُ او رِ اے اَے او اَو ک کھ گ گھ نگ چ چھ ج جھ نی ٹ ٹھ ڈ ڈھ ن ت تھ د دھ ن پ پھ ب بھ م ی ر ل و ش ش س ہ".split(),
    strict=True))
_DEV_CHARS.update(dict(zip("ािीुूृेैोौंँःॅॉ", "اِیُوِےےووںںہیو", strict=True)))
_DEV_CHARS.update({"्": "", "़": "", "क़": "ق", "ख़": "خ", "ग़": "غ", "ज़": "ز",
                   "ड़": "ڑ", "ढ़": "ڑھ", "फ़": "ف", "ळ": "ل", "ऽ": "ا"})


_DEV_SPAN = re.compile(r"[\u0900-\u097f\ua8e0-\ua8ff\U00011b00-\U00011b5f]+")


def _dev_to_urdu(match: re.Match[str]) -> str:
    word = unicodedata.normalize("NFD", match.group())
    if word in _DEV_WORDS:
        return _DEV_WORDS[word]
    result = []
    for char in re.findall(r".़?", word):
        if char not in _DEV_CHARS:
            return " غیر واضح "
        result.append(_DEV_CHARS[char])
    return "".join(result)


def normalize_urdu_for_voice(text: str) -> str:
    guarded = _DEV_SPAN.sub(_dev_to_urdu, str(text or "").translate(_DEV_DIGITS))
    guarded = re.sub(r"(?:\.{2,}|…+)", "۔", guarded)
    spoken = normalize_urdu_for_voice_v12(guarded)
    spoken = re.sub(r"([؟۔])(?:\s*۔)+", r"\1", spoken)
    return re.sub(r"([؟۔])(?=[^\s؟۔،!])", r"\1 ", spoken)


def normalize_urdu_for_voice_v12(text: str) -> str:
    s = strip_cot_wrappers(text)
    if not s:
        return ""


    s = _URL_RE.sub(" ", s)


    for pat, repl in _PRE_TTS_ALNUM_SUBS:
        s = pat.sub(repl, s)


    s = prepare_urdu_for_tts(s)


    s = _LATIN_TOKEN_RE.sub(_replace_latin_token, s)


    s = _STRIP_BRACKETS_RE.sub(" ", s)
    s = _COLON_SEMI_RE.sub("، ", s)
    s = s.replace(",", "، ").replace("?", "؟")
    s = _ASCII_PERIOD_AFTER_URDU_RE.sub("۔", s)
    s = _MULTI_COMMA_RE.sub("، ", s)
    s = _MULTI_STOP_RE.sub("۔ ", s)
    s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)


    s = normalize_urdu_target(s)
    return _WHITESPACE_RE.sub(" ", s).strip()


_STREAM_HOLD_TAIL_RE = re.compile(
    r"(?:"
    r"[\d\u06F0-\u06F9\u0660-\u0669\u2080-\u2089](?:[.,،:/\-\u2212]|\s+)?|"
    r"[%٪$€£+\-=\u2212×÷]\s*|"
    r"[A-Za-z0-9']+[.,:/\-+#]?|"
    r"(?i:\b(?:rs\.?|pkr|h[2₂]?|co[2₂]?|wi)\s*)"
    r")$"
)


_COT_MAYBE_RE = re.compile(r"(?i)^\s*(?:r(?:e(?:a(?:s(?:o(?:n(?:i(?:n(?:g)?)?)?)?)?)?)?)?|a(?:n(?:s(?:w(?:e(?:r)?)?)?)?)?)\s*:?$")


class VoiceStreamNormalizer:

    def __init__(self, max_hold_chars: int = 48) -> None:
        self.max_hold_chars = int(max_hold_chars)
        self._buf: str = ""
        self._emitted_any: bool = False
        self._in_cot_reasoning: bool = False
        self._in_think_tag: bool = False
        self._last_ended_stop: bool = False

    def reset(self) -> None:
        self._buf = ""
        self._emitted_any = False
        self._in_cot_reasoning = False
        self._in_think_tag = False
        self._last_ended_stop = False

    def _emit_normalized_span(self, raw_span: str) -> str:
        span = raw_span
        if self._emitted_any and re.match(r"^\s*\.(?!\d)", span):
            span = re.sub(r"^\s*\.(?!\d)", "۔", span, count=1)
        norm = normalize_urdu_for_voice(span)
        if self._last_ended_stop and norm.startswith("۔"):
            norm = norm.lstrip("۔").strip()
        if not norm:
            return ""
        prefix = " " if self._emitted_any and not norm.startswith(("،", "۔", "؟", "!")) else ""
        self._emitted_any = True
        self._last_ended_stop = norm.endswith(("۔", "؟"))
        return prefix + norm

    @staticmethod
    def _is_unsafe_prefix(prefix_cand: str) -> bool:
        if _STREAM_HOLD_TAIL_RE.search(prefix_cand):
            return True
        if re.search(
            r"(?:[\d\u06F0-\u06F9\u0660-\u0669]|(?i:\b(?:rs\.?|pkr|usd))|[+\-=\u2212×÷])$",
            prefix_cand.rstrip(),
        ):
            return True
        return False

    def push_text(self, delta: str) -> str:
        if not delta:
            return ""
        self._buf += delta.translate(_DEV_DIGITS)


        if self._in_think_tag or "<" in self._buf:
            if not self._in_think_tag and re.search(
                r"(?i)(?:<(?:think|thought|\|thought\|)>|<\|channel>thought)", self._buf
            ):
                self._in_think_tag = True
            if self._in_think_tag:
                m_end = re.search(r"(?i)(?:</(?:think|thought|\|thought\|)>|<channel\|>)", self._buf)
                if not m_end:
                    return ""
                self._buf = re.sub(
                    r"(?is)(?:<(?:think|thought|\|thought\|)>.*?</(?:think|thought|\|thought\|)>|<\|channel>thought.*?<channel\|>)",
                    "",
                    self._buf,
                )
                self._in_think_tag = bool(
                    re.search(r"(?i)(?:<(?:think|thought|\|thought\|)>|<\|channel>thought)", self._buf)
                )
                if self._in_think_tag:
                    return ""

            lt_idx = self._buf.rfind("<")
            if lt_idx >= 0:
                tail_low = self._buf[lt_idx:].lower()
                if any(
                    tag.startswith(tail_low)
                    for tag in ("<think>", "<thought>", "<|thought|>", "<|channel>thought")
                ):
                    return ""


        if not self._emitted_any:
            stripped = self._buf.lstrip()
            if self._in_cot_reasoning or re.match(r"(?i)^reasoning\s*:", stripped):
                self._in_cot_reasoning = True
                m_ans = re.search(r"(?is)answer\s*:\s*", self._buf)
                if not m_ans:
                    return ""
                self._buf = self._buf[m_ans.end() :]
                self._in_cot_reasoning = False
            elif _COT_MAYBE_RE.match(stripped) and len(stripped) < 16:
                return ""
            elif re.match(r"(?i)^(?:answer|response|reply)\s*:\s*", stripped):
                self._buf = re.sub(r"(?i)^\s*(?:answer|response|reply)\s*:\s*", "", self._buf, count=1)

        if not self._buf:
            return ""


        if re.search(r"(?i)(?:https?://\S*|www\.\S*)$", self._buf) and not self._buf[-1].isspace():
            pass


        last_ws = -1
        safe_ws = -1
        for i in range(len(self._buf) - 1, 0, -1):
            if self._buf[i].isspace():
                if last_ws < 0:
                    last_ws = i
                cand = self._buf[:i]
                if cand.strip() and not self._is_unsafe_prefix(cand):
                    safe_ws = i
                    break


        urdu_stop = max(self._buf.rfind("۔"), self._buf.rfind("؟"))
        if urdu_stop >= 0 and (urdu_stop + 1) > safe_ws:
            cand_stop = self._buf[: urdu_stop + 1]
            if cand_stop.strip() and not self._is_unsafe_prefix(cand_stop):
                self._buf = self._buf[urdu_stop + 1 :].lstrip()
                return self._emit_normalized_span(cand_stop)

        if safe_ws > 0:
            prefix_cand = self._buf[:safe_ws]
            self._buf = self._buf[safe_ws:].lstrip()
            return self._emit_normalized_span(prefix_cand)

        if last_ws > 0 and len(self._buf) >= self.max_hold_chars:
            prefix_cand = self._buf[:last_ws]
            self._buf = self._buf[last_ws + 1 :]
            return self._emit_normalized_span(prefix_cand)

        return ""

    def flush(self) -> str:
        rem = self._buf
        self._buf = ""
        self._in_think_tag = False
        if self._in_cot_reasoning:

            self._in_cot_reasoning = False
        if not rem.strip():
            return ""
        return self._emit_normalized_span(rem)
