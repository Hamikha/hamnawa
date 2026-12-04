from __future__ import annotations

import re
import unicodedata


_HARAKAAT_TATWEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")

_BIDI_ZERO_WIDTH_RE = re.compile(r"[\u200d\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")

_WORD_INITIAL_DO_CHASHMI_RE = re.compile(
    r"(?<![\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF])\u06BE"
)

_PUNCT_RE = re.compile(r"""[،۔؛؟!.,;:"'()\[\]{}\-/—–«»…“”‘’٪%؍٫٬ؔ]""")

_WHITESPACE_RE = re.compile(r"\s+")

_URDU_CHAR_TABLE = str.maketrans(
    {
        "\u064A": "\u06CC",
        "\u0649": "\u06CC",
        "\u0643": "\u06A9",
        "\u0647": "\u06C1",
        "\u0629": "\u06C1",
        "\u06C0": "\u06C1",
        "\u06C2": "\u06C1",
        "\u0623": "\u0627",
        "\u0625": "\u0627",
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
    }
)

_WER_WORD_SUBS = (
    (re.compile(r"(?<!\S)کیلی?ئے(?!\S)"), "کے لیے"),
    (re.compile(r"(?<!\S)کی?ئے(?!\S)"), "کیے"),
    (re.compile(r"(?<!\S)لی?ئے(?!\S)"), "لیے"),
    (re.compile(r"(?<!\S)دی?ئے(?!\S)"), "دیے"),
)

def _normalize_urdu_base(text: str) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    s = s.replace("\u06CC\u0654", "\u0626")
    s = s.replace("\u06D3", "\u0626\u06D2")
    s = _HARAKAAT_TATWEEL_RE.sub("", s)
    s = s.translate(_URDU_CHAR_TABLE)
    s = _BIDI_ZERO_WIDTH_RE.sub("", s)
    return _WHITESPACE_RE.sub(" ", s).strip()

def normalize_urdu_target(text: str) -> str:
    s = _normalize_urdu_base(text)
    if not s:
        return ""
    s = _WORD_INITIAL_DO_CHASHMI_RE.sub("\u06C1", s)
    return _WHITESPACE_RE.sub(" ", s).strip()

def normalize_urdu_for_wer(text: str) -> str:
    s = _normalize_urdu_base(text)
    if not s:
        return ""
    s = s.replace("\u200c", " ")
    s = re.sub(r"(?<=\d)[,،](?=\d)", "", s)
    s = _PUNCT_RE.sub(" ", s)
    for pat, repl in _WER_WORD_SUBS:
        s = pat.sub(repl, s)
    return _WHITESPACE_RE.sub(" ", s).strip()

def compute_urdu_metrics(refs: list[str], hyps: list[str]) -> dict[str, float | None]:
    import jiwer
    raw_pairs = [
        (r.strip(), h.strip() if isinstance(h, str) else "")
        for r, h in zip(refs, hyps)
        if isinstance(r, str) and r.strip()
    ]
    if not raw_pairs:
        return {
            "raw_wer_percent": None,
            "raw_cer_percent": None,
            "norm_wer_percent": None,
            "norm_cer_percent": None,
        }

    raw_r = [p[0] for p in raw_pairs]
    raw_h = [p[1] for p in raw_pairs]
    raw_wer = round(float(jiwer.wer(raw_r, raw_h)) * 100.0, 2)
    raw_cer = round(float(jiwer.cer(raw_r, raw_h)) * 100.0, 2)

    norm_pairs = [
        (normalize_urdu_for_wer(r), normalize_urdu_for_wer(h))
        for r, h in raw_pairs
    ]
    norm_pairs = [(r, h) for r, h in norm_pairs if r]
    if norm_pairs:
        norm_r = [p[0] for p in norm_pairs]
        norm_h = [p[1] for p in norm_pairs]
        norm_wer = round(float(jiwer.wer(norm_r, norm_h)) * 100.0, 2)
        norm_cer = round(float(jiwer.cer(norm_r, norm_h)) * 100.0, 2)
    else:
        norm_wer = None
        norm_cer = None

    return {
        "raw_wer_percent": raw_wer,
        "raw_cer_percent": raw_cer,
        "norm_wer_percent": norm_wer,
        "norm_cer_percent": norm_cer,
    }
