from __future__ import annotations

from pathlib import Path
from scipy.signal import butter
from scipy.signal import sosfilt
from typing import Any
import csv
import math
import numpy as np
import re


SR = 16000

NONSPEECH_KINDS: tuple[str, ...] = (
    "digital_silence",
    "white",
    "pink",
    "brown_rumble",
    "hum",
    "fan",
    "clicks",
    "breath",
)

_KIND_PROBS = np.array([0.14, 0.10, 0.18, 0.08, 0.12, 0.12, 0.14, 0.12], dtype=np.float64)

_KIND_PROBS = _KIND_PROBS / _KIND_PROBS.sum()

_BP_BREATH = butter(2, [300.0, 2500.0], btype="bandpass", fs=SR, output="sos")

def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-20))

def _set_rms_dbfs(x: np.ndarray, dbfs: float) -> np.ndarray:
    cur = _rms(x)
    if cur <= 1e-12:
        return x
    return x * (10.0 ** (dbfs / 20.0) / cur)

def _colored_noise(rng: np.random.Generator, n: int, exponent: float) -> np.ndarray:
    if n <= 1:
        return np.zeros(max(0, n), dtype=np.float64)
    if exponent == 0.0:
        return rng.standard_normal(n)
    n_f = n // 2 + 1
    spec = rng.standard_normal(n_f) + 1j * rng.standard_normal(n_f)
    f = np.arange(n_f, dtype=np.float64)
    f[0] = 1.0
    spec = spec / np.power(f, exponent / 2.0)
    spec[0] = 0.0
    return np.fft.irfft(spec, n)

def _noise_bed(rng: np.random.Generator, n: int, level_dbfs: float) -> np.ndarray:
    exponent = float(rng.choice([0.0, 1.0, 1.0, 1.5]))
    bed = _colored_noise(rng, n, exponent)
    if rng.random() < 0.35:
        cutoff = float(rng.uniform(400.0, 2500.0))
        bed = sosfilt(butter(2, cutoff, btype="lowpass", fs=SR, output="sos"), bed)
    return _set_rms_dbfs(bed, level_dbfs)

def _click_train(rng: np.random.Generator, n: int, peak_dbfs: float) -> np.ndarray:
    out = np.zeros(n, dtype=np.float64)
    n_clicks = int(rng.integers(1, 9))
    keyboard = rng.random() < 0.4
    pos = int(rng.integers(0, max(1, n // 3)))
    peak = 10.0 ** (peak_dbfs / 20.0)
    for _ in range(n_clicks):
        if pos >= n:
            break
        dur = int(rng.uniform(0.002, 0.015) * SR)
        burst = rng.standard_normal(dur) * np.exp(-np.linspace(0.0, 6.0, dur))
        burst = burst / (np.max(np.abs(burst)) + 1e-12) * peak * float(rng.uniform(0.5, 1.0))
        end = min(n, pos + dur)
        out[pos:end] += burst[: end - pos]
        if not keyboard and rng.random() < 0.6:
            pos2 = pos + int(rng.uniform(0.06, 0.12) * SR)
            end2 = min(n, pos2 + dur)
            if pos2 < n:
                out[pos2:end2] += 0.7 * burst[: end2 - pos2]
        gap = rng.uniform(0.08, 0.25) if keyboard else rng.uniform(0.3, 1.5)
        pos += int(gap * SR)
    return out

def _breaths(rng: np.random.Generator, n: int, level_dbfs: float) -> np.ndarray:
    out = np.zeros(n, dtype=np.float64)
    for _ in range(int(rng.integers(1, 4))):
        dur = int(rng.uniform(0.25, 0.8) * SR)
        if dur >= n:
            dur = max(16, n // 2)
        start = int(rng.integers(0, max(1, n - dur)))
        burst = sosfilt(_BP_BREATH, rng.standard_normal(dur)) * np.hanning(dur)
        out[start : start + dur] += _set_rms_dbfs(burst, level_dbfs)
    return out

def _hum(rng: np.random.Generator, n: int, level_dbfs: float) -> np.ndarray:
    base_f = 60.0 if rng.random() < 0.15 else 50.0
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    for k, amp in ((1, 1.0), (2, 0.5), (3, 0.35), (4, 0.2), (5, 0.12)):
        sig += amp * np.sin(2.0 * math.pi * base_f * k * t + float(rng.uniform(0, 2 * math.pi)))
    sig += 0.05 * rng.standard_normal(n)
    return _set_rms_dbfs(sig, level_dbfs)

def _fan(rng: np.random.Generator, n: int, level_dbfs: float) -> np.ndarray:
    cutoff = float(rng.uniform(300.0, 1500.0))
    x = sosfilt(butter(2, cutoff, btype="lowpass", fs=SR, output="sos"), rng.standard_normal(n))
    t = np.arange(n, dtype=np.float64) / SR
    am = 1.0 + float(rng.uniform(0.0, 0.3)) * np.sin(2.0 * math.pi * float(rng.uniform(0.2, 2.0)) * t)
    return _set_rms_dbfs(x * am, level_dbfs)

def synth_nonspeech(
    rng: np.random.Generator,
    min_sec: float = 0.6,
    max_sec: float = 6.0,
    kind: str | None = None,
    return_kind: bool = False,
) -> np.ndarray | tuple[np.ndarray, str]:
    n = max(1600, int(rng.uniform(min_sec, max_sec) * SR))
    k = kind if kind is not None else str(rng.choice(NONSPEECH_KINDS, p=_KIND_PROBS))

    if k == "digital_silence":
        x = rng.standard_normal(n) * float(rng.uniform(1e-6, 3e-5))
        if rng.random() < 0.3:
            x[:] = 0.0
    elif k == "white":
        x = _set_rms_dbfs(rng.standard_normal(n), float(rng.uniform(-72.0, -40.0)))
    elif k == "pink":
        x = _set_rms_dbfs(_colored_noise(rng, n, 1.0), float(rng.uniform(-72.0, -38.0)))
    elif k == "brown_rumble":
        x = _set_rms_dbfs(_colored_noise(rng, n, 2.0), float(rng.uniform(-65.0, -38.0)))
    elif k == "hum":
        x = _hum(rng, n, float(rng.uniform(-65.0, -40.0)))
        x = x + _noise_bed(rng, n, float(rng.uniform(-80.0, -60.0)))
    elif k == "fan":
        x = _fan(rng, n, float(rng.uniform(-65.0, -40.0)))
    elif k == "clicks":
        x = _noise_bed(rng, n, float(rng.uniform(-82.0, -60.0)))
        x = x + _click_train(rng, n, float(rng.uniform(-35.0, -12.0)))
    elif k == "breath":
        x = _noise_bed(rng, n, float(rng.uniform(-82.0, -62.0)))
        x = x + _breaths(rng, n, float(rng.uniform(-55.0, -38.0)))
    else:
        raise ValueError(f"Unknown non-speech kind: {k}")

    if k != "digital_silence" and rng.random() < 0.35:
        extra = _click_train(rng, n, float(rng.uniform(-38.0, -18.0))) if rng.random() < 0.5 else _breaths(
            rng, n, float(rng.uniform(-58.0, -42.0))
        )
        x = x + extra
    if rng.random() < 0.2:
        x = x + float(rng.uniform(-0.003, 0.003))

    out = np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -0.99, 0.99).astype(np.float32)
    return (out, k) if return_kind else out

def pad_with_nonspeech(
    wav: np.ndarray,
    rng: np.random.Generator,
    max_samples: int = 28 * SR,
    lead_sec: tuple[float, float] = (0.15, 1.5),
    trail_sec: tuple[float, float] = (0.0, 0.8),
) -> np.ndarray:
    w = np.asarray(wav, dtype=np.float64).reshape(-1)
    avail = int(max_samples) - len(w)
    if avail < int(0.1 * SR) or len(w) < 1600:
        return np.asarray(wav, dtype=np.float32)

    lead = int(rng.uniform(*lead_sec) * SR)
    trail = int(rng.uniform(*trail_sec) * SR) if rng.random() < 0.5 else 0
    if lead + trail > avail:
        scale = avail / float(lead + trail)
        lead, trail = int(lead * scale), int(trail * scale)

    speech_db = 20.0 * math.log10(max(_rms(w), 1e-9))
    bed_db = min(-35.0, max(-85.0, speech_db - float(rng.uniform(20.0, 55.0))))
    total = lead + len(w) + trail
    out = np.zeros(total, dtype=np.float64)
    out[lead : lead + len(w)] = w
    if rng.random() < 0.2:
        bed = rng.standard_normal(total) * float(rng.uniform(1e-6, 2e-5))
    else:
        bed = _noise_bed(rng, total, bed_db)
    out += bed
    if lead > int(0.2 * SR) and rng.random() < 0.3:
        seg = _click_train(rng, lead, float(rng.uniform(-35.0, -15.0))) if rng.random() < 0.5 else _breaths(
            rng, lead, float(rng.uniform(-55.0, -40.0))
        )
        out[:lead] += seg
    return np.clip(out, -0.99, 0.99).astype(np.float32)

_FILLERS_ALWAYS = frozenset({"ا", "اہ", "اں", "آں", "اوں", "اُوں"})

_FILLERS_INITIAL = frozenset({"آ", "آہ"})

_FILLER_ELONGATED_RE = re.compile(r"^(?:ا{2,}|آ{2,}|ا+م{2,}|ہ?م{2,}|ہم{2,}|آ+ں+|ا+ں{2,})$")

_AA_VERB_NEXT = frozenset(
    {"جاؤ", "جائیں", "جائے", "جاتا", "جاتی", "جاتے", "گیا", "گئی", "گئے", "رہا", "رہی", "رہے",
     "کر", "سکتا", "سکتی", "سکتے", "سکو", "جا", "پہنچا", "پہنچے", "پڑا", "پڑی"}
)

_EDGE_PUNCT = ".…،,!?؟:;-–—\"'«»()۔؛"

_ONLY_PUNCT_RE = re.compile(r"^[\s" + re.escape(_EDGE_PUNCT) + r"]+$")

def _is_filler_token(core: str) -> bool:
    return core in _FILLERS_ALWAYS or bool(_FILLER_ELONGATED_RE.match(core))

def strip_fillers(text: str) -> str:
    toks = str(text or "").split()
    if not toks:
        return ""
    kept: list[str] = []
    for i, tok in enumerate(toks):
        core = tok.strip(_EDGE_PUNCT)
        if not core:
            if not kept:
                continue
            kept.append(tok)
            continue
        if _is_filler_token(core):
            continue
        if core in _FILLERS_INITIAL and not kept:
            nxt = toks[i + 1].strip(_EDGE_PUNCT) if i + 1 < len(toks) else ""
            if nxt and nxt not in _AA_VERB_NEXT and not nxt.startswith("بھر"):
                continue
        kept.append(tok)
    while kept and _ONLY_PUNCT_RE.match(kept[0]):
        kept.pop(0)
    return " ".join(kept).strip()

_VOCAL_SOUND_RE = re.compile(
    r"^(?:[اآ](?:و+ہ*)+|[اآ]?و+ئے|ہوئے|آہ+|آ+|ا+ہ|اے+|ارے+|اری|واہ+|ہا+|(?:ہا)+|ہائے+|ہاے|اف+|ہم+|ام+|اہم|"
    r"آں+|اں+|ہوں+ہ|ہوہو+|ہی+ہی+|(?:ہی)+|شش+|چچ+|ٹچ|اوئی+|اوے|"
    r"[اآ]چھو+|ہاچھو+|ہیچو+|ہچھو+|[اآ]شو+|اچھیو+|[اآہ]چ)$"
)

_REAL_REPEATABLE = frozenset({"ہاں", "نہیں", "جی", "اچھا", "ٹھیک", "بس", "چلو", "سنو", "رکو", "شکریہ", "ہیلو",
                              "ok", "okay", "yes", "no", "hello"})

def _is_monotone_repeat(toks: list[str]) -> bool:
    return len(toks) >= 4 and len(set(toks)) == 1 and len(toks[0]) <= 3 and toks[0].lower() not in _REAL_REPEATABLE

def is_vocal_sound_only(text: str) -> bool:
    toks = [t.strip(_EDGE_PUNCT) for t in str(text or "").split()]
    toks = [t for t in toks if t]
    return bool(toks) and (all(_VOCAL_SOUND_RE.match(t) for t in toks) or _is_monotone_repeat(toks))

_NON_URDU_SCRIPT_RE = re.compile(r"[ऀ-෿]")

def has_non_urdu_script(text: str) -> bool:
    return bool(_NON_URDU_SCRIPT_RE.search(str(text or "")))

def read_wav16(path: str | Path) -> np.ndarray:
    try:
        import soundfile as sf

        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    except ImportError:
        import wave

        with wave.open(str(path), "rb") as w:
            sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if sw != 2:
            raise ValueError(f"{path}: expected PCM16, got sample width {sw}")
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
    if int(sr) != SR:
        raise ValueError(f"{path}: expected {SR} Hz, got {sr} Hz")
    return np.asarray(x, dtype=np.float32)

def load_nonspeech_manifest(path: str | Path) -> list[str]:
    man = Path(path)
    out: list[str] = []
    with man.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            wp = Path(str(row.get("wav") or "").strip())
            if not str(wp):
                continue
            wp = wp if wp.is_absolute() else man.parent / wp
            if wp.is_file():
                out.append(str(wp))
    return out

class NonSpeechMixDataset:

    def __init__(
        self,
        base: Any,
        n_extra: int,
        seed: int = 0,
        min_sec: float = 0.6,
        max_sec: float = 6.0,
        real_paths: list[str] | None = None,
        real_share: float = 0.0,
        load_fn: Any = None,
    ) -> None:
        self.base = base
        self.n_extra = max(0, int(n_extra))
        self.min_sec = float(min_sec)
        self.max_sec = float(max_sec)
        self._rng = np.random.default_rng(int(seed))
        self.real_paths = list(real_paths or [])
        self.real_share = min(1.0, max(0.0, float(real_share))) if self.real_paths else 0.0
        self._load = load_fn or read_wav16
        self.n_real_served = 0
        self.n_real_failed = 0

    def __len__(self) -> int:
        return len(self.base) + self.n_extra

    def __getitem__(self, idx: int) -> tuple[np.ndarray, str]:
        if idx < len(self.base):
            return self.base[idx]
        if idx >= len(self):
            raise IndexError(idx)
        if self.real_share > 0.0 and self._rng.random() < self.real_share:
            clip = self._real_clip()
            if clip is not None:
                return clip, ""
        return synth_nonspeech(self._rng, self.min_sec, self.max_sec), ""

    def _real_clip(self) -> np.ndarray | None:
        for _ in range(3):
            path = self.real_paths[int(self._rng.integers(len(self.real_paths)))]
            try:
                x = np.asarray(self._load(path), dtype=np.float64).reshape(-1)
            except Exception:
                self.n_real_failed += 1
                continue
            if len(x) < int(0.3 * SR) or _rms(x) < 1e-6:
                continue
            max_n = int(self.max_sec * SR)
            if len(x) > max_n:
                start = int(self._rng.integers(0, len(x) - max_n + 1))
                x = x[start : start + max_n]
            x = _set_rms_dbfs(x - float(np.mean(x)), float(self._rng.uniform(-45.0, -14.0)))
            if self._rng.random() < 0.3:
                x = x + _noise_bed(self._rng, len(x), float(self._rng.uniform(-80.0, -55.0)))
            self.n_real_served += 1
            return np.clip(x, -0.99, 0.99).astype(np.float32)
        return None

def nonspeech_char_lengths(n: int, seed: int = 0) -> list[int]:
    rng = np.random.default_rng(int(seed))
    return [int(x) for x in rng.integers(5, 61, size=max(0, int(n)))]

def build_synthetic_nonspeech_eval(n: int, seed: int = 20261127) -> list[tuple[str, np.ndarray, str]]:
    rng = np.random.default_rng(int(seed))
    out: list[tuple[str, np.ndarray, str]] = []
    for i in range(int(n)):
        kind = NONSPEECH_KINDS[i % len(NONSPEECH_KINDS)]
        wav = synth_nonspeech(rng, 1.0, 6.0, kind=kind)
        out.append((f"synth_{kind}_{i:04d}", wav, kind))
    return out

def slice_real_nonspeech(wav: np.ndarray, rng: np.random.Generator, clip_sec: tuple[float, float] = (2.0, 6.0)) -> list[np.ndarray]:
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    clips: list[np.ndarray] = []
    pos = 0
    while pos + int(clip_sec[0] * SR) <= len(x):
        n = int(rng.uniform(*clip_sec) * SR)
        clips.append(x[pos : pos + n].copy())
        pos += n
    return clips
