from __future__ import annotations

import math
import re
from typing import Any
import numpy as np
import torch
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi
from hamnawa.text.normalize import normalize_urdu_for_wer


def _extract_waveforms_from_tts_output(raw_out: Any) -> list[np.ndarray]:
    if isinstance(raw_out, torch.Tensor):
        t = raw_out.detach().cpu().float()
        if t.ndim == 1:
            return [t.numpy()]
        if t.ndim == 2:
            return [t[i].numpy() for i in range(t.shape[0])]
        return [t[i].reshape(-1).numpy() for i in range(t.shape[0])]
    if isinstance(raw_out, (list, tuple)):
        waves: list[np.ndarray] = []
        for item in raw_out:
            if isinstance(item, torch.Tensor):
                waves.append(item.detach().cpu().float().reshape(-1).numpy())
            else:
                waves.append(np.asarray(item, dtype=np.float32).reshape(-1))
        return waves
    arr = np.asarray(raw_out, dtype=np.float32)
    return [arr.reshape(-1)]


def resample_to_24k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if len(arr) == 0:
        return arr
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    if int(orig_sr) != 24000:
        g = math.gcd(24000, int(orig_sr))
        arr = resample_poly(arr, 24000 // g, int(orig_sr) // g).astype(np.float32)
    return np.clip(arr, -1.0, 1.0).astype(np.float32)


_HP70_24K_SOS = butter(2, 70.0, btype="highpass", fs=24000, output="sos")


def clean_target_24k(audio_24k: np.ndarray) -> np.ndarray:
    wav = np.asarray(audio_24k, dtype=np.float64).reshape(-1)
    if len(wav) < 256:
        return audio_24k.astype(np.float32)
    wav = wav - float(np.mean(wav))
    y, _ = sosfilt(_HP70_24K_SOS, wav, zi=sosfilt_zi(_HP70_24K_SOS) * wav[0])
    peak = float(np.max(np.abs(y)))
    if peak > 0.96:
        y = y * (0.95 / peak)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def trim_silence_24k(
    audio_24k: np.ndarray,
    lead_ms: float = 40.0,
    trail_ms: float = 80.0,
) -> np.ndarray:
    wav = np.asarray(audio_24k, dtype=np.float32).reshape(-1)
    if len(wav) == 0:
        return wav
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-4:
        return np.zeros(0, dtype=np.float32)
    thresh = max(1e-3, 0.015 * peak)
    nz = np.flatnonzero(np.abs(wav) > thresh)
    if len(nz) == 0:
        return np.zeros(0, dtype=np.float32)
    lead_n = int(round((lead_ms / 1000.0) * 24000))
    trail_n = int(round((trail_ms / 1000.0) * 24000))
    s = max(0, int(nz[0]) - lead_n)
    e = min(len(wav), int(nz[-1]) + 1 + trail_n)
    out = wav[s:e]
    if peak > 0.96:
        out = out * (0.95 / peak)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


_HANGING_LEFT_WORDS = frozenset(
    {
        "اور", "یا", "کہ", "اگر", "لیکن", "مگر", "کیونکہ", "جبکہ", "تاکہ",
        "جو", "جس", "جن", "یہ", "وہ", "اس", "ان", "ایک", "کوئی", "کچھ",
        "بہت", "سب", "ہر", "کا", "کے", "کی", "کو", "میں", "پر", "سے", "نے", "تک",
    }
)


_POSTPOSITION_RIGHT_WORDS = frozenset(
    {
        "کا", "کے", "کی", "کو", "میں", "پر", "سے", "نے", "تک",
        "والا", "والی", "والے", "لیے", "لئے", "ساتھ", "بعد", "پہلے", "بغیر",
    }
)


def count_urdu_letters(text: str) -> int:
    return len(re.sub(r"\s+", "", normalize_urdu_for_wer(str(text or ""))))


def _edge_micro_fade(wav: np.ndarray, sr: int = 24000, fade_ms: float = 8.0) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32).reshape(-1).copy()
    n = min(len(arr) // 2, int(round((fade_ms / 1000.0) * sr)))
    if n > 1:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        arr[:n] *= ramp
        arr[-n:] *= ramp[::-1]
    return arr


_URDU_LETTER_NAMES = frozenset(
    {
        "اے", "بی", "سی", "ڈی", "ای", "ایف", "جی", "ایچ", "آئی", "جے", "کے",
        "ایل", "ایم", "این", "او", "پی", "کیو", "آر", "ایس", "ٹی", "یو", "وی",
        "ڈبلیو", "ایکس", "وائی", "زیڈ",
    }
)


_COMPOUND_RIGHT_WORDS = frozenset(
    {
        "آباد", "سائٹ", "اسکرپٹ", "ویئر", "فائی", "بیس", "بج", "بجے", "کر",
        "منٹ", "سو", "ہزار", "لاکھ", "کروڑ", "اعشاریہ", "فیصد", "پلس", "شارپ", "ورڈ", "میل",
    }
)


def _find_safe_urdu_split_v2(
    words: list[str],
    min_words: int = 3,
    min_letters: int = 12,
    max_words: int = 7,
) -> int | None:
    if len(words) < min_words + 1:
        return None
    letters_acc = 0
    limit = min(len(words) - 1, max_words)
    for idx in range(limit):
        w = words[idx]
        letters_acc += count_urdu_letters(w)
        k = idx + 1
        if k < min_words or letters_acc < min_letters:
            continue
        left_w = w.strip("،۔؟!,.:;\"'()")
        next_w = words[k].strip("،۔؟!,.:;\"'()")
        if left_w in _HANGING_LEFT_WORDS:
            continue
        if next_w in _POSTPOSITION_RIGHT_WORDS:
            continue
        if left_w in _URDU_LETTER_NAMES and next_w in _URDU_LETTER_NAMES:
            continue
        if next_w in _COMPOUND_RIGHT_WORDS:
            continue
        return k
    return None


def _measure_active_edge_rms_db(wav: np.ndarray, sr: int, at_end: bool, win_ms: float = 40.0) -> float:
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return -60.0
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-4:
        return -60.0
    nz = np.flatnonzero(np.abs(arr) > max(1e-3, 0.02 * peak))
    if len(nz) == 0:
        return -60.0
    win = max(1, int(round((win_ms / 1000.0) * sr)))
    if at_end:
        e = int(nz[-1]) + 1
        s = max(0, e - win)
    else:
        s = int(nz[0])
        e = min(len(arr), s + win)
    seg = arr[s:e]
    rms = float(np.sqrt(np.mean(seg * seg) + 1e-10))
    return 20.0 * math.log10(max(rms, 1e-5))


def _edge_silence_sec(wav: np.ndarray, sr: int, at_end: bool) -> float:
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return 0.0
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-4:
        return len(arr) / float(sr)
    nz = np.flatnonzero(np.abs(arr) > max(1e-3, 0.015 * peak))
    if len(nz) == 0:
        return len(arr) / float(sr)
    if at_end:
        return max(0, len(arr) - 1 - int(nz[-1])) / float(sr)
    return int(nz[0]) / float(sr)


def join_audio_chunks_v2(
    chunks: list[np.ndarray],
    clause_texts: list[str],
    sr: int = 24000,
    target_word_gap_ms: float = 45.0,
    target_comma_gap_ms: float = 80.0,
    target_sentence_gap_ms: float = 150.0,
    fade_ms: float = 8.0,
) -> tuple[np.ndarray, dict[str, float]]:
    valid = [
        (np.asarray(w, dtype=np.float32).reshape(-1), t)
        for w, t in zip(chunks, clause_texts)
        if len(w) > 0
    ]
    if not valid:
        return np.zeros(0, dtype=np.float32), {
            "num_seams": 0,
            "seam_active_rms_diff_db": 0.0,
            "seam_gap_ms_mean": 0.0,
        }
    if len(valid) == 1:
        return _edge_micro_fade(valid[0][0], sr=sr, fade_ms=fade_ms), {
            "num_seams": 0,
            "seam_active_rms_diff_db": 0.0,
            "seam_gap_ms_mean": 0.0,
        }

    rms_diffs: list[float] = []
    actual_gaps_ms: list[float] = []
    pieces: list[np.ndarray] = []

    for idx, (wav, txt) in enumerate(valid):
        faded = _edge_micro_fade(wav, sr=sr, fade_ms=fade_ms)
        pieces.append(faded)
        if idx < len(valid) - 1:
            nxt_raw = valid[idx + 1][0]

            rms_prev = _measure_active_edge_rms_db(wav, sr=sr, at_end=True, win_ms=40.0)
            rms_next = _measure_active_edge_rms_db(nxt_raw, sr=sr, at_end=False, win_ms=40.0)
            rms_diffs.append(abs(rms_prev - rms_next))


            retained_ms = 1000.0 * (
                _edge_silence_sec(wav, sr=sr, at_end=True) + _edge_silence_sec(nxt_raw, sr=sr, at_end=False)
            )
            if re.search(r"[۔؟!.?]\s*$", txt):
                target_gap = target_sentence_gap_ms
            elif re.search(r"[،,;؛:]\s*$", txt):
                target_gap = target_comma_gap_ms
            else:
                target_gap = target_word_gap_ms
            insert_ms = max(10.0, target_gap - retained_ms)
            pause_n = max(1, int(round((insert_ms / 1000.0) * sr)))
            pieces.append(np.zeros(pause_n, dtype=np.float32))
            actual_gaps_ms.append(retained_ms + insert_ms)

    out = np.clip(np.concatenate(pieces), -1.0, 1.0).astype(np.float32)
    return out, {
        "num_seams": len(valid) - 1,
        "seam_active_rms_diff_db": round(float(np.mean(rms_diffs)) if rms_diffs else 0.0, 2),
        "seam_gap_ms_mean": round(float(np.mean(actual_gaps_ms)) if actual_gaps_ms else 0.0, 1),
    }
