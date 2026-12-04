from __future__ import annotations

from scipy.signal import butter
from scipy.signal import sosfilt
from scipy.signal import sosfilt_zi
import numpy as np


def _preprocess_mic_utterance(
    wav_16k: np.ndarray,
    max_peak: float = 0.95,
    min_peak_rescue: float = 0.002,
    max_rescue_gain: float = 3.0,
) -> np.ndarray:
    x = np.asarray(wav_16k, dtype=np.float64).reshape(-1)
    if len(x) == 0:
        return wav_16k.astype(np.float32)
    x = x - float(np.mean(x))
    hp_sos = butter(2, 60.0, btype="highpass", fs=16000, output="sos")
    zi = sosfilt_zi(hp_sos) * x[0]
    y, _ = sosfilt(hp_sos, x, zi=zi)
    peak = float(np.max(np.abs(y)))
    if peak > max_peak:
        y = y * (max_peak / peak)
    elif 1e-5 < peak < min_peak_rescue:
        y = y * min(max_rescue_gain, min_peak_rescue / peak)
    return np.clip(y, -1.0, 1.0).astype(np.float32)
