from __future__ import annotations

from collections import deque
import queue
import time
from typing import Any
import numpy as np
import torch
from scipy.signal import butter, sosfilt, sosfilt_zi
from hamnawa.ears.audio import resample_to_16k
from hamnawa.ears.decode import asks_to_repeat


REPEAT_REPLY_UR = "معاف کیجیے، آواز صاف نہیں آئی۔ ذرا دوبارہ کہیے؟"


def ears_to_brain_text(ears: Any, wav_16k: np.ndarray) -> tuple[str | None, str | None, dict[str, Any]]:
    info = ears.transcribe(wav_16k)
    if not info.get("rejected"):
        return str(info["text"]), None, info
    if asks_to_repeat(info.get("reason"), info.get("raw_text"), info.get("speech_sec")):
        return None, REPEAT_REPLY_UR, info
    return None, None, info


class VadUtteranceDetector:

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 30,
        speech_thresh: float = 0.008,
        silence_sec: float = 1.20,
        pre_roll_sec: float = 0.35,
        onset_frames: int = 3,
        min_speech_sec: float = 0.35,
        max_record_sec: float = 15.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.frame_ms = int(frame_ms)
        self.frame_samples = max(1, int(round(self.sample_rate * self.frame_ms / 1000.0)))
        self.speech_thresh = float(speech_thresh)
        self.release_thresh = float(speech_thresh) * 0.55
        self.silence_frames = max(6, int(round((float(silence_sec) * 1000.0) / self.frame_ms)))
        self.pre_roll_frames = max(1, int(round((float(pre_roll_sec) * 1000.0) / self.frame_ms)))
        self.onset_frames = max(1, int(onset_frames))
        self.min_speech_frames = max(self.onset_frames, int(round((float(min_speech_sec) * 1000.0) / self.frame_ms)))
        self.max_frames = max(self.min_speech_frames + 1, int(round((float(max_record_sec) * 1000.0) / self.frame_ms)))

        self._hp_sos = butter(4, 80.0, btype="highpass", fs=self.sample_rate, output="sos")
        hi_cut = min(6000.0, 0.45 * self.sample_rate)
        self._bp_sos = butter(4, [200.0, hi_cut], btype="bandpass", fs=self.sample_rate, output="sos")
        self.reset()

    def reset(self) -> None:
        self.pre_roll: deque[np.ndarray] = deque(maxlen=self.pre_roll_frames)
        self.onset_buf: list[np.ndarray] = []
        self.speech_buf: list[np.ndarray] = []
        self.in_speech = False
        self.silence_count = 0
        self.active_frames = 0
        self.last_voiced_t: float | None = None
        self._hp_zi: np.ndarray | None = None
        self._bp_zi: np.ndarray | None = None

    def push_frame(self, frame: np.ndarray) -> tuple[np.ndarray | None, float, bool]:
        chunk = np.asarray(frame, dtype=np.float32).reshape(-1)
        if len(chunk) == 0:
            return None, 0.0, self.in_speech
        x64 = chunk.astype(np.float64)
        if self._hp_zi is None:
            self._hp_zi = sosfilt_zi(self._hp_sos) * x64[0]
            self._bp_zi = sosfilt_zi(self._bp_sos) * x64[0]
        hp_out, self._hp_zi = sosfilt(self._hp_sos, x64, zi=self._hp_zi)
        bp_out, self._bp_zi = sosfilt(self._bp_sos, x64, zi=self._bp_zi)
        hp_rms = float(np.sqrt(np.mean(hp_out * hp_out) + 1e-12))
        band_rms = float(np.sqrt(np.mean(bp_out * bp_out) + 1e-12))

        is_speech_like = (band_rms / max(hp_rms, 1e-6)) >= 0.30

        if not self.in_speech:
            if band_rms >= self.speech_thresh and is_speech_like:
                self.onset_buf.append(chunk.copy())
                if len(self.onset_buf) >= self.onset_frames:
                    self.in_speech = True
                    self.speech_buf = list(self.pre_roll) + self.onset_buf
                    self.active_frames = len(self.onset_buf)
                    self.last_voiced_t = time.perf_counter()
                    self.onset_buf = []
                    self.silence_count = 0
            else:
                if self.onset_buf:
                    for b in self.onset_buf:
                        self.pre_roll.append(b)
                    self.onset_buf = []
                self.pre_roll.append(chunk.copy())
            return None, band_rms, self.in_speech

        self.speech_buf.append(chunk.copy())
        if band_rms >= self.release_thresh and is_speech_like:
            self.silence_count = 0
            self.active_frames += 1
            self.last_voiced_t = time.perf_counter()
        else:
            self.silence_count += 1

        hit_eos = self.silence_count >= self.silence_frames
        hit_max = len(self.speech_buf) >= self.max_frames
        if not (hit_eos or hit_max):
            return None, band_rms, True


        keep_trail = 8
        trim_end = len(self.speech_buf) - max(0, self.silence_count - keep_trail)
        trimmed = self.speech_buf[: max(1, trim_end)]
        active = self.active_frames
        commit_t = time.perf_counter()
        voiced_t = self.last_voiced_t if self.last_voiced_t is not None else commit_t
        self.reset()
        self.last_utterance_voiced_t = voiced_t
        self.last_utterance_commit_t = commit_t
        if active < self.min_speech_frames:
            return None, band_rms, False
        return np.concatenate(trimmed, axis=0).astype(np.float32), band_rms, False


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


def _wake_gpu(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        a = torch.ones((512, 512), device=device, dtype=torch.bfloat16)
        _ = a @ a


def _pick_mic_sample_rate(sd: Any, mic_device: int | None) -> tuple[int, int, str]:
    dev_info = sd.query_devices(mic_device, kind="input")
    dev_name = str(dev_info.get("name", "Default Microphone"))
    native_sr = int(round(float(dev_info.get("default_samplerate", 48000))))
    for sr in (16000, native_sr):
        for ch in (1, 2):
            try:
                sd.check_input_settings(device=mic_device, samplerate=sr, channels=ch, dtype="float32")
                return sr, ch, dev_name
            except Exception:
                continue
    raise RuntimeError(f"Microphone '{dev_name}' does not support 16kHz/native mono or stereo float32 input.")


def _level_bar(rms: float, thresh: float, width: int = 12) -> str:
    norm = min(1.0, rms / max(thresh * 3.0, 0.02))
    filled = int(round(norm * width))
    return "#" * filled + "-" * (width - filled)


def _calibrate_room_noise(
    sd: Any,
    mic_device: int | None,
    sample_rate: int,
    channels: int = 1,
    duration_sec: float = 0.8,
) -> float:
    warmup_sec = 0.25
    total_sec = warmup_sec + max(0.4, float(duration_sec))
    n_samples = max(1600, int(round(sample_rate * total_sec)))
    rec = sd.rec(n_samples, samplerate=sample_rate, channels=channels, dtype="float32", device=mic_device)
    sd.wait()
    arr = np.asarray(rec, dtype=np.float64)
    mono = arr.mean(axis=1) if arr.ndim == 2 and arr.shape[1] > 1 else arr.reshape(-1)
    skip = int(round(sample_rate * warmup_sec))
    if len(mono) > skip + int(round(sample_rate * 0.2)):
        mono = mono[skip:]
    hi_cut = min(6000.0, 0.45 * sample_rate)
    bp_sos = butter(4, [200.0, hi_cut], btype="bandpass", fs=sample_rate, output="sos")
    bp_zi = sosfilt_zi(bp_sos) * mono[0]
    bp_mono, _ = sosfilt(bp_sos, mono, zi=bp_zi)
    frame_len = max(1, int(round(sample_rate * 0.03)))
    n_f = len(bp_mono) // frame_len
    if n_f <= 0:
        return 0.002
    frames = bp_mono[: n_f * frame_len].reshape(n_f, frame_len)
    rms_vals = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    return float(np.percentile(rms_vals, 50))


def _record_turn_vad(
    sd: Any,
    mic_device: int | None,
    sample_rate: int,
    channels: int,
    detector: VadUtteranceDetector,
    device: torch.device | None = None,
) -> np.ndarray:
    detector.reset()
    q_in: queue.Queue[np.ndarray] = queue.Queue()

    def _cb(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        del frames, time_info, status
        mono = indata.mean(axis=1).copy() if indata.shape[1] > 1 else indata[:, 0].copy()
        q_in.put(mono)

    with sd.InputStream(
        samplerate=sample_rate,
        channels=channels,
        dtype="float32",
        blocksize=detector.frame_samples,
        device=mic_device,
        callback=_cb,
    ):
        last_print = 0.0
        woke_gpu = False
        while True:
            try:
                frame = q_in.get(timeout=0.1)
            except queue.Empty:
                continue
            wav, rms, speaking = detector.push_frame(frame)
            if speaking and not woke_gpu and device is not None:
                _wake_gpu(device)
                woke_gpu = True
            now = time.perf_counter()
            if now - last_print >= 0.08:
                bar = _level_bar(rms, detector.speech_thresh)
                if speaking:
                    dur = (len(detector.speech_buf) * detector.frame_ms) / 1000.0
                    print(
                        f"\r[Speaking  {dur:4.1f}s | {bar} | rms={rms:.3f}/{detector.speech_thresh:.3f}] ",
                        end="",
                        flush=True,
                    )
                else:
                    print(
                        f"\r[Listening       | {bar} | rms={rms:.3f}/{detector.speech_thresh:.3f}] ",
                        end="",
                        flush=True,
                    )
                last_print = now
            if wav is not None:
                print("\r" + " " * 66 + "\r", end="", flush=True)
                return resample_to_16k(wav, sample_rate) if sample_rate != 16000 else wav


def _record_turn_ptt(
    sd: Any,
    mic_device: int | None,
    sample_rate: int,
    channels: int,
    max_record_sec: float = 20.0,
) -> np.ndarray | None:
    cmd = input("\n[Press Enter to speak, or type 'q' to quit] ").strip().lower()
    if cmd in ("q", "quit", "exit"):
        return None
    chunks: list[np.ndarray] = []
    block = max(1, int(round(sample_rate * 0.03)))

    def _cb(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        del frames, time_info, status
        mono = indata.mean(axis=1).copy() if indata.shape[1] > 1 else indata[:, 0].copy()
        chunks.append(mono)

    t0 = time.perf_counter()
    with sd.InputStream(
        samplerate=sample_rate,
        channels=channels,
        dtype="float32",
        blocksize=block,
        device=mic_device,
        callback=_cb,
    ):
        input("[Recording... speak in Urdu, then press Enter to stop] ")
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    wav = np.concatenate(chunks, axis=0).astype(np.float32)
    max_s = int(round(sample_rate * max_record_sec))
    if len(wav) > max_s:
        print(f"[Voice] Clipped push-to-talk audio to max {max_record_sec:.1f}s.")
        wav = wav[:max_s]
    _ = time.perf_counter() - t0
    return resample_to_16k(wav, sample_rate) if sample_rate != 16000 else wav
