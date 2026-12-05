from __future__ import annotations

from collections import deque
import sys
import threading
import time
from typing import Any
import numpy as np


class PersistentStreamPlayer:

    def __init__(self, sample_rate: int = 24000, enabled: bool = True, blocksize: int = 1024) -> None:
        self.sample_rate = int(sample_rate)
        self.blocksize = int(blocksize)
        self.enabled = bool(enabled)
        self._backend = "none"
        self._stream: Any = None
        self._winsound: Any = None
        self._lock = threading.Lock()
        self._buf: deque[np.ndarray] = deque()
        self._cur: np.ndarray | None = None
        self._cur_off: int = 0
        self._turn_active: bool = False
        self._turn_started_presenting: bool = False
        self._turn_ended_input: bool = False
        self._first_present_t: float | None = None
        self._callback_underruns: int = 0
        self._turn_done_ev = threading.Event()
        self._turn_done_ev.set()

        if not self.enabled:
            return

        try:
            import sounddevice as sd

            sd.check_output_settings(samplerate=self.sample_rate, channels=1, dtype="float32")
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.blocksize,
                callback=self._audio_callback,
            )
            self._stream.start()
            self._backend = "sounddevice"
        except Exception as exc:
            print(f"[Audio Play Warn] sounddevice persistent stream unavailable ({exc}); checking winsound fallback...")
            if sys.platform == "win32":
                try:
                    import winsound

                    self._winsound = winsound
                    self._backend = "winsound"
                except Exception:
                    self._backend = "none"

    @property
    def backend_name(self) -> str:
        return self._backend

    def _audio_callback(self, outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        del time_info
        outdata.fill(0.0)
        written = 0
        now_t = time.perf_counter()
        hw_underflow = bool(getattr(status, "output_underflow", False))
        with self._lock:
            while written < frames:
                if self._cur is None or self._cur_off >= len(self._cur):
                    if self._buf:
                        self._cur = self._buf.popleft()
                        self._cur_off = 0
                    else:
                        self._cur = None
                        self._cur_off = 0
                        break
                avail = len(self._cur) - self._cur_off
                take = min(frames - written, avail)
                outdata[written : written + take, 0] = self._cur[self._cur_off : self._cur_off + take]
                self._cur_off += take
                written += take

            if written > 0 and self._turn_active and not self._turn_started_presenting:
                self._turn_started_presenting = True
                self._first_present_t = now_t

            if written < frames and self._turn_active and self._turn_started_presenting:
                if self._turn_ended_input:

                    self._turn_active = False
                    self._turn_done_ev.set()
                else:

                    self._callback_underruns += 1
            elif hw_underflow and self._turn_active and self._turn_started_presenting and not self._turn_ended_input:
                self._callback_underruns += 1
            elif self._turn_active and self._turn_ended_input and self._cur is None and not self._buf:
                if not self._turn_started_presenting:

                    self._turn_active = False
                    self._turn_done_ev.set()

    def begin_turn(self) -> None:
        with self._lock:
            self._buf.clear()
            self._cur = None
            self._cur_off = 0
            self._turn_active = True
            self._turn_started_presenting = False
            self._turn_ended_input = False
            self._first_present_t = None
            self._callback_underruns = 0
            self._turn_done_ev.clear()

    def push_pcm(self, wav_24k: np.ndarray, trailing_pause_sec: float = 0.0) -> None:
        if self._backend == "none":
            return
        arr = np.asarray(wav_24k, dtype=np.float32).reshape(-1)
        if len(arr) == 0:
            return
        if trailing_pause_sec > 0.0:
            pad_n = max(1, int(round(trailing_pause_sec * self.sample_rate)))
            arr = np.concatenate([arr, np.zeros(pad_n, dtype=np.float32)], axis=0)
        if self._backend == "sounddevice":
            with self._lock:
                self._buf.append(np.clip(arr, -0.99, 0.99))
        elif self._backend == "winsound" and self._winsound is not None:
            import io
            import wave

            pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
            bio = io.BytesIO()
            with wave.open(bio, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.sample_rate)
                wf.writeframes(pcm16.tobytes())
            if self._first_present_t is None:
                self._first_present_t = time.perf_counter()
            self._winsound.PlaySound(bio.getvalue(), self._winsound.SND_MEMORY)

    def end_turn_input(self) -> None:
        if self._backend != "sounddevice":
            self._turn_done_ev.set()
            return
        with self._lock:
            self._turn_ended_input = True
            if self._cur is None and not self._buf:
                self._turn_active = False
                self._turn_done_ev.set()

    def wait_turn_done(self, timeout_sec: float = 45.0) -> dict[str, Any]:
        if self._backend == "sounddevice":
            if not self._turn_done_ev.wait(timeout=timeout_sec):
                raise TimeoutError("Audio callback did not drain the turn")
        with self._lock:
            return {
                "first_present_t": self._first_present_t,
                "callback_underruns": int(self._callback_underruns),
                "backend": self._backend,
            }

    def close(self) -> None:
        if self._stream is not None:
            stream = self._stream
            self._stream = None
            try:
                stream.stop()
            except (Exception, KeyboardInterrupt):
                pass
            finally:
                try:
                    stream.close()
                except (Exception, KeyboardInterrupt):
                    pass
