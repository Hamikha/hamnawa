from __future__ import annotations

from fractions import Fraction
from hamnawa.runtime import get_ffmpeg_executable
from pathlib import Path
from scipy.signal import resample_poly
from typing import Any
import io
import numpy as np
import subprocess


PROJECT_ROOT = Path.cwd()

def _get_hf_token() -> str | None:
    import os

    token = os.environ.get("HF_TOKEN", "").strip()
    return token or None

def load_hf_resource(loader_fn: Any, repo_id: str, **kwargs: Any) -> Any:
    token = _get_hf_token()
    if token and "token" not in kwargs:
        kwargs["token"] = token

    try:
        return loader_fn(repo_id, **kwargs)
    except Exception as exc:
        msg = str(exc)
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        is_auth_error = status_code in (401, 403) or any(
            marker in msg.lower()
            for marker in ("401", "403", "gated", "authorized", "credentials", "access to model")
        )
        if is_auth_error:
            print(
                f"\n[AUTH ERROR] Could not download '{repo_id}' (gated or unauthorized).\n"
                "To fix this cleanly inside your project folder:\n"
                f"  1. Visit https://huggingface.co/{repo_id} and accept the license terms.\n"
                "  2. Create a read-only token at https://huggingface.co/settings/tokens.\n"
                f"  3. Copy .env.example to {PROJECT_ROOT / '.env'} and set:\n"
                "     HF_TOKEN=hf_your_token_here\n"
            )
            raise SystemExit(1) from exc
        raise

def resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = np.asarray(audio, dtype=np.float32)
    if not np.isfinite(audio).all():
        audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    if orig_sr == 16000 or len(audio) == 0:
        return audio
    frac = Fraction(16000, int(orig_sr)).limit_denominator(1000)
    return resample_poly(audio, frac.numerator, frac.denominator).astype(np.float32)

def _decode_with_ffmpeg(
    audio_path: Path | None = None,
    audio_bytes: bytes | None = None,
) -> tuple[np.ndarray, int]:
    import soundfile as sf
    ffmpeg_exe = get_ffmpeg_executable(PROJECT_ROOT)
    if not ffmpeg_exe:
        raise RuntimeError(
            "Unable to decode compressed audio because ffmpeg was not found. "
            "Use .wav/.flac files or verify imageio-ffmpeg is installed."
        )

    cmd = [ffmpeg_exe, "-nostdin", "-hide_banner", "-loglevel", "error"]
    if audio_path is not None:
        cmd.extend(["-i", str(audio_path)])
    else:
        cmd.extend(["-i", "pipe:0"])
    cmd.extend(["-f", "wav", "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000", "pipe:1"])

    proc = subprocess.run(
        cmd,
        input=audio_bytes if audio_path is None else None,
        capture_output=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0 or not proc.stdout:
        stderr_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg audio decode failed: {stderr_msg}")

    data, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=False)
    return np.asarray(data, dtype=np.float32), int(sr)

def load_audio_16k(
    audio_path: Path | None = None,
    audio_bytes: bytes | None = None,
) -> np.ndarray:
    import soundfile as sf
    if audio_path is None and audio_bytes is None:
        raise ValueError("Provide either audio_path or audio_bytes.")

    try:
        source: Any = str(audio_path) if audio_path is not None else io.BytesIO(audio_bytes)
        data, sr = sf.read(source, dtype="float32", always_2d=False)
        return resample_to_16k(np.asarray(data, dtype=np.float32), int(sr))
    except Exception:
        data, sr = _decode_with_ffmpeg(audio_path=audio_path, audio_bytes=audio_bytes)
        return resample_to_16k(data, sr)

def _extract_audio_bytes_or_path(audio_field: Any) -> tuple[Path | None, bytes | None]:
    if isinstance(audio_field, dict):
        raw_bytes = audio_field.get("bytes")
        raw_path = audio_field.get("path")
        if raw_bytes:
            return None, raw_bytes
        if raw_path:
            p = Path(raw_path)
            if p.is_file():
                return p, None
    raise ValueError(f"Unsupported undecoded audio payload: {type(audio_field)}")
