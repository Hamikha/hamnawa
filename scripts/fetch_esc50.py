from __future__ import annotations

from pathlib import Path
import argparse
import csv
import io
import numpy as np
import time
import urllib.request
import wave
import zipfile


URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"

GROUPS = ("animals", "natural", "human", "domestic", "urban")

SR_OUT = 16000

N_EXPECTED = 2000

def project_root() -> Path:
    return Path.cwd()

def download(url: str, dest: Path, tag: str = "ESC-50", min_bytes: int = 100_000_000) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "qalb-omni-eval/1.0"})
    print(f"[{tag}] Downloading {url}\n         -> {dest}")
    with urllib.request.urlopen(req, timeout=60) as r, tmp.open("wb") as fh:
        total = int(r.headers.get("Content-Length") or 0)
        got, last = 0, 0.0
        while True:
            buf = r.read(1 << 20)
            if not buf:
                break
            fh.write(buf)
            got += len(buf)
            if time.time() - last > 3.0:
                pct = f" ({100.0 * got / total:.0f}%)" if total else ""
                print(f"\r[{tag}] {got / 1e6:7.1f} MB{pct}", end="", flush=True)
                last = time.time()
    print(f"\r[{tag}] {got / 1e6:7.1f} MB downloaded.        ")
    if got < int(min_bytes):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Download too small ({got} bytes) - network or server problem, try again later.")
    tmp.replace(dest)

def read_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            raw = w.readframes(n)
        if sw == 2:
            x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 1:
            x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sw == 4:
            x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise wave.Error(f"unsupported sample width {sw}")
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
        return x, sr
    except (wave.Error, EOFError, ValueError):
        import soundfile as sf

        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        return x.mean(axis=1), int(sr)

def to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR_OUT:
        return x.astype(np.float32)
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(SR_OUT, sr)
    return resample_poly(x, SR_OUT // g, sr // g).astype(np.float32)

def write_wav16(path: Path, x: np.ndarray) -> None:
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).round().astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR_OUT)
        w.writeframes(pcm.tobytes())

def already_done(out_dir: Path) -> bool:
    man = out_dir / "manifest.csv"
    if not man.is_file():
        return False
    with man.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return len(rows) == N_EXPECTED and all((out_dir / r["wav"]).is_file() for r in rows)

def convert(zip_path: Path, out_dir: Path) -> int:
    wav_dir = out_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        meta_name = next((n for n in names if n.endswith("meta/esc50.csv")), None)
        if meta_name is None:
            raise RuntimeError("meta/esc50.csv not found inside the zip - is this the ESC-50 archive?")
        prefix = meta_name[: -len("meta/esc50.csv")]
        meta = list(csv.DictReader(io.StringIO(zf.read(meta_name).decode("utf-8"))))
        meta.sort(key=lambda r: (int(r["target"]), r["filename"]))
        rows, peak_bad = [], 0
        for i, r in enumerate(meta):
            member = f"{prefix}audio/{r['filename']}"
            x, sr = read_wav_bytes(zf.read(member))
            y = to_16k(x, sr)
            peak = float(np.max(np.abs(y))) if len(y) else 0.0
            if peak > 1.0:
                peak_bad += 1
            write_wav16(wav_dir / r["filename"], y)
            t = int(r["target"])
            rows.append({"wav": f"wav/{r['filename']}", "category": r["category"], "group": GROUPS[t // 10],
                         "target": t, "fold": r["fold"], "esc10": r["esc10"]})
            if (i + 1) % 250 == 0:
                print(f"[ESC-50] converted {i + 1}/{len(meta)}")
    with (out_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["wav", "category", "group", "target", "fold", "esc10"])
        w.writeheader()
        w.writerows(rows)
    counts = {g: sum(1 for r in rows if r["group"] == g) for g in GROUPS}
    print(f"[ESC-50] {len(rows)} clips -> {out_dir}  " + "  ".join(f"{g}={n}" for g, n in counts.items()))
    if peak_bad:
        print(f"[ESC-50] note: {peak_bad} clips clipped at full scale after resampling")
    return len(rows)

def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare the ESC-50 real-noise test set (evaluation only).")
    ap.add_argument("--zip", type=str, default=None, help="Use this ESC-50 zip instead of downloading.")
    ap.add_argument("--out-dir", type=str, default=None, help="Default: <project>/data/nonspeech_eval/esc50")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--cache-dir", type=Path, default=Path("cache"))
    args = ap.parse_args()

    root = project_root()
    out_dir = Path(args.out_dir) if args.out_dir else root / args.data_dir / "nonspeech_eval" / "esc50"
    if already_done(out_dir):
        print(f"[ESC-50] Already prepared: {out_dir / 'manifest.csv'} ({N_EXPECTED} clips). Nothing to do.")
        return 0
    print("[ESC-50] License CC BY-NC 3.0: evaluation only, do not train on it or redistribute it.")
    if args.zip:
        zip_path = Path(args.zip)
    else:
        zip_path = root / args.cache_dir / "downloads" / "ESC-50-master.zip"
        if zip_path.is_file():
            try:
                with zipfile.ZipFile(zip_path) as zf:
                    zf.namelist()
            except zipfile.BadZipFile:
                print("[ESC-50] Cached zip is damaged - downloading again.")
                zip_path.unlink()
        if not zip_path.is_file():
            download(URL, zip_path)
    n = convert(zip_path, out_dir)
    if n != N_EXPECTED:
        print(f"[ESC-50] WARNING: expected {N_EXPECTED} clips, got {n}.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
