from __future__ import annotations

from pathlib import Path
import argparse
import csv
import hashlib
import json
import re
import zipfile

if __package__:
    from scripts.fetch_esc50 import download
    from scripts.fetch_esc50 import read_wav_bytes
    from scripts.fetch_esc50 import to_16k
    from scripts.fetch_esc50 import write_wav16
else:
    from fetch_esc50 import download
    from fetch_esc50 import read_wav_bytes
    from fetch_esc50 import to_16k
    from fetch_esc50 import write_wav16


URL = "https://www.dropbox.com/s/c5ace70qh1vbyzb/vs_release_16k.zip?dl=1"

LABELS = ("cough", "laughter", "sigh", "sneeze", "sniff", "throatclearing")

N_EXPECTED = 21024

_SPK_RE = re.compile(r"^[fm]\d{3,5}$")

def project_root() -> Path:
    return Path.cwd()

def _json_strings(obj: object) -> list[str]:
    out: list[str] = []

    def walk(o: object) -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                walk(k)
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
        elif isinstance(o, str):
            out.append(o)

    walk(obj)
    return out

def _parse_name(name: str) -> tuple[str, str] | None:
    stem = Path(name).stem
    parts = stem.split("_")
    if len(parts) < 2 or parts[-1] not in LABELS or not _SPK_RE.match(parts[0]):
        return None
    return parts[0], parts[-1]

def held_out_split_spec(zf: zipfile.ZipFile, names: list[str]) -> tuple[set[str], set[str], str]:
    te_json = next((n for n in names if n.replace("\\", "/").endswith("datafiles/te.json")), None)
    if te_json:
        files = {s.replace("\\", "/").rsplit("/", 1)[-1] for s in _json_strings(json.loads(zf.read(te_json)))
                 if s.lower().endswith(".wav")}
        if files:
            return files, set(), "authors' datafiles/te.json"
    te_meta = next((n for n in names if n.replace("\\", "/").endswith("meta/te_meta.json")), None)
    if te_meta:
        spk = {s for s in _json_strings(json.loads(zf.read(te_meta))) if _SPK_RE.match(s)}
        if spk:
            return set(), spk, "authors' meta/te_meta.json speakers"
    return set(), set(), "20% speaker-hash split (authors' split files not found)"

def _hash_test(speaker: str) -> bool:
    return int(hashlib.md5(speaker.encode("utf-8")).hexdigest(), 16) % 5 == 0

def already_done(out_dir: Path) -> bool:
    tr, te = out_dir / "train.csv", out_dir / "test.csv"
    if not (tr.is_file() and te.is_file()):
        return False
    rows = []
    for m in (tr, te):
        with m.open("r", encoding="utf-8", newline="") as fh:
            rows += list(csv.DictReader(fh))
    return len(rows) >= int(0.95 * N_EXPECTED) and all((out_dir / r["wav"]).is_file() for r in rows)

def convert(zip_path: Path, out_dir: Path) -> tuple[int, int]:
    wav_dir = out_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    train_rows: list[dict[str, str]] = []
    test_rows: list[dict[str, str]] = []
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        wavs = [n for n in names if n.lower().endswith(".wav") and _parse_name(n.rsplit("/", 1)[-1])]
        if any("/audio_16k/" in n.replace("\\", "/") for n in wavs):
            wavs = [n for n in wavs if "/audio_16k/" in n.replace("\\", "/")]
        if not wavs:
            raise RuntimeError("No VocalSound WAVs (e.g. f0003_0_cough.wav) found in the zip - is this the VocalSound release?")
        te_files, te_spk, method = held_out_split_spec(zf, names)
        print(f"[VocalSound] {len(wavs)} clips | test split from {method}")
        seen: set[str] = set()
        for i, member in enumerate(sorted(wavs)):
            base = member.replace("\\", "/").rsplit("/", 1)[-1]
            if base in seen:
                continue
            seen.add(base)
            speaker, label = _parse_name(base)
            x, sr = read_wav_bytes(zf.read(member))
            write_wav16(wav_dir / base, to_16k(x, sr))
            if te_files:
                is_test = base in te_files
            elif te_spk:
                is_test = speaker in te_spk
            else:
                is_test = _hash_test(speaker)
            (test_rows if is_test else train_rows).append({"wav": f"wav/{base}", "label": label, "speaker": speaker})
            if (i + 1) % 2000 == 0:
                print(f"[VocalSound] converted {i + 1}/{len(wavs)}")
    test_speakers = {r["speaker"] for r in test_rows}
    moved = [r for r in train_rows if r["speaker"] in test_speakers]
    if moved:
        train_rows = [r for r in train_rows if r["speaker"] not in test_speakers]
        test_rows += moved
        print(f"[VocalSound] moved {len(moved)} clips of test speakers out of train")
    for path, rows in ((out_dir / "train.csv", train_rows), (out_dir / "test.csv", test_rows)):
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["wav", "label", "speaker"])
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: (r["label"], r["wav"])))
    n_tr_spk = len({r["speaker"] for r in train_rows})
    print(f"[VocalSound] train: {len(train_rows)} clips / {n_tr_spk} speakers | test: {len(test_rows)} clips / "
          f"{len(test_speakers)} speakers -> {out_dir}")
    return len(train_rows), len(test_rows)

def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare VocalSound (train: other speakers, test: test speakers).")
    ap.add_argument("--zip", type=str, default=None, help="Use this VocalSound zip instead of downloading.")
    ap.add_argument("--out-dir", type=str, default=None, help="Default: <project>/data/vocalsound")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--cache-dir", type=Path, default=Path("cache"))
    args = ap.parse_args()

    root = project_root()
    out_dir = Path(args.out_dir) if args.out_dir else root / args.data_dir / "vocalsound"
    if already_done(out_dir):
        print(f"[VocalSound] Already prepared: {out_dir} (train.csv + test.csv). Nothing to do.")
        return 0
    print("[VocalSound] License CC BY-SA 4.0: credit 'VocalSound (Gong, Yu & Glass, ICASSP 2022)'.")
    if args.zip:
        zip_path = Path(args.zip)
    else:
        zip_path = root / args.cache_dir / "downloads" / "vocalsound_16k.zip"
        if zip_path.is_file():
            try:
                with zipfile.ZipFile(zip_path) as zf:
                    zf.namelist()
            except zipfile.BadZipFile:
                print("[VocalSound] Cached zip is damaged - downloading again.")
                zip_path.unlink()
        if not zip_path.is_file():
            download(URL, zip_path, tag="VocalSound", min_bytes=500_000_000)
    n_tr, n_te = convert(zip_path, out_dir)
    if n_tr + n_te < int(0.95 * N_EXPECTED):
        print(f"[VocalSound] WARNING: expected about {N_EXPECTED} clips, got {n_tr + n_te}.")
    if n_te == 0 or n_tr == 0:
        print("[VocalSound] ERROR: empty train or test split.")
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
