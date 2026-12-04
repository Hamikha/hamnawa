from __future__ import annotations

from dataclasses import dataclass
from hamnawa.ears.audio import _extract_audio_bytes_or_path
from hamnawa.ears.audio import load_audio_16k
from hamnawa.ears.audio import load_hf_resource
from hamnawa.ears.noise import has_non_urdu_script
from hamnawa.ears.noise import strip_fillers
from hamnawa.text.normalize import normalize_urdu_for_wer
from hamnawa.text.normalize import normalize_urdu_target
from huggingface_hub import snapshot_download
from pathlib import Path
from torch.utils.data import Dataset
from torch.utils.data import Sampler
from typing import Any
from typing import Iterator
import csv
import io
import json
import numpy as np
import random
import re
import time


TEXT_COLUMNS = ("transcription", "raw_transcription", "transcript", "text", "sentence")

AUDIO_KEYS = ("audio_clip", "audio_path", "wav_path", "path", "audio", "file_name", "wav")

_LATIN_RE = re.compile(r"[A-Za-z]")

_URDU_CHAR_RE = re.compile(r"[\u0600-\u06FF]")

@dataclass(frozen=True)
class SampleRef:

    source: str
    text: str
    char_len: int
    hf_dataset: Any = None
    row_idx: int = -1
    wav_path: Path | None = None

def _resolve_text_column(hf_dataset: Any) -> str | None:
    cols = set(getattr(hf_dataset, "column_names", []) or [])
    for col in TEXT_COLUMNS:
        if col in cols:
            return col
    return None

def _extract_hf_records(
    hf_dataset: Any,
    source_name: str,
    forbidden_norm_texts: set[str],
    normalize_target: bool = True,
) -> tuple[list[SampleRef], int]:
    text_col = _resolve_text_column(hf_dataset)
    if text_col is None or "audio" not in (hf_dataset.column_names or []):
        raise ValueError(
            f"Dataset '{source_name}' missing required 'audio' or text column "
            f"(found: {hf_dataset.column_names})."
        )

    raw_texts = hf_dataset[text_col]
    records: list[SampleRef] = []
    skipped_leak = 0
    for idx, raw in enumerate(raw_texts):
        if not isinstance(raw, str) or not raw.strip():
            continue
        clean = normalize_urdu_target(raw) if normalize_target else raw.strip()
        if not clean:
            continue
        if forbidden_norm_texts and (
            normalize_urdu_for_wer(clean) in forbidden_norm_texts
            or normalize_urdu_for_wer(clean).lower() in forbidden_norm_texts
        ):
            skipped_leak += 1
            continue
        records.append(
            SampleRef(
                source=source_name,
                text=clean,
                char_len=len(clean),
                hf_dataset=hf_dataset,
                row_idx=idx,
            )
        )
    return records, skipped_leak

def _load_unified_records(forbidden_norm_texts: set[str]) -> tuple[list[SampleRef], int]:
    snap = Path(
        load_hf_resource(
            snapshot_download,
            "abidanoaman/unified-urdu-speech-asr",
            repo_type="dataset",
            allow_patterns=["train/*"],
        )
    )
    meta_csv = snap / "train" / "metadata.csv"
    if not meta_csv.is_file():
        raise RuntimeError(f"Expected metadata.csv missing at: {meta_csv}")

    records: list[SampleRef] = []
    skipped_leak = 0
    with meta_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            lower_row = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
            raw_text = ""
            for col in TEXT_COLUMNS:
                val = lower_row.get(col)
                if isinstance(val, str) and val.strip():
                    raw_text = val.strip()
                    break
            if not raw_text:
                continue

            clean = normalize_urdu_target(raw_text)
            if not clean:
                continue
            if forbidden_norm_texts and (
                normalize_urdu_for_wer(clean) in forbidden_norm_texts
                or normalize_urdu_for_wer(clean).lower() in forbidden_norm_texts
            ):
                skipped_leak += 1
                continue

            audio_rel = ""
            for key in ("audio", "file_name", "path"):
                val = lower_row.get(key)
                if isinstance(val, str) and val.strip():
                    audio_rel = val.strip()
                    break
            if not audio_rel:
                continue

            wav_path = snap / "train" / audio_rel
            if not wav_path.is_file():
                wav_path = snap / audio_rel
            if not wav_path.is_file():
                continue

            records.append(
                SampleRef(
                    source="unified",
                    text=clean,
                    char_len=len(clean),
                    wav_path=wav_path,
                )
            )

    return records, skipped_leak

def _resolve_jsonl_audio_path(
    entry: dict[str, Any],
    jsonl_dir: Path,
    snap_root: Path,
) -> Path | None:
    candidates: list[Path] = []
    for key in AUDIO_KEYS:
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            rel = Path(val.strip())
            candidates.extend(
                [
                    jsonl_dir / "audio" / rel.name,
                    jsonl_dir / rel,
                    snap_root / rel,
                ]
            )
            break

    if not candidates:
        for id_key in ("id", "utt_id", "segment_id", "filename"):
            val = entry.get(id_key)
            if isinstance(val, str) and val.strip():
                stem = val.strip()
                fname = stem if stem.lower().endswith(".wav") else f"{stem}.wav"
                candidates.extend([jsonl_dir / "audio" / fname, jsonl_dir / fname])
                break

    for path in candidates:
        if path.is_file():
            return path
    return None

def _scan_urduspeech_dir(
    root_dir: Path,
    snap_root: Path,
    source_name: str,
    forbidden_norm_texts: set[str],
    max_audio_sec: float,
    allow_code_switch: bool = False,
    min_confidence: float = 0.9,
    min_audio_sec: float = 0.1,
    normalize_target: bool = True,
    require_urdu_script: bool = False,
    exclude_path_substrings: tuple[str, ...] = (),
    verify_wav_duration: bool = False,
    forbidden_wav_names: set[str] | None = None,
) -> tuple[list[SampleRef], int]:
    import soundfile as sf
    if not root_dir.is_dir():
        return [], 0

    def _is_excluded_path(p: Path) -> bool:
        low = str(p).lower()
        return any(sub in low for sub in exclude_path_substrings)

    jsonl_files = sorted(
        p for p in root_dir.rglob("*_final_transcription.jsonl") if not _is_excluded_path(p)
    )
    if not jsonl_files:
        jsonl_files = sorted(
            p
            for p in root_dir.rglob("*.jsonl")
            if "paralinguistic" not in p.name.lower() and not _is_excluded_path(p)
        )
    delim_files: list[Path] = []
    if not jsonl_files:
        delim_files = sorted(
            p
            for p in list(root_dir.rglob("*.tsv")) + list(root_dir.rglob("*.csv"))
            if "paralinguistic" not in p.name.lower() and not _is_excluded_path(p)
        )

    records: list[SampleRef] = []
    skipped_leak = 0
    seen_paths: set[Path] = set()

    def _consume_entry(raw_entry: dict[str, Any], manifest_dir: Path) -> None:
        import soundfile as sf
        nonlocal skipped_leak
        entry = {str(k).strip().lower(): v for k, v in raw_entry.items() if k is not None}

        conf = entry.get("confidence_score")
        if conf is not None and min_confidence > 0.0:
            try:
                if float(conf) < min_confidence:
                    return
            except (TypeError, ValueError):
                pass

        dur = entry.get("duration_seconds")
        if dur is None:
            dur = entry.get("duration")
        dur_checked = False
        if dur is not None:
            try:
                dur_f = float(dur)
                dur_checked = True
                if dur_f < min_audio_sec or dur_f > max_audio_sec:
                    return
            except (TypeError, ValueError):
                pass

        raw_text = ""
        for key in TEXT_COLUMNS + ("urdu_text", "content", "label"):
            val = entry.get(key)
            if isinstance(val, str) and val.strip():
                raw_text = val.strip()
                break
        if not raw_text:
            return

        clean = normalize_urdu_target(raw_text) if normalize_target else raw_text.strip()
        if not clean:
            return
        if require_urdu_script and not _URDU_CHAR_RE.search(clean):
            return
        if not allow_code_switch and _LATIN_RE.search(clean):
            return
        if forbidden_norm_texts:
            norm_c = normalize_urdu_for_wer(clean)
            if norm_c in forbidden_norm_texts or norm_c.lower() in forbidden_norm_texts:
                skipped_leak += 1
                return

        wav_path = _resolve_jsonl_audio_path(entry, manifest_dir, snap_root)
        if wav_path is None or _is_excluded_path(wav_path):
            return
        if forbidden_wav_names and wav_path.name.lower() in forbidden_wav_names:
            skipped_leak += 1
            return
        if verify_wav_duration or not dur_checked:
            try:
                actual_dur = float(sf.info(str(wav_path)).duration)
                if actual_dur < min_audio_sec or actual_dur > max_audio_sec:
                    return
            except Exception:
                if verify_wav_duration:
                    return
        resolved_wav = wav_path.resolve()
        if resolved_wav in seen_paths:
            return
        seen_paths.add(resolved_wav)

        records.append(
            SampleRef(
                source=source_name,
                text=clean,
                char_len=len(clean),
                wav_path=wav_path,
            )
        )

    for jf in jsonl_files:
        with jf.open("r", encoding="utf-8-sig") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw_entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(raw_entry, dict):
                    _consume_entry(raw_entry, jf.parent)

    for df in delim_files:
        sep = "\t" if df.suffix.lower() == ".tsv" else ","
        with df.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh, delimiter=sep):
                if isinstance(row, dict):
                    _consume_entry(row, df.parent)

    return records, skipped_leak

def _snapshot_download_windows_safe(
    repo_id: str,
    allow_patterns: list[str],
    repo_type: str = "dataset",
    max_attempts: int = 4,
) -> str:
    worker_schedule = (4, 1, 1, 1)
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        workers = worker_schedule[min(attempt - 1, len(worker_schedule) - 1)]
        try:
            return str(
                load_hf_resource(
                    snapshot_download,
                    repo_id,
                    repo_type=repo_type,
                    allow_patterns=allow_patterns,
                    max_workers=workers,
                )
            )
        except (FileNotFoundError, PermissionError, OSError) as exc:
            last_exc = exc
            if attempt >= max_attempts:
                break
            print(
                f"[Dataset Warn] Windows HF cache race on '{repo_id}' "
                f"(attempt {attempt}/{max_attempts}, workers={workers}): {exc}\n"
                f"  -> Retrying cleanly with max_workers=1 (resumes already-cached files)..."
            )
            time.sleep(2.0 * attempt)
    assert last_exc is not None
    raise last_exc

def _load_urduspeech_records(
    forbidden_norm_texts: set[str],
    max_audio_sec: float,
    include_us_cs: bool = False,
    allow_code_switch: bool = False,
    min_confidence: float = 0.9,
    forbidden_wav_names: set[str] | None = None,
) -> tuple[list[SampleRef], int]:
    patterns = ["corpus/US-Std/**"]
    if include_us_cs:
        patterns.append("corpus/US-CS/**")
    print(f"[Dataset] Downloading ASLP-lab/UrduSpeech ({', '.join(patterns)}) into local cache...")
    snap_dir = _snapshot_download_windows_safe(
        "ASLP-lab/UrduSpeech",
        allow_patterns=patterns,
        repo_type="dataset",
    )
    snap_root = Path(snap_dir)
    records: list[SampleRef] = []
    skipped_leak = 0

    std_recs, std_leak = _scan_urduspeech_dir(
        snap_root / "corpus" / "US-Std",
        snap_root=snap_root,
        source_name="urduspeech_std",
        forbidden_norm_texts=forbidden_norm_texts,
        max_audio_sec=max_audio_sec,
        allow_code_switch=allow_code_switch,
        min_confidence=min_confidence,
        exclude_path_substrings=("engpk",),
        forbidden_wav_names=forbidden_wav_names,
    )
    records.extend(std_recs)
    skipped_leak += std_leak

    if include_us_cs:
        cs_recs, cs_leak = _scan_urduspeech_dir(
            snap_root / "corpus" / "US-CS",
            snap_root=snap_root,
            source_name="urduspeech_cs",
            forbidden_norm_texts=forbidden_norm_texts,
            max_audio_sec=max_audio_sec,
            allow_code_switch=True,
            min_confidence=min_confidence,
            exclude_path_substrings=("engpk",),
            forbidden_wav_names=forbidden_wav_names,
        )
        records.extend(cs_recs)
        skipped_leak += cs_leak
        print(
            f"  -> UrduSpeech breakdown: US-Std={len(std_recs)}, US-CS={len(cs_recs)} "
            f"(filtered_leak={skipped_leak})"
        )

    if not records:
        raise RuntimeError(f"No valid transcription entries found inside UrduSpeech snapshot: {snap_root}")
    return records, skipped_leak

def load_urduspeech_benchmark_records(
    max_audio_sec: float = 30.0,
) -> list[SampleRef]:
    patterns = ["benchmark/US-benchmark-Std/**", "benchmark/US-benchmark-CS/**"]
    print(f"[Dataset] Downloading ASLP-lab/UrduSpeech ({', '.join(patterns)}) into local cache...")
    snap_dir = _snapshot_download_windows_safe(
        "ASLP-lab/UrduSpeech",
        allow_patterns=patterns,
        repo_type="dataset",
    )
    snap_root = Path(snap_dir)
    recs: list[SampleRef] = []
    for sub_name, src_tag in (("US-benchmark-Std", "urduspeech_bench_std"), ("US-benchmark-CS", "urduspeech_bench_cs")):
        sub_dir = snap_root / "benchmark" / sub_name
        if sub_dir.is_dir():
            sub_recs, _ = _scan_urduspeech_dir(
                sub_dir,
                snap_root=snap_root,
                source_name=src_tag,
                forbidden_norm_texts=set(),
                max_audio_sec=max_audio_sec,
                allow_code_switch=True,
                min_confidence=0.0,
                min_audio_sec=0.1,
                normalize_target=False,
                require_urdu_script=True,
                exclude_path_substrings=("engpk",),
                verify_wav_duration=True,
            )
            recs.extend(sub_recs)
    if not recs and (snap_root / "benchmark").is_dir():
        recs, _ = _scan_urduspeech_dir(
            snap_root / "benchmark",
            snap_root=snap_root,
            source_name="urduspeech_benchmark",
            forbidden_norm_texts=set(),
            max_audio_sec=max_audio_sec,
            allow_code_switch=True,
            min_confidence=0.0,
            min_audio_sec=0.1,
            normalize_target=False,
            require_urdu_script=True,
            exclude_path_substrings=("engpk",),
            verify_wav_duration=True,
        )
    print(f"[Dataset] UrduSpeech gold Urdu+CS benchmark examples (<= {max_audio_sec:.0f}s, no EngPk): {len(recs)}")
    return recs

def _load_source_records(
    source_name: str,
    forbidden_norm_texts: set[str],
    max_audio_sec: float,
) -> tuple[list[SampleRef], int]:
    from datasets import Audio
    from datasets import load_dataset
    key = source_name.strip().lower()
    if key == "fleurs":
        ds = load_hf_resource(load_dataset, "google/fleurs", name="ur_pk", split="train")
        ds = ds.cast_column("audio", Audio(decode=False))
        return _extract_hf_records(ds, "fleurs", forbidden_norm_texts)

    if key == "unified":
        return _load_unified_records(forbidden_norm_texts)

    if key == "urduspeech":
        return _load_urduspeech_records(forbidden_norm_texts, max_audio_sec=max_audio_sec)

    raise ValueError(
        f"Unsupported dataset source '{source_name}'. "
        "Choose from: fleurs, unified, urduspeech."
    )

def _collect_fleurs_eval_texts() -> set[str]:
    from datasets import load_dataset
    forbidden: set[str] = set()
    for split in ("validation", "test"):
        ds = load_hf_resource(load_dataset, "google/fleurs", name="ur_pk", split=split)
        col = _resolve_text_column(ds)
        if col:
            for raw in ds[col]:
                if isinstance(raw, str):
                    norm = normalize_urdu_for_wer(raw)
                    if norm:
                        forbidden.add(norm)
    return forbidden

class UrduSpeechAlignmentDataset(Dataset):

    def __init__(
        self,
        records: list[SampleRef],
        max_audio_sec: float = 20.0,
        skip_long: bool = True,
    ) -> None:
        self.records = records
        self.max_audio_sec = float(max_audio_sec)
        self.max_samples = int(max_audio_sec * 16000)
        self.skip_long = bool(skip_long)
        self._bad_indices: set[int] = set()
        self._fallback_rng = random.Random(1337)
        self._warned_decode_error = False

    def __len__(self) -> int:
        return len(self.records)

    def _duration_in_range(self, source: Any) -> bool:
        import soundfile as sf
        try:
            info = sf.info(source)
            return 0.1 <= float(info.duration) <= self.max_audio_sec
        except Exception:
            return True

    def _decode_record(self, rec: SampleRef, check_duration: bool = False) -> np.ndarray | None:
        if rec.wav_path is not None:
            if check_duration and not self._duration_in_range(str(rec.wav_path)):
                return None
            return load_audio_16k(audio_path=rec.wav_path)

        row = rec.hf_dataset[rec.row_idx]
        audio_path, audio_bytes = _extract_audio_bytes_or_path(row["audio"])
        if check_duration:
            src: Any = io.BytesIO(audio_bytes) if audio_bytes is not None else str(audio_path)
            if not self._duration_in_range(src):
                return None
        return load_audio_16k(audio_path=audio_path, audio_bytes=audio_bytes)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, str]:
        if not self.skip_long:
            rec = self.records[idx]
            wav = self._decode_record(rec, check_duration=False)
            assert wav is not None
            return wav[: self.max_samples], rec.text

        total = len(self.records)
        max_attempts = min(total, 64)
        candidates: list[int] = [(idx + offset) % total for offset in range(min(12, total))]
        while len(candidates) < max_attempts:
            candidates.append(self._fallback_rng.randrange(total))

        for c_idx in candidates:
            if c_idx in self._bad_indices:
                continue
            rec = self.records[c_idx]
            try:
                wav = self._decode_record(rec, check_duration=True)
                if wav is None or len(wav) < 1600 or len(wav) > self.max_samples:
                    self._bad_indices.add(c_idx)
                    continue
                return wav, rec.text
            except Exception as exc:
                self._bad_indices.add(c_idx)
                if not self._warned_decode_error:
                    print(
                        f"[Dataset Warn] Skipping unreadable sample ({rec.source}, "
                        f"idx={c_idx}): {exc}"
                    )
                    self._warned_decode_error = True
                continue

        raise RuntimeError(
            f"Failed to find valid audio sample in {max_attempts} attempts starting at idx={idx}."
        )

class LengthBucketBatchSampler(Sampler[list[int]]):

    def __init__(
        self,
        char_lengths: list[int],
        batch_size: int,
        seed: int = 42,
        mega_mult: int = 40,
    ) -> None:
        self.char_lengths = char_lengths
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.mega_mult = max(4, int(mega_mult))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return (len(self.char_lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.char_lengths)))
        rng.shuffle(indices)

        mega_size = self.batch_size * self.mega_mult
        batches: list[list[int]] = []
        for start in range(0, len(indices), mega_size):
            mega = indices[start : start + mega_size]
            mega.sort(key=lambda i: self.char_lengths[i], reverse=True)
            for b_start in range(0, len(mega), self.batch_size):
                batches.append(mega[b_start : b_start + self.batch_size])

        rng.shuffle(batches)
        for batch in batches:
            yield batch

def build_fleurs_eval_dataset(
    split: str = "validation",
    max_audio_sec: float = 30.0,
    max_samples: int | None = None,
) -> UrduSpeechAlignmentDataset:
    from datasets import Audio
    from datasets import load_dataset
    print(f"[Dataset] Loading google/fleurs (ur_pk, {split})...")
    ds = load_hf_resource(load_dataset, "google/fleurs", name="ur_pk", split=split)
    ds = ds.cast_column("audio", Audio(decode=False))
    if max_samples is not None and max_samples > 0:
        ds = ds.select(range(min(int(max_samples), len(ds))))

    records, _ = _extract_hf_records(
        ds,
        source_name=f"fleurs_{split}",
        forbidden_norm_texts=set(),
        normalize_target=False,
    )
    print(f"[Dataset] {split} examples: {len(records)}")
    return UrduSpeechAlignmentDataset(
        records,
        max_audio_sec=max_audio_sec,
        skip_long=False,
    )

def collate_speech_batch(
    batch: list[tuple[np.ndarray, str]],
) -> tuple[list[np.ndarray], list[str]]:
    waveforms = [item[0] for item in batch]
    texts = [item[1] for item in batch]
    return waveforms, texts

def _split_urduspeech_benchmark(
    bench_recs: list[SampleRef],
    val_n: int,
    test_n: int,
) -> tuple[list[tuple[np.ndarray, str]], list[tuple[np.ndarray, str]]]:
    if not bench_recs:
        return [], []
    bench_rng = random.Random(2026)
    b_copy = list(bench_recs)
    bench_rng.shuffle(b_copy)
    mid = len(b_copy) // 2
    b_val_ds = UrduSpeechAlignmentDataset(b_copy[:mid], max_audio_sec=30.0, skip_long=False)
    b_tst_ds = UrduSpeechAlignmentDataset(b_copy[mid:], max_audio_sec=30.0, skip_long=False)
    n_bv = min(int(val_n), len(b_val_ds))
    n_bt = min(int(test_n), len(b_tst_ds))
    val_items = [b_val_ds[int(i)] for i in np.linspace(0, len(b_val_ds) - 1, n_bv, dtype=int)] if n_bv else []
    tst_items = [b_tst_ds[int(i)] for i in np.linspace(0, len(b_tst_ds) - 1, n_bt, dtype=int)] if n_bt else []
    return val_items, tst_items

def _build_training_records(
    max_audio_sec: float,
    max_urduspeech_per_subset: int,
    fleurs_repeat: int,
    min_confidence: float,
    seed: int,
) -> tuple[list[SampleRef], list[SampleRef]]:
    rng = random.Random(seed)
    forbidden: set[str] = {t.lower() for t in _collect_fleurs_eval_texts()}

    bench_recs: list[SampleRef] = []
    forbidden_wavs: set[str] = set()
    try:
        bench_recs = load_urduspeech_benchmark_records(max_audio_sec=30.0)
        for rec in bench_recs:
            norm = normalize_urdu_for_wer(rec.text).lower()
            if norm:
                forbidden.add(norm)
            if rec.wav_path is not None:
                forbidden_wavs.add(rec.wav_path.name.lower())
    except Exception as exc:
        print(f"[Dataset Warn] Could not load ASLP-lab/UrduSpeech benchmark/: {exc}")

    print(
        f"[Dataset] Total anti-leak forbidden normalized texts: {len(forbidden)} "
        f"| forbidden benchmark wavs: {len(forbidden_wavs)}"
    )

    us_recs, us_leaked = _load_urduspeech_records(
        forbidden_norm_texts=forbidden,
        max_audio_sec=max_audio_sec,
        include_us_cs=True,
        allow_code_switch=True,
        min_confidence=min_confidence,
        forbidden_wav_names=forbidden_wavs,
    )
    us_std = [r for r in us_recs if r.source == "urduspeech_std"]
    us_cs = [r for r in us_recs if r.source == "urduspeech_cs"]
    if max_urduspeech_per_subset > 0:
        if len(us_std) > max_urduspeech_per_subset:
            us_std = rng.sample(us_std, max_urduspeech_per_subset)
        if len(us_cs) > max_urduspeech_per_subset:
            us_cs = rng.sample(us_cs, max_urduspeech_per_subset)

    fleurs_recs, f_leaked = _load_source_records("fleurs", forbidden, max_audio_sec=max_audio_sec)
    unified_recs, u_leaked = _load_source_records("unified", forbidden, max_audio_sec=max_audio_sec)

    fleurs_scaled = fleurs_recs * max(1, int(fleurs_repeat))
    all_recs = us_std + us_cs + fleurs_scaled + unified_recs
    rng.shuffle(all_recs)
    print(
        f"[Dataset] v3 ASR Train Mix: total={len(all_recs)} | "
        f"US-Std={len(us_std)}, US-CS={len(us_cs)}, FLEURS({fleurs_repeat}x)={len(fleurs_scaled)}, "
        f"unified={len(unified_recs)} | anti_leak_skipped={us_leaked + f_leaked + u_leaked}"
    )
    return all_recs, bench_recs

def _strip_filler_labels(records: list[SampleRef]) -> tuple[list[SampleRef], dict[str, Any], list[dict[str, str]]]:
    import dataclasses

    out: list[SampleRef] = []
    changed = dropped = 0
    by_source: dict[str, int] = {}
    examples: list[dict[str, str]] = []
    for rec in records:
        new_t = strip_fillers(rec.text)
        if new_t == rec.text.strip():
            out.append(rec)
            continue
        if not new_t:
            dropped += 1
            continue
        changed += 1
        by_source[rec.source] = by_source.get(rec.source, 0) + 1
        if len(examples) < 300:
            examples.append({"source": rec.source, "before": rec.text, "after": new_t})
        out.append(dataclasses.replace(rec, text=new_t, char_len=len(new_t)))
    stats = {"total": len(records), "changed": changed, "dropped_all_filler": dropped, "changed_by_source": by_source}
    print(f"[Fillers] Cleaned training labels: changed={changed}, dropped={dropped} of {len(records)} | by source={by_source}")
    return out, stats, examples

def _drop_non_urdu_script(records: list[SampleRef]) -> tuple[list[SampleRef], dict[str, Any]]:
    kept = [r for r in records if not has_non_urdu_script(r.text)]
    by_source: dict[str, int] = {}
    for r in records:
        if has_non_urdu_script(r.text):
            by_source[r.source] = by_source.get(r.source, 0) + 1
    stats = {"total": len(records), "dropped": len(records) - len(kept), "dropped_by_source": by_source}
    print(f"[Script] Dropped {stats['dropped']} of {len(records)} training labels with non-Urdu Indic script | by source={by_source}")
    return kept, stats
