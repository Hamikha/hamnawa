from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import argparse
import gc
import json
import numpy as np
from hamnawa.ears.decode import _load_model
import random
import re


DEFAULT_MODELS = (
    "turbo=openai/whisper-large-v3-turbo",
    "large_v3=openai/whisper-large-v3",
    "ours_v3=checkpoints/v3_whisper_turbo_urdu/merged_best",
)

OPTIONAL_MODELS = ("ours_v3b=checkpoints/v3b_whisper_turbo_urdu/merged_best",)

SPEECH_SETS = ("fleurs", "bench", "live")

NONSPEECH_SETS = ("nonspeech", "realnoise", "vocal")

ESC50_MANIFEST = Path("nonspeech_eval") / "esc50" / "manifest.csv"

VOCALSOUND_TEST_MANIFEST = Path("vocalsound") / "test.csv"

_LATIN_RE = re.compile(r"[A-Za-z]")

_PLACEHOLDER = "<<FIX>>"

try:
    from rapidfuzz.distance import Levenshtein as _RFLev

    def _edit_distance(a: Any, b: Any) -> int:
        return int(_RFLev.distance(a, b))

except Exception:

    def _edit_distance(a: Any, b: Any) -> int:
        a, b = list(a), list(b)
        if len(a) < len(b):
            a, b = b, a
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i] + [0] * len(b)
            for j, cb in enumerate(b, 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            prev = cur
        return prev[-1]

def _lower_ascii(s: str) -> str:
    return "".join(ch.lower() if "A" <= ch <= "Z" else ch for ch in s)

def utterance_counts(ref: str, hyp: str, normalize: Any) -> dict[str, int]:
    r_raw, h_raw = str(ref or "").strip(), str(hyp or "").strip()
    r_n, h_n = _lower_ascii(normalize(r_raw)), _lower_ascii(normalize(h_raw))
    r_ns, h_ns = re.sub(r"[\s‌]+", "", r_n), re.sub(r"[\s‌]+", "", h_n)
    r_w, h_w = r_n.split(), h_n.split()
    rr_w, hr_w = r_raw.split(), h_raw.split()
    return {
        "w_err": _edit_distance(r_w, h_w), "w_n": len(r_w),
        "c_err": _edit_distance(r_n, h_n), "c_n": len(r_n),
        "ns_err": _edit_distance(r_ns, h_ns), "ns_n": len(r_ns),
        "raw_w_err": _edit_distance(rr_w, hr_w), "raw_w_n": len(rr_w),
    }

def corpus_rate(err: np.ndarray, n: np.ndarray) -> float | None:
    tot = float(np.sum(n))
    return None if tot <= 0 else round(100.0 * float(np.sum(err)) / tot, 2)

def bootstrap_ci(err: np.ndarray, n: np.ndarray, b: int = 2000, seed: int = 1234) -> tuple[float, float] | None:
    m = len(err)
    if m < 2 or float(np.sum(n)) <= 0:
        return None
    idx = np.random.default_rng(seed).integers(0, m, size=(b, m))
    rates = 100.0 * err[idx].sum(axis=1) / np.maximum(n[idx].sum(axis=1), 1)
    return round(float(np.percentile(rates, 2.5)), 2), round(float(np.percentile(rates, 97.5)), 2)

def paired_delta(
    err_a: np.ndarray, err_b: np.ndarray, n: np.ndarray, b: int = 2000, seed: int = 4321
) -> dict[str, float] | None:
    m = len(n)
    if m < 2 or float(np.sum(n)) <= 0:
        return None
    idx = np.random.default_rng(seed).integers(0, m, size=(b, m))
    den = np.maximum(n[idx].sum(axis=1), 1)
    d = 100.0 * (err_a[idx].sum(axis=1) - err_b[idx].sum(axis=1)) / den
    point = 100.0 * (float(err_a.sum()) - float(err_b.sum())) / max(float(n.sum()), 1.0)
    return {
        "delta_pp": round(point, 2),
        "ci_lo": round(float(np.percentile(d, 2.5)), 2),
        "ci_hi": round(float(np.percentile(d, 97.5)), 2),
        "p_a_better": round(float(np.mean(d < 0.0)), 4),
    }

def _asks_repeat_pct(recs: list[dict[str, Any]], repeat_fn: Any) -> float | None:
    if repeat_fn is None or not recs or not any("reject_reason" in r for r in recs):
        return None
    n = sum(1 for r in recs if r.get("rejected") and repeat_fn(r.get("reject_reason"), r.get("raw_hyp"), r.get("speech_sec")))
    return round(100.0 * n / len(recs), 2)

def summarize_speech(recs: list[dict[str, Any]], b: int, repeat_fn: Any = None) -> dict[str, Any]:
    valid = [r for r in recs if r["counts"]["w_n"] > 0]
    if not valid:
        return {"n": 0}
    out: dict[str, Any] = {"n": len(valid)}
    for key, (e, n) in {"wer": ("w_err", "w_n"), "cer": ("c_err", "c_n"), "cer_nospace": ("ns_err", "ns_n"),
                        "raw_wer": ("raw_w_err", "raw_w_n")}.items():
        ea = np.array([r["counts"][e] for r in valid], dtype=np.float64)
        na = np.array([r["counts"][n] for r in valid], dtype=np.float64)
        out[key] = corpus_rate(ea, na)
        if key != "raw_wer":
            out[key + "_ci95"] = bootstrap_ci(ea, na, b=b)
    out["empty_output_pct"] = round(100.0 * sum(1 for r in valid if not r["hyp"].strip()) / len(valid), 2)
    out["latin_script_output_pct"] = round(100.0 * sum(1 for r in valid if _LATIN_RE.search(r["hyp"])) / len(valid), 2)
    if any("hit_cap" in r for r in valid):
        out["hit_token_cap_pct"] = round(100.0 * sum(1 for r in valid if r.get("hit_cap")) / len(valid), 2)
    ar = _asks_repeat_pct(valid, repeat_fn)
    if ar is not None:
        out["asks_repeat_pct"] = ar
    return out

def summarize_nonspeech(recs: list[dict[str, Any]], strip_fn: Any, repeat_fn: Any = None) -> dict[str, Any]:
    if not recs:
        return {"n": 0}
    halluc = [r for r in recs if strip_fn(r["hyp"])]
    by_kind: dict[str, list[int]] = {}
    for r in recs:
        by_kind.setdefault(r.get("subset", "?"), []).append(1 if strip_fn(r["hyp"]) else 0)
    out = {
        "n": len(recs),
        "hallucination_pct": round(100.0 * len(halluc) / len(recs), 2),
        "by_kind_pct": {k: round(100.0 * float(np.mean(v)), 1) for k, v in sorted(by_kind.items())},
        "examples": [r["hyp"][:120] for r in halluc[:8]],
    }
    ar = _asks_repeat_pct(recs, repeat_fn)
    if ar is not None:
        out["asks_repeat_pct"] = ar
    return out

def gate_sweep(
    speech_recs: list[dict[str, Any]], nonspeech_recs: list[dict[str, Any]], strip_fn: Any
) -> list[dict[str, float]]:
    sp = [r for r in speech_recs if str(r.get("ref", "")).strip()]
    ns = list(nonspeech_recs)
    if not ns:
        return []

    def _low(r: dict[str, Any], thr: float) -> bool:
        return r.get("avg_logprob") is not None and r["avg_logprob"] < thr

    rows = []
    for thr in (-0.3, -0.4, -0.5, -0.6, -0.7, -0.8, -0.9, -1.0, -1.2, -1.4, -1.6, -2.0):
        frr = 100.0 * float(np.mean([(not strip_fn(r["hyp"])) or _low(r, thr) for r in sp])) if sp else None
        hal = 100.0 * float(np.mean([bool(strip_fn(r["hyp"])) and not _low(r, thr) for r in ns]))
        rows.append({"min_avg_logprob": thr, "false_reject_pct": None if frr is None else round(frr, 2),
                     "hallucination_pct": round(hal, 2)})
    return rows

def latency_summary(lat: list[tuple[float, int]]) -> dict[str, Any]:
    if not lat:
        return {}
    ms = np.array([x[0] for x in lat], dtype=np.float64)
    ch = np.array([x[1] for x in lat], dtype=np.float64)
    out = {"n": len(ms), "p50_ms": round(float(np.median(ms)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1),
           "max_ms": round(float(ms.max()), 1)}
    if len(ms) >= 5 and float(np.std(ch)) > 0:
        slope, icpt = np.polyfit(ch, ms, 1)
        out["fit_ms"] = f"{icpt:.1f} + {slope:.2f} * output_chars"
    return out

def _fmt(v: Any, ci: Any = None) -> str:
    if v is None:
        return "—"
    return f"{v:.2f}" + (f" [{ci[0]:.1f}, {ci[1]:.1f}]" if ci else "")

def render_markdown(summary: dict[str, Any], ref_model: str) -> str:
    models = list(summary["models"].keys())
    lines = [f"# Qalb-Omni v3 ASR Evaluation Suite — {summary['created']}", "",
             "Corpus-level rates in %, 95% bootstrap CI in brackets. Same items for every model.", "",
             "| Model | FLEURS WER | FLEURS CER | FLEURS nsCER | Bench WER | Bench CER | Std WER | CS WER | Live WER | Non-speech halluc. | Latency p50 / p95 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        s = summary["models"][m]
        f, bb, lv = s.get("fleurs", {}), s.get("bench", {}), s.get("live", {})
        ns, lat = s.get("nonspeech", {}), s.get("latency", {})
        lines.append(
            f"| {m} | {_fmt(f.get('wer'), f.get('wer_ci95'))} | {_fmt(f.get('cer'), f.get('cer_ci95'))} | "
            f"{_fmt(f.get('cer_nospace'))} | {_fmt(bb.get('wer'), bb.get('wer_ci95'))} | {_fmt(bb.get('cer'), bb.get('cer_ci95'))} | "
            f"{_fmt(s.get('bench_std', {}).get('wer'))} | {_fmt(s.get('bench_cs', {}).get('wer'))} | "
            f"{_fmt(lv.get('wer'), lv.get('wer_ci95'))} | {_fmt(ns.get('hallucination_pct'))} | "
            f"{lat.get('p50_ms', '—')} / {lat.get('p95_ms', '—')} ms |"
        )
    lines += ["", f"## Paired deltas vs `{ref_model}` (negative = better; P = bootstrap P(better))", "",
              "| Model | Set | ΔWER pp [CI] | P(better) | ΔCER pp [CI] | P(better) |", "|---|---|---|---|---|---|"]
    for m, per in summary.get("paired_vs_ref", {}).items():
        for set_name, d in per.items():
            w, c = d.get("wer"), d.get("cer")
            if not w or not c:
                continue
            lines.append(f"| {m} | {set_name} | {w['delta_pp']:+.2f} [{w['ci_lo']:+.2f}, {w['ci_hi']:+.2f}] | {w['p_a_better']:.3f} | "
                         f"{c['delta_pp']:+.2f} [{c['ci_lo']:+.2f}, {c['ci_hi']:+.2f}] | {c['p_a_better']:.3f} |")
    lines += ["", "## Diagnostics", "",
              "Speech dropped = real speech whose final text is empty (front-end reject, or the model chose to output nothing).",
              "Asks to repeat = share of real speech where serving says 'please repeat' (+fe only).",
              "Token cap = decode hit max_new_tokens before <|endoftext|> (text cut off at the end).", "",
              "| Model | Speech dropped % | Asks to repeat % (speech) | FLEURS empty % | Bench token cap % | Bench Latin-script output % | Non-speech halluc. % by kind |",
              "|---|---|---|---|---|---|---|"]
    for m in models:
        s = summary["models"][m]
        f, bb, ns = s.get("fleurs", {}), s.get("bench", {}), s.get("nonspeech", {})
        kinds = " · ".join(f"{k} {v:.0f}" for k, v in (ns.get("by_kind_pct") or {}).items())
        lines.append(f"| {m} | {_fmt(s.get('speech_dropped_pct'))} | {_fmt(s.get('speech_asks_repeat_pct'))} | "
                     f"{_fmt(f.get('empty_output_pct'))} | "
                     f"{_fmt(bb.get('hit_token_cap_pct'))} | {_fmt(bb.get('latin_script_output_pct'))} | {kinds or '—'} |")
    ex_lines = []
    for m in models:
        ex = (summary["models"][m].get("nonspeech") or {}).get("examples") or []
        if ex:
            ex_lines.append(f"- `{m}`: " + "  /  ".join(str(e).replace("|", "¦").replace("\n", " ") for e in ex[:4]))
    if ex_lines:
        lines += ["", "## What each model wrote on non-speech clips (first examples)", ""] + ex_lines
    real_sets = (("realnoise", "ESC-50", "Real-world non-speech: ESC-50 ({n} clips never seen in training)"),
                 ("vocal", "VocalSound", "Human vocal sounds: VocalSound test speakers ({n} clips; v4 trains on other speakers)"))
    for key, short, title in real_sets:
        rn = [(m, summary["models"][m][key]) for m in models if (summary["models"][m].get(key) or {}).get("n")]
        if not rn:
            continue
        groups = sorted({g for _, s in rn for g in (s.get("by_kind_pct") or {})})
        lines += ["", "## " + title.format(n=rn[0][1]["n"]), "",
                  "Hallucination = any text reaches the brain (the assistant would answer). Asks to repeat = serving "
                  "says 'please repeat' instead of staying silent (+fe only).", "",
                  "| Model | Hallucination % | Asks to repeat % | " + " | ".join(groups) + " |",
                  "|---|---|---|" + "---|" * len(groups)]
        for m, s in rn:
            bk = s.get("by_kind_pct") or {}
            lines.append(f"| {m} | {_fmt(s.get('hallucination_pct'))} | {_fmt(s.get('asks_repeat_pct'))} | "
                         + " | ".join(_fmt(bk.get(g)) for g in groups) + " |")
        rn_ex = [f"- `{m}`: " + "  /  ".join(str(e).replace("|", "¦").replace("\n", " ") for e in (s.get("examples") or [])[:4])
                 for m, s in rn if s.get("examples")]
        if rn_ex:
            lines += ["", f"What each model wrote on {short} clips (first examples):", ""] + rn_ex

    def _cell(v: Any) -> str:
        return "—" if v is None else str(v)

    for key, label in (("gate_sweep", "synthetic noise"), ("gate_sweep_realnoise", "ESC-50 real noise"),
                       ("gate_sweep_vocal", "VocalSound")):
        for m, rows in summary.get(key, {}).items():
            if not rows:
                continue
            lines += ["", f"## Confidence-gate sweep, {label}: `{m}` (pick the lowest hallucination with false-reject <= 1%)", "",
                      f"| min_avg_logprob | false reject % (speech, empty output = reject) | hallucination % ({label}) |",
                      "|---|---|---|"]
            lines += [f"| {r['min_avg_logprob']} | {_cell(r['false_reject_pct'])} | {r['hallucination_pct']} |" for r in rows]
    return "\n".join(lines) + "\n"

def _project_imports(args: argparse.Namespace) -> dict[str, Any]:
    try:
        from hamnawa.runtime import check_gpu_headroom, configure_local_environment
    except ImportError:
        from hamnawa.runtime import check_gpu_headroom, configure_local_environment
    root = configure_local_environment(args.data_dir, args.cache_dir, args.out_dir)
    try:
        from hamnawa.ears.audio import load_audio_16k, load_hf_resource
        from hamnawa.ears.data import UrduSpeechAlignmentDataset, build_fleurs_eval_dataset, load_urduspeech_benchmark_records
        from hamnawa.text.normalize import compute_urdu_metrics, normalize_urdu_for_wer
        from hamnawa.ears.noise import build_synthetic_nonspeech_eval, slice_real_nonspeech, strip_fillers
        from hamnawa.ears.decode import GateConfig, apply_gate, asks_to_repeat, make_vad, vad_trim, whisper_generate_with_confidence
    except ImportError:
        from hamnawa.ears.audio import load_audio_16k, load_hf_resource
        from hamnawa.ears.data import UrduSpeechAlignmentDataset, build_fleurs_eval_dataset, load_urduspeech_benchmark_records
        from hamnawa.text.normalize import compute_urdu_metrics, normalize_urdu_for_wer
        from hamnawa.ears.noise import build_synthetic_nonspeech_eval, slice_real_nonspeech, strip_fillers
        from hamnawa.ears.decode import GateConfig, apply_gate, asks_to_repeat, make_vad, vad_trim, whisper_generate_with_confidence
    return dict(locals(), PROJECT_ROOT=root)

def _preprocess_live(wav: np.ndarray) -> np.ndarray:
    try:
        from hamnawa.ears.microphone import _preprocess_mic_utterance
    except ImportError:
        from hamnawa.ears.microphone import _preprocess_mic_utterance
    return _preprocess_mic_utterance(wav)

_YES = {"yes", "y", "1", "true", "ok", "done", "ہاں"}

def read_live_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if path.suffix.lower() == ".csv":
        import csv

        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                r = {str(k).strip().lower(): (v or "").strip() for k, v in r.items() if k is not None}
                ref = r.get("transcript", "")
                if r.get("reviewed", "").lower() not in _YES or not ref or _PLACEHOLDER in ref or not r.get("wav"):
                    continue
                rows.append({"id": r.get("id") or r["wav"], "wav": r["wav"], "ref": ref,
                             "heldout": r.get("heldout", "").lower() in _YES})
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ref = str(r.get("ref") or "").strip()
        if r.get("needs_review", False) or not ref or _PLACEHOLDER in ref:
            continue
        rows.append({"id": r.get("id", r["wav"]), "wav": r["wav"], "ref": ref, "heldout": bool(r.get("heldout"))})
    return rows

def _even_pick(n_total: int, n: int) -> list[int]:
    if n <= 0 or n_total <= 0:
        return []
    return [int(i) for i in np.linspace(0, n_total - 1, min(n, n_total), dtype=int)]

def load_eval_sets(P: dict[str, Any], args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    sets: dict[str, list[dict[str, Any]]] = {}
    want = {s.strip() for s in args.sets.split(",") if s.strip()}
    lim = int(args.limit) if args.limit > 0 else 0

    if "fleurs" in want:
        ds = P["build_fleurs_eval_dataset"](split="test", max_audio_sec=30.0)
        idx = _even_pick(len(ds), lim) if lim else list(range(len(ds)))
        items = []
        for i in idx:
            wav, ref = ds[i]
            items.append({"id": f"fleurs_test_{ds.records[i].row_idx}", "wav": wav, "ref": ref, "subset": "fleurs"})
        sets["fleurs"] = items

    if "bench" in want:
        recs = P["load_urduspeech_benchmark_records"](max_audio_sec=30.0)
        b_copy = list(recs)
        random.Random(2026).shuffle(b_copy)
        tst = b_copy[len(b_copy) // 2 :]
        ds = P["UrduSpeechAlignmentDataset"](tst, max_audio_sec=30.0, skip_long=False)
        idx = _even_pick(len(ds), min(int(args.test_bench_n), len(ds)))
        if lim:
            idx = [idx[j] for j in _even_pick(len(idx), lim)]
        items = []
        for i in idx:
            wav, ref = ds[i]
            src = tst[i].source
            subset = "cs" if src.endswith("_cs") else ("std" if src.endswith("_std") else src)
            wid = tst[i].wav_path.name if tst[i].wav_path is not None else f"bench_{i}"
            items.append({"id": wid, "wav": wav, "ref": ref, "subset": subset})
        sets["bench"] = items

    if "live" in want:
        man = Path(args.live_manifest)
        if not man.is_absolute():
            man = (args.data_dir / man.relative_to("data") if man.is_relative_to("data") else P["PROJECT_ROOT"] / man)
        items = []
        if man.is_file():
            for row in read_live_manifest(man):
                wp = Path(row["wav"])
                wp = wp if wp.is_absolute() else P["PROJECT_ROOT"] / wp
                if not wp.is_file():
                    print(f"[Live] Missing WAV, skipped: {wp}")
                    continue
                items.append({"id": row["id"], "wav": _preprocess_live(P["load_audio_16k"](audio_path=wp)),
                              "ref": row["ref"], "subset": "heldout" if row["heldout"] else "dev"})
            if lim:
                items = [items[j] for j in _even_pick(len(items), lim)]
            print(f"[Live] {len(items)} reviewed clips from {man.name}")
        else:
            print(f"[Live] No reviewed live manifest at {man} — skipping live set (optional; see --make-live-template).")
        if items:
            sets["live"] = items

    if "nonspeech" in want:
        n_ns = lim if lim else int(args.nonspeech_n)
        items = [{"id": cid, "wav": w, "ref": "", "subset": kind}
                 for cid, w, kind in P["build_synthetic_nonspeech_eval"](n_ns, seed=20261127)]
        real_dir = args.data_dir / "nonspeech_eval" / "real"
        if real_dir.is_dir():
            rng = np.random.default_rng(99)
            for wp in sorted(real_dir.glob("*.wav")):
                for k, clip in enumerate(P["slice_real_nonspeech"](P["load_audio_16k"](audio_path=wp), rng)):
                    items.append({"id": f"real_{wp.stem}_{k:03d}", "wav": clip, "ref": "", "subset": "real_room_tone"})
        sets["nonspeech"] = items

    if "realnoise" in want:
        man = args.data_dir / ESC50_MANIFEST
        items = []
        if man.is_file():
            import csv

            with man.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            if lim:
                rows = [rows[j] for j in _even_pick(len(rows), lim)]
            for r in rows:
                wp = man.parent / r["wav"]
                if not wp.is_file():
                    print(f"[RealNoise] Missing WAV, skipped: {wp}")
                    continue
                items.append({"id": f"esc50_{r['category']}_{Path(r['wav']).stem}",
                              "wav": P["load_audio_16k"](audio_path=wp), "ref": "", "subset": r["group"]})
            print(f"[RealNoise] {len(items)} ESC-50 clips from {man}")
        else:
            print(f"[RealNoise] No ESC-50 manifest at {man} - skipping (download once: src/v3_fetch_esc50.py).")
        if items:
            sets["realnoise"] = items

    if "vocal" in want:
        man = args.data_dir / VOCALSOUND_TEST_MANIFEST
        items = []
        if man.is_file():
            import csv

            with man.open("r", encoding="utf-8", newline="") as fh:
                rows = sorted(csv.DictReader(fh), key=lambda r: (r["label"], r["wav"]))
            n_take = lim if lim else int(args.vocal_n)
            if 0 < n_take < len(rows):
                rows = [rows[j] for j in _even_pick(len(rows), n_take)]
            for r in rows:
                wp = man.parent / r["wav"]
                if not wp.is_file():
                    print(f"[Vocal] Missing WAV, skipped: {wp}")
                    continue
                items.append({"id": f"vocal_{r['label']}_{Path(r['wav']).stem}",
                              "wav": P["load_audio_16k"](audio_path=wp), "ref": "", "subset": r["label"]})
            print(f"[Vocal] {len(items)} VocalSound test-speaker clips from {man}")
        else:
            print(f"[Vocal] No VocalSound test manifest at {man} - skipping (download once: src/v3_fetch_vocalsound.py).")
        if items:
            sets["vocal"] = items

    for k, v in sets.items():
        extra = ""
        if k == "bench":
            extra = f" (std={sum(1 for x in v if x['subset'] == 'std')}, cs={sum(1 for x in v if x['subset'] == 'cs')})"
        print(f"[Sets] {k}: {len(v)} items{extra}")
    return sets

def run_items(P: dict[str, Any], model: Any, processor: Any, device: Any, dtype: Any, items: list[dict[str, Any]],
              batch_size: int, max_new_tokens: int, vad: Any = None, use_vad: bool = False,
              allow_empty: bool = False) -> list[dict[str, Any]]:
    gate = P["GateConfig"]()
    out: list[dict[str, Any]] = []
    todo: list[tuple[int, np.ndarray, float | None]] = []
    for i, it in enumerate(items):
        if use_vad:
            trimmed, speech_sec = P["vad_trim"](it["wav"], vad)
            todo.append((i, trimmed, speech_sec))
        else:
            todo.append((i, it["wav"], None))
    results: dict[int, tuple[str, float | None, int]] = {}
    runnable = [t for t in todo if t[2] is None or (t[2] >= gate.min_speech_sec and len(t[1]) >= 1600)]
    for s in range(0, len(runnable), max(1, batch_size)):
        chunk = runnable[s : s + batch_size]
        texts, avgs, ntok, _ = P["whisper_generate_with_confidence"](
            model, processor, [c[1] for c in chunk], device, dtype, max_new_tokens=max_new_tokens,
            allow_empty=allow_empty)
        for (i, _, _), t, a, n in zip(chunk, texts, avgs, ntok):
            results[i] = (t, a, n)
    for i, wav, speech_sec in todo:
        it = items[i]
        raw, avg, ntok = results.get(i, ("", None, 0))
        rec = {"id": it["id"], "subset": it["subset"], "ref": it["ref"], "raw_hyp": raw, "avg_logprob": avg,
               "n_tokens": ntok, "hit_cap": bool(ntok >= max_new_tokens), "speech_sec": speech_sec}
        if use_vad:
            final, rejected, reason = P["apply_gate"](raw, avg, speech_sec, gate)
            rec.update({"hyp": final, "rejected": rejected, "reject_reason": reason})
        else:
            rec["hyp"] = raw
        out.append(rec)
    return out

def measure_latency(P: dict[str, Any], model: Any, processor: Any, device: Any, dtype: Any,
                    wavs: list[np.ndarray], max_new_tokens: int) -> list[tuple[float, int]]:
    for w in wavs[:3]:
        P["whisper_generate_with_confidence"](model, processor, [w], device, dtype, max_new_tokens=max_new_tokens)
    lat = []
    for w in wavs:
        texts, _, _, ms = P["whisper_generate_with_confidence"](model, processor, [w], device, dtype, max_new_tokens=max_new_tokens)
        lat.append((ms, len(texts[0])))
    return lat

def make_live_template(P: dict[str, Any], args: argparse.Namespace, device: Any) -> int:
    root = P["PROJECT_ROOT"]
    wav_paths: list[Path] = []
    for sd in sorted(p for p in (args.out_dir).glob("phase3_voice_session_*") if p.is_dir()):
        for wp in sorted(sd.glob("turn_*_user.wav")):
            if wp.name.endswith("_raw.wav"):
                continue
            raw = wp.with_name(wp.stem + "_raw.wav")
            wav_paths.append(raw if raw.is_file() else wp)
    for extra_dir in (args.data_dir / "live_eval" / "wavs",):
        if extra_dir.is_dir():
            wav_paths += sorted(extra_dir.rglob("*.wav"))
    if not wav_paths:
        print("[Template] No live WAVs found under outputs/phase3_voice_session_* or data/live_eval/wavs/.")
        return 1
    spec = dict(s.split("=", 1) for s in args.models)
    path = spec.get(args.template_model) or args.template_model
    model, processor, dtype = _load_model(P, str(root / path) if (root / path).exists() else path, device)
    import csv

    out_dir = args.data_dir / "live_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmpl = out_dir / "manifest_TEMPLATE.csv"
    with tmpl.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "wav", "heldout", "reviewed", "transcript"])
        for wp in wav_paths:
            wav = _preprocess_live(P["load_audio_16k"](audio_path=wp))
            texts, _, _, _ = P["whisper_generate_with_confidence"](model, processor, [wav], device, dtype, max_new_tokens=160)
            rel = wp.relative_to(root) if wp.is_relative_to(root) else wp
            is_rdp_dev = "phase3_voice_session_" in str(wp)
            w.writerow([f"{wp.parent.name}/{wp.name}", str(rel), "no" if is_rdp_dev else "yes", "no", texts[0]])
    print(f"[Template] Wrote {len(wav_paths)} rows -> {tmpl}\n"
          "  1. Open it in Excel. For each row, play the WAV and fix the 'transcript' cell to exactly what was said.\n"
          "  2. Set 'reviewed' to yes for every row you fixed.\n"
          "  3. Save As -> 'CSV UTF-8 (Comma delimited)' named manifest.csv in the same folder.\n"
          "  RDP session clips are heldout=no (they were watched during v3 training).")
    return 0

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qalb-Omni v3 apples-to-apples ASR evaluation suite")
    p.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), help="name=path_or_hf_id (paths relative to project root ok)")
    p.add_argument("--frontend-models", type=str, default="ours_v3,ours_v3b",
                   help="Comma list of model names ALSO evaluated through the serving front-end (VAD trim + gate) as <name>+fe")
    p.add_argument("--allow-empty-models", type=str, default="ours_v3b",
                   help="Comma list of model names ALSO decoded with <|endoftext|> allowed first, as <name>+eot "
                        "(and <name>+eot+fe if it is a front-end model). For checkpoints trained on empty non-speech targets.")
    p.add_argument("--ref-model", type=str, default="large_v3")
    p.add_argument("--sets", type=str, default="fleurs,bench,live,nonspeech,realnoise,vocal")
    p.add_argument("--vocal-n", type=int, default=1200, help="VocalSound test clips to use (class-balanced even pick).")
    p.add_argument("--test-bench-n", type=int, default=300)
    p.add_argument("--nonspeech-n", type=int, default=320)
    p.add_argument("--live-manifest", type=str, default="data/live_eval/manifest.csv")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=440,
                   help="Whisper allows 448 positions incl. the 4-token prompt. The old 220 cut off 100+ word "
                        "benchmark clips and hid that v4 beats v3 on code-switched speech.")
    p.add_argument("--latency-n", type=int, default=60)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--limit", type=int, default=0, help="Use only N items per set (smoke test).")
    p.add_argument("--tag", type=str, default="")
    p.add_argument("--make-live-template", action="store_true")
    p.add_argument("--template-model", type=str, default="ours_v3")
    p.add_argument("--force", action="store_true")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--cache-dir", type=Path, default=Path("cache"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    return p.parse_args()

def main() -> int:
    args = parse_args()
    P = _project_imports(args)
    import torch

    root: Path = P["PROJECT_ROOT"]
    P["check_gpu_headroom"](min_free_gb=8.0, force=args.force)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.make_live_template:
        return make_live_template(P, args, device)

    models: list[tuple[str, str]] = []
    for spec in list(args.models) + [s for s in OPTIONAL_MODELS if args.models == list(DEFAULT_MODELS)]:
        name, path = spec.split("=", 1)
        local = root / path
        if local.exists():
            path = str(local)
        elif "/" in path and not Path(path).exists() and path.startswith(("checkpoints", "outputs")):
            print(f"[Models] Skipping {name}: {local} not found.")
            continue
        models.append((name, path))
    names = [m[0] for m in models]
    if args.ref_model not in names:
        print(f"[Warn] ref model '{args.ref_model}' not in {names}; paired deltas will use '{names[0]}'.")
        args.ref_model = names[0]
    fe_names = {s.strip() for s in args.frontend_models.split(",") if s.strip()}
    ae_names = {s.strip() for s in args.allow_empty_models.split(",") if s.strip()}

    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir / f"v3_eval_suite_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    sets = load_eval_sets(P, args)
    vad, vad_kind = P["make_vad"](True)
    print(f"[FrontEnd] VAD backend: {vad_kind}" + ("" if vad_kind == "silero" else "  (pip install silero-vad for the real serving VAD)"))

    per_model: dict[str, dict[str, list[dict[str, Any]]]] = {}
    latencies: dict[str, list[tuple[float, int]]] = {}
    lat_wavs = [it["wav"] for it in sets.get("live", [])]
    if "fleurs" in sets:
        lat_wavs += [sets["fleurs"][i]["wav"] for i in _even_pick(len(sets["fleurs"]), int(args.latency_n))]

    for name, path in models:
        print(f"\n[Model] {name} <- {path}")
        model, processor, dtype = _load_model(P, path, device)
        variants = [(name, False, False)] + ([(name + "+fe", True, False)] if name in fe_names else [])
        if name in ae_names:
            variants.append((name + "+eot", False, True))
            if name in fe_names:
                variants.append((name + "+eot+fe", True, True))
        for vname, use_vad, allow_empty in variants:
            per_model[vname] = {}
            for set_name, items in sets.items():
                recs = run_items(P, model, processor, device, dtype, items, args.batch_size, args.max_new_tokens,
                                 vad=vad, use_vad=use_vad, allow_empty=allow_empty)
                for r in recs:
                    if set_name not in NONSPEECH_SETS:
                        r["counts"] = utterance_counts(r["ref"], r["hyp"], P["normalize_urdu_for_wer"])
                per_model[vname][set_name] = recs
                with (out_dir / f"{vname.replace('+', '_')}__{set_name}.jsonl").open("w", encoding="utf-8") as fh:
                    for r in recs:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                if set_name in SPEECH_SETS:
                    s = summarize_speech(recs, b=200)
                    print(f"  {vname:14s} {set_name:6s} n={s.get('n')} WER={s.get('wer')} CER={s.get('cer')} empty={s.get('empty_output_pct')}%")
                else:
                    s = summarize_nonspeech(recs, P["strip_fillers"])
                    print(f"  {vname:14s} {set_name:6s} n={s.get('n')} hallucination={s.get('hallucination_pct')}%")
        if lat_wavs:
            latencies[name] = measure_latency(P, model, processor, device, dtype, lat_wavs, 160)
        if name.startswith("ours") and "fleurs" in sets:
            legacy = P["compute_urdu_metrics"]([r["ref"] for r in per_model[name]["fleurs"]],
                                               [r["hyp"] for r in per_model[name]["fleurs"]])
            print(f"  [Repro] {name} FLEURS legacy NormWER (v3 report convention) = {legacy['norm_wer_percent']}%")
        del model, processor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary: dict[str, Any] = {"created": datetime.now().isoformat(timespec="seconds"), "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                               "vad_backend": vad_kind, "models": {}, "paired_vs_ref": {}, "gate_sweep": {},
                               "gate_sweep_realnoise": {}, "gate_sweep_vocal": {},
                               "frontend_gate": vars(P["GateConfig"]())}
    rep_fn = P["asks_to_repeat"]
    for vname, by_set in per_model.items():
        s: dict[str, Any] = {}
        for set_name, recs in by_set.items():
            if set_name in NONSPEECH_SETS:
                s[set_name] = summarize_nonspeech(recs, P["strip_fillers"], repeat_fn=rep_fn)
            else:
                s[set_name] = summarize_speech(recs, b=int(args.bootstrap), repeat_fn=rep_fn)
            if set_name == "bench":
                s["bench_std"] = summarize_speech([r for r in recs if r["subset"] == "std"], b=int(args.bootstrap))
                s["bench_cs"] = summarize_speech([r for r in recs if r["subset"] == "cs"], b=int(args.bootstrap))
            if set_name == "live":
                s["live_heldout"] = summarize_speech([r for r in recs if r["subset"] == "heldout"], b=int(args.bootstrap))
        base = vname.split("+")[0]
        if base in latencies:
            s["latency"] = latency_summary(latencies[base])
        sp_all = [r for k in SPEECH_SETS for r in by_set.get(k, []) if str(r.get("ref", "")).strip()]
        if sp_all:
            s["speech_dropped_pct"] = round(100.0 * float(np.mean([not P["strip_fillers"](r["hyp"]) for r in sp_all])), 2)
            ar = _asks_repeat_pct(sp_all, rep_fn)
            if ar is not None:
                s["speech_asks_repeat_pct"] = ar
        if "+fe" in vname:
            sp_recs = [r for k in SPEECH_SETS for r in by_set.get(k, [])]
            s["frontend_false_reject_pct"] = round(100.0 * float(np.mean(
                [bool(r.get("rejected")) and bool(r["ref"].strip()) for r in sp_recs])), 2) if sp_recs else None
        summary["models"][vname] = s
        if "+fe" not in vname:
            sp_for_sweep = [r for k in SPEECH_SETS for r in by_set.get(k, [])]
            summary["gate_sweep"][vname] = gate_sweep(sp_for_sweep, by_set.get("nonspeech", []), P["strip_fillers"])
            summary["gate_sweep_realnoise"][vname] = gate_sweep(sp_for_sweep, by_set.get("realnoise", []), P["strip_fillers"])
            summary["gate_sweep_vocal"][vname] = gate_sweep(sp_for_sweep, by_set.get("vocal", []), P["strip_fillers"])

    ref = per_model.get(args.ref_model, {})
    for vname, by_set in per_model.items():
        if vname == args.ref_model:
            continue
        summary["paired_vs_ref"][vname] = {}
        for set_name in SPEECH_SETS:
            a, b = by_set.get(set_name, []), ref.get(set_name, [])
            if not a or len(a) != len(b):
                continue
            keep = [i for i in range(len(a)) if a[i]["counts"]["w_n"] > 0 and a[i]["id"] == b[i]["id"]]
            if len(keep) < 2:
                continue
            d = {}
            for key, (e, n) in {"wer": ("w_err", "w_n"), "cer": ("c_err", "c_n")}.items():
                ea = np.array([a[i]["counts"][e] for i in keep], dtype=np.float64)
                eb = np.array([b[i]["counts"][e] for i in keep], dtype=np.float64)
                na = np.array([a[i]["counts"][n] for i in keep], dtype=np.float64)
                d[key] = paired_delta(ea, eb, na, b=int(args.bootstrap))
            summary["paired_vs_ref"][vname][set_name] = d

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_markdown(summary, args.ref_model)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"[Done] Per-utterance JSONL + summary.json + summary.md -> {out_dir}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
