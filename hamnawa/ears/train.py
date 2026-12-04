from __future__ import annotations

from hamnawa.ears.audio import load_audio_16k
from hamnawa.ears.audio import load_hf_resource
from hamnawa.ears.data import LengthBucketBatchSampler
from hamnawa.ears.data import SampleRef
from hamnawa.ears.data import UrduSpeechAlignmentDataset
from hamnawa.ears.data import _build_training_records, _drop_non_urdu_script, _split_urduspeech_benchmark, _strip_filler_labels
from hamnawa.ears.data import build_fleurs_eval_dataset
from hamnawa.ears.data import collate_speech_batch
from hamnawa.ears.data import load_urduspeech_benchmark_records
from hamnawa.ears.files import _fs_op_with_retry
from hamnawa.ears.microphone import _preprocess_mic_utterance
from hamnawa.ears.noise import NonSpeechMixDataset
from hamnawa.ears.noise import has_non_urdu_script
from hamnawa.ears.noise import load_nonspeech_manifest
from hamnawa.ears.noise import nonspeech_char_lengths
from hamnawa.ears.noise import pad_with_nonspeech
from hamnawa.ears.noise import strip_fillers
from hamnawa.ears.noise import synth_nonspeech
from hamnawa.runtime import check_gpu_headroom
from hamnawa.runtime import configure_local_environment
from hamnawa.text.normalize import compute_urdu_metrics
from hamnawa.text.normalize import normalize_urdu_for_wer
from pathlib import Path
from scipy.signal import butter
from scipy.signal import sosfilt
from torch.utils.data import DataLoader
from typing import Any
import argparse
import gc
import json
import math
import numpy as np
import os
import random
import shutil
import time
import torch


PROJECT_ROOT = Path.cwd()

DEFAULT_ASR_BASE = "openai/whisper-large-v3-turbo"

_LP_3400 = butter(4, 3400.0, btype="lowpass", fs=16000, output="sos")

_LP_4500 = butter(5, 4500.0, btype="lowpass", fs=16000, output="sos")

_LP_6500 = butter(4, 6500.0, btype="lowpass", fs=16000, output="sos")

_HP_80 = butter(2, 80.0, btype="highpass", fs=16000, output="sos")

_SPOTCHECK_KEYS = (
    "phase3_voice_session_20261127_144605/turn_001_user.wav",
    "phase3_voice_session_20261127_144605/turn_002_user.wav",
    "phase3_voice_session_20261127_144605/turn_003_user.wav",
    "phase3_voice_session_20261127_144605/turn_005_user.wav",
    "phase3_voice_session_20261127_003002/turn_003_user.wav",
    "phase3_voice_session_20261127_003002/turn_005_user.wav",
    "phase3_voice_session_20261127_003002/turn_006_user.wav",
    "phase3_voice_session_20261127_144913/turn_005_user.wav",
)

def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _fs_op_with_retry(os.replace, str(tmp), str(path))

def _atomic_save_dir(target_dir: Path, save_fn: Any) -> None:
    target_dir = target_dir.resolve()
    ckpt_root = (PROJECT_ROOT / "checkpoints").resolve()
    if not target_dir.is_relative_to(ckpt_root):
        raise ValueError(f"Refusing to write checkpoint outside {ckpt_root}: {target_dir}")
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = target_dir.parent / f"{target_dir.name}.tmp"
    bak_dir = target_dir.parent / f"{target_dir.name}.bak"
    if tmp_dir.exists():
        _fs_op_with_retry(shutil.rmtree, str(tmp_dir))
    tmp_dir.mkdir(parents=True, exist_ok=True)
    save_fn(tmp_dir)
    if bak_dir.exists():
        _fs_op_with_retry(shutil.rmtree, str(bak_dir))
    if target_dir.exists():
        _fs_op_with_retry(os.rename, str(target_dir), str(bak_dir))
    try:
        _fs_op_with_retry(os.rename, str(tmp_dir), str(target_dir))
    except Exception:
        if bak_dir.exists() and not target_dir.exists():
            _fs_op_with_retry(os.rename, str(bak_dir), str(target_dir))
        raise
    if bak_dir.exists():
        try:
            _fs_op_with_retry(shutil.rmtree, str(bak_dir))
        except OSError as exc:
            print(f"[Warn] Non-fatal cleanup lock on backup dir {bak_dir}: {exc}")

def apply_asr_augmentation(
    wav_16k: np.ndarray,
    rng: np.random.Generator,
    aug_prob: float = 0.55,
    max_samples: int = 28 * 16000,
) -> np.ndarray:
    if wav_16k.size < 1600 or rng.random() > aug_prob:
        return wav_16k.astype(np.float32, copy=False)

    w = wav_16k.astype(np.float32, copy=True)

    if rng.random() < 0.45:
        speed = float(rng.uniform(0.88, 1.14))
        new_len = max(1600, min(max_samples, int(round(len(w) / speed))))
        if new_len != len(w):
            old_x = np.linspace(0.0, 1.0, len(w), dtype=np.float32)
            new_x = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
            w = np.interp(new_x, old_x, w).astype(np.float32)

    r_ch = rng.random()
    if r_ch < 0.25:
        w = sosfilt(_LP_4500, w).astype(np.float32)
    elif r_ch < 0.40:
        w = sosfilt(_LP_3400, w).astype(np.float32)
    elif r_ch < 0.55:
        w = sosfilt(_LP_6500, w).astype(np.float32)
    if rng.random() < 0.30:
        w = sosfilt(_HP_80, w).astype(np.float32)

    if rng.random() < 0.45:
        rms = float(np.sqrt(np.mean(w * w) + 1e-12))
        if rms > 1e-4:
            snr_db = float(rng.uniform(15.0, 40.0))
            noise_rms = rms / (10.0 ** (snr_db / 20.0))
            noise = rng.standard_normal(len(w)).astype(np.float32)
            if rng.random() < 0.5:
                noise = sosfilt(_LP_3400, noise).astype(np.float32)
            n_cur = float(np.sqrt(np.mean(noise * noise) + 1e-12))
            w = w + noise * (noise_rms / n_cur)

    if rng.random() < 0.55:
        gain = float(rng.uniform(0.20, 1.30))
        w = (w * gain).astype(np.float32)

    w = np.clip(
        np.nan_to_num(w[:max_samples], nan=0.0, posinf=0.99, neginf=-0.99),
        -0.99,
        0.99,
    )
    return np.ascontiguousarray(w, dtype=np.float32)

def _build_whisper_prompt_prefix(processor: Any) -> list[int]:
    tok = processor.tokenizer
    sot = tok.convert_tokens_to_ids("<|startoftranscript|>")
    forced = processor.get_decoder_prompt_ids(language="urdu", task="transcribe", no_timestamps=True)
    forced_ids = [int(tid) for _, tid in sorted(forced, key=lambda x: x[0])]
    if len(forced_ids) < 2:
        raise RuntimeError(f"Unexpected Whisper decoder prompt IDs: {forced}")
    return [int(sot)] + forced_ids

def build_whisper_batch(
    waveforms: list[np.ndarray],
    texts: list[str],
    processor: Any,
    prefix_ids: list[int],
    max_label_tokens: int = 240,
    train_rng: np.random.Generator | None = None,
    aug_prob: float = 0.55,
    max_samples: int = 28 * 16000,
    pad_silence_prob: float = 0.0,
) -> dict[str, torch.Tensor]:
    if train_rng is not None:
        proc_wavs = []
        for w, t in zip(waveforms, texts):
            if pad_silence_prob > 0.0 and t.strip() and train_rng.random() < pad_silence_prob:
                w = pad_with_nonspeech(w, train_rng, max_samples=max_samples)
            proc_wavs.append(apply_asr_augmentation(w, train_rng, aug_prob=aug_prob, max_samples=max_samples))
    else:
        proc_wavs = [w[:max_samples].astype(np.float32, copy=False) for w in waveforms]

    feats = processor.feature_extractor(
        proc_wavs,
        sampling_rate=16000,
        return_tensors="pt",
    ).input_features

    tok = processor.tokenizer
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eos_id = int(tok.eos_token_id)
    prefix_len = len(prefix_ids)
    assert prefix_len >= 3, f"Expected >=3 Whisper prefix tokens, got {prefix_ids}"

    dec_in_seqs: list[list[int]] = []
    label_seqs: list[list[int]] = []
    max_text_len = max(8, int(max_label_tokens) - prefix_len - 1)

    for txt in texts:
        txt_s = txt.strip()
        t_ids = tok.encode(" " + txt_s, add_special_tokens=False)[:max_text_len] if txt_s else []
        full_seq = prefix_ids + t_ids + [eos_id]
        dec_in = full_seq[:-1]
        lbl = full_seq[1:]
        for k in range(prefix_len - 1):
            lbl[k] = -100
        dec_in_seqs.append(dec_in)
        label_seqs.append(lbl)

    max_len = max(len(s) for s in dec_in_seqs)
    bs = len(dec_in_seqs)
    dec_in_t = torch.full((bs, max_len), pad_id, dtype=torch.long)
    labels_t = torch.full((bs, max_len), -100, dtype=torch.long)
    for i, (d_seq, l_seq) in enumerate(zip(dec_in_seqs, label_seqs)):
        dec_in_t[i, : len(d_seq)] = torch.tensor(d_seq, dtype=torch.long)
        labels_t[i, : len(l_seq)] = torch.tensor(l_seq, dtype=torch.long)

    return {
        "input_features": feats,
        "decoder_input_ids": dec_in_t,
        "labels": labels_t,
    }

def _collect_live_wavs(outputs_dir: Path, keys_filter: tuple[str, ...] | None = None) -> list[tuple[str, np.ndarray]]:
    found: list[tuple[str, np.ndarray]] = []
    sess_dirs = sorted(p for p in outputs_dir.glob("phase3_voice_session_*") if p.is_dir())
    for sd in sess_dirs:
        for wp in sorted(p for p in sd.glob("turn_*_user.wav") if not p.name.endswith("_raw.wav")):
            rel_key = f"{sd.name}/{wp.name}"
            if keys_filter is not None and rel_key not in keys_filter:
                continue
            raw_cand = wp.with_name(wp.stem + "_raw.wav")
            src = raw_cand if raw_cand.is_file() else wp
            try:
                wav = _preprocess_mic_utterance(load_audio_16k(audio_path=src))
                found.append((rel_key, wav))
            except Exception:
                continue
    return found

def _compute_case_insensitive_metrics(refs: list[str], hyps: list[str]) -> dict[str, float | None]:
    return compute_urdu_metrics([r.lower() for r in refs], [h.lower() for h in hyps])

def evaluate_asr_model(
    model: Any,
    processor: Any,
    eval_items: list[tuple[np.ndarray, str]],
    device: torch.device,
    batch_size: int = 8,
    max_new_tokens: int = 220,
    case_insensitive: bool = False,
) -> dict[str, Any]:
    was_training = model.training
    prev_use_cache = getattr(model.config, "use_cache", True)
    prev_spec_aug = getattr(model.config, "apply_spec_augment", False)
    model.eval()
    model.config.use_cache = True
    model.config.apply_spec_augment = False

    refs: list[str] = []
    hyps: list[str] = []
    per_item_ms: list[float] = []

    gen_kw: dict[str, Any] = {
        "language": "urdu",
        "task": "transcribe",
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
    }

    try:
        with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            for start in range(0, len(eval_items), max(1, batch_size)):
                chunk = eval_items[start : start + max(1, batch_size)]
                wavs = [w for w, _ in chunk]
                r_batch = [r for _, r in chunk]
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                inputs = processor(
                    wavs,
                    sampling_rate=16000,
                    return_tensors="pt",
                    return_attention_mask=True,
                )
                feats = inputs.input_features.to(device=device, dtype=torch.bfloat16)
                call_kw = dict(gen_kw)
                attn_mask = getattr(inputs, "attention_mask", None)
                if attn_mask is not None:
                    call_kw["attention_mask"] = attn_mask.to(device=device)
                ids = model.generate(input_features=feats, **call_kw)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(chunk))
                decoded = processor.batch_decode(ids, skip_special_tokens=True)
                refs.extend(r_batch)
                hyps.extend(d.strip() for d in decoded)
                per_item_ms.extend([dt_ms] * len(chunk))
    finally:
        model.config.use_cache = prev_use_cache
        model.config.apply_spec_augment = prev_spec_aug
        if was_training:
            model.train()

    metrics = _compute_case_insensitive_metrics(refs, hyps) if case_insensitive else compute_urdu_metrics(refs, hyps)
    return {
        "n": len(refs),
        "norm_wer": metrics["norm_wer_percent"],
        "norm_cer": metrics["norm_cer_percent"],
        "raw_wer": metrics["raw_wer_percent"],
        "avg_ms_per_item": round(float(np.mean(per_item_ms)), 1) if per_item_ms else 0.0,
    }

def evaluate_live_wavs(
    model: Any,
    processor: Any,
    live_wavs: list[tuple[str, np.ndarray]],
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    was_training = model.training
    prev_use_cache = getattr(model.config, "use_cache", True)
    prev_spec_aug = getattr(model.config, "apply_spec_augment", False)
    model.eval()
    model.config.use_cache = True
    model.config.apply_spec_augment = False

    out: dict[str, dict[str, Any]] = {}
    gen_kw: dict[str, Any] = {
        "language": "urdu",
        "task": "transcribe",
        "max_new_tokens": 160,
        "do_sample": False,
    }
    try:
        with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            if live_wavs:
                w0 = live_wavs[0][1]
                inp0 = processor(w0, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
                kw0 = dict(gen_kw)
                if getattr(inp0, "attention_mask", None) is not None:
                    kw0["attention_mask"] = inp0.attention_mask.to(device)
                _ = model.generate(input_features=inp0.input_features.to(device=device, dtype=torch.bfloat16), **kw0)

            for key, wav in live_wavs:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                inp = processor(wav, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
                kw = dict(gen_kw)
                if getattr(inp, "attention_mask", None) is not None:
                    kw["attention_mask"] = inp.attention_mask.to(device)
                ids = model.generate(input_features=inp.input_features.to(device=device, dtype=torch.bfloat16), **kw)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                txt = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
                out[key] = {"text": txt, "ms": ms}
    finally:
        model.config.use_cache = prev_use_cache
        model.config.apply_spec_augment = prev_spec_aug
        if was_training:
            model.train()
    return out

def _enable_whisper_encoder_ckpt_grads(model: Any) -> Any | None:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = getattr(base, "model", base)
    enc = getattr(inner, "encoder", None)
    conv2 = getattr(enc, "conv2", None)
    if conv2 is None:
        return None

    def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
        if torch.is_grad_enabled() and isinstance(out, torch.Tensor) and not out.requires_grad:
            out.requires_grad_(True)
        return out

    return conv2.register_forward_hook(_hook)

def _write_data_preview(
    preview_dir: Path,
    base_ds: Any,
    filler_stats: dict[str, Any] | None,
    filler_examples: list[dict[str, str]],
    n_nonspeech: int,
    args: argparse.Namespace,
    mix_ds: Any = None,
) -> None:
    import soundfile as sf

    preview_dir.mkdir(parents=True, exist_ok=True)
    (preview_dir / "filler_changes.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in filler_examples), encoding="utf-8"
    )
    rng = np.random.default_rng(int(args.seed) + 5)
    for i in range(8):
        wav, kind = synth_nonspeech(rng, return_kind=True)
        sf.write(str(preview_dir / f"nonspeech_{i:02d}_{kind}.wav"), wav, 16000, subtype="PCM_16")
    for i in range(min(6, len(base_ds))):
        wav, text = base_ds[i * max(1, len(base_ds) // 6)]
        padded = pad_with_nonspeech(wav, rng, max_samples=int(args.max_audio_sec * 16000))
        sf.write(str(preview_dir / f"padded_{i:02d}.wav"), padded, 16000, subtype="PCM_16")
        (preview_dir / f"padded_{i:02d}.txt").write_text(text, encoding="utf-8")
    n_real_written = 0
    if mix_ds is not None and getattr(mix_ds, "real_share", 0.0) > 0.0:
        for _ in range(200):
            if n_real_written >= 8:
                break
            before = mix_ds.n_real_served
            wav, text = mix_ds[len(mix_ds) - 1]
            if mix_ds.n_real_served > before:
                sf.write(str(preview_dir / f"real_nonspeech_{n_real_written:02d}.wav"), wav, 16000, subtype="PCM_16")
                n_real_written += 1
    summary = {
        "filler_stats": filler_stats,
        "nonspeech_items_added": n_nonspeech,
        "nonspeech_frac": args.nonspeech_frac,
        "real_nonspeech_share": getattr(mix_ds, "real_share", 0.0) if mix_ds is not None else 0.0,
        "real_nonspeech_examples_written": n_real_written,
        "pad_silence_prob": args.pad_silence_prob,
        "train_items_total": len(base_ds) + n_nonspeech,
    }
    (preview_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Dry-Run] Data preview written -> {preview_dir}\n  Listen to padded_*.wav / nonspeech_*.wav and read filler_changes.jsonl before training.")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Qalb-Omni v3 Step 2: Fine-Tune Whisper-large-v3-turbo on 156h Urdu + Code-Switched Speech"
    )
    parser.add_argument("--base-model", type=str, default=DEFAULT_ASR_BASE)
    parser.add_argument("--run-name", type=str, default="v3_whisper_turbo_urdu")
    parser.add_argument("--max-steps", type=int, default=3200, help="Total optimizer steps (~50 min on RTX 5090).")
    parser.add_argument("--eval-steps", type=int, default=400)
    parser.add_argument("--log-steps", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--min-lr", type=float, default=1.5e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--aug-prob", type=float, default=0.55)
    parser.add_argument("--max-audio-sec", type=float, default=28.0)
    parser.add_argument("--min-confidence", type=float, default=0.85)
    parser.add_argument("--max-urduspeech-per-subset", type=int, default=45000)
    parser.add_argument("--fleurs-repeat", type=int, default=3)
    parser.add_argument("--val-fleurs-n", type=int, default=150)
    parser.add_argument("--val-bench-n", type=int, default=150)
    parser.add_argument("--test-bench-n", type=int, default=300)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints/<run-name>/lora_last.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate merged_best / lora_best.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--nonspeech-frac", type=float, default=0.0,
                        help="Fraction of training items that are synthetic non-speech with EMPTY targets (v3b: 0.06).")
    parser.add_argument("--pad-silence-prob", type=float, default=0.0,
                        help="Prob. of surrounding a speech clip with room tone/click/breath, same transcript (v3b: 0.25).")
    parser.add_argument("--strip-fillers", action=argparse.BooleanOptionalAction, default=False,
                        help="Remove hesitation fillers (ا، اہ، آں، ہمم...) from TRAINING labels.")
    parser.add_argument("--real-nonspeech-manifest", type=str, default=None,
                        help="CSV ('wav' column) of REAL recorded non-speech (e.g. data/vocalsound/train.csv). "
                             "Needs --nonspeech-frac > 0; those items then mix real and synthetic clips.")
    parser.add_argument("--real-nonspeech-share", type=float, default=0.5,
                        help="Share of the non-speech items that are real clips (rest synthetic).")
    parser.add_argument("--drop-nonurdu-script", action=argparse.BooleanOptionalAction, default=False,
                        help="Drop training utterances whose label contains Devanagari/Gurmukhi/other Indic letters "
                             "(Gemini-made UrduSpeech labels leak them; eval refs are never touched).")
    parser.add_argument("--eval-json", type=str, default=None,
                        help="Final eval report path (default outputs/v3_asr_eval.json — set this so runs never overwrite each other).")
    parser.add_argument("--dry-run-data", action="store_true",
                        help="Build the training mix, write a listenable preview to outputs/<run>_data_preview/, and exit.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--config", type=Path, help="JSON mapping of parser option destinations to values.")
    known, _ = parser.parse_known_args()
    if known.config is not None:
        settings = json.loads(known.config.read_text(encoding="utf-8"))
        actions = {a.dest: a for a in parser._actions if a.dest not in ("help", "config")}
        if not isinstance(settings, dict) or set(settings) - actions.keys():
            parser.error("Invalid config keys")
        for key, value in settings.items():
            action = actions[key]
            if isinstance(action.default, bool) and not isinstance(value, bool):
                parser.error(f"Config {key} must be boolean")
            if action.type in (int, float, str) and (
                isinstance(value, bool) or not isinstance(value, (int, float) if action.type is float else action.type)
            ) and value is not None:
                parser.error(f"Invalid config value for {key}")
            if action.type is Path:
                settings[key] = Path(value)
        parser.set_defaults(**settings)
    return parser.parse_args()

def main() -> int:
    args = parse_args()
    configure_local_environment(args.data_dir, args.cache_dir, args.out_dir)
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.cuda.set_per_process_memory_fraction(0.92, 0)
        except Exception:
            pass
    check_gpu_headroom(min_free_gb=16.0, force=args.force)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt_dir = (PROJECT_ROOT / "checkpoints" / args.run_name).resolve()
    lora_best_dir = ckpt_dir / "lora_best"
    lora_last_dir = ckpt_dir / "lora_last"
    merged_best_dir = ckpt_dir / "merged_best"
    history_path = args.out_dir / f"{args.run_name}_history.json"
    eval_path = (
        ((args.out_dir / Path(args.eval_json).name).resolve()
         if Path(args.eval_json).parent == Path("outputs")
         else Path(args.eval_json).expanduser().resolve())
        if args.eval_json
        else args.out_dir / "v3_asr_eval.json"
    )

    processor = load_hf_resource(AutoProcessor.from_pretrained, args.base_model)
    prefix_ids = _build_whisper_prompt_prefix(processor)
    print(f"[Model] Base={args.base_model} | Whisper Urdu prefix_ids={prefix_ids}")

    fleurs_val_ds = build_fleurs_eval_dataset(split="validation", max_audio_sec=30.0)
    n_fv = min(int(args.val_fleurs_n), len(fleurs_val_ds))
    fleurs_val_items = [fleurs_val_ds[int(i)] for i in np.linspace(0, len(fleurs_val_ds) - 1, n_fv, dtype=int)]

    fleurs_test_ds = build_fleurs_eval_dataset(split="test", max_audio_sec=30.0)
    fleurs_test_items = [fleurs_test_ds[i] for i in range(len(fleurs_test_ds))]

    spot_live_wavs = _collect_live_wavs(args.out_dir, keys_filter=_SPOTCHECK_KEYS)
    all_live_wavs = _collect_live_wavs(args.out_dir, keys_filter=None)
    print(
        f"[Eval Sets] FLEURS val={len(fleurs_val_items)}, FLEURS test={len(fleurs_test_items)}, "
        f"live_spot={len(spot_live_wavs)}, live_all={len(all_live_wavs)}"
    )

    if args.eval_only:
        bench_recs = load_urduspeech_benchmark_records(max_audio_sec=30.0)
        _, bench_test_items = _split_urduspeech_benchmark(bench_recs, val_n=0, test_n=args.test_bench_n)

        load_src = str(merged_best_dir) if merged_best_dir.is_dir() else args.base_model
        print(f"[Eval-Only] Loading ASR model from {load_src}...")
        model = load_hf_resource(
            AutoModelForSpeechSeq2Seq.from_pretrained,
            load_src,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        ).to(device)
        if not merged_best_dir.is_dir() and lora_best_dir.is_dir():
            print(f"[Eval-Only] Merging LoRA adapter from {lora_best_dir}...")
            model = PeftModel.from_pretrained(model, str(lora_best_dir), is_trainable=False).merge_and_unload()
        model.eval()
        fleurs_test_res = evaluate_asr_model(model, processor, fleurs_test_items, device, batch_size=8)
        bench_test_res = (
            evaluate_asr_model(model, processor, bench_test_items, device, batch_size=8, case_insensitive=True)
            if bench_test_items
            else None
        )
        live_res = evaluate_live_wavs(model, processor, all_live_wavs, device)
        report = {
            "model": load_src,
            "fleurs_test": fleurs_test_res,
            "urduspeech_benchmark_test": bench_test_res,
            "live_transcripts": live_res,
        }
        _atomic_write_json(eval_path, report)
        print(json.dumps({"fleurs_test": fleurs_test_res, "urduspeech_benchmark_test": bench_test_res}, indent=2))
        return 0

    train_records, bench_recs = _build_training_records(
        max_audio_sec=args.max_audio_sec,
        max_urduspeech_per_subset=args.max_urduspeech_per_subset,
        fleurs_repeat=args.fleurs_repeat,
        min_confidence=args.min_confidence,
        seed=args.seed,
    )
    script_stats: dict[str, Any] | None = None
    if args.drop_nonurdu_script:
        train_records, script_stats = _drop_non_urdu_script(train_records)
    filler_stats: dict[str, Any] | None = None
    filler_examples: list[dict[str, str]] = []
    if args.strip_fillers:
        train_records, filler_stats, filler_examples = _strip_filler_labels(train_records)

    real_ns_paths: list[str] = []
    if args.real_nonspeech_manifest:
        man = Path(args.real_nonspeech_manifest).expanduser()
        man = man if man.is_absolute() else (
            args.data_dir / man.relative_to("data") if man.is_relative_to("data") else PROJECT_ROOT / man
        )
        if not man.is_file():
            raise SystemExit(f"[ERROR] --real-nonspeech-manifest not found: {man}")
        if args.nonspeech_frac <= 0.0:
            raise SystemExit("[ERROR] --real-nonspeech-manifest needs --nonspeech-frac > 0.")
        real_ns_paths = load_nonspeech_manifest(man)
        if not real_ns_paths:
            raise SystemExit(f"[ERROR] No existing WAVs listed in {man}")
        print(f"[Dataset] v4: {len(real_ns_paths)} real non-speech clips from {man}")

    base_train_ds = UrduSpeechAlignmentDataset(train_records, max_audio_sec=args.max_audio_sec, skip_long=True)
    train_char_lengths = [r.char_len for r in train_records]
    n_nonspeech = 0
    if args.nonspeech_frac > 0.0:
        frac = min(0.5, float(args.nonspeech_frac))
        n_nonspeech = int(round(len(train_records) * frac / (1.0 - frac)))
        train_ds: Any = NonSpeechMixDataset(base_train_ds, n_nonspeech, seed=int(args.seed) + 17,
                                            real_paths=real_ns_paths, real_share=float(args.real_nonspeech_share))
        train_char_lengths = train_char_lengths + nonspeech_char_lengths(n_nonspeech, seed=int(args.seed) + 18)
        share = train_ds.real_share
        print(f"[Dataset] +{n_nonspeech} non-speech items with EMPTY targets ({frac * 100:.1f}% of mix; "
              f"{share * 100:.0f}% real recordings, {100 - share * 100:.0f}% synthetic)")
    else:
        train_ds = base_train_ds
    if args.pad_silence_prob > 0.0:
        print(f"[Dataset] v3b: room-tone/click/breath padding around speech with p={args.pad_silence_prob:.2f}")

    if args.dry_run_data:
        _write_data_preview(
            args.out_dir / f"{args.run_name}_data_preview",
            base_train_ds,
            filler_stats,
            filler_examples,
            n_nonspeech,
            args,
            mix_ds=train_ds if n_nonspeech > 0 else None,
        )
        return 0

    bench_val_items, bench_test_items = _split_urduspeech_benchmark(
        bench_recs, val_n=args.val_bench_n, test_n=args.test_bench_n
    )
    if bench_recs:
        print(f"[Eval Sets] UrduSpeech gold benchmark split: val={len(bench_val_items)}, test={len(bench_test_items)}")

    base_model = load_hf_resource(
        AutoModelForSpeechSeq2Seq.from_pretrained,
        args.base_model,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device)
    base_model.config.use_cache = False
    base_model.config.apply_spec_augment = True
    base_model.config.mask_time_prob = 0.05
    base_model.config.mask_time_length = 10
    base_model.config.mask_feature_prob = 0.05
    base_model.config.mask_feature_length = 10

    ckpt_hook = None
    if args.grad_checkpointing:
        base_model.gradient_checkpointing_enable()
        base_model.enable_input_require_grads()
        ckpt_hook = _enable_whisper_encoder_ckpt_grads(base_model)

    start_step = 0
    best_score = float("inf")
    history: list[dict[str, Any]] = []
    resumed_lora = False

    if args.resume and lora_last_dir.is_dir() and (lora_last_dir / "adapter_config.json").is_file():
        print(f"[Resume] Restoring trainable LoRA from {lora_last_dir}...")
        model = PeftModel.from_pretrained(base_model, str(lora_last_dir), is_trainable=True)
        resumed_lora = True
        state_p = lora_last_dir / "trainer_state.json"
        if state_p.is_file():
            st = json.loads(state_p.read_text(encoding="utf-8"))
            start_step = int(st.get("global_step", 0))
            best_score = float(st.get("best_score", float("inf")))
        if history_path.is_file():
            try:
                history = json.loads(history_path.read_text(encoding="utf-8"))
            except Exception:
                history = []
    else:
        lora_cfg = LoraConfig(
            r=int(args.lora_r),
            lora_alpha=int(args.lora_alpha),
            lora_dropout=float(args.lora_dropout),
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        )
        model = get_peft_model(base_model, lora_cfg)

    trainable_params = []
    enc_params = []
    dec_params = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
            trainable_params.append(p)
            if ".encoder." in name:
                enc_params.append(p)
            elif ".decoder." in name:
                dec_params.append(p)
    tot_trainable = sum(p.numel() for p in trainable_params)
    enc_trainable = sum(p.numel() for p in enc_params)
    dec_trainable = sum(p.numel() for p in dec_params)
    print(
        f"[LoRA] Trainable FP32 params: {tot_trainable / 1e6:.2f}M "
        f"(encoder={enc_trainable / 1e6:.2f}M, decoder={dec_trainable / 1e6:.2f}M)"
    )
    if enc_trainable == 0 or dec_trainable == 0:
        raise RuntimeError("Expected trainable LoRA params in BOTH Whisper encoder and decoder.")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(args.lr),
        betas=(0.9, 0.98),
        eps=1e-8,
        weight_decay=float(args.weight_decay),
    )
    opt_state_p = lora_last_dir / "optimizer.pt"
    if resumed_lora and opt_state_p.is_file():
        try:
            optimizer.load_state_dict(torch.load(str(opt_state_p), map_location="cpu", weights_only=True))
            print(f"[Resume] Restored optimizer state at step {start_step}.")
        except Exception as exc:
            print(f"[Resume Warn] Could not restore optimizer state ({exc}); continuing with fresh AdamW.")

    def _lr_for_step(step: int) -> float:
        if step < args.warmup_steps:
            return float(args.lr) * float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        prog = min(1.0, max(0.0, prog))
        cos_v = 0.5 * (1.0 + math.cos(math.pi * prog))
        return float(args.min_lr) + (float(args.lr) - float(args.min_lr)) * cos_v

    def _run_eval_checkpoint(step: int, avg_train_loss: float) -> float:
        nonlocal best_score
        fleurs_res = evaluate_asr_model(model, processor, fleurs_val_items, device, batch_size=8)
        bench_res = (
            evaluate_asr_model(model, processor, bench_val_items, device, batch_size=8, case_insensitive=True)
            if bench_val_items
            else None
        )
        live_spot = evaluate_live_wavs(model, processor, spot_live_wavs, device)

        fl_wer = float(fleurs_res["norm_wer"] or 100.0)
        if bench_res is not None and bench_res["norm_wer"] is not None:
            bn_wer = float(bench_res["norm_wer"])
            score = 0.5 * fl_wer + 0.5 * bn_wer
            bn_str = f"US_bench_WER={bn_wer:.2f}% (CER={bench_res['norm_cer']:.2f}%)"
        else:
            score = fl_wer
            bn_str = "US_bench=N/A"

        peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3) if torch.cuda.is_available() else 0.0
        print(
            f"\n[Eval step={step}] train_loss={avg_train_loss:.4f} | "
            f"FLEURS_val_WER={fl_wer:.2f}% (CER={fleurs_res['norm_cer']:.2f}%) | "
            f"{bn_str} | Score={score:.2f}% | PeakVRAM={peak_gb:.2f}GB"
        )
        for k in _SPOTCHECK_KEYS:
            if k in live_spot:
                short_k = k.replace("phase3_voice_session_", "")
                print(f"  LIVE [{short_k}] ({live_spot[k]['ms']:4.1f}ms): {live_spot[k]['text']}")

        entry = {
            "step": step,
            "train_loss": round(avg_train_loss, 4),
            "fleurs_val": fleurs_res,
            "urduspeech_bench_val": bench_res,
            "selection_score": round(score, 3),
            "live_spotcheck": live_spot,
            "peak_vram_gb": round(peak_gb, 2),
        }
        history.append(entry)
        _atomic_write_json(history_path, history)

        if score < best_score:
            best_score = score
            _atomic_save_dir(lora_best_dir, lambda d: model.save_pretrained(str(d)))
            print(f"  -> New BEST LoRA saved -> {lora_best_dir} (score={best_score:.2f}%)")
        if step > 0:
            def _save_last(d: Path) -> None:
                model.save_pretrained(str(d))
                torch.save(optimizer.state_dict(), str(d / "optimizer.pt"))
                (d / "trainer_state.json").write_text(
                    json.dumps({"global_step": step, "best_score": best_score}, indent=2),
                    encoding="utf-8",
                )

            _atomic_save_dir(lora_last_dir, _save_last)
        return score

    if start_step == 0:
        print("\n[Baseline] Running Step-0 validation before training...")
        _run_eval_checkpoint(step=0, avg_train_loss=0.0)

    sampler = LengthBucketBatchSampler(
        char_lengths=train_char_lengths,
        batch_size=int(args.batch_size),
        seed=int(args.seed),
    )
    loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=0,
        collate_fn=collate_speech_batch,
    )

    train_rng = np.random.default_rng(args.seed + start_step)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    global_step = start_step
    epoch = 0
    accum_count = 0
    running_loss = 0.0
    running_n = 0
    t_step = time.perf_counter()
    grad_checked = False

    print(
        f"\n[Train] Starting Whisper-large-v3-turbo Urdu+CS LoRA training: "
        f"steps={start_step}->{args.max_steps}, bs={args.batch_size}x{args.grad_accum} "
        f"(eff_bs={args.batch_size * args.grad_accum}), lr={args.lr:.1e}, aug_prob={args.aug_prob}"
    )

    while global_step < args.max_steps:
        epoch += 1
        sampler.set_epoch(epoch + start_step)
        for wavs, texts in loader:
            if global_step >= args.max_steps:
                break

            batch = build_whisper_batch(
                waveforms=wavs,
                texts=texts,
                processor=processor,
                prefix_ids=prefix_ids,
                train_rng=train_rng,
                aug_prob=float(args.aug_prob),
                max_samples=int(args.max_audio_sec * 16000),
                pad_silence_prob=float(args.pad_silence_prob),
            )
            input_features = batch["input_features"].to(device=device, dtype=torch.bfloat16)
            decoder_input_ids = batch["decoder_input_ids"].to(device=device)
            labels = batch["labels"].to(device=device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                out = model(
                    input_features=input_features,
                    decoder_input_ids=decoder_input_ids,
                    labels=labels,
                )
                loss = out.loss / float(max(1, args.grad_accum))

            if not torch.isfinite(loss):
                print(f"[Warn] Non-finite loss at step {global_step}; skipping micro-batch.")
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                continue

            loss.backward()
            running_loss += float(loss.item()) * float(max(1, args.grad_accum))
            running_n += 1
            accum_count += 1

            if accum_count < args.grad_accum:
                continue

            if not grad_checked:
                enc_g = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in enc_params if p.grad is not None))
                dec_g = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in dec_params if p.grad is not None))
                print(f"[Check] Step-{global_step + 1} grad_norm confirmed: encoder={enc_g:.4f}, decoder={dec_g:.4f}")
                if enc_g <= 0.0 or dec_g <= 0.0:
                    raise RuntimeError(f"Zero gradient detected on Step 1! encoder={enc_g}, decoder={dec_g}")
                grad_checked = True

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item())
            if not math.isfinite(grad_norm):
                print(f"[Warn] Non-finite grad_norm={grad_norm} at step {global_step}; skipping update.")
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                continue
            cur_lr = _lr_for_step(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0
            global_step += 1

            if global_step == 1 or global_step % args.log_steps == 0 or global_step == args.max_steps:
                dt = time.perf_counter() - t_step
                avg_l = running_loss / max(1, running_n)
                vram_gb = torch.cuda.memory_allocated(0) / (1024**3) if torch.cuda.is_available() else 0.0
                print(
                    f"  Ep {epoch} | Step {global_step}/{args.max_steps} | "
                    f"Loss={avg_l:.4f} | Grad={grad_norm:.2f} | LR={cur_lr:.2e} | "
                    f"{dt / max(1, (1 if global_step == 1 else args.log_steps)):.2f}s/step | VRAM={vram_gb:.1f}GB"
                )
                t_step = time.perf_counter()

            if global_step % args.eval_steps == 0 or global_step == args.max_steps:
                avg_l = running_loss / max(1, running_n)
                running_loss = 0.0
                running_n = 0
                _run_eval_checkpoint(step=global_step, avg_train_loss=avg_l)
                t_step = time.perf_counter()

    if ckpt_hook is not None:
        ckpt_hook.remove()

    print(f"\n[Merge] Exporting zero-overhead merged BF16 model from {lora_best_dir} -> {merged_best_dir}...")
    del model, base_model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    fresh_base = load_hf_resource(
        AutoModelForSpeechSeq2Seq.from_pretrained,
        args.base_model,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device)
    merged = PeftModel.from_pretrained(fresh_base, str(lora_best_dir), is_trainable=False).merge_and_unload()
    merged.config.use_cache = True
    merged.config.apply_spec_augment = False
    merged.eval()

    def _save_merged(d: Path) -> None:
        merged.save_pretrained(str(d))
        processor.save_pretrained(str(d))

    _atomic_save_dir(merged_best_dir, _save_merged)
    print(f"[Merge] Saved merged model -> {merged_best_dir}")

    print("\n[Final Test] Evaluating merged v3 Urdu+CS ASR on held-out test benchmarks & all live turns...")
    fleurs_test_res = evaluate_asr_model(merged, processor, fleurs_test_items, device, batch_size=8)
    bench_test_res = (
        evaluate_asr_model(merged, processor, bench_test_items, device, batch_size=8, case_insensitive=True)
        if bench_test_items
        else None
    )
    live_all_res = evaluate_live_wavs(merged, processor, all_live_wavs, device)

    final_report = {
        "run_name": args.run_name,
        "base_model": args.base_model,
        "merged_checkpoint": str(merged_best_dir),
        "best_val_score": round(best_score, 3),
        "train_flags": {
            "nonspeech_frac": args.nonspeech_frac,
            "nonspeech_items": n_nonspeech,
            "real_nonspeech_manifest": args.real_nonspeech_manifest,
            "real_nonspeech_clips": len(real_ns_paths),
            "real_nonspeech_share": float(args.real_nonspeech_share) if real_ns_paths else 0.0,
            "drop_nonurdu_script": bool(args.drop_nonurdu_script),
            "script_stats": script_stats,
            "pad_silence_prob": args.pad_silence_prob,
            "strip_fillers": bool(args.strip_fillers),
            "filler_stats": filler_stats,
            "max_steps": args.max_steps,
            "seed": args.seed,
        },
        "fleurs_test": fleurs_test_res,
        "urduspeech_benchmark_test": bench_test_res,
        "live_transcripts": live_all_res,
    }
    _atomic_write_json(eval_path, final_report)

    print("\n" + "=" * 92)
    print("QALB-OMNI v3 STEP 2 — FINAL HELD-OUT ASR BENCHMARK REPORT")
    print("=" * 92)
    print(
        f"  FLEURS ur_pk test (n={fleurs_test_res['n']})   -> "
        f"NormWER={fleurs_test_res['norm_wer']:.2f}% | NormCER={fleurs_test_res['norm_cer']:.2f}% | "
        f"RawWER={fleurs_test_res['raw_wer']:.2f}%"
    )
    if bench_test_res is not None:
        print(
            f"  UrduSpeech Bench  (n={bench_test_res['n']})   -> "
            f"NormWER={bench_test_res['norm_wer']:.2f}% | NormCER={bench_test_res['norm_cer']:.2f}%"
        )
    live_lats = [v["ms"] for v in live_all_res.values()]
    if live_lats:
        print(
            f"  Live RDP Sessions (n={len(live_lats)})    -> "
            f"p50={float(np.median(live_lats)):.1f}ms | p95={float(np.percentile(live_lats, 95)):.1f}ms"
        )
    print(f"  Merged model -> {merged_best_dir}")
    print(f"  Full report  -> {eval_path}")
    print("=" * 92)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
