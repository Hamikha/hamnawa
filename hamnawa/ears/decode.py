from __future__ import annotations

from dataclasses import asdict, dataclass
from hamnawa.ears.noise import is_vocal_sound_only
from hamnawa.ears.noise import strip_fillers
from scipy.signal import butter
from scipy.signal import sosfilt
from typing import Any
import contextlib
import copy
import numpy as np
import time
import zlib


SR = 16000

_BP_SPEECH = butter(4, [100.0, 3800.0], btype="bandpass", fs=SR, output="sos")

UNCLEAR_REASONS = ("low_confidence", "repetition")

@dataclass
class GateConfig:
    min_speech_sec: float = 0.25
    min_avg_logprob: float = -0.5
    max_compression_ratio: float = 2.4
    strip_fillers: bool = True
    drop_vocal_sounds: bool = True

def energy_vad_segments(
    wav: np.ndarray,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
    rel_db: float = 12.0,
    abs_floor_dbfs: float = -50.0,
    min_dynamic_range_db: float = 6.0,
    min_speech_ms: float = 120.0,
    merge_gap_ms: float = 300.0,
) -> list[tuple[int, int]]:
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if len(x) < int(0.05 * SR):
        return []
    y = sosfilt(_BP_SPEECH, x - float(np.mean(x)))
    flen, hop = int(frame_ms * SR / 1000), int(hop_ms * SR / 1000)
    n_frames = 1 + max(0, (len(y) - flen) // hop)
    idx = np.arange(flen)[None, :] + hop * np.arange(n_frames)[:, None]
    db = 10.0 * np.log10(np.mean(y[idx] ** 2, axis=1) + 1e-12)
    p10 = float(np.percentile(db, 10))
    p90 = float(np.percentile(db, 90))
    if p90 < abs_floor_dbfs or (p90 - p10) < min_dynamic_range_db:
        return []
    thr = max(abs_floor_dbfs, min(p10 + rel_db, p90 - 6.0))
    active = db > thr

    segs: list[list[int]] = []
    for i, a in enumerate(active):
        if not a:
            continue
        s, e = i * hop, i * hop + flen
        if segs and s - segs[-1][1] <= int(merge_gap_ms * SR / 1000):
            segs[-1][1] = e
        else:
            segs.append([s, e])
    min_len = int(min_speech_ms * SR / 1000)
    return [(s, min(e, len(x))) for s, e in segs if e - s >= min_len]

class _SileroVAD:
    def __init__(self) -> None:
        from silero_vad import get_speech_timestamps, load_silero_vad

        self._model = load_silero_vad()
        self._get_ts = get_speech_timestamps

    def segments(self, wav: np.ndarray) -> list[tuple[int, int]]:
        import torch

        ts = self._get_ts(
            torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)),
            self._model,
            sampling_rate=SR,
            threshold=0.5,
            min_speech_duration_ms=150,
            min_silence_duration_ms=300,
            speech_pad_ms=0,
        )
        return [(int(t["start"]), int(t["end"])) for t in ts]

def make_vad(prefer_silero: bool = True) -> tuple[Any, str]:
    if prefer_silero:
        try:
            return _SileroVAD(), "silero"
        except Exception:
            pass
    return None, "energy"

def vad_trim(
    wav: np.ndarray,
    vad: Any = None,
    pre_pad_sec: float = 0.25,
    post_pad_sec: float = 0.30,
) -> tuple[np.ndarray, float]:
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    segs = vad.segments(x) if vad is not None else energy_vad_segments(x)
    if not segs:
        return x[:0], 0.0
    speech_sec = sum(e - s for s, e in segs) / float(SR)
    start = max(0, segs[0][0] - int(pre_pad_sec * SR))
    end = min(len(x), segs[-1][1] + int(post_pad_sec * SR))
    return x[start:end], speech_sec

def compression_ratio(text: str) -> float:
    t = str(text or "")
    if len(t) < 24:
        return 1.0
    return len(t) / float(max(1, len(zlib.compress(t.encode("utf-8")))))

def whisper_generate_with_confidence(
    model: Any,
    processor: Any,
    wavs: list[np.ndarray],
    device: Any,
    dtype: Any,
    max_new_tokens: int = 220,
    want_scores: bool = True,
    allow_empty: bool = False,
) -> tuple[list[str], list[float | None], list[int], float]:
    import torch

    tok = processor.tokenizer
    eot_id = int(tok.eos_token_id)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    inputs = processor(
        [np.asarray(w, dtype=np.float32) for w in wavs],
        sampling_rate=SR,
        return_tensors="pt",
        return_attention_mask=True,
    )
    feats = inputs.input_features.to(device=device, dtype=dtype)
    kw: dict[str, Any] = {
        "language": "urdu",
        "task": "transcribe",
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "num_beams": 1,
    }
    am = getattr(inputs, "attention_mask", None)
    if am is not None:
        kw["attention_mask"] = am.to(device=device)
    if allow_empty:
        gen_cfg = copy.deepcopy(model.generation_config)
        keep = [int(t) for t in (getattr(gen_cfg, "begin_suppress_tokens", None) or []) if int(t) != eot_id]
        gen_cfg.begin_suppress_tokens = keep or None
        kw["generation_config"] = gen_cfg

    scores = None
    amp = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda" and dtype == torch.bfloat16
        else contextlib.nullcontext()
    )
    with torch.inference_mode(), amp:
        if want_scores:
            try:
                out = model.generate(input_features=feats, return_dict_in_generate=True, output_scores=True, **kw)
                seqs = out.sequences
                scores = getattr(out, "scores", None)
            except Exception:
                scores = None
                seqs = model.generate(input_features=feats, **kw)
        else:
            seqs = model.generate(input_features=feats, **kw)
        if not isinstance(seqs, torch.Tensor):
            seqs = seqs["sequences"]

        bsz = int(feats.shape[0])
        avg: list[float | None] = [None] * bsz
        n_text = [0] * bsz
        if scores:
            lp_sum = torch.zeros(bsz, dtype=torch.float64, device=feats.device)
            cnt = torch.zeros(bsz, dtype=torch.float64, device=feats.device)
            n_txt = torch.zeros(bsz, dtype=torch.long, device=feats.device)
            alive = torch.ones(bsz, dtype=torch.bool, device=feats.device)
            for step_scores in scores:
                logp = torch.log_softmax(step_scores.float(), dim=-1)
                lp, tok_t = logp.max(dim=-1)
                is_text = tok_t < eot_id
                is_eot = tok_t == eot_id
                use = alive & (is_text | is_eot) & torch.isfinite(lp)
                lp_sum += torch.where(use, lp.double(), torch.zeros_like(lp_sum))
                cnt += use.double()
                n_txt += (alive & is_text).long()
                alive = alive & ~is_eot
            stats = torch.stack((lp_sum / cnt.clamp_min(1), cnt, n_txt.double()), dim=1).tolist()
            for i, (mean, count, tokens) in enumerate(stats):
                avg[i] = mean if count else None
                n_text[i] = int(tokens)
    texts = [t.strip() for t in processor.batch_decode(seqs, skip_special_tokens=True)]
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_item = (time.perf_counter() - t0) * 1000.0 / max(1, len(wavs))
    return texts, avg, n_text, ms_per_item

def apply_gate(
    text: str,
    avg_logprob: float | None,
    speech_sec: float | None,
    cfg: GateConfig,
) -> tuple[str, bool, str]:
    if speech_sec is not None and speech_sec < cfg.min_speech_sec:
        return "", True, "no_speech_vad"
    t = strip_fillers(text) if cfg.strip_fillers else str(text or "").strip()
    if not t:
        return "", True, "empty"
    if cfg.drop_vocal_sounds and is_vocal_sound_only(t):
        return "", True, "vocal_sound"
    if avg_logprob is not None and avg_logprob < cfg.min_avg_logprob:
        return "", True, "low_confidence"
    if compression_ratio(t) > cfg.max_compression_ratio:
        return "", True, "repetition"
    return t, False, ""

def asks_to_repeat(
    reason: str | None,
    raw_text: str | None,
    speech_sec: float | None,
    min_words: int = 2,
    min_speech_sec: float = 0.8,
) -> bool:
    if reason not in UNCLEAR_REASONS:
        return False
    words = strip_fillers(str(raw_text or "")).split()
    return len(words) >= int(min_words) and float(speech_sec or 0.0) >= float(min_speech_sec)


def _load_model(P: dict[str, Any], path: str, device: Any) -> tuple[Any, Any, Any]:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    processor = P["load_hf_resource"](AutoProcessor.from_pretrained, path)
    model = P["load_hf_resource"](AutoModelForSpeechSeq2Seq.from_pretrained, path, dtype=dtype, low_cpu_mem_usage=True).to(device)
    model.eval()
    model.config.use_cache = True
    if hasattr(model.config, "apply_spec_augment"):
        model.config.apply_spec_augment = False
    return model, processor, dtype


class UrduASRFrontEnd:

    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        gate: GateConfig | None = None,
        prefer_silero: bool = True,
        max_new_tokens: int = 240,
        allow_empty: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        from hamnawa.ears.audio import load_hf_resource

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.processor = load_hf_resource(AutoProcessor.from_pretrained, model_path)
        self.model = load_hf_resource(
            AutoModelForSpeechSeq2Seq.from_pretrained, model_path, dtype=self.dtype, low_cpu_mem_usage=True
        ).to(self.device)
        self.model.eval()
        self.model.config.use_cache = True
        self.gate = gate or GateConfig()
        self.vad, self.vad_kind = make_vad(prefer_silero)
        self.max_new_tokens = int(max_new_tokens)
        self.allow_empty = bool(allow_empty)
        print(f"[ASR FrontEnd] {model_path} | VAD={self.vad_kind} | allow_empty={self.allow_empty} | gate={asdict(self.gate)}")

        warm = (0.01 * np.random.default_rng(0).standard_normal(SR)).astype(np.float32)
        for _ in range(2):
            whisper_generate_with_confidence(self.model, self.processor, [warm], self.device, self.dtype, 8,
                                             allow_empty=self.allow_empty)

    def transcribe(self, wav_16k: np.ndarray) -> dict[str, Any]:
        t0 = time.perf_counter()
        trimmed, speech_sec = vad_trim(wav_16k, self.vad)
        vad_ms = (time.perf_counter() - t0) * 1000.0
        if speech_sec < self.gate.min_speech_sec or len(trimmed) < 1600:
            return {"text": "", "raw_text": "", "rejected": True, "reason": "no_speech_vad", "avg_logprob": None,
                    "speech_sec": round(speech_sec, 3), "vad_ms": round(vad_ms, 1), "asr_ms": 0.0, "decoded_tokens": 0}
        texts, avgs, counts, asr_ms = whisper_generate_with_confidence(
            self.model, self.processor, [trimmed], self.device, self.dtype, self.max_new_tokens,
            allow_empty=self.allow_empty,
        )
        final, rejected, reason = apply_gate(texts[0], avgs[0], speech_sec, self.gate)
        return {"text": final, "raw_text": texts[0], "rejected": rejected, "reason": reason,
                "avg_logprob": None if avgs[0] is None else round(avgs[0], 4),
                "speech_sec": round(speech_sec, 3), "vad_ms": round(vad_ms, 1), "asr_ms": round(asr_ms, 1),
                "decoded_tokens": counts[0] if avgs[0] is not None else None}
