from __future__ import annotations

import inspect
import queue
import re
import threading
import time
from typing import Any
import numpy as np
import torch
from hamnawa.mouth.audio import _extract_waveforms_from_tts_output, clean_target_24k, resample_to_24k, trim_silence_24k
from hamnawa.assistant.playback import PersistentStreamPlayer
from hamnawa.paths import DEFAULT_MOUTH as DEFAULT_OMNIVOICE_MODEL


def _clause_pause_sec(clause_text: str) -> float:
    return 0.110 if re.search(r"[۔؟!.?]\s*$", clause_text.strip()) else 0.040


def load_omnivoice_engine(
    model_id: str = DEFAULT_OMNIVOICE_MODEL,
    anchor_spec: dict[str, Any] | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    from omnivoice import OmniVoice
    import soundfile as sf

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if anchor_spec is None:
        raise ValueError("A resolved voice is required")
    spec = anchor_spec
    tts = OmniVoice.from_pretrained(model_id, device_map=str(dev), dtype=torch.bfloat16)
    if hasattr(tts, "eval"):
        tts.eval()


    tok_mod = getattr(tts, "audio_tokenizer", None)
    if tok_mod is not None:
        if hasattr(tok_mod, "float"):
            tok_mod.float()
        nn_tok = getattr(tok_mod, "model", None)
        if nn_tok is not None and hasattr(nn_tok, "float"):
            nn_tok.float()
        if nn_tok is not None and hasattr(nn_tok, "config"):
            nn_tok.config.dtype = torch.float32
        for obj in {id(o): o for o in (tok_mod, nn_tok) if o is not None}.values():
            enc = getattr(obj, "encode", None)
            if callable(enc):
                def _fp32_enc(*a: Any, _e: Any = enc, **k: Any) -> Any:
                    a = tuple(t.float() if isinstance(t, torch.Tensor) and t.is_floating_point() else t for t in a)
                    k = {n: (t.float() if isinstance(t, torch.Tensor) and t.is_floating_point() else t) for n, t in k.items()}
                    return _e(*a, **k)
                setattr(obj, "encode", _fp32_enc)

    orig_sr = int(
        getattr(tts, "sampling_rate", getattr(getattr(tts, "audio_tokenizer", None), "sampling_rate", 24000))
    )
    a_wav, a_sr = sf.read(str(spec["wav_path"]), dtype="float32")
    if a_wav.ndim > 1:
        a_wav = a_wav.mean(axis=1)
    with torch.inference_mode():
        voice_prompt = tts.create_voice_clone_prompt(
            ref_audio=(resample_to_24k(a_wav, int(a_sr)), 24000),
            ref_text=spec["ref_text"],
            preprocess_prompt=True,
        )
    has_norm_flag = "normalize_text" in inspect.signature(tts.generate).parameters
    return {
        "tts": tts,
        "voice_prompt": voice_prompt,
        "anchor_spec": spec,
        "orig_sr": orig_sr,
        "has_norm_flag": has_norm_flag,
        "device": dev,
    }


def synth_omnivoice_clause(
    engine: dict[str, Any],
    clause_text: str,
    num_step: int = 8,
    cuda_stream: Any = None,
    voice_prompt_override: Any = None,
    seed: int | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    tts = engine["tts"]
    vp = voice_prompt_override if voice_prompt_override is not None else engine["voice_prompt"]
    orig_sr = int(engine["orig_sr"])
    kw: dict[str, Any] = {
        "text": clause_text,
        "language": "ur",
        "voice_clone_prompt": vp,
        "num_step": int(num_step),
    }
    if engine["has_norm_flag"]:
        kw["normalize_text"] = False

    t_gen0 = time.perf_counter()
    if seed is not None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    if cuda_stream is not None:
        with torch.cuda.stream(cuda_stream):
            with torch.inference_mode():
                waves = _extract_waveforms_from_tts_output(tts.generate(**kw))
        cuda_stream.synchronize()
    else:
        with torch.inference_mode():
            waves = _extract_waveforms_from_tts_output(tts.generate(**kw))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    t_gen1 = time.perf_counter()

    w0 = waves[0] if waves else np.zeros(0, dtype=np.float32)
    clean_w = trim_silence_24k(clean_target_24k(resample_to_24k(w0, orig_sr)), lead_ms=15.0, trail_ms=25.0)
    t_clean1 = time.perf_counter()
    return clean_w, {
        "gpu_gen_ms": round(1000.0 * (t_gen1 - t_gen0), 2),
        "post_ms": round(1000.0 * (t_clean1 - t_gen1), 2),
        "total_ms": round(1000.0 * (t_clean1 - t_gen0), 2),
        "audio_sec": round(len(clean_w) / 24000.0, 3),
    }


class PersistentMouthWorker:

    def __init__(self, engine: dict[str, Any], num_step: int = 8) -> None:
        self.engine = engine
        self.num_step = int(num_step)
        dev = engine["device"]
        self.cuda_stream = torch.cuda.Stream(device=dev) if (dev.type == "cuda" and torch.cuda.is_available()) else None
        self._job_q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="hamnawa-mouth", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while True:
            job = self._job_q.get()
            if job is None:
                break
            kind = job.get("kind")
            if kind == "clause":
                t_deq = time.perf_counter()
                try:
                    wav, tinfo = synth_omnivoice_clause(
                        self.engine,
                        job["text"],
                        num_step=int(job.get("num_step", self.num_step)),
                        cuda_stream=self.cuda_stream,
                        voice_prompt_override=job.get("voice_prompt"),
                        seed=job.get("seed"),
                    )
                    t_ready = time.perf_counter()
                    player: PersistentStreamPlayer | None = job.get("player")
                    if player is not None and len(wav) > 0:
                        player.push_pcm(wav, trailing_pause_sec=_clause_pause_sec(job["text"]))
                    job["results"].append({
                        "idx": job["idx"],
                        "num_step": job["num_step"],
                        "seed": job["seed"],
                        "text": job["text"],
                        "enqueue_t": job["enqueue_t"],
                        "dequeue_t": t_deq,
                        "pcm_ready_t": t_ready,
                        "queue_wait_ms": round(1000.0 * (t_deq - job["enqueue_t"]), 2),
                        "wav": wav,
                        **tinfo,
                    })
                except Exception as exc:
                    job["errors"].append(f"{type(exc).__name__}: {exc}")
            elif kind == "end_turn":
                player = job.get("player")
                if player is not None:
                    player.end_turn_input()
                job["done_ev"].set()

    def enqueue_clause(
        self,
        idx: int,
        text: str,
        results: list[dict[str, Any]],
        errors: list[str],
        player: PersistentStreamPlayer | None = None,
        num_step: int | None = None,
        voice_prompt: Any = None,
        seed: int | None = None,
    ) -> float:
        t_enq = time.perf_counter()
        self._job_q.put({
            "kind": "clause",
            "idx": int(idx),
            "text": text,
            "enqueue_t": t_enq,
            "results": results,
            "errors": errors,
            "player": player,
            "num_step": self.num_step if num_step is None else int(num_step),
            "voice_prompt": voice_prompt,
            "seed": seed,
        })
        return t_enq

    def finish_turn(self, player: PersistentStreamPlayer | None = None, timeout_sec: float = 60.0) -> None:
        done_ev = threading.Event()
        self._job_q.put({"kind": "end_turn", "player": player, "done_ev": done_ev})
        if not done_ev.wait(timeout=timeout_sec):
            raise TimeoutError(f"PersistentMouthWorker timed out after {timeout_sec:.0f}s.")

    def stop(self) -> None:
        if not self._stop:
            self._stop = True
            self._job_q.put(None)
            self._thread.join(timeout=5.0)
