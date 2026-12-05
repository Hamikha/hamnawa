from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
import gc
import json
from pathlib import Path
import re
import time
from typing import Any
import numpy as np
from scipy.signal import resample_poly
import torch
from hamnawa.assistant.capture import VadUtteranceDetector, _calibrate_room_noise, _pick_mic_sample_rate, _preprocess_mic_utterance, _record_turn_ptt, _record_turn_vad, _wake_gpu, ears_to_brain_text
from hamnawa.assistant.playback import PersistentStreamPlayer
from hamnawa.assistant.voice import resolve_anchor_spec, fill_voice_text
from hamnawa.brain.chat import stream_chat_completion
from hamnawa.brain.prompt import ASSISTANT_NAME_EN, ASSISTANT_NAME_UR, build_system_prompt
from hamnawa.brain.server import LlamaServerProcess, default_llama_server_path, resolve_gguf_from_manifest
from hamnawa.ears.decode import UrduASRFrontEnd
from hamnawa.mouth.audio import count_urdu_letters, _find_safe_urdu_split_v2, join_audio_chunks_v2
from hamnawa.mouth.omnivoice import DEFAULT_OMNIVOICE_MODEL, PersistentMouthWorker, _clause_pause_sec, load_omnivoice_engine, synth_omnivoice_clause
from hamnawa.paths import DEFAULT_EARS, hamnawa_home, print_gpu
from hamnawa.text.calc import calculation_for
from hamnawa.text.voice import VOICE_NORM_VERSION, VoiceStreamNormalizer, normalize_urdu_for_voice


class FastClauseChunker:

    def __init__(
        self,
        min_letters: int = 10,
        immediate_urdu_stop: bool = True,
        max_unpunct_words: int = 16,
    ) -> None:
        self.min_letters = int(min_letters)
        self.immediate_urdu_stop = bool(immediate_urdu_stop)
        self.max_unpunct_words = int(max_unpunct_words)
        self._buf: str = ""
        self._emitted_count: int = 0

    def push(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        emitted: list[str] = []
        while True:
            chunk = self._try_pop_ready()
            if chunk is None:
                break
            emitted.append(chunk)
            self._emitted_count += 1
        return emitted

    def _try_pop_ready(self) -> str | None:

        for m in re.finditer(r"([۔؟!،]|[.?])\s+", self._buf):
            punct = m.group(1)
            p_idx = m.start(1)
            if punct == "." and p_idx > 0 and self._buf[p_idx - 1].isdigit():
                continue
            cand = self._buf[: m.start() + 1].strip()
            if count_urdu_letters(cand) >= self.min_letters:
                self._buf = self._buf[m.end() :]
                return cand


        if self.immediate_urdu_stop:
            for m in re.finditer(r"[۔؟]", self._buf):
                cand = self._buf[: m.end()].strip()
                if count_urdu_letters(cand) >= self.min_letters:
                    self._buf = self._buf[m.end() :].lstrip()
                    return cand


        ends_space = bool(self._buf) and self._buf[-1].isspace()
        stripped = self._buf.strip()
        if not stripped:
            return None
        words = stripped.split()
        complete_words = words if ends_space else words[:-1]
        if len(complete_words) >= self.max_unpunct_words:
            split_k = _find_safe_urdu_split_v2(
                complete_words,
                min_words=8,
                min_letters=max(self.min_letters, 24),
                max_words=self.max_unpunct_words - 1,
            )
            k = split_k if split_k is not None else (self.max_unpunct_words - 2)
            head = " ".join(complete_words[:k]).strip()
            if count_urdu_letters(head) >= self.min_letters:
                rem_words = complete_words[k:] + ([] if ends_space else [words[-1]])
                self._buf = " ".join(rem_words) + (" " if ends_space else "")
                return head
        return None

    def flush(self) -> list[str]:
        rem = self._buf.strip()
        self._buf = ""
        if not rem:
            return []
        self._emitted_count += 1
        return [rem]


class HamnawaRuntime:

    def __init__(
        self,
        brain_key: str = "gemma4_26b_a4b",
        gguf_path: Path | str | None = None,
        ears_dir: Path | str = DEFAULT_EARS,
        omnivoice_model: str = DEFAULT_OMNIVOICE_MODEL,
        anchor_spec: dict[str, Any] | None = None,
        persona: str = "hamnawa",
        use_facts: bool = True,
        play_audio: bool = True,
        num_step: int = 8,
        min_clause_letters: int = 10,
        immediate_urdu_stop: bool = True,
        max_tokens: int = 96,
        temperature: float = 0.0,
        ctx_size: int = 4096,
        log_dir: Path | None = None,
        pytorch_vram_fraction: float = 0.35,
        first_clause_step: int = 8,
        home: Path | None = None,
        server_exe: Path | str | None = None,
    ) -> None:
        self.home = home or hamnawa_home()
        self.server_exe = Path(server_exe).expanduser().resolve() if server_exe else default_llama_server_path(self.home)
        self.brain_key = str(brain_key)
        self.gguf_path = Path(gguf_path).expanduser().resolve() if gguf_path else resolve_gguf_from_manifest(self.home, self.brain_key)
        self.ears_dir = str(Path(ears_dir).expanduser().resolve()) if Path(ears_dir).expanduser().is_dir() else str(ears_dir)
        self.omnivoice_model = str(omnivoice_model)
        self.anchor_spec = anchor_spec or resolve_anchor_spec(home=self.home)
        self.persona = str(persona)
        self.use_facts = bool(use_facts)
        self.first_clause_step = first_clause_step
        self.play_audio = bool(play_audio)
        self.num_step = int(num_step)
        self.min_clause_letters = int(min_clause_letters)
        self.immediate_urdu_stop = bool(immediate_urdu_stop)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.ctx_size = int(ctx_size)
        self.log_dir = log_dir or (self.home / "logs")
        self.pytorch_vram_fraction = float(pytorch_vram_fraction)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ears: Any = None
        self.mouth_engine: dict[str, Any] | None = None
        self.mouth_worker: PersistentMouthWorker | None = None
        self.player: PersistentStreamPlayer | None = None
        self.server: LlamaServerProcess | None = None
        self.offload_info: dict[str, Any] = {}
        self.cold_start_sec: float = 0.0
        self._cached_prompt_day: date | None = None
        self._cached_system_prompt: str = ""

    def current_system_prompt(self) -> str:
        today = date.today()
        if self._cached_prompt_day != today or not self._cached_system_prompt:
            self._cached_system_prompt = build_system_prompt(
                use_facts_sheet=self.use_facts,
                persona=self.persona,
                now=datetime.now(),
            )
            self._cached_prompt_day = today
        return self._cached_system_prompt

    def start(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            if torch.cuda.is_available():
                try:
                    torch.cuda.set_per_process_memory_fraction(self.pytorch_vram_fraction, 0)
                except Exception as exc:
                    print(f"[Boot Warn] set_per_process_memory_fraction({self.pytorch_vram_fraction}) skipped: {exc}")

            print_gpu(self.device)

            print(f"[Boot] Loading v4 Whisper Ears: {self.ears_dir}")
            self.ears = UrduASRFrontEnd(
                model_path=str(self.ears_dir),
                device=str(self.device),
                prefer_silero=True,
                allow_empty=True,
            )

            print(
                f"[Boot] Loading OmniVoice ov_s{self.num_step} Mouth ({self.omnivoice_model}) "
                f"| Anchor: {self.anchor_spec['anchor_id']} ({self.anchor_spec['wav_path'].name})"
            )
            self.anchor_spec = fill_voice_text(self.anchor_spec, self.ears)
            self.mouth_engine = load_omnivoice_engine(
                model_id=self.omnivoice_model,
                anchor_spec=self.anchor_spec,
                device=self.device,
            )

            _ = synth_omnivoice_clause(self.mouth_engine, "آج موسم بہت اچھا ہے۔", num_step=self.num_step)
            self.mouth_worker = PersistentMouthWorker(self.mouth_engine, num_step=self.num_step)

            self.player = PersistentStreamPlayer(sample_rate=24000, enabled=self.play_audio)

            self.log_dir.mkdir(parents=True, exist_ok=True)
            srv_log = self.log_dir / f"llama_server_{self.brain_key}.log"
            print(f"[Boot] Starting llama-server.exe ({self.brain_key}: {self.gguf_path.name}, -lv 4)...")
            self.server = LlamaServerProcess(
                model_path=self.gguf_path,
                server_exe=self.server_exe,
                ctx_size=self.ctx_size,
                n_gpu_layers=999,
                parallel_slots=1,
                reasoning_budget=0,
                log_verbosity=4,
                log_path=srv_log,
            )
            self.offload_info = self.server.start()
            print(
                f"[Boot] GPU Offload: {self.offload_info.get('offload_status')} "
                f"({self.offload_info.get('offloaded_layers')}/{self.offload_info.get('total_layers')} layers, "
                f"KV_on_CUDA={self.offload_info.get('kv_on_cuda')}, "
                f"CUDA_model_MiB={self.offload_info.get('cuda_model_mib')})"
            )


            print("[Boot] Warming KV prefix cache + dedicated Mouth stream + 1 discarded full turn...")
            warm_res: list[dict[str, Any]] = []
            warm_err: list[str] = []
            self.mouth_worker.enqueue_clause(0, "السلام علیکم، کیا حال ہے؟", warm_res, warm_err, player=None)
            self.mouth_worker.finish_turn(player=None, timeout_sec=30.0)
            if warm_err or not warm_res:
                raise RuntimeError(f"Mouth stream warmup failed: {warm_err[0] if warm_err else 'empty output'}")
            warm_wav24 = warm_res[0]["wav"]
            pad = np.zeros(int(0.15 * 24000), dtype=np.float32)
            warm_16k = resample_poly(np.concatenate([pad, warm_wav24, pad]), 2, 3).astype(np.float32)
            _ = self.run_audio_turn(warm_16k, history=None, play_this_turn=False, print_stream=False)

            self.cold_start_sec = round(time.perf_counter() - t0, 2)
            print(
                f"[Boot] {ASSISTANT_NAME_EN} ({ASSISTANT_NAME_UR}) ready in {self.cold_start_sec:.1f}s "
                f"| Playback: {self.player.backend_name} | Norm: {VOICE_NORM_VERSION}"
            )
            return {
                "cold_start_sec": self.cold_start_sec,
                "offload_info": self.offload_info,
                "anchor_id": self.anchor_spec["anchor_id"],
                "playback_backend": self.player.backend_name,
            }
        except BaseException:
            self.close()
            raise

    def run_text_turn(
        self,
        user_text: str,
        history: list[dict[str, str]] | None = None,
        play_this_turn: bool | None = None,
        print_stream: bool = True,
        t_ref: float | None = None,
        ears_ms: float = 0.0,
        voice_prompt_override: Any = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        assert self.server is not None and self.mouth_worker is not None and self.player is not None
        do_play = self.play_audio if play_this_turn is None else bool(play_this_turn)
        active_player = self.player if do_play else None

        t0 = t_ref if t_ref is not None else time.perf_counter()
        calc = calculation_for(user_text, history) if self.persona == "hamnawa" else None
        if calc is not None:
            if print_stream:
                print(f"[{ASSISTANT_NAME_EN}] {calc.text}")
            return self.speak_scripted(calc.text, do_play, t0, ears_ms, action=calc.action,
                                       calc_route=calc.route, user_text=user_text,
                                       voice_prompt_override=voice_prompt_override, seed=seed)
        if active_player is not None:
            active_player.begin_turn()

        sys_prompt = self.current_system_prompt()
        messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        if history:
            messages.extend(history[-4:])
        messages.append({"role": "user", "content": user_text})

        vnorm = VoiceStreamNormalizer()
        chunker = FastClauseChunker(
            min_letters=self.min_clause_letters,
            immediate_urdu_stop=self.immediate_urdu_stop,
        )
        clause_results: list[dict[str, Any]] = []
        clause_errors: list[str] = []
        enqueued_clauses: list[str] = []
        t_brain_start = time.perf_counter()
        t_first_content: float | None = None
        t_first_clause: float | None = None
        done_evt: dict[str, Any] = {}
        last_delta = server_done = None

        def enqueue(text: str) -> None:
            nonlocal t_first_clause
            idx = len(enqueued_clauses)
            enqueued_clauses.append(text)
            queued = self.mouth_worker.enqueue_clause(
                idx, text, clause_results, clause_errors, player=active_player,
                num_step=self.first_clause_step if idx == 0 else self.num_step,
                voice_prompt=voice_prompt_override, seed=None if seed is None else seed + idx,
            )
            if idx == 0:
                t_first_clause = queued

        if print_stream:
            print(f"[{ASSISTANT_NAME_EN}] ", end="", flush=True)

        turn_finished = False
        try:
            for evt in stream_chat_completion(
                messages=messages,
                host=self.server.host,
                port=self.server.port,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                enable_thinking=False,
                cache_prompt=True,
            ):
                etype = evt["type"]
                if etype == "delta":
                    last_delta = float(evt["t"])
                    if t_first_content is None:
                        t_first_content = float(evt["t"])
                    norm_d = vnorm.push_text(evt["text"])
                    if norm_d:
                        if print_stream:
                            print(norm_d, end="", flush=True)
                        for c in chunker.push(norm_d):
                            enqueue(c)
                elif etype == "done":
                    server_done = time.perf_counter()
                    done_evt = evt

            tail_norm = vnorm.flush()
            if tail_norm:
                if print_stream:
                    print(tail_norm, end="", flush=True)
                for c in chunker.push(tail_norm):
                    enqueue(c)

            for c in chunker.flush():
                enqueue(c)

            if print_stream:
                print("", flush=True)

            self.mouth_worker.finish_turn(player=active_player, timeout_sec=60.0)
            turn_finished = True
        finally:
            if not turn_finished:
                try:
                    self.mouth_worker.finish_turn(player=active_player, timeout_sec=15.0)
                except Exception:
                    if active_player is not None:
                        active_player.end_turn_input()

        play_stats = active_player.wait_turn_done(timeout_sec=45.0) if active_player is not None else {
            "first_present_t": None,
            "callback_underruns": 0,
            "backend": "none",
        }

        if clause_errors:
            raise RuntimeError(f"Mouth worker error: {clause_errors[0]}")

        raw_text = str(done_evt.get("raw_text") or "")
        spoken_text = " ".join(enqueued_clauses)
        clause_results.sort(key=lambda x: int(x["idx"]))

        waves = [cr["wav"] for cr in clause_results if len(cr["wav"]) > 0]
        texts = [cr["text"] for cr in clause_results if len(cr["wav"]) > 0]
        if waves:
            joined_wav, _ = join_audio_chunks_v2(waves, texts)
        else:
            joined_wav = np.zeros(0, dtype=np.float32)


        t_first_pcm = float(clause_results[0]["pcm_ready_t"]) if clause_results else None
        clock_b_ms = round(1000.0 * (t_first_pcm - t0), 1) if t_first_pcm is not None else None
        present_ms = (
            round(1000.0 * (float(play_stats["first_present_t"]) - t0), 1)
            if play_stats.get("first_present_t") is not None
            else None
        )
        brain_first_content_ms = (
            round(1000.0 * (t_first_content - t_brain_start), 1) if t_first_content is not None else None
        )
        clause_wait_ms = (
            round(1000.0 * (t_first_clause - t_first_content), 1)
            if (t_first_clause is not None and t_first_content is not None)
            else None
        )
        mouth_first_ms = (
            round(1000.0 * (t_first_pcm - t_first_clause), 1)
            if (t_first_pcm is not None and t_first_clause is not None)
            else None
        )


        sim_underruns = 0
        if len(clause_results) > 1:
            play_end_t = float(clause_results[0]["pcm_ready_t"]) + len(clause_results[0]["wav"]) / 24000.0 + _clause_pause_sec(clause_results[0]["text"])
            for cr in clause_results[1:]:
                if float(cr["pcm_ready_t"]) > play_end_t + 0.005:
                    sim_underruns += 1
                    play_end_t = float(cr["pcm_ready_t"]) + len(cr["wav"]) / 24000.0 + _clause_pause_sec(cr["text"])
                else:
                    play_end_t += len(cr["wav"]) / 24000.0 + _clause_pause_sec(cr["text"])

        clause_telemetry = [
            {k: v for k, v in cr.items() if k != "wav"} for cr in clause_results
        ]
        return {
            "action": "reply",
            "calc_route": None,
            "first_clause_enq_ms": round((t_first_clause - t0) * 1000, 2) if t_first_clause is not None else None,
            "last_delta_ms": round((last_delta - t0) * 1000, 2) if last_delta is not None else None,
            "server_done_ms": round((server_done - t0) * 1000, 2) if server_done is not None else None,
            "first_pcm_ms": clock_b_ms,
            "user_text": user_text,
            "raw_text": raw_text,
            "spoken_text": spoken_text,
            "clauses": enqueued_clauses,
            "n_clauses": len(clause_results),
            "ears_ms": round(float(ears_ms), 1),
            "brain_first_content_ms": brain_first_content_ms,
            "clause_wait_ms": clause_wait_ms,
            "mouth_first_ms": mouth_first_ms,
            "clock_b_ms": clock_b_ms,
            "first_present_ms": present_ms,
            "callback_underruns": play_stats["callback_underruns"] if play_stats["backend"] == "sounddevice" else None,
            "sim_underruns": sim_underruns,
            "audio_sec": round(len(joined_wav) / 24000.0, 3),
            "finish_reason": str(done_evt.get("finish_reason") or ""),
            "reasoning_chunks": int(done_evt.get("reasoning_chunks") or 0),
            "timings": done_evt.get("timings") or {},
            "clause_telemetry": clause_telemetry,
            "wav_24k": joined_wav,
        }

    def speak_scripted(
        self,
        scripted_text: str,
        play_this_turn: bool | None = None,
        t_ref: float | None = None,
        ears_ms: float = 0.0,
        *, action: str = "repeat", calc_route: str | None = None, user_text: str = "",
        voice_prompt_override: Any = None, seed: int | None = None,
    ) -> dict[str, Any]:
        if action not in ("repeat", "clarify", "calc"):
            raise ValueError(f"Unknown scripted action {action!r}")
        assert self.mouth_worker is not None and self.player is not None
        do_play = self.play_audio if play_this_turn is None else bool(play_this_turn)
        active_player = self.player if do_play else None
        t0 = t_ref if t_ref is not None else time.perf_counter()
        if active_player is not None:
            active_player.begin_turn()

        norm_txt = normalize_urdu_for_voice(scripted_text)
        clause_results: list[dict[str, Any]] = []
        clause_errors: list[str] = []
        t_enq = self.mouth_worker.enqueue_clause(
            idx=0,
            text=norm_txt,
            num_step=self.first_clause_step, seed=seed, voice_prompt=voice_prompt_override,
            results=clause_results,
            errors=clause_errors,
            player=active_player,
        )
        self.mouth_worker.finish_turn(player=active_player, timeout_sec=30.0)
        play_stats = active_player.wait_turn_done(timeout_sec=30.0) if active_player is not None else {
            "first_present_t": None,
            "callback_underruns": 0,
            "backend": "none",
        }
        if clause_errors:
            raise RuntimeError(f"Mouth worker error on scripted reply: {clause_errors[0]}")

        wav = clause_results[0]["wav"] if clause_results else np.zeros(0, dtype=np.float32)
        t_pcm = float(clause_results[0]["pcm_ready_t"]) if clause_results else None
        return {
            "action": action,
            "calc_route": calc_route,
            "user_text": user_text,
            "first_clause_enq_ms": round((t_enq - t0) * 1000, 2),
            "last_delta_ms": None,
            "server_done_ms": None,
            "first_pcm_ms": round((t_pcm - t0) * 1000, 1) if t_pcm is not None else None,
            "raw_text": scripted_text,
            "spoken_text": norm_txt,
            "clauses": [norm_txt],
            "n_clauses": len(clause_results),
            "ears_ms": round(float(ears_ms), 1),
            "brain_first_content_ms": 0.0,
            "clause_wait_ms": 0.0,
            "mouth_first_ms": round(1000.0 * (t_pcm - t_enq), 1) if t_pcm is not None else None,
            "clock_b_ms": round(1000.0 * (t_pcm - t0), 1) if t_pcm is not None else None,
            "first_present_ms": (
                round(1000.0 * (float(play_stats["first_present_t"]) - t0), 1)
                if play_stats.get("first_present_t") is not None
                else None
            ),
            "callback_underruns": play_stats["callback_underruns"] if play_stats["backend"] == "sounddevice" else None,
            "sim_underruns": 0,
            "audio_sec": round(len(wav) / 24000.0, 3),
            "wav_24k": wav,
        }

    def run_audio_turn(
        self,
        wav_16k: np.ndarray,
        history: list[dict[str, str]] | None = None,
        play_this_turn: bool | None = None,
        print_stream: bool = True,
        vad_commit_t: float | None = None,
        voice_prompt_override: Any = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        assert self.ears is not None
        t_start = vad_commit_t if vad_commit_t is not None else time.perf_counter()
        t_ears0 = time.perf_counter()
        text_in, scripted, info = ears_to_brain_text(self.ears, wav_16k)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ears_ms = 1000.0 * (time.perf_counter() - t_ears0)

        asr_meta = {
            "heard": str(info.get("text") or ""),
            "raw_heard": str(info.get("raw_text") or ""),
            **{k: info.get(k) for k in ("vad_ms", "asr_ms", "speech_sec", "decoded_tokens")},
            "avg_logprob": info.get("avg_logprob"),
            "rejected": bool(info.get("rejected")),
            "reason": str(info.get("reason") or ""),
            "ears_ms": round(ears_ms, 1),
        }

        if text_in is None and scripted is None:
            return {
                "action": "ignore",
                "calc_route": None,
                "clock_b_ms": None,
                "wav_24k": np.zeros(0, dtype=np.float32),
                **asr_meta,
            }

        if scripted is not None:
            if print_stream:
                print(f"[Ears] Unclear speech ({asr_meta['reason']}); asking to repeat...")
                print(f"[{ASSISTANT_NAME_EN}] {scripted}")
            res = self.speak_scripted(
                scripted,
                seed=seed, voice_prompt_override=voice_prompt_override,
                play_this_turn=play_this_turn,
                t_ref=t_start,
                ears_ms=ears_ms,
            )
            res.update(asr_meta)
            return res

        assert text_in is not None
        if print_stream:
            print(f"[You] {text_in}")
        res = self.run_text_turn(
            user_text=text_in,
            history=history,
            play_this_turn=play_this_turn,
            print_stream=print_stream,
            t_ref=t_start,
            ears_ms=ears_ms,
            voice_prompt_override=voice_prompt_override,
            seed=seed,
        )
        res.update(asr_meta)
        return res

    def close(self) -> None:
        try:
            self._close_resource("mouth_worker", "stop")
        finally:
            try:
                self._close_resource("player", "close")
            finally:
                self._close_resource("server", "stop")

    def _close_resource(self, name: str, method: str) -> None:
        resource = getattr(self, name)
        if resource is None:
            return
        try:
            getattr(resource, method)()
        except KeyboardInterrupt:
            pass
        except Exception as exc:
            print(f"[Shutdown Warn] {name}: {exc}")
        finally:
            setattr(self, name, None)

    def __enter__(self) -> HamnawaRuntime:
        self.start()
        return self

    def __exit__(self, _et: Any, _ev: Any, _tb: Any) -> None:
        self.close()


def _print_input_mics() -> int:
    try:
        import sounddevice as sd
    except Exception as exc:
        print(f"[ERROR] sounddevice not installed: {exc}")
        return 1
    print("\nAvailable input microphones:")
    for idx, dev in enumerate(sd.query_devices()):
        if int(dev.get("max_input_channels", 0)) > 0:
            mark = " (default)" if idx == sd.default.device[0] else ""
            print(
                f"  [{idx:2d}] {dev['name']} "
                f"(ch={dev['max_input_channels']}, sr={int(dev['default_samplerate'])} Hz){mark}"
            )
    return 0


def _save_turn_artifacts(
    sess_dir: Path,
    turn: int,
    raw_user_wav: np.ndarray | None,
    proc_user_wav: np.ndarray | None,
    asst_wav: np.ndarray | None,
    row: dict[str, Any],
) -> None:
    import soundfile as sf

    for label, wav, sr, fname in (
        ("raw_user", raw_user_wav, 16000, f"turn_{turn:03d}_user_raw.wav"),
        ("proc_user", proc_user_wav, 16000, f"turn_{turn:03d}_user.wav"),
        ("assistant", asst_wav, 24000, f"turn_{turn:03d}_assistant.wav"),
    ):
        if wav is None or len(wav) == 0:
            continue
        try:
            sf.write(str(sess_dir / fname), np.clip(wav, -1.0, 1.0), sr, subtype="PCM_16")
        except Exception as exc:
            print(f"[IO Warn] Turn {turn} {label} WAV write failed: {exc}")

    line = json.dumps(row, ensure_ascii=False) + "\n"
    for attempt in range(4):
        try:
            with (sess_dir / "turns.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(line)
            return
        except Exception as exc:
            if attempt == 3:
                print(f"[IO Warn] Turn {turn} turns.jsonl write failed: {exc}")
            else:
                time.sleep(0.15 * (attempt + 1))


def run_live_session(args: argparse.Namespace, home: Path) -> int:
    if args.list_mics:
        return _print_input_mics()

    anchor_spec = resolve_anchor_spec(
        anchor_wav=args.anchor_wav,
        anchor_text=args.anchor_text,
        home=home,
    )
    sess_dir = args.save_session
    if sess_dir is not None:
        sess_dir.mkdir(parents=True, exist_ok=True)

    sd: Any = None
    mic_sr = 16000
    mic_ch = 1
    mic_name = "console"
    detector: VadUtteranceDetector | None = None

    if not args.text_console:
        try:
            import sounddevice as _sd

            sd = _sd
        except Exception as exc:
            raise SystemExit(f"[ERROR] sounddevice is required for microphone mode ({exc}).")
        mic_sr, mic_ch, mic_name = _pick_mic_sample_rate(sd, args.mic_device)
        if not args.push_to_talk:
            if args.vad_threshold > 0.0:
                speech_thresh = float(args.vad_threshold)
                print(f"[Voice] Mic: {mic_name} ({mic_sr} Hz, ch={mic_ch}) | Fixed VAD={speech_thresh:.4f}")
            else:
                print(f"[Voice] Mic: {mic_name} ({mic_sr} Hz, ch={mic_ch}) | Calibrating room noise ({args.calibrate_sec:.1f}s, stay quiet)...")
                noise_rms = _calibrate_room_noise(sd, args.mic_device, mic_sr, channels=mic_ch, duration_sec=args.calibrate_sec)
                speech_thresh = max(0.004, min(0.025, noise_rms * 2.8))
                print(f"[Voice] Ambient RMS={noise_rms:.4f} -> Auto VAD threshold={speech_thresh:.4f} | silence={args.silence_sec:.2f}s")
            detector = VadUtteranceDetector(
                sample_rate=mic_sr,
                frame_ms=30,
                speech_thresh=speech_thresh,
                silence_sec=args.silence_sec,
                pre_roll_sec=0.35,
                onset_frames=3,
                min_speech_sec=0.35,
                max_record_sec=args.max_record_sec,
            )

    disk_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hamnawa-io") if sess_dir is not None else None
    history: list[dict[str, str]] = []
    turn = 0

    try:
        with HamnawaRuntime(
            brain_key=args.brain,
            gguf_path=args.gguf_path,
            ears_dir=args.ears_dir,
            omnivoice_model=args.omnivoice_model,
            anchor_spec=anchor_spec,
            persona=args.persona,
            use_facts=not args.no_facts,
            play_audio=not args.no_play,
            num_step=args.num_step,
            first_clause_step=args.first_clause_step,
            min_clause_letters=args.min_clause_letters,
            immediate_urdu_stop=not args.no_immediate_stop,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            ctx_size=args.ctx_size,
            log_dir=sess_dir / "server_logs" if sess_dir is not None else None,
            home=home, server_exe=args.llama_server,
        ) as rt:
            gc.collect()
            print(f"\n================ {ASSISTANT_NAME_EN} ({ASSISTANT_NAME_UR}) Live v6 ================")
            print(
                f"Brain: {rt.brain_key} | Mouth: OmniVoice s{rt.num_step} ({rt.anchor_spec['anchor_id']}) | "
                f"History: {'last 2 turns' if args.history else 'off'} | Session: {sess_dir.name if sess_dir is not None else 'saving disabled'}"
            )
            if args.text_console:
                print("Console mode: type Urdu text and press Enter (type 'q' to quit).")
            elif args.push_to_talk:
                print("Push-to-Talk mode: press Enter to record, Enter to stop ('q' to quit).")
            else:
                print("Hands-Free VAD mode: speak naturally in Pakistani Urdu. Press Ctrl+C to quit.")
            print("=========================================================================\n")

            while True:
                try:
                    if args.text_console:
                        txt = input("\n[You] ").strip()
                        if txt.lower() in ("q", "quit", "exit"):
                            break
                        if not txt:
                            continue
                        turn += 1
                        try:
                            res = rt.run_text_turn(
                                user_text=txt,
                                history=history if args.history else None,
                                print_stream=True,
                            )
                        except EOFError:
                            break
                        except Exception as exc:
                            print(f"\n[Turn Error] {type(exc).__name__}: {exc}")
                            continue
                        asst_wav = res.pop("wav_24k", None)
                        if args.history and res.get("raw_text"):
                            history.append({"role": "user", "content": txt})
                            history.append({"role": "assistant", "content": res["raw_text"]})
                            history = history[-4:]
                        print(
                            f"  [Timing] Clock B={res.get('clock_b_ms')} ms "
                            f"(1stTok={res.get('brain_first_content_ms')} | ClauseWait={res.get('clause_wait_ms')} | "
                            f"Mouth={res.get('mouth_first_ms')} | Underruns={res.get('callback_underruns')})"
                        )
                        row = {"turn": turn, "mode": "console", **res}
                        if disk_pool is not None:
                            disk_pool.submit(_save_turn_artifacts, sess_dir, turn, None, None, asst_wav, row)
                        continue

                    if args.push_to_talk:
                        user_wav = _record_turn_ptt(
                            sd, args.mic_device, mic_sr, channels=mic_ch, max_record_sec=args.max_record_sec
                        )
                        if user_wav is None:
                            break
                        vad_commit_t = time.perf_counter()
                        last_voiced_t = vad_commit_t
                    else:
                        assert detector is not None
                        user_wav = _record_turn_vad(
                            sd, args.mic_device, mic_sr, mic_ch, detector, device=rt.device
                        )
                        vad_commit_t = getattr(detector, "last_utterance_commit_t", None) or time.perf_counter()
                        last_voiced_t = getattr(detector, "last_utterance_voiced_t", None) or vad_commit_t
                except EOFError:
                    break

                if len(user_wav) < int(0.30 * 16000):
                    continue

                raw_user_wav = user_wav.copy()
                proc_user_wav = _preprocess_mic_utterance(user_wav)
                _wake_gpu(rt.device)

                turn += 1
                try:
                    res = rt.run_audio_turn(
                        wav_16k=proc_user_wav,
                        history=history if args.history else None,
                        print_stream=True,
                        vad_commit_t=vad_commit_t,
                    )
                except EOFError:
                    break
                except Exception as exc:
                    print(f"\n[Turn Error] {type(exc).__name__}: {exc}")
                    continue
                asst_wav = res.pop("wav_24k", None)

                if res.get("action") in ("reply", "calc", "clarify") and args.history and res.get("raw_text"):
                    history.append({"role": "user", "content": res["user_text"]})
                    history.append({"role": "assistant", "content": res["raw_text"]})
                    history = history[-4:]

                vad_wait_ms = round(1000.0 * max(0.0, vad_commit_t - last_voiced_t), 1)
                if res.get("action") != "ignore":
                    print(
                        f"  [Timing] VAD_wait={vad_wait_ms:.0f}ms | Clock B={res.get('clock_b_ms')} ms "
                        f"(Ears={res.get('ears_ms')} | 1stTok={res.get('brain_first_content_ms')} | "
                        f"ClauseWait={res.get('clause_wait_ms')} | Mouth={res.get('mouth_first_ms')} | "
                        f"Present={res.get('first_present_ms')} | Underruns={res.get('callback_underruns')})"
                    )
                    if not args.push_to_talk and not args.no_play:
                        time.sleep(0.25)

                row = {
                    "turn": turn,
                    "mode": "ptt" if args.push_to_talk else "vad",
                    "user_sec": round(len(proc_user_wav) / 16000.0, 2),
                    "vad_wait_ms": vad_wait_ms,
                    "brain": rt.brain_key,
                    "anchor_id": rt.anchor_spec["anchor_id"],
                    **res,
                }
                if disk_pool is not None:
                    disk_pool.submit(_save_turn_artifacts, sess_dir, turn, raw_user_wav, proc_user_wav, asst_wav, row)
    finally:
        if disk_pool is not None:
            try:
                disk_pool.shutdown(wait=True)
            except KeyboardInterrupt:
                pass
            except Exception as exc:
                print(f"[Shutdown Warn] Session writer: {exc}")

    if sess_dir is not None:
        print(f"[{ASSISTANT_NAME_EN}] Logs saved to {sess_dir}")
    return 0
