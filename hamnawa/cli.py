import argparse
from contextlib import nullcontext, redirect_stdout
import json
import logging
import os
from pathlib import Path
import sys
import warnings

from hamnawa.paths import DEFAULT_BRAIN, DEFAULT_EARS, DEFAULT_MOUTH, hamnawa_home, prepare_environment


def _allow_torch_log(record: logging.LogRecord) -> bool:
    return "Redirects are currently not supported" not in record.getMessage()


def _configure_logging() -> None:
    for name, value in (
        ("HF_HUB_DISABLE_SYMLINKS_WARNING", "1"),
        ("TRANSFORMERS_VERBOSITY", "error"),
        ("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1"),
        ("FOR_DISABLE_CONSOLE_CTRL_HANDLER", "1"),
    ):
        os.environ.setdefault(name, value)
    warnings.filterwarnings("ignore", module=r"^(transformers|huggingface_hub)(\.|$)")
    warnings.filterwarnings("ignore", message=r".*Redirects are currently not supported", module=r"^torch(\.|$)")
    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").addFilter(_allow_torch_log)


def _path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def _brain_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gguf", "--gguf-path", dest="gguf_path", type=_path, help="Use an existing GGUF file.")
    parser.add_argument("--llama-server", type=_path, help="Use an existing llama-server executable.")


def _model_flags(parser: argparse.ArgumentParser) -> None:
    _brain_paths(parser)
    parser.add_argument("--ears", "--ears-dir", dest="ears_dir", default=DEFAULT_EARS, help="Ears model ID or local directory.")
    parser.add_argument("--omnivoice-model", default=DEFAULT_MOUTH, help="OmniVoice model ID or local directory.")
    parser.add_argument("--brain", default=DEFAULT_BRAIN, help="Brain key in the local manifest.")
    parser.add_argument("--voice", dest="anchor_wav", type=_path, help="Reference voice WAV.")
    parser.add_argument("--voice-text", dest="anchor_text", help="Transcript of the reference voice WAV.")
    parser.add_argument("--persona", default="hamnawa", choices=("hamnawa", "qalb"), help="Assistant persona.")
    parser.add_argument("--no-facts", action="store_true", help="Disable the dated Pakistani facts card.")
    parser.add_argument("--first-clause-step", type=int, choices=(6, 8), default=8, help="Diffusion steps for the first clause.")
    parser.add_argument("--num-step", type=int, default=8, help="Diffusion steps for subsequent clauses.")
    parser.add_argument("--min-clause-letters", type=int, default=10, help="Minimum Urdu letters before clause commit.")
    parser.add_argument("--no-immediate-stop", action="store_true", help="Require whitespace after Urdu sentence punctuation.")
    parser.add_argument("--max-tokens", type=int, default=96, help="Maximum completion tokens.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Brain sampling temperature.")
    parser.add_argument("--ctx-size", type=int, default=4096, help="Brain context size.")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hamnawa", description="Local Pakistani Urdu speech-to-speech assistant.")
    parser.add_argument("--verbose", action="store_true", help="Keep third-party logs and warnings visible.")
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup", help="Resolve and download the assistant assets.")
    _brain_paths(setup)
    setup.add_argument("--dry-run", action="store_true", help="Show asset names and sizes without downloading.")

    talk = commands.add_parser("talk", help="Start a microphone conversation.")
    _model_flags(talk)
    talk.add_argument("--mic", "--mic-device", dest="mic_device", type=int, help="Microphone device index.")
    talk.add_argument("--list-mics", action="store_true", help="List microphone inputs and exit.")
    talk.add_argument("--ptt", "--push-to-talk", dest="push_to_talk", action="store_true", help="Use Enter-to-talk.")
    talk.add_argument("--save-session", type=_path, help="Directory for this session's WAV and JSONL files.")
    talk.add_argument("--text-console", action="store_true", help="Type Urdu into the console.")
    talk.add_argument("--no-play", action="store_true", help="Disable speaker playback.")
    talk.add_argument("--no-history", dest="history", action="store_false", help="Disable two-turn memory.")
    talk.add_argument("--silence-sec", type=float, default=0.75, help="VAD silence endpoint in seconds.")
    talk.add_argument("--vad-threshold", type=float, default=0.0, help="Fixed speech-band RMS threshold. Zero auto-calibrates.")
    talk.add_argument("--calibrate-sec", type=float, default=0.8, help="Room noise calibration in seconds.")
    talk.add_argument("--max-record-sec", type=float, default=15.0, help="Maximum utterance capture in seconds.")

    reply = commands.add_parser("reply", help="Run one assistant turn from a WAV file.")
    _model_flags(reply)
    reply.add_argument("--wav", required=True, type=_path, help="Input WAV.")
    reply.add_argument("--out", required=True, type=_path, help="Output 24 kHz WAV.")
    reply.add_argument("--json", action="store_true", help="Print the full turn result as JSON.")
    return parser


def _reply(args: argparse.Namespace, home: Path) -> int:
    with redirect_stdout(sys.stderr) if args.json else nullcontext():
        import soundfile as sf
        from hamnawa.assistant.capture import _preprocess_mic_utterance, _wake_gpu
        from hamnawa.assistant.live import HamnawaRuntime
        from hamnawa.assistant.voice import resolve_anchor_spec
        from hamnawa.ears.audio import load_audio_16k

        waveform = _preprocess_mic_utterance(load_audio_16k(args.wav))
        voice = resolve_anchor_spec(anchor_wav=args.anchor_wav, anchor_text=args.anchor_text, home=home)
        with HamnawaRuntime(
            brain_key=args.brain, gguf_path=args.gguf_path, ears_dir=args.ears_dir,
            omnivoice_model=args.omnivoice_model, anchor_spec=voice, persona=args.persona,
            use_facts=not args.no_facts, play_audio=False, num_step=args.num_step,
            first_clause_step=args.first_clause_step, min_clause_letters=args.min_clause_letters,
            immediate_urdu_stop=not args.no_immediate_stop, max_tokens=args.max_tokens,
            temperature=args.temperature, ctx_size=args.ctx_size, home=home, server_exe=args.llama_server,
        ) as runtime:
            _wake_gpu(runtime.device)
            result = runtime.run_audio_turn(waveform, play_this_turn=False, print_stream=False)
        sf.write(args.out, result.pop("wav_24k"), 24000, subtype="PCM_16")
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        heard = result.get("user_text") or result.get("heard") or ""
        spoken = result.get("spoken_text") or ""
        delay_ms = result.get("clock_b_ms")
        delay = f"{delay_ms} ms" if delay_ms is not None else "n/a"
        print(f"Heard:  {heard}")
        print(f"Reply:  {spoken}")
        print(f"Route:  {result['action']}   Delay to first audio: {delay}   Audio: {result.get('audio_sec', 0)} s")
        print(f"Saved:  {args.out}")
    return 0


def _talk(args: argparse.Namespace, home: Path) -> int:
    try:
        if args.list_mics:
            from hamnawa.assistant.live import _print_input_mics

            return _print_input_mics()
        prepare_environment(home)
        from hamnawa.assistant.live import run_live_session

        return_code = run_live_session(args, home)
    except KeyboardInterrupt:
        return_code = 0
    if return_code == 0:
        print("[Hamnawa] Session ended.")
    return return_code


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.verbose:
        _configure_logging()
    home = hamnawa_home()
    if args.command == "setup":
        from hamnawa.brain.setup import setup

        try:
            return setup(home, dry_run=args.dry_run, llama_server=args.llama_server, gguf=args.gguf_path)
        except (OSError, RuntimeError) as exc:
            parser.exit(1, f"{exc}\n")
    if args.anchor_text and not args.anchor_wav and not (args.command == "talk" and args.list_mics):
        parser.error("--voice-text requires --voice")
    if args.command == "talk":
        return _talk(args, home)
    prepare_environment(home)
    return _reply(args, home)


if __name__ == "__main__":
    raise SystemExit(main())
