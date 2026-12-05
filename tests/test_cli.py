from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hamnawa import cli
from hamnawa.assistant import live
from hamnawa.assistant.playback import PersistentStreamPlayer
from hamnawa.brain.server import LlamaServerProcess


class ShutdownTests(unittest.TestCase):
    def test_second_interrupt_and_audio_cleanup_error_do_not_skip_server(self):
        runtime = live.HamnawaRuntime.__new__(live.HamnawaRuntime)
        runtime.brain_key = "test-brain"
        runtime.num_step = 8
        runtime.anchor_spec = {"anchor_id": "test"}
        runtime.start = Mock()
        cleanup = Mock()
        cleanup.stop_mouth.side_effect = KeyboardInterrupt
        cleanup.close_playback.side_effect = OSError("device closed")
        runtime.mouth_worker = SimpleNamespace(stop=cleanup.stop_mouth)
        runtime.player = SimpleNamespace(close=cleanup.close_playback)
        runtime.server = SimpleNamespace(stop=cleanup.stop_server)
        output, errors = io.StringIO(), io.StringIO()
        with (
            patch.object(cli, "prepare_environment"),
            patch.object(live, "resolve_anchor_spec"),
            patch.object(live, "HamnawaRuntime", return_value=runtime),
            patch("builtins.input", side_effect=KeyboardInterrupt),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            status = cli.main(["--verbose", "talk", "--text-console"])
        self.assertEqual(status, 0)
        self.assertEqual(output.getvalue().splitlines()[-1], "[Hamnawa] Session ended.")
        self.assertEqual(output.getvalue().count("[Hamnawa] Session ended."), 1)
        self.assertEqual(errors.getvalue(), "")
        self.assertEqual([call[0] for call in cleanup.mock_calls],
                         ["stop_mouth", "close_playback", "stop_server"])
        self.assertIsNone(runtime.mouth_worker)
        self.assertIsNone(runtime.player)
        self.assertIsNone(runtime.server)

    def test_playback_close_is_attempted_when_stop_is_interrupted(self):
        player = PersistentStreamPlayer.__new__(PersistentStreamPlayer)
        stream = Mock()
        stream.stop.side_effect = KeyboardInterrupt
        player._stream = stream
        player.close()
        stream.close.assert_called_once_with()
        self.assertIsNone(player._stream)

    def test_llama_stop_kills_when_terminate_is_interrupted(self):
        server = LlamaServerProcess.__new__(LlamaServerProcess)
        process, log_file = Mock(), Mock()
        process.terminate.side_effect = KeyboardInterrupt
        server._proc = process
        server._log_fh = log_file
        server.stop()
        process.terminate.assert_called_once_with()
        process.kill.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=3.0)
        log_file.close.assert_called_once_with()
        self.assertIsNone(server._proc)


class ReplyTests(unittest.TestCase):
    def run_fake_reply(self, *flags, turn=None):
        output, errors = io.StringIO(), io.StringIO()
        raw_turn = {
            "user_text": "آج موسم کیسا ہے؟",
            "spoken_text": "موسم اچھا ہے۔",
            "raw_text": "موسم اچھا ہے۔",
            "action": "reply",
            "clock_b_ms": 650.5,
            "audio_sec": 1.25,
        } if turn is None else turn
        sound = Mock()
        waveform = object()
        fake = Mock()
        fake.__enter__ = Mock(return_value=fake)
        fake.__exit__ = Mock(return_value=False)
        def run_turn(*args, **kwargs):
            print("[Boot] test")
            return {**raw_turn, "wav_24k": waveform}
        fake.run_audio_turn.side_effect = run_turn
        with (
            patch.dict("sys.modules", {"soundfile": sound}),
            patch.object(cli, "prepare_environment"),
            patch("hamnawa.ears.audio.load_audio_16k", return_value=waveform),
            patch("hamnawa.assistant.capture._preprocess_mic_utterance", return_value=waveform),
            patch("hamnawa.assistant.capture._wake_gpu"),
            patch("hamnawa.assistant.voice.resolve_anchor_spec"),
            patch.object(live, "HamnawaRuntime", return_value=fake),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            status = cli.main(["--verbose", "reply", "--wav", "question.wav", "--out", "answer.wav", *flags])
        self.assertEqual(status, 0)
        path = Path("answer.wav").resolve()
        sound.write.assert_called_once_with(path, waveform, 24000, subtype="PCM_16")
        fake.run_audio_turn.assert_called_once_with(waveform, play_this_turn=False, print_stream=False)
        return output.getvalue(), errors.getvalue(), path

    def test_default_prints_readable_summary(self):
        out, err, path = self.run_fake_reply()
        self.assertEqual(out.splitlines(), [
            "[Boot] test",
            "Heard:  آج موسم کیسا ہے؟",
            "Reply:  موسم اچھا ہے۔",
            "Route:  reply   Delay to first audio: 650.5 ms   Audio: 1.25 s",
            f"Saved:  {path}",
        ])
        self.assertEqual(err, "")

    def test_json_mode_keeps_full_metrics_and_routes_boot_to_stderr(self):
        out, err, _ = self.run_fake_reply("--json")
        result = json.loads(out)
        self.assertEqual(result["raw_text"], "موسم اچھا ہے۔")
        self.assertEqual(result["clock_b_ms"], 650.5)
        self.assertNotIn("wav_24k", result)
        self.assertEqual(err.strip(), "[Boot] test")

    def test_ignored_input_has_no_fabricated_delay(self):
        out, _, _ = self.run_fake_reply(turn={"action": "ignore", "clock_b_ms": None})
        self.assertIn("Route:  ignore   Delay to first audio: n/a   Audio: 0 s", out)
