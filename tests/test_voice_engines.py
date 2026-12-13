import sys
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from voice_engines import VoiceSelector


def fake_worker(conn, name, models):
    if name == "piper":
        conn.send(("error", "missing Piper files"))
        conn.close()
        return
    conn.send(("ready",))
    try:
        while conn.recv():
            conn.send(("done", 50.0, 1000.0))
    except EOFError:
        pass
    finally:
        conn.close()


class VoiceSelectorTests(unittest.TestCase):
    def setUp(self):
        self.native = Mock(return_value=Mock())
        self.logger = Mock()
        self.voice = VoiceSelector(self.logger, worker=fake_worker, native=self.native)
        self.addCleanup(self.voice.close)

    def await_value(self, get, pred):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            value = get()
            if pred(value):
                return value
            time.sleep(.02)
        self.fail("voice worker did not report within 5 seconds")

    def ready(self):
        self.voice.tick()
        return self.voice.state

    def test_select_loading_ready_metrics_and_switch(self):
        self.voice.cycle()
        self.assertEqual(self.voice.label, "Kokoro (loading)")
        with self.assertRaises(OSError):
            self.voice.launch("A mug.")
        self.await_value(self.ready, lambda state: state == "ready")
        speech = self.voice.launch("A mug.")
        self.assertEqual(self.await_value(speech.poll, lambda code: code is not None), 0)
        self.assertEqual(speech.metrics, {"tts_backend":"kokoro","tts_synth_ms":50.0,"tts_pcm_ms":1000.0})
        self.assertEqual(self.voice.launch("A book.").owner, self.voice)
        self.voice.cycle()
        self.await_value(self.ready, lambda state: state == "fallback")
        self.assertEqual(self.voice.label, "Piper -> System")
        self.voice.launch("A mug.")
        self.native.assert_called_once_with("A mug.")
        self.voice.cycle()
        self.assertEqual(self.voice.label, "System")

    def test_worker_deadline_returns_to_system(self):
        self.voice.cycle()
        self.await_value(self.ready, lambda state: state == "ready")
        speech = self.voice.launch("A mug.")
        speech.expires = time.monotonic() - 1
        with patch.object(self.voice, "receive", return_value=None):
            self.assertEqual(speech.poll(), 1)
        self.assertEqual(self.voice.backend, "system")
        self.assertIsNone(self.voice.process)

    def test_system_needs_no_dependencies(self):
        self.voice.launch("A mug.")
        self.native.assert_called_once_with("A mug.")
        self.assertIsNone(self.voice.process)
