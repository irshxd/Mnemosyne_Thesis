"""Optional local neural voices. Neither model is loaded until selected."""
import multiprocessing as mp
import os
from pathlib import Path
import time

from speech_latest import system_speech

ORDER = ("system", "kokoro", "piper")
LABEL = {"system": "System", "kokoro": "Kokoro", "piper": "Piper"}
ROOT = Path(__file__).resolve().parents[1] / ".tts-models"
STARTUP_TIMEOUT = 30
SPEECH_TIMEOUT = 15


def load_engine(name, root):
    root = Path(root)
    files = ("model.int8.onnx", "voices.bin", "tokens.txt") if name == "kokoro" else (
        "en_US-lessac-medium.onnx", "tokens.txt")
    missing = [file for file in files if not (root / file).is_file()]
    if not (root / "espeak-ng-data").is_dir():
        missing.append("espeak-ng-data")
    if missing:
        raise FileNotFoundError(f"{name} files missing: {', '.join(missing)}; run scripts/setup_tts.sh")
    import sherpa_onnx as sh

    common = dict(tokens=str(root / "tokens.txt"), data_dir=str(root / "espeak-ng-data"))
    if name == "kokoro":
        options = dict(kokoro=sh.OfflineTtsKokoroModelConfig(
            model=str(root / files[0]), voices=str(root / "voices.bin"), lang="en-us", **common))
    else:
        options = dict(vits=sh.OfflineTtsVitsModelConfig(model=str(root / files[0]), **common))
    cfg = sh.OfflineTtsConfig(model=sh.OfflineTtsModelConfig(
        provider="cpu", num_threads=2, **options), max_num_sentences=1)
    if not cfg.validate():
        raise ValueError(f"{name} model configuration is invalid")
    return sh.OfflineTts(cfg)


def speech_worker(conn, name, models):
    try:
        model = load_engine(name, Path(models) / name)
        import sounddevice as sd
        import numpy as np
        sd.check_output_settings(channels=1, dtype="float32", samplerate=model.sample_rate)
        conn.send(("ready",))
        while True:
            text = conn.recv()
            start = time.perf_counter()
            audio = model.generate(text, sid=0, speed=1.1)
            synth_ms = (time.perf_counter() - start) * 1000
            samples = np.asarray(audio.samples, dtype=np.float32)
            if not len(samples) or audio.sample_rate <= 0:
                raise RuntimeError("The voice produced no audio")
            pcm_ms = len(samples) * 1000 / audio.sample_rate
            sd.play(samples, audio.sample_rate, blocking=True)
            conn.send(("done", round(synth_ms, 3), round(pcm_ms, 3)))
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass
    except Exception as exc:
        try:
            conn.send(("error", f"{type(exc).__name__}: {exc}"))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        conn.close()


class NeuralUtterance:
    """A pollable utterance, compatible with the system-speech process handle."""
    def __init__(self, owner):
        self.owner = owner
        self.expires = time.monotonic() + SPEECH_TIMEOUT
        self.result = None
        self.metrics = {"tts_backend": owner.selected}

    def poll(self):
        if self.result is not None:
            return self.result
        msg = self.owner.receive()
        if msg and msg[0] == "done":
            self.metrics.update(tts_synth_ms=msg[1], tts_pcm_ms=msg[2])
            self.result = 0
        elif msg or time.monotonic() >= self.expires:
            self.owner.fail(msg[1] if msg else "speech timed out")
            self.result = 1
        return self.result

    def terminate(self):
        self.owner.close()
        self.result = -15

    def wait(self, timeout=None):
        # A terminated session is joined by close(); not used for active speech.
        return self.result


class VoiceSelector:
    def __init__(self, logger=print, worker=speech_worker, native=system_speech, root=None):
        self.logger, self.worker, self.native = logger, worker, native
        self.root = Path(root or os.environ.get("MNEMOSYNE_TTS_MODELS") or ROOT)
        self.selected = "system"
        self.state = "ready"
        self.conn = self.process = None

    @property
    def backend(self):
        return "system" if self.state == "fallback" else self.selected

    @property
    def label(self):
        suffix = {"loading": " (loading)", "fallback": " -> System"}.get(self.state, "")
        return LABEL[self.selected] + suffix

    def select(self, name):
        self.close()
        self.selected, self.state = name, "ready"
        if name == "system":
            self.logger("TTS: System")
            return
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.process = ctx.Process(target=self.worker, args=(child, name, str(self.root)), daemon=True)
        try:
            self.process.start()
        except (OSError, RuntimeError) as exc:
            self.process = None
            self.fail(str(exc))
            return
        finally:
            child.close()
        self.state = "loading"
        self.start_deadline = time.monotonic() + STARTUP_TIMEOUT
        self.logger(f"TTS: loading {LABEL[name]}")

    def cycle(self):
        self.select(ORDER[(ORDER.index(self.selected) + 1) % len(ORDER)])

    def receive(self):
        try:
            if self.conn is not None and self.conn.poll():
                return self.conn.recv()
        except (EOFError, OSError):
            return ("error", "voice worker disconnected")
        if self.process is not None and not self.process.is_alive():
            return ("error", "voice worker stopped")
        return None

    def tick(self):
        if self.state != "loading":
            return
        msg = self.receive()
        if msg and msg[0] == "ready":
            self.state = "ready"
            self.logger(f"TTS: {LABEL[self.selected]} ready")
        elif msg or time.monotonic() >= self.start_deadline:
            self.fail(msg[1] if msg else "startup timed out")

    def launch(self, text):
        if self.backend == "system":
            return self.native(text)
        if self.state != "ready":
            raise OSError("Neural voice is not ready")
        try:
            self.conn.send(text)
        except (OSError, AttributeError) as exc:
            self.fail(str(exc))
            return self.native(text)
        return NeuralUtterance(self)

    def fail(self, reason):
        self.close()
        self.state = "fallback"
        self.logger(f"TTS: {LABEL[self.selected]} unavailable ({reason}); using System")

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=0.25)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=0.25)
            self.process.close()
            self.process = None
