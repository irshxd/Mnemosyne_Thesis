"""Experimental best-effort narration. No safety or acoustic-onset guarantees."""
import subprocess
import sys
import time

# Bench defaults: bound waiting after inference and total frame age at launch.
WAIT_NS = 350_000_000
AGE_NS = 3_000_000_000
REPEAT_NS = 8_000_000_000


def system_speech(text):
    if sys.platform == "darwin":
        return subprocess.Popen(["say", "-r", "220", text])
    if sys.platform.startswith("linux"):
        return subprocess.Popen(["espeak", "-s", "180", text], stderr=subprocess.DEVNULL)
    raise NotImplementedError("No speech backend for this platform")


class LatestSpeech:
    def __init__(self, record, launch=system_speech, clock=time.perf_counter_ns):
        self.record, self.launch, self.clock = record, launch, clock
        self.pending = self.active = None
        self.last_key, self.last_launch = "", 0

    def offer(self, frame_id, text, read_ns, ready_ns):
        if self.pending is not None:
            self.record("tts_superseded", frame_id=self.pending[0])
        key = " ".join(text.casefold().split())
        self.pending = (frame_id, text, key, read_ns, ready_ns) if key else None

    def tick(self):
        if self.active is not None and self.active.poll() is not None:
            self.active = None
        if self.pending is None:
            return
        frame_id, text, key, read_ns, ready_ns = self.pending
        now = self.clock()
        if now - read_ns > AGE_NS or now - ready_ns > WAIT_NS:
            self.pending = None
            self.record("tts_stale", frame_id=frame_id)
        elif key == self.last_key and now - self.last_launch < REPEAT_NS:
            self.pending = None
            self.record("tts_duplicate", frame_id=frame_id)
        elif self.active is None:
            self.pending = None
            try:
                self.active = self.launch(text)
            except (OSError, NotImplementedError) as exc:
                self.record("tts_launch_failed", frame_id=frame_id, error_type=type(exc).__name__)
                return
            launched = self.clock()
            self.last_key, self.last_launch = key, launched
            self.record("tts_launched", frame_id=frame_id,
                        read_to_tts_launch_ms=round((launched-read_ns)/1e6,3),
                        result_to_tts_launch_ms=round((launched-ready_ns)/1e6,3))

    def close(self):
        if self.active is not None and self.active.poll() is None:
            try:
                self.active.terminate()
            except ProcessLookupError:
                return
            try:
                self.active.wait(timeout=0.4)
            except subprocess.TimeoutExpired:
                self.active.kill()
                self.active.wait(timeout=0.4)
