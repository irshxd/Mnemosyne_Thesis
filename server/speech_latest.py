"""Experimental best-effort narration. No safety or acoustic-onset guarantees."""
import os
import re
import subprocess
import sys
import time

# Bench defaults: bound waiting after inference and total frame age at launch.
WAIT_NS = 350_000_000
AGE_NS = 3_000_000_000


# Bound spoken length without slicing in the middle of a sentence.
MAX_SPEECH_WORDS = 12
_LIST_START = re.compile(r"^(?:(?P<label>[0-9]+|[a-zA-Z])[.)]|[-*•])\s+")
_SENTENCE_END = re.compile(r"(?<!\.)[.!?](?=\s|$)")
_DANGLING = re.compile(r"\b(?:a|an|the|and|or|but|to|of|with|in|at|on|by|for|from|is|are|has|have)$",
                       re.IGNORECASE)


def prepare_caption(raw):
    """Select a brief utterance; never send list markers or word chunks to TTS."""
    text = raw.strip()
    if not text:
        return None, "empty"
    marker = _LIST_START.match(text)
    if marker:
        text = text[marker.end():]
        label = marker.group("label")
        if label:
            following = str(int(label) + 1) if label.isdecimal() else chr(ord(label.lower()) + 1)
            text = re.split(r"\s+" + re.escape(following) + r"[.)](?:\s+|$)", text, maxsplit=1,
                            flags=re.IGNORECASE)[0]
        text = text.splitlines()[0] if text else ""
    text = " ".join(text.split())
    end = _SENTENCE_END.search(text)
    if end:
        text = text[:end.end()]
    if not text or not any(ch.isalnum() for ch in text):
        return None, "empty"
    if len(text.split()) > MAX_SPEECH_WORDS:
        return None, "over_budget"
    stem = text.rstrip(".!?…")
    if text.endswith(("...", "…", ",", ":", ";")) or _DANGLING.search(stem):
        return None, "unfinished"
    return text if text[-1] in ".!?" else text + ".", None


def system_speech(text):
    if sys.platform == "darwin":
        rate = os.environ.get("MNEMOSYNE_TTS_RATE", "220")
        try:
            rate = int(rate)
        except ValueError:
            rate = 220
        args = ["say", "-r", str(min(300, max(120, rate)))]
        if voice := os.environ.get("MNEMOSYNE_TTS_VOICE", "").strip():
            args.extend(["-v", voice])
        # A leading space keeps a generated line from looking like a flag.
        return subprocess.Popen([*args, f" {text}"])
    if sys.platform.startswith("linux"):
        return subprocess.Popen(["espeak", "-s", "180", text], stderr=subprocess.DEVNULL)
    raise NotImplementedError("No speech backend for this platform")


class LatestSpeech:
    def __init__(self, record, launch=system_speech, clock=time.perf_counter_ns):
        self.record, self.launch, self.clock = record, launch, clock
        self.pending = self.active = None
        self.last_key = ""
        self.active_launch = None

    def offer(self, frame_id, text, read_ns, ready_ns):
        if self.pending is not None:
            self.record("tts_superseded", frame_id=self.pending[0])
        self.pending = None
        text, reason = prepare_caption(text)
        if reason:
            self.record("tts_filtered", frame_id=frame_id, tts_drop_reason=reason)
            return
        key = text.casefold().rstrip(".").rstrip()
        self.pending = (frame_id, text, key, read_ns, ready_ns)

    def tick(self):
        if self.active is not None:
            code = self.active.poll()
            if code is not None:
                frame_id, launched = self.active_launch
                metrics = getattr(self.active, "metrics", {})
                self.active = self.active_launch = None
                if code != 0:
                    self.last_key = ""
                self.record("tts_finished" if code == 0 else "tts_failed",
                            frame_id=frame_id, tts_exit_code=code,
                            tts_process_ms=round((self.clock()-launched)/1e6,3),
                            **(metrics if isinstance(metrics, dict) else {}))
        if self.pending is None:
            return
        frame_id, text, key, read_ns, ready_ns = self.pending
        now = self.clock()
        if now - read_ns > AGE_NS or now - ready_ns > WAIT_NS:
            self.pending = None
            self.record("tts_stale", frame_id=frame_id,
                        tts_drop_reason="active_speech" if self.active is not None else "age_limit")
        elif key == self.last_key:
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
            self.last_key = key
            self.active_launch = (frame_id, launched)
            self.record("tts_launched", frame_id=frame_id,
                        tts_words=len(text.split()),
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
