import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"server"))
from speech_latest import LatestSpeech, WAIT_NS, AGE_NS, system_speech, prepare_caption

class LatestSpeechTests(unittest.TestCase):
    def setUp(self):
        self.now=4_000_000_000
        self.proc=Mock()
        self.proc.poll.return_value=None
        self.launch=Mock(return_value=self.proc)
        self.trace=Mock()
        self.s=LatestSpeech(self.trace,self.launch,lambda:self.now)
    def offer(self,i,text):
        self.s.offer(i,text,self.now-2_000_000_000,self.now)
    def test_latest_pending_only(self):
        self.offer(1,"Mug"); self.s.tick()
        self.offer(2,"Book"); self.s.tick()
        self.offer(3,"Keys")
        self.proc.poll.return_value=0
        self.s.tick()
        self.trace.assert_any_call("tts_superseded",frame_id=2)
        self.assertEqual([x.args[0] for x in self.launch.call_args_list],["Mug.","Keys."])
    def test_late_pending_drops(self):
        self.offer(1,"Mug"); self.s.tick()
        self.offer(2,"Book")
        self.now+=WAIT_NS+1
        self.proc.poll.return_value=0; self.s.tick()
        self.trace.assert_any_call("tts_stale",frame_id=2,tts_drop_reason="age_limit")
        self.assertEqual(self.launch.call_count,1)
    def test_old_frame_drops_even_if_result_is_new(self):
        self.s.offer(3,"Keys",self.now-AGE_NS-1,self.now)
        self.s.tick()
        self.trace.assert_called_once_with("tts_stale",frame_id=3,tts_drop_reason="age_limit")
        self.launch.assert_not_called()
    def test_launch_failure_not_counted_as_spoken(self):
        self.launch.side_effect=[OSError(),self.proc]
        self.offer(1,"Mug"); self.s.tick()
        self.offer(2,"Mug"); self.s.tick()
        self.trace.assert_any_call("tts_launch_failed",frame_id=1,error_type="OSError")
        self.trace.assert_any_call("tts_launched",frame_id=2,tts_words=1,read_to_tts_launch_ms=2000.0,result_to_tts_launch_ms=0.0)
    def test_duplicates_and_shutdown(self):
        self.offer(1,"White mug"); self.s.tick()
        self.offer(2,"WHITE  mug"); self.s.tick()
        self.trace.assert_any_call("tts_duplicate",frame_id=2)
        self.s.close()
        self.proc.terminate.assert_called_once()

    def test_repeat_after_long_pause_is_suppressed_until_another_caption(self):
        self.offer(1,"White mug."); self.s.tick()
        self.now+=12_000_000_000
        self.proc.poll.return_value=0
        self.offer(2,"WHITE  mug"); self.s.tick()
        self.trace.assert_any_call("tts_duplicate",frame_id=2)
        self.offer(3,"No white mug."); self.s.tick()
        self.offer(4,"White mug"); self.s.tick()
        self.assertEqual([x.args[0] for x in self.launch.call_args_list],
                         ["White mug.","No white mug.","White mug."])

    def test_failed_process_does_not_silence_retry(self):
        self.offer(1,"Mug"); self.s.tick()
        self.proc.poll.return_value=1
        self.now+=500_000_000
        self.offer(2,"Mug"); self.s.tick()
        self.trace.assert_any_call("tts_failed",frame_id=1,tts_exit_code=1,tts_process_ms=500.0)
        self.assertEqual(self.launch.call_count,2)

    def test_mac_voice_options(self):
        with patch("speech_latest.sys.platform","darwin"), \
             patch.dict("speech_latest.os.environ",{"MNEMOSYNE_TTS_VOICE":"Samantha","MNEMOSYNE_TTS_RATE":"215"}), \
             patch("speech_latest.subprocess.Popen") as popen:
            system_speech("A mug")
        popen.assert_called_once_with(["say","-r","215","-v","Samantha"," A mug"])

    def test_selects_first_list_item_or_sentence(self):
        for raw, expected in [
            ("a. A mug on the desk. b. A lit keyboard.", "A mug on the desk."),
            ("1. Green curtains\n2. White walls", "Green curtains."),
            ("1. Green curtains 2. White walls", "Green curtains."),
            ("A mug is on the desk. Another object is behind it", "A mug is on the desk."),
            ("No cup is visible.", "No cup is visible."),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(prepare_caption(raw), (expected, None))

    def test_does_not_read_word_chunks(self):
        self.offer(1,"A mug on a wooden desk next to a book and a lamp")
        self.s.tick()
        self.trace.assert_any_call("tts_filtered",frame_id=1,tts_drop_reason="over_budget")
        self.launch.assert_not_called()
        self.assertEqual(prepare_caption("A mug next to the"),(None,"unfinished"))

    def test_busy_expiration_is_logged_without_overlap(self):
        self.offer(1,"A book."); self.s.tick()
        self.offer(2,"A mug.")
        self.now+=WAIT_NS+1
        self.s.tick()
        self.trace.assert_any_call("tts_stale",frame_id=2,tts_drop_reason="active_speech")
        self.launch.assert_called_once_with("A book.")
