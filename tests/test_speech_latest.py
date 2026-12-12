import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"server"))
from speech_latest import LatestSpeech, WAIT_NS, AGE_NS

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
        self.assertEqual([x.args[0] for x in self.launch.call_args_list],["Mug","Keys"])
    def test_late_pending_drops(self):
        self.offer(1,"Mug"); self.s.tick()
        self.offer(2,"Book")
        self.now+=WAIT_NS+1
        self.proc.poll.return_value=0; self.s.tick()
        self.trace.assert_any_call("tts_stale",frame_id=2)
        self.assertEqual(self.launch.call_count,1)
    def test_old_frame_drops_even_if_result_is_new(self):
        self.s.offer(3,"Keys",self.now-AGE_NS-1,self.now)
        self.s.tick()
        self.trace.assert_called_once_with("tts_stale",frame_id=3)
        self.launch.assert_not_called()
    def test_launch_failure_not_counted_as_spoken(self):
        self.launch.side_effect=[OSError(),self.proc]
        self.offer(1,"Mug"); self.s.tick()
        self.offer(2,"Mug"); self.s.tick()
        self.trace.assert_any_call("tts_launch_failed",frame_id=1,error_type="OSError")
        self.trace.assert_any_call("tts_launched",frame_id=2,read_to_tts_launch_ms=2000.0,result_to_tts_launch_ms=0.0)
    def test_duplicates_and_shutdown(self):
        self.offer(1,"White mug"); self.s.tick()
        self.offer(2,"WHITE  mug"); self.s.tick()
        self.trace.assert_any_call("tts_duplicate",frame_id=2)
        self.s.close()
        self.proc.terminate.assert_called_once()
