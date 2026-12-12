import csv
import importlib.util
import io
import queue
import unittest
import sys
from types import SimpleNamespace
from unittest.mock import patch, Mock
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location('mn_live_app', Path(__file__).resolve().parents[1] / 'server/app.py')
app = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {'cv2': SimpleNamespace(resize=lambda frame, size, fx, fy: np.zeros((round(frame.shape[0]*fy), round(frame.shape[1]*fx), 3), dtype=np.uint8))}):
    spec.loader.exec_module(app)

class Camera:
    def __init__(self): self.i = 0
    def read(self):
        self.i += 1
        if self.i > 4: raise KeyboardInterrupt
        return True, np.zeros((1080,1920,3), dtype=np.uint8)
    def release(self): pass

class InputQueue(queue.Queue):
    def __init__(self, out): super().__init__(maxsize=1); self.out = out
    def put(self, payload):
        frame, ident, _, _ = payload
        assert frame.shape[:2] == (213,378)
        self.out.put({'event':'worker_received','frame_id':ident,'queue_ms':0.2})
        self.out.put({'event':'scene_result','frame_id':ident,'inference_ms':100,
                      'after_read_to_result_ms':102,'read_ns':0,'ready_ns':0,'text':'test caption','duration':0.1})

class LiveTraceTests(unittest.TestCase):
    def simulate(self, event):
        out = queue.Queue()
        out.put(event)
        inp = InputQueue(out)
        t = io.StringIO()
        count = iter(range(1000,2000))
        with patch.object(app,'get_macos_camera_names',return_value={}), \
             patch.object(app,'discover_available_cameras',return_value={0:'test'}), \
             patch.object(app,'open_camera_stream',return_value=Camera()), \
             patch.object(app.multiprocessing,'Queue',side_effect=[inp,out]), \
             patch.object(app.multiprocessing,'Process',return_value=Mock()), \
             patch.object(app.time,'time',side_effect=lambda:next(count)), \
             patch.object(app.time,'sleep'):
            app.run_system(t)
        return t.getvalue(), list(csv.DictReader(io.StringIO(t.getvalue())))

    def test_live_events(self):
        raw, rows = self.simulate({'event':'model_ready'})
        by_event = {r['event']: r for r in rows}
        self.assertEqual(by_event['frame_submitted']['input_width'],'378')
        self.assertIn('camera_progress',by_event)
        self.assertIn('worker_received',by_event)
        self.assertIn('scene_result',by_event)
        self.assertNotIn('test caption',raw)
        self.assertGreater(int(by_event['run_ended']['frames_returned']),0)

    def test_load_failure_never_submits(self):
        _, rows = self.simulate({'event':'model_load_failed','error_type':'ValueError'})
        self.assertIn('model_load_failed',[r['event'] for r in rows])
        self.assertNotIn('frame_submitted',[r['event'] for r in rows])
