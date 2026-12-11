import csv
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import diagnose


class DiagnosticsTests(unittest.TestCase):
    def test_append_and_preserve_rows(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "nested" / "runs.csv"
            diagnose.append_csv(p, {"run_id": "first", "status": "ok"})
            diagnose.append_csv(p, {"run_id": "second", "status": "failed"})
            with p.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["run_id"] for r in rows], ["first", "second"])
            self.assertEqual(rows[1]["status"], "failed")

    def test_does_not_overwrite_unrelated_csv(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "existing.csv"
            p.write_text("unrelated\n123\n")
            with self.assertRaises(ValueError):
                diagnose.append_csv(p, {"run_id": "new"})
            self.assertEqual(p.read_text(), "unrelated\n123\n")

    def test_failed_model_still_logs_row(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "runs.csv"
            self.assertEqual(diagnose.main(["--skip-camera", "--model", d, "--csv", str(p)]), 1)
            with p.open(newline="") as f:
                row, = csv.DictReader(f)
            self.assertEqual(row["model_status"], "failed")
            self.assertEqual(row["errors"], "model:FileNotFoundError")

    def test_model_probe_records_latency_and_never_saves_text(self):
        class FakeModel:
            device, use_mlx = "cpu", False

            def __init__(self, model_path):
                self.path = model_path

            def describe_scene(self, frame, max_tokens):
                return "private output"

        fake = types.SimpleNamespace(MnemosyneAI=FakeModel)
        shape_only = types.SimpleNamespace(shape=(240, 320, 3))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "fake.safetensors").write_bytes(b"fixture")
            args = types.SimpleNamespace(skip_model=False, model=p, tokens=15, samples=3)
            row = {}
            with patch.dict("sys.modules", {"server.vision_engine": fake}), patch.dict("os.environ"):
                diagnose.probe_model(args, row, shape_only)
            self.assertEqual(row["model_status"], "ok")
            self.assertEqual(row["inference_samples"], 3)
            self.assertEqual(row["output_chars_avg"], 14)
            self.assertNotIn("private output", row.values())


if __name__ == "__main__":
    unittest.main()
