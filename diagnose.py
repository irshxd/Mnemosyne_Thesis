#!/usr/bin/env python3
"""Append one local CSV row per Mnemosyne diagnostic invocation."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parent
MIB = 1024 ** 2
FIELDS = """
schema run_id utc status errors elapsed_ms commit os os_release arch device_model python
opencv torch transformers mlx mlx_vlm psutil cpu_logical process_threads_peak system_cpu_pct
process_cpu_ms ram_total_mib ram_available_start_mib ram_available_min_mib
ram_available_end_mib ram_swap_used_start_mib ram_swap_used_end_mib
rss_start_mib rss_peak_sampled_mib rss_end_mib rss_samples
camera_status camera_source camera_index camera_backend camera_width camera_height
camera_nominal_fps camera_sample_fps camera_read_ok camera_read_failed
camera_first_frame_ms camera_read_p50_ms camera_read_p95_ms
model_status model_backend model_device model_source weights_mib model_init_ms
input_kind input_width input_height max_tokens_requested inference_samples
first_inference_ms inference_p50_ms inference_p95_ms inference_min_ms
inference_max_ms output_chars_avg accelerator_peak_mib accelerator_metric
tts_command tts_status
""".split()


def ms(seconds):
    return round(seconds * 1000, 2)


def mib(bytes_):
    return round(bytes_ / MIB, 2)


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def local_version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return ""


def device_model():
    try:
        if sys.platform == "darwin":
            p = subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True,
                               text=True, timeout=1)
            return p.stdout.strip() if p.returncode == 0 else ""
        p = Path("/proc/device-tree/model")
        return p.read_text(encoding="utf-8").rstrip("\x00\n") if p.is_file() else ""
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        return ""


def commit_id():
    try:
        p = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                           capture_output=True, text=True, timeout=1)
        return p.stdout.strip() if p.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


class MemorySampler:
    """Linux/macOS RSS and system available RAM, sampled at 20 Hz."""
    def __init__(self, psutil, row):
        self.p = psutil
        self.proc = psutil.Process()
        self.row = row
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.sample_loop, daemon=True)
        self.rss_peak = 0
        self.min_available = float("inf")
        self.count = 0
        self.threads_peak = 0

    def snapshot(self):
        rss = self.proc.memory_info().rss
        ram = self.p.virtual_memory()
        self.rss_peak = max(self.rss_peak, rss)
        self.min_available = min(self.min_available, ram.available)
        self.count += 1
        self.threads_peak = max(self.threads_peak, self.proc.num_threads())
        return rss, ram

    def sample_loop(self):
        while not self.stop_event.wait(.05):
            self.snapshot()

    def start(self):
        rss, ram = self.snapshot()
        self.row.update(cpu_logical=self.p.cpu_count(), ram_total_mib=mib(ram.total),
                        ram_available_start_mib=mib(ram.available), rss_start_mib=mib(rss),
                        ram_swap_used_start_mib=mib(self.p.swap_memory().used))
        self.p.cpu_percent(interval=None)
        self.thread.start()

    def finish(self):
        self.stop_event.set()
        self.thread.join()
        rss, ram = self.snapshot()
        self.row.update(ram_available_min_mib=mib(self.min_available),
                        ram_available_end_mib=mib(ram.available), rss_end_mib=mib(rss),
                        rss_peak_sampled_mib=mib(self.rss_peak), rss_samples=self.count,
                        ram_swap_used_end_mib=mib(self.p.swap_memory().used),
                        system_cpu_pct=self.p.cpu_percent(interval=None),
                        process_threads_peak=self.threads_peak)


def probe_camera(args, row, cv2):
    if args.skip_camera:
        row["camera_status"] = "skipped"
        return None
    row.update(camera_status="failed", camera_source="video" if args.video else "camera")
    start = time.perf_counter()
    if args.video:
        choices = [(str(args.video), cv2.CAP_ANY)]
    else:
        indices = [args.camera] if args.camera is not None else [0, 1, 2]
        apis = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY] if sys.platform == "darwin" else [cv2.CAP_ANY]
        choices = [(i, api) for i in indices for api in apis]
    failures = 0
    for target, api in choices:
        cap = cv2.VideoCapture(target, api)
        try:
            if not cap.isOpened():
                continue
            reads, sample, first = [], None, None
            window = time.perf_counter()
            for _ in range(args.camera_frames):
                before = time.perf_counter()
                ok, frame = cap.read()
                after = time.perf_counter()
                if not ok or frame is None or not frame.size:
                    if args.video and reads:  # Normal end of a short replay.
                        break
                    failures += 1
                    continue
                if sample is None:
                    sample, first = frame, after
                reads.append(ms(after - before))
            if sample is None:
                continue
            seconds = time.perf_counter() - window
            height, width = sample.shape[:2]
            row.update(camera_status="ok", camera_index="" if args.video else target,
                       camera_backend=cap.getBackendName(), camera_width=width, camera_height=height,
                       camera_first_frame_ms=ms(first - start), camera_read_ok=len(reads),
                       camera_read_failed=failures, camera_nominal_fps=round(cap.get(cv2.CAP_PROP_FPS), 2),
                       camera_sample_fps=round(len(reads) / seconds, 2) if seconds else "",
                       camera_read_p50_ms=round(statistics.median(reads), 2),
                       camera_read_p95_ms=percentile(reads, .95))
            return sample if args.video else None
        finally:
            cap.release()
    row.update(camera_read_ok=0, camera_read_failed=failures)
    raise RuntimeError("No readable camera or video frames")


def model_weights(path):
    for index in path.glob("*.index.json"):
        files = set(json.loads(index.read_text(encoding="utf-8")).get("weight_map", {}).values())
        if files and all((path / name).is_file() for name in files):
            return sum((path / name).stat().st_size for name in files)
        if files:
            raise FileNotFoundError("Missing model weight shards")
    weights = [p for p in path.iterdir() if p.is_file() and p.suffix in {".safetensors", ".bin"}]
    if not weights:
        raise FileNotFoundError("No local model weights")
    return sum(p.stat().st_size for p in weights)


def accelerator_memory(ai, row):
    if ai.use_mlx:
        import mlx.core as mx
        peak = getattr(mx, "get_peak_memory", None) or getattr(mx.metal, "get_peak_memory", None)
        if peak:
            row.update(accelerator_peak_mib=mib(peak()), accelerator_metric="mlx_peak")
    elif ai.device == "cuda":
        import torch
        row.update(accelerator_peak_mib=mib(torch.cuda.max_memory_allocated()),
                   accelerator_metric="torch_cuda_peak_allocated")


def probe_model(args, row, frame):
    if args.skip_model:
        row["model_status"] = "skipped"
        return
    row.update(model_status="failed", max_tokens_requested=args.tokens,
               model_source="explicit_local" if args.model else "repo_local")
    path = args.model or ROOT / "moondream-4bit"
    row["weights_mib"] = mib(model_weights(path))
    # Do not let a diagnostic silently download weights or remote code.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from server.vision_engine import MnemosyneAI
    if frame is None:
        import numpy as np
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[100:390, 160:440] = (0, 0, 200)
        row["input_kind"] = "synthetic"
    else:
        row["input_kind"] = "video_first_frame"
    row.update(input_width=frame.shape[1], input_height=frame.shape[0])
    started = time.perf_counter()
    ai = MnemosyneAI(model_path=str(path.resolve()))
    row.update(model_init_ms=ms(time.perf_counter() - started),
               model_backend="mlx" if ai.use_mlx else "pytorch",
               model_device="metal" if ai.use_mlx else ai.device)
    samples, lengths = [], []
    try:
        for _ in range(args.samples):
            t = time.perf_counter()
            value = ai.describe_scene(frame, max_tokens=args.tokens)
            samples.append(ms(time.perf_counter() - t))
            if not value.strip():
                raise RuntimeError("Empty model response")
            lengths.append(len(value))
        row["model_status"] = "ok"
    finally:
        if samples:
            row.update(inference_samples=len(samples), first_inference_ms=samples[0],
                       inference_p50_ms=round(statistics.median(samples), 2),
                       inference_p95_ms=percentile(samples, .95),
                       inference_min_ms=min(samples), inference_max_ms=max(samples),
                       output_chars_avg=round(statistics.mean(lengths), 1) if lengths else "")
        try:
            accelerator_memory(ai, row)
        except (AttributeError, RuntimeError, ImportError):
            pass


def append_csv(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a+", encoding="utf-8", newline="") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        existing = next(csv.reader(stream), None)
        if existing is not None and existing != FIELDS:
            raise ValueError("CSV schema does not match; use a different --csv path")
        stream.seek(0, os.SEEK_END)
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if existing is None:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--camera", "-c", type=int)
    source.add_argument("--video", type=Path, help="Local replay; does not open a webcam")
    source.add_argument("--skip-camera", action="store_true")
    p.add_argument("--skip-model", action="store_true")
    p.add_argument("--model", type=Path, help="Existing local model directory")
    p.add_argument("--samples", type=int, default=7)
    p.add_argument("--camera-frames", type=int, default=12)
    p.add_argument("--tokens", type=int, default=15)
    p.add_argument("--csv", type=Path, default=ROOT / "diagnostics" / "runs.csv")
    args = p.parse_args(argv)
    if not (1 <= args.samples <= 100 and 1 <= args.camera_frames <= 300 and 1 <= args.tokens <= 128):
        p.error("Use 1–100 samples, 1–300 camera frames, and 1–128 tokens.")
    if args.camera is None and not args.video and not args.skip_camera:
        try:
            args.camera = int(os.environ["CAMERA_INDEX"])
        except (KeyError, ValueError):
            pass

    wall, cpu = time.perf_counter(), time.process_time()
    row = dict(schema=1, run_id=uuid.uuid4().hex, utc=datetime.now(timezone.utc).isoformat(),
               commit=commit_id(), os=platform.system(), os_release=platform.release(),
               arch=platform.machine(), device_model=device_model(), python=platform.python_version(), camera_status="not_run",
               model_status="not_run", torch=local_version("torch"), mlx=local_version("mlx"),
               mlx_vlm=local_version("mlx-vlm"), transformers=local_version("transformers"),
               psutil=local_version("psutil"))
    command = {"Darwin": "say", "Linux": "espeak"}.get(platform.system(), "")
    row.update(tts_command=command, tts_status="available" if command and shutil.which(command)
               else "missing" if command else "unsupported")
    monitor, errors, frame = None, [], None

    def capture(label, exc):
        errors.append(label + ":" + type(exc).__name__)
        print(f"{label}: {type(exc).__name__}: {exc}", file=sys.stderr)

    try:
        try:
            import psutil
            sampler = MemorySampler(psutil, row)
            sampler.start()
            monitor = sampler
        except Exception as exc:
            capture("memory", exc)
        try:
            if args.skip_camera:
                row["camera_status"] = "skipped"
            else:
                import cv2
                row["opencv"] = cv2.__version__
                frame = probe_camera(args, row, cv2)
        except Exception as exc:
            row["camera_status"] = "failed"
            capture("camera", exc)
        try:
            probe_model(args, row, frame)
        except Exception as exc:
            capture("model", exc)
    except KeyboardInterrupt:
        errors.append("interrupted")
    finally:
        if monitor is not None:
            try:
                monitor.finish()
            except Exception as exc:
                capture("memory", exc)
        row.update(errors=";".join(errors), elapsed_ms=ms(time.perf_counter() - wall),
                   process_cpu_ms=ms(time.process_time() - cpu))
        row["status"] = ("interrupted" if "interrupted" in errors else "failed" if errors
                         else "partial" if "skipped" in (row["camera_status"], row["model_status"])
                         else "ok")
        append_csv(args.csv, row)
    print(f"{row['status']}: camera={row['camera_status']}, model={row['model_status']}, TTS={row['tts_status']}")
    if "inference_p50_ms" in row:
        print(f"Inference p50/p95: {row['inference_p50_ms']}/{row['inference_p95_ms']} ms")
    if "rss_peak_sampled_mib" in row:
        print(f"Sampled peak process RSS: {row['rss_peak_sampled_mib']} MiB")
    print(f"Appended {row['run_id']} to {args.csv}")
    return 130 if row["status"] == "interrupted" else 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
