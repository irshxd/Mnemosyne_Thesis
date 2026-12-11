# Mnemosyne diagnostics

From the repository, using the Python environment that already runs Mnemosyne:

```sh
python diagnose.py
python diagnose.py --video /path/to/clip.mp4 --samples 20
python diagnose.py --skip-camera --skip-model  # telemetry-only smoke run
```

Each invocation appends one timestamped row to `diagnostics/runs.csv`, including
failed and interrupted checks that can be handled by the process. The default
directory is ignored by Git. Use `--csv /path/to/runs.csv` for another destination.
An existing CSV with a different header is left unchanged. CLI usage errors do
not start a cycle; OS kills and power loss cannot be logged reliably.

The default mode checks the live camera but uses a synthetic image for inference.
Replay never opens a webcam; its first frame is used for model measurements, and
its reported frame rate is decode throughput, not live capture performance.
No frames, captions, usernames, or clip paths are written to the CSV. Use
`--camera 1` to choose a device explicitly, or `--skip-camera` to avoid opening it.
TTS reports executable availability only; it doesn't talk.

The diagnostic requires local weights in `moondream-4bit/`, or the existing local
model folder supplied to `--model`. It doesn't fetch a model from the internet.
Use the same pinned runtime and model/backend for comparable results.

- Model init includes the loader's built-in warmup. First inference is the first
  measured call **after** initialization. The p50/p95 are from repeated calls on
  one input; use at least 20 for rough tail timing. `max_tokens_requested` is the
  setting passed to the backend, not a verified output token count.
- Peak process RSS and minimum available system RAM are sampled, not high-water
  marks. CUDA peak allocated bytes or MLX peak bytes are backend-specific
  counters and are not additive with RSS on unified memory. Blank means not
  measured, not zero. CPU time is overall process time, not GPU compute time.
- The diagnostic doesn't measure acoustic onset, per-stage GPU time, accuracy,
  power, or battery life. It establishes a baseline before changing the engine.
