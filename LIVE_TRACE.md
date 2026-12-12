# Live camera trace (Mac)

From the experiments checkout, with the working Python environment active:

```bash
mkdir -p diagnostics
stamp=$(date +%Y%m%d-%H%M%S)
MNEMOSYNE_MODEL_DIR=../Moondream_4bit/moondream-4bit MNEMOSYNE_LIVE_CSV="diagnostics/live-$stamp.csv" python -u server/app.py 2>&1 | tee "diagnostics/live-$stamp.log"
```

Adjust the model folder if needed. The CSV records model readiness or failure, camera progress about once a second, each submitted frame's before/after dimensions and resize time, receipt by the worker, and the inference result time. Match the event rows by frame ID. Event UTC is the parent process's log time; durations use a monotonic clock. The read-to-result duration starts after OpenCV returns a frame and ends when inference returns; it does not measure sensor exposure or audible speech. The CSV does not store images or descriptions. Descriptions and any local path/device details are in the terminal log. Review it before sharing and do not commit either log.

Wait for Model Ready, then hold each scene for 10–15 seconds. Try an empty desk, a mug in good light, then the same mug in low light. Note the order and about when you changed scenes. Stop with q or Ctrl-C. Share the CSV and terminal log, even if the run produced no captions. The last event reached is useful for troubleshooting.

This trace complements the synthetic diagnostic. It does not measure the effect of resizing on speed without a controlled comparison.

## Experimental low-stale narration

The camera/model trace also logs speech launch, duplicate suppression, replacement and stale drops. Narration doesn't wait inside the inference worker. There is only one pending caption; a newer caption replaces it. The defaults skip captions waiting more than 350 ms after inference or whose frames are more than 3 s old at launch decision. This may produce silence instead of a late caption. A process launch is not the first audible word. An already speaking caption is not interrupted by every new caption. Do not use this experiment for navigation or obstacle avoidance; bench-test with staged scenes only.
