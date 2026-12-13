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

### Compare duplicate suppression and voice

Hold the same mug or desk view for 20 seconds, switch to another object, then go back. Case, whitespace and final periods are ignored for duplicate matching. The same caption as the most recently launched one stays silent even after eight seconds; a different spoken caption re-arms it. A failed speech process does not count as spoken. This compares text, not visual similarity, so substantially reworded captions can still repeat the same idea.

The default macOS rate remains 220 WPM. Run `say -v '?'` for installed voices. Set `MNEMOSYNE_TTS_VOICE='Voice Name'` and, optionally, `MNEMOSYNE_TTS_RATE=220` before the command above to try a different voice at the same rate. Try one installed voice at a time; model and camera settings are unchanged. The CSV's `tts_finished` / `tts_failed` events report process elapsed time and exit code, not actual audio onset or duration. If the run still sounds delayed, note which scene change was late or silent.

### Short speech pass

The live prompt asks for one 6–8 word scene sentence at the same token cap. The speech filter keeps the first short sentence or first list item, strips list markers, and skips obvious incomplete or over-budget captions instead of sending word fragments. The text HUD and terminal still show the raw result. The CSV now records words launched, filtered captions and whether an expired caption still had a speech process active at the decision point. Compare counts and elapsed process time with the same scenes and voice. Process time still does not measure audible speech onset.

### Voice comparison in the preview

Install voices once from the experiments checkout using the same interpreter as the app:

~~~bash
bash scripts/setup_tts.sh ../Moondream_4bit/venv/bin/python
~~~

Adjust the interpreter path if your environment is named .venv. The optional setup installs Sherpa-ONNX and sounddevice and downloads Kokoro INT8 and a Piper Lessac Medium voice from Sherpa-ONNX. It requires internet for setup only; the app runs both locally. Linux audio additionally needs PortAudio available to sounddevice. The optional models live in the ignored .tts-models folder; no models are bundled in Git.

Click the **Voice** button in the preview or press **T** to cycle **System → Kokoro → Piper → System**. The HUD shows loading or system fallback if a voice is unavailable. Switching stops the old utterance, drops its queued caption, and keeps only the selected neural engine loaded. The terminal prints the specific reason if a voice fails to load. After switching, point at a different object or wait for the next fresh caption.

tts_backend identifies the actual engine used. tts_synth_ms measures neural generation, tts_pcm_ms is the generated audio length, and tts_process_ms includes speech-worker or process lifetime. None measures actual first audible word. Compare the same short scenes under each voice, after the HUD says it is ready.
