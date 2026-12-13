#!/usr/bin/env bash
# Optional model setup. Use the same interpreter as the Mnemosyne app.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${1:-python3}"
"$py" -m pip install sherpa-onnx==1.12.40 sounddevice==0.5.3
mkdir -p .tts-models
tmp=$(mktemp -d .tts-models/.download.XXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
base=https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models
for pair in kokoro:kokoro-int8-multi-lang-v1_0 piper:vits-piper-en_US-lessac-medium; do
  name=${pair%%:*}
  asset=${pair#*:}
  if [[ -d ".tts-models/$name" ]]; then continue; fi
  curl -fL --retry 2 -o "$tmp/$asset.tar.bz2" "$base/$asset.tar.bz2"
  "$py" - "$tmp" "$asset" <<'PY'
import sys
import tarfile
from pathlib import Path, PurePosixPath
root, asset = Path(sys.argv[1]), sys.argv[2]
with tarfile.open(root / (asset + ".tar.bz2"), "r:bz2") as arc:
    members = arc.getmembers()
    for entry in members:
        parts = PurePosixPath(entry.name).parts
        if not parts or parts[0] != asset or ".." in parts or not (entry.isfile() or entry.isdir()):
            raise ValueError(f"Unexpected member in voice archive: {entry.name}")
    arc.extractall(root, members)
PY
  mv "$tmp/$asset" ".tts-models/$name"
done
printf 'Voices installed. In the preview, press T to switch voices.\n'
