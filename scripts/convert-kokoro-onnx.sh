#!/usr/bin/env bash
# Convert models/tts/kokoro-v1.0.onnx → vendored Rust graph + runtime .bpk.
# Only needed when regenerating TTS codegen; normal --features tts builds do not
# require the ONNX file.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ONNX="${1:-$ROOT/models/tts/kokoro-v1.0.onnx}"

if [[ ! -f "$ONNX" ]]; then
  echo "missing ONNX: $ONNX" >&2
  echo "download:" >&2
  echo "  mkdir -p models/tts && cd models/tts && \\" >&2
  echo "  curl -L -O https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx && \\" >&2
  echo "  curl -L -O https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin" >&2
  exit 1
fi

cd "$ROOT"
cargo run -p audiobot-core --no-default-features --features tts-codegen --bin convert-kokoro -- \
  --onnx "$ONNX"

echo "audiobot: Kokoro graph + burnpack refreshed"
echo "audiobot: ensure models/tts/ also has voices-v1.0.bin and vocab.json for runtime"
