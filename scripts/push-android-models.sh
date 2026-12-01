#!/usr/bin/env bash
# Push local models/ into the Android app filesDir (debuggable debug builds).
#
# Layout on device (same as desktop):
#   /data/data/com.audiobot.app/files/models/
#     {stem}.cfg, {stem}-tokenizer.json, {stem}.bpk and/or {stem}-f16.bpk
#     chat/model.safetensors (or model.bpk), optional tokenizer.model
#     tts/kokoro-v1.0.bpk, voices-v1.0.bin, vocab.json
#
# Usage:
#   ./scripts/push-android-models.sh
#   WHISPER_STEM=base.en PACKAGE=com.audiobot.app ./scripts/push-android-models.sh
#   MODELS=/path/to/models ./scripts/push-android-models.sh
#
# Requires: adb, a connected device/emulator, and a debuggable install of the app
# (run-as only works for debug builds). Chat weights are ~2.3 GB — expect a long push.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="${MODELS:-$ROOT/models}"
PKG="${PACKAGE:-com.audiobot.app}"
STEM="${WHISPER_STEM:-base.en}"
STAGING="/data/local/tmp/audiobot-models"

die() { echo "audiobot: $*" >&2; exit 1; }

if ! command -v adb >/dev/null 2>&1; then
  die "adb not found (install Android platform-tools)"
fi

adb get-state >/dev/null 2>&1 || die "no device/emulator (adb get-state failed)"

if ! adb shell pm path "$PKG" >/dev/null 2>&1; then
  die "package $PKG not installed — build/install the app first"
fi

if [[ ! -d "$MODELS" ]]; then
  die "models dir missing: $MODELS"
fi

# Collect relative paths under MODELS to push (skip medium.* / ONNX / junk).
FILES=()
add_if() {
  local rel="$1"
  if [[ -f "$MODELS/$rel" ]]; then
    FILES+=("$rel")
  fi
}

add_if "${STEM}.cfg"
add_if "${STEM}-tokenizer.json"
add_if "${STEM}.bpk"
add_if "${STEM}-f16.bpk"
add_if "chat/model.safetensors"
add_if "chat/model.bpk"
add_if "chat/tokenizer.model"
add_if "tts/kokoro-v1.0.bpk"
add_if "tts/voices-v1.0.bin"
add_if "tts/vocab.json"

if [[ ${#FILES[@]} -eq 0 ]]; then
  die "nothing to push under $MODELS (expected ${STEM}.* and/or chat/ and/or tts/)"
fi

has_whisper_cfg=0
has_whisper_tok=0
has_whisper_bpk=0
for rel in "${FILES[@]}"; do
  case "$rel" in
    "${STEM}.cfg") has_whisper_cfg=1 ;;
    "${STEM}-tokenizer.json") has_whisper_tok=1 ;;
    "${STEM}.bpk"|"${STEM}-f16.bpk") has_whisper_bpk=1 ;;
  esac
done
# Soft warnings only — chat/tts-only pushes are valid for partial setups.
if [[ $has_whisper_cfg -eq 0 || $has_whisper_tok -eq 0 || $has_whisper_bpk -eq 0 ]]; then
  echo "audiobot: warning: incomplete Whisper set for stem '$STEM' (need .cfg, -tokenizer.json, and .bpk or -f16.bpk)" >&2
fi

echo "audiobot: pushing ${#FILES[@]} file(s) → $PKG files/models/ (stem=$STEM)"
for rel in "${FILES[@]}"; do
  du -h "$MODELS/$rel" | sed 's|^|  |'
done

adb shell "run-as $PKG mkdir -p files/models/chat files/models/tts" \
  || die "run-as failed — is $PKG a debuggable debug build?"

# adb push is binary-safe (unlike tar through `adb shell` PTY). Stage, then run-as cp.
cleanup() { adb shell "rm -rf '$STAGING'" >/dev/null 2>&1 || true; }
trap cleanup EXIT

adb shell "rm -rf '$STAGING' && mkdir -p '$STAGING/chat' '$STAGING/tts'"
for rel in "${FILES[@]}"; do
  echo "audiobot: adb push $rel"
  adb push "$MODELS/$rel" "$STAGING/$rel"
done

adb shell "run-as $PKG sh -c 'cp -R $STAGING/. files/models/'" \
  || die "run-as cp from $STAGING failed (use Android Studio Device File Explorer as fallback)"

echo "audiobot: on-device models:"
adb shell "run-as $PKG sh -c 'ls -la files/models; ls -la files/models/chat 2>/dev/null; ls -la files/models/tts 2>/dev/null'" \
  || true

echo "audiobot: done — grant mic permission and run the app"
