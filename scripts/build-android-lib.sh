#!/usr/bin/env bash
# Build libaudiobot_core.so for arm64-v8a and generate Kotlin UniFFI bindings.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Do not enable `cpu` (CubeCL/LLVM): libLLVM is not packaged for Android and
# dlopen fails with unresolved LLVMContextCreate. wgpu + Flex fallback is enough.
FEATURES="${FEATURES:-wgpu,uniffi}"
# Add tts when models/tts/kokoro-v1.0.bpk (+ voices/vocab) are present:
# FEATURES=wgpu,uniffi,tts
OUT_JNI="$ROOT/android/app/src/main/jniLibs/arm64-v8a"
OUT_KT="$ROOT/android/app/src/main/java"
TARGET=aarch64-linux-android

cd "$ROOT"

if ! command -v cargo-ndk >/dev/null 2>&1; then
  echo "install cargo-ndk: cargo install cargo-ndk" >&2
  exit 1
fi

rustup target add "$TARGET" >/dev/null

mkdir -p "$OUT_JNI"

echo "audiobot: building audiobot-core ($FEATURES) cdylib for arm64-v8a…"
# Override crate-type to cdylib for the Android target only.
cargo ndk -t arm64-v8a -o "$ROOT/android/app/src/main/jniLibs" -- \
  rustc -p audiobot-core --lib --release \
  --crate-type=cdylib \
  --no-default-features \
  --features "$FEATURES"

SO="$OUT_JNI/libaudiobot_core.so"
if [[ ! -f "$SO" ]]; then
  # cargo-ndk may place under jniLibs/arm64-v8a already; also check target dir.
  FOUND="$(find "$ROOT/target/$TARGET/release" -name 'libaudiobot_core.so' 2>/dev/null | head -1 || true)"
  if [[ -n "$FOUND" ]]; then
    cp "$FOUND" "$SO"
  fi
fi
if [[ ! -f "$SO" ]]; then
  echo "audiobot: libaudiobot_core.so not found" >&2
  exit 1
fi
echo "audiobot: installed $SO"

echo "audiobot: generating Kotlin bindings…"
# Prefer generating from the Android .so. If bindgen is run on macOS host without NDK,
# build a host cdylib instead:
#   RUSTFLAGS="-C link-arg=-Wl,-U,__mh_execute_header" \
#     cargo rustc -p audiobot-core --release --lib --crate-type cdylib \
#     --no-default-features --features "cpu,uniffi"
cargo run -p audiobot-core --no-default-features --features "uniffi,cpu" --bin uniffi-bindgen -- \
  generate --library "$SO" \
  --language kotlin \
  --out-dir "$OUT_KT" \
  --no-format

rm -f "$OUT_KT/uniffi/audiobot_core/AudiobotCore.kt"

echo "audiobot: Android native + Kotlin bindings ready"
echo "audiobot: open android/ in Android Studio; sync Gradle; run on arm64 device/emulator"
