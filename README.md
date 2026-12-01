# audiobot

Local push-to-talk voice assistant. Hold a key (or button) to record, release to transcribe with Whisper, reply with Llama 3.2 1B, and speak the reply with Kokoro TTS. Everything runs on-device — no HTTP API, no cloud. On the Mac CLI, chat + TTS is the default; use `asr` for transcript-only.

| Host | Interaction | Audio I/O |
|------|-------------|-----------|
| **Mac / desktop CLI** (`audiobot-cli`) | Hold **Space**, release to process; `q` / Ctrl+C to quit | cpal mic + cpal playback |
| **Android** (`android/`) | Hold-to-talk button in Compose UI | `AudioRecord` + `AudioTrack` |

Shared engines live in `crates/audiobot-core` and are exposed to Android via UniFFI.

## Table of contents

- [Features](#features)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Quick start (Mac CLI)](#quick-start-mac-cli)
- [Model setup](#model-setup)
  - [Whisper (ASR)](#whisper-asr)
  - [Llama chat](#llama-chat)
  - [Kokoro TTS](#kokoro-tts)
- [CLI usage](#cli-usage)
- [CLI commands and flags](#cli-commands-and-flags)
- [Android](#android)
- [Android porting notes](docs/android.md) (LMK, Flex, dtypes, swap)
- [Build profiles and Cargo features](#build-profiles-and-cargo-features)
- [Device backends](#device-backends)
- [Session API](#session-api)
- [Environment variables](#environment-variables)
- [Runtime behavior](#runtime-behavior)
- [Project layout](#project-layout)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## Features

- **On-device ASR** — Whisper via [fast-whisper-burn](https://github.com/AdrianEddy/fast-whisper-burn), with Silero VAD region detection
- **Local chat** — Llama 3.2 1B Instruct via vendored [maolan-llama](https://github.com/maolan/llama), with token streaming into speakable chunks (CLI default; optional on Android)
- **Local TTS** — Kokoro (vendored Burn graph + runtime `.bpk`; Flex/CPU), synthesizing each chunk for progressive playback (CLI default; opt-in on Android)
- **Two hosts, one core** — Mac CLI and Android Kotlin/Compose both call the same `Session` API
- **No network required at inference time** — tokenizer may auto-download once for chat; models otherwise live under `models/`

## Architecture

```text
┌─────────────────────┐     ┌──────────────────────┐
│  audiobot-cli       │     │  android/ (Compose)  │
│  Space PTT · cpal   │     │  hold-to-talk · JNI  │
└─────────┬───────────┘     └──────────┬───────────┘
          │                            │ UniFFI
          ▼                            ▼
┌──────────────────────────────────────────────────┐
│                 audiobot-core                      │
│  Session: ASR → chat → TTS PCM (hosts choose which) │
│  asr (Whisper) · chat (Llama) · tts (Kokoro)     │
│  device (Metal / wgpu / CPU / Flex)              │
└──────────────────────────────────────────────────┘
```

| Layer | Path | Role |
|-------|------|------|
| Core | `crates/audiobot-core` | Whisper ASR, Llama chat, Kokoro TTS, `Session` API, UniFFI scaffolding |
| CLI host | `crates/audiobot-cli` | Mac/desktop: cpal capture/playback, Space push-to-talk |
| Android host | `android/` | Kotlin/Compose: `AudioRecord`, hold-to-talk UI, `AudioTrack` playback |
| Native bridge | UniFFI + `scripts/build-android-lib.sh` | Builds `libaudiobot_core.so` (arm64) and Kotlin bindings |
| Vendored Llama | `vendor/maolan-llama` | Burn-based Llama 3 runtime used by chat |

**Turn pipeline** (when chat/TTS enabled):

1. Host captures mono PCM → core resamples to 16 kHz
2. Silence / RMS check; Silero VAD finds speech regions
3. Whisper transcribes → `transcript` (emitted to the host immediately)
4. If chat on: Llama **streams** tokens; speakable sentences/clauses are split as they complete
5. If TTS on: each chunk is synthesized with Kokoro and pushed to the host for **progressive playback** (audio can start before the full reply exists)
6. Host prints streamed text and/or plays PCM chunks; `TurnResult` still carries the full reply + concatenated PCM

## Prerequisites

### Mac / desktop CLI

- Rust toolchain (edition 2024; recent stable recommended)
- Microphone permission for your terminal app (System Settings → Privacy & Security → Microphone)
- Optional: a terminal with the [Kitty keyboard protocol](https://sw.kovidgoyal.net/kitty/keyboard-protocol/) for true Space key-up (e.g. Kitty, Ghostty). Terminal.app falls back to key-repeat gap heuristics.

### Android

- Android SDK + NDK
- JDK 17+
- [`cargo-ndk`](https://github.com/bbqsrc/cargo-ndk): `cargo install cargo-ndk`
- Android Rust target: `rustup target add aarch64-linux-android`
- Android Studio (or equivalent) to sync Gradle and run on an **arm64-v8a** device/emulator
- App `minSdk` 26; only `arm64-v8a` is built

### Models

Weights are **not** in git (`models/` is gitignored). See [Model setup](#model-setup).

## Quick start (Mac CLI)

1. Place Whisper `base.en` under `models/`, Llama weights under `models/chat/`, and Kokoro assets under `models/tts/` (see [Model setup](#model-setup)).
2. Run (chat + TTS is the default):

```bash
cargo run --profile release-fast
```

3. Hold **Space**, speak, release. Labeled `user:` / `assistant:` turns print to **stdout**; status lines go to **stderr**; replies are spoken.
4. Press `r` to clear chat context; `q` or Ctrl+C to quit.

Partial setups:

```bash
# Chat without speech (no Kokoro assets yet)
cargo run --profile release-fast -- --no-tts

# Transcript only
cargo run --profile release-fast -- asr
```

## Model setup

All paths below are relative to the workspace root unless noted. On Android, the same tree lives under the app files dir (see [Android](#android)).

### Whisper (ASR)

fast-whisper-burn expects **converted Burn packs**, not raw Hugging Face PyTorch weights:

```text
models/
├── base.en.cfg
├── base.en-tokenizer.json
└── base.en-f16.bpk      # preferred; or base.en.bpk for f32
```

`--model base.en` is the stem. With `--f16 true` (default), the loader prefers `{stem}-f16.bpk` and falls back to `{stem}.bpk` if the f16 pack is missing.

#### Option A — convert yourself

1. Clone and build [fast-whisper-burn](https://github.com/AdrianEddy/fast-whisper-burn).
2. Export a Whisper `.pt` (see their `python/convert_huggingface_model.py`), e.g. `openai/whisper-base.en`.
3. Run their `convert` binary to produce `.bpk` / `-f16.bpk` / `.cfg`.
4. Copy the tokenizer JSON, config, and burnpack(s) into `audiobot/models/`.

#### Option B — pre-converted packs

Upstream hosts pre-converted models on [Google Drive](https://drive.google.com/drive/folders/1As4SicRsmse1-IPDfmlpqGWMsiK1zANv) (linked from the fast-whisper-burn README). Place the `base.en` files under `models/`.

Other Whisper stems work the same way if you convert them and pass `--model <stem>`.

### Llama chat

On the Mac CLI, chat is **on by default**. On Android it remains an optional UI toggle. Weights live under `models/chat/`:

```text
models/chat/
├── model.safetensors   # required (or model.bpk)
└── tokenizer.model     # optional; auto-downloaded from Hugging Face if missing
```

1. Accept the Meta license for **Llama 3.2 1B Instruct** on Hugging Face, then download `model.safetensors` into `models/chat/`.
2. Run `cargo run --profile release-fast` (or `ask "…"`). On first use, if `tokenizer.model` is missing, audiobot downloads it from [tracel-ai/llama-3.2-1b-instruct-burn](https://huggingface.co/tracel-ai/llama-3.2-1b-instruct-burn).
3. Expect roughly **2–4+ GB** RAM/VRAM for the 1B model plus Whisper. Use `asr` if you only want transcription.

Alternatively place a Burn **0.22+ burnpack** as `models/chat/model.bpk`.

Default system prompt (override with `--chat-system`):

> You are a helpful voice assistant. Give accurate, clear answers in natural spoken language.

Keep the system prompt short — the 1B model handles long/compound instructions poorly.

Default sampling is cooler than Meta’s chat defaults (`temperature` 0.3, `top-p` 0.9) to reduce hallucination. Chat compute defaults to **f32** on desktop; set `AUDIOBOT_CHAT_F16=1` for f16 on Metal. On Android, chat **weights** default to f16 while the Burn device float dtype stays f32 (Whisper Flex compatibility) — details in [docs/android.md](docs/android.md).

### Kokoro TTS

On the Mac CLI, TTS is **on by default** (Cargo feature `tts` is a CLI default; pass `--no-tts` at runtime or build with `--no-default-features` to skip). Android still opts in via `FEATURES=…,tts` and a UI toggle.

The Kokoro **model graph is vendored** in `crates/audiobot-core/src/tts_model/`. Builds with the `tts` feature do **not** need the ONNX file — only a runtime burnpack plus voice/vocab assets:

```text
models/tts/
├── kokoro-v1.0.bpk     # required at runtime (pre-converted Burn pack)
├── voices-v1.0.bin     # zip of voice embeddings
└── vocab.json          # phoneme / token vocab
```

Download voices + vocab (and convert ONNX → `.bpk` if you do not already have a burnpack):

```bash
mkdir -p models/tts && cd models/tts
curl -L -O https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
curl -L https://raw.githubusercontent.com/thewh1teagle/kokoro-onnx/main/src/kokoro_onnx/config.json \
  | python3 -c "import sys,json; json.dump(json.load(sys.stdin)['vocab'], open('vocab.json','w'), ensure_ascii=False, indent=2)"

# If you need to produce kokoro-v1.0.bpk (and refresh the vendored Rust graph):
curl -L -O https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
cd ../..
./scripts/convert-kokoro-onnx.sh
```

`scripts/convert-kokoro-onnx.sh` is **maintainer-only** (`tts-codegen` + burn-onnx). Normal CLI / Android TTS builds only need the three runtime files above.

Default voice is `af_heart` (a member inside `voices-v1.0.bin`). Change with `--tts-voice` / `tts_voice` in `SessionConfig`.

**Note:** ASR and chat use Metal/wgpu/CPU backends; Kokoro TTS stays on Burn **Flex** (CPU) on both Mac and Android.

## CLI usage

### Interactive chat + TTS (default)

```bash
cargo run --profile release-fast
```

- Hold **Space** to record (500 ms mic pre-roll is prepended).
- Release to transcribe, chat, and speak the reply.
- Press **`r`** to clear chat conversation history (and discard an in-progress recording).
- Holds shorter than **200 ms** are ignored.
- Recording is capped at **60 s**.
- Near-silence after resample is rejected (`silence detected`).
- Pass `--no-tts` to keep chat without Kokoro speech.

### Interactive ASR only

```bash
cargo run --profile release-fast -- asr
```

Transcript-only push-to-talk (no Llama / TTS).

### One-shot modes (no mic)

```bash
cargo run --profile release-fast -- ask "Say hello in one short sentence."
cargo run --profile release-fast -- ask "Say hello." --no-tts
cargo run --profile release-fast -- speak "Hello from audiobot"
```

### Stdout / stderr contract

| Stream | Content |
|--------|---------|
| **stdout** | Default / `ask`: `user: …` / `assistant: …`. `asr`: one transcript line per utterance |
| **stderr** | Status (`recording…`, `transcribing…`, `thinking…`, `speaking…`, device/load logs, errors) |

Pipe transcripts cleanly: `… 2>/dev/null` or redirect stderr separately.

### Mic device selection

```bash
cargo run --profile release-fast -- --device "USB"
```

`--device` is a **substring** match against the cpal input device name.
### Device smoke test

Verify Burn device selection without loading full models:

```bash
# Metal (default features on Mac)
cargo run -p audiobot-core --bin device_smoke --profile release-fast

# Android-like backends on desktop
cargo run -p audiobot-core --no-default-features --features "wgpu,cpu" --bin device_smoke --profile release-fast
```

Prints `ok metal` / `ok wgpu` / `ok cpu` on success.

## CLI commands and flags

### Commands

| Command | Meaning |
|---------|---------|
| *(default)* | Interactive PTT chat; TTS on unless `--no-tts` |
| `asr` | Interactive PTT ASR only |
| `ask <text>` | One-shot Llama reply (TTS on unless `--no-tts`) |
| `speak <text>` | One-shot Kokoro TTS, then exit |

### Flags

| Flag | Default | Meaning |
|------|---------|---------|
| `--model-dir` | `models` | Directory with Whisper cfg / tokenizer / bpk |
| `--model` | `base.en` | Whisper model stem |
| `--f16` | `true` | Prefer `{stem}-f16.bpk` (clap `Set`: pass `--f16 false` to force f32 pack) |
| `--language` | `en` | Whisper language (`auto` enables detection) |
| `--device` | default mic | Substring match on cpal input device name |
| `--chat-model-dir` | `models/chat` | Chat weights directory |
| `--max-new-tokens` | `256` | Max tokens per assistant reply |
| `--temperature` | `0.3` | Sampling temperature (`0` = greedy) |
| `--top-p` | `0.9` | Nucleus sampling threshold |
| `--chat-system` | (built-in) | Override the chat system prompt |
| `--no-tts` | off | Disable speaking chat replies (default / `ask`) |
| `--tts-model-dir` | `models/tts` | Kokoro burnpack / voices / vocab directory |
| `--tts-voice` | `af_heart` | Voice stem inside `voices-v1.0.bin` |
| `--tts-speed` | `1.0` | Kokoro speaking rate |

## Android

> **Porting notes:** backends, LMK/RAM, dtype traps, ASR↔chat swap, and UI gating are documented in depth in **[docs/android.md](docs/android.md)**. Read that before changing Android device selection, chat loading, or the Chat checkbox.

### Build the native library

```bash
# ASR + chat (add ,tts when models/tts/kokoro-v1.0.bpk + voices/vocab exist)
FEATURES=wgpu,uniffi ./scripts/build-android-lib.sh

# Full parity with TTS:
FEATURES=wgpu,uniffi,tts ./scripts/build-android-lib.sh
```

Do **not** enable the `cpu` feature for Android: CubeCL CPU pulls in LLVM, and `libLLVM` is not packaged into the APK (runtime `dlopen` fails on `LLVMContextCreate`). The script enables `wgpu` for the feature graph; **runtime device selection currently forces Burn Flex** on Android (Adreno wgpu was unreliable — see [docs/android.md](docs/android.md)).

This:

1. Cross-compiles `audiobot-core` as a **cdylib** for `aarch64-linux-android` via `cargo-ndk`
2. Installs `android/app/src/main/jniLibs/arm64-v8a/libaudiobot_core.so`
3. Regenerates Kotlin UniFFI bindings under `android/app/src/main/java/uniffi/…`

Gradle can also invoke the same script via the optional `cargoNdkBuild` task in `android/app/build.gradle.kts`.

### Run the app

1. Open `android/` in Android Studio, sync Gradle, run on an **arm64** device or emulator.
2. Grant microphone permission when prompted.
3. Push model files into the app files directory (requires a **debuggable** install for `run-as`):

```bash
# From workspace root — pushes base.en (+ chat/ + tts/ when present)
./scripts/push-android-models.sh
```

Or use Device File Explorer / manual `adb`, matching the desktop layout:

```text
/data/data/com.audiobot.app/files/models/
├── base.en.cfg
├── base.en-tokenizer.json
├── base.en.bpk              # f32 — primary Whisper path on Flex
├── base.en-f16.bpk          # optional
├── chat/model.safetensors   # BF16 Llama 3.2 1B (~2.3G); chunked load on device
└── tts/kokoro-v1.0.bpk, voices-v1.0.bin, vocab.json
```

`ModelStore` looks for Whisper under `filesDir/models/`, chat under `…/chat/`, TTS under `…/tts/`. Prefer a phone with **≥6 GB RAM** for chat. Env overrides: `WHISPER_STEM`, `PACKAGE`, `MODELS`.

### UI behavior

- Hold the circular button to record; release to run `Session.process_utterance_ffi`.
- Optional **Chat** / **TTS** checkboxes (session reloads when toggled). Enabling Chat starts the weight load immediately.
- Chat toggle stays available when the **device** supports it (total RAM + weights present). Free-RAM checks apply only to a **fresh** load — not after chat is already resident (see [docs/android.md](docs/android.md)).
- With Chat on, each turn **swaps** ASR ↔ Llama (status `loading-asr` / `loading-chat`); expect a multi-second pause while chat reloads.
- Status / transcript / assistant-text / TTS-chunk callbacks update the UI via UniFFI `StatusListener`.
- TTS PCM chunks are streamed into `AudioTrack` as sentences finish (progressive playback).

### Host-side UniFFI bindgen (optional)

To regenerate Kotlin stubs on macOS without relying on the Android `.so`:

```bash
RUSTFLAGS="-C link-arg=-Wl,-U,__mh_execute_header" \
  cargo rustc -p audiobot-core --release --lib --crate-type cdylib \
  --no-default-features --features "cpu,uniffi"
cargo run -p audiobot-core --no-default-features --features "uniffi,cpu" --bin uniffi-bindgen -- \
  generate --library "$CARGO_TARGET_DIR/release/libaudiobot_core.dylib" \
  --language kotlin --out-dir android/app/src/main/java
```

(`CARGO_TARGET_DIR` defaults to `target/` in the workspace.)

## Build profiles and Cargo features

### Profiles (workspace `Cargo.toml`)

| Profile | Use |
|---------|-----|
| `release-fast` | Day-to-day iteration: opt-level 3, **no** fat LTO, incremental — rebuilds stay faster |
| `release` | Ship builds: LTO + `codegen-units = 1` |

Prefer:

```bash
cargo run --profile release-fast -- …
```

### `audiobot-core` features

| Feature | Default | Purpose |
|---------|---------|---------|
| `metal` | yes (default) | Burn Metal — Mac CLI default |
| `wgpu` | no | Vulkan/wgpu — Android primary GPU path |
| `cpu` | no | CubeCL CPU fallback |
| `tts` | no | Kokoro TTS (vendored graph; runtime `.bpk` only) |
| `tts-codegen` | no | Maintainer: regenerate graph/bpk from ONNX (`convert-kokoro`) |
| `uniffi` | no | UniFFI scaffolding + `uniffi-bindgen` binary |

CLI package: `tts` is a **default** feature and forwards to `audiobot-core/tts`. Build without Kokoro via `--no-default-features`. The CLI always enables Metal on the core dependency today.

Android script defaults: `FEATURES=wgpu,uniffi` (no Metal, no CubeCL/`cpu` — LLVM is not bundled). On-device ASR/chat currently select **Flex** explicitly; see [docs/android.md](docs/android.md).

## Device backends

`select_device()` preference order:

1. **Metal** — if `metal` feature is on (Mac default)
2. **Android** — **Flex** (forced): Adreno wgpu was unreliable (NaN Whisper / F16 autotune)
3. **wgpu** — if enabled (non-Android); probes a tiny tensor; on failure falls through
4. **CPU** — CubeCL CPU if `cpu` feature is on
5. **Flex** — pure-Rust CPU last resort (always available via Burn `flex`)

Kokoro TTS always uses Flex regardless of the ASR/chat device.

## Session API

Hosts build a `SessionConfig` and call:

| Method | Purpose |
|--------|---------|
| `Session::create` / UniFFI `Session(config)` | Load ASR (+ optional chat/TTS). Chat loads **before** ASR so float dtype is set first. |
| `Session::create_text_only` | Chat and/or TTS only (CLI `ask` / `speak`) |
| `process_utterance` / `process_utterance_ffi` | PCM → transcript → optional reply + TTS PCM |
| `ask` / `ask_ffi` | Text-only chat turn |
| `speak` / `speak_ffi` | Text-only TTS |
| `clear_chat` / `clear_chat_ffi` | Drop conversation history + Llama KV (no-op if chat off) |

`TurnResult` fields: `transcript`, `assistant_reply`, `tts_pcm_f32`, `tts_sample_rate`.

Turn callbacks (`TurnCallback` / UniFFI `StatusListener`) report:

| Method | When |
|--------|------|
| `on_status` | `loading-*`, `transcribing`, `thinking`, `speaking`, … |
| `on_transcript` | After ASR, before chat/TTS streaming |
| `on_assistant_text` | Each speakable sentence/clause as Llama finishes it |
| `on_tts_pcm` | PCM for that chunk (may fire many times per turn) |

On Android, UniFFI exports use the `_ffi` / constructor forms with an optional `StatusListener`.

## Environment variables

| Variable | Effect |
|----------|--------|
| `AUDIOBOT_CHAT_F16=1` | Desktop: use f16 for Llama compute (must be set before chat tensors are created). Android defaults to f16 **weights** without locking device dtype (see [docs/android.md](docs/android.md)). |
| `AUDIOBOT_CHAT_F32=1` | Android: force f32 chat weights (needs much more RAM; LMK risk). |
| `FEATURES` | Passed to `scripts/build-android-lib.sh` (default `wgpu,uniffi`) |
| `CARGO_TARGET_DIR` | Standard Cargo target dir (used in optional host bindgen examples) |

## Runtime behavior

- Startup **warms** ASR (and chat, when enabled) with a short synthetic forward on desktop. Android **skips** warmups to reduce peak RSS.
- CLI mic stream is always on with a **500 ms** rolling pre-roll so the start of an utterance is not lost to press latency.
- Minimum hold: **200 ms**. Maximum utterance: **60 s**.
- Empty / near-silent waveforms (RMS &lt; `1e-4`) error out as silence.
- Whisper language `auto` turns on language detection in `WhisperParams`.
- Transcript cleaning strips a few known Whisper filler tags (`[BLANK_AUDIO]`, mumble markers, etc.).
- In `asr` mode, stdout is raw transcript lines; default / `ask` use labeled `user:` / `assistant:` turns.
- Chat+TTS turns stream speakable chunks (sentence ends `.?!`, newlines, and long clauses at `,;:`) into Kokoro so playback can overlap remaining Llama generation.

## Project layout

```text
audiobot/
├── Cargo.toml                 # workspace, profiles, Burn git pins
├── README.md
├── docs/
│   └── android.md             # Android porting lessons (RAM, Flex, dtypes)
├── scripts/
│   ├── build-android-lib.sh   # arm64 cdylib + UniFFI Kotlin
│   ├── push-android-models.sh # adb → app filesDir/models (debug)
│   └── convert-kokoro-onnx.sh # optional ONNX → graph + .bpk regen
├── crates/
│   ├── audiobot-core/         # engines + Session + UniFFI
│   │   └── src/
│   │       ├── asr.rs
│   │       ├── chat.rs
│   │       ├── stream_text.rs # sentence/clause chunker for streamed TTS
│   │       ├── tts.rs
│   │       ├── tts_model/     # vendored Kokoro Burn graph
│   │       ├── session.rs
│   │       ├── device.rs
│   │       ├── audio.rs
│   │       └── bin/           # device_smoke, uniffi-bindgen, convert-kokoro
│   └── audiobot-cli/          # Mac host binary `audiobot`
│       └── src/               # main, input (PTT), record, playback
├── android/                   # Compose app + jniLibs + generated UniFFI
└── vendor/maolan-llama/       # vendored Llama Burn crate
```

## Troubleshooting

| Symptom | What to try |
|---------|-------------|
| No mic / silent recordings (Mac) | Grant microphone access to the **terminal host** app, not just the shell |
| Space release ignored / stuck recording | Prefer Kitty/Ghostty (key-up). Terminal.app uses repeat-gap heuristics; wait for auto-repeat after press |
| `missing model weights` / `missing required file` | Confirm `models/{stem}.cfg`, `{stem}-tokenizer.json`, and `{stem}-f16.bpk` or `{stem}.bpk` |
| TTS load fails: missing `.bpk` | Place `models/tts/kokoro-v1.0.bpk` (or run `./scripts/convert-kokoro-onnx.sh`) |
| TTS / `speak` without the `tts` feature | Rebuild without `--no-default-features` (or add `--features tts`) |
| Chat OOM / very slow | Close other apps; on desktop try `AUDIOBOT_CHAT_F16=1`; Android: see [docs/android.md](docs/android.md) (chunked load, model swap, reboot if swap thrashing) |
| Android chat checkbox disabled | Missing chat weights, or device total RAM &lt; ~5.5 GB — not “low availMem after chat loaded” |
| Android chat load kills the app | LMK: reboot to clear swap; confirm chunked safetensors build; keep Whisper unloaded until utterance (swap path) |
| Android `matmul` / `conv1d` F16 vs F32 | Dtype lock / RoPE / Whisper f16 on Flex — see [docs/android.md](docs/android.md) |
| Android native load failure | Rebuild with `./scripts/build-android-lib.sh`; confirm `jniLibs/arm64-v8a/libaudiobot_core.so` exists; use an arm64 device; do not enable `cpu` |
| First turn extremely slow | Desktop: wait for warmup on stderr. Android: warmups skipped; chat-on turns reload Llama each time |
| Empty transcript | Speak longer / louder; check VAD didn’t see only silence; verify language (`--language`) |
| Wrong mic | Pass `--device` with a substring of the desired cpal device name |
