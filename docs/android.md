# Porting audiobot to Android

Lessons from getting Whisper ASR + Llama 3.2 1B chat (+ optional Kokoro TTS) running on a real arm64 phone (Samsung Galaxy S22-class, ~7–8 GB RAM) via UniFFI + Burn.

This document is the deep companion to the short [Android](../README.md#android) section in the root README. Prefer updating **this** file when Android behavior changes.

## Goals and constraints

| Goal | Constraint |
|------|------------|
| Same `Session` API as Mac CLI | UniFFI cdylib; no separate “lite” engines |
| On-device only | No cloud; models under app `filesDir/models/` |
| Hold-to-talk UX | Compose UI; `AudioRecord` / `AudioTrack` |
| Chat optional | ~2 GB f16 Llama 1B does not fit with Whisper at once on ~3 GB free |

**Hard RAM envelope:** Android LMK typically kills around ~3 GB process RSS on mid-range phones. Llama 3.2 1B Instruct HF weights are **BF16 ~2.3 GB** on disk. Loading them as f32 (~4+ GB peak) dies. Even f16 resident weights (~2.0–2.3 GB) leave little room for Whisper, mmap peaks, or swap thrashing.

## Build and packaging

### Native library

```bash
# ASR + chat
FEATURES=wgpu,uniffi ./scripts/build-android-lib.sh

# + Kokoro TTS
FEATURES=wgpu,uniffi,tts ./scripts/build-android-lib.sh
```

The script:

1. Cross-compiles `audiobot-core` as a **cdylib** for `aarch64-linux-android` via `cargo-ndk` (`rustc --lib --crate-type=cdylib`).
2. Installs `android/app/src/main/jniLibs/arm64-v8a/libaudiobot_core.so`.
3. Regenerates UniFFI Kotlin under `android/app/src/main/java/uniffi/…`.

### Features that must **not** ship on Android

| Feature | Why it fails |
|---------|----------------|
| `cpu` (CubeCL CPU) | Pulls LLVM; `libLLVM` is not in the APK → `dlopen` fails on `LLVMContextCreate`. |
| `metal` | macOS-only. |

Default Android feature set is **`wgpu,uniffi`** (+ optional `tts`). Burn’s **Flex** backend is always compiled in and is what we actually run on device today (see below).

### App packaging notes

- `android:largeHeap="true"` and `android:extractNativeLibs="true"` in the manifest — large native heap + extract `.so` for UniFFI/JNA.
- **arm64-v8a only** for now.
- Models are **not** in the APK; push them into the app files tree (see README). Include both `base.en.bpk` (f32) and `base.en-f16.bpk` if you want swap flexibility.
- Corporate proxies (e.g. Zscaler) may need a custom Gradle truststore for dependency downloads.

## Device / Burn backend reality

### What we intended vs what works

| Backend | Intent | On Adreno / real devices |
|---------|--------|---------------------------|
| **wgpu (Vulkan)** | Primary GPU path | Whisper produced **NaN logits**; F16 autotune failures. Unreliable. |
| **CubeCL CPU** | Fallback | LLVM packaging failure (above). |
| **Flex** | Last resort | **Chosen for Android** in `select_device()` — pure-Rust CPU, works. |

So Android ASR/chat currently run on **Flex (CPU)**, not GPU. TTS (Kokoro) was already Flex-only on all platforms.

### Whisper on Flex

- Prefer **f32** Whisper packs (`base.en.bpk`) for the normal path: fused f16 kernels (`layer_norm_f16`, etc.) are **CubeCL-oriented** and panic on Flex with `Backend not supported for custom op`.
- **Silero VAD** uses a fused LSTM custom op missing on Flex → **skip VAD on Flex**; transcribe the full utterance.
- Skip ASR **warmup** on Android to cut peak RSS when chat is also in play.
- Vendored `fast-whisper-burn`: prefer **generic attention** on Flex (fused single-query attention is CubeCL-oriented).

### Burn `device.configure(FloatDType)` is process-wide and sticky

Once any engine calls `device.configure(F16)`, Burn returns `AlreadyInitialized` for later configure attempts (shared Flex settings across clones).

Implications:

1. **Do not** lock the process to F16 for chat if Whisper must stay F32 on Flex.
2. Android chat loads **weight tensors as F16** via `FloatCastAdapter` but **leaves device float dtype at F32** so Whisper can load afterward.
3. Chat KV cache is rebound to F16 after load; RoPE stays F32 (see dtype section).

## Memory: LMK, swap, and load peaks

### Observed failure modes

1. **LMK kill while loading chat** — process RSS climbs to ~1.5–4 GB then dies; logcat may show reclaim / thrashing.
2. **Swap exhaustion** — after several OOMs, zram/swap fills; even “smaller” loads die. **Reboot** clears swap pressure.
3. **Safetensors mmap peak** — Burn’s `SafetensorsStore::from_file` **mmaps** the whole ~2.3 GB file. Faulting pages **plus** materializing weight tensors ≈ **~4 GB peak** → LMK even when final resident f16 size would fit.

### Mitigations that worked

| Mitigation | Effect |
|------------|--------|
| **Chunked safetensors load** (Android only) | Load remapped groups (`tok_embeddings`, `layers.0`…`15`, `norm`) in separate `from_file` passes so each mmap is dropped before the next. Peak ≈ resident weights, not 2× file. |
| **Tied lm_head** | Llama 3.2 ties output to embeddings. Do **not** materialize a second `output.weight` (~525 MB f16). Forward uses `tok_embeddings` transposed into `linear`. |
| **ASR ↔ chat model swap** | Android cannot hold f16 Llama + Whisper together. With chat on: create session with **chat only**; each utterance frees chat → load ASR → transcribe → free ASR → reload chat (+ restore history). |
| **Skip warmups** on Android | Avoid extra KV/activation peaks at startup. |
| **`max_seq_len` 512**, `maxNewTokens` 128 | Smaller KV / shorter decode on phone. |
| **`largeHeap`** | Helps a little; does not replace the above. |

### What did **not** help (or made things worse)

| Approach | Result |
|----------|--------|
| Export `model.bpk` with “f16” via `convert_chat_bpk` | File was still ~2.8 GB because **untied** `output.weight` was persisted (duplicate embed). Prefer tied load + safetensors chunking; if exporting packs, filter out `output.weight`. |
| Assuming HF safetensors are f32 | They are often **BF16** (~2.3 GB). Expanding to f32 doubles RAM. |
| Trusting `availMem` after chat is loaded | AvailMem drops by ~2 GB while chat is resident → false “not enough RAM” if used to disable UI. |

### Rough size math (Llama 3.2 1B)

| Item | Size |
|------|------|
| HF BF16 safetensors | ~2.3 GB |
| f16 weights, tied head | ~2.0–2.3 GB resident |
| Untied duplicate embed/output | +~525 MB f16 |
| Whisper `base.en` f32 bpk | ~277 MB |
| Whisper `base.en-f16` bpk | ~205 MB |
| KV cache @ seq 512, f16 | tens of MB |

## Dtype pitfalls (F16 weights + F32 device)

Android chat: **F16 parameters**, **F32 device default**. Several Burn helpers allocate with the device default and then matmul against F16 activations.

### RoPE `sign_tensor` (fixed in vendored attention)

`RotaryEncoding::apply` builds:

```rust
Tensor::from_floats([[1,0,0,1],[0,-1,1,0]], &device)  // → F32 on Android
```

then `x.matmul(sign_tensor)` with F16 `x` → **matmul dtype mismatch**.

**Fix (vendored `maolan-llama`):** cast Q/K to F32 around `rope.apply`, cast results back to the activation dtype. Leave RoPE frequency tensors in F32.

### Whisper after chat

If the process were locked to F16, Whisper’s `MixedPrecisionAdapter` keeps some layers (e.g. conv) in F32 → `conv1d` F16 vs F32, or Flex panics on `layer_norm_f16`.

**Fix:** never lock device to F16 on Android; keep Whisper on f32 packs + `MixedPrecisionAdapter` as usual.

### Tied head forward

```rust
linear(h, tok_embeddings.weight.transpose(), None)
```

Requires `h` and embedding weights to share a float dtype (both F16 after a correct load).

## Session / UX behavior on Android

### Model swap per utterance

With `enable_chat` on Android:

1. Status `loading-asr` — drop Llama (export history), load Whisper.
2. `transcribing`
3. Status `loading-chat` — drop Whisper, reload Llama, `import_history`.
4. `thinking` / streamed assistant text (and TTS if enabled).

Expect **multi-second pauses** on every turn while chat reloads from disk. That is intentional RAM trading, not a stuck UI.

History is preserved across reloads via `export_history` / `import_history` (roles + text; KV is reset).

### Chat checkbox / RAM gating (UI)

Wrong approach (caused the checkbox to look “gone” / disabled and killed follow-up chat):

- Treat `ActivityManager.MemoryInfo.availMem < 2.5 GB` as “chat not allowed” **after** weights are already resident.
- Set `chatAllowed = false` and `enableChat = false` inside session ensure when availMem is low.

Correct approach:

- **`deviceSupportsChat`** — total RAM ≥ ~5.5 GB **and** chat weights present → checkbox stays enabled.
- **`hasHeadroomToLoadChat`** — availMem check **only** when starting a **fresh** load (`session == null`), not when chat is already on.
- Do not clear `enableChat` just because availMem dropped after a successful load.

### Hold-to-talk races

- Enabling Chat should **start** `Session` load immediately (don’t wait for first press).
- `onRelease` must **join** the press/load job before checking `isRecording()`; otherwise short holds hit “session not ready” while chat is still loading.
- Avoid firing a second parallel `ensureSession` from the button in addition to `onPress`.

## Models on device

```text
/data/data/com.audiobot.app/files/models/
├── base.en.cfg
├── base.en-tokenizer.json
├── base.en.bpk          # f32 — primary Whisper path on Flex
├── base.en-f16.bpk      # optional; useful if device dtype were f16
├── chat/
│   ├── model.safetensors   # BF16 HF Llama 3.2 1B Instruct (~2.3G)
│   └── tokenizer.model
└── tts/                 # optional
    ├── kokoro-v1.0.bpk
    ├── voices-v1.0.bin
    └── vocab.json
```

Preferred push (debuggable debug APK; skips `medium.*` and ONNX):

```bash
./scripts/push-android-models.sh
# WHISPER_STEM=base.en PACKAGE=com.audiobot.app MODELS=./models
```

The script `adb push`es into `/data/local/tmp`, then `run-as` copies into `files/models/`. Chat is ~2.3 GB — expect a long transfer. Device Explorer works too.

Chat loader prefers `model.bpk` if present; a bloated untied bpk is worse than chunked safetensors — prefer safetensors until packs are known tied and compact.

Desktop helper: `cargo run -p audiobot-core --release --bin convert_chat_bpk -- models/chat` (verify size ≪ 2.8G and no duplicate `output.weight`).

## Debugging checklist

| Symptom | Likely cause | What to do |
|---------|--------------|------------|
| Process dies during “loading-chat” | LMK / mmap peak / swap thrash | Reboot phone; confirm chunked load build; check `adb shell cat /proc/meminfo`; watch RSS via `/proc/$PID/status` |
| `matmul` F16 vs F32 in chat | RoPE sign tensor or mixed aux dtype | Ensure RoPE cast workaround + F16 KV rebind |
| `layer_norm_f16` / fused op not implemented | Whisper f16 on Flex | Use f32 Whisper; don’t `configure(F16)` for the process |
| `conv1d` F16 vs F32 in ASR | Device locked f16 + mixed Whisper | Same — keep device f32 |
| Chat checkbox disabled / “disappears” | availMem gate after load | Use `deviceSupportsChat` for toggle enablement |
| Follow-up turns ignore chat | `enableChat` cleared by RAM check | Don’t disable chat after successful load |
| Long pause every utterance | ASR↔chat swap | Expected; status should show `loading-asr` / `loading-chat` |
| `LLVMContextCreate` | Built with `cpu` feature | Rebuild without `cpu` |
| NaN Whisper / wgpu failures | Adreno wgpu path | Stay on Flex for Android |
| Gradle SSL failures | Zscaler / corporate MITM | Custom cacerts truststore for Gradle JVM |

Useful commands:

```bash
adb shell cat /proc/meminfo | head
adb shell pidof com.audiobot.app
adb shell cat /proc/$(adb shell pidof -s com.audiobot.app)/status | grep -E 'VmRSS|VmSwap'
adb logcat | grep -iE 'audiobot|lmkd|Kill'
```

Rust `eprintln!` from the `.so` is easy to miss in logcat; prefer UI `StatusListener` / error strings for user-visible failures.

## Architecture summary (Android-specific)

```text
Compose UI ──► AudiobotViewModel ──► UniFFI Session
                                      │
                    enable_chat=false │  load ASR (+ optional TTS)
                    enable_chat=true  │  load chat only at create
                                      │
                         process_utterance (Android + chat):
                           chat ──drop──► ASR ──transcribe──► drop
                                ──reload chat + history──► reply
```

Core files to read when changing Android behavior:

| File | Role |
|------|------|
| `crates/audiobot-core/src/device.rs` | Flex forced on Android |
| `crates/audiobot-core/src/chat.rs` | f16 weights, chunked load, tied head, no device configure on Android |
| `crates/audiobot-core/src/asr.rs` | Skip VAD/warmup on Flex/Android; dtype adapters |
| `crates/audiobot-core/src/session.rs` | ASR↔chat swap, history, shorter Android `max_seq_len` |
| `vendor/maolan-llama/src/transformer.rs` | Tied head forward; RoPE f32 cast workaround |
| `android/.../ModelStore.kt` | Paths + RAM gates |
| `android/.../AudiobotViewModel.kt` | Session lifecycle, checkbox, hold/release races |
| `scripts/build-android-lib.sh` | Feature defaults, cdylib, UniFFI |
| `scripts/push-android-models.sh` | `adb` → `filesDir/models` (debug `run-as`) |

## Open / future work

- Reliable **wgpu/Vulkan** on Adreno (or other mobile GPUs) so Flex is not required.
- Smaller chat models or **int8/int4** quantization if Burn/maolan-llama gain solid support.
- True **zero-copy / streaming** weight load without per-group remmap.
- Compact **tied** `model.bpk` export verified under ~1.3–1.6 GB for faster reloads during swap.
- Optional “chat stays loaded” mode on high-RAM devices (≥12–16 GB) to avoid per-turn reload.

## Quick build/run reminder

```bash
FEATURES=wgpu,uniffi,tts ./scripts/build-android-lib.sh
cd android && ./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
./scripts/push-android-models.sh
```

Then enable **Chat** once (wait for `status: ready`), and expect `loading-asr` / `loading-chat` on every hold-to-talk turn.
