//! Local Llama chat via vendored maolan-llama (Burn).

use anyhow::{Context, Result, bail};
use burn::tensor::{DType, Device, FloatDType};
use crate::device::backend_name;
use burn_store::{
    BurnpackStore, FloatCastAdapter, KeyRemapper, ModuleAdapter, ModuleSnapshot, PathFilter,
    PyTorchToBurnAdapter, SafetensorsStore,
};
use maolan_llama::llama::{Llama, LlamaConfig};
use maolan_llama::sampling::Sampler;
use maolan_llama::tokenizer::Tiktoken;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Keep this short — Llama 3.2 1B mishandles long/compound system instructions
/// (e.g. hedges like "if unsure, say so" can derail factual answers).
const DEFAULT_SYSTEM: &str =
    "You are a helpful voice assistant. Give accurate, clear answers in natural spoken language.";

const TOKENIZER_URL: &str = "https://huggingface.co/tracel-ai/llama-3.2-1b-instruct-burn/resolve/main/tokenizer.model?download=true";

/// Resolve chat float dtype.
///
/// - **Desktop (Metal):** default **f32** (faster decode for this 1B model today).
///   Set `AUDIOBOT_CHAT_F16=1` to opt into f16.
/// - **Android:** default **f16** — f32 Llama ~4GB RSS gets the process LMK-killed on
///   typical phones. Set `AUDIOBOT_CHAT_F32=1` to force f32 if you have the RAM.
///
/// Must configure the device before any tensors exist so RoPE/KV match the weights.
fn configure_chat_dtype(device: &mut Device) -> Result<DType> {
    let prefer_f16 = if cfg!(target_os = "android") {
        std::env::var_os("AUDIOBOT_CHAT_F32").is_none()
    } else {
        std::env::var_os("AUDIOBOT_CHAT_F16").is_some()
    };

    if !prefer_f16 {
        eprintln!("audiobot: chat compute dtype f32");
        return Ok(DType::F32);
    }

    // Android Flex cannot run Whisper's f16 custom kernels (layer_norm_f16). Burn also
    // locks device float dtype after the first configure(), so setting F16 here would
    // break ASR after chat. Keep the device at F32 and only store chat weights as f16;
    // KV/RoPE are rebound to f16 after load (see rebind_chat_aux_f16).
    if cfg!(target_os = "android") {
        eprintln!(
            "audiobot: chat weight dtype f16 (device stays f32 for Whisper Flex compatibility)"
        );
        return Ok(DType::F16);
    }

    if let Err(err) = device.configure(FloatDType::F16) {
        eprintln!(
            "audiobot: device.configure(f16) failed ({err}); loading weight tensors as f16 anyway"
        );
    } else {
        eprintln!("audiobot: chat compute dtype f16");
    }
    Ok(DType::F16)
}

pub struct ChatConfig {
    pub model_dir: PathBuf,
    pub max_new_tokens: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub max_seq_len: usize,
    pub system_prompt: String,
    pub seed: u64,
}

impl Default for ChatConfig {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::from("models/chat"),
            max_new_tokens: 256,
            // Lower than Meta's 0.6 chat default — 1B models hallucinate less when cooler.
            temperature: 0.3,
            top_p: 0.9,
            max_seq_len: 2048,
            system_prompt: DEFAULT_SYSTEM.to_string(),
            seed: 42,
        }
    }
}

struct Turn {
    role: &'static str,
    content: String,
}

pub struct ChatReply {
    pub text: String,
    pub tokens: usize,
    pub seconds: f64,
}

pub struct ChatEngine {
    llama: Llama<Tiktoken>,
    history: Vec<Turn>,
    system_prompt: String,
    max_new_tokens: usize,
    temperature: f64,
    top_p: f64,
    seed: u64,
}

impl ChatEngine {
    /// Load chat weights onto `device`. Configure float dtype on `device` *before*
    /// any other tensors are created on that device when chat is enabled.
    pub fn load(cfg: &ChatConfig, mut device: Device) -> Result<Self> {
        let dtype = configure_chat_dtype(&mut device)?;

        fs::create_dir_all(&cfg.model_dir)
            .with_context(|| format!("create chat model directory {}", cfg.model_dir.display()))?;

        let tokenizer_path = ensure_tokenizer(&cfg.model_dir)?;
        let checkpoint = resolve_checkpoint(&cfg.model_dir)?;

        eprintln!(
            "audiobot: loading chat model from {} …",
            checkpoint.display()
        );
        let started = Instant::now();

        let mut llama = LlamaConfig::llama3_2_1b(tokenizer_path.to_str().unwrap())
            .with_max_seq_len(cfg.max_seq_len)
            .init::<Tiktoken>(&device)
            .map_err(|err| anyhow::anyhow!("init Llama 3.2 1B: {err}"))?;

        if checkpoint.extension().and_then(|e| e.to_str()) == Some("bpk") {
            load_burnpack(&mut llama, &checkpoint, dtype)?;
        } else {
            load_safetensors(&mut llama, &checkpoint, dtype)?;
        }

        // When weights are f16 but the device float dtype stayed f32 (Android), align
        // KV cache + RoPE so attention does not mix f16 activations with f32 aux tensors.
        if dtype == DType::F16 {
            rebind_chat_aux_f16(&mut llama);
        }

        eprintln!("audiobot: chat model ready in {:.2?}", started.elapsed());

        let mut engine = Self {
            llama,
            history: Vec::new(),
            system_prompt: cfg.system_prompt.clone(),
            max_new_tokens: cfg.max_new_tokens,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
            seed: cfg.seed,
        };
        // Warmup allocates KV/activations on top of weights; skip on Android where LMK
        // already kills ~3GB chat+ASR loads.
        if !cfg!(target_os = "android") {
            engine.warmup()?;
        }
        Ok(engine)
    }

    /// Prefill + one decode step so shaders / autotune are paid at startup.
    fn warmup(&mut self) -> Result<()> {
        eprintln!("audiobot: warming up chat {} kernels…", backend_name());
        let started = Instant::now();
        let mut sampler = Sampler::Argmax;
        let _ = self.llama.generate("Hi", 1, 0.0, &mut sampler);
        self.llama.reset();
        eprintln!("audiobot: chat warmup done in {:.2?}", started.elapsed());
        Ok(())
    }

    /// Write loaded weights as an f16 burnpack (compact Android-friendly pack).
    pub fn export_burnpack_f16(&mut self, path: &Path) -> Result<()> {
        // Keep pack tied-head sized — don't persist a duplicate output.weight.
        self.llama.model.release_untied_output(&self.llama.device);
        let mut store = BurnpackStore::from_file(
            path.to_str()
                .ok_or_else(|| anyhow::anyhow!("non-utf8 burnpack path"))?,
        )
        .overwrite(true)
        .with_to_adapter(FloatCastAdapter::to(DType::F16))
        .filter(burn_store::PathFilter::new().with_predicate(|path, _| path != "output.weight"));
        self.llama
            .model
            .save_into(&mut store)
            .map_err(|e| anyhow::anyhow!("save burnpack {}: {e}", path.display()))?;
        Ok(())
    }

    /// Drop conversation turns and reset the Llama KV cache.
    pub fn clear_history(&mut self) {
        self.history.clear();
        self.llama.reset();
    }

    /// Snapshot history for Android model-swapping (ASR ↔ chat) across reloads.
    pub fn export_history(&self) -> Vec<(String, String)> {
        self.history
            .iter()
            .map(|t| (t.role.to_string(), t.content.clone()))
            .collect()
    }

    /// Restore history from [`export_history`] after a fresh load.
    pub fn import_history(&mut self, turns: Vec<(String, String)>) {
        self.history.clear();
        for (role, content) in turns {
            let role = match role.as_str() {
                "assistant" => "assistant",
                _ => "user",
            };
            self.history.push(Turn { role, content });
        }
        self.llama.reset();
    }

    pub fn reply(&mut self, user_text: &str) -> Result<ChatReply> {
        self.reply_streaming(user_text, |_| Ok(()))
    }

    /// Generate a reply, invoking `on_chunk` for each speakable sentence/clause as it
    /// completes so hosts can start TTS before full generation finishes.
    pub fn reply_streaming<F>(&mut self, user_text: &str, mut on_chunk: F) -> Result<ChatReply>
    where
        F: FnMut(&str) -> Result<()>,
    {
        let user_text = user_text.trim();
        if user_text.is_empty() {
            bail!("empty user text");
        }

        self.history.push(Turn {
            role: "user",
            content: user_text.to_string(),
        });

        // Fresh sampler per turn; vary seed so top-p does not replay the same nucleus path.
        let turn_seed = self.seed.wrapping_add(self.history.len() as u64);
        let mut sampler = if self.temperature > 0.0 {
            Sampler::new_top_p(self.top_p, turn_seed)
        } else {
            Sampler::Argmax
        };

        // Always re-prefill the full chat template. Incremental KV was faster but drifted
        // from the canonical Llama 3 prompt (hurts multi-turn accuracy on this 1B model).
        let prompt = format_llama3_prompt(&self.system_prompt, &self.history);
        let mut chunker = crate::stream_text::SpeakableChunker::new();
        let mut chunk_err: Option<anyhow::Error> = None;
        let output = self.llama.generate_streaming(
            &prompt,
            self.max_new_tokens,
            self.temperature,
            &mut sampler,
            &mut |delta| {
                if chunk_err.is_some() {
                    return;
                }
                for chunk in chunker.push(delta) {
                    if let Err(err) = on_chunk(&chunk) {
                        chunk_err = Some(err);
                        return;
                    }
                }
            },
        );
        if let Some(err) = chunk_err {
            return Err(err);
        }
        if let Some(chunk) = chunker.flush() {
            on_chunk(&chunk)?;
        }

        let reply = output.text.trim().to_string();
        self.history.push(Turn {
            role: "assistant",
            content: reply.clone(),
        });

        Ok(ChatReply {
            text: reply,
            tokens: output.tokens,
            seconds: output.time,
        })
    }
}

fn format_llama3_prompt(system: &str, history: &[Turn]) -> String {
    let mut out = String::new();
    out.push_str("<|start_header_id|>system<|end_header_id|>\n\n");
    out.push_str(system);
    out.push_str("<|eot_id|>");
    for turn in history {
        out.push_str("<|start_header_id|>");
        out.push_str(turn.role);
        out.push_str("<|end_header_id|>\n\n");
        out.push_str(&turn.content);
        out.push_str("<|eot_id|>");
    }
    out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    out
}

fn resolve_checkpoint(dir: &Path) -> Result<PathBuf> {
    let bpk = dir.join("model.bpk");
    if bpk.is_file() {
        return Ok(bpk);
    }
    let st = dir.join("model.safetensors");
    if st.is_file() {
        return Ok(st);
    }
    bail!(
        "chat weights not found under {}. Place model.safetensors (HF Llama 3.2 1B Instruct) \
         or model.bpk there. See README.",
        dir.display()
    );
}

fn ensure_tokenizer(dir: &Path) -> Result<PathBuf> {
    let path = dir.join("tokenizer.model");
    if path.is_file() {
        return Ok(path);
    }

    eprintln!(
        "audiobot: downloading Llama tokenizer to {} …",
        path.display()
    );
    download_file(TOKENIZER_URL, &path)
        .with_context(|| format!("download tokenizer to {}", path.display()))?;
    Ok(path)
}

fn download_file(url: &str, dest: &Path) -> Result<()> {
    let response = ureq::get(url)
        .call()
        .map_err(|err| anyhow::anyhow!("HTTP GET {url}: {err}"))?;
    let mut reader = response.into_body().into_reader();
    let tmp = dest.with_extension("model.part");
    {
        let mut file =
            fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        std::io::copy(&mut reader, &mut file)
            .with_context(|| format!("write {}", tmp.display()))?;
        file.flush()?;
    }
    fs::rename(&tmp, dest)
        .with_context(|| format!("rename {} → {}", tmp.display(), dest.display()))?;
    Ok(())
}

fn load_burnpack(llama: &mut Llama<Tiktoken>, checkpoint: &Path, dtype: DType) -> Result<()> {
    let mut store = BurnpackStore::from_file(
        checkpoint
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("non-utf8 burnpack path"))?,
    )
    .with_from_adapter(FloatCastAdapter::to(dtype))
    // Prefer tied head; ignore a materialised output.weight if present in older packs.
    .allow_partial(true);
    llama
        .model
        .load_from(&mut store)
        .with_context(|| format!("load burnpack {}", checkpoint.display()))?;
    llama.model.release_untied_output(&llama.device);
    Ok(())
}

fn rebind_chat_aux_f16(llama: &mut Llama<Tiktoken>) {
    // KV must match activation dtype (f16). RoPE stays f32 — apply() always builds an
    // f32 sign matrix from device defaults; attention casts Q/K to f32 around RoPE.
    for cache in &mut llama.cache {
        cache.rebind_dtype(DType::F16);
    }
    eprintln!("audiobot: rebound chat KV cache to f16");
}

fn chat_key_patterns() -> Vec<(&'static str, &'static str)> {
    vec![
        (r"^model\.embed_tokens\.(.+)$", "tok_embeddings.$1"),
        (r"^lm_head\.(.+)$", "output.$1"),
        (r"^model\.norm\.weight$", "norm.gamma"),
        (
            r"^model\.layers\.([0-9]+)\.input_layernorm\.weight$",
            "layers.$1.attention_norm.gamma",
        ),
        (
            r"^model\.layers\.([0-9]+)\.post_attention_layernorm\.weight$",
            "layers.$1.ffn_norm.gamma",
        ),
        (
            r"^model\.layers\.([0-9]+)\.self_attn\.q_proj\.(.+)$",
            "layers.$1.attention.wq.$2",
        ),
        (
            r"^model\.layers\.([0-9]+)\.self_attn\.k_proj\.(.+)$",
            "layers.$1.attention.wk.$2",
        ),
        (
            r"^model\.layers\.([0-9]+)\.self_attn\.v_proj\.(.+)$",
            "layers.$1.attention.wv.$2",
        ),
        (
            r"^model\.layers\.([0-9]+)\.self_attn\.o_proj\.(.+)$",
            "layers.$1.attention.wo.$2",
        ),
        (
            r"^model\.layers\.([0-9]+)\.mlp\.gate_proj\.(.+)$",
            "layers.$1.feed_forward.swiglu.linear_inner.$2",
        ),
        (
            r"^model\.layers\.([0-9]+)\.mlp\.up_proj\.(.+)$",
            "layers.$1.feed_forward.swiglu.linear_outer.$2",
        ),
        (
            r"^model\.layers\.([0-9]+)\.mlp\.down_proj\.(.+)$",
            "layers.$1.feed_forward.w2.$2",
        ),
    ]
}

fn load_safetensors(llama: &mut Llama<Tiktoken>, checkpoint: &Path, dtype: DType) -> Result<()> {
    // Android: load in groups so each safetensors mmap is dropped before the next.
    // A single-pass mmap faults ~2.3GB of file pages on top of the resident weights and
    // gets LMK-killed (~4GB peak). Chunked load peaks near weight size only (~2GB).
    if cfg!(target_os = "android") {
        load_safetensors_chunked(llama, checkpoint, dtype)?;
    } else {
        load_safetensors_once(llama, checkpoint, dtype, None)?;
    }
    eprintln!("audiobot: using tied chat head (tok_embeddings → logits)");
    llama.model.release_untied_output(&llama.device);
    Ok(())
}

fn load_safetensors_once(
    llama: &mut Llama<Tiktoken>,
    checkpoint: &Path,
    dtype: DType,
    filter: Option<PathFilter>,
) -> Result<()> {
    let remapper = KeyRemapper::from_patterns(chat_key_patterns())
        .map_err(|err| anyhow::anyhow!("chat key remapper: {err}"))?;
    let adapter = PyTorchToBurnAdapter.chain(FloatCastAdapter::to(dtype));
    let full_load = filter.is_none();
    let mut store = SafetensorsStore::from_file(checkpoint)
        .with_from_adapter(adapter)
        .remap(remapper)
        // Llama 3.2 Instruct often omits lm_head / output (tied to embed_tokens).
        .allow_partial(true);
    if let Some(filter) = filter {
        store = store.filter(filter);
    }

    let result = llama
        .model
        .load_from(&mut store)
        .with_context(|| format!("load safetensors {}", checkpoint.display()))?;

    let missing: Vec<_> = result.missing.iter().map(|m| m.0.as_str()).collect();
    // output.weight is intentionally omitted — Transformer::forward ties logits to embeddings.
    let other_missing: Vec<_> = missing
        .iter()
        .copied()
        .filter(|m| *m != "output.weight")
        .collect();
    // Chunked loads always report other params as missing; only enforce on full load.
    if full_load && !other_missing.is_empty() {
        bail!(
            "chat checkpoint missing tensors: {}",
            other_missing.join(", ")
        );
    }
    Ok(())
}

fn load_safetensors_chunked(
    llama: &mut Llama<Tiktoken>,
    checkpoint: &Path,
    dtype: DType,
) -> Result<()> {
    // Burn-side path prefixes after remapping. Llama 3.2 1B has 16 layers.
    let mut groups: Vec<String> = vec!["^tok_embeddings\\.".to_string()];
    for layer in 0..16 {
        groups.push(format!("^layers\\.{layer}\\."));
    }
    groups.push("^norm\\.".to_string());

    eprintln!(
        "audiobot: loading chat safetensors in {} groups (low-RAM) …",
        groups.len()
    );
    for (i, pattern) in groups.iter().enumerate() {
        eprintln!("audiobot: chat weight group {}/{} ({pattern})", i + 1, groups.len());
        let filter = PathFilter::new().with_regex(pattern);
        load_safetensors_once(llama, checkpoint, dtype, Some(filter))?;
        llama.device.memory_cleanup();
    }
    Ok(())
}
