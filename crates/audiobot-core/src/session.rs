//! Host-facing session API: ASR → optional chat → optional TTS PCM.

use anyhow::{Result, bail};
use std::path::PathBuf;
use std::sync::Mutex;

use crate::asr::{AsrConfig, AsrEngine};
use crate::audio::{rms, to_whisper_waveform};
use crate::chat::{ChatConfig, ChatEngine};
use crate::device::select_device;
#[cfg(feature = "tts")]
use crate::stream_text::SpeakableChunker;
#[cfg(feature = "tts")]
use crate::tts::{TtsConfig, TtsEngine};

/// Configuration for [`Session::create`]. Paths are filesystem strings.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "uniffi", derive(uniffi::Record))]
pub struct SessionConfig {
    pub model_dir: String,
    pub model: String,
    pub language: String,
    pub use_f16: bool,
    pub enable_chat: bool,
    pub chat_model_dir: String,
    pub max_new_tokens: u32,
    pub temperature: f64,
    pub top_p: f64,
    pub chat_system: Option<String>,
    pub enable_tts: bool,
    pub tts_model_dir: String,
    pub tts_voice: String,
    pub tts_speed: f32,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            model_dir: "models".into(),
            model: "base.en".into(),
            language: "en".into(),
            use_f16: true,
            enable_chat: false,
            chat_model_dir: "models/chat".into(),
            max_new_tokens: 256,
            temperature: 0.3,
            top_p: 0.9,
            chat_system: None,
            enable_tts: false,
            tts_model_dir: "models/tts".into(),
            tts_voice: "af_heart".into(),
            tts_speed: 1.0,
        }
    }
}

/// Result of one turn (utterance, ask, or speak).
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "uniffi", derive(uniffi::Record))]
pub struct TurnResult {
    pub transcript: String,
    pub assistant_reply: String,
    pub tts_pcm_f32: Vec<f32>,
    pub tts_sample_rate: u32,
}

/// Progress + progressive text/audio for UI hosts (UniFFI foreign callback).
#[cfg(feature = "uniffi")]
#[uniffi::export(with_foreign)]
pub trait StatusListener: Send + Sync {
    fn on_status(&self, status: String);
    /// Final user transcript (after ASR), before chat/TTS streaming begins.
    fn on_transcript(&self, text: String);
    /// Speakable assistant chunk (sentence/clause) as soon as it is ready.
    fn on_assistant_text(&self, text: String);
    /// PCM for one speakable chunk; may be called multiple times per turn.
    fn on_tts_pcm(&self, pcm_f32: Vec<f32>, sample_rate: u32);
}

/// Plain Rust turn callback used by the CLI (and UniFFI bridge).
pub trait TurnCallback: Send + Sync {
    fn on_status(&self, status: &str);
    fn on_transcript(&self, text: &str) {
        let _ = text;
    }
    fn on_assistant_text(&self, text: &str) {
        let _ = text;
    }
    fn on_tts_pcm(&self, samples: &[f32], sample_rate: u32) {
        let _ = (samples, sample_rate);
    }
}

/// Backward-compatible status-only callback.
pub trait StatusCallback: Send + Sync {
    fn on_status(&self, status: &str);
}

impl<T: StatusCallback + ?Sized> TurnCallback for T {
    fn on_status(&self, status: &str) {
        StatusCallback::on_status(self, status);
    }
}

pub struct LogStatus;

impl StatusCallback for LogStatus {
    fn on_status(&self, status: &str) {
        eprintln!("audiobot: {status}");
    }
}

struct SessionInner {
    config: SessionConfig,
    asr: Option<AsrEngine>,
    chat: Option<ChatEngine>,
    #[cfg(feature = "tts")]
    tts: Option<TtsEngine>,
    /// Preserved across Android ASR↔chat swaps.
    chat_history: Vec<(String, String)>,
}

/// Loaded engines + turn orchestration.
#[cfg_attr(feature = "uniffi", derive(uniffi::Object))]
pub struct Session {
    inner: Mutex<SessionInner>,
}

fn chat_config_from(config: &SessionConfig) -> ChatConfig {
    let mut cfg = ChatConfig {
        model_dir: PathBuf::from(&config.chat_model_dir),
        max_new_tokens: config.max_new_tokens as usize,
        temperature: config.temperature,
        top_p: config.top_p,
        max_seq_len: if cfg!(target_os = "android") {
            512
        } else {
            ChatConfig::default().max_seq_len
        },
        ..ChatConfig::default()
    };
    if let Some(system) = config.chat_system.clone() {
        cfg.system_prompt = system;
    }
    cfg
}

fn load_asr(config: &SessionConfig) -> Result<AsrEngine> {
    let device = select_device();
    // Burn locks float dtype after the first configure(). Chat sets F16 on Android; Whisper
    // must match or conv1d sees F16 activations vs F32 weights. Prefer the f16 pack when
    // the device is already F16 (generic Flex kernels; fused f16 is CubeCL-only).
    let device_is_f16 = matches!(
        device.settings().float_dtype,
        burn::tensor::FloatDType::F16
    );
    if device_is_f16 && !config.use_f16 {
        eprintln!("audiobot: device is f16; loading Whisper f16 to match chat dtype");
    }
    AsrEngine::load(
        &AsrConfig {
            model_dir: PathBuf::from(&config.model_dir),
            model: config.model.clone(),
            language: config.language.clone(),
            use_f16: config.use_f16 || device_is_f16,
        },
        device,
    )
}

fn load_chat(config: &SessionConfig) -> Result<ChatEngine> {
    ChatEngine::load(&chat_config_from(config), select_device())
}

impl Session {
    /// Load models according to `config`. Chat is loaded before ASR when both are enabled
    /// so float dtype is configured before Whisper tensors exist on the device.
    pub fn create(config: SessionConfig) -> Result<Self> {
        Self::create_with_status(config, &LogStatus)
    }

    pub fn create_with_status(config: SessionConfig, status: &dyn StatusCallback) -> Result<Self> {
        if config.enable_tts && !cfg!(feature = "tts") {
            bail!("TTS requested but audiobot-core was built without the `tts` feature");
        }

        // Android phones cannot hold f16 Llama 1B + Whisper in RAM together (LMK ~3GB).
        // With chat enabled, load chat only here; ASR is swapped in per utterance.
        let android_swap = cfg!(target_os = "android") && config.enable_chat;

        let chat = if config.enable_chat {
            status.on_status("loading-chat");
            Some(load_chat(&config)?)
        } else {
            None
        };

        let asr = if android_swap {
            None
        } else {
            status.on_status("loading-asr");
            Some(load_asr(&config)?)
        };

        #[cfg(feature = "tts")]
        let tts = if config.enable_tts {
            status.on_status("loading-tts");
            Some(TtsEngine::load(&TtsConfig {
                model_dir: PathBuf::from(&config.tts_model_dir),
                voice: config.tts_voice.clone(),
                speed: config.tts_speed,
            })?)
        } else {
            None
        };

        Ok(Self {
            inner: Mutex::new(SessionInner {
                config,
                asr,
                chat,
                #[cfg(feature = "tts")]
                tts,
                chat_history: Vec::new(),
            }),
        })
    }

    /// Create a session without loading ASR (for CLI `ask` / `speak` only).
    pub fn create_text_only(config: SessionConfig) -> Result<Self> {
        Self::create_text_only_with_status(config, &LogStatus)
    }

    pub fn create_text_only_with_status(
        config: SessionConfig,
        status: &dyn StatusCallback,
    ) -> Result<Self> {
        if config.enable_tts && !cfg!(feature = "tts") {
            bail!("TTS requested but audiobot-core was built without the `tts` feature");
        }

        let chat = if config.enable_chat {
            status.on_status("loading-chat");
            Some(load_chat(&config)?)
        } else {
            None
        };

        #[cfg(feature = "tts")]
        let tts = if config.enable_tts {
            status.on_status("loading-tts");
            Some(TtsEngine::load(&TtsConfig {
                model_dir: PathBuf::from(&config.tts_model_dir),
                voice: config.tts_voice.clone(),
                speed: config.tts_speed,
            })?)
        } else {
            None
        };

        Ok(Self {
            inner: Mutex::new(SessionInner {
                config,
                asr: None,
                chat,
                #[cfg(feature = "tts")]
                tts,
                chat_history: Vec::new(),
            }),
        })
    }

    /// Resample host PCM, transcribe, optionally chat + synthesize reply PCM.
    ///
    /// When chat is enabled, speakable sentences/clauses are streamed into TTS as they
    /// finish generating so hosts can start playback before the full reply exists.
    pub fn process_utterance(
        &self,
        pcm_f32: Vec<f32>,
        sample_rate: u32,
        turn: &dyn TurnCallback,
    ) -> Result<TurnResult> {
        let waveform = to_whisper_waveform(&pcm_f32, sample_rate)?;
        if waveform.is_empty() || rms(&waveform) < 1e-4 {
            bail!("silence detected; nothing to transcribe");
        }

        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("session lock poisoned"))?;

        // Android chat mode: free Llama, load Whisper, transcribe, then swap back.
        let want_chat = inner.config.enable_chat;
        let need_swap = cfg!(target_os = "android") && want_chat;
        if need_swap {
            ensure_asr_loaded(&mut inner, turn)?;
        }

        let asr = inner
            .asr
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ASR not loaded"))?;

        turn.on_status("transcribing");
        let transcript = asr.transcribe_waveform(&waveform)?;
        if transcript.is_empty() {
            if need_swap {
                ensure_chat_loaded(&mut inner, turn)?;
            }
            return Ok(TurnResult::default());
        }

        turn.on_transcript(&transcript);

        let mut result = TurnResult {
            transcript: transcript.clone(),
            ..TurnResult::default()
        };

        if want_chat {
            if need_swap {
                ensure_chat_loaded(&mut inner, turn)?;
            }
            turn.on_status("thinking");
            result = append_streamed_reply(&mut inner, &transcript, turn, result)?;
            if let Some(chat) = inner.chat.as_ref() {
                inner.chat_history = chat.export_history();
            }
        }

        Ok(result)
    }

    /// Clear chat conversation history (and Llama KV). No-op if chat is disabled.
    pub fn clear_chat(&self) -> Result<()> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("session lock poisoned"))?;
        if let Some(chat) = inner.chat.as_mut() {
            chat.clear_history();
        }
        Ok(())
    }

    /// One-shot chat (CLI `ask` / Android text ask).
    pub fn ask(&self, text: String, turn: &dyn TurnCallback) -> Result<TurnResult> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("session lock poisoned"))?;
        if inner.chat.is_none() {
            bail!("chat not enabled");
        }

        turn.on_status("thinking");
        append_streamed_reply(&mut inner, &text, turn, TurnResult::default())
    }

    /// Synthesize text only (CLI `speak`). Long text is chunked so audio can start early.
    pub fn speak(&self, text: String, turn: &dyn TurnCallback) -> Result<TurnResult> {
        #[cfg(feature = "tts")]
        {
            let inner = self
                .inner
                .lock()
                .map_err(|_| anyhow::anyhow!("session lock poisoned"))?;
            let tts = inner
                .tts
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("tts not enabled"))?;
            turn.on_status("speaking");

            let mut result = TurnResult::default();
            let mut chunker = SpeakableChunker::new();
            let mut chunks = chunker.push(&text);
            if let Some(rest) = chunker.flush() {
                chunks.push(rest);
            }
            if chunks.is_empty() {
                chunks.push(text);
            }

            for chunk in chunks {
                turn.on_assistant_text(&chunk);
                let audio = tts.synthesize(&chunk)?;
                if result.tts_sample_rate == 0 {
                    result.tts_sample_rate = audio.sample_rate;
                }
                turn.on_tts_pcm(&audio.samples, audio.sample_rate);
                result.tts_pcm_f32.extend_from_slice(&audio.samples);
            }
            return Ok(result);
        }
        #[cfg(not(feature = "tts"))]
        {
            let _ = (text, turn);
            bail!("tts feature not enabled in this build")
        }
    }
}

fn ensure_asr_loaded(inner: &mut SessionInner, turn: &dyn TurnCallback) -> Result<()> {
    if inner.asr.is_some() {
        return Ok(());
    }
    if let Some(chat) = inner.chat.take() {
        inner.chat_history = chat.export_history();
        drop(chat);
        eprintln!("audiobot: freed chat to load ASR (Android RAM swap)");
    }
    turn.on_status("loading-asr");
    inner.asr = Some(load_asr(&inner.config)?);
    Ok(())
}

fn ensure_chat_loaded(inner: &mut SessionInner, turn: &dyn TurnCallback) -> Result<()> {
    if inner.chat.is_some() {
        return Ok(());
    }
    if let Some(asr) = inner.asr.take() {
        drop(asr);
        eprintln!("audiobot: freed ASR to load chat (Android RAM swap)");
    }
    turn.on_status("loading-chat");
    let mut chat = load_chat(&inner.config)?;
    chat.import_history(std::mem::take(&mut inner.chat_history));
    inner.chat = Some(chat);
    Ok(())
}

fn append_streamed_reply(
    inner: &mut SessionInner,
    user_text: &str,
    turn: &dyn TurnCallback,
    mut result: TurnResult,
) -> Result<TurnResult> {
    #[cfg(feature = "tts")]
    {
        let mut speaking = false;
        let mut pcm = Vec::new();
        let mut sample_rate = 0u32;
        let SessionInner {
            chat, tts, asr: _, ..
        } = inner;
        let chat = chat
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("chat not enabled"))?;
        let tts = tts.as_ref();
        let reply = chat.reply_streaming(user_text, |chunk| {
            // Emit "speaking" before the first streamed token so CLI status
            // can overwrite "thinking…" instead of appending mid-assistant line.
            if tts.is_some() && !speaking {
                turn.on_status("speaking");
                speaking = true;
            }
            turn.on_assistant_text(chunk);
            if let Some(tts) = tts {
                let audio = tts.synthesize(chunk)?;
                if sample_rate == 0 {
                    sample_rate = audio.sample_rate;
                }
                turn.on_tts_pcm(&audio.samples, audio.sample_rate);
                pcm.extend_from_slice(&audio.samples);
            }
            Ok(())
        })?;
        result.assistant_reply = reply.text;
        result.tts_pcm_f32 = pcm;
        result.tts_sample_rate = sample_rate;
        Ok(result)
    }

    #[cfg(not(feature = "tts"))]
    {
        let chat = inner
            .chat
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("chat not enabled"))?;
        let reply = chat.reply_streaming(user_text, |chunk| {
            turn.on_assistant_text(chunk);
            Ok(())
        })?;
        result.assistant_reply = reply.text;
        Ok(result)
    }
}

/// UniFFI-safe error (plain `String` is not a valid throw type).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "uniffi", derive(uniffi::Error))]
#[cfg_attr(feature = "uniffi", uniffi(flat_error))]
pub enum AudiobotError {
    Message(String),
}

impl std::fmt::Display for AudiobotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Message(msg) => write!(f, "{msg}"),
        }
    }
}

impl From<anyhow::Error> for AudiobotError {
    fn from(err: anyhow::Error) -> Self {
        Self::Message(format!("{err:#}"))
    }
}

#[cfg(feature = "uniffi")]
#[uniffi::export]
impl Session {
    #[uniffi::constructor]
    pub fn new(config: SessionConfig) -> Result<std::sync::Arc<Self>, AudiobotError> {
        Session::create(config)
            .map(std::sync::Arc::new)
            .map_err(AudiobotError::from)
    }

    pub fn process_utterance_ffi(
        self: std::sync::Arc<Self>,
        pcm_f32: Vec<f32>,
        sample_rate: u32,
        listener: Option<std::sync::Arc<dyn StatusListener>>,
    ) -> Result<TurnResult, AudiobotError> {
        match listener.as_ref() {
            Some(l) => self
                .process_utterance(pcm_f32, sample_rate, &ForeignTurn(l.as_ref()))
                .map_err(AudiobotError::from),
            None => self
                .process_utterance(pcm_f32, sample_rate, &LogStatus)
                .map_err(AudiobotError::from),
        }
    }

    pub fn ask_ffi(
        self: std::sync::Arc<Self>,
        text: String,
        listener: Option<std::sync::Arc<dyn StatusListener>>,
    ) -> Result<TurnResult, AudiobotError> {
        match listener.as_ref() {
            Some(l) => self
                .ask(text, &ForeignTurn(l.as_ref()))
                .map_err(AudiobotError::from),
            None => self.ask(text, &LogStatus).map_err(AudiobotError::from),
        }
    }

    pub fn speak_ffi(
        self: std::sync::Arc<Self>,
        text: String,
        listener: Option<std::sync::Arc<dyn StatusListener>>,
    ) -> Result<TurnResult, AudiobotError> {
        match listener.as_ref() {
            Some(l) => self
                .speak(text, &ForeignTurn(l.as_ref()))
                .map_err(AudiobotError::from),
            None => self.speak(text, &LogStatus).map_err(AudiobotError::from),
        }
    }

    pub fn clear_chat_ffi(self: std::sync::Arc<Self>) -> Result<(), AudiobotError> {
        self.clear_chat().map_err(AudiobotError::from)
    }
}

#[cfg(feature = "uniffi")]
struct ForeignTurn<'a>(&'a dyn StatusListener);

#[cfg(feature = "uniffi")]
impl TurnCallback for ForeignTurn<'_> {
    fn on_status(&self, status: &str) {
        self.0.on_status(status.to_string());
    }

    fn on_transcript(&self, text: &str) {
        self.0.on_transcript(text.to_string());
    }

    fn on_assistant_text(&self, text: &str) {
        self.0.on_assistant_text(text.to_string());
    }

    fn on_tts_pcm(&self, samples: &[f32], sample_rate: u32) {
        self.0.on_tts_pcm(samples.to_vec(), sample_rate);
    }
}
