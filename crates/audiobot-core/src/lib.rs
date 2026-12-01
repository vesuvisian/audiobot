//! Shared audiobot engines and session API for Mac CLI and Android hosts.

pub mod asr;
pub mod audio;
pub mod chat;
pub mod device;
pub mod session;
pub mod stream_text;

#[cfg(feature = "tts")]
pub mod tts;
#[cfg(feature = "tts")]
pub mod tts_model;

pub use asr::{AsrConfig, AsrEngine};
pub use audio::{TARGET_SAMPLE_RATE, rms, to_whisper_waveform};
pub use chat::{ChatConfig, ChatEngine, ChatReply};
pub use device::{backend_name, select_device};
pub use session::{
    AudiobotError, LogStatus, Session, SessionConfig, StatusCallback, TurnCallback, TurnResult,
};

#[cfg(feature = "tts")]
pub use tts::{SAMPLE_RATE as TTS_SAMPLE_RATE, TtsAudio, TtsConfig, TtsEngine};

#[cfg(feature = "uniffi")]
uniffi::setup_scaffolding!();
