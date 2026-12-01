//! Hold Space to record from the mic; release to chat (and speak) via audiobot-core.
//! Default mode is interactive Llama chat with Kokoro TTS. Use `asr` for transcript-only.

mod input;
mod playback;
mod record;

use anyhow::{Context, Result, bail};
use audiobot_core::{LogStatus, Session, SessionConfig, TurnCallback, TurnResult};
use clap::{Args, Parser, Subcommand};
use input::{PttEvent, PttInput};
use playback::StreamingPlayer;
use record::{MIN_RECORD_MS, Recorder};
use std::io::{Write, stderr, stdout};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

/// Overwrite the current stderr status line (`\r` + erase-to-EOL).
fn status_progress(msg: &str) {
    let mut err = stderr().lock();
    let _ = write!(err, "\r{msg}\x1b[K");
    let _ = err.flush();
}

/// Finish an in-place status line so subsequent output starts on a fresh row.
fn status_finish_line(status_open: &AtomicBool) {
    if status_open.swap(false, Ordering::SeqCst) {
        eprintln!();
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "audiobot",
    about = "Hold Space to record, release to chat (and speak) locally — or use asr / ask / speak"
)]
struct Cli {
    #[command(flatten)]
    common: CommonArgs,

    #[command(flatten)]
    chat: ChatArgs,

    #[command(flatten)]
    tts: TtsArgs,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Args, Debug)]
struct CommonArgs {
    /// Directory containing `{model}.cfg`, `{model}-tokenizer.json`, and `.bpk` weights
    #[arg(long, global = true, default_value = "models")]
    model_dir: PathBuf,

    /// Model stem (e.g. base.en → models/base.en-f16.bpk)
    #[arg(long, global = true, default_value = "base.en")]
    model: String,

    /// Prefer `{model}-f16.bpk` mixed-precision weights
    #[arg(long, global = true, default_value_t = true, action = clap::ArgAction::Set)]
    f16: bool,

    /// Whisper language code, or `auto`
    #[arg(long, global = true, default_value = "en")]
    language: String,

    /// Optional substring to select a cpal input device
    #[arg(long, global = true)]
    device: Option<String>,
}

#[derive(Args, Debug)]
struct ChatArgs {
    /// Directory with chat `model.safetensors`/`model.bpk` and optional `tokenizer.model`
    #[arg(long, global = true, default_value = "models/chat")]
    chat_model_dir: PathBuf,

    /// Max new tokens for each chat reply
    #[arg(long, global = true, default_value_t = 256)]
    max_new_tokens: usize,

    /// Chat sampling temperature (0 = greedy)
    #[arg(long, global = true, default_value_t = 0.3)]
    temperature: f64,

    /// Top-p nucleus sampling threshold
    #[arg(long, global = true, default_value_t = 0.9)]
    top_p: f64,

    /// Optional system prompt for chat
    #[arg(long, global = true)]
    chat_system: Option<String>,

    /// Disable Kokoro TTS for chat replies
    #[arg(long, global = true, default_value_t = false)]
    no_tts: bool,
}

#[derive(Args, Debug)]
struct TtsArgs {
    /// Directory with Kokoro `kokoro-v1.0.bpk`, `voices-v1.0.bin`, and `vocab.json`
    #[arg(long, global = true, default_value = "models/tts")]
    tts_model_dir: PathBuf,

    /// Kokoro voice name (member stem inside voices-v1.0.bin)
    #[arg(long, global = true, default_value = "af_heart")]
    tts_voice: String,

    /// Kokoro speaking rate (1.0 = nominal)
    #[arg(long, global = true, default_value_t = 1.0)]
    tts_speed: f32,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Interactive ASR only (no chat / TTS)
    Asr,
    /// One-shot chat: send text to Llama, print (and speak) the reply, then exit
    Ask {
        /// Question to send to Llama
        text: String,
    },
    /// Synthesize text with Kokoro TTS once, then exit
    Speak {
        /// Text to speak
        text: String,
    },
}

fn main() {
    if let Err(err) = run() {
        eprintln!("audiobot: {err:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();

    let running = Arc::new(AtomicBool::new(true));
    {
        let running = Arc::clone(&running);
        ctrlc::set_handler(move || {
            running.store(false, Ordering::SeqCst);
        })
        .context("install Ctrl+C handler")?;
    }

    match cli.command {
        None => {
            let enable_tts = !cli.chat.no_tts;
            require_tts_feature(enable_tts)?;
            let config = session_config(&cli.common, &cli.chat, &cli.tts, true, enable_tts);
            let session = Session::create(config)?;
            run_ptt_loop(session, cli.common.device, &running, true, enable_tts)
        }
        Some(Command::Asr) => {
            let config = session_config(&cli.common, &cli.chat, &cli.tts, false, false);
            let session = Session::create(config)?;
            run_ptt_loop(session, cli.common.device, &running, false, false)
        }
        Some(Command::Ask { text }) => {
            let enable_tts = !cli.chat.no_tts;
            require_tts_feature(enable_tts)?;
            let config = session_config(&cli.common, &cli.chat, &cli.tts, true, enable_tts);
            let session = Session::create_text_only(config)?;
            println!("user: {text}");
            let _ = stdout().flush();
            let turn = CliTurn::new(true, enable_tts);
            let _ = session.ask(text, &turn)?;
            turn.finish_audio()?;
            Ok(())
        }
        Some(Command::Speak { text }) => {
            require_tts_feature(true)?;
            let config = session_config(&cli.common, &cli.chat, &cli.tts, false, true);
            let session = Session::create_text_only(config)?;
            let turn = CliTurn::new(/*print_chat*/ false, /*stream_audio*/ true);
            let _ = session.speak(text, &turn)?;
            turn.finish_audio()?;
            Ok(())
        }
    }
}

fn require_tts_feature(want_tts: bool) -> Result<()> {
    if want_tts && !cfg!(feature = "tts") {
        bail!(
            "TTS requires Kokoro support in the build. Re-run without --no-default-features \
             (or add --features tts): cargo run --profile release-fast -- …"
        );
    }
    Ok(())
}

fn session_config(
    common: &CommonArgs,
    chat: &ChatArgs,
    tts: &TtsArgs,
    enable_chat: bool,
    enable_tts: bool,
) -> SessionConfig {
    SessionConfig {
        model_dir: common.model_dir.display().to_string(),
        model: common.model.clone(),
        language: common.language.clone(),
        use_f16: common.f16,
        enable_chat,
        chat_model_dir: chat.chat_model_dir.display().to_string(),
        max_new_tokens: chat.max_new_tokens as u32,
        temperature: chat.temperature,
        top_p: chat.top_p,
        chat_system: chat.chat_system.clone(),
        enable_tts,
        tts_model_dir: tts.tts_model_dir.display().to_string(),
        tts_voice: tts.tts_voice.clone(),
        tts_speed: tts.tts_speed,
    }
}

fn run_ptt_loop(
    session: Session,
    device: Option<String>,
    running: &AtomicBool,
    chat: bool,
    tts: bool,
) -> Result<()> {
    let recorder = Recorder::open(device)?;
    let mut ptt = PttInput::new()?;
    eprintln!("{}", startup_hint(chat, tts));

    while running.load(Ordering::SeqCst) {
        let event = ptt.next_event()?;
        if !running.load(Ordering::SeqCst) {
            break;
        }

        match event {
            PttEvent::Quit => break,
            PttEvent::Reset => {
                if recorder.is_recording() {
                    let _ = recorder.finish();
                    eprintln!("\raudiobot: recording discarded\x1b[K");
                }
                if chat {
                    match session.clear_chat() {
                        Ok(()) => eprintln!("audiobot: chat context cleared"),
                        Err(err) => eprintln!("audiobot: failed to clear chat: {err:#}"),
                    }
                }
            }
            PttEvent::Press => {
                if recorder.is_recording() {
                    continue;
                }
                match recorder.begin() {
                    Ok(()) => status_progress("audiobot: recording…"),
                    Err(err) => {
                        eprintln!("\raudiobot: failed to start recording: {err:#}\x1b[K");
                    }
                }
            }
            PttEvent::Release => {
                if !recorder.is_recording() {
                    continue;
                }
                let elapsed_ms = recorder.elapsed_ms();
                eprintln!("\raudiobot: recorded {elapsed_ms} ms (+ pre-roll)\x1b[K");

                if elapsed_ms < MIN_RECORD_MS {
                    let _ = recorder.finish();
                    eprintln!("audiobot: too short; hold Space longer");
                    continue;
                }

                let waveform = match recorder.finish() {
                    Ok(w) => w,
                    Err(err) => {
                        eprintln!("audiobot: finish recording failed: {err:#}");
                        continue;
                    }
                };

                // Already 16 kHz from Recorder::finish.
                let started = Instant::now();
                let turn = CliTurn::new(chat, tts);
                match session.process_utterance(waveform, 16_000, &turn) {
                    Ok(result) => {
                        turn.finish_audio()?;
                        eprintln!("audiobot: turn done in {:.2?}", started.elapsed());
                        if result.transcript.is_empty() {
                            eprintln!("audiobot: (empty transcript)");
                        } else if !chat {
                            // Transcript callback is chat-oriented; ASR-only prints here.
                            println!("{}", result.transcript);
                            let _ = stdout().flush();
                        }
                    }
                    Err(err) => {
                        let _ = turn.finish_audio();
                        eprintln!("audiobot: turn failed: {err:#}");
                    }
                }
            }
        }
    }

    eprintln!("audiobot: bye");
    Ok(())
}

enum PlayMsg {
    Chunk { samples: Vec<f32>, sample_rate: u32 },
    Finish,
}

/// Streams assistant text to stdout and TTS PCM into a dedicated playback thread.
struct CliTurn {
    print_chat: bool,
    stream_audio: bool,
    reply_started: AtomicBool,
    status_open: AtomicBool,
    tx: Mutex<Option<Sender<PlayMsg>>>,
    worker: Mutex<Option<JoinHandle<Result<()>>>>,
}

impl CliTurn {
    fn new(print_chat: bool, stream_audio: bool) -> Self {
        Self {
            print_chat,
            stream_audio,
            reply_started: AtomicBool::new(false),
            status_open: AtomicBool::new(false),
            tx: Mutex::new(None),
            worker: Mutex::new(None),
        }
    }

    fn progress(&self, msg: &str) {
        status_progress(msg);
        self.status_open.store(true, Ordering::SeqCst);
    }

    fn finish_status(&self) {
        status_finish_line(&self.status_open);
    }

    fn ensure_player(&self) {
        let mut tx_guard = self.tx.lock().expect("tx lock");
        if tx_guard.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel::<PlayMsg>();
        let handle = std::thread::spawn(move || -> Result<()> {
            let mut player: Option<StreamingPlayer> = None;
            while let Ok(msg) = rx.recv() {
                match msg {
                    PlayMsg::Chunk {
                        samples,
                        sample_rate,
                    } => {
                        if player.is_none() {
                            player = Some(StreamingPlayer::start(sample_rate)?);
                        }
                        if let Some(p) = player.as_mut() {
                            p.push(&samples)?;
                        }
                    }
                    PlayMsg::Finish => break,
                }
            }
            if let Some(p) = player.take() {
                let started = Instant::now();
                p.finish()?;
                eprintln!("audiobot: playback drained in {:.2?}", started.elapsed());
            }
            Ok(())
        });
        *tx_guard = Some(tx);
        *self.worker.lock().expect("worker lock") = Some(handle);
    }

    fn finish_audio(&self) -> Result<()> {
        self.finish_status();
        if self.reply_started.load(Ordering::SeqCst) {
            println!();
            let _ = stdout().flush();
        }
        let tx = self.tx.lock().expect("tx lock").take();
        if let Some(tx) = tx {
            let _ = tx.send(PlayMsg::Finish);
        }
        let handle = self.worker.lock().expect("worker lock").take();
        if let Some(handle) = handle {
            match handle.join() {
                Ok(Ok(())) => Ok(()),
                Ok(Err(err)) => Err(err),
                Err(_) => bail!("playback thread panicked"),
            }
        } else {
            Ok(())
        }
    }
}

impl TurnCallback for CliTurn {
    fn on_status(&self, status: &str) {
        match status {
            "transcribing" => self.progress("audiobot: transcribing…"),
            "thinking" => self.progress("audiobot: thinking…"),
            "speaking" => {
                // Once assistant text is streaming on stdout, don't append status mid-line.
                if self.reply_started.load(Ordering::SeqCst) {
                    return;
                }
                self.progress("audiobot: speaking…");
            }
            other => {
                self.finish_status();
                eprintln!("audiobot: {other}");
            }
        }
    }

    fn on_transcript(&self, text: &str) {
        if self.print_chat {
            self.finish_status();
            println!("user: {text}");
            let _ = stdout().flush();
        }
    }

    fn on_assistant_text(&self, text: &str) {
        if !self.print_chat {
            return;
        }
        if !self.reply_started.swap(true, Ordering::SeqCst) {
            self.finish_status();
            print!("assistant: {text}");
        } else {
            print!(" {text}");
        }
        let _ = stdout().flush();
    }

    fn on_tts_pcm(&self, samples: &[f32], sample_rate: u32) {
        if !self.stream_audio || samples.is_empty() {
            return;
        }
        self.ensure_player();
        let tx = self.tx.lock().expect("tx lock");
        if let Some(tx) = tx.as_ref() {
            let _ = tx.send(PlayMsg::Chunk {
                samples: samples.to_vec(),
                sample_rate,
            });
        }
    }
}

fn startup_hint(chat: bool, tts: bool) -> &'static str {
    if chat && tts {
        "audiobot: hold Space to record; release to transcribe + chat + speak; r resets chat; q or Ctrl+C to quit\n\
         audiobot: tip: --no-tts to skip speech, or `asr` for transcript-only"
    } else if chat {
        "audiobot: hold Space to record; release to transcribe + chat; r resets chat; q or Ctrl+C to quit"
    } else {
        "audiobot: hold Space to record, release to transcribe; q or Ctrl+C to quit"
    }
}

// Silence unused import if someone removes LogStatus usage later.
#[allow(dead_code)]
fn _log_status() -> LogStatus {
    LogStatus
}

#[allow(dead_code)]
fn _unused_turn_result(_: TurnResult) {}
