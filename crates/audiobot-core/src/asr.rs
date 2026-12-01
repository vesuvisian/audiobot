//! Whisper transcription via fast-whisper-burn.

use anyhow::{Result, bail};
use burn::config::Config;
use burn::tensor::{Device, FloatDType};
use burn_store::{FloatCastAdapter, ModuleSnapshot};
use fast_whisper_burn::MixedPrecisionAdapter;
use fast_whisper_burn::model::{Whisper, WhisperConfig};
use fast_whisper_burn::token::Gpt2Tokenizer;
use fast_whisper_burn::transcribe::{SamplingStrategy, WhisperParams, transcribe_regions_batched};
use fast_whisper_burn::vad::{SileroVAD6Model, detect_speech_regions};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::audio::TARGET_SAMPLE_RATE;
use crate::device::backend_name;

pub struct AsrEngine {
    device: Device,
    bpe: Gpt2Tokenizer,
    whisper: Whisper,
    /// Absent on backends that lack Silero's fused LSTM (e.g. Burn Flex on Android).
    vad: Option<SileroVAD6Model>,
    language: String,
    use_f16: bool,
}

pub struct AsrConfig {
    pub model_dir: PathBuf,
    pub model: String,
    pub language: String,
    pub use_f16: bool,
}

impl AsrEngine {
    pub fn load(cfg: &AsrConfig, device: Device) -> Result<Self> {
        let stem = &cfg.model;
        let dir = &cfg.model_dir;

        let tokenizer_path = dir.join(format!("{stem}-tokenizer.json"));
        let config_path = dir.join(format!("{stem}.cfg"));
        let bpk_path = if cfg.use_f16 {
            let f16_path = dir.join(format!("{stem}-f16.bpk"));
            if f16_path.is_file() {
                f16_path
            } else {
                let f32_path = dir.join(format!("{stem}.bpk"));
                if f32_path.is_file() {
                    eprintln!(
                        "audiobot: {stem}-f16.bpk not found; falling back to {}",
                        f32_path.display()
                    );
                    f32_path
                } else {
                    bail!(
                        "missing model weights: tried {} and {}",
                        f16_path.display(),
                        f32_path.display()
                    );
                }
            }
        } else {
            let path = dir.join(format!("{stem}.bpk"));
            if !path.is_file() {
                bail!("missing model weights: {}", path.display());
            }
            path
        };

        ensure_file(&tokenizer_path)?;
        ensure_file(&config_path)?;

        eprintln!("audiobot: loading tokenizer {}", tokenizer_path.display());
        let bpe = Gpt2Tokenizer::new(tokenizer_path.to_str().unwrap())
            .map_err(|e| anyhow::anyhow!("load tokenizer: {e}"))?;

        eprintln!("audiobot: loading config {}", config_path.display());
        let whisper_config = WhisperConfig::load(config_path.to_str().unwrap())
            .map_err(|e| anyhow::anyhow!("load whisper config: {e}"))?;

        eprintln!("audiobot: loading weights {}", bpk_path.display());
        let load_started = Instant::now();
        let use_f16_file = bpk_path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.contains("-f16"));
        let use_f16 = cfg.use_f16 || use_f16_file;

        let mut store = burn_store::BurnpackStore::from_file(bpk_path.to_str().unwrap());
        let target_dtype = if use_f16 {
            burn::tensor::DType::F16
        } else {
            burn::tensor::DType::F32
        };
        // MixedPrecisionAdapter keeps conv/norm in F32. That is correct for Metal/CubeCL
        // mixed precision, but after chat locks the device float dtype to F16, F32 conv
        // weights vs F16 activations blow up. Force a uniform cast on that path.
        let device_is_f16 = matches!(device.settings().float_dtype, FloatDType::F16);
        if device_is_f16 {
            eprintln!("audiobot: casting all Whisper weights to f16 (device dtype locked)");
            store = store.with_from_adapter(FloatCastAdapter::to(burn::tensor::DType::F16));
        } else {
            store = store.with_from_adapter(MixedPrecisionAdapter(target_dtype));
        }
        let mut whisper = whisper_config.init(&device);
        whisper
            .load_from(&mut store)
            .map_err(|e| anyhow::anyhow!("load whisper burnpack: {e}"))?;
        eprintln!("audiobot: model ready in {:.2?}", load_started.elapsed());

        // Silero's fused LSTM custom op is not implemented on Burn Flex (Android path).
        let vad = if backend_name() == "flex" {
            eprintln!("audiobot: skipping Silero VAD on Flex; using full utterance");
            None
        } else {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                SileroVAD6Model::new(&device, use_f16)
            })) {
                Ok(Ok(model)) => Some(model),
                Ok(Err(err)) => {
                    eprintln!(
                        "audiobot: Silero VAD unavailable on {}; using full utterance ({err})",
                        backend_name()
                    );
                    None
                }
                Err(_) => {
                    eprintln!(
                        "audiobot: Silero VAD panicked on {}; using full utterance",
                        backend_name()
                    );
                    None
                }
            }
        };

        let engine = Self {
            device,
            bpe,
            whisper,
            vad,
            language: cfg.language.clone(),
            use_f16,
        };
        // First real forward pays for shader compile + CubeCL autotune.
        // Skip on Android to keep peak RSS lower when chat is also loaded.
        if !cfg!(target_os = "android") {
            engine.warmup()?;
        }
        Ok(engine)
    }

    /// Run a short synthetic clip through VAD + Whisper to warm GPU kernels.
    pub fn warmup(&self) -> Result<()> {
        eprintln!("audiobot: warming up {} ASR kernels…", backend_name());
        let started = Instant::now();
        let rate = TARGET_SAMPLE_RATE as usize;
        let mut waveform = vec![0.0f32; rate];
        for (i, sample) in waveform.iter_mut().enumerate() {
            let t = i as f32 / rate as f32;
            *sample = 0.02 * (2.0 * std::f32::consts::PI * 220.0 * t).sin();
        }
        let _ = self.transcribe_waveform(&waveform)?;
        eprintln!("audiobot: ASR warmup done in {:.2?}", started.elapsed());
        Ok(())
    }

    pub fn transcribe_waveform(&self, waveform: &[f32]) -> Result<String> {
        if waveform.is_empty() {
            return Ok(String::new());
        }

        const LEAD_PAD_MS: usize = 250;
        let lead_pad = TARGET_SAMPLE_RATE as usize * LEAD_PAD_MS / 1000;

        let region_waveforms: Vec<&[f32]> = match &self.vad {
            Some(vad) => match detect_speech_regions(
                vad,
                &self.device,
                waveform,
                None::<fn(usize, usize) -> bool>,
            ) {
                Ok(speech_regions) if !speech_regions.is_empty() => speech_regions
                    .iter()
                    .map(|r| {
                        let start = r.start_sample.saturating_sub(lead_pad);
                        &waveform[start..r.end_sample]
                    })
                    .collect(),
                Ok(_) => vec![waveform],
                Err(err) => {
                    eprintln!("audiobot: VAD failed ({err}); using full utterance");
                    vec![waveform]
                }
            },
            None => vec![waveform],
        };

        let params = WhisperParams {
            language: self.language.clone(),
            detect_language: self.language == "auto",
            strategy: SamplingStrategy::Greedy { best_of: -1 },
            use_f16_compute: self.use_f16,
            print_special: false,
            ..WhisperParams::default()
        };

        let results = transcribe_regions_batched(
            &self.whisper,
            &self.bpe,
            &region_waveforms,
            TARGET_SAMPLE_RATE as usize,
            &params,
            None,
            None::<fn(usize, usize) -> bool>,
        )
        .map_err(|e| anyhow::anyhow!("transcription failed: {e}"))?;

        let mut text = String::new();
        for result in results {
            for segment in result.segments {
                let cleaned = clean_segment_text(&segment.text);
                if cleaned.is_empty() {
                    continue;
                }
                if !text.is_empty() {
                    text.push(' ');
                }
                text.push_str(&cleaned);
            }
        }
        Ok(text.trim().to_string())
    }
}

fn ensure_file(path: &Path) -> Result<()> {
    if path.is_file() {
        Ok(())
    } else {
        bail!("missing required file: {}", path.display());
    }
}

fn clean_segment_text(text: &str) -> String {
    text.replace("[BLANK_AUDIO]", "")
        .replace("(speaking in foreign language)", "")
        .replace("[NON-ENGLISH SPEECH]", "")
        .replace("(mumbles)", "")
        .replace("(mumbling)", "")
        .trim()
        .to_string()
}
