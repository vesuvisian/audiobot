//! Always-on microphone capture with a rolling pre-roll so Space press does
//! not lose the first syllables to stream-start latency.

use anyhow::{Context, Result, bail};
use audiobot_core::to_whisper_waveform;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Sample, SampleFormat, StreamConfig};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const MAX_RECORD_SECS: u64 = 60;
pub const MIN_RECORD_MS: u64 = 200;
/// Audio kept before Space press (covers press→speak overlap).
pub const PRE_ROLL_MS: u64 = 500;

struct CaptureState {
    /// Rolling mono history at the device sample rate (not yet 16 kHz).
    preroll: VecDeque<f32>,
    preroll_cap: usize,
    recording: bool,
    utterance: Vec<f32>,
    max_utterance: usize,
    record_started: Option<Instant>,
}

pub struct Recorder {
    state: Arc<Mutex<CaptureState>>,
    /// Must stay alive for the process lifetime.
    _stream: cpal::Stream,
    input_rate: u32,
}

impl Recorder {
    /// Open the default (or filtered) input device and start capturing immediately.
    pub fn open(device_filter: Option<String>) -> Result<Self> {
        let host = cpal::default_host();
        let device = select_input_device(&host, device_filter.as_deref())?;
        let config = device
            .default_input_config()
            .context("failed to get default input config")?;

        let input_rate = config.sample_rate().0;
        let channels = config.channels() as usize;
        let sample_format = config.sample_format();
        let stream_config: StreamConfig = config.into();

        let preroll_cap = ((input_rate as u64 * PRE_ROLL_MS) / 1000).max(1) as usize;
        let max_utterance = (input_rate as u64 * MAX_RECORD_SECS).max(1) as usize + preroll_cap;

        let state = Arc::new(Mutex::new(CaptureState {
            preroll: VecDeque::with_capacity(preroll_cap + 64),
            preroll_cap,
            recording: false,
            utterance: Vec::new(),
            max_utterance,
            record_started: None,
        }));
        let state_cb = Arc::clone(&state);

        let err_fn = |err| eprintln!("audiobot: audio stream error: {err}");

        let stream = match sample_format {
            SampleFormat::F32 => {
                build_stream::<f32>(&device, &stream_config, state_cb, channels, err_fn)?
            }
            SampleFormat::I16 => {
                build_stream::<i16>(&device, &stream_config, state_cb, channels, err_fn)?
            }
            SampleFormat::U16 => {
                build_stream::<u16>(&device, &stream_config, state_cb, channels, err_fn)?
            }
            SampleFormat::U8 => {
                build_stream::<u8>(&device, &stream_config, state_cb, channels, err_fn)?
            }
            other => bail!("unsupported input sample format: {other:?}"),
        };

        stream.play().context("failed to start audio stream")?;
        eprintln!(
            "audiobot: mic live @ {} Hz ({} ch), {} ms pre-roll",
            input_rate, channels, PRE_ROLL_MS
        );

        Ok(Self {
            state,
            _stream: stream,
            input_rate,
        })
    }

    pub fn is_recording(&self) -> bool {
        self.state.lock().map(|s| s.recording).unwrap_or(false)
    }

    /// Begin an utterance: seed with pre-roll, then keep appending until [`finish`].
    pub fn begin(&self) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("audio lock poisoned"))?;
        if state.recording {
            return Ok(());
        }
        let preroll: Vec<f32> = state.preroll.iter().copied().collect();
        state.utterance.clear();
        state.utterance.extend_from_slice(&preroll);
        state.recording = true;
        state.record_started = Some(Instant::now());
        Ok(())
    }

    pub fn elapsed_ms(&self) -> u64 {
        self.state
            .lock()
            .ok()
            .and_then(|s| s.record_started.map(|t| t.elapsed().as_millis() as u64))
            .unwrap_or(0)
    }

    /// End the utterance and return 16 kHz mono PCM for Whisper.
    pub fn finish(&self) -> Result<Vec<f32>> {
        let (mono, rate) = {
            let mut state = self
                .state
                .lock()
                .map_err(|_| anyhow::anyhow!("audio lock poisoned"))?;
            state.recording = false;
            state.record_started = None;
            let samples = std::mem::take(&mut state.utterance);
            (samples, self.input_rate)
        };
        to_whisper_waveform(&mono, rate)
    }
}

fn select_input_device(host: &cpal::Host, filter: Option<&str>) -> Result<cpal::Device> {
    if let Some(needle) = filter {
        let needle_l = needle.to_lowercase();
        for device in host.input_devices().context("listing input devices")? {
            let name = device.name().unwrap_or_default();
            if name.to_lowercase().contains(&needle_l) {
                return Ok(device);
            }
        }
        bail!("no input device matching `{needle}`");
    }
    host.default_input_device()
        .context("no default input device (check microphone permissions)")
}

fn build_stream<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    state: Arc<Mutex<CaptureState>>,
    channels: usize,
    err_fn: impl FnMut(cpal::StreamError) + Send + 'static,
) -> Result<cpal::Stream>
where
    T: Sample + cpal::SizedSample + Send + 'static,
    f32: cpal::FromSample<T>,
{
    let channels = channels.max(1);
    let stream = device.build_input_stream(
        config,
        move |data: &[T], _| {
            let mut state = match state.lock() {
                Ok(s) => s,
                Err(_) => return,
            };

            // Downmix to mono frame-by-frame.
            let frames = data.len() / channels;
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for ch in 0..channels {
                    sum += f32::from_sample(data[frame * channels + ch]);
                }
                let mono = sum / channels as f32;

                if state.preroll.len() >= state.preroll_cap {
                    state.preroll.pop_front();
                }
                state.preroll.push_back(mono);

                if state.recording && state.utterance.len() < state.max_utterance {
                    state.utterance.push(mono);
                }
            }
        },
        err_fn,
        None,
    )?;
    Ok(stream)
}

