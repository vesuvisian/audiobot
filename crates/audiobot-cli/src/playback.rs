//! Play mono f32 PCM on the default cpal output device (Mac CLI host).

use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Blocking play of a complete buffer (used when the full PCM is already known).
#[allow(dead_code)]
pub fn play_samples(samples: &[f32], sample_rate: u32) -> Result<()> {
    if samples.is_empty() {
        return Ok(());
    }
    let mut player = StreamingPlayer::start(sample_rate)?;
    player.push(samples)?;
    player.finish()
}

/// Queue-backed output stream: hosts can push TTS chunks while generation continues.
pub struct StreamingPlayer {
    shared: Arc<SharedPlayback>,
    /// Device rate for resampling on push.
    out_rate: u32,
    in_rate: u32,
    /// Keep the stream alive until finish/drop.
    _stream: cpal::Stream,
}

struct SharedPlayback {
    queue: Mutex<PlaybackQueue>,
    wake: Condvar,
}

struct PlaybackQueue {
    data: VecDeque<f32>,
    channels: usize,
    finished: bool,
}

impl StreamingPlayer {
    pub fn start(sample_rate: u32) -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .context("no default audio output device")?;
        let supported = device
            .default_output_config()
            .context("default output config")?;

        let out_rate = supported.sample_rate().0;
        let channels = supported.channels() as usize;
        let sample_format = supported.sample_format();
        let config: StreamConfig = supported.into();

        let shared = Arc::new(SharedPlayback {
            queue: Mutex::new(PlaybackQueue {
                data: VecDeque::new(),
                channels: channels.max(1),
                finished: false,
            }),
            wake: Condvar::new(),
        });

        let err_fn = |err| eprintln!("audiobot: output stream error: {err}");
        let stream = match sample_format {
            SampleFormat::F32 => {
                let shared = Arc::clone(&shared);
                device.build_output_stream(
                    &config,
                    move |buf: &mut [f32], _| fill_streaming(buf, &shared),
                    err_fn,
                    None,
                )?
            }
            SampleFormat::I16 => {
                let shared = Arc::clone(&shared);
                device.build_output_stream(
                    &config,
                    move |buf: &mut [i16], _| {
                        let mut tmp = vec![0.0f32; buf.len()];
                        fill_streaming(&mut tmp, &shared);
                        for (dst, src) in buf.iter_mut().zip(tmp.iter()) {
                            *dst = (src.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
                        }
                    },
                    err_fn,
                    None,
                )?
            }
            other => bail!("unsupported output sample format {other:?}"),
        };

        stream.play().context("start output stream")?;
        Ok(Self {
            shared,
            out_rate,
            in_rate: sample_rate,
            _stream: stream,
        })
    }

    pub fn push(&mut self, samples: &[f32]) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        let resampled = if self.out_rate == self.in_rate {
            samples.to_vec()
        } else {
            resample_linear(samples, self.in_rate, self.out_rate)
        };
        let mut q = self.shared.queue.lock().expect("playback queue lock");
        q.data.extend(resampled);
        self.shared.wake.notify_all();
        Ok(())
    }

    /// Mark end of input and block until the queued audio has drained.
    pub fn finish(self) -> Result<()> {
        {
            let mut q = self.shared.queue.lock().expect("playback queue lock");
            q.finished = true;
            self.shared.wake.notify_all();
        }
        loop {
            let q = self.shared.queue.lock().expect("playback queue lock");
            if q.data.is_empty() && q.finished {
                break;
            }
            let (_guard, _) = self
                .shared
                .wake
                .wait_timeout(q, Duration::from_millis(50))
                .expect("playback wait");
        }
        // Small tail so the device flushes the last callback.
        std::thread::sleep(Duration::from_millis(50));
        Ok(())
    }
}

fn fill_streaming(buf: &mut [f32], shared: &Arc<SharedPlayback>) {
    let mut q = shared.queue.lock().expect("playback queue lock");
    let channels = q.channels;
    let frames = buf.len() / channels;

    for frame in 0..frames {
        let sample = q.data.pop_front().unwrap_or(0.0);
        for ch in 0..channels {
            buf[frame * channels + ch] = sample;
        }
    }

    if q.data.is_empty() && q.finished {
        shared.wake.notify_all();
    }
}

fn resample_linear(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if input.is_empty() || from == to {
        return input.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let out_len = ((input.len() as f64) * ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = i as f64 / ratio;
        let i0 = src.floor() as usize;
        let i1 = (i0 + 1).min(input.len() - 1);
        let t = (src - i0 as f64) as f32;
        out.push(input[i0] * (1.0 - t) + input[i1] * t);
    }
    out
}
