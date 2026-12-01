//! Shared PCM helpers (resample to Whisper 16 kHz, RMS).

use anyhow::{Context, Result};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Convert mono PCM at `input_rate` to 16 kHz mono for Whisper.
pub fn to_whisper_waveform(mono: &[f32], input_rate: u32) -> Result<Vec<f32>> {
    if mono.is_empty() {
        return Ok(Vec::new());
    }
    if input_rate == TARGET_SAMPLE_RATE {
        return Ok(mono.to_vec());
    }
    resample_to_16k(mono, input_rate)
}

fn resample_to_16k(mono: &[f32], input_rate: u32) -> Result<Vec<f32>> {
    let params = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    };
    let mut resampler = SincFixedIn::<f32>::new(
        TARGET_SAMPLE_RATE as f64 / input_rate as f64,
        2.0,
        params,
        mono.len().max(1),
        1,
    )
    .context("failed to create resampler")?;

    let waves_in = vec![mono.to_vec()];
    let waves_out = resampler
        .process(&waves_in, None)
        .context("resample failed")?;
    Ok(waves_out.into_iter().next().unwrap_or_default())
}

pub fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}
