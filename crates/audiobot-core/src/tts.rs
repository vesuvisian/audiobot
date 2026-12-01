//! Kokoro neural TTS (Burn Flex + loqui-g2p). Synthesis only — hosts play PCM.

use anyhow::{Context, Result, bail};
use burn::tensor::{Device, Int, Tensor};
use loqui_g2p::{Dialect, G2p, OovFallback};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::tts_model::Model;

pub const SAMPLE_RATE: u32 = 24_000;
const STYLE_DIM: usize = 256;
const MAX_PHONEME_TOKENS: usize = 510;

pub struct TtsConfig {
    pub model_dir: PathBuf,
    pub voice: String,
    pub speed: f32,
}

impl Default for TtsConfig {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::from("models/tts"),
            voice: "af_heart".to_string(),
            speed: 1.0,
        }
    }
}

pub struct TtsEngine {
    model: Model,
    device: Device,
    g2p: G2p,
    vocab: HashMap<char, i64>,
    /// Row-major style bank `[rows][STYLE_DIM]` for the selected voice.
    styles: Vec<f32>,
    style_rows: usize,
    speed: f32,
}

pub struct TtsAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl TtsEngine {
    pub fn load(cfg: &TtsConfig) -> Result<Self> {
        let model_dir = &cfg.model_dir;
        let vocab_path = model_dir.join("vocab.json");
        let voices_path = model_dir.join("voices-v1.0.bin");
        let bpk_path = resolve_bpk(model_dir)?;

        let vocab = load_vocab(&vocab_path)
            .with_context(|| format!("load vocab from {}", vocab_path.display()))?;
        let (styles, style_rows) =
            load_voice_bank(&voices_path, &cfg.voice).with_context(|| {
                format!("load voice {:?} from {}", cfg.voice, voices_path.display())
            })?;

        // Kokoro's ONNX graph uses scale-driven Resize that CubeCL GPU backends may
        // not support yet; Flex (CPU) is the working path (same as burn-onnx checks).
        let device = Device::flex();
        eprintln!(
            "audiobot: loading Kokoro TTS from {} (voice {}, Flex)…",
            bpk_path.display(),
            cfg.voice
        );
        let started = Instant::now();
        let model = Model::from_file(bpk_path.to_str().context("bpk path utf-8")?, &device);
        let g2p = G2p::new(Dialect::American, OovFallback::Neural)
            .context("load loqui-g2p (lexicon + neural OOV)")?;
        eprintln!("audiobot: TTS ready in {:.2?}", started.elapsed());

        Ok(Self {
            model,
            device,
            g2p,
            vocab,
            styles,
            style_rows,
            speed: cfg.speed,
        })
    }

    /// Phonemize and synthesize `text` to mono PCM (does not play audio).
    pub fn synthesize(&self, text: &str) -> Result<TtsAudio> {
        let text = text.trim();
        if text.is_empty() {
            return Ok(TtsAudio {
                samples: Vec::new(),
                sample_rate: SAMPLE_RATE,
            });
        }

        let phonemes = phonemize(&self.g2p, text)?;
        let tokens = tokenize(&phonemes, &self.vocab);
        if tokens.len() <= 2 {
            bail!("no speakable tokens after phonemize/tokenize for {text:?}");
        }

        let n_phonemes = tokens.len() - 2;
        let style_row = n_phonemes
            .min(MAX_PHONEME_TOKENS)
            .min(self.style_rows.saturating_sub(1));
        let style_off = style_row * STYLE_DIM;
        let style_slice = &self.styles[style_off..style_off + STYLE_DIM];

        let seq_len = tokens.len();
        let token_i32: Vec<i32> = tokens.iter().map(|t| *t as i32).collect();
        let tokens_t =
            Tensor::<1, Int>::from_ints(token_i32.as_slice(), &self.device).reshape([1, seq_len]);
        let style_t = Tensor::<1>::from_floats(style_slice, &self.device).reshape([1, STYLE_DIM]);
        let speed_t = Tensor::<1>::from_floats([self.speed].as_slice(), &self.device);

        let audio: Tensor<1> = self.model.forward(tokens_t, style_t, speed_t);
        let mut samples: Vec<f32> = audio
            .to_data()
            .try_to_vec()
            .context("TTS audio tensor to Vec<f32>")?;

        normalize_inplace(&mut samples);
        Ok(TtsAudio {
            samples,
            sample_rate: SAMPLE_RATE,
        })
    }
}

fn resolve_bpk(model_dir: &Path) -> Result<PathBuf> {
    let runtime = model_dir.join("kokoro-v1.0.bpk");
    if runtime.is_file() {
        return Ok(runtime);
    }
    bail!(
        "Kokoro weights not found at {}. Place a pre-converted kokoro-v1.0.bpk there \
         (or run scripts/convert-kokoro-onnx.sh once to produce it from the ONNX).",
        runtime.display()
    );
}

fn phonemize(g2p: &G2p, text: &str) -> Result<String> {
    Ok(g2p.phonemize(text).trim().to_string())
}

fn tokenize(phonemes: &str, vocab: &HashMap<char, i64>) -> Vec<i64> {
    let mut ids = Vec::with_capacity(phonemes.chars().count() + 2);
    ids.push(0); // BOS
    for ch in phonemes.chars() {
        if let Some(&id) = vocab.get(&ch) {
            ids.push(id);
            if ids.len() >= MAX_PHONEME_TOKENS + 1 {
                break;
            }
        }
    }
    ids.push(0); // EOS
    ids
}

fn load_vocab(path: &Path) -> Result<HashMap<char, i64>> {
    let raw = std::fs::read_to_string(path)?;
    let value: serde_json::Value = serde_json::from_str(&raw)?;
    let obj = if let Some(map) = value.as_object() {
        if let Some(inner) = map.get("vocab").and_then(|v| v.as_object()) {
            inner
        } else {
            map
        }
    } else {
        bail!("vocab.json must be a JSON object");
    };

    let mut vocab = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        let mut chars = k.chars();
        let Some(ch) = chars.next() else { continue };
        if chars.next().is_some() {
            continue;
        }
        let id = v
            .as_i64()
            .with_context(|| format!("vocab id for {k:?} must be integer"))?;
        vocab.insert(ch, id);
    }
    if vocab.is_empty() {
        bail!("vocab.json contained no single-character entries");
    }
    Ok(vocab)
}

fn load_voice_bank(voices_path: &Path, voice: &str) -> Result<(Vec<f32>, usize)> {
    let file = std::fs::File::open(voices_path)
        .with_context(|| format!("open {}", voices_path.display()))?;
    let mut archive = zip::ZipArchive::new(file).context("parse voices-v1.0.bin as zip")?;
    let member = format!("{voice}.npy");
    let mut entry = archive
        .by_name(&member)
        .with_context(|| format!("voice {voice:?} not in voices archive (expected {member})"))?;
    let mut raw = Vec::with_capacity(entry.size() as usize);
    entry.read_to_end(&mut raw)?;
    parse_npy_f32(&raw)
}

/// Minimal `.npy` reader for little-endian float32 C-order arrays.
fn parse_npy_f32(raw: &[u8]) -> Result<(Vec<f32>, usize)> {
    if raw.len() < 10 || &raw[..6] != b"\x93NUMPY" {
        bail!("not a NumPy .npy file");
    }
    let major = raw[6];
    let (header_len, header_off) = match major {
        1 => {
            let len = u16::from_le_bytes([raw[8], raw[9]]) as usize;
            (len, 10usize)
        }
        2 | 3 => {
            if raw.len() < 12 {
                bail!("truncated npy v2 header");
            }
            let len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
            (len, 12usize)
        }
        v => bail!("unsupported npy version {v}"),
    };
    let header_end = header_off + header_len;
    if raw.len() < header_end {
        bail!("truncated npy header");
    }
    let header = std::str::from_utf8(&raw[header_off..header_end]).context("npy header utf-8")?;
    if !header.contains("<f4") && !header.contains("|f4") {
        bail!("expected little-endian float32 npy, header={header}");
    }
    if header.contains("fortran_order': True") {
        bail!("fortran-order npy not supported");
    }

    let shape = parse_npy_shape(header)?;
    let nelems: usize = shape.iter().product();
    let data = &raw[header_end..];
    if data.len() < nelems * 4 {
        bail!(
            "npy data too short: need {} bytes, have {}",
            nelems * 4,
            data.len()
        );
    }

    let mut floats = Vec::with_capacity(nelems);
    for chunk in data[..nelems * 4].chunks_exact(4) {
        floats.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    let rows = match shape.as_slice() {
        [rows, 1, STYLE_DIM] | [rows, STYLE_DIM] => *rows,
        [STYLE_DIM] => 1,
        other => bail!("unexpected voice shape {other:?}, want [rows,1,256]"),
    };
    if floats.len() != rows * STYLE_DIM {
        bail!(
            "voice float count {} != rows ({rows}) * {STYLE_DIM}",
            floats.len()
        );
    }
    Ok((floats, rows))
}

fn parse_npy_shape(header: &str) -> Result<Vec<usize>> {
    let start = header
        .find("shape': (")
        .or_else(|| header.find("shape\": ("))
        .map(|i| i + "shape': (".len())
        .context("npy header missing shape")?;
    let rest = &header[start..];
    let end = rest.find(')').context("npy shape not closed")?;
    let inner = rest[..end].trim();
    if inner.is_empty() {
        return Ok(vec![]);
    }
    inner
        .split(',')
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .map(|p| {
            p.parse::<usize>()
                .with_context(|| format!("bad shape dim {p:?}"))
        })
        .collect()
}

fn normalize_inplace(samples: &mut [f32]) {
    let peak = samples
        .iter()
        .map(|s| s.abs())
        .fold(0.0f32, f32::max)
        .max(1e-6);
    let gain = 0.85 / peak;
    if gain < 1.0 {
        for s in samples.iter_mut() {
            *s *= gain;
        }
    }
    for s in samples.iter_mut() {
        *s = s.clamp(-1.0, 1.0);
    }
}
