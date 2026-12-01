//! Regenerate the vendored Kokoro Burn graph + runtime burnpack from ONNX.
//!
//! ```bash
//! cargo run -p audiobot-core --no-default-features --features tts-codegen --bin convert-kokoro
//! # or: ./scripts/convert-kokoro-onnx.sh
//! ```

use anyhow::{Context, Result, bail};
use std::fs;
use std::path::PathBuf;

fn main() {
    if let Err(err) = run() {
        eprintln!("convert-kokoro: {err:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut onnx: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--onnx" => {
                i += 1;
                onnx = Some(PathBuf::from(args.get(i).context("--onnx needs a path")?));
            }
            "--out-dir" => {
                i += 1;
                out_dir = Some(PathBuf::from(args.get(i).context("--out-dir needs a path")?));
            }
            "-h" | "--help" => {
                eprintln!(
                    "Usage: convert-kokoro [--onnx PATH] [--out-dir PATH]\n\
                     Defaults: models/tts/kokoro-v1.0.onnx → temp dir, then installs into the crate."
                );
                return Ok(());
            }
            other => bail!("unknown argument: {other}"),
        }
        i += 1;
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.join("../..");
    let onnx = onnx.unwrap_or_else(|| workspace_root.join("models/tts/kokoro-v1.0.onnx"));
    if !onnx.is_file() {
        bail!(
            "ONNX not found at {}\nDownload:\n  mkdir -p models/tts && cd models/tts && \\\n  curl -L -O https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
            onnx.display()
        );
    }

    let staging = out_dir.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("audiobot-kokoro-{}", std::process::id()))
    });
    fs::create_dir_all(&staging).with_context(|| format!("create {}", staging.display()))?;

    eprintln!("convert-kokoro: {} → {}", onnx.display(), staging.display());
    burn_onnx::ModelGen::new()
        .input(onnx.to_str().context("onnx path utf-8")?)
        .out_dir(staging.to_str().context("out_dir utf-8")?)
        .run_from_cli();

    let generated_rs = staging.join("kokoro-v1.0.rs");
    let generated_bpk = staging.join("kokoro-v1.0.bpk");
    if !generated_rs.is_file() {
        bail!("expected generated file missing: {}", generated_rs.display());
    }
    if !generated_bpk.is_file() {
        bail!("expected burnpack missing: {}", generated_bpk.display());
    }

    let dest_rs = manifest_dir.join("src/tts_model/kokoro_v1_0.rs");
    let dest_bpk = workspace_root.join("models/tts/kokoro-v1.0.bpk");
    fs::create_dir_all(dest_bpk.parent().unwrap())?;

    let mut rs = fs::read_to_string(&generated_rs)?;
    if let Some(rest) = rs.strip_prefix("// Generated from ONNX") {
        let after_newline = rest.find('\n').map(|i| &rest[i + 1..]).unwrap_or("");
        rs = format!(
            "// Generated from Kokoro v1.0 ONNX by burn-onnx (see scripts/convert-kokoro-onnx.sh).\n\
             // Do not edit by hand — regenerate when the ONNX or burn-onnx pin changes.\n\
             {after_newline}"
        );
    }
    fs::write(&dest_rs, rs).with_context(|| format!("write {}", dest_rs.display()))?;
    fs::copy(&generated_bpk, &dest_bpk).with_context(|| {
        format!(
            "copy {} → {}",
            generated_bpk.display(),
            dest_bpk.display()
        )
    })?;

    eprintln!("convert-kokoro: wrote {}", dest_rs.display());
    eprintln!("convert-kokoro: wrote {}", dest_bpk.display());
    eprintln!(
        "convert-kokoro: done (runtime still needs voices-v1.0.bin + vocab.json under models/tts/)"
    );
    Ok(())
}
