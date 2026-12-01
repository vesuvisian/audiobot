//! Load `models/chat/model.safetensors` and write compact `model.bpk` (f16).
//!
//!   cargo run -p audiobot-core --release --bin convert_chat_bpk -- models/chat

use anyhow::{Result, bail};
use audiobot_core::chat::{ChatConfig, ChatEngine};
use audiobot_core::select_device;
use std::env;
use std::path::PathBuf;

fn main() -> Result<()> {
    let dir = PathBuf::from(
        env::args()
            .nth(1)
            .unwrap_or_else(|| "models/chat".to_string()),
    );
    if !dir.join("model.safetensors").is_file() {
        bail!("missing {}/model.safetensors", dir.display());
    }

    // Prefer f16 pack for Android-sized devices.
    unsafe {
        std::env::set_var("AUDIOBOT_CHAT_F16", "1");
    }

    eprintln!("audiobot: loading chat from {} …", dir.display());
    let mut engine = ChatEngine::load(
        &ChatConfig {
            model_dir: dir.clone(),
            max_seq_len: 512,
            ..ChatConfig::default()
        },
        select_device(),
    )?;

    let out = dir.join("model.bpk");
    eprintln!("audiobot: writing {} …", out.display());
    engine.export_burnpack_f16(&out)?;
    eprintln!("audiobot: wrote {}", out.display());
    Ok(())
}
