//! Smoke-test Burn device selection (Metal / wgpu / CPU).
//!
//! Mac (Metal):
//!   cargo run -p audiobot-core --bin device_smoke --release
//!
//! wgpu + CPU (Android-like feature set on desktop):
//!   cargo run -p audiobot-core --no-default-features --features "wgpu,cpu" --bin device_smoke

use audiobot_core::{backend_name, select_device};
use burn::tensor::{Tensor, TensorData};

fn main() {
    eprintln!("audiobot device_smoke: feature backend hint = {}", backend_name());
    let device = select_device();
    let t = Tensor::<1>::from_data(TensorData::new(vec![1.0f32, 2.0, 3.0], [3]), &device);
    let data = t.into_data();
    let vals: Vec<f32> = data.try_to_vec().expect("f32 tensor");
    eprintln!("audiobot device_smoke: probe ok, values={vals:?}");
    println!("ok {}", backend_name());
}
