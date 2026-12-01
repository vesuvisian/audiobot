//! Platform Burn device selection (Metal on Mac, wgpu/CPU on Android).

use burn::tensor::Device;

/// Pick the best available Burn device for this build.
///
/// Preference order:
/// 1. Metal (`metal` feature) — macOS host default
/// 2. wgpu (`wgpu` feature) — Android / cross-GPU, with CPU fallback on probe failure
/// 3. CubeCL CPU (`cpu` feature)
/// 4. Flex — last-resort pure-Rust CPU (always compiled via Burn `flex`)
pub fn select_device() -> Device {
    #[cfg(feature = "metal")]
    {
        eprintln!("audiobot: device = Metal");
        return Device::metal();
    }

    #[cfg(not(feature = "metal"))]
    {
        // Adreno/wgpu has produced NaN Whisper logits and F16 autotune failures on
        // real devices; prefer Flex until the Vulkan path is reliable on Android.
        #[cfg(target_os = "android")]
        {
            eprintln!("audiobot: device = Flex (Android)");
            return Device::flex();
        }

        #[cfg(not(target_os = "android"))]
        {
            #[cfg(feature = "wgpu")]
            {
                use burn::tensor::{DeviceKind, Tensor, TensorData};
                let device = Device::wgpu(DeviceKind::DefaultDevice);
                let probe = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let t = Tensor::<1>::from_data(TensorData::new(vec![0.0f32], [1]), &device);
                    let _ = t.into_data();
                }));
                if probe.is_ok() {
                    eprintln!("audiobot: device = wgpu");
                    return device;
                }
                eprintln!("audiobot: wgpu probe failed; falling back");
            }

            #[cfg(feature = "cpu")]
            {
                eprintln!("audiobot: device = CPU");
                return Device::cpu();
            }

            #[cfg(not(feature = "cpu"))]
            {
                eprintln!("audiobot: device = Flex (CPU)");
                Device::flex()
            }
        }
    }
}

/// Human-readable backend name for status / logs.
pub fn backend_name() -> &'static str {
    if cfg!(feature = "metal") {
        "metal"
    } else if cfg!(target_os = "android") {
        "flex"
    } else if cfg!(feature = "wgpu") {
        "wgpu"
    } else if cfg!(feature = "cpu") {
        "cpu"
    } else {
        "flex"
    }
}
