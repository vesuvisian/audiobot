//! Vendored Kokoro model graph (from burn-onnx).
//!
//! Weights are **not** embedded: load `kokoro-v1.0.bpk` at runtime via
//! [`Model::from_file`]. Regenerate the graph with
//! `scripts/convert-kokoro-onnx.sh` when the ONNX or burn-onnx pin changes.

#![allow(unused_variables, dead_code, clippy::all)]

#[allow(clippy::all)]
mod kokoro_v1_0;

pub use kokoro_v1_0::Model;
