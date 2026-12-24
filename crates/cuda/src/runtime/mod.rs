// SPDX-License-Identifier: Apache-2.0
//! THE CUDA RUNTIME — the counterpart of metal's `interpreter/metal/` worker and pool.
//!
//! It opens the GPU ([`CudaDevice`]), holds device memory ([`DeviceBuffer`]), and plays a
//! compile-time tape ([`CudaWorker`]): one arena allocated once per worker, one stream, and per
//! forward the input copy, every step's launch in tape order, the result copy and one wait. It
//! makes no decision: the steps, the arena's size and every offset are constants of the tape.
//!
//! It runs on NVIDIA's `cuda-core` (the driver API, `libcuda` loaded at run time), beside the
//! kernels' launchers, which keep `cudart_static`: one context (device 0's primary context, which
//! cudart uses too), one stream (the worker's, passed to each launcher as its `cudaStream_t`, so
//! every launch captures into the same graph) and one arena (device pointers pass unchanged).
//!
//! Only under `nvcc`: without the kernels nothing here could run.

mod buffer;
mod device;
mod executor;
mod loader;
mod worker;

use std::fmt;

use cuda_core::DriverError;

pub use buffer::DeviceBuffer;
pub use device::{Bound, CudaDevice, DeviceError};
pub use executor::{DeviceSegment, Entry, Executor, Operands, UploadError};
pub use loader::load_weights;
pub use worker::{
    CudaWorker, ForwardError, GdnPoolConfig, GdnSequence, Input, KvHalf, KvPoolConfig, KvSequence,
    WorkerError,
};

/// A failed CUDA driver call: which one, its `CUresult`, and `cuGetErrorString`'s text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaError {
    pub call: &'static str,
    pub code: u32,
    pub message: String,
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} failed: CUDA error {} ({})",
            self.call, self.code, self.message
        )
    }
}

impl std::error::Error for CudaError {}

/// The call's result, its error named by the call and described by the driver (or, when
/// `libcuda` did not load, by cuda-core's loader).
pub(crate) fn check<T>(result: Result<T, DriverError>, call: &'static str) -> Result<T, CudaError> {
    result.map_err(|e| CudaError {
        call,
        code: e.0,
        message: e
            .error_string()
            .map_or_else(|_| e.to_string(), |s| s.to_string_lossy().into_owned()),
    })
}
