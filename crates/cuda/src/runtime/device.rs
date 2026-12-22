// SPDX-License-Identifier: Apache-2.0
//! The GPU: device 0, with every kernel's one-time setup done.

use std::cell::Cell;
use std::ffi::c_void;
use std::fmt;
use std::sync::Arc;

use cuda_core::{CudaContext, IntoResult, sys};

use super::{CudaError, check};
use crate::kernels::{self, KernelError};

/// Why the GPU could not be opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceError {
    /// A driver call failed: no `libcuda` to load, the toolkit's stub `libcuda`
    /// (`CUDA_ERROR_STUB_LIBRARY`, 34), or no device it can use.
    Cuda(CudaError),
    /// The driver reports zero devices.
    NoDevice,
    /// A kernel's one-time setup failed. On a device other than an H100 this is the first
    /// kernel's: its `sm_90a` image does not load there (cudart's `cudaErrorNoKernelImageForDevice`).
    Prepare {
        kernel: &'static str,
        error: KernelError,
    },
}

impl fmt::Display for DeviceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cuda(e) => write!(f, "cannot open the CUDA device: {e}"),
            Self::NoDevice => write!(f, "cannot open the CUDA device: the driver sees no GPU"),
            Self::Prepare { kernel, error } => {
                write!(f, "the {kernel} kernel's one-time setup failed: {error}")
            }
        }
    }
}

impl std::error::Error for DeviceError {}

/// Device 0, opened: its primary context retained, the one context cudart's launchers use too.
/// Only device 0 is used, which is cudart's default on every host thread.
///
/// It owns the only function that allocates device memory, and counts the allocations that
/// succeed: the observable fact a "no allocation per forward" check reads.
pub struct CudaDevice {
    context: Arc<CudaContext>,
    allocations: Cell<u64>,
}

impl CudaDevice {
    /// Open device 0: refuse no GPU, retain its primary context and make it current, then run
    /// every kernel's one-time setup ([`kernels::prepare_all`]), which is where a device the
    /// kernels were not built for fails.
    pub fn open() -> Result<Self, DeviceError> {
        let count =
            check(CudaContext::device_count(), "cuDeviceGetCount").map_err(DeviceError::Cuda)?;
        if count == 0 {
            return Err(DeviceError::NoDevice);
        }
        let context =
            check(CudaContext::new(0), "cuDevicePrimaryCtxRetain").map_err(DeviceError::Cuda)?;
        kernels::prepare_all().map_err(|(kernel, error)| DeviceError::Prepare { kernel, error })?;
        Ok(Self {
            context,
            allocations: Cell::new(0),
        })
    }

    /// The primary context, which a worker's stream and every buffer hold.
    pub(crate) fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    /// How many device allocations this device has made.
    pub fn allocations(&self) -> u64 {
        self.allocations.get()
    }

    /// `cuMemGetInfo`: the device's `(free, total)` bytes.
    pub fn mem_info(&self) -> Result<(usize, usize), CudaError> {
        bind(&self.context)?;
        let (mut free, mut total) = (0, 0);
        // SAFETY: both out-pointers are valid for one usize; the context is current.
        check(
            unsafe { sys::cuMemGetInfo_v2(&mut free, &mut total) }.result(),
            "cuMemGetInfo",
        )?;
        Ok((free, total))
    }

    /// `bytes` of uninitialized device memory, counted. The one function that calls `cuMemAlloc`.
    pub(crate) fn malloc(&self, bytes: usize) -> Result<*mut c_void, CudaError> {
        bind(&self.context)?;
        // SAFETY: the context is current.
        let ptr = check(
            unsafe { cuda_core::memory::malloc_sync(bytes) },
            "cuMemAlloc",
        )?;
        self.allocations.set(self.allocations.get() + 1);
        Ok(ptr as *mut c_void)
    }
}

/// Make `context` current on this thread, as every driver call needs: cudart made device 0's
/// primary context current on any thread by itself, the driver API does not, and a worker may be
/// driven from a thread other than the one that opened the device.
pub(crate) fn bind(context: &CudaContext) -> Result<(), CudaError> {
    check(context.bind_to_thread(), "cuCtxSetCurrent")
}
