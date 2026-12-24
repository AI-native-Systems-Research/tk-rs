// SPDX-License-Identifier: Apache-2.0
//! One device allocation: a weight, or a worker's arena.

use std::ffi::c_void;
use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream};

use super::device::{Bound, CudaDevice};
use super::{CudaError, check};

/// One `cuMemAlloc` allocation, freed on drop; or [`DeviceBuffer::empty`], which holds nothing.
///
/// Copies through [`DeviceBuffer::upload`] and [`DeviceBuffer::download`] run on the legacy
/// default stream and wait for it, so they are synchronous. A worker's stream is non-blocking and
/// never waits on that stream, which is why a buffer is complete before any forward reads it.
pub struct DeviceBuffer {
    ptr: *mut c_void,
    bytes: u64,
    /// The context the allocation lives in, made current for each copy and the free; `None` for
    /// [`DeviceBuffer::empty`].
    context: Option<Arc<CudaContext>>,
}

impl DeviceBuffer {
    /// `bytes` of uninitialized device memory, allocated through `device`.
    pub(crate) fn alloc(
        device: &CudaDevice,
        bound: &Bound<'_>,
        bytes: u64,
    ) -> Result<Self, CudaError> {
        let len = usize::try_from(bytes).expect("a device allocation's bytes fit the host's usize");
        let ptr = device.malloc(bound, len)?;
        Ok(Self {
            ptr,
            bytes,
            context: Some(device.context().clone()),
        })
    }

    /// A buffer of no bytes and no allocation: the entry a worker's weight table holds for a
    /// source that is not a weight (the embedded hidden, whose `weight_bytes` is 0).
    pub fn empty() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            bytes: 0,
            context: None,
        }
    }

    /// A device copy of `host` (bf16 bits), allocated through `device`; returns once it landed.
    pub fn upload(device: &CudaDevice, host: &[u16]) -> Result<Self, CudaError> {
        let bound = device.bind()?;
        // SAFETY: `host` is `size_of_val(host)` bytes, borrowed for the call.
        unsafe {
            Self::upload_raw(
                device,
                &bound,
                host.as_ptr().cast(),
                std::mem::size_of_val(host),
            )
        }
    }

    /// A device copy of `host`'s bytes, allocated through `device` (one `cuMemAlloc` and one
    /// copy, as [`Self::upload`]); returns once it landed. The weight loader's upload: a weight's
    /// staged bytes, whatever its element type.
    pub fn upload_bytes(device: &CudaDevice, host: &[u8]) -> Result<Self, CudaError> {
        let bound = device.bind()?;
        // SAFETY: `host` is `host.len()` bytes, borrowed for the call.
        unsafe { Self::upload_raw(device, &bound, host.as_ptr().cast(), host.len()) }
    }

    /// A device copy of the `bytes` host bytes at `host`.
    ///
    /// # Safety
    ///
    /// `host` must point to `bytes` readable host bytes for the whole call.
    unsafe fn upload_raw(
        device: &CudaDevice,
        bound: &Bound<'_>,
        host: *const c_void,
        bytes: usize,
    ) -> Result<Self, CudaError> {
        let buf = Self::alloc(device, bound, bytes as u64)?;
        // SAFETY: `buf` holds exactly `bytes` bytes, the legacy default stream is the bound
        // context's, and the caller keeps `host`'s `bytes` bytes readable until the stream wait
        // below has returned.
        check(
            unsafe { bound.to_device(DEFAULT_STREAM, buf.ptr, host, bytes) },
            "cuMemcpyHtoDAsync",
        )?;
        default_stream_wait(bound)?;
        Ok(buf)
    }

    /// A copy of `host` into the buffer's first `host.len()` bytes; returns once it landed.
    pub(crate) fn write(&self, bound: &Bound<'_>, host: &[u8]) -> Result<(), CudaError> {
        assert!(host.len() as u64 <= self.bytes, "a write fits its buffer");
        // SAFETY: the buffer holds at least `host.len()` bytes, the legacy default stream is the
        // bound context's, and `host` stays borrowed until the stream wait below has returned.
        check(
            unsafe { bound.to_device(DEFAULT_STREAM, self.ptr, host.as_ptr().cast(), host.len()) },
            "cuMemcpyHtoDAsync",
        )?;
        default_stream_wait(bound)
    }

    /// The whole buffer, copied to the host as bf16 bits, once all work on the legacy default
    /// stream before it has finished.
    pub fn download(&self) -> Result<Vec<u16>, CudaError> {
        let len = usize::try_from(self.bytes / 2).expect("the buffer was allocated on this host");
        let mut host = vec![0u16; len];
        let Some(context) = &self.context else {
            return Ok(host);
        };
        let bound = Bound::bind(context)?;
        // SAFETY: `host` holds `len * 2 <= self.bytes` bytes, the buffer is the context's, and
        // `host` stays borrowed until the stream wait below has returned.
        check(
            unsafe { bound.to_host(DEFAULT_STREAM, host.as_mut_ptr().cast(), self.ptr, len * 2) },
            "cuMemcpyDtoHAsync",
        )?;
        default_stream_wait(&bound)?;
        Ok(host)
    }

    /// The allocation's size.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The device pointer, for a kernel launcher. Null for [`DeviceBuffer::empty`].
    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }
}

/// The legacy default stream.
const DEFAULT_STREAM: cuda_core::sys::CUstream = std::ptr::null_mut();

/// Wait for everything on the bound context's legacy default stream.
fn default_stream_wait(bound: &Bound<'_>) -> Result<(), CudaError> {
    let stream: Arc<CudaStream> = bound.context().default_stream();
    check(stream.synchronize(), "cuStreamSynchronize")
}

impl Drop for DeviceBuffer {
    /// The free binds the context here, the one place in the runtime where binding is a call and
    /// not a [`Bound`] the caller passes: `drop` takes no parameter, and a buffer may be dropped
    /// on any thread. A destructor cannot report a failure either: the context records it, and
    /// its next bind returns it.
    fn drop(&mut self) {
        let Some(context) = &self.context else {
            return;
        };
        let freed = Bound::current(context).and_then(|bound| {
            // SAFETY: `ptr` came from cuMemAlloc in `context` and is freed once; every forward and
            // copy that used it waited for its stream before returning.
            unsafe { bound.free(self.ptr) }
        });
        context.record_err(freed);
    }
}
