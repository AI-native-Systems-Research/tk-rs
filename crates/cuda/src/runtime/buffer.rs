// SPDX-License-Identifier: Apache-2.0
//! One device allocation: a weight, or a worker's arena.

use std::ffi::c_void;
use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, memory};

use super::device::{CudaDevice, bind};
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
    pub(crate) fn alloc(device: &CudaDevice, bytes: u64) -> Result<Self, CudaError> {
        let len = usize::try_from(bytes).expect("a device allocation's bytes fit the host's usize");
        let ptr = device.malloc(len)?;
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
        // SAFETY: `host` is `size_of_val(host)` bytes, borrowed for the call.
        unsafe { Self::upload_raw(device, host.as_ptr().cast(), std::mem::size_of_val(host)) }
    }

    /// A device copy of `host`'s bytes, allocated through `device` (one `cuMemAlloc` and one
    /// copy, as [`Self::upload`]); returns once it landed. The weight loader's upload: a weight's
    /// staged bytes, whatever its element type.
    pub fn upload_bytes(device: &CudaDevice, host: &[u8]) -> Result<Self, CudaError> {
        // SAFETY: `host` is `host.len()` bytes, borrowed for the call.
        unsafe { Self::upload_raw(device, host.as_ptr().cast(), host.len()) }
    }

    /// A device copy of the `bytes` host bytes at `host`.
    ///
    /// # Safety
    ///
    /// `host` must point to `bytes` readable host bytes for the whole call.
    unsafe fn upload_raw(
        device: &CudaDevice,
        host: *const c_void,
        bytes: usize,
    ) -> Result<Self, CudaError> {
        let buf = Self::alloc(device, bytes as u64)?;
        // SAFETY: `buf` holds exactly `bytes` bytes, the context is current (`alloc` made it so),
        // and the caller keeps `host`'s `bytes` bytes readable until the stream wait below has
        // returned.
        check(
            unsafe { memory::memcpy_htod_async(buf.ptr as u64, host, bytes, DEFAULT_STREAM) },
            "cuMemcpyHtoDAsync",
        )?;
        default_stream_wait(device.context())?;
        Ok(buf)
    }

    /// The whole buffer, copied to the host as bf16 bits, once all work on the legacy default
    /// stream before it has finished.
    pub fn download(&self) -> Result<Vec<u16>, CudaError> {
        let len = usize::try_from(self.bytes / 2).expect("the buffer was allocated on this host");
        let mut host = vec![0u16; len];
        let Some(context) = &self.context else {
            return Ok(host);
        };
        bind(context)?;
        // SAFETY: `host` holds `len * 2 <= self.bytes` bytes, the context is current, and `host`
        // stays borrowed until the stream wait below has returned.
        check(
            unsafe {
                memory::memcpy_dtoh_async(
                    host.as_mut_ptr(),
                    self.ptr as u64,
                    len * 2,
                    DEFAULT_STREAM,
                )
            },
            "cuMemcpyDtoHAsync",
        )?;
        default_stream_wait(context)?;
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

/// Wait for everything on `context`'s legacy default stream.
fn default_stream_wait(context: &Arc<CudaContext>) -> Result<(), CudaError> {
    let stream: Arc<CudaStream> = context.default_stream();
    check(stream.synchronize(), "cuStreamSynchronize")
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        let Some(context) = &self.context else {
            return;
        };
        // A destructor cannot report a failure: the context records it, and its next `bind` returns it.
        let freed = context.bind_to_thread().and_then(|()| {
            // SAFETY: `ptr` came from cuMemAlloc in `context`, now current, and is freed once.
            unsafe { memory::free_sync(self.ptr as u64) }
        });
        context.record_err(freed);
    }
}
