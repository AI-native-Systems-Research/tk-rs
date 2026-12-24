// SPDX-License-Identifier: Apache-2.0
//! The GPU: device 0, with every kernel's one-time setup done.

use std::cell::Cell;
use std::ffi::c_void;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use cuda_core::{CudaContext, DriverError, IntoResult, memory, sys};

use super::executor::Executor;
use super::{CudaError, check};
use crate::kernels::{self, KernelError};
use crate::machine::{DeviceAttrs, DeviceMismatch, H100_SXM};

/// Why the GPU could not be opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceError {
    /// A driver call failed: no `libcuda` to load, the toolkit's stub `libcuda`
    /// (`CUDA_ERROR_STUB_LIBRARY`, 34), or no device it can use.
    Cuda(CudaError),
    /// The driver reports zero devices.
    NoDevice,
    /// Device 0 is not the machine the tapes are built for ([`H100_SXM`]).
    Mismatch(DeviceMismatch),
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
            Self::Mismatch(m) => write!(f, "cannot open the CUDA device: {m}"),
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
    /// The megakernel's executor, loaded with the device.
    executor: Executor,
}

impl CudaDevice {
    /// Open device 0: refuse no GPU, retain its primary context and make it current, refuse a
    /// device that is not [`H100_SXM`] (the boot check, the one run-time check over a target
    /// fact: the device is not known at expansion), then run every kernel's one-time setup
    /// ([`kernels::prepare_all`]) and load the megakernel's executor ([`Executor`]).
    pub fn open() -> Result<Self, DeviceError> {
        let count =
            check(CudaContext::device_count(), "cuDeviceGetCount").map_err(DeviceError::Cuda)?;
        if count == 0 {
            return Err(DeviceError::NoDevice);
        }
        let context =
            check(CudaContext::new(0), "cuDevicePrimaryCtxRetain").map_err(DeviceError::Cuda)?;
        let executor = {
            let bound = Bound::bind(&context).map_err(DeviceError::Cuda)?;
            let attrs = device_attrs(&bound).map_err(DeviceError::Cuda)?;
            H100_SXM.admits(&attrs).map_err(DeviceError::Mismatch)?;
            kernels::prepare_all()
                .map_err(|(kernel, error)| DeviceError::Prepare { kernel, error })?;
            Executor::load(&bound).map_err(DeviceError::Cuda)?
        };
        Ok(Self {
            context,
            allocations: Cell::new(0),
            executor,
        })
    }

    /// Make the primary context current on this thread ([`Bound`]).
    pub fn bind(&self) -> Result<Bound<'_>, CudaError> {
        Bound::bind(&self.context)
    }

    /// The primary context, which a worker's stream and every buffer hold.
    pub(crate) fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    /// The megakernel's executor, loaded when the device opened.
    pub fn executor(&self) -> &Executor {
        &self.executor
    }

    /// How many device allocations this device has made.
    pub fn allocations(&self) -> u64 {
        self.allocations.get()
    }

    /// `cuMemGetInfo`: the device's `(free, total)` bytes.
    pub fn mem_info(&self, _: &Bound<'_>) -> Result<(usize, usize), CudaError> {
        let (mut free, mut total) = (0, 0);
        // SAFETY: both out-pointers are valid for one usize; the context is current (the `Bound`).
        check(
            unsafe { sys::cuMemGetInfo_v2(&mut free, &mut total) }.result(),
            "cuMemGetInfo",
        )?;
        Ok((free, total))
    }

    /// `bytes` of uninitialized device memory, counted. The one function that calls `cuMemAlloc`.
    pub(crate) fn malloc(&self, _: &Bound<'_>, bytes: usize) -> Result<*mut c_void, CudaError> {
        // SAFETY: the context is current (the `Bound`).
        let ptr = check(unsafe { memory::malloc_sync(bytes) }, "cuMemAlloc")?;
        self.allocations.set(self.allocations.get() + 1);
        Ok(ptr as *mut c_void)
    }
}

/// Proof that device 0's primary context is current on this thread, which every driver call
/// needs: cudart made it current on any thread by itself, the driver API does not, and a worker
/// may be driven from a thread other than the one that opened the device. Every function in the
/// runtime that issues a driver call (an allocation, a copy, a free, a capture, a launch, a
/// stream's enqueue or wait) takes one, so a call on a thread that never bound does not compile.
///
/// The only way to make one is a `cuCtxSetCurrent` that succeeded ([`CudaDevice::bind`]; inside
/// the runtime, a worker's stream or a buffer binding the context it holds). It borrows the
/// context, so it cannot outlive the device, the stream or the buffer it came from, and it is
/// neither `Send` nor `Sync`, since the binding is the calling thread's state:
///
/// ```compile_fail,E0277
/// fn send<T: Send>(_: T) {}
/// let device = scratchy_target_cuda::runtime::CudaDevice::open().expect("an H100");
/// send(device.bind().expect("bound"));
/// ```
///
/// ```compile_fail,E0597
/// let bound = {
///     let device = scratchy_target_cuda::runtime::CudaDevice::open().expect("an H100");
///     device.bind().expect("bound")
/// };
/// ```
///
/// Dropping it unbinds nothing: it only ends the proof's scope.
pub struct Bound<'c> {
    context: &'c Arc<CudaContext>,
    /// A raw pointer's auto traits: neither `Send` nor `Sync`.
    thread: PhantomData<*const ()>,
}

impl<'c> Bound<'c> {
    /// Make `context` current on this thread (`cuCtxSetCurrent`, when it is not already).
    pub(super) fn bind(context: &'c Arc<CudaContext>) -> Result<Self, CudaError> {
        check(Self::current(context), "cuCtxSetCurrent")
    }

    /// [`Self::bind`], its error the driver's own: for a destructor, which can only record it.
    pub(super) fn current(context: &'c Arc<CudaContext>) -> Result<Self, DriverError> {
        context.bind_to_thread()?;
        Ok(Self {
            context,
            thread: PhantomData,
        })
    }

    /// The context this binds.
    pub(super) fn context(&self) -> &'c Arc<CudaContext> {
        self.context
    }

    /// Enqueue a copy of `bytes` host bytes at `src` to the device at `dst` on `stream`.
    ///
    /// # Safety
    ///
    /// `dst` must hold `bytes` device bytes and `src` `bytes` host bytes until `stream` has
    /// drained, and `stream` must be the context's (its legacy default stream, or one it made).
    pub(super) unsafe fn to_device(
        &self,
        stream: sys::CUstream,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
    ) -> Result<(), DriverError> {
        // SAFETY: the caller's; the context is current (`self`).
        unsafe { memory::memcpy_htod_async(dst as sys::CUdeviceptr, src, bytes, stream) }
    }

    /// Enqueue a copy of `bytes` device bytes at `src` to the host at `dst` on `stream`.
    ///
    /// # Safety
    ///
    /// As [`Self::to_device`], with the two sides swapped.
    pub(super) unsafe fn to_host(
        &self,
        stream: sys::CUstream,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
    ) -> Result<(), DriverError> {
        // SAFETY: the caller's; the context is current (`self`).
        unsafe { memory::memcpy_dtoh_async(dst, src as sys::CUdeviceptr, bytes, stream) }
    }

    /// `cuMemFree` of `ptr`.
    ///
    /// # Safety
    ///
    /// `ptr` must come from [`CudaDevice::malloc`] in this context and be freed once, with no
    /// work in flight that reads or writes it.
    pub(super) unsafe fn free(&self, ptr: *mut c_void) -> Result<(), DriverError> {
        // SAFETY: the caller's; the context is current (`self`).
        unsafe { memory::free_sync(ptr as sys::CUdeviceptr) }
    }
}

/// Device 0's attributes, as [`H100_SXM`]'s boot check reads them. cuda-core has no query for
/// the register file, so that one is `cuDeviceGetAttribute` through `cuda_core::sys`.
fn device_attrs(bound: &Bound<'_>) -> Result<DeviceAttrs, CudaError> {
    let context = bound.context();
    let (major, minor) = check(
        context.compute_capability(),
        "cuDeviceGetAttribute(capability)",
    )?;
    let mut device = 0;
    // SAFETY: the out-pointer is valid for one `CUdevice`.
    check(
        unsafe { sys::cuDeviceGet(&mut device, 0) }.result(),
        "cuDeviceGet",
    )?;
    let mut regs = 0;
    // SAFETY: the out-pointer is valid for one i32 and `device` is the driver's handle for device 0.
    check(
        unsafe {
            sys::cuDeviceGetAttribute(
                &mut regs,
                sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
                device,
            )
        }
        .result(),
        "cuDeviceGetAttribute(registers)",
    )?;
    let count = |v: i32| u32::try_from(v).unwrap_or(0);
    Ok(DeviceAttrs {
        compute_capability: (count(major), count(minor)),
        sms: check(context.multiprocessor_count(), "cuDeviceGetAttribute(SMs)")?,
        max_threads_per_sm: check(
            context.max_threads_per_multiprocessor(),
            "cuDeviceGetAttribute(threads per SM)",
        )?,
        regs_per_sm: count(regs),
        smem_per_block: check(
            context.max_opt_in_shared_memory_per_block(),
            "cuDeviceGetAttribute(shared memory)",
        )?,
        cooperative_launch: check(
            context.supports_cooperative_launch(),
            "cuDeviceGetAttribute(cooperative launch)",
        )?,
    })
}
