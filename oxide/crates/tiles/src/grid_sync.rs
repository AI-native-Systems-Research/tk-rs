//! The cross-SM sync the megakernel needs and vendored TK lacks (#65, #15's stage 6): the grid
//! counter, a `u32` in global memory bumped with a gpu-scope release add and waited on with a
//! gpu-scope spin and acquire, and the generic-to-async proxy fence. Not TK's: TK's own
//! `signal`/`wait` (TK/ops/thread/util/sync.cuh) spin with `ld.relaxed.sys` and carry no acquire.
//!
//! Visibility, as #62 §4 states it: a consumer on another SM sees a producer's writes only through
//! [`GridCounter::arrive`] paired with [`GridCounter::wait`]; a TMA read of another SM's ordinary
//! stores issues [`fence_proxy_async_global`] after that wait. Writes by the producer CTA's other
//! threads reach the release through a `bar.sync` before it (the release is cumulative).

use cuda_device::ptx_asm;

/// A count a [`GridCounter`] waits for, and its modular compare (`Target::reached`): the wrap law
/// (#66, #62 §5 property 5), declared once in the facts crate the deadlock check reads too.
pub use scratchy_target_cuda_facts::counter::Target;

/// A grid counter: one `u32` in global memory, shared by every CTA of a co-resident grid.
#[derive(Clone, Copy)]
pub struct GridCounter(*mut u32);

impl GridCounter {
    /// The counter at `ptr`, a global-memory `u32` every CTA of the grid can reach.
    #[inline(always)]
    pub const unsafe fn new(ptr: *mut u32) -> Self {
        Self(ptr)
    }

    /// Adds `COUNT` with release order at gpu scope: every write this thread has seen (its own,
    /// and its CTA's before a `bar.sync`) is visible to a thread whose [`wait`](Self::wait) sees
    /// the sum.
    #[inline(always)]
    pub unsafe fn arrive<const COUNT: u32>(self) {
        unsafe {
            ptx_asm!(
                "red.release.gpu.global.add.u32 [%0], %1;",
                in("l") self.0,
                in("n") COUNT,
                clobber("memory"),
            )
        };
    }

    /// [`Self::arrive`] of `count` arrivals, a count the program holds as data (a lane's tiles of
    /// one step).
    #[inline(always)]
    pub unsafe fn arrive_count(self, count: u32) {
        unsafe {
            ptx_asm!(
                "red.release.gpu.global.add.u32 [%0], %1;",
                in("l") self.0,
                in("r") count,
                clobber("memory"),
            )
        };
    }

    /// The counter's value, read relaxed at gpu scope: a poll, which orders nothing until an
    /// [`acquire`] after it. An `ld.acquire` poll invalidates the SM's L1 at every read
    /// (`CCTL.IVALL`); on a grid of waiters that cost the SMs still computing ~3 µs of the 27B's
    /// MLP (#69).
    #[inline(always)]
    pub unsafe fn poll(self) -> u32 {
        let v: u32;
        unsafe {
            ptx_asm!(
                "ld.relaxed.gpu.global.u32 %0, [%1];",
                out("=r") v,
                in("l") self.0,
                clobber("memory"),
            )
        };
        v
    }

    /// Polls until the counter reaches `target`, then [`acquire`]s: afterwards this thread sees
    /// every write released by the arrivals that made up the count.
    #[inline(always)]
    pub unsafe fn wait(self, target: Target) {
        while !target.reached(unsafe { self.poll() }) {}
        acquire();
    }
}

/// `fence.acq_rel.gpu` after a [`GridCounter::poll`] that saw a target: the PTX acquire pattern
/// (a strong relaxed read, then the fence), so the poll's value orders this thread's later reads
/// after the writes its arrivals released.
#[inline(always)]
pub fn acquire() {
    unsafe { ptx_asm!("fence.acq_rel.gpu;", clobber("memory")) };
}

/// `fence.proxy.async.global`: orders this thread's generic-proxy view of global memory before
/// its later async-proxy (TMA) accesses to it. Issued after a [`GridCounter::wait`], before a TMA
/// load reads another SM's ordinary stores. Global only: shared memory never crosses an SM.
#[inline(always)]
pub fn fence_proxy_async_global() {
    unsafe { ptx_asm!("fence.proxy.async.global;", clobber("memory")) };
}
