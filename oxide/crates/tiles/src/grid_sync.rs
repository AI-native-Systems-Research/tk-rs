//! The cross-SM sync the megakernel needs and vendored TK lacks (#65, #15's stage 6): the grid
//! counter, a `u32` in global memory bumped with a gpu-scope release add and waited on with a
//! gpu-scope acquire spin, and the generic-to-async proxy fence. Not TK's: TK's own
//! `signal`/`wait` (TK/ops/thread/util/sync.cuh) spin with `ld.relaxed.sys` and carry no acquire.
//!
//! Visibility, as #62 §4 states it: a consumer on another SM sees a producer's writes only through
//! [`GridCounter::arrive`] paired with [`GridCounter::wait`]; a TMA read of another SM's ordinary
//! stores issues [`fence_proxy_async_global`] after that wait. Writes by the producer CTA's other
//! threads reach the release through a `bar.sync` before it (the release is cumulative).

use cuda_device::ptx_asm;

/// A count a [`GridCounter`] waits for. Counters are never reset, so a target is a position on the
/// `u32` circle, and [`Target::reached`] is the one comparison of a counter with it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Target(pub u32);

impl Target {
    /// Whether a counter reading `current` has reached this target: the modular compare, so a
    /// counter that wrapped past `u32::MAX` still compares right. Sound while no counter runs
    /// 2^31 or more past a target still waited on. This is the one place the wrap law (#66, #62 §5
    /// property 5) is stated; a second consumer calls it and never re-derives it.
    #[inline(always)]
    pub const fn reached(self, current: u32) -> bool {
        current.wrapping_sub(self.0) as i32 >= 0
    }

    /// The target `n` arrivals past this one.
    #[inline(always)]
    pub const fn after(self, n: u32) -> Self {
        Target(self.0.wrapping_add(n))
    }
}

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

    /// The counter's value, read with acquire order at gpu scope.
    #[inline(always)]
    pub unsafe fn load(self) -> u32 {
        let v: u32;
        unsafe {
            ptx_asm!(
                "ld.acquire.gpu.global.u32 %0, [%1];",
                out("=r") v,
                in("l") self.0,
                clobber("memory"),
            )
        };
        v
    }

    /// Spins on an acquire load until the counter reaches `target`; afterwards this thread sees
    /// every write released by the arrivals that made up the count.
    #[inline(always)]
    pub unsafe fn wait(self, target: Target) {
        while !target.reached(unsafe { self.load() }) {}
    }
}

/// `fence.proxy.async.global`: orders this thread's generic-proxy view of global memory before
/// its later async-proxy (TMA) accesses to it. Issued after a [`GridCounter::wait`], before a TMA
/// load reads another SM's ordinary stores. Global only: shared memory never crosses an SM.
#[inline(always)]
pub fn fence_proxy_async_global() {
    unsafe { ptx_asm!("fence.proxy.async.global;", clobber("memory")) };
}
