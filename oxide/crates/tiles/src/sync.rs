//! TK's `semaphore` (an mbarrier) and the named barrier, from TK/ops/thread/util/sync.cuh,
//! TK/ops/thread/util/tma.cuh and TK/ops/group/group.cuh. Addresses are shared-window offsets; every
//! count is a const generic, so only the address and the phase are data, except
//! `init_semaphore_count`'s, a count a type's associated const carries (stable Rust cannot pass
//! one as a const argument); it still folds to an immediate.

use cuda_device::ptx_asm;

/// Threads in a warp, and in a warpgroup (four warps: a WGMMA's unit).
pub const WARP: u32 = 32;
pub const WARPGROUP: u32 = 4 * WARP;

/// `init_semaphore(bar, THREADS, TRANSACTIONS)`: `mbarrier.init` with their sum.
#[inline(always)]
pub unsafe fn init_semaphore<const THREADS: u32, const TRANSACTIONS: u32>(bar: u32) {
    unsafe { init_semaphore_count(bar, THREADS + TRANSACTIONS) };
}

/// `init_semaphore`'s `mbarrier.init` at `count`.
#[inline(always)]
pub unsafe fn init_semaphore_count(bar: u32, count: u32) {
    unsafe {
        ptx_asm!("mbarrier.init.shared::cta.b64 [%0], %1;", in("r") bar, in("r") count, clobber("memory"))
    };
}

/// `arrive(bar, COUNT)`.
#[inline(always)]
pub unsafe fn arrive<const COUNT: u32>(bar: u32) {
    let count = COUNT;
    unsafe {
        ptx_asm!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0], %1;", in("r") bar, in("r") count, clobber("memory"))
    };
}

/// `wait(bar, phase)`: spin on `mbarrier.try_wait.parity` until phase `phase` completes.
#[inline(always)]
pub unsafe fn wait(bar: u32, phase: u32) {
    unsafe {
        ptx_asm!(
            "{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra.uni DONE;\nbra.uni LAB_WAIT;\nDONE:\n}",
            in("r") bar,
            in("r") phase,
            clobber("memory"),
        )
    };
}

/// `try_wait(bar, phase)`: one `mbarrier.try_wait.parity` (which may suspend for a time the
/// hardware bounds); whether phase `phase` completed.
#[inline(always)]
pub unsafe fn try_wait(bar: u32, phase: u32) -> bool {
    let success: u32;
    unsafe {
        ptx_asm!(
            "{\n.reg .pred P1; \nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2; \nselp.b32 %0, 1, 0, P1; \n}\n",
            out("=r") success,
            in("r") bar,
            in("r") phase,
            clobber("memory"),
        )
    };
    success != 0
}

/// `warpgroup::sync(ID)`: `bar.sync ID, 128` (one warpgroup). TK passes the thread count as an
/// immediate (`"n"(GROUP_THREADS)`), so the string spells `WARPGROUP`, checked here.
#[inline(always)]
pub unsafe fn warpgroup_sync<const ID: u32>() {
    const {
        assert!(
            WARPGROUP == 128,
            "bar.sync's immediate is the warpgroup's threads"
        )
    };
    let id = ID;
    unsafe { ptx_asm!("bar.sync %0, 128;", in("r") id, clobber("memory")) };
}
