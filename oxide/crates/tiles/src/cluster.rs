//! Thread-block clusters (#38, U10): a CTA's rank in its cluster, from TK/common/util.cuh, and the
//! cluster barrier, from TK/ops/group/group.cuh (`everyone::tma::cluster`). Each is TK's PTX
//! string through `ptx_asm!` (`asm volatile`, no clobbers, as TK has none). The cluster's shape is
//! the kernel's `#[cluster_launch(x, y, z)]` (TK's `clusterDim` launch attribute), checked against
//! the grid when the launch is prepared.

use cuda_device::ptx_asm;

/// `kittens::cluster_ctarank()`: `mov.u32 %0, %cluster_ctarank;`. `ptx_asm!` spells the special
/// register `%%cluster_ctarank` (its escape for a literal `%`); the PTX is TK's. TK returns the
/// `uint32_t` as an `int`; the rank is in `0 .. 8`, so it is the same value as a `u32`.
#[inline(always)]
pub fn cluster_ctarank() -> u32 {
    let ctarank: u32;
    unsafe { ptx_asm!("mov.u32 %0, %%cluster_ctarank;\n", out("=r") ctarank) };
    ctarank
}

/// `everyone::tma::cluster::arrive_aligned()`. Every thread of the cluster must call it.
#[inline(always)]
pub unsafe fn arrive_aligned() {
    unsafe { ptx_asm!("barrier.cluster.arrive.release.aligned;\n") };
}

/// `everyone::tma::cluster::wait_aligned()`.
#[inline(always)]
pub unsafe fn wait_aligned() {
    unsafe { ptx_asm!("barrier.cluster.wait.acquire.aligned;\n") };
}

/// `everyone::tma::cluster::sync()`: `arrive_aligned()` then `wait_aligned()`, by every thread of
/// the cluster, convergent.
#[inline(always)]
pub unsafe fn sync() {
    unsafe {
        arrive_aligned();
        wait_aligned();
    }
}
