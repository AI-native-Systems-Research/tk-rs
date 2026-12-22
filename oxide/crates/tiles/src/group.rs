//! The lane, warp and group queries: `kittens::laneid`, `warpid` and `warpgroupid`
//! (TK/common/util.cuh), and `group<N>`'s (TK/ops/group/group.cuh): its queries, its named-barrier
//! `sync(id)`, `increase_registers`/`decrease_registers` (`setmaxnreg`), and `everyone::sync`. A
//! group is `N` consecutive warps; `Warp` (`kittens::warp`, `group<1>`) and `Warpgroup`
//! (`group<4>`) are the two the tiles crate's group operations run at. Those operations are
//! `Group`'s associated functions ([`crate::memory`], [`crate::conversions`]), as TK's are members
//! of `group<N>`.

use cuda_device::{ptx_asm, thread};

use crate::sync::WARP;

/// `kittens::laneid()`: `threadIdx.x & 0x1f`.
#[inline(always)]
pub fn laneid() -> u32 {
    thread::threadIdx_x() & (WARP - 1)
}

/// `kittens::warpid()`: `threadIdx.x >> 5`.
#[inline(always)]
pub fn warpid() -> u32 {
    thread::threadIdx_x() / WARP
}

/// `kittens::warpgroupid()`: `threadIdx.x >> 7`.
#[inline(always)]
pub fn warpgroupid() -> u32 {
    thread::threadIdx_x() / Warpgroup::GROUP_THREADS
}

/// `group<GROUP_WARPS>`.
pub struct Group<const GROUP_WARPS: u32>;

/// `kittens::warp`: `group<1>`.
pub type Warp = Group<1>;
/// `kittens::warpgroup`: `group<4>`.
pub type Warpgroup = Group<4>;

impl<const GROUP_WARPS: u32> Group<GROUP_WARPS> {
    const SHAPE: bool = {
        assert!(GROUP_WARPS > 0, "a group has a warp");
        true
    };
    pub const GROUP_WARPS: u32 = if Self::SHAPE { GROUP_WARPS } else { 0 };
    pub const GROUP_THREADS: u32 = Self::GROUP_WARPS * WARP;

    /// `laneid()`: the thread within the group, `threadIdx.x % GROUP_THREADS`.
    #[inline(always)]
    pub fn laneid() -> u32 {
        thread::threadIdx_x() % Self::GROUP_THREADS
    }

    /// `warpid()`: the warp within the group.
    #[inline(always)]
    pub fn warpid() -> u32 {
        Self::laneid() / WARP
    }

    /// `groupid()`: the group within the block.
    #[inline(always)]
    pub fn groupid() -> u32 {
        thread::threadIdx_x() / Self::GROUP_THREADS
    }

    /// The group memory operations' `local_warpid`: which row block of a group tile this warp
    /// moves (`warpid()/4 + (warpid()%4)*(GROUP_WARPS/4)` for a multiple of 4 warps, else
    /// `warpid()`).
    #[inline(always)]
    pub(crate) fn local_warpid() -> u32 {
        if GROUP_WARPS % 4 == 0 {
            Self::warpid() / 4 + (Self::warpid() % 4) * (GROUP_WARPS / 4)
        } else {
            Self::warpid()
        }
    }

    /// `sync(id)`: `bar.sync id, GROUP_THREADS`, the group's named barrier `id` (TK's `"r"(id)`,
    /// `"n"(GROUP_THREADS)`).
    #[inline(always)]
    pub unsafe fn sync(id: u32) {
        let _ = Self::SHAPE;
        unsafe {
            ptx_asm!("bar.sync %0, %1;\n", in("r") id, in("n") Self::GROUP_THREADS, clobber("memory"))
        };
    }

    /// `increase_registers<N_REG>()`: `setmaxnreg.inc` to `N_REG` registers a thread, for every
    /// warpgroup the group's warps are (`.sync.aligned`: each of its warps runs it).
    #[inline(always)]
    pub unsafe fn increase_registers<const N_REG: u32>() {
        const { assert!(N_REG % 8 == 0, "n_reg must be a multiple of 8") };
        unsafe { ptx_asm!("setmaxnreg.inc.sync.aligned.u32 %0;\n", in("n") N_REG) };
    }

    /// `decrease_registers<N_REG>()`: `setmaxnreg.dec` to `N_REG` registers a thread.
    #[inline(always)]
    pub unsafe fn decrease_registers<const N_REG: u32>() {
        const { assert!(N_REG % 8 == 0, "n_reg must be a multiple of 8") };
        unsafe { ptx_asm!("setmaxnreg.dec.sync.aligned.u32 %0;\n", in("n") N_REG) };
    }
}

/// `kittens::everyone`: the whole block.
pub mod everyone {
    use cuda_device::ptx_asm;

    /// `everyone::sync(id)`: `bar.sync id`, named barrier `id` over every thread of the block.
    #[inline(always)]
    pub unsafe fn sync(id: u32) {
        unsafe { ptx_asm!("bar.sync %0;\n", in("r") id, clobber("memory")) };
    }
}
