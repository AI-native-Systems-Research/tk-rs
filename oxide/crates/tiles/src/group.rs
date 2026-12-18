//! The lane, warp and group queries: `kittens::laneid`, `warpid` and `warpgroupid`
//! (TK/common/util.cuh), and `group<N>`'s (TK/ops/group/group.cuh). A group is `N` consecutive
//! warps; `Warp` (`kittens::warp`, `group<1>`) and `Warpgroup` (`group<4>`) are the two the tiles
//! crate's group operations run at. Those operations are `Group`'s associated functions
//! ([`crate::memory`], [`crate::conversions`]), as TK's are members of `group<N>`.

use cuda_device::thread;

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
}
