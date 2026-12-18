//! Register vectors (TK/types/register/rv.cuh) and their moves to shared and global memory
//! (TK/ops/group/memory/vec/shared_to_register.cuh, global_to_register.cuh):
//!
//! - [`Rv`], the naive layout (`rv<T, L, naive>`): a warp-wide vector, lane `l` holding elements
//!   `l`, `l + 32`, … (`data[outer_dim][1]`);
//! - [`RvAlign`] and [`RvOrtho`], a row-layout [`Rt`](crate::rt::Rt)'s `row_vec` and `col_vec`
//!   (`rv<T, L, align>`, `rv<T, L, ortho>`) for any shape, in f32 and bf16; an ortho vector's lane
//!   `l` holds row `g = l / 4` of each tile in `.x` and row `g + 8` in `.y`, replicated over the
//!   quad, and `rv<float, 16, ortho>` (`rt_fl<16, N>::col_vec`) moves to and from memory.
//!
//! The element a register holds is `T`; a move from or to memory of `U` converts each element
//! through `convertor` ([`Convertor`]). `GROUP_WARPS` is a scope's warps: `warp::` is 1,
//! `warpgroup::` 4, which splits a vector four ways by `warpid()`.

use core::marker::PhantomData;

use cuda_device::{thread, warp};

use crate::convert::Convertor;
use crate::dtype::{Dtype, tile_row_dim};
use crate::gl::{Coord, CoordBase, Gl, Kind};
use crate::rt::{Pack, RtDtype};
use crate::sv::Sv;
use crate::sync::{WARP, WARPGROUP};
use crate::util::Move;

/// `MASK_ALL`.
const MASK_ALL: u32 = 0xffff_ffff;

/// `::kittens::laneid()`.
#[inline(always)]
fn laneid() -> u32 {
    thread::threadIdx_x() % WARP
}

/// `warpgroup::warpid()`: the warp within its warpgroup.
#[inline(always)]
fn warpgroup_warpid() -> u32 {
    (thread::threadIdx_x() % WARPGROUP) / WARP
}

/// The `coord` a group's move takes, `coord<rv<T, GROUP_WARPS * V::length, layout>>`: a vector
/// `GROUP_WARPS` times `V`.
#[derive(Clone, Copy)]
pub struct Grouped<V: CoordBase, const GROUP_WARPS: u32>(PhantomData<V>);

impl<V: CoordBase, const GROUP_WARPS: u32> CoordBase for Grouped<V, GROUP_WARPS> {
    const KIND: Kind = Kind::Vec;
    const LENGTH: u32 = GROUP_WARPS * V::LENGTH;
}

/// `rv<T, L, naive>`. `OUTER` is its `outer_dim`, `(tiles + 1) / 2`: stable Rust cannot size an
/// array by an expression of `L`, so the type carries it and checks it against `L`.
#[derive(Clone, Copy)]
pub struct Rv<T: Dtype, const L: u32, const OUTER: usize> {
    pub data: [T; OUTER],
}

/// `rv_fl<L>`.
pub type RvFl<const L: u32, const OUTER: usize> = Rv<f32, L, OUTER>;
/// `rv_bf<L>`.
pub type RvBf<const L: u32, const OUTER: usize> = Rv<crate::dtype::Bf16, L, OUTER>;

impl<T: Dtype, const L: u32, const OUTER: usize> Rv<T, L, OUTER> {
    const SHAPE: bool = {
        assert!(
            L % tile_row_dim::<T>() == 0,
            "Length must be divisible by the tile dimension"
        );
        // sm_90: `static_assert(!std::is_same_v<T2, fp8e4m3_4> …, "Unsupported type for fp8")`.
        assert!(T::BYTES != 1, "Unsupported type for fp8");
        assert!(
            OUTER as u32 == (L / tile_row_dim::<T>()).div_ceil(2),
            "OUTER is the naive layout's outer_dim, (tiles + 1) / 2"
        );
        true
    };
    /// `length`.
    pub const LENGTH: u32 = if Self::SHAPE { L } else { 0 };
    /// `tiles`: the length in 16-element subtiles.
    pub const TILES: u32 = Self::LENGTH / tile_row_dim::<T>();
    /// `inner_dim`: the naive layout's 1.
    pub const INNER_DIM: u32 = 1;
    /// `outer_dim`: `(tiles + 1) / 2`.
    pub const OUTER_DIM: u32 = Self::TILES.div_ceil(2);

    /// `operator=(const T &value)`: every element `value`.
    #[inline(always)]
    pub fn splat(value: T) -> Self {
        let _ = Self::SHAPE;
        Self {
            data: [value; OUTER],
        }
    }

    /// Whether lane `laneid` holds element `w * 32 + laneid`: every outer slot but a half-filled
    /// last one (`L % 32 == 16`), whose upper 16 lanes hold none.
    #[inline(always)]
    fn holds(w: usize, laneid: u32) -> bool {
        w < Self::OUTER_DIM as usize - 1 || Self::LENGTH % 32 == 0 || laneid < 16
    }

    /// `warp::load(dst, src)` from a shared vector of `U` (naive branch); a slot no lane holds
    /// keeps its value.
    #[inline(always)]
    pub unsafe fn load_sv<U: Move>(&mut self, src: Sv<U, L>)
    where
        T: Convertor<U>,
    {
        let laneid = laneid();
        let src_ptr = src.idx(0);
        warp::sync_mask(MASK_ALL);
        for w in 0..OUTER {
            if Self::holds(w, laneid) {
                let tmp = unsafe { U::lds(src_ptr + U::BYTES * (w as u32 * 32 + laneid)) };
                self.data[w] = T::convert(tmp);
            }
        }
    }

    /// `warp::store(dst, src)` to a shared vector of `U` (naive branch).
    #[inline(always)]
    pub unsafe fn store_sv<U: Move + Convertor<T>>(&self, dst: Sv<U, L>) {
        let laneid = laneid();
        let dst_ptr = dst.idx(0);
        warp::sync_mask(MASK_ALL);
        for w in 0..OUTER {
            if Self::holds(w, laneid) {
                let tmp = U::convert(self.data[w]);
                unsafe { U::sts(dst_ptr + U::BYTES * (w as u32 * 32 + laneid), tmp) };
            }
        }
    }

    /// `warp::load(dst, src, idx)` from a `gl` of `U` (naive branch).
    #[inline(always)]
    pub unsafe fn load<U: Dtype, const B: i32, const D: i32, const R: i32, const C: i32>(
        &mut self,
        src: Gl<U, B, D, R, C>,
        idx: Coord<Self>,
    ) where
        T: Convertor<U>,
    {
        let src_ptr = src.ptr(idx.unit_coord::<-1, 3>());
        let laneid = laneid();
        for w in 0..OUTER {
            if Self::holds(w, laneid) {
                self.data[w] = T::convert(unsafe { *src_ptr.add(w * 32 + laneid as usize) });
            }
        }
    }

    /// `warp::store(dst, src, idx)` to a `gl` of `U` (naive branch).
    #[inline(always)]
    pub unsafe fn store<
        U: Dtype + Convertor<T>,
        const B: i32,
        const D: i32,
        const R: i32,
        const C: i32,
    >(
        &self,
        dst: Gl<U, B, D, R, C>,
        idx: Coord<Self>,
    ) {
        let dst_ptr = dst.ptr(idx.unit_coord::<-1, 3>());
        let laneid = laneid();
        for w in 0..OUTER {
            if Self::holds(w, laneid) {
                unsafe { *dst_ptr.add(w * 32 + laneid as usize) = U::convert(self.data[w]) };
            }
        }
    }
}

impl<T: Dtype, const L: u32, const OUTER: usize> CoordBase for Rv<T, L, OUTER> {
    const KIND: Kind = Kind::Vec;
    const LENGTH: u32 = Rv::<T, L, OUTER>::LENGTH;
}

/// `rv<T, 16·TILES, align>` (TK/types/register/rv.cuh): a row-layout tile's `row_vec`, its packed
/// pairs `data[TILES][2]` (8× replicated). TK refuses an e4m3 vector.
#[derive(Clone, Copy)]
pub struct RvAlign<T: RtDtype, const TILES: usize> {
    pub data: [[T::Packed; 2]; TILES],
}

/// `rv<T, 16·TILES, ortho>`: a row-layout tile's `col_vec`, `data[TILES][1]` (4× replicated).
#[derive(Clone, Copy)]
pub struct RvOrtho<T: RtDtype, const TILES: usize> {
    pub data: [[T::Packed; 1]; TILES],
}

macro_rules! tile_rv {
    ($rv:ident, $inner:literal) => {
        impl<T: RtDtype, const TILES: usize> $rv<T, TILES> {
            /// `rv`'s `static_assert`s: no e4m3 vector, and a length in whole 16-element tiles.
            const SHAPE: bool = {
                assert!(TILES > 0, "Length must be divisible by the tile dimension");
                assert!(T::BYTES != 1, "Unsupported type for fp8");
                true
            };
            pub const LENGTH: u32 = if Self::SHAPE {
                TILES as u32 * tile_row_dim::<T>()
            } else {
                0
            };
            pub const TILES: u32 = TILES as u32;
            pub const INNER_DIM: u32 = $inner;
            pub const OUTER_DIM: u32 = Self::TILES;

            /// `rv<…> v;` (all-zero bits, as [`Rt::new`](crate::rt::Rt::new)).
            #[inline(always)]
            pub const fn new() -> Self {
                let _ = Self::SHAPE;
                Self {
                    data: [[T::PACKED_ZERO; $inner]; TILES],
                }
            }
        }

        impl<T: Pack, const TILES: usize> $rv<T, TILES> {
            /// `operator=(const T &value)`: `pack(value)` into every register.
            #[inline(always)]
            pub fn fill(&mut self, value: T) {
                self.data = [[T::pack(value); $inner]; TILES];
            }
        }
    };
}
tile_rv!(RvAlign, 2);
tile_rv!(RvOrtho, 1);

impl<T: RtDtype, const TILES: usize> CoordBase for RvOrtho<T, TILES> {
    const KIND: Kind = Kind::Vec;
    const LENGTH: u32 = RvOrtho::<T, TILES>::LENGTH;
}

/// `rv<float, 16, ortho>`'s moves (`rt_fl<16, N>::col_vec`, the only ortho vector a live kernel
/// moves): `data[0][0]`, its `.x` the row `g`, its `.y` the row `g + 8`. One tile, so `outer_dim` is
/// 1 and TK's loops run once (`w = 0`, `o_dim = 0`).
// shortcut: the moves are at one tile; a longer ortho vector's `o_dim` is a run-time index, port it
// when a live kernel moves one.
impl RvOrtho<f32, 1> {
    /// `warp::load(dst, src, idx)` from a `gl` of `U` (ortho branch).
    #[inline(always)]
    pub unsafe fn load<U: Dtype, const B: i32, const D: i32, const R: i32, const C: i32>(
        &mut self,
        src: Gl<U, B, D, R, C>,
        idx: Coord<Self>,
    ) where
        f32: Convertor<U>,
    {
        unsafe { self.load_ptr(src.ptr(idx.unit_coord::<-1, 3>())) }
    }

    /// `warpgroup::load(dst, src, idx)`: warp `w` of the warpgroup loads piece `4 idx.c + w`.
    #[inline(always)]
    pub unsafe fn warpgroup_load<U: Dtype, const B: i32, const D: i32, const R: i32, const C: i32>(
        &mut self,
        src: Gl<U, B, D, R, C>,
        idx: Coord<Grouped<Self, 4>>,
    ) where
        f32: Convertor<U>,
    {
        const {
            assert!(
                WARPGROUP / WARP == 4,
                "a warpgroup is GROUP_WARPS = 4 warps"
            )
        };
        let at = Coord::new(idx.b, idx.d, idx.r, idx.c * 4 + warpgroup_warpid() as i32);
        unsafe { self.load(src, at) }
    }

    /// The ortho G→R body from `src_ptr` (`&src[idx.unit_coord<-1, 3>()]`): lane `q = l % 4 < 2`
    /// reads row `8q + g` into `.x` (even lane) or `.y`, then every lane takes `.x` from lane
    /// `4g` and `.y` from lane `4g + 1`.
    #[inline(always)]
    pub unsafe fn load_ptr<U: Dtype>(&mut self, src_ptr: *const U)
    where
        f32: Convertor<U>,
    {
        let laneid = laneid();
        let idx = (laneid % 4) * 8 + laneid / 4;
        if idx < Self::LENGTH {
            let tmp = f32::convert(unsafe { *src_ptr.add(idx as usize) });
            if laneid % 2 == 0 {
                self.data[0][0].0[0] = tmp;
            } else {
                self.data[0][0].0[1] = tmp;
            }
        }
        let leader = (laneid / 4) * 4;
        let [x, y] = self.data[0][0].0;
        self.data[0][0].0 = [
            warp::shuffle_f32_sync(MASK_ALL, x, leader),
            warp::shuffle_f32_sync(MASK_ALL, y, leader + 1),
        ];
    }

    /// `warp::load(dst, src)` from a shared vector of `U` (ortho branch).
    #[inline(always)]
    pub unsafe fn load_sv<U: Move>(&mut self, src: Sv<U, 16>)
    where
        f32: Convertor<U>,
    {
        let laneid = laneid();
        let src_ptr = src.idx(0);
        warp::sync_mask(MASK_ALL);
        let idx = (laneid % 4) * 8 + laneid / 4;
        if idx < Self::LENGTH {
            let tmp = unsafe { U::lds(src_ptr + U::BYTES * idx) };
            if laneid % 2 == 0 {
                self.data[0][0].0[0] = f32::convert(tmp);
            } else {
                self.data[0][0].0[1] = f32::convert(tmp);
            }
        }
        warp::sync_mask(MASK_ALL);
        let leader = (laneid / 4) * 4;
        let [x, y] = self.data[0][0].0;
        self.data[0][0].0 = [
            warp::shuffle_f32_sync(MASK_ALL, x, leader),
            warp::shuffle_f32_sync(MASK_ALL, y, leader + 1),
        ];
    }

    /// `warpgroup::load(dst, src)`: warp `w` loads `src.subvec<16>(w)`; `SL` is 4 × 16 (TK's
    /// `static_assert(SV::length == RV::length*GROUP_WARPS)`).
    #[inline(always)]
    pub unsafe fn warpgroup_load_sv<U: Move, const SL: u32>(&mut self, src: Sv<U, SL>)
    where
        f32: Convertor<U>,
    {
        const { assert!(SL == 4 * Self::LENGTH, "the shared vector is the group's") };
        unsafe { self.load_sv(src.subvec::<16>(warpgroup_warpid())) }
    }

    /// `warp::store(dst, src, idx)` to a `gl` of `U` (ortho branch).
    #[inline(always)]
    pub unsafe fn store<
        U: Dtype + Convertor<f32>,
        const B: i32,
        const D: i32,
        const R: i32,
        const C: i32,
    >(
        self,
        dst: Gl<U, B, D, R, C>,
        idx: Coord<Self>,
    ) {
        unsafe { self.store_ptr(dst.ptr(idx.unit_coord::<-1, 3>())) }
    }

    /// The ortho R→G body to `dst_ptr`: lane `q < 2` writes row `8q + g`, `.x` from an even lane.
    #[inline(always)]
    pub unsafe fn store_ptr<U: Dtype + Convertor<f32>>(self, dst_ptr: *mut U) {
        let laneid = laneid();
        let idx = (laneid % 4) * 8 + laneid / 4;
        if idx < Self::LENGTH {
            let tmp = if laneid % 2 == 0 {
                U::convert(self.data[0][0].0[0])
            } else {
                U::convert(self.data[0][0].0[1])
            };
            unsafe { *dst_ptr.add(idx as usize) = tmp };
        }
    }
}
