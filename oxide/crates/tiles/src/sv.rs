//! `sv<T, length>`: a shared vector (TK/types/shared/sv.cuh), its shared-window offset. Its storage
//! rounds up to 128 bytes (sm_90's `num_alloc_elements`), and it is 128-byte aligned. A group moves
//! one to and from a `gl` without a descriptor (TK/ops/group/memory/vec/global_to_shared.cuh's
//! `load` and `store`, [`Group::load_sv`], [`Group::store_sv`]), 16 bytes at a time, and zeroes one
//! (TK/ops/group/shared/vec/maps.cuh's `zero`, [`Group::zero_sv`]).

use core::marker::PhantomData;

use cuda_device::shared::{DynamicSharedArray, cvta_generic_to_shared_u32};
use cuda_device::thread;

use crate::base_ops::{ConstOp, Zero};
use crate::convert::Convertor;
use crate::dtype::{Dtype, aligned_size, tile_row_dim};
use crate::gl::{Coord, Gl};
use crate::group::Group;
use crate::st::Shared;
use crate::sync::WARP;
use crate::unroll;
use crate::util::float4;

/// `sv<T, L>`.
#[derive(Clone, Copy)]
pub struct Sv<T: Dtype, const L: u32> {
    pub base: u32,
    _t: PhantomData<T>,
}

/// `sv_bf<L>`.
pub type SvBf<const L: u32> = Sv<crate::dtype::Bf16, L>;
/// `sv_fl<L>`.
pub type SvFl<const L: u32> = Sv<f32, L>;
/// `sv_fp8e4m3<L>`.
pub type SvFp8e4m3<const L: u32> = Sv<crate::dtype::Fp8e4m3, L>;

impl<T: Dtype, const L: u32> Sv<T, L> {
    const SHAPE: bool = {
        assert!(
            L > 0 && L % tile_row_dim::<T>() == 0,
            "Length must be divisible by the tile dimension"
        );
        true
    };
    pub const LENGTH: u32 = if Self::SHAPE { L } else { 0 };
    /// `tiles`: the length in 16-element subtiles.
    pub const TILES: u32 = Self::LENGTH / tile_row_dim::<T>();
    /// `num_alloc_elements`: the length rounded up to whole 128-byte lines.
    pub const NUM_ALLOC_ELEMENTS: u32 = (Self::LENGTH * T::BYTES).div_ceil(128) * (128 / T::BYTES);
    /// `sv_tma_dim1<SV>` (`find_vector_divider`): the largest multiple of 16 up to 256 that divides
    /// the length, and, for a vector of 256 or more elements, spans whole 128-byte lines; a TMA
    /// box's inner dimension holds at most 256 elements, so a longer vector moves in pieces of it.
    pub const TMA_DIM1: u32 = {
        let mut d = 16;
        let mut found = 16;
        while d > 1 {
            if Self::LENGTH % (16 * d) == 0
                && (Self::LENGTH < 256 || (16 * d * T::BYTES) % 128 == 0)
            {
                found = 16 * d;
                break;
            }
            d -= 1;
        }
        found
    };
    /// `sv_tma_dim2<SV>`: the pieces.
    pub const TMA_DIM2: u32 = Self::LENGTH / Self::TMA_DIM1;
    /// `sizeof(sv)`: `data[num_alloc_elements]`, 128-byte aligned.
    pub const BYTES: u32 = aligned_size(Self::NUM_ALLOC_ELEMENTS * T::BYTES);

    /// Element `i`'s shared offset (`&data[i]`).
    #[inline(always)]
    pub fn idx(self, i: u32) -> u32 {
        self.base + T::BYTES * i
    }

    /// `&data[i]` as a generic pointer, for TK's plain element accesses (`dst[i] = …`). The shared
    /// window is one contiguous generic range, so an offset's generic address is the dynamic
    /// window's generic base plus the two offsets' difference.
    #[inline(always)]
    pub fn ptr(self, i: u32) -> *mut T {
        let anchor = DynamicSharedArray::<u8, 16>::get_raw();
        let start = unsafe { cvta_generic_to_shared_u32(anchor) };
        anchor
            .wrapping_offset(self.idx(i).wrapping_sub(start) as i32 as isize)
            .cast()
    }

    /// `subvec<SL>(idx)`: the `idx`-th `SL`-element piece, as its own vector.
    #[inline(always)]
    pub fn subvec<const SL: u32>(self, idx: u32) -> Sv<T, SL> {
        Sv {
            base: self.base + T::BYTES * idx * Sv::<T, SL>::LENGTH,
            _t: PhantomData,
        }
    }
}

impl<T: Dtype, const L: u32> Shared for Sv<T, L> {
    const BYTES: u32 = Sv::<T, L>::BYTES;
    #[inline(always)]
    fn at(base: u32) -> Self {
        Self {
            base,
            _t: PhantomData,
        }
    }
}

impl<const GROUP_WARPS: u32> Group<GROUP_WARPS> {
    /// `load(SV &dst, const GL &src, const COORD &idx)`: the group's lanes in turn move `src`'s
    /// vector at `idx` into `dst`, a `float4` each (`move<float4>::ldg`, then `sts`). The bytes move
    /// as they are, whatever the element type.
    #[inline(always)]
    pub unsafe fn load_sv<
        T: Dtype,
        U: Dtype,
        const L: u32,
        const B: i32,
        const D: i32,
        const R: i32,
        const C: i32,
    >(
        dst: Sv<T, L>,
        src: Gl<U, B, D, R, C>,
        idx: Coord<Sv<T, L>>,
    ) {
        let elem_per_transfer = 16 / T::BYTES;
        let total_calls = Sv::<T, L>::LENGTH / elem_per_transfer; // guaranteed to divide
        let src_ptr = src.ptr(idx.unit_coord::<-1, 3>());
        let dst_ptr = dst.idx(0);
        // `#pragma unroll` over `for (i = laneid; i < total_calls; i += GROUP_THREADS)`: the
        // constant upper bound of passes, each guarded by the loop's own condition.
        unroll!(
            const { (Sv::<T, L>::LENGTH / (16 / T::BYTES)).div_ceil(Self::GROUP_THREADS) },
            |pass| {
                let i = Self::laneid() + pass * Self::GROUP_THREADS;
                if i < total_calls && i * elem_per_transfer < Sv::<T, L>::LENGTH {
                    let at = src_ptr.wrapping_add((i * elem_per_transfer) as usize);
                    let tmp = unsafe { float4::ldg(at as *const [f32; 4]) };
                    unsafe { float4::sts(dst_ptr + T::BYTES * i * elem_per_transfer, tmp) };
                }
            }
        );
    }

    /// `store(GL &dst, const SV &src, const COORD &idx)`: `load_sv`'s mirror, `move<float4>::lds`
    /// then `stg`.
    #[inline(always)]
    pub unsafe fn store_sv<
        T: Dtype,
        U: Dtype,
        const L: u32,
        const B: i32,
        const D: i32,
        const R: i32,
        const C: i32,
    >(
        dst: Gl<U, B, D, R, C>,
        src: Sv<T, L>,
        idx: Coord<Sv<T, L>>,
    ) {
        let elem_per_transfer = 16 / T::BYTES;
        let total_calls = Sv::<T, L>::LENGTH / elem_per_transfer; // guaranteed to divide
        let dst_ptr = dst.ptr(idx.unit_coord::<-1, 3>());
        let src_ptr = src.idx(0);
        // `#pragma unroll`, as in `load_sv`.
        unroll!(
            const { (Sv::<T, L>::LENGTH / (16 / T::BYTES)).div_ceil(Self::GROUP_THREADS) },
            |pass| {
                let i = Self::laneid() + pass * Self::GROUP_THREADS;
                if i < total_calls && i * elem_per_transfer < Sv::<T, L>::LENGTH {
                    let tmp = unsafe { float4::lds(src_ptr + T::BYTES * i * elem_per_transfer) };
                    let at = dst_ptr.wrapping_add((i * elem_per_transfer) as usize);
                    unsafe { float4::stg(at as *mut [f32; 4], tmp) };
                }
            }
        );
    }

    /// `zero(T &dst)` (TK/ops/group/shared/vec/maps.cuh): `unary_op<base_ops::zero>(dst, dst)`,
    /// whose `#pragma unroll` loop gives lane `cur` the elements `cur`, `cur + GROUP_THREADS`, …
    /// below `length` (the allocation's padding is not written). The const op reads no element.
    #[inline(always)]
    pub unsafe fn zero_sv<T: Dtype, const L: u32>(dst: Sv<T, L>)
    where
        Zero: ConstOp<T>,
    {
        unroll!(
            const { Sv::<T, L>::LENGTH.div_ceil(Self::GROUP_THREADS) },
            |pass| {
                let cur = Self::laneid() + pass * Self::GROUP_THREADS;
                if cur < Sv::<T, L>::LENGTH {
                    unsafe { *dst.ptr(cur) = Zero::op() };
                }
            }
        );
    }
}

/// `warp::` on shared vectors.
pub mod warp {
    use super::*;

    /// `warp::copy(dst, src)` (TK/ops/group/shared/vec/conversions.cuh): lane `l` converts
    /// elements `l`, `l + 32`, … through `convertor<SV1::dtype, SV2::dtype>`. One `L`: TK's
    /// `static_assert` on the lengths.
    #[inline(always)]
    pub unsafe fn copy<T: Dtype + Convertor<U>, U: Dtype, const L: u32>(
        dst: Sv<T, L>,
        src: Sv<U, L>,
    ) {
        let mut i = thread::threadIdx_x() % WARP;
        while i < Sv::<T, L>::LENGTH {
            unsafe { *dst.ptr(i) = T::convert(*src.ptr(i)) };
            i += WARP;
        }
    }
}
