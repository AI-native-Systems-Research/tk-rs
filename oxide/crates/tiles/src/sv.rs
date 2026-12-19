//! `sv<T, length>`: a shared vector (TK/types/shared/sv.cuh), its shared-window offset. Its storage
//! rounds up to 128 bytes (sm_90's `num_alloc_elements`), and it is 128-byte aligned.

use core::marker::PhantomData;

use cuda_device::shared::{DynamicSharedArray, cvta_generic_to_shared_u32};
use cuda_device::thread;

use crate::convert::Convertor;
use crate::dtype::{Dtype, aligned_size, tile_row_dim};
use crate::st::Shared;
use crate::sync::WARP;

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
