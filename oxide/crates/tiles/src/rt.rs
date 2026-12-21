//! `rt<T, rows, cols, row>`: a warp's register tile (TK/types/register/rt_base.cuh, rt.cuh), row
//! layout only (no live kernel holds a `col` tile). A tile is `height × width` base tiles of
//! `TILE_ROW_DIM<T> × TILE_COL_DIM<T>` (16 × 16, or 16 × 32 for e4m3), each four packed registers a
//! lane (`float2`, `bf16_2` or `fp8e4m3_4`). In a base tile lane `l`, `g = l / 4`, `q = l % 4`,
//! holds `data[k]` = row `g + 8(k % 2)`, the packed columns from `(k / 2)·(cols / 2) + pack·q`.
//!
//! The shape's const generics are the height and width in base tiles (TK's `tiles[height][width]`
//! storage): stable Rust cannot size an array by `rows / 16`, so `ROWS` and `COLS` are derived
//! (`RtFl<1, 4>` is TK's `rt_fl<16, 64>`, `RtFp8e4m3<1, 2>` its `rt_fp8e4m3<16, 64>`).
//! A tile's maps are [`crate::maps`]'s, its row reductions [`crate::reductions`]'.

use core::marker::PhantomData;

use crate::dtype::{Bf16, Bf16x2, Dtype, F32x2, Fp8e4m3, Fp8e4m3x4, tile_col_dim, tile_row_dim};
use crate::gl::{CoordBase, Kind};
use crate::rv::{RvAlign, RvOrtho};

/// An element a register tile holds: `packing<T>::packed_type`, how many elements it packs
/// (`packing<T2>::num()`), and its all-zero bits (a declared tile's initial value; TK leaves it
/// indeterminate, and every use writes it first).
pub trait RtDtype: Dtype {
    type Packed: Copy;
    const PACK: u32;
    const PACKED_ZERO: Self::Packed;
}

impl RtDtype for f32 {
    type Packed = F32x2;
    const PACK: u32 = 2;
    const PACKED_ZERO: F32x2 = F32x2([0.0; 2]);
}
impl RtDtype for Bf16 {
    type Packed = Bf16x2;
    const PACK: u32 = 2;
    const PACKED_ZERO: Bf16x2 = Bf16x2(0);
}
impl RtDtype for Fp8e4m3 {
    type Packed = Fp8e4m3x4;
    const PACK: u32 = 4;
    const PACKED_ZERO: Fp8e4m3x4 = Fp8e4m3x4(0);
}

/// `packing<T>::pack(value)`: `value` in every element. `fp8e4m3` has no `pack`, so an e4m3 tile
/// has no fill.
pub trait Pack: RtDtype {
    fn pack(v: Self) -> Self::Packed;
}
impl Pack for f32 {
    #[inline(always)]
    fn pack(v: f32) -> F32x2 {
        F32x2([v, v])
    }
}
impl Pack for Bf16 {
    #[inline(always)]
    fn pack(v: Bf16) -> Bf16x2 {
        Bf16x2(u32::from(v.0) | (u32::from(v.0) << 16))
    }
}

/// `rt_base<T, row>`: one base tile's registers.
#[derive(Clone, Copy)]
pub struct RtBase<T: RtDtype> {
    pub data: [T::Packed; 4],
}

impl<T: RtDtype> RtBase<T> {
    /// `rt_base`'s `static_assert`s, and its storage: `packed_per_thread` is 4 for every sm_90
    /// type, the length `data` is declared with.
    const SHAPE: bool = {
        assert!(
            Self::PACKED_PER_THREAD == 4,
            "rt_base holds four packed registers a lane"
        );
        true
    };
    pub const TILE_SIZE_ROW: u32 = tile_row_dim::<T>();
    pub const TILE_SIZE_COL: u32 = tile_col_dim::<T>();
    pub const NUM_ELEMENTS: u32 = Self::TILE_SIZE_ROW * Self::TILE_SIZE_COL;
    pub const ELEMENTS_PER_THREAD: u32 = Self::NUM_ELEMENTS / 32;
    pub const PACKED_PER_THREAD: u32 = Self::ELEMENTS_PER_THREAD / T::PACK;

    #[inline(always)]
    const fn zero() -> Self {
        let _ = Self::SHAPE;
        Self {
            data: [T::PACKED_ZERO; 4],
        }
    }
}

/// `rt<T, H·16, W·TILE_COL_DIM<T>, row>`.
#[derive(Clone, Copy)]
pub struct Rt<T: RtDtype, const H: usize, const W: usize> {
    pub tiles: [[RtBase<T>; W]; H],
}

/// `rt_fl<H·16, W·16>`.
pub type RtFl<const H: usize, const W: usize> = Rt<f32, H, W>;
/// `rt_bf<H·16, W·16>`.
pub type RtBf<const H: usize, const W: usize> = Rt<Bf16, H, W>;
/// `rt_fp8e4m3<H·16, W·32>`.
pub type RtFp8e4m3<const H: usize, const W: usize> = Rt<Fp8e4m3, H, W>;
/// `rt_fl<16, 32>`: one warp's slice of a warpgroup's m64n32 WGMMA accumulator (the spike's).
pub type RtFl16x32 = RtFl<1, 2>;

impl<T: RtDtype, const H: usize, const W: usize> Rt<T, H, W> {
    const SHAPE: bool = {
        assert!(H > 0 && W > 0, "an rt has rows and columns");
        true
    };
    pub const HEIGHT: u32 = if Self::SHAPE { H as u32 } else { 0 };
    pub const WIDTH: u32 = W as u32;
    pub const TILE_SIZE_ROW: u32 = RtBase::<T>::TILE_SIZE_ROW;
    pub const TILE_SIZE_COL: u32 = RtBase::<T>::TILE_SIZE_COL;
    pub const ROWS: u32 = Self::HEIGHT * Self::TILE_SIZE_ROW;
    pub const COLS: u32 = Self::WIDTH * Self::TILE_SIZE_COL;
    pub const NUM_ELEMENTS: u32 = RtBase::<T>::NUM_ELEMENTS * Self::WIDTH * Self::HEIGHT;
    pub const ELEMENTS_PER_THREAD: u32 =
        RtBase::<T>::ELEMENTS_PER_THREAD * Self::WIDTH * Self::HEIGHT;
    pub const PACKED_PER_THREAD: u32 = RtBase::<T>::PACKED_PER_THREAD * Self::WIDTH * Self::HEIGHT;
    pub const PACKED_PER_TILE: u32 = RtBase::<T>::PACKED_PER_THREAD;

    /// `rt<…> x;`: a declared tile (all-zero bits; see [`RtDtype`]).
    #[inline(always)]
    pub const fn new() -> Self {
        let _ = Self::SHAPE;
        Self {
            tiles: [[RtBase::zero(); W]; H],
        }
    }
}

impl<T: Pack, const H: usize, const W: usize> Rt<T, H, W> {
    /// `operator=(const T &value)`: `pack(value)` into every register.
    #[inline(always)]
    pub fn fill(&mut self, value: T) {
        let value2 = T::pack(value);
        self.tiles = [[RtBase { data: [value2; 4] }; W]; H];
    }
}

/// `rt::row_vec` and `rt::col_vec`: `rv<T, cols, align>` and `rv<T, rows, ortho>` (a row-layout
/// tile's `row_vec_layout` and `col_vec_layout`); TK's `row_vec<RT>`, `col_vec<RT>`.
pub trait RtVecs {
    type RowVec;
    type ColVec;
}
impl<T: RtDtype, const H: usize, const W: usize> RtVecs for Rt<T, H, W> {
    type RowVec = RvAlign<T, W>;
    type ColVec = RvOrtho<T, H>;
}
/// `row_vec<RT>`.
pub type RowVec<RT> = <RT as RtVecs>::RowVec;
/// `col_vec<RT>`.
pub type ColVecOf<RT> = <RT as RtVecs>::ColVec;

/// A group's register tile as a coordinate's unit (`coord<rt<T, GROUP_WARPS·rows, cols>>`, the
/// global ↔ register moves' default `COORD`): one step covers the group's stacked tiles.
#[derive(Clone, Copy)]
pub struct GroupRt<T: RtDtype, const H: usize, const W: usize, const GROUP_WARPS: u32>(
    PhantomData<T>,
);

impl<T: RtDtype, const H: usize, const W: usize, const GROUP_WARPS: u32> CoordBase
    for GroupRt<T, H, W, GROUP_WARPS>
{
    const KIND: Kind = Kind::Tile;
    const ROWS: u32 = GROUP_WARPS * Rt::<T, H, W>::ROWS;
    const COLS: u32 = Rt::<T, H, W>::COLS;
}
