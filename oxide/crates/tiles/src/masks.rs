//! The attention masks: `warp::tril`, `triu`, `right_fill`, `left_fill` and `lower_fill` on a
//! row-layout register tile (TK/ops/group/register/tile/conversions.cuh, "TRIANGULAR FILLS" and
//! "RECTANGULAR FILLS", their `ducks::rt::row_layout` overloads). Each keeps `src`'s element where
//! its row or column passes the test and writes `val` elsewhere; the index is data (a key or query
//! offset), so it is a runtime `i32`, compared signed as TK's `int`s are.
//!
//! maps.cuh also declares a `tril` and a `triu` (through `apply`, over `ducks::rt::all`). For a
//! row-layout tile the call resolves to conversions.cuh's: both templates take the same parameter
//! types, and `row_layout` is `all<T> && …`, so it subsumes `all` and is the more constrained
//! ([temp.func.order]). That is the one ported here, with its `__syncwarp` after each row of base
//! tiles; its `packed_val`, which it computes and never reads, is left out.
//!
//! The masks are `group<N>` members under `KITTENS_CHECK_WARP` (`static_assert(GROUP_WARPS == 1)`),
//! so they are [`Warp`]'s alone, and their `laneid()` is the group's ([`Group::laneid`]).
//!
//! [`Group::laneid`]: crate::group::Group::laneid

use cuda_device::warp;

use crate::dtype::{Bf16, Bf16x2, F32x2};
use crate::group::Warp;
use crate::rt::{Pack, Rt, RtBase};
use crate::unroll;

/// `MASK_ALL` (`__syncwarp()`'s full mask).
const MASK_ALL: u32 = 0xffff_ffff;

/// `RT::packed_per_tile`: every base tile's `data` holds four (`rt_base`'s assert, [`RtBase`]). A
/// literal, for [`unroll!`]: cuda-oxide unrolls only a trip count its MIR importer sees as a constant.
const PACKED_PER_TILE: usize = 4;
const _: () = assert!(RtBase::<f32>::PACKED_PER_THREAD == PACKED_PER_TILE as u32);
const _: () = assert!(RtBase::<Bf16>::PACKED_PER_THREAD == PACKED_PER_TILE as u32);

/// A packed register's two elements, `.x` and `.y` (`float2`, `bf16_2`), which the per-element
/// masks read and write one at a time.
pub trait PackedXy: Pack {
    fn x(p: Self::Packed) -> Self;
    fn y(p: Self::Packed) -> Self;
    fn set_x(p: &mut Self::Packed, v: Self);
    fn set_y(p: &mut Self::Packed, v: Self);
}

impl PackedXy for f32 {
    #[inline(always)]
    fn x(p: F32x2) -> f32 {
        p.0[0]
    }
    #[inline(always)]
    fn y(p: F32x2) -> f32 {
        p.0[1]
    }
    #[inline(always)]
    fn set_x(p: &mut F32x2, v: f32) {
        p.0[0] = v;
    }
    #[inline(always)]
    fn set_y(p: &mut F32x2, v: f32) {
        p.0[1] = v;
    }
}

/// `bf16_2`: `.x` the low half, `.y` the high ([`Bf16x2`]).
impl PackedXy for Bf16 {
    #[inline(always)]
    fn x(p: Bf16x2) -> Bf16 {
        Bf16(p.0 as u16)
    }
    #[inline(always)]
    fn y(p: Bf16x2) -> Bf16 {
        Bf16((p.0 >> 16) as u16)
    }
    #[inline(always)]
    fn set_x(p: &mut Bf16x2, v: Bf16) {
        p.0 = (p.0 & 0xffff_0000) | u32::from(v.0);
    }
    #[inline(always)]
    fn set_y(p: &mut Bf16x2, v: Bf16) {
        p.0 = (p.0 & 0x0000_ffff) | (u32::from(v.0) << 16);
    }
}

/// `src`'s `.x` where `keep_x`, else `val`; likewise `.y`: the `if … else` pair every per-element
/// mask writes. A fill's test (`val` where it holds) is passed as its integer complement.
#[inline(always)]
fn keep_xy<T: PackedXy>(dst: &mut T::Packed, src: T::Packed, keep_x: bool, keep_y: bool, val: T) {
    if keep_x {
        T::set_x(dst, T::x(src));
    } else {
        T::set_x(dst, val);
    }
    if keep_y {
        T::set_y(dst, T::y(src));
    } else {
        T::set_y(dst, val);
    }
}

impl Warp {
    /// `tril(dst, src, diagonal, val)` (row layout): keep column `≤ row + diagonal`.
    #[inline(always)]
    pub fn tril<T: PackedXy, const H: usize, const W: usize>(
        dst: &mut Rt<T, H, W>,
        src: &Rt<T, H, W>,
        diagonal: i32,
        val: T,
    ) {
        unroll!(H, |i| {
            unroll!(W, |j| {
                unroll!(PACKED_PER_TILE, |k| {
                    let global_row_idx = (i as i32 * Rt::<T, H, W>::TILE_SIZE_ROW as i32)
                        + ((k as i32 % 2) * 8)
                        + (Self::laneid() as i32 / 4);
                    let global_col_idx_x = (j as i32 * Rt::<T, H, W>::TILE_SIZE_COL as i32)
                        + ((k as i32 / 2) * 8)
                        + ((Self::laneid() as i32 % 4) * 2);
                    let global_col_idx_y = (j as i32 * Rt::<T, H, W>::TILE_SIZE_COL as i32)
                        + ((k as i32 / 2) * 8)
                        + ((Self::laneid() as i32 % 4) * 2)
                        + 1;
                    keep_xy(
                        &mut dst.tiles[i][j].data[k],
                        src.tiles[i][j].data[k],
                        global_col_idx_x <= global_row_idx + diagonal,
                        global_col_idx_y <= global_row_idx + diagonal,
                        val,
                    );
                });
            });
            warp::sync_mask(MASK_ALL);
        });
    }

    /// `triu(dst, src, diagonal, val)` (row layout): keep column `≥ row + diagonal`.
    #[inline(always)]
    pub fn triu<T: PackedXy, const H: usize, const W: usize>(
        dst: &mut Rt<T, H, W>,
        src: &Rt<T, H, W>,
        diagonal: i32,
        val: T,
    ) {
        unroll!(H, |i| {
            unroll!(W, |j| {
                unroll!(PACKED_PER_TILE, |k| {
                    let global_row_idx = (i as i32 * Rt::<T, H, W>::TILE_SIZE_ROW as i32)
                        + ((k as i32 % 2) * 8)
                        + (Self::laneid() as i32 / 4);
                    let global_col_idx_x = (j as i32 * Rt::<T, H, W>::TILE_SIZE_COL as i32)
                        + ((k as i32 / 2) * 8)
                        + ((Self::laneid() as i32 % 4) * 2);
                    let global_col_idx_y = (j as i32 * Rt::<T, H, W>::TILE_SIZE_COL as i32)
                        + ((k as i32 / 2) * 8)
                        + ((Self::laneid() as i32 % 4) * 2)
                        + 1;
                    keep_xy(
                        &mut dst.tiles[i][j].data[k],
                        src.tiles[i][j].data[k],
                        global_col_idx_x >= global_row_idx + diagonal,
                        global_col_idx_y >= global_row_idx + diagonal,
                        val,
                    );
                });
            });
            warp::sync_mask(MASK_ALL);
        });
    }

    /// `right_fill(dst, src, col_idx, val)` (row layout): `val` at column `≥ col_idx`; returns at
    /// once (`dst` untouched) when `col_idx` is past the last column.
    #[inline(always)]
    pub fn right_fill<T: PackedXy, const H: usize, const W: usize>(
        dst: &mut Rt<T, H, W>,
        src: &Rt<T, H, W>,
        col_idx: i32,
        val: T,
    ) {
        if col_idx >= Rt::<T, H, W>::COLS as i32 {
            return;
        }
        unroll!(H, |i| {
            unroll!(W, |j| {
                unroll!(PACKED_PER_TILE, |k| {
                    let col_idx_x = (j as i32 * Rt::<T, H, W>::TILE_SIZE_COL as i32)
                        + ((k as i32 / 2) * 8)
                        + ((Self::laneid() as i32 % 4) * 2);
                    let col_idx_y = (j as i32 * Rt::<T, H, W>::TILE_SIZE_COL as i32)
                        + ((k as i32 / 2) * 8)
                        + ((Self::laneid() as i32 % 4) * 2)
                        + 1;
                    keep_xy(
                        &mut dst.tiles[i][j].data[k],
                        src.tiles[i][j].data[k],
                        col_idx_x < col_idx,
                        col_idx_y < col_idx,
                        val,
                    );
                });
            });
        });
    }

    /// `left_fill(dst, src, col_idx, val)` (row layout): `val` at column `< col_idx`; returns at
    /// once (`dst` untouched) when `col_idx ≤ 0`.
    #[inline(always)]
    pub fn left_fill<T: PackedXy, const H: usize, const W: usize>(
        dst: &mut Rt<T, H, W>,
        src: &Rt<T, H, W>,
        col_idx: i32,
        val: T,
    ) {
        if col_idx <= 0 {
            return;
        }
        unroll!(H, |i| {
            unroll!(W, |j| {
                unroll!(PACKED_PER_TILE, |k| {
                    let col_idx_x = (j as i32 * Rt::<T, H, W>::TILE_SIZE_COL as i32)
                        + ((k as i32 / 2) * 8)
                        + ((Self::laneid() as i32 % 4) * 2);
                    let col_idx_y = (j as i32 * Rt::<T, H, W>::TILE_SIZE_COL as i32)
                        + ((k as i32 / 2) * 8)
                        + ((Self::laneid() as i32 % 4) * 2)
                        + 1;
                    keep_xy(
                        &mut dst.tiles[i][j].data[k],
                        src.tiles[i][j].data[k],
                        col_idx_x >= col_idx,
                        col_idx_y >= col_idx,
                        val,
                    );
                });
            });
        });
    }

    /// `lower_fill(dst, src, row_idx, val)` (row layout): `pack(val)` in each packed register of a
    /// row `≥ row_idx`; returns at once (`dst` untouched) when `row_idx` is past the last row.
    #[inline(always)]
    pub fn lower_fill<T: Pack, const H: usize, const W: usize>(
        dst: &mut Rt<T, H, W>,
        src: &Rt<T, H, W>,
        row_idx: i32,
        val: T,
    ) {
        if row_idx >= Rt::<T, H, W>::ROWS as i32 {
            return;
        }
        let packed_val = T::pack(val);

        unroll!(H, |i| {
            unroll!(W, |j| {
                unroll!(PACKED_PER_TILE, |k| {
                    let thread_row = (i as i32 * Rt::<T, H, W>::TILE_SIZE_ROW as i32)
                        + ((k as i32 % 2) * 8)
                        + (Self::laneid() as i32 / 4);
                    if thread_row >= row_idx {
                        dst.tiles[i][j].data[k] = packed_val;
                    } else {
                        dst.tiles[i][j].data[k] = src.tiles[i][j].data[k];
                    }
                });
            });
        });
    }
}
