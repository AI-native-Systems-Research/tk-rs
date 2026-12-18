//! Row and column broadcasts on a row-layout register tile (TK/ops/group/register/tile/maps.cuh):
//! `col_map` (its row-layout, two-operand form; `row_map` is [`crate::maps`]'s) and the wrappers
//! live kernels call, `sub_row`, `mul_row`, `div_row` (over the tile's `col_vec`) and `mul_col`,
//! `broadcast_col` (over its `row_vec`), at warp scope (`warp::`, every live call's) and in f32
//! (every live tile's).
//!
//! TK's `static_assert`s (the vector's layout is the tile's `col_vec_layout` or `row_vec_layout`,
//! its dtype the tile's, its `outer_dim` the tile's `height` or `width`) are the vector's type:
//! [`ColVecOf`] and [`RowVec`] of the tile. `op<float2>` is TK's float2 specialization, `.x` then
//! `.y` through the f32 op (sm_90 has no `f32x2` arithmetic, [`crate::base_ops`]). TK's `dst` may
//! be its `src` (`mul_row(x, x, v)`): `src` is taken by value (the tiles are `Copy`).

use crate::base_ops::{BinaryOp, Copy2, Div, Mul, Sub};
use crate::group::Warp;
use crate::maps::op2;
use crate::rt::{ColVecOf, RowVec, RtFl};
use crate::unroll;

impl Warp {
    /// `col_map<op>(dst, src, col_values)` (row layout): per width `j` and height `i`, each base
    /// tile's `data[k]` (the left 8 columns) with `col_values[j][0]` and `data[k + 2]` (the right
    /// 8) with `col_values[j][1]`, `k` 0 and 1.
    #[inline(always)]
    pub fn col_map<Op: BinaryOp<f32>, const H: usize, const W: usize>(
        dst: &mut RtFl<H, W>,
        src: RtFl<H, W>,
        col_values: RowVec<RtFl<H, W>>,
    ) {
        unroll!(W, |j| {
            unroll!(H, |i| {
                unroll!(RtFl::<H, W>::PACKED_PER_TILE as usize / 2, |k| {
                    dst.tiles[i][j].data[k] =
                        op2::<Op>(src.tiles[i][j].data[k], col_values.data[j][0]);
                    dst.tiles[i][j].data[k + 2] =
                        op2::<Op>(src.tiles[i][j].data[k + 2], col_values.data[j][1]);
                });
            });
        });
    }

    /// `sub_row(dst, src, row_values)`: `row_map<base_ops::sub>`.
    #[inline(always)]
    pub fn sub_row<const H: usize, const W: usize>(
        dst: &mut RtFl<H, W>,
        src: RtFl<H, W>,
        row_values: ColVecOf<RtFl<H, W>>,
    ) {
        Self::row_map::<Sub, H, W>(dst, src, row_values);
    }

    /// `mul_row(dst, src, row_values)`: `row_map<base_ops::mul>`.
    #[inline(always)]
    pub fn mul_row<const H: usize, const W: usize>(
        dst: &mut RtFl<H, W>,
        src: RtFl<H, W>,
        row_values: ColVecOf<RtFl<H, W>>,
    ) {
        Self::row_map::<Mul, H, W>(dst, src, row_values);
    }

    /// `div_row(dst, src, row_values)`: `row_map<base_ops::div>`.
    #[inline(always)]
    pub fn div_row<const H: usize, const W: usize>(
        dst: &mut RtFl<H, W>,
        src: RtFl<H, W>,
        row_values: ColVecOf<RtFl<H, W>>,
    ) {
        Self::row_map::<Div, H, W>(dst, src, row_values);
    }

    /// `mul_col(dst, src, col_values)`: `col_map<base_ops::mul>`.
    #[inline(always)]
    pub fn mul_col<const H: usize, const W: usize>(
        dst: &mut RtFl<H, W>,
        src: RtFl<H, W>,
        col_values: RowVec<RtFl<H, W>>,
    ) {
        Self::col_map::<Mul, H, W>(dst, src, col_values);
    }

    /// `broadcast_col(dst, col_values)`: `col_map<base_ops::copy2>(dst, dst, col_values)`.
    #[inline(always)]
    pub fn broadcast_col<const H: usize, const W: usize>(
        dst: &mut RtFl<H, W>,
        col_values: RowVec<RtFl<H, W>>,
    ) {
        Self::col_map::<Copy2, H, W>(dst, *dst, col_values);
    }
}
