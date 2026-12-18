//! Reductions at warp scope, as [`Warp`]'s associated functions in TK's argument order: a register
//! vector to one value (TK/ops/group/register/vec/reductions.cuh, the warp shuffle), and a
//! row-layout register tile's rows to its column vector (TK/ops/group/register/tile/reductions.cuh)
//! for any shape.
//!
//! TK's two-operand form (`max(dst, v)`, `row_max(acc, src)`) is `reset`; its three-operand form
//! (`max(dst, v, src_accum)`, `row_max(acc, src, src_accum)`) folds `src_accum` in, here the
//! `_onto` functions (Rust has no overloading). A vector's reductions take TK's out-parameter
//! names (`max_val`, `min_val`, `sum_val`): `Warp::max` and `Warp::min` are the elementwise maps
//! ([`crate::maps`]).

use cuda_device::{thread, warp};

use crate::base_ops::{BinaryOp, Max, Min, Sum};
use crate::group::Warp;
use crate::rt::{ColVecOf, RtFl};
use crate::rv::{Rv, RvOrtho};
use crate::sync::WARP;
use crate::unroll;

/// `kittens::MASK_ALL`.
const MASK_ALL: u32 = 0xffff_ffff;

/// An f32 register vector TK reduces to one value.
pub trait Reduce: Copy {
    /// `reduce<op, RV, reset>`'s value before lane 0's broadcast is written to `dst_accum`.
    fn reduce<Op: BinaryOp<f32>, const RESET: bool>(src: Self, src_accum: f32) -> f32;
}

/// The naive branch: lane `l` folds its held elements in order, the warp folds down by 16 (when
/// `L > 16`), 8, 4, 2 and 1, lane 0 folds `src_accum` unless `RESET`, and broadcasts.
impl<const L: u32, const OUTER: usize> Reduce for Rv<f32, L, OUTER> {
    #[inline(always)]
    fn reduce<Op: BinaryOp<f32>, const RESET: bool>(src: Self, src_accum: f32) -> f32 {
        let laneid = thread::threadIdx_x() % WARP;
        let mut accum = src.data[0];
        unroll!(OUTER - 1, |ii| {
            let i = ii + 1;
            if i < Self::OUTER_DIM as usize - 1 || i as u32 * 16 * 2 + laneid < Self::LENGTH {
                accum = Op::op(accum, src.data[i]);
            }
        });
        if Self::LENGTH > 16 {
            accum = Op::op(accum, warp::shuffle_down_f32_sync(MASK_ALL, accum, 16));
        }
        accum = Op::op(accum, warp::shuffle_down_f32_sync(MASK_ALL, accum, 8));
        accum = Op::op(accum, warp::shuffle_down_f32_sync(MASK_ALL, accum, 4));
        accum = Op::op(accum, warp::shuffle_down_f32_sync(MASK_ALL, accum, 2));
        accum = Op::op(accum, warp::shuffle_down_f32_sync(MASK_ALL, accum, 1));
        if !RESET {
            accum = Op::op(accum, src_accum);
        }
        warp::shuffle_f32_sync(MASK_ALL, accum, 0)
    }
}

/// The ortho branch: `data[0][0].x` with `.y`, then each further tile's `.x` and `.y`, the warp
/// folded down by 16, 8 and 4 (the rows' 8 values, replicated over each quad), `src_accum` unless
/// `RESET`, then lane 0's broadcast.
impl<const TILES: usize> Reduce for RvOrtho<f32, TILES> {
    #[inline(always)]
    fn reduce<Op: BinaryOp<f32>, const RESET: bool>(src: Self, src_accum: f32) -> f32 {
        let [x, y] = src.data[0][0].0;
        let mut accum = Op::op(x, y);
        unroll!(TILES - 1, |ii| {
            let [x, y] = src.data[ii + 1][0].0;
            accum = Op::op(accum, x);
            accum = Op::op(accum, y);
        });
        accum = Op::op(accum, warp::shuffle_down_f32_sync(MASK_ALL, accum, 16));
        accum = Op::op(accum, warp::shuffle_down_f32_sync(MASK_ALL, accum, 8));
        accum = Op::op(accum, warp::shuffle_down_f32_sync(MASK_ALL, accum, 4));
        if !RESET {
            accum = Op::op(accum, src_accum);
        }
        warp::shuffle_f32_sync(MASK_ALL, accum, 0)
    }
}

impl Warp {
    /// `reduce<op, RV, reset>(dst_accum, src, src_accum)`.
    #[inline(always)]
    pub fn reduce<Op: BinaryOp<f32>, const RESET: bool, V: Reduce>(
        dst_accum: &mut f32,
        src: V,
        src_accum: f32,
    ) {
        *dst_accum = V::reduce::<Op, RESET>(src, src_accum);
    }

    /// `max(max_val, src)`.
    #[inline(always)]
    pub fn max_val<V: Reduce>(max_val: &mut f32, src: V) {
        Self::reduce::<Max, true, V>(max_val, src, 0.0);
    }
    /// `min(min_val, src)`.
    #[inline(always)]
    pub fn min_val<V: Reduce>(min_val: &mut f32, src: V) {
        Self::reduce::<Min, true, V>(min_val, src, 0.0);
    }
    /// `sum(sum_val, src)`.
    #[inline(always)]
    pub fn sum_val<V: Reduce>(sum_val: &mut f32, src: V) {
        Self::reduce::<Sum, true, V>(sum_val, src, 0.0);
    }
    /// `max(max_val, src, src_accum)`.
    #[inline(always)]
    pub fn max_val_onto<V: Reduce>(max_val: &mut f32, src: V, src_accum: f32) {
        Self::reduce::<Max, false, V>(max_val, src, src_accum);
    }
    /// `min(min_val, src, src_accum)`.
    #[inline(always)]
    pub fn min_val_onto<V: Reduce>(min_val: &mut f32, src: V, src_accum: f32) {
        Self::reduce::<Min, false, V>(min_val, src, src_accum);
    }
    /// `sum(sum_val, src, src_accum)`.
    #[inline(always)]
    pub fn sum_val_onto<V: Reduce>(sum_val: &mut f32, src: V, src_accum: f32) {
        Self::reduce::<Sum, false, V>(sum_val, src, src_accum);
    }

    /// `row_reduce<op, V, T, reset>(row_accum, src, src_accum)` (row layout): per height `i`,
    /// base tile 0's `data[0]` with `data[2]` (top row) and `data[1]` with `data[3]` (bottom),
    /// then each further base tile's `data[k]`, `data[k + 1]` for `k` 0 and 2, each a `float2` op
    /// per component; each row's `.x` with its `.y`; the quad's shuffles xor 2 and xor 1, own
    /// operand first; and `src_accum` first unless `RESET`.
    #[inline(always)]
    pub fn row_reduce<Op: BinaryOp<f32>, const RESET: bool, const H: usize, const W: usize>(
        row_accum: &mut ColVecOf<RtFl<H, W>>,
        src: RtFl<H, W>,
        src_accum: ColVecOf<RtFl<H, W>>,
    ) {
        unroll!(H, |i| {
            // `data[k]` of base tile `j`, component `e`.
            let d = |j: usize, k: usize, e: usize| src.tiles[i][j].data[k].0[e];
            let mut top = [
                Op::op(d(0, 0, 0), d(0, 2, 0)),
                Op::op(d(0, 0, 1), d(0, 2, 1)),
            ];
            let mut bottom = [
                Op::op(d(0, 1, 0), d(0, 3, 0)),
                Op::op(d(0, 1, 1), d(0, 3, 1)),
            ];
            unroll!(W - 1, |jj| {
                unroll!(RtFl::<H, W>::PACKED_PER_TILE as usize / 2, |kk| {
                    let (j, k) = (jj + 1, 2 * kk);
                    unroll!(2, |e| {
                        top[e] = Op::op(top[e], d(j, k, e));
                        bottom[e] = Op::op(bottom[e], d(j, k + 1, e));
                    });
                });
            });
            let mut x = Op::op(top[0], top[1]);
            let mut y = Op::op(bottom[0], bottom[1]);
            x = Op::op(x, warp::shuffle_xor_f32_sync(MASK_ALL, x, 2));
            y = Op::op(y, warp::shuffle_xor_f32_sync(MASK_ALL, y, 2));
            x = Op::op(x, warp::shuffle_xor_f32_sync(MASK_ALL, x, 1));
            y = Op::op(y, warp::shuffle_xor_f32_sync(MASK_ALL, y, 1));
            if !RESET {
                let [ax, ay] = src_accum.data[i][0].0;
                x = Op::op(ax, x);
                y = Op::op(ay, y);
            }
            row_accum.data[i][0].0 = [x, y];
        });
    }

    /// `row_max(row_accum, src)`.
    #[inline(always)]
    pub fn row_max<const H: usize, const W: usize>(
        row_accum: &mut ColVecOf<RtFl<H, W>>,
        src: RtFl<H, W>,
    ) {
        Self::row_reduce::<Max, true, H, W>(row_accum, src, RvOrtho::new());
    }
    /// `row_sum(row_accum, src)`.
    #[inline(always)]
    pub fn row_sum<const H: usize, const W: usize>(
        row_accum: &mut ColVecOf<RtFl<H, W>>,
        src: RtFl<H, W>,
    ) {
        Self::row_reduce::<Sum, true, H, W>(row_accum, src, RvOrtho::new());
    }
    /// `row_max(row_accum, src, src_accum)`.
    #[inline(always)]
    pub fn row_max_onto<const H: usize, const W: usize>(
        row_accum: &mut ColVecOf<RtFl<H, W>>,
        src: RtFl<H, W>,
        src_accum: ColVecOf<RtFl<H, W>>,
    ) {
        Self::row_reduce::<Max, false, H, W>(row_accum, src, src_accum);
    }
    /// `row_sum(row_accum, src, src_accum)`.
    #[inline(always)]
    pub fn row_sum_onto<const H: usize, const W: usize>(
        row_accum: &mut ColVecOf<RtFl<H, W>>,
        src: RtFl<H, W>,
        src_accum: ColVecOf<RtFl<H, W>>,
    ) {
        Self::row_reduce::<Sum, false, H, W>(row_accum, src, src_accum);
    }
}
