//! Elementwise maps on register vectors (TK/ops/group/register/vec/maps.cuh) and on row-layout
//! register tiles (TK/ops/group/register/tile/maps.cuh), at warp scope (`warp::`,
//! `GROUP_WARPS = 1`: the only scope a live kernel maps at), as [`Warp`]'s associated functions in
//! TK's argument order: `Warp::mul(&mut dst, lhs, rhs)` is `warp::mul(dst, lhs, rhs)`.
//!
//! [`Map`] holds TK's loops, once per type: `unary_op` (a tile's `unary_map`), `bin_op` with a
//! second operand (a tile's `bin_map`) and with a scalar `param`, and a const op's fill. The
//! wrappers (`zero` … `div`) are written once for every type; a binary wrapper takes a whole
//! operand or a scalar, TK's overload, through [`Rhs`]. Every loop runs over all of a type's
//! registers, as TK's does, a naive vector's unheld half slot included. The sources are taken by
//! value (the types are `Copy`), so TK's in-place `mul(x, x, y)` copies first:
//! `let s = x; Warp::mul(&mut x, s, y)`.
//!
//! The types: the naive [`Rv`] of any element, and in f32 the ortho [`RvOrtho`] (a tile's
//! `col_vec`) and the row-layout [`RtFl`] of any shape. A packed `float2` op is TK's two unpacked
//! ops, `.x` then `.y` ([`crate::base_ops`]).

use cuda_device::thread;

use crate::base_ops::{
    Abs, BinaryOp, ConstOp, Div, Exp, Exp2, Max, Min, Mul, NegInfty, One, PosInfty, Sub, Sum,
    TernaryOp, UnaryOp, Zero,
};
use crate::dtype::{Dtype, F32x2};
use crate::group::Warp;
use crate::rt::{ColVecOf, RtFl};
use crate::rv::{Rv, RvOrtho};
use crate::sync::WARP;
use crate::unroll;

/// `::kittens::laneid()`.
#[inline(always)]
fn laneid() -> i32 {
    (thread::threadIdx_x() % WARP) as i32
}

/// A register type TK maps elementwise; `T` its unpacked element.
pub trait Map: Copy {
    type T: Copy;

    /// `unary_op<op>(dst, dst)` for a const op, which reads no element.
    fn fill<Op: ConstOp<Self::T>>(dst: &mut Self);
    /// `unary_op<op>(dst, src)` (a tile's `unary_map`).
    fn unary_op<Op: UnaryOp<Self::T>>(dst: &mut Self, src: Self);
    /// `bin_op<op>(dst, lhs, rhs)` (a tile's `bin_map`).
    fn bin_op<Op: BinaryOp<Self::T>>(dst: &mut Self, lhs: Self, rhs: Self);
    /// `bin_op<op>(dst, src, param)` (a tile's `bin_map`); a packed type packs `param` first.
    fn bin_op_scalar<Op: BinaryOp<Self::T>>(dst: &mut Self, src: Self, param: Self::T);
}

/// A vector, whose maps TK names `unary_op` and `bin_op`.
pub trait RvMap: Map {}
impl<T: Dtype, const L: u32, const OUTER: usize> RvMap for Rv<T, L, OUTER> {}
impl<const TILES: usize> RvMap for RvOrtho<f32, TILES> {}

/// A binary wrapper's `rhs`: the whole operand (`bin_op(dst, lhs, rhs)`) or a scalar
/// (`bin_op(dst, src, param)`), TK's overload resolution.
pub trait Rhs<M: Map> {
    fn bin_op<Op: BinaryOp<M::T>>(dst: &mut M, lhs: M, rhs: Self);
}
impl<M: Map> Rhs<M> for M {
    #[inline(always)]
    fn bin_op<Op: BinaryOp<M::T>>(dst: &mut M, lhs: M, rhs: M) {
        M::bin_op::<Op>(dst, lhs, rhs);
    }
}
impl<M: Map<T = f32>> Rhs<M> for f32 {
    #[inline(always)]
    fn bin_op<Op: BinaryOp<f32>>(dst: &mut M, lhs: M, rhs: f32) {
        M::bin_op_scalar::<Op>(dst, lhs, rhs);
    }
}
impl<M: Map<T = i32>> Rhs<M> for i32 {
    #[inline(always)]
    fn bin_op<Op: BinaryOp<i32>>(dst: &mut M, lhs: M, rhs: i32) {
        M::bin_op_scalar::<Op>(dst, lhs, rhs);
    }
}

/// `apply(dst, src, lambda)`: `lambda(index, element)` per element, the index a vector's element
/// index or a tile's `(row, col)`.
pub trait Apply: Map {
    type Idx;
    fn apply<F: Fn(Self::Idx, Self::T) -> Self::T>(dst: &mut Self, src: Self, lambda: F);
}

impl Warp {
    /// `unary_op<op>(dst, src)` on a vector.
    #[inline(always)]
    pub fn unary_op<Op: UnaryOp<M::T>, M: RvMap>(dst: &mut M, src: M) {
        M::unary_op::<Op>(dst, src);
    }
    /// `bin_op<op>(dst, lhs, rhs)` on a vector, `rhs` a vector or a scalar.
    #[inline(always)]
    pub fn bin_op<Op: BinaryOp<M::T>, M: RvMap, R: Rhs<M>>(dst: &mut M, lhs: M, rhs: R) {
        R::bin_op::<Op>(dst, lhs, rhs);
    }
    /// `unary_map<op>(dst, src)` on a tile.
    #[inline(always)]
    pub fn unary_map<Op: UnaryOp<f32>, const H: usize, const W: usize>(
        dst: &mut RtFl<H, W>,
        src: RtFl<H, W>,
    ) {
        <RtFl<H, W>>::unary_op::<Op>(dst, src);
    }
    /// `bin_map<op>(dst, lhs, rhs)` on a tile, `rhs` a tile or a scalar.
    #[inline(always)]
    pub fn bin_map<Op: BinaryOp<f32>, R: Rhs<RtFl<H, W>>, const H: usize, const W: usize>(
        dst: &mut RtFl<H, W>,
        lhs: RtFl<H, W>,
        rhs: R,
    ) {
        R::bin_op::<Op>(dst, lhs, rhs);
    }

    /// `apply(dst, src, lambda)`.
    #[inline(always)]
    pub fn apply<M: Apply, F: Fn(M::Idx, M::T) -> M::T>(dst: &mut M, src: M, lambda: F) {
        M::apply(dst, src, lambda);
    }

    /// `zero(dst)`.
    #[inline(always)]
    pub fn zero<M: Map>(dst: &mut M)
    where
        Zero: ConstOp<M::T>,
    {
        M::fill::<Zero>(dst);
    }
    /// `one(dst)`.
    #[inline(always)]
    pub fn one<M: Map>(dst: &mut M)
    where
        One: ConstOp<M::T>,
    {
        M::fill::<One>(dst);
    }
    /// `pos_infty(dst)`.
    #[inline(always)]
    pub fn pos_infty<M: Map>(dst: &mut M)
    where
        PosInfty: ConstOp<M::T>,
    {
        M::fill::<PosInfty>(dst);
    }
    /// `neg_infty(dst)`.
    #[inline(always)]
    pub fn neg_infty<M: Map>(dst: &mut M)
    where
        NegInfty: ConstOp<M::T>,
    {
        M::fill::<NegInfty>(dst);
    }
    /// `exp(dst, src)`.
    #[inline(always)]
    pub fn exp<M: Map>(dst: &mut M, src: M)
    where
        Exp: UnaryOp<M::T>,
    {
        M::unary_op::<Exp>(dst, src);
    }
    /// `exp2(dst, src)`.
    #[inline(always)]
    pub fn exp2<M: Map>(dst: &mut M, src: M)
    where
        Exp2: UnaryOp<M::T>,
    {
        M::unary_op::<Exp2>(dst, src);
    }
    /// `abs(dst, src)`.
    #[inline(always)]
    pub fn abs<M: Map>(dst: &mut M, src: M)
    where
        Abs: UnaryOp<M::T>,
    {
        M::unary_op::<Abs>(dst, src);
    }
    /// `max(dst, lhs, rhs)`.
    #[inline(always)]
    pub fn max<M: Map, R: Rhs<M>>(dst: &mut M, lhs: M, rhs: R)
    where
        Max: BinaryOp<M::T>,
    {
        R::bin_op::<Max>(dst, lhs, rhs);
    }
    /// `min(dst, lhs, rhs)`.
    #[inline(always)]
    pub fn min<M: Map, R: Rhs<M>>(dst: &mut M, lhs: M, rhs: R)
    where
        Min: BinaryOp<M::T>,
    {
        R::bin_op::<Min>(dst, lhs, rhs);
    }
    /// `add(dst, lhs, rhs)`.
    #[inline(always)]
    pub fn add<M: Map, R: Rhs<M>>(dst: &mut M, lhs: M, rhs: R)
    where
        Sum: BinaryOp<M::T>,
    {
        R::bin_op::<Sum>(dst, lhs, rhs);
    }
    /// `sub(dst, lhs, rhs)`.
    #[inline(always)]
    pub fn sub<M: Map, R: Rhs<M>>(dst: &mut M, lhs: M, rhs: R)
    where
        Sub: BinaryOp<M::T>,
    {
        R::bin_op::<Sub>(dst, lhs, rhs);
    }
    /// `mul(dst, lhs, rhs)`.
    #[inline(always)]
    pub fn mul<M: Map, R: Rhs<M>>(dst: &mut M, lhs: M, rhs: R)
    where
        Mul: BinaryOp<M::T>,
    {
        R::bin_op::<Mul>(dst, lhs, rhs);
    }
    /// `div(dst, lhs, rhs)`.
    #[inline(always)]
    pub fn div<M: Map, R: Rhs<M>>(dst: &mut M, lhs: M, rhs: R)
    where
        Div: BinaryOp<M::T>,
    {
        R::bin_op::<Div>(dst, lhs, rhs);
    }

    /// `row_map<op>(dst, src, row_values)` (row layout): per height `i`, the top row's value
    /// (`row_values[i][0].x`) and the bottom row's (`.y`) packed, then each base tile's
    /// `data[k]` (top, even `k`) and `data[k + 1]` (bottom) through `op`.
    #[inline(always)]
    pub fn row_map<Op: BinaryOp<f32>, const H: usize, const W: usize>(
        dst: &mut RtFl<H, W>,
        src: RtFl<H, W>,
        row_values: ColVecOf<RtFl<H, W>>,
    ) {
        unroll!(H, |i| {
            let [top, bottom] = row_values.data[i][0].0;
            let packed_top_row = F32x2([top, top]);
            let packed_bottom_row = F32x2([bottom, bottom]);
            unroll!(W, |j| {
                unroll!(RtFl::<H, W>::PACKED_PER_TILE as usize / 2, |kk| {
                    let k = 2 * kk;
                    dst.tiles[i][j].data[k] = op2::<Op>(src.tiles[i][j].data[k], packed_top_row);
                    dst.tiles[i][j].data[k + 1] =
                        op2::<Op>(src.tiles[i][j].data[k + 1], packed_bottom_row);
                });
            });
        });
    }

    /// `row_map<op>(dst, a, b, row_values)` (row layout, TK's three-operand overload):
    /// `op(a, b, row value)` per packed register, `row_map`'s order.
    #[inline(always)]
    pub fn row_map3<Op: TernaryOp<f32>, const H: usize, const W: usize>(
        dst: &mut RtFl<H, W>,
        a: RtFl<H, W>,
        b: RtFl<H, W>,
        row_values: ColVecOf<RtFl<H, W>>,
    ) {
        unroll!(H, |i| {
            let [top, bottom] = row_values.data[i][0].0;
            let packed_top_row = F32x2([top, top]);
            let packed_bottom_row = F32x2([bottom, bottom]);
            unroll!(W, |j| {
                unroll!(RtFl::<H, W>::PACKED_PER_TILE as usize / 2, |kk| {
                    let k = 2 * kk;
                    dst.tiles[i][j].data[k] =
                        op3::<Op>(a.tiles[i][j].data[k], b.tiles[i][j].data[k], packed_top_row);
                    dst.tiles[i][j].data[k + 1] = op3::<Op>(
                        a.tiles[i][j].data[k + 1],
                        b.tiles[i][j].data[k + 1],
                        packed_bottom_row,
                    );
                });
            });
        });
    }
}

/// `op::template op<float2>(a)`: `float2{op(a.x), op(a.y)}`.
#[inline(always)]
fn op1<Op: UnaryOp<f32>>(a: F32x2) -> F32x2 {
    F32x2([Op::op(a.0[0]), Op::op(a.0[1])])
}

/// `op::template op<float2>(a, b)`: `float2{op(a.x, b.x), op(a.y, b.y)}`.
#[inline(always)]
pub(crate) fn op2<Op: BinaryOp<f32>>(a: F32x2, b: F32x2) -> F32x2 {
    F32x2([Op::op(a.0[0], b.0[0]), Op::op(a.0[1], b.0[1])])
}

/// `op::template op<float2>(a, b, c)`, per component.
#[inline(always)]
fn op3<Op: TernaryOp<f32>>(a: F32x2, b: F32x2, c: F32x2) -> F32x2 {
    F32x2([
        Op::op(a.0[0], b.0[0], c.0[0]),
        Op::op(a.0[1], b.0[1], c.0[1]),
    ])
}

/// The naive layout: `data[i][0]`, `inner_dim` 1.
impl<T: Dtype, const L: u32, const OUTER: usize> Map for Rv<T, L, OUTER> {
    type T = T;

    #[inline(always)]
    fn fill<Op: ConstOp<T>>(dst: &mut Self) {
        *dst = Self::splat(Op::op());
    }
    #[inline(always)]
    fn unary_op<Op: UnaryOp<T>>(dst: &mut Self, src: Self) {
        unroll!(OUTER, |i| {
            dst.data[i] = Op::op(src.data[i]);
        });
    }
    #[inline(always)]
    fn bin_op<Op: BinaryOp<T>>(dst: &mut Self, lhs: Self, rhs: Self) {
        unroll!(OUTER, |i| {
            dst.data[i] = Op::op(lhs.data[i], rhs.data[i]);
        });
    }
    #[inline(always)]
    fn bin_op_scalar<Op: BinaryOp<T>>(dst: &mut Self, src: Self, param: T) {
        unroll!(OUTER, |i| {
            dst.data[i] = Op::op(src.data[i], param);
        });
    }
}

/// The naive branch: index `i * 32 + laneid`; an unheld slot keeps `dst`'s value.
impl<T: Dtype, const L: u32, const OUTER: usize> Apply for Rv<T, L, OUTER> {
    type Idx = i32;

    #[inline(always)]
    fn apply<F: Fn(i32, T) -> T>(dst: &mut Self, src: Self, lambda: F) {
        const { assert!(T::BYTES != 1, "Cannot apply lambda to 8-bit types") };
        let laneid = laneid();
        unroll!(OUTER, |i| {
            let base_idx = i as i32 * 32 + laneid;
            if i < Self::OUTER_DIM as usize - 1 || Self::LENGTH % 32 == 0 || laneid < 16 {
                dst.data[i] = lambda(base_idx, src.data[i]);
            }
        });
    }
}

/// The ortho layout: `data[i][0]`, one `float2` a tile.
impl<const TILES: usize> Map for RvOrtho<f32, TILES> {
    type T = f32;

    #[inline(always)]
    fn fill<Op: ConstOp<f32>>(dst: &mut Self) {
        let v = Op::op();
        unroll!(TILES, |i| {
            dst.data[i][0] = F32x2([v, v]);
        });
    }
    #[inline(always)]
    fn unary_op<Op: UnaryOp<f32>>(dst: &mut Self, src: Self) {
        unroll!(TILES, |i| {
            dst.data[i][0] = op1::<Op>(src.data[i][0]);
        });
    }
    #[inline(always)]
    fn bin_op<Op: BinaryOp<f32>>(dst: &mut Self, lhs: Self, rhs: Self) {
        unroll!(TILES, |i| {
            dst.data[i][0] = op2::<Op>(lhs.data[i][0], rhs.data[i][0]);
        });
    }
    #[inline(always)]
    fn bin_op_scalar<Op: BinaryOp<f32>>(dst: &mut Self, src: Self, param: f32) {
        let param = F32x2([param, param]);
        unroll!(TILES, |i| {
            dst.data[i][0] = op2::<Op>(src.data[i][0], param);
        });
    }
}

/// The ortho branch: `.x` at index `i * 16 + laneid / 4`, `.y` at 8 past it.
impl<const TILES: usize> Apply for RvOrtho<f32, TILES> {
    type Idx = i32;

    #[inline(always)]
    fn apply<F: Fn(i32, f32) -> f32>(dst: &mut Self, src: Self, lambda: F) {
        unroll!(TILES, |i| {
            let base_idx = i as i32 * 16 + laneid() / 4;
            let [x, y] = src.data[i][0].0;
            dst.data[i][0] = F32x2([lambda(base_idx, x), lambda(base_idx + 8, y)]);
        });
    }
}

/// The row layout: `tiles[i][j].data[k]`, `packed_per_tile` 4.
impl<const H: usize, const W: usize> Map for RtFl<H, W> {
    type T = f32;

    #[inline(always)]
    fn fill<Op: ConstOp<f32>>(dst: &mut Self) {
        let v = Op::op();
        each_packed(dst, |_, _, _| F32x2([v, v]));
    }
    #[inline(always)]
    fn unary_op<Op: UnaryOp<f32>>(dst: &mut Self, src: Self) {
        each_packed(dst, |i, j, k| op1::<Op>(src.tiles[i][j].data[k]));
    }
    #[inline(always)]
    fn bin_op<Op: BinaryOp<f32>>(dst: &mut Self, lhs: Self, rhs: Self) {
        each_packed(dst, |i, j, k| {
            op2::<Op>(lhs.tiles[i][j].data[k], rhs.tiles[i][j].data[k])
        });
    }
    #[inline(always)]
    fn bin_op_scalar<Op: BinaryOp<f32>>(dst: &mut Self, src: Self, param: f32) {
        let param = F32x2([param, param]);
        each_packed(dst, |i, j, k| op2::<Op>(src.tiles[i][j].data[k], param));
    }
}

/// The row-layout branch: `lambda((row, col), element)`, row
/// `i * 16 + (k % 2) * 8 + laneid / 4`, column `j * 16 + (k / 2) * 8 + (laneid % 4) * 2`, `.y`
/// one column past `.x`.
impl<const H: usize, const W: usize> Apply for RtFl<H, W> {
    type Idx = (i32, i32);

    #[inline(always)]
    fn apply<F: Fn((i32, i32), f32) -> f32>(dst: &mut Self, src: Self, lambda: F) {
        let (rows, cols) = (
            RtFl::<H, W>::TILE_SIZE_ROW as i32,
            RtFl::<H, W>::TILE_SIZE_COL as i32,
        );
        let laneid = laneid();
        each_packed(dst, |i, j, k| {
            let (i, j, k) = (i as i32, j as i32, k as i32);
            let row = i * rows + (k % 2) * (rows / 2) + laneid / 4;
            let col = j * cols + (k / 2) * (cols / 2) + (laneid % 4) * 2;
            let [x, y] = src.tiles[i as usize][j as usize].data[k as usize].0;
            F32x2([lambda((row, col), x), lambda((row, col + 1), y)])
        });
    }
}

/// TK's `height` × `width` × `packed_per_tile` loops, `dst.tiles[i][j].data[k] = f(i, j, k)`,
/// each unrolled ([`unroll!`]): a rolled one puts the tile on the stack.
#[inline(always)]
fn each_packed<F: Fn(usize, usize, usize) -> F32x2, const H: usize, const W: usize>(
    dst: &mut RtFl<H, W>,
    f: F,
) {
    unroll!(H, |i| {
        unroll!(W, |j| {
            unroll!(RtFl::<H, W>::PACKED_PER_TILE as usize, |k| {
                dst.tiles[i][j].data[k] = f(i, j, k);
            });
        });
    });
}
