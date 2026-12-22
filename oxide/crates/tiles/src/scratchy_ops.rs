//! scratchy's own device helpers (`kernels/scratchy_ops.cuh`, `namespace scratchy::ops`) that a
//! ported kernel calls, statement for statement. NOT ThunderKittens: scratchy's code (Apache-2.0),
//! written over TK's types, so neither TK's MIT notice nor this crate's PROVENANCE applies to it.
//!
//! - [`TilePadAt`] (`tile_pad_at<ROWS_>`): the MoE sort's run length, an expert's pair count
//!   rounded up to whole `ROWS`-row tiles of the grouped GEMM;
//! - [`exclusive_scan_sv`] (the `TK-GAP(exclusive_scan_sv)` helper): an in-place exclusive prefix
//!   sum over a shared vector, one lane, serial.

use crate::base_ops::{BinaryOp, ConstOp, Sum, UnaryOp, Zero};
use crate::dtype::Dtype;
use crate::sv::Sv;

/// `tile_pad_at<ROWS_>`: `(n + (ROWS - 1)) / ROWS * ROWS`, integer, exact.
pub struct TilePadAt<const ROWS: i32>;

impl<const ROWS: i32> TilePadAt<ROWS> {
    const SHAPE: bool = {
        assert!(ROWS > 0, "a tile has rows");
        true
    };
    /// `ROWS`.
    pub const ROWS: i32 = if Self::SHAPE { ROWS } else { 0 };
}

impl<const ROWS: i32> UnaryOp<i32> for TilePadAt<ROWS> {
    #[inline(always)]
    fn op(n: i32) -> i32 {
        (n + (Self::ROWS - 1)) / Self::ROWS * Self::ROWS
    }
}

/// `exclusive_scan_sv<op>(v)`: `v[i] = Σ_{j < i} op(v[j])`, returning the total `Σ_j op(v[j])`.
/// One lane runs it, serially in index order (no `#pragma unroll`); the caller syncs its warp
/// before and after, as for any TK operation on a shared vector. Over `sv::operator[]`
/// ([`Sv::ptr`]); `run + op(x)` is `T`'s `+`, which is `base_ops::sum`'s ([`Sum`]).
#[inline(always)]
pub unsafe fn exclusive_scan_sv<Op: UnaryOp<T>, T: Dtype, const L: u32>(v: Sv<T, L>) -> T
where
    Zero: ConstOp<T>,
    Sum: BinaryOp<T>,
{
    let mut run: T = Zero::op();
    for i in 0..Sv::<T, L>::LENGTH {
        let x = unsafe { *v.ptr(i) };
        unsafe { *v.ptr(i) = run };
        run = Sum::op(run, Op::op(x));
    }
    run
}
