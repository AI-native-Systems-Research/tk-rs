//! `warp::copy(dst, src)` between register tiles of one shape and two element types
//! (TK/ops/group/register/tile/conversions.cuh, its sm_90 `copy`). Between f32 and bf16 it is each
//! base tile's packed registers through `convertor` (lanes own the same elements); to and from
//! e4m3, whose base tile is 32 columns wide, each lane trades halves with its quad over shuffles.
//! The pairs live kernels copy are the impls of [`RtCopy`]: f32 ↔ bf16, f32 → e4m3 (quant_rows'
//! FP8 convert) and e4m3 → bf16 (attention's widen). A naive vector's `copy` (vec/conversions.cuh,
//! same layout) converts each element.

use cuda_device::{thread, warp};

use crate::convert::{Convertor, e4m3x4_from_f32x4, f32x4_from_e4m3x4};
use crate::dtype::{Bf16, Bf16x2, Dtype, F32x2, Fp8e4m3};
use crate::group::Warp;
use crate::rt::{Rt, RtDtype};
use crate::rv::Rv;
use crate::sync::WARP;
use crate::unroll;

/// `MASK_ALL`.
const MASK_ALL: u32 = 0xffff_ffff;

/// `packed_shfl_sync<float2>`: each half through `__shfl_sync`.
#[inline(always)]
fn shfl_f32x2(f: F32x2, src: u32) -> F32x2 {
    F32x2([
        warp::shuffle_f32_sync(MASK_ALL, f.0[0], src),
        warp::shuffle_f32_sync(MASK_ALL, f.0[1], src),
    ])
}

/// A register tile of `Self` that `copy` fills from one of `U` of the same rows and columns.
pub trait RtCopy<U: RtDtype>: RtDtype {
    fn copy<const H: usize, const W: usize, const SH: usize, const SW: usize>(
        dst: &mut Rt<Self, H, W>,
        src: &Rt<U, SH, SW>,
    );
}

/// The default branch: `copy(rt_base &dst, const rt_base &src)` per base tile, each packed
/// register through `convertor<T2, U2>`.
#[inline(always)]
fn copy_tiles<
    T: RtDtype,
    U: RtDtype,
    const H: usize,
    const W: usize,
    const SH: usize,
    const SW: usize,
>(
    dst: &mut Rt<T, H, W>,
    src: &Rt<U, SH, SW>,
) where
    T::Packed: Convertor<U::Packed>,
{
    // Both element types' base tiles are 16 × 16, so equal rows and columns are equal tile counts.
    const {
        assert!(
            H == SH && W == SW,
            "copy requires the same rows and columns"
        )
    };
    unroll!(H, |i| {
        unroll!(W, |j| {
            unroll!(4, |k| {
                dst.tiles[i][j].data[k] = Convertor::convert(src.tiles[i][j].data[k]);
            });
        });
    });
}

impl RtCopy<f32> for Bf16 {
    #[inline(always)]
    fn copy<const H: usize, const W: usize, const SH: usize, const SW: usize>(
        dst: &mut Rt<Bf16, H, W>,
        src: &Rt<f32, SH, SW>,
    ) {
        copy_tiles(dst, src);
    }
}

impl RtCopy<Bf16> for f32 {
    #[inline(always)]
    fn copy<const H: usize, const W: usize, const SH: usize, const SW: usize>(
        dst: &mut Rt<f32, H, W>,
        src: &Rt<Bf16, SH, SW>,
    ) {
        copy_tiles(dst, src);
    }
}

#[inline(always)]
fn narrow<const H: usize, const W: usize, const SH: usize, const SW: usize>(
    dst: &mut Rt<Fp8e4m3, H, W>,
    src: &Rt<f32, SH, SW>,
) {
    let laneid = thread::threadIdx_x() % WARP;
    unroll!(H, |i| {
        unroll!(W, |j| {
            unroll!(4, |k| {
                // Put something up for adoption.
                let s = &src.tiles[i][2 * j + k / 2].data;
                let (val1, val2) = if laneid % 2 == 0 {
                    // Put up src left core matrix first as 0, 2.
                    (s[(k % 2) + 0], s[(k % 2) + 2])
                } else {
                    // Put up src right core matrix first as 1, 3.
                    (s[(k % 2) + 2], s[(k % 2) + 0])
                };

                // Shuffle first 4 floats.
                let row_mask = 4 * (laneid / 4);
                let row_offset = row_mask + ((laneid - row_mask) / 2) + (laneid % 2);
                let src_offset = if laneid % 2 == 0 {
                    row_offset + 0
                } else {
                    row_offset + 1
                };
                let val01 = shfl_f32x2(val1, src_offset); // Get from even thread.

                let src_offset2 = if laneid % 4 < 2 {
                    src_offset + 1
                } else {
                    src_offset - 1
                };
                let val23 = shfl_f32x2(val2, src_offset2); // Get from odd thread.

                // Convert to fp8e4m3_4.
                let f4 = if laneid % 4 < 2 {
                    [val01.0[0], val01.0[1], val23.0[0], val23.0[1]]
                } else {
                    [val23.0[0], val23.0[1], val01.0[0], val01.0[1]]
                };
                dst.tiles[i][j].data[k] = e4m3x4_from_f32x4(f4);
            });
        });
    });
}

/// FLOAT (src, 1H × 2W) to FP8 (dst, 1H × 1W): each lane puts up its left or right core matrix's
/// pairs, takes four floats from its quad, and packs them into one `fp8e4m3_4`.
impl RtCopy<f32> for Fp8e4m3 {
    #[inline(always)]
    fn copy<const H: usize, const W: usize, const SH: usize, const SW: usize>(
        dst: &mut Rt<Fp8e4m3, H, W>,
        src: &Rt<f32, SH, SW>,
    ) {
        narrow(dst, src);
    }
}

#[inline(always)]
fn widen<const H: usize, const W: usize, const SH: usize, const SW: usize>(
    dst: &mut Rt<Bf16, H, W>,
    src: &Rt<Fp8e4m3, SH, SW>,
) {
    let laneid = thread::threadIdx_x() % WARP;
    unroll!(SH, |i| {
        unroll!(SW, |j| {
            unroll!(4, |k| {
                let dst_j = 2 * j + k / 2;

                // Put something up for adoption.
                let val = src.tiles[i][j].data[k];
                let f4 = f32x4_from_e4m3x4(val);
                let (f2_0, f2_1) = if laneid % 4 < 2 {
                    // src 0 and 1 should put up .x and .y first.
                    (F32x2([f4[0], f4[1]]), F32x2([f4[2], f4[3]]))
                } else {
                    // src 2 and 3 should put up .z and .w first.
                    (F32x2([f4[2], f4[3]]), F32x2([f4[0], f4[1]]))
                };

                let row_offset = 4 * (laneid / 4) + (laneid % 2) * 2 + (laneid % 4) / 2;
                let f2_0_shfl = shfl_f32x2(f2_0, row_offset);
                let f2_1_shfl = shfl_f32x2(f2_1, row_offset ^ 2);

                // Convert to the dst type.
                let f2_0_shfl_t: Bf16x2 = Convertor::convert(f2_0_shfl);
                let f2_1_shfl_t: Bf16x2 = Convertor::convert(f2_1_shfl);
                let d = &mut dst.tiles[i][dst_j].data;
                if laneid % 2 == 0 {
                    d[(k % 2) + 0] = f2_0_shfl_t;
                    d[(k % 2) + 2] = f2_1_shfl_t;
                } else {
                    d[(k % 2) + 0] = f2_1_shfl_t;
                    d[(k % 2) + 2] = f2_0_shfl_t;
                }
            });
        });
    });
}

/// FP8 (src, 1H × 1W) to bf16 (dst, 1H × 2W): each `fp8e4m3_4` widened to four floats, the
/// quad's halves shuffled back to their row-layout owners, each pair rounded to `bf16_2` (exact:
/// every e4m3 value is a bf16 value).
impl RtCopy<Fp8e4m3> for Bf16 {
    #[inline(always)]
    fn copy<const H: usize, const W: usize, const SH: usize, const SW: usize>(
        dst: &mut Rt<Bf16, H, W>,
        src: &Rt<Fp8e4m3, SH, SW>,
    ) {
        widen(dst, src);
    }
}

/// A register type `copy` fills from `S` (TK's `copy` overloads): a tile from a tile of the same
/// rows and columns, a vector from a vector of the same length and layout.
pub trait CopyFrom<S> {
    fn copy_from(dst: &mut Self, src: &S);
}

/// `copy(rt<T2, rows, cols> &dst, const rt<U2, rows, cols> &src)`: TK's signature pins one shape,
/// which is `rows` and `cols`, not the base-tile counts (an e4m3 base tile is twice as wide).
impl<T: RtCopy<U>, U: RtDtype, const H: usize, const W: usize, const SH: usize, const SW: usize>
    CopyFrom<Rt<U, SH, SW>> for Rt<T, H, W>
{
    #[inline(always)]
    fn copy_from(dst: &mut Self, src: &Rt<U, SH, SW>) {
        const {
            assert!(
                Rt::<T, H, W>::ROWS == Rt::<U, SH, SW>::ROWS
                    && Rt::<T, H, W>::COLS == Rt::<U, SH, SW>::COLS,
                "copy requires the same rows and columns"
            )
        };
        T::copy(dst, src);
    }
}

/// `copy(rv<T, L, naive> &dst, const rv<U, L, naive> &src)` (TK/ops/group/register/vec/
/// conversions.cuh, same layout): each element through `convertor`.
impl<T: Dtype + Convertor<U>, U: Dtype, const L: u32, const OUTER: usize> CopyFrom<Rv<U, L, OUTER>>
    for Rv<T, L, OUTER>
{
    #[inline(always)]
    fn copy_from(dst: &mut Self, src: &Rv<U, L, OUTER>) {
        unroll!(OUTER, |i| {
            dst.data[i] = T::convert(src.data[i]);
        });
    }
}

impl Warp {
    /// `copy(dst, src)`.
    #[inline(always)]
    pub fn copy<D: CopyFrom<S>, S>(dst: &mut D, src: &S) {
        D::copy_from(dst, src);
    }
}
