//! Warpgroup MMA, bf16 × bf16 into f32 (TK/ops/group/mma/warpgroup.cuh's "NORMAL" ops, through
//! TK/ops/group/mma/base/base.cuh's `detail::wgmma::base<float, bf16, N, trans_a, trans_b>` and its
//! `64xN.impl`): the live forms only.
//!
//! - `(shared, shared)`: `mma_ABt`/`mm_ABt` (both operands K-major) at n64 and n256,
//!   `mma_AB`/`mm_AB` (B MN-major) at n64 and n32, `mm_AtB` (both MN-major) at n32;
//! - `(register, shared)`: `mma_AB` (A a warp's `rt_bf<16, K>` in registers, B MN-major) at n256,
//!   attention's P·V.
//!
//! cuda-oxide's upstream bf16 WGMMA (`cuda_device::wgmma`, m64n64k16 and m64n128k16) issues
//! `scale-d` 1 as an immediate with both transposes 0, takes no register A, and is a
//! compiler-managed region; TK's `mm_*` zero-init is a run-time `scale-d` predicate and its
//! transposes are immediates, so every form here is TK's own PTX.
//!
//! `ptx_asm!` takes at most 64 output operands, and an f32 m64nN accumulator is N/2 registers a
//! lane, so n256 (128) is not one `asm`: [`Base`] issues each K chunk as two N-split WGMMAs of 128
//! columns (`64x128.impl`'s PTX) instead of TK's one m64n256k16, each over its band of B
//! ([`StDescriptor::band_chunk_descriptor`]) into its columns' registers. A WGMMA's columns are
//! independent dot products over the same K chunk, so every output element still sees the same K
//! chunks in the same order (the fixture `wgmma_bf16` checks the bits against TK's m64n256k16).

use crate::dtype::{Bf16, tile_col_dim, tile_row_dim};
use crate::mma::{mma_commit_group, mma_fence};
use crate::rt::{RtBase, RtBf, RtFl};
use crate::st::{StBf, StDescriptor};
use crate::unroll;
use cuda_device::ptx_asm;

/// One `64xN.impl` `st_st`'s f32/bf16 branch: `wgmma.mma_async m64nNk16 f32.bf16.bf16`, scale-d
/// from `scale_d`, imm-scale-a 1, imm-scale-b `scale_b` (TK's default 1, the only one a caller
/// uses), imm-trans-a `TRANS_A`, imm-trans-b `TRANS_B`. Its accumulator is the base tiles
/// `d[off ..]` (`dst.tiles[0][j]`'s `data[k].x`, `.y`, in TK's operand order); TK's `asm volatile`
/// has no clobbers.
macro_rules! bf16_st_st {
    ($(#[$m:meta])* $name:ident, $ptx:tt, $($j:tt)+) => {
        $(#[$m])*
        #[inline(always)]
        unsafe fn $name<const TRANS_A: u32, const TRANS_B: u32, const W: usize>(
            d: &mut [RtBase<f32>; W],
            off: usize,
            a_st_desc: u64,
            b_st_desc: u64,
            scale_d: u32,
        ) {
            unsafe {
                ptx_asm!(
                    $ptx,
                    $(
                        inout("+f") d[off + $j].data[0].0[0], inout("+f") d[off + $j].data[0].0[1],
                        inout("+f") d[off + $j].data[1].0[0], inout("+f") d[off + $j].data[1].0[1],
                        inout("+f") d[off + $j].data[2].0[0], inout("+f") d[off + $j].data[2].0[1],
                        inout("+f") d[off + $j].data[3].0[0], inout("+f") d[off + $j].data[3].0[1],
                    )+
                    in("l") a_st_desc,
                    in("l") b_st_desc,
                    in("r") scale_d,
                    in("n") TRANS_A,
                    in("n") TRANS_B,
                    in("n") 1,
                )
            };
        }
    };
}

bf16_st_st!(
    /// `64x32.impl`'s `st_st`.
    st_st_n32,
    "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, %21, %19, %20;\n}\n",
    0 1
);
bf16_st_st!(
    /// `64x64.impl`'s `st_st`.
    st_st_n64,
    "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, %37, %35, %36;\n}\n",
    0 1 2 3
);
bf16_st_st!(
    /// `64x128.impl`'s `st_st` (n256's split).
    st_st_n128,
    "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, %69, %67, %68;\n}\n",
    0 1 2 3 4 5 6 7
);

/// `64x128.impl`'s `rt_st`, f32/bf16 (n256's split): A's base tile in four registers
/// (`*(uint32_t*)&a_rt.data[i]`), B's descriptor, scale-d, imm-trans-b `TRANS_B`, imm-scale-b 1.
#[inline(always)]
unsafe fn rt_st_n128<const TRANS_B: u32, const W: usize>(
    d: &mut [RtBase<f32>; W],
    off: usize,
    a_rt: &RtBase<Bf16>,
    b_st_desc: u64,
    scale_d: u32,
) {
    let [a0, a1, a2, a3] = a_rt.data;
    macro_rules! go {
        ($($j:tt)+) => {
            unsafe {
                ptx_asm!(
                    "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, %71, %70;\n}\n",
                    $(
                        inout("+f") d[off + $j].data[0].0[0], inout("+f") d[off + $j].data[0].0[1],
                        inout("+f") d[off + $j].data[1].0[0], inout("+f") d[off + $j].data[1].0[1],
                        inout("+f") d[off + $j].data[2].0[0], inout("+f") d[off + $j].data[2].0[1],
                        inout("+f") d[off + $j].data[3].0[0], inout("+f") d[off + $j].data[3].0[1],
                    )+
                    in("r") a0.0,
                    in("r") a1.0,
                    in("r") a2.0,
                    in("r") a3.0,
                    in("l") b_st_desc,
                    in("r") scale_d,
                    in("n") TRANS_B,
                    in("n") 1,
                )
            }
        };
    }
    go!(0 1 2 3 4 5 6 7);
}

/// `detail::wgmma::base<float, bf16, N, TRANS_A, TRANS_B>`: the WGMMA of an m64nN f32
/// accumulator, as `PARTS` N-split WGMMAs of `PART_N` columns where N/2 registers exceed
/// `ptx_asm!`'s 64 outputs (the module's split).
pub struct Base<const N: u32, const TRANS_A: u32, const TRANS_B: u32>;

impl<const N: u32, const TRANS_A: u32, const TRANS_B: u32> Base<N, TRANS_A, TRANS_B> {
    /// `ptx_asm!`'s output limit, in accumulator columns: 64 registers, two columns each.
    const MAX_PART_N: u32 = 128;
    pub const PARTS: u32 = N.div_ceil(Self::MAX_PART_N);
    pub const PART_N: u32 = N / Self::PARTS;
    /// The base tiles (16 columns each) one part writes.
    pub const PART_TILES: usize = (Self::PART_N / 16) as usize;
    const SHAPE: bool = {
        assert!(N % Self::PARTS == 0, "a split's parts are equal widths");
        assert!(
            TRANS_A <= 1 && TRANS_B <= 1,
            "a transpose is 0 or 1 (an immediate)"
        );
        true
    };

    /// The checks every entry shares: `dst` is `rt<float, 16, N>`, and B's descriptor is the
    /// major `TRANS_B` names (`st_descriptor<B, 1>` for 1), banded only at its granularity.
    const fn check<const W: usize, const MN: bool>(band: u32) -> bool {
        assert!(Self::SHAPE);
        assert!(W as u32 * 16 == N, "dst is rt<float, 16, N>");
        assert!(MN == (TRANS_B == 1), "B's descriptor's major is TRANS_B's");
        assert!(
            Self::PARTS == 1 || Self::PART_N % band == 0,
            "a split part starts on one of B's bands"
        );
        true
    }

    /// `base::st_st(dst, a_st_desc, b_st_desc, scale_d)` for K chunk `chunk_idx` of `b`: part `p`
    /// reads B's N elements `p·PART_N ..` and writes `dst`'s base tiles `p·PART_TILES ..`.
    #[inline(always)]
    pub unsafe fn st_st<const BR: u32, const BC: u32, const MN: bool, const W: usize>(
        dst: &mut RtFl<1, W>,
        a_st_desc: u64,
        b: StDescriptor<Bf16, BR, BC, 0, MN>,
        chunk_idx: u32,
        scale_d: u32,
    ) {
        const {
            assert!(Self::check::<W, MN>(
                StDescriptor::<Bf16, BR, BC, 0, MN>::BAND
            ));
            assert!(
                matches!(Self::PART_N, 32 | 64 | 128),
                "a WGMMA width whose 64xN.impl st_st is ported (n32, n64, n256)"
            )
        };
        unroll!(Self::PARTS, |p| {
            let b_st_desc = b.band_chunk_descriptor(chunk_idx, p * Self::PART_N);
            let (d, off) = (&mut dst.tiles[0], p as usize * Self::PART_TILES);
            unsafe {
                match Self::PART_N {
                    32 => st_st_n32::<TRANS_A, TRANS_B, W>(d, off, a_st_desc, b_st_desc, scale_d),
                    64 => st_st_n64::<TRANS_A, TRANS_B, W>(d, off, a_st_desc, b_st_desc, scale_d),
                    _ => st_st_n128::<TRANS_A, TRANS_B, W>(d, off, a_st_desc, b_st_desc, scale_d),
                }
            }
        });
    }

    /// `base::rt_st(dst, a_rt, b_st_desc, scale_d)` for K chunk `chunk_idx` of `b`, split as
    /// [`Self::st_st`] (A's registers are each part's).
    #[inline(always)]
    pub unsafe fn rt_st<const BR: u32, const BC: u32, const MN: bool, const W: usize>(
        dst: &mut RtFl<1, W>,
        a_rt: &RtBase<Bf16>,
        b: StDescriptor<Bf16, BR, BC, 0, MN>,
        chunk_idx: u32,
        scale_d: u32,
    ) {
        const {
            assert!(Self::check::<W, MN>(
                StDescriptor::<Bf16, BR, BC, 0, MN>::BAND
            ));
            assert!(TRANS_A == 0, "A in registers is never transposed");
            assert!(
                Self::PART_N == 128,
                "a WGMMA width whose 64xN.impl rt_st is ported (n256)"
            )
        };
        unroll!(Self::PARTS, |p| {
            let b_st_desc = b.band_chunk_descriptor(chunk_idx, p * Self::PART_N);
            let (d, off) = (&mut dst.tiles[0], p as usize * Self::PART_TILES);
            unsafe { rt_st_n128::<TRANS_B, W>(d, off, a_rt, b_st_desc, scale_d) };
        });
    }
}

/// The ops' K step count: `K = A::cols / TILE_COL_DIM<T>` (or `A::rows / TILE_ROW_DIM<T>` for a
/// transposed A), the K extent's 16-element chunks.
const fn k_chunks(k: u32) -> u32 {
    assert!(
        k % tile_col_dim::<Bf16>() == 0 && k % tile_row_dim::<Bf16>() == 0,
        "K is whole chunks"
    );
    k / tile_col_dim::<Bf16>()
}

/// `mma_ABt<D, A, B, fence=1, accumulate>`'s `(shared, shared)` body: `d (+)= a · bᵀ`, A
/// `st_bf<64, K>` (M == 4 by its type) and B `st_bf<N, K>` (K matches by their types), both
/// K-major: `base<float, bf16, N, 0, 0>`.
#[inline(always)]
unsafe fn abt<const N: u32, const K: u32, const W: usize, const ACCUMULATE: u32>(
    d: &mut RtFl<1, W>,
    a: StBf<64, K>,
    b: StBf<N, K>,
) {
    let a_desc = StDescriptor::<Bf16, 64, K, 0, false>::new(a);
    let b_desc = StDescriptor::<Bf16, N, K, 0, false>::new(b);
    unsafe {
        mma_fence(d);
        Base::<N, 0, 0>::st_st(d, a_desc.chunk_descriptor(0), b_desc, 0, ACCUMULATE);
        unroll!(const { k_chunks(K) }, |k| {
            if k > 0 {
                Base::<N, 0, 0>::st_st(d, a_desc.chunk_descriptor(k), b_desc, k, 1);
            }
        });
        mma_commit_group();
    }
}

/// `mma_AB<D, A, B, fence=1, accumulate>`'s `(shared, shared)` body: `d (+)= a · b`, A
/// `st_bf<64, K>` K-major and B `st_bf<K, N>` MN-major: `base<float, bf16, N, 0, 1>`.
#[inline(always)]
unsafe fn ab<const N: u32, const K: u32, const W: usize, const ACCUMULATE: u32>(
    d: &mut RtFl<1, W>,
    a: StBf<64, K>,
    b: StBf<K, N>,
) {
    let a_desc = StDescriptor::<Bf16, 64, K, 0, false>::new(a);
    let b_desc = StDescriptor::<Bf16, K, N, 0, true>::new(b);
    unsafe {
        mma_fence(d);
        Base::<N, 0, 1>::st_st(d, a_desc.chunk_descriptor(0), b_desc, 0, ACCUMULATE);
        unroll!(const { k_chunks(K) }, |k| {
            if k > 0 {
                Base::<N, 0, 1>::st_st(d, a_desc.chunk_descriptor(k), b_desc, k, 1);
            }
        });
        mma_commit_group();
    }
}

/// `mma_AtB<D, A, B, fence=1, accumulate>`'s body: `d (+)= aᵀ · b`, A `st_bf<K, 64>` (M == 4 by
/// its type) and B `st_bf<K, N>`, both MN-major: `base<float, bf16, N, 1, 1>`.
#[inline(always)]
unsafe fn atb<const N: u32, const K: u32, const W: usize, const ACCUMULATE: u32>(
    d: &mut RtFl<1, W>,
    a: StBf<K, 64>,
    b: StBf<K, N>,
) {
    let a_desc = StDescriptor::<Bf16, K, 64, 0, true>::new(a);
    let b_desc = StDescriptor::<Bf16, K, N, 0, true>::new(b);
    unsafe {
        mma_fence(d);
        Base::<N, 1, 1>::st_st(d, a_desc.chunk_descriptor(0), b_desc, 0, ACCUMULATE);
        unroll!(const { k_chunks(K) }, |k| {
            if k > 0 {
                Base::<N, 1, 1>::st_st(d, a_desc.chunk_descriptor(k), b_desc, k, 1);
            }
        });
        mma_commit_group();
    }
}

/// `warpgroup::mma_ABt(d, a, b)` (shared, shared): `d += a · bᵀ`.
#[inline(always)]
pub unsafe fn mma_abt<const N: u32, const K: u32, const W: usize>(
    d: &mut RtFl<1, W>,
    a: StBf<64, K>,
    b: StBf<N, K>,
) {
    unsafe { abt::<N, K, W, 1>(d, a, b) };
}

/// `warpgroup::mm_ABt(d, a, b)` (shared, shared): `d = a · bᵀ` (`mma_ABt<D, A, B, 1, 0>`).
#[inline(always)]
pub unsafe fn mm_abt<const N: u32, const K: u32, const W: usize>(
    d: &mut RtFl<1, W>,
    a: StBf<64, K>,
    b: StBf<N, K>,
) {
    unsafe { abt::<N, K, W, 0>(d, a, b) };
}

/// `warpgroup::mma_AB(d, a, b)` (shared, shared): `d += a · b`.
#[inline(always)]
pub unsafe fn mma_ab<const N: u32, const K: u32, const W: usize>(
    d: &mut RtFl<1, W>,
    a: StBf<64, K>,
    b: StBf<K, N>,
) {
    unsafe { ab::<N, K, W, 1>(d, a, b) };
}

/// `warpgroup::mm_AB(d, a, b)` (shared, shared): `d = a · b` (`mma_AB<D, A, B, 1, 0>`).
#[inline(always)]
pub unsafe fn mm_ab<const N: u32, const K: u32, const W: usize>(
    d: &mut RtFl<1, W>,
    a: StBf<64, K>,
    b: StBf<K, N>,
) {
    unsafe { ab::<N, K, W, 0>(d, a, b) };
}

/// `warpgroup::mm_AtB(d, a, b)`: `d = aᵀ · b` (`mma_AtB<D, A, B, 1, 0>`; no live kernel
/// accumulates into an `AtB`).
#[inline(always)]
pub unsafe fn mm_atb<const N: u32, const K: u32, const W: usize>(
    d: &mut RtFl<1, W>,
    a: StBf<K, 64>,
    b: StBf<K, N>,
) {
    unsafe { atb::<N, K, W, 0>(d, a, b) };
}

/// `warpgroup::mma_AB(d, a, b)` (register, shared): `d += a · b`, A a warp's `rt_bf<16, 16·KT>`
/// (`M_DIV_4 = A::height` is 1 by its type, so `d_ref` is `d`), B `st_bf<BK, N>` MN-major with
/// `BK / 16 == KT`: `base<float, bf16, N, 0, 1>::rt_st` over A's base tiles in order (no live
/// kernel zero-inits a register-A product, so there is no `mm_AB` of this form).
#[inline(always)]
pub unsafe fn mma_ab_reg<const N: u32, const BK: u32, const KT: usize, const W: usize>(
    d: &mut RtFl<1, W>,
    a: &RtBf<1, KT>,
    b: StBf<BK, N>,
) {
    const {
        assert!(
            k_chunks(BK) == KT as u32,
            "K dimension must match (B::rows / TILE_ROW_DIM == A::width)"
        )
    };
    let b_desc = StDescriptor::<Bf16, BK, N, 0, true>::new(b);
    unsafe {
        mma_fence(d);
        Base::<N, 0, 1>::rt_st(d, &a.tiles[0][0], b_desc, 0, 1);
        unroll!(KT, |k| {
            if k > 0 {
                Base::<N, 0, 1>::rt_st(d, &a.tiles[0][k], b_desc, k as u32, 1);
            }
        });
        mma_commit_group();
    }
}
