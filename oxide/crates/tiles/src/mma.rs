//! Warpgroup MMA, FP8 e4m3 with both operands in shared memory, K-major (TK/ops/group/mma/
//! warpgroup.cuh's `(shared, shared) -> register` `mma_ABt` and `mm_ABt`, through
//! TK/ops/group/mma/base/base.cuh's `detail::wgmma::base<float, fp8e4m3, N, 0, 0>::st_st` and its
//! `64xN.impl`), and the WGMMA plumbing: `mma_fence`, `mma_commit_group`, `mma_async_wait`.
//! FP8 WGMMA is not upstream in cuda-oxide (its WGMMA covers bf16, f16 and tf32): this is TK's PTX.
//!
//! The live widths are n32 (B8), n64, n128, n192 and n256. `ptx_asm!` takes at most 64 output
//! operands, and an f32 m64nN accumulator is N/2 registers a lane, so n192 and n256 (96 and 128)
//! are not one `asm`: [`Base`] issues each K chunk as `PARTS` N-split WGMMAs of `PART_N`
//! columns (two n96, two n128) instead of TK's one m64n192k32 or m64n256k32, each over its band of
//! B's rows ([`StDescriptor::band_chunk_descriptor`]) into its columns' registers. A WGMMA's
//! columns are independent dot products over the same K chunk, so every output element still sees
//! the same K chunks in the same order (the fixture `wgmma_fp8` checks the bits against TK).

use crate::dtype::{Fp8e4m3, tile_col_dim};
use crate::rt::{RtBase, RtFl};
use crate::st::{StDescriptor, StFp8e4m3};
use crate::unroll;
use cuda_device::ptx_asm;

/// `mma_fence(D &dst)` for an f32 row-layout tile: pin each accumulator register (`asm volatile(""
/// : "+f"(..) :: "memory")`, `.x` then `.y`), then `wgmma.fence` and the async-proxy fence.
#[inline(always)]
pub unsafe fn mma_fence<const H: usize, const W: usize>(dst: &mut RtFl<H, W>) {
    unroll!(H, |i| {
        unroll!(W, |j| {
            unroll!(RtFl::<H, W>::PACKED_PER_TILE, |k| {
                let d = &mut dst.tiles[i][j].data[k as usize].0;
                unsafe { ptx_asm!("", inout("+f") d[0], clobber("memory")) };
                unsafe { ptx_asm!("", inout("+f") d[1], clobber("memory")) };
            });
        });
    });
    unsafe { ptx_asm!("wgmma.fence.sync.aligned;\n", clobber("memory")) };
    unsafe { ptx_asm!("fence.proxy.async.shared::cta;\n", clobber("memory")) };
}

/// `mma_fence()`, TK's overload with no tile: `wgmma.fence` and the async-proxy fence alone (the
/// attention and GDN kernels' fence over a shared operand they wrote, before the barrier).
#[inline(always)]
pub unsafe fn mma_fence_no_tile() {
    unsafe { ptx_asm!("wgmma.fence.sync.aligned;\n", clobber("memory")) };
    unsafe { ptx_asm!("fence.proxy.async.shared::cta;\n", clobber("memory")) };
}

/// `mma_commit_group()`.
#[inline(always)]
pub unsafe fn mma_commit_group() {
    unsafe { ptx_asm!("wgmma.commit_group.sync.aligned;\n", clobber("memory")) };
}

/// `mma_async_wait<N>()`: wait until at most `N` committed groups are pending.
#[inline(always)]
pub unsafe fn mma_async_wait<const N: u32>() {
    unsafe { ptx_asm!("wgmma.wait_group.sync.aligned %0;", in("n") N, clobber("memory")) };
}

/// One `64xN.impl` `st_st`'s f32/e4m3 branch: `wgmma.mma_async m64nNk32 f32.e4m3.e4m3`, scale-d
/// from `scale_d`, imm-scale-a 1, imm-scale-b `scale_b` (TK's default 1, the only one a real
/// GEMM uses). Its accumulator is the base tiles `d[off ..]` (`dst.tiles[0][j]`'s `data[k].x`,
/// `.y`, in TK's operand order); TK's `asm volatile` has no clobbers.
macro_rules! e4m3_st_st {
    ($(#[$m:meta])* $name:ident, $ptx:tt, $($j:tt)+) => {
        $(#[$m])*
        #[inline(always)]
        unsafe fn $name<const W: usize>(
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
                    in("n") 1,
                )
            };
        }
    };
}

e4m3_st_st!(
    /// `64x32.impl`.
    st_st_n32,
    "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\nwgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, %19;\n}\n",
    0 1
);
e4m3_st_st!(
    /// `64x64.impl`.
    st_st_n64,
    "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, %35;\n}\n",
    0 1 2 3
);
e4m3_st_st!(
    /// `64x96.impl` (n192's split).
    st_st_n96,
    "{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\nwgmma.mma_async.sync.aligned.m64n96k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, %51;\n}\n",
    0 1 2 3 4 5
);
e4m3_st_st!(
    /// `64x128.impl` (and n256's split).
    st_st_n128,
    "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, %67;\n}\n",
    0 1 2 3 4 5 6 7
);

/// `detail::wgmma::base<float, fp8e4m3, N, 0, 0>`: the WGMMA of an m64nN f32 accumulator, as
/// `PARTS` N-split WGMMAs of `PART_N` columns where N/2 registers exceed `ptx_asm!`'s 64
/// outputs (the module's split).
pub struct Base<const N: u32>;

impl<const N: u32> Base<N> {
    /// `ptx_asm!`'s output limit, in accumulator columns: 64 registers, two columns each.
    const MAX_PART_N: u32 = 128;
    pub const PARTS: u32 = N.div_ceil(Self::MAX_PART_N);
    pub const PART_N: u32 = N / Self::PARTS;
    /// The base tiles (16 columns each) one part writes.
    pub const PART_TILES: usize = (Self::PART_N / 16) as usize;
    const SHAPE: bool = {
        assert!(N % Self::PARTS == 0, "a split's parts are equal widths");
        assert!(
            matches!(Self::PART_N, 32 | 64 | 96 | 128),
            "a WGMMA width whose 64xN.impl is ported (n32, n64, n128, n192, n256)"
        );
        true
    };

    /// `base::st_st(dst, a_st_desc, b_st_desc, scale_d)` for K chunk `chunk_idx` of `b`: part
    /// `p` reads B's rows `p·PART_N ..` and writes `dst`'s base tiles `p·PART_TILES ..`.
    #[inline(always)]
    pub unsafe fn st_st<const C: u32, const W: usize>(
        dst: &mut RtFl<1, W>,
        a_st_desc: u64,
        b: StDescriptor<Fp8e4m3, N, C, 0, false>,
        chunk_idx: u32,
        scale_d: u32,
    ) {
        const {
            assert!(
                Self::SHAPE && W as u32 * 16 == N,
                "dst is rt<float, 16, cols>"
            )
        };
        unroll!(Self::PARTS, |p| {
            let b_st_desc = b.band_chunk_descriptor(chunk_idx, p * Self::PART_N);
            let (d, off) = (&mut dst.tiles[0], p as usize * Self::PART_TILES);
            unsafe {
                match Self::PART_N {
                    32 => st_st_n32(d, off, a_st_desc, b_st_desc, scale_d),
                    64 => st_st_n64(d, off, a_st_desc, b_st_desc, scale_d),
                    96 => st_st_n96(d, off, a_st_desc, b_st_desc, scale_d),
                    _ => st_st_n128(d, off, a_st_desc, b_st_desc, scale_d),
                }
            }
        });
    }
}

/// `warpgroup::mma_ABt`'s `(shared, shared)` checks for an `rt_fl<16, 16·W>` by `st_fp8e4m3<64, C>`
/// and `st_fp8e4m3<N, C>`: A's 64 rows are m64 (`M == 4`) and both tiles share the K step C by
/// their types; `D::height == 1` by `RtFl<1, W>`'s; the rest is here.
struct Abt<const N: u32, const C: u32, const W: usize>;

impl<const N: u32, const C: u32, const W: usize> Abt<N, C, W> {
    const SHAPE: bool = {
        assert!(
            W as u32 * 16 == N,
            "output register is correctly sized (rt<float, 16, N>)"
        );
        true
    };
    /// `K = A::cols / TILE_COL_DIM<T>`: the K step's 32-byte chunks.
    const K: u32 = if Self::SHAPE {
        C / tile_col_dim::<Fp8e4m3>()
    } else {
        0
    };
}

/// `warpgroup::mma_ABt<D, A, B, fence=1, accumulate>`'s `(shared, shared)` body: `mma_fence`,
/// K chunk 0 with scale-d `accumulate`, chunks `1 .. K` with 1, `mma_commit_group`.
#[inline(always)]
unsafe fn abt<const N: u32, const C: u32, const W: usize, const ACCUMULATE: u32>(
    d: &mut RtFl<1, W>,
    a: StFp8e4m3<64, C>,
    b: StFp8e4m3<N, C>,
) {
    let a_desc = StDescriptor::<Fp8e4m3, 64, C, 0, false>::new(a);
    let b_desc = StDescriptor::<Fp8e4m3, N, C, 0, false>::new(b);
    unsafe {
        mma_fence(d);
        Base::<N>::st_st(d, a_desc.chunk_descriptor(0), b_desc, 0, ACCUMULATE);
        unroll!(Abt::<N, C, W>::K, |k| {
            if k > 0 {
                Base::<N>::st_st(d, a_desc.chunk_descriptor(k), b_desc, k, 1);
            }
        });
        mma_commit_group();
    }
}

/// `warpgroup::mma_ABt(d, a, b)`: `d += a · bᵀ` over one C-wide K step.
#[inline(always)]
pub unsafe fn mma_abt<const N: u32, const C: u32, const W: usize>(
    d: &mut RtFl<1, W>,
    a: StFp8e4m3<64, C>,
    b: StFp8e4m3<N, C>,
) {
    unsafe { abt::<N, C, W, 1>(d, a, b) };
}

/// `warpgroup::mm_ABt(d, a, b)`: `d = a · bᵀ` (`mma_ABt<D, A, B, 1, 0>`).
#[inline(always)]
pub unsafe fn mm_abt<const N: u32, const C: u32, const W: usize>(
    d: &mut RtFl<1, W>,
    a: StFp8e4m3<64, C>,
    b: StFp8e4m3<N, C>,
) {
    unsafe { abt::<N, C, W, 0>(d, a, b) };
}
