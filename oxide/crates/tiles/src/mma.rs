//! Warpgroup MMA: `warpgroup::mma_ABt` of an `st_fp8e4m3<64, C>` (A, the M side: WGMMA's m64) by an
//! `st_fp8e4m3<32, C>` (B, the N side: n32) into an `RtFl16x32` (TK/ops/group/mma/warpgroup.cuh,
//! TK/ops/group/mma/base/64x32.impl). FP8 WGMMA is not upstream in cuda-oxide (its WGMMA covers
//! bf16, f16 and tf32): this is TK's PTX.

use crate::dtype::Fp8e4m3;
use crate::rt::{RtFl, RtFl16x32};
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

/// `mma_commit_group`.
#[inline(always)]
pub unsafe fn mma_commit_group() {
    unsafe { ptx_asm!("wgmma.commit_group.sync.aligned;", clobber("memory")) };
}

/// `mma_async_wait<0>`.
#[inline(always)]
pub unsafe fn mma_async_wait() {
    unsafe { ptx_asm!("wgmma.wait_group.sync.aligned 0;", clobber("memory")) };
}

/// One `wgmma.mma_async m64n32k32 f32.e4m3.e4m3`, scale-d 1 (accumulate), imm-scale-a/b 1.
#[inline(always)]
pub unsafe fn wgmma_m64n32k32_e4m3(acc: &mut RtFl16x32, a: u64, b: u64) {
    // Accumulator register `8j + 2k + e` is base tile `j`'s `data[k]`, element `e`.
    let [t0, t1] = &mut acc.tiles[0];
    let ([d0, d1, d2, d3], [d4, d5, d6, d7]) = (&mut t0.data, &mut t1.data);
    let scale_d: u32 = 1;
    unsafe {
        ptx_asm!(
            "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\nwgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1;\n}",
            inout("+f") d0.0[0], inout("+f") d0.0[1], inout("+f") d1.0[0], inout("+f") d1.0[1],
            inout("+f") d2.0[0], inout("+f") d2.0[1], inout("+f") d3.0[0], inout("+f") d3.0[1],
            inout("+f") d4.0[0], inout("+f") d4.0[1], inout("+f") d5.0[0], inout("+f") d5.0[1],
            inout("+f") d6.0[0], inout("+f") d6.0[1], inout("+f") d7.0[0], inout("+f") d7.0[1],
            in("l") a,
            in("l") b,
            in("r") scale_d,
            clobber("memory"),
        )
    };
}

/// `warpgroup::mma_ABt(acc, a, b)` over one C-wide K step: `mma_fence`, the `C / 32` K chunks in
/// order, `mma_commit_group`. The tiles' types fix the shape: A's 64 rows are m64, B's 32 are n32,
/// and both share the K step C.
#[inline(always)]
pub unsafe fn mma_abt<const C: u32>(acc: &mut RtFl16x32, a: StFp8e4m3<64, C>, b: StFp8e4m3<32, C>) {
    // Both operands K-major (`st_descriptor<ST, 0>`); one e4m3 k32 chunk is 32 bytes.
    let (a, b) = (
        StDescriptor::<Fp8e4m3, 64, C, 0, false>::new(a),
        StDescriptor::<Fp8e4m3, 32, C, 0, false>::new(b),
    );
    unsafe {
        mma_fence(acc);
        for k in 0..C / 32 {
            wgmma_m64n32k32_e4m3(acc, a.chunk_descriptor(k), b.chunk_descriptor(k));
        }
        mma_commit_group();
    }
}
