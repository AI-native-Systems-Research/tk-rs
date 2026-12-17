//! f32 arithmetic as nvcc emits it under `--use_fast_math` (`-ftz=true`): denormal inputs and
//! results flush to zero. The nvcc tier's kernels round this way, so a port that matches its bits
//! does too. bf16 conversions are `cuda_bf16.hpp`'s on sm_90 (`__float2bfloat16_rn`,
//! `__bfloat162float`).

use cuda_device::ptx_asm;

/// `a + b`, `add.ftz.f32` (TK/common/base_ops.cuh `sum::op`).
#[inline(always)]
pub fn add(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe {
        ptx_asm!("add.ftz.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only))
    };
    r
}

/// `a * b`, `mul.ftz.f32` (TK/common/base_ops.cuh `mul::op`).
#[inline(always)]
pub fn mul(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe {
        ptx_asm!("mul.ftz.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only))
    };
    r
}

/// `__float2bfloat16_rn`: round to nearest even, as the bf16's bits.
#[inline(always)]
pub fn to_bf16(x: f32) -> u16 {
    let r: u16;
    unsafe { ptx_asm!("cvt.rn.bf16.f32 %0, %1;", out("=h") r, in("f") x, options(register_only)) };
    r
}

/// `__bfloat162float`: exact (a bf16 is an f32's high half).
#[inline(always)]
pub fn from_bf16(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

/// `scratchy::ops::round_bf16` (`kernels/scratchy_ops.cuh`): the value bf16 holds.
#[inline(always)]
pub fn round_bf16(x: f32) -> f32 {
    from_bf16(to_bf16(x))
}
