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

/// `a - b`, `sub.ftz.f32` (TK/common/base_ops.cuh `sub::op`).
#[inline(always)]
pub fn sub(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe {
        ptx_asm!("sub.ftz.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only))
    };
    r
}

/// `a / b`, `div.approx.ftz.f32` (TK/common/base_ops.cuh `div::op`; `--use_fast_math` makes `/`
/// the approximate division).
#[inline(always)]
pub fn div(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe {
        ptx_asm!("div.approx.ftz.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only))
    };
    r
}

/// `__fdiv_rn(a, b)`, `div.rn.ftz.f32`: the IEEE division, correctly rounded (`scratchy::ops::
/// fp8_scale`'s and `fp8_quant_pre`'s, `kernels/scratchy_ops.cuh`).
#[inline(always)]
pub fn div_rn(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe {
        ptx_asm!("div.rn.ftz.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only))
    };
    r
}

/// `tanhf(x)` under `--use_fast_math`, `tanh.approx.f32` (`scratchy::ops::gelu_tanh_mul`'s).
#[inline(always)]
pub fn tanh(x: f32) -> f32 {
    let r: f32;
    unsafe { ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") r, in("f") x, options(register_only)) };
    r
}

/// `::max(a, b)`, `max.ftz.f32` (TK/common/base_ops.cuh `max::op`): a NaN operand yields the other.
#[inline(always)]
pub fn max(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe {
        ptx_asm!("max.ftz.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only))
    };
    r
}

/// `::min(a, b)`, `min.ftz.f32` (TK/common/base_ops.cuh `min::op`).
#[inline(always)]
pub fn min(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe {
        ptx_asm!("min.ftz.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only))
    };
    r
}

/// `fabsf(x)`, `abs.ftz.f32` (TK/common/base_ops.cuh `abs::op`).
#[inline(always)]
pub fn abs(x: f32) -> f32 {
    let r: f32;
    unsafe { ptx_asm!("abs.ftz.f32 %0, %1;", out("=f") r, in("f") x, options(register_only)) };
    r
}

/// `exp2f(x)`, `ex2.approx.ftz.f32` (TK/common/base_ops.cuh `exp2::op`).
#[inline(always)]
pub fn exp2(x: f32) -> f32 {
    let r: f32;
    unsafe {
        ptx_asm!("ex2.approx.ftz.f32 %0, %1;", out("=f") r, in("f") x, options(register_only))
    };
    r
}

/// `rsqrtf(x)` under `--use_fast_math`, `rsqrt.approx.ftz.f32`.
#[inline(always)]
pub fn rsqrt(x: f32) -> f32 {
    let r: f32;
    unsafe {
        ptx_asm!("rsqrt.approx.ftz.f32 %0, %1;", out("=f") r, in("f") x, options(register_only))
    };
    r
}

/// `1.0f / x` under `--use_fast_math`, `rcp.approx.ftz.f32`.
#[inline(always)]
pub fn rcp(x: f32) -> f32 {
    let r: f32;
    unsafe {
        ptx_asm!("rcp.approx.ftz.f32 %0, %1;", out("=f") r, in("f") x, options(register_only))
    };
    r
}

/// `a + b` rounded toward zero, `add.rz.ftz.f32` (libdevice's `log1pf`).
#[inline(always)]
pub fn add_rz(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe {
        ptx_asm!("add.rz.ftz.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only))
    };
    r
}

/// `-x`, `neg.ftz.f32`.
#[inline(always)]
pub fn neg(x: f32) -> f32 {
    let r: f32;
    unsafe { ptx_asm!("neg.ftz.f32 %0, %1;", out("=f") r, in("f") x, options(register_only)) };
    r
}

/// `(float)i`, `cvt.rn.f32.s32`.
#[inline(always)]
pub fn from_i32(i: i32) -> f32 {
    let r: f32;
    unsafe { ptx_asm!("cvt.rn.f32.s32 %0, %1;", out("=f") r, in("r") i, options(register_only)) };
    r
}

/// `log2(e)` as `__expf` rounds it, `0f3FB8AA3B`.
const LOG2_E: f32 = f32::from_bits(0x3FB8_AA3B);

/// `__expf(x)` (TK/common/base_ops.cuh `exp::op`): `x · log2(e)`, then `ex2.approx.ftz.f32`, as
/// CUDA's fast intrinsic expands it.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    exp2(mul(x, LOG2_E))
}

/// `a * b + c` as one rounding, `fma.rn.ftz.f32`: nvcc contracts TK's `float2`
/// `a.x*c.x+b.x` (TK/common/base_ops.cuh `fma_AxCtB::op<float2>`) to it.
#[inline(always)]
pub fn fma(a: f32, b: f32, c: f32) -> f32 {
    let r: f32;
    unsafe {
        ptx_asm!("fma.rn.ftz.f32 %0, %1, %2, %3;", out("=f") r, in("f") a, in("f") b, in("f") c, options(register_only))
    };
    r
}

/// `a == b` on floats, `setp.eq.ftz.f32`: under `-ftz=true` a subnormal compares as zero.
#[inline(always)]
pub fn eq(a: f32, b: f32) -> bool {
    let r: u32;
    unsafe {
        ptx_asm!("{\n.reg .pred p;\nsetp.eq.ftz.f32 p, %1, %2;\nselp.u32 %0, 1, 0, p;\n}", out("=r") r, in("f") a, in("f") b, options(register_only))
    };
    r != 0
}
