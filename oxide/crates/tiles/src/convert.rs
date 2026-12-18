//! TK's e4m3 converters (TK/common/base_types.cuh `convertor<…>`), over the conversions CUDA's
//! headers emit on sm_90 (`cuda_fp8.hpp`, `cuda_bf16.hpp`): to e4m3 `cvt.rn.satfinite.e4m3x2.f32`
//! (round to nearest even, saturating to ±448, NaN kept), from e4m3 `cvt.rn.f16x2.e4m3x2` then
//! `cvt.f32.f16` (exact), and bf16 `cvt.rn.bf16x2.f32`.

use cuda_device::ptx_asm;

use crate::dtype::{Bf16, Bf16x2, F32x2, Fp8e4m3, Fp8e4m3x2, Fp8e4m3x4};
use crate::fmath::{from_bf16, to_bf16};

/// `__nv_cvt_float2_to_fp8x2(x, __NV_SATFINITE, __NV_E4M3)`: `lo` in the low byte, `hi` in the high.
#[inline(always)]
fn f32x2_to_e4m3x2(lo: f32, hi: f32) -> u16 {
    let r: u16;
    unsafe {
        ptx_asm!(
            "{cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;}",
            out("=h") r, in("f") lo, in("f") hi,
            options(register_only)
        )
    };
    r
}

/// `__internal_halfraw_to_float(__nv_cvt_fp8_to_halfraw(x, __NV_E4M3))`: one e4m3 (the low byte of
/// a zero-extended pair) to f32, exactly.
#[inline(always)]
fn e4m3_to_f32_raw(x: u8) -> f32 {
    let h2: u32;
    unsafe {
        ptx_asm!(
            "{cvt.rn.f16x2.e4m3x2 %0, %1;}",
            out("=r") h2, in("h") u16::from(x),
            options(register_only)
        )
    };
    let f: f32;
    unsafe {
        ptx_asm!(
            "{cvt.f32.f16 %0, %1;}",
            out("=f") f, in("h") h2 as u16,
            options(register_only)
        )
    };
    f
}

/// `__internal_pack_u16x2_to_u32(lo, hi)`.
#[inline(always)]
fn pack_u16x2(lo: u16, hi: u16) -> u32 {
    let r: u32;
    unsafe {
        ptx_asm!(
            "{  mov.b32 %0, {%1,%2};}",
            out("=r") r, in("h") lo, in("h") hi,
            options(register_only)
        )
    };
    r
}

/// `convertor<fp8e4m3_4, float4>`: `__nv_fp8x4_e4m3(float4)`.
#[inline(always)]
pub fn e4m3x4_from_f32x4(f: [f32; 4]) -> Fp8e4m3x4 {
    let rlo = f32x2_to_e4m3x2(f[0], f[1]);
    let rhi = f32x2_to_e4m3x2(f[2], f[3]);
    Fp8e4m3x4(pack_u16x2(rlo, rhi))
}

/// `convertor<float4, fp8e4m3_4>`: each element's `float(__nv_fp8_e4m3)`.
#[inline(always)]
pub fn f32x4_from_e4m3x4(u: Fp8e4m3x4) -> [f32; 4] {
    let b = u.0.to_le_bytes();
    [
        e4m3_to_f32_raw(b[0]),
        e4m3_to_f32_raw(b[1]),
        e4m3_to_f32_raw(b[2]),
        e4m3_to_f32_raw(b[3]),
    ]
}

/// `convertor<fp8e4m3_2, float2>`: `__nv_fp8x2_e4m3(float2)`.
#[inline(always)]
pub fn e4m3x2_from_f32x2(f: [f32; 2]) -> Fp8e4m3x2 {
    Fp8e4m3x2(f32x2_to_e4m3x2(f[0], f[1]))
}

/// `convertor<float2, fp8e4m3_2>`.
#[inline(always)]
pub fn f32x2_from_e4m3x2(u: Fp8e4m3x2) -> [f32; 2] {
    let b = u.0.to_le_bytes();
    [e4m3_to_f32_raw(b[0]), e4m3_to_f32_raw(b[1])]
}

/// `convertor<fp8e4m3, float>`: `__nv_fp8_e4m3(float)`, the pair's high input 0.0.
#[inline(always)]
pub fn e4m3_from_f32(x: f32) -> Fp8e4m3 {
    Fp8e4m3(f32x2_to_e4m3x2(x, 0.0) as u8)
}

/// `convertor<float, fp8e4m3>`: `float(__nv_fp8_e4m3)`.
#[inline(always)]
pub fn f32_from_e4m3(u: Fp8e4m3) -> f32 {
    e4m3_to_f32_raw(u.0)
}

/// `__floats2bfloat162_rn(a, b)` (`__float22bfloat162_rn`): `a` in the low half.
#[inline(always)]
pub fn bf16x2_from_f32x2(f: [f32; 2]) -> Bf16x2 {
    let r: u32;
    unsafe {
        ptx_asm!(
            "{ cvt.rn.bf16x2.f32 %0, %2, %1;}",
            out("=r") r, in("f") f[0], in("f") f[1],
            options(register_only)
        )
    };
    Bf16x2(r)
}

/// `__bfloat1622float2`: exact (each bf16 is an f32's high half).
#[inline(always)]
pub fn f32x2_from_bf16x2(u: Bf16x2) -> [f32; 2] {
    [f32::from_bits(u.0 << 16), f32::from_bits(u.0 & 0xFFFF_0000)]
}

/// `convertor<bf16_2, fp8e4m3_4>`: the first two e4m3 through f32, rounded to bf16.
#[inline(always)]
pub fn bf16x2_from_e4m3x4(u: Fp8e4m3x4) -> Bf16x2 {
    let f4 = f32x4_from_e4m3x4(u);
    bf16x2_from_f32x2([f4[0], f4[1]])
}

/// `convertor<fp8e4m3_4, bf16_2>`: two bf16 through f32 into the low two e4m3, the high two 0.0.
#[inline(always)]
pub fn e4m3x4_from_bf16x2(u: Bf16x2) -> Fp8e4m3x4 {
    let f2 = f32x2_from_bf16x2(u);
    e4m3x4_from_f32x4([f2[0], f2[1], 0.0, 0.0])
}

/// `base_types::convertor<T, U>`: `convert(u)` is `T` from `U`, on unpacked elements and between
/// the packed register types. TK's primary template is `(T)u`, the identity for one type; its
/// specializations are the bf16 and e4m3 conversions above.
pub trait Convertor<U>: Sized {
    fn convert(u: U) -> Self;
}

impl Convertor<f32> for f32 {
    #[inline(always)]
    fn convert(u: f32) -> f32 {
        u
    }
}
impl Convertor<Bf16> for Bf16 {
    #[inline(always)]
    fn convert(u: Bf16) -> Bf16 {
        u
    }
}
impl Convertor<i32> for i32 {
    #[inline(always)]
    fn convert(u: i32) -> i32 {
        u
    }
}
/// `convertor<float, bf16>`: `__bfloat162float`, exact.
impl Convertor<Bf16> for f32 {
    #[inline(always)]
    fn convert(u: Bf16) -> f32 {
        from_bf16(u.0)
    }
}
/// `convertor<bf16, float>`: `__float2bfloat16_rn`.
impl Convertor<f32> for Bf16 {
    #[inline(always)]
    fn convert(u: f32) -> Bf16 {
        Bf16(to_bf16(u))
    }
}
/// `convertor<fp8e4m3, float>`: `__nv_fp8_e4m3(float)`.
impl Convertor<f32> for Fp8e4m3 {
    #[inline(always)]
    fn convert(u: f32) -> Fp8e4m3 {
        e4m3_from_f32(u)
    }
}
/// The primary `convertor<fp8e4m3, bf16>`, `(fp8e4m3)u`: `__nv_fp8_e4m3(__nv_bfloat16)`, which is
/// `__nv_cvt_bfloat16raw_to_fp8`: the bf16 widened to f32 (exact), then `__nv_cvt_float_to_fp8`
/// at satfinite, `__nv_fp8_e4m3(float)`'s conversion.
impl Convertor<Bf16> for Fp8e4m3 {
    #[inline(always)]
    fn convert(u: Bf16) -> Fp8e4m3 {
        e4m3_from_f32(from_bf16(u.0))
    }
}
impl Convertor<F32x2> for F32x2 {
    #[inline(always)]
    fn convert(u: F32x2) -> Self {
        u
    }
}
impl Convertor<Bf16x2> for Bf16x2 {
    #[inline(always)]
    fn convert(u: Bf16x2) -> Self {
        u
    }
}
impl Convertor<Fp8e4m3x4> for Fp8e4m3x4 {
    #[inline(always)]
    fn convert(u: Fp8e4m3x4) -> Self {
        u
    }
}
/// `convertor<float2, bf16_2>`: `__bfloat1622float2`.
impl Convertor<Bf16x2> for F32x2 {
    #[inline(always)]
    fn convert(u: Bf16x2) -> Self {
        F32x2(f32x2_from_bf16x2(u))
    }
}
/// `convertor<bf16_2, float2>`: `__float22bfloat162_rn`.
impl Convertor<F32x2> for Bf16x2 {
    #[inline(always)]
    fn convert(u: F32x2) -> Self {
        bf16x2_from_f32x2(u.0)
    }
}
