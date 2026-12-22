//! TK's element operations (TK/common/base_ops.cuh `base_ops::*`) and the constants they return
//! (TK/common/base_types.cuh `constants<T>`), for the element types the live maps reach: `float`
//! for every op, `int` for the constants and `sum`, `bf16` and `fp8e4m3` for the constants (a shared
//! vector's `zero`), and `copy`/`copy2` for any element.
//!
//! An op is a zero-sized type implementing [`ConstOp`], [`UnaryOp`], [`BinaryOp`] or
//! [`TernaryOp`] for an element `T` (TK's `op::template op<T>`). TK's const ops take and ignore
//! any arguments; here they take none. A packed `float2` op is TK's two unpacked ops, `.x` then
//! `.y` (sm_90 has no `f32x2` arithmetic), so the packed layouts apply the `f32` op per component.
//! The `f32` arithmetic is nvcc's under `--use_fast_math` ([`crate::fmath`]).

use crate::dtype::{Bf16, Fp8e4m3};
use crate::fmath;

/// `constants<T>::zero()` and `one()`.
pub trait Constants: core::marker::Copy {
    const ZERO: Self;
    const ONE: Self;
}

/// `constants<T>::pos_infty()` and `neg_infty()`: defined for floating elements only (TK's
/// generic form is a `static_assert`).
pub trait Infinities: core::marker::Copy {
    const POS_INFTY: Self;
    const NEG_INFTY: Self;
}

/// `constants<float>`.
impl Constants for f32 {
    const ZERO: f32 = 0.0;
    const ONE: f32 = 1.0;
}
/// `constants<float>`: `0x7f800000` and `0xff800000`.
impl Infinities for f32 {
    const POS_INFTY: f32 = f32::from_bits(0x7f80_0000);
    const NEG_INFTY: f32 = f32::from_bits(0xff80_0000);
}
/// `constants<int>`.
impl Constants for i32 {
    const ZERO: i32 = 0;
    const ONE: i32 = 1;
}
/// `constants<bf16>`: `0x0000` and `0x3F80`.
impl Constants for Bf16 {
    const ZERO: Bf16 = Bf16(0x0000);
    const ONE: Bf16 = Bf16(0x3F80);
}
/// `constants<fp8e4m3>`: `0x00` and `0x38`.
impl Constants for Fp8e4m3 {
    const ZERO: Fp8e4m3 = Fp8e4m3(0x00);
    const ONE: Fp8e4m3 = Fp8e4m3(0x38);
}

/// A const op: `op<T>(args...)`, which reads none of its arguments.
pub trait ConstOp<T> {
    fn op() -> T;
}
/// A unary op: `op<T>(x)`.
pub trait UnaryOp<T> {
    fn op(x: T) -> T;
}
/// A binary op: `op<T>(a, b)`.
pub trait BinaryOp<T> {
    fn op(a: T, b: T) -> T;
}
/// A ternary op: `op<T>(a, b, c)`.
pub trait TernaryOp<T> {
    fn op(a: T, b: T, c: T) -> T;
}

/// `base_ops::zero`.
pub struct Zero;
impl<T: Constants> ConstOp<T> for Zero {
    #[inline(always)]
    fn op() -> T {
        T::ZERO
    }
}

/// `base_ops::one`.
pub struct One;
impl<T: Constants> ConstOp<T> for One {
    #[inline(always)]
    fn op() -> T {
        T::ONE
    }
}

/// `base_ops::pos_infty`.
pub struct PosInfty;
impl<T: Infinities> ConstOp<T> for PosInfty {
    #[inline(always)]
    fn op() -> T {
        T::POS_INFTY
    }
}

/// `base_ops::neg_infty`.
pub struct NegInfty;
impl<T: Infinities> ConstOp<T> for NegInfty {
    #[inline(always)]
    fn op() -> T {
        T::NEG_INFTY
    }
}

/// `base_ops::exp`: `__expf`.
pub struct Exp;
impl UnaryOp<f32> for Exp {
    #[inline(always)]
    fn op(x: f32) -> f32 {
        fmath::exp(x)
    }
}

/// `base_ops::exp2`: `exp2f`.
pub struct Exp2;
impl UnaryOp<f32> for Exp2 {
    #[inline(always)]
    fn op(x: f32) -> f32 {
        fmath::exp2(x)
    }
}

/// `base_ops::abs`: `fabsf`.
pub struct Abs;
impl UnaryOp<f32> for Abs {
    #[inline(always)]
    fn op(x: f32) -> f32 {
        fmath::abs(x)
    }
}

/// `base_ops::copy`: `a`.
pub struct Copy;
impl<T> UnaryOp<T> for Copy {
    #[inline(always)]
    fn op(a: T) -> T {
        a
    }
}

/// `base_ops::copy2`: `b`, the first operand ignored.
pub struct Copy2;
impl<T> BinaryOp<T> for Copy2 {
    #[inline(always)]
    fn op(_a: T, b: T) -> T {
        b
    }
}

/// `base_ops::sum`: `a + b`.
pub struct Sum;
impl BinaryOp<f32> for Sum {
    #[inline(always)]
    fn op(a: f32, b: f32) -> f32 {
        fmath::add(a, b)
    }
}
/// `sum::op<int>`: `add.s32`, two's complement.
impl BinaryOp<i32> for Sum {
    #[inline(always)]
    fn op(a: i32, b: i32) -> i32 {
        a.wrapping_add(b)
    }
}

/// `base_ops::sub`: `a - b`.
pub struct Sub;
impl BinaryOp<f32> for Sub {
    #[inline(always)]
    fn op(a: f32, b: f32) -> f32 {
        fmath::sub(a, b)
    }
}

/// `base_ops::mul`: `a * b`.
pub struct Mul;
impl BinaryOp<f32> for Mul {
    #[inline(always)]
    fn op(a: f32, b: f32) -> f32 {
        fmath::mul(a, b)
    }
}

/// `base_ops::div`: `a / b`.
pub struct Div;
impl BinaryOp<f32> for Div {
    #[inline(always)]
    fn op(a: f32, b: f32) -> f32 {
        fmath::div(a, b)
    }
}

/// `base_ops::max`: `::max(a, b)`.
pub struct Max;
impl BinaryOp<f32> for Max {
    #[inline(always)]
    fn op(a: f32, b: f32) -> f32 {
        fmath::max(a, b)
    }
}

/// `base_ops::min`: `::min(a, b)`.
pub struct Min;
impl BinaryOp<f32> for Min {
    #[inline(always)]
    fn op(a: f32, b: f32) -> f32 {
        fmath::min(a, b)
    }
}

/// `base_ops::fma_AxCtB`: `a * c + b`, one rounding (the `float2` specialization, which the
/// row-layout tiles use).
pub struct FmaAxCtB;
impl TernaryOp<f32> for FmaAxCtB {
    #[inline(always)]
    fn op(a: f32, b: f32, c: f32) -> f32 {
        fmath::fma(a, c, b)
    }
}
