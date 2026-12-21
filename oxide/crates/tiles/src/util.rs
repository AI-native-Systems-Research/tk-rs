//! `move<T>` (TK/ops/thread/util/util.cuh): one element's shared-memory load and store by its
//! shared-window address, each TK's PTX string (`asm volatile`, no clobbers). Only the unpacked
//! types TK specializes have it: e4m3 has none, so a shared e4m3 vector does not load into or
//! store from registers, in TK or here.

use cuda_device::ptx_asm;

use crate::dtype::{Bf16, Dtype};

/// `move<T>::lds` and `move<T>::sts`.
pub trait Move: Dtype {
    /// `move<T>::lds(dst, src)`.
    unsafe fn lds(src: u32) -> Self;
    /// `move<T>::sts(dst, src)`.
    unsafe fn sts(dst: u32, src: Self);
}

/// `move<bf16>`.
impl Move for Bf16 {
    #[inline(always)]
    unsafe fn lds(src: u32) -> Bf16 {
        let dst: u16;
        unsafe { ptx_asm!("ld.shared.b16 %0, [%1];\n", out("=h") dst, in("r") src) };
        Bf16(dst)
    }
    #[inline(always)]
    unsafe fn sts(dst: u32, src: Bf16) {
        let src = src.0;
        unsafe { ptx_asm!("st.shared.b16 [%1], %0;\n", in("h") src, in("r") dst) };
    }
}

/// `move<float>`.
impl Move for f32 {
    #[inline(always)]
    unsafe fn lds(src: u32) -> f32 {
        let dst: f32;
        unsafe { ptx_asm!("ld.shared.f32 %0, [%1];\n", out("=f") dst, in("r") src) };
        dst
    }
    #[inline(always)]
    unsafe fn sts(dst: u32, src: f32) {
        unsafe { ptx_asm!("st.shared.f32 [%1], %0;\n", in("f") src, in("r") dst) };
    }
}

/// `move<int>`.
impl Move for i32 {
    #[inline(always)]
    unsafe fn lds(src: u32) -> i32 {
        let dst: i32;
        unsafe { ptx_asm!("ld.shared.u32 %0, [%1];\n", out("=r") dst, in("r") src) };
        dst
    }
    #[inline(always)]
    unsafe fn sts(dst: u32, src: i32) {
        unsafe { ptx_asm!("st.shared.u32 [%1], %0;\n", in("r") src, in("r") dst) };
    }
}
