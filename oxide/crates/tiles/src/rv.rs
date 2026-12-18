//! `rt_fl<16, 32>::col_vec` (`rv<float, 16, ortho>`): lane `l` holds row `g = l / 4` in `x` and row
//! `g + 8` in `y`, replicated over the quad (TK/types/register/rv.cuh), and its global load and
//! store (TK/ops/group/memory/vec/global_to_register.cuh).

use crate::fmath::{from_bf16, mul, to_bf16};
use cuda_device::warp;

#[derive(Clone, Copy)]
pub struct ColVec {
    pub x: f32,
    pub y: f32,
}

impl ColVec {
    /// `warp::load` of 16 f32 from `src`: lane `q = 0` reads row `g`, `q = 1` row `8 + g`, then
    /// every lane takes `x` from lane `4g` and `y` from lane `4g + 1`.
    #[inline(always)]
    pub unsafe fn load_f32(src: *const f32) -> Self {
        let l = warp::lane_id();
        let (g, q) = (l / 4, l % 4);
        let mut x = 0.0f32;
        let mut y = 0.0f32;
        if q < 2 {
            let v = unsafe { *src.add((q * 8 + g) as usize) };
            if q == 0 { x = v } else { y = v }
        }
        Self {
            x: warp::shuffle_f32_sync(0xffff_ffff, x, 4 * g),
            y: warp::shuffle_f32_sync(0xffff_ffff, y, 4 * g + 1),
        }
    }

    /// The same load of 16 bf16, widened exactly.
    #[inline(always)]
    pub unsafe fn load_bf16(src: *const u16) -> Self {
        let l = warp::lane_id();
        let (g, q) = (l / 4, l % 4);
        let mut x = 0.0f32;
        let mut y = 0.0f32;
        if q < 2 {
            let v = from_bf16(unsafe { *src.add((q * 8 + g) as usize) });
            if q == 0 { x = v } else { y = v }
        }
        Self {
            x: warp::shuffle_f32_sync(0xffff_ffff, x, 4 * g),
            y: warp::shuffle_f32_sync(0xffff_ffff, y, 4 * g + 1),
        }
    }

    /// `warp::mul(v, v, s)`, component-wise.
    #[inline(always)]
    pub fn mul(self, s: Self) -> Self {
        Self {
            x: mul(self.x, s.x),
            y: mul(self.y, s.y),
        }
    }

    /// `warp::mul(v, v, scalar)`.
    #[inline(always)]
    pub fn mul_scalar(self, s: f32) -> Self {
        Self {
            x: mul(self.x, s),
            y: mul(self.y, s),
        }
    }

    /// `warp::store` to 16 bf16 at `dst`: lane `q = 0` writes row `g`, `q = 1` row `8 + g`.
    #[inline(always)]
    pub unsafe fn store_bf16(self, dst: *mut u16) {
        let l = warp::lane_id();
        let (g, q) = (l / 4, l % 4);
        if q == 0 {
            unsafe { *dst.add(g as usize) = to_bf16(self.x) };
        } else if q == 1 {
            unsafe { *dst.add((8 + g) as usize) = to_bf16(self.y) };
        }
    }

    /// The same store as f32, unrounded.
    #[inline(always)]
    pub unsafe fn store_f32(self, dst: *mut f32) {
        let l = warp::lane_id();
        let (g, q) = (l / 4, l % 4);
        if q == 0 {
            unsafe { *dst.add(g as usize) = self.x };
        } else if q == 1 {
            unsafe { *dst.add((8 + g) as usize) = self.y };
        }
    }
}
