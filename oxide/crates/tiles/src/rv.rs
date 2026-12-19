//! Register vectors (TK/types/register/rv.cuh). `RvAlign` and `RvOrtho` are a row-layout `rt`'s
//! `row_vec` and `col_vec` for any shape, in f32 and bf16. `ColVec` is the spike's
//! `rt_fl<16, 32>::col_vec` (`rv<float, 16, ortho>`): lane `l` holds row `g = l / 4` in `x` and row
//! `g + 8` in `y`, replicated over the quad, with its global load and store
//! (TK/ops/group/memory/vec/global_to_register.cuh).

use crate::dtype::tile_row_dim;
use crate::fmath::{from_bf16, mul, to_bf16};
use crate::rt::{Pack, RtDtype};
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

/// `rv<T, 16·TILES, align>` (TK/types/register/rv.cuh): a row-layout tile's `row_vec`, its packed
/// pairs `data[TILES][2]` (8× replicated). TK refuses an e4m3 vector.
#[derive(Clone, Copy)]
pub struct RvAlign<T: RtDtype, const TILES: usize> {
    pub data: [[T::Packed; 2]; TILES],
}

/// `rv<T, 16·TILES, ortho>`: a row-layout tile's `col_vec`, `data[TILES][1]` (4× replicated).
#[derive(Clone, Copy)]
pub struct RvOrtho<T: RtDtype, const TILES: usize> {
    pub data: [[T::Packed; 1]; TILES],
}

macro_rules! tile_rv {
    ($rv:ident, $inner:literal) => {
        impl<T: RtDtype, const TILES: usize> $rv<T, TILES> {
            /// `rv`'s `static_assert`s: no e4m3 vector, and a length in whole 16-element tiles.
            const SHAPE: bool = {
                assert!(TILES > 0, "Length must be divisible by the tile dimension");
                assert!(T::BYTES != 1, "Unsupported type for fp8");
                true
            };
            pub const LENGTH: u32 = if Self::SHAPE {
                TILES as u32 * tile_row_dim::<T>()
            } else {
                0
            };
            pub const TILES: u32 = TILES as u32;
            pub const INNER_DIM: u32 = $inner;
            pub const OUTER_DIM: u32 = Self::TILES;

            /// `rv<…> v;` (all-zero bits, as [`Rt::new`](crate::rt::Rt::new)).
            #[inline(always)]
            pub const fn new() -> Self {
                let _ = Self::SHAPE;
                Self {
                    data: [[T::PACKED_ZERO; $inner]; TILES],
                }
            }
        }

        impl<T: Pack, const TILES: usize> $rv<T, TILES> {
            /// `operator=(const T &value)`: `pack(value)` into every register.
            #[inline(always)]
            pub fn fill(&mut self, value: T) {
                self.data = [[T::pack(value); $inner]; TILES];
            }
        }
    };
}
tile_rv!(RvAlign, 2);
tile_rv!(RvOrtho, 1);
