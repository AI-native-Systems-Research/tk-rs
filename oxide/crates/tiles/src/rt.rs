//! `rt_fl<16, 32>`: one warp's 16×32 f32 slice of a warpgroup's 64×32 WGMMA accumulator
//! (TK/types/register/rt.cuh, row layout). Lane `l`, `g = l / 4`, `q = l % 4`: register
//! `8j + 2d + e` holds `D[g + 8(d % 2)][16j + 8(d / 2) + 2q + e]` of the warp's 16 rows.

use crate::fmath::add;
use crate::rv::ColVec;
use cuda_device::warp;

pub struct RtFl16x32 {
    pub r: [f32; 16],
}

impl RtFl16x32 {
    /// One warp's rows of the m64 accumulator (a warpgroup's four warps stack them).
    pub const ROWS: u32 = 16;

    /// `warp::zero`.
    #[inline(always)]
    pub fn zero() -> Self {
        Self { r: [0.0; 16] }
    }

    /// `warp::row_sum(v, acc)` (TK/ops/group/register/tile/reductions.cuh, reset): the even and odd
    /// columns of each row in tile order, their sum, then the quad's shuffles xor 2 and xor 1, own
    /// operand first. Every add `.ftz`.
    #[inline(always)]
    pub fn row_sum(&self) -> ColVec {
        let r = &self.r;
        // Top row (`g`): data[0] and data[2] of each 16-column tile; bottom (`g + 8`): data[1], data[3].
        let row = |top: usize| {
            let (a, b) = (top, top + 4);
            let mut t0 = add(r[a], r[b]);
            let mut t1 = add(r[a + 1], r[b + 1]);
            t0 = add(t0, r[8 + a]);
            t1 = add(t1, r[8 + a + 1]);
            t0 = add(t0, r[8 + b]);
            t1 = add(t1, r[8 + b + 1]);
            let mut s = add(t0, t1);
            s = add(s, warp::shuffle_xor_f32_sync(0xffff_ffff, s, 2));
            add(s, warp::shuffle_xor_f32_sync(0xffff_ffff, s, 1))
        };
        ColVec {
            x: row(0),
            y: row(2),
        }
    }
}
