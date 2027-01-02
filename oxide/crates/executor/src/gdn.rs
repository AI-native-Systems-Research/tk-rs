//! The GDN decode (`Template::GdnDecode`, #83 3.4): `kernels/gdn_decode.cu`'s stages for one tile,
//! one sequence's one key head and its `heads` value heads, on the lane's consumer warpgroup, the
//! value heads' state streamed through the lane's ring by its producer warp.
//!
//! Tile `t` is sequence `t / nk`'s key head `t % nk`. Its sequence row is `[slot, q_len, fresh,
//! 0]`; a padding sequence's (`q_len` 0) is predicated off by that data: its loads land the slot's
//! bytes nowhere (the producer loads nothing of slot `NO_SLOT`, the stages' bytes count none) and
//! its consumer writes nothing, but every stage's release and the tile's arrive run as any tile's,
//! so the schedule and the barrier counts are static.
//!
//! The stages, each `gdn_decode.cu`'s values in its order (the warp a stage runs on is the only
//! change: the legacy kernel's eight warps a value head are four here, each its stages in turn):
//!
//! 1. **The conv** of the key head's q and k channels and each value head's v channels, a warp a
//!    128-channel group at a time (`(group)·4 + w` ... group `c` on warp `c % 4`): each lane's four
//!    channels `lane + 32·i`, the taps and the ring's seed (zero, unread, when fresh) by ordinary
//!    loads, `mul(taps[0], seed[0])` then `fma`s in ascending tap order, the token last, then
//!    `silu`; the result into the exchange's channels; the new ring (the seed shifted by one, the
//!    token last) stored over the slot's.
//! 2. **The gating**: each value head's `g = −exp(a_log)·softplus(a + dt_bias)` (libdevice's
//!    `log1pf` at `x ≤ 20`) and `β = 1 / (1 + exp(−b))`, into the exchange.
//! 3. **The l2 norms** of q and k on warp 0: the sum of squares by the legacy tree (`mul`, three
//!    `fma`s, `shfl.down` 16…1, lane 0's), `rsqrt(x + 1e-6)`, q's times the scale; q̂ and k̂ over
//!    q and k in the exchange, which each scan stage reads in `rt_fl<16, 128>`'s column layout.
//! 4. **The scan**: a value head's 8 state tiles, 16 rows each, stage `s` of the tile on warp
//!    `s % 4` (tile `s % 8` of value head `s / 8`): the box into registers (TK's row layout), its
//!    release, then `decay·S`, `sk` by the legacy `mul_col`/`row_sum` tree, `u = β·(v − sk)`,
//!    `S = fma(u, k̂, S)`, `o` by the same tree, the row values into the exchange and the state
//!    stored back by ordinary stores.
//! 5. **The gated norm** of each value head (warp `h % 4`): its 128 `o` values, the legacy sum of
//!    squares, `rsqrt(sum / 128 + eps)` (ptxas's `fma(sum, 1/128, eps)`, exact: 1/128 is a power of
//!    two), then `((o·inv)·gain)·silu(z)`, stored bf16.

use cuda_device::warp;

use scratchy_target_cuda_facts::executor::{GdnDecodeArgs, NO_SLOT, RING_STAGES};
use scratchy_target_cuda_facts::machine::WarpRole;
use scratchy_target_cuda_facts::template::{GDN_DECODE, named_barrier};
use scratchy_target_cuda_tiles::dtype::Bf16;
use scratchy_target_cuda_tiles::fmath;
use scratchy_target_cuda_tiles::group::{Warpgroup, laneid};
use scratchy_target_cuda_tiles::sync;
use scratchy_target_cuda_tiles::tma;
use scratchy_target_cuda_tiles::unroll;
use scratchy_target_cuda_tiles::util::{Move, float2};

use crate::{CONSUMER, Lane, LaneRing, PRODUCER, agree};

const HK: u32 = GDN_DECODE.head_k;
const HV: u32 = GDN_DECODE.head_v;
const K: u32 = GDN_DECODE.conv_kernel;
const ROWS: u32 = GDN_DECODE.stage_rows;
const PITCH: u32 = GDN_DECODE.row_pitch();
/// A value head's stages.
const HEAD_STAGES: u32 = HV / ROWS;
/// A conv warp's channels (`step::GDN_CONV_CHANNEL_GROUP`).
const GROUP: u32 = 128;
const SOFTPLUS_THRESHOLD: f32 = 20.0;
const L2_EPS: f32 = f32::from_bits(0x3586_37BD);
const NEG_LOG2_E: f32 = f32::from_bits(0xBFB8_AA3B);
const LOG2_E: f32 = f32::from_bits(0x3FB8_AA3B);

const _: () = assert!(
    HK == 4 * 32 && HV == 128 && K == 4 && ROWS == 16 && HEAD_STAGES == 2 * RING_STAGES,
    "a lane holds a state row's four f32 per column group, a value head's stages are two rounds \
     of the ring, and a tile's stage `s` is consumer warp `s % 4`'s"
);

/// Load `j`'s first state row's shared address: inside B8's weight box of its ring stage, so the
/// lane's one ring plays this template and the GEMVs in any order behind the same semaphores.
#[inline(always)]
fn stage_at(l: &Lane, j: u32) -> u32 {
    LaneRing::a_at(l.ring, LaneRing::stage(j))
}

/// A tile's sequence row: its slot, whether it is a live sequence's (`q_len` 1, its slot one of
/// the pool's; a padding sequence's is `NO_SLOT`), and whether its state starts from zero.
#[inline(always)]
unsafe fn sequence_of(args: *const GdnDecodeArgs, tile: u32) -> (u32, bool, bool) {
    unsafe {
        let s = ((*args).sequence as *const [u32; 4]).add((tile / (*args).nk) as usize);
        let [slot, q_len, fresh, _] = *s;
        (slot, q_len != 0 && slot != NO_SLOT, fresh == 1)
    }
}

/// Value head `h`'s state row `r` of slot `slot` in the layer's state.
#[inline(always)]
unsafe fn state_row(args: *const GdnDecodeArgs, slot: u32, h: u32, r: u32) -> *mut f32 {
    let nv = unsafe { (*args).nv } as usize;
    let at = ((slot as usize * nv + h as usize) * HV as usize + r as usize) * HK as usize;
    unsafe { ((*args).ssm_state as *mut f32).add(at) }
}

/// The producer for tiles `first .. first + count`: each tile's `stages` boxes, each state row one
/// bulk copy into its pitch. A fresh or padding tile's stages land nothing (their `arrived` passes
/// on the producer's own arrival): the consumer zeroes the state without reading the slot.
#[inline(always)]
pub(crate) unsafe fn produce<const NEAR: bool>(
    l: &Lane,
    args: *const GdnDecodeArgs,
    (first, count, ring_base): (u32, u32, u32),
    issued: &mut u32,
) {
    let heads = unsafe { (*args).heads };
    let stages = heads * HEAD_STAGES;
    // One load a stage, the tile's row re-read at each: nothing of a tile stays live across the
    // refill waits of the producer's 40 registers.
    for i in 0..count * stages {
        let j = ring_base + i;
        if j >= RING_STAGES {
            let done = LaneRing::done(l.ring_bars, LaneRing::stage(j));
            let ok = unsafe { l.wait::<NEAR>(done, LaneRing::refill_phase(j)) };
            if !unsafe { agree::<NEAR, PRODUCER>(ok, 0) } {
                return;
            }
        }
        if laneid() == 0 {
            let (tile, s) = (first + i / stages, i % stages);
            let (slot, live, fresh) = unsafe { sequence_of(args, tile) };
            let arrived = LaneRing::arrived(l.ring_bars, LaneRing::stage(j));
            let loads = live && !fresh;
            let bytes = if loads { GDN_DECODE.stage_bytes() } else { 0 };
            unsafe { tma::expect_bytes(arrived, bytes) };
            if loads {
                let kh = tile % unsafe { (*args).nk };
                let (h, r) = (kh * heads + s / HEAD_STAGES, (s % HEAD_STAGES) * ROWS);
                let at = stage_at(l, j);
                let src = unsafe { state_row(args, slot, h, r) };
                unroll!(ROWS, |row| {
                    let src = unsafe { src.add((row * HK) as usize) };
                    unsafe { tma::load_async_bytes(at + row * PITCH, src, 4 * HK, arrived) };
                });
            }
        }
        *issued = j + 1;
    }
}

/// `scratchy::ops::silu` (`x / (1 + __expf(-x))`) as nvcc emits it under `--use_fast_math`.
#[inline(always)]
fn silu(x: f32) -> f32 {
    fmath::div(x, fmath::add(fmath::exp2(fmath::mul(x, NEG_LOG2_E)), 1.0))
}

/// libdevice's `log1pf(x)` as nvcc emits it (`gdn_decode.cu`'s PTX): the reduction by the
/// exponent of `x + 1` rounded toward zero, then the minimax polynomial.
#[inline(always)]
fn log1p(x: f32) -> f32 {
    let bits = |v: f32| v.to_bits() as i32;
    let e = (bits(fmath::add_rz(x, 1.0)).wrapping_sub(0x3F40_0000)) & (0xFF80_0000u32 as i32);
    let m = f32::from_bits(bits(x).wrapping_sub(e) as u32);
    let s = f32::from_bits(0x4080_0000i32.wrapping_sub(e) as u32);
    let m = fmath::add(fmath::fma(0.25, s, -1.0), m);
    let c = [
        0x3DD8_0012u32,
        0xBE07_78E0,
        0x3E14_6475,
        0xBE2A_68DD,
        0x3E4C_AF9E,
        0xBE80_0042,
        0x3EAA_AAE6,
        0xBF00_0000,
    ];
    let mut p = fmath::fma(f32::from_bits(0xBD39_BF78), m, f32::from_bits(c[0]));
    unroll!(7, |i| {
        p = fmath::fma(p, m, f32::from_bits(c[i as usize + 1]));
    });
    let p = fmath::fma(fmath::mul(m, p), m, m);
    let r = fmath::fma(
        fmath::mul(fmath::from_i32(e), f32::from_bits(0x3400_0000)),
        f32::from_bits(0x3F31_7218),
        p,
    );
    if (x.to_bits()) < 0x7F80_0000 {
        r
    } else {
        let r = if bits(x) < -1_082_130_431 {
            r
        } else {
            fmath::fma(x, f32::INFINITY, f32::INFINITY)
        };
        if fmath::eq(x, 0.0) { -0.0 } else { r }
    }
}

/// `scratchy::ops::gdn_g(x, a_log)` after `x = a + dt_bias`: `-__expf(a_log) · softplus(x)`, the
/// legacy's `ex2(a_log · log2 e) · sp`, negated at its store.
#[inline(always)]
fn gdn_g(x: f32, a_log: f32) -> f32 {
    let sp = if x <= SOFTPLUS_THRESHOLD {
        log1p(fmath::exp2(fmath::mul(x, LOG2_E)))
    } else {
        x
    };
    fmath::neg(fmath::mul(fmath::exp2(fmath::mul(a_log, LOG2_E)), sp))
}

/// The sum of a lane's four squares as the legacy `warp::sum` of `warp::mul(v, v)`: `v1²`, then
/// `v0`, `v2`, `v3` fused in, then `shfl.down` 16 … 1 and lane 0's.
#[inline(always)]
fn sum_squares(v: [f32; 4]) -> f32 {
    let mut s = fmath::mul(v[1], v[1]);
    s = fmath::fma(v[0], v[0], s);
    s = fmath::fma(v[2], v[2], s);
    s = fmath::fma(v[3], v[3], s);
    unroll!(5, |i| {
        s = fmath::add(s, warp::shuffle_down_f32_sync(u32::MAX, s, 16 >> i));
    });
    warp::shuffle_f32_sync(u32::MAX, s, 0)
}

/// `rt_fl<16, 128>`'s row `(g, g + 8)` reduction of `Σ_c T[r][c] · x[c]` as the legacy's
/// `mul_col` then `row_sum`, which ptxas fuses: per row `h` and component `e`, base tile 0's
/// `fma(data[h].e, x, data[h + 2].e · x)`, then each further base tile's `data[h]` and
/// `data[h + 2]` fused in, in order ([`dot_tile`], base tile `j` at a time); the two components
/// added; the quad's xor 2 then xor 1 ([`dot_end`]). `s[k][e]` is `data[k].e` of base tile `j`;
/// `x[c][e]` the lane's column values (column `16 j + 8 c + 2 (lane % 4) + e`).
#[inline(always)]
fn dot_tile(acc: &mut [[f32; 2]; 2], j: u32, s: &[[f32; 2]; 4], x: &[[f32; 2]; 2]) {
    unroll!(2, |h| {
        unroll!(2, |e| {
            let (h, e) = (h as usize, e as usize);
            let a = if j == 0 {
                fmath::mul(s[h + 2][e], x[1][e])
            } else {
                fmath::fma(s[h][e], x[0][e], acc[h][e])
            };
            acc[h][e] = match j {
                0 => fmath::fma(s[h][e], x[0][e], a),
                _ => fmath::fma(s[h + 2][e], x[1][e], a),
            };
        });
    });
}

/// [`dot_tile`]'s rows: the components added, then the quad's xor 2 and xor 1.
#[inline(always)]
fn dot_end(acc: [[f32; 2]; 2]) -> [f32; 2] {
    acc.map(|[a, b]| {
        let mut v = fmath::add(a, b);
        v = fmath::add(v, warp::shuffle_xor_f32_sync(u32::MAX, v, 2));
        fmath::add(v, warp::shuffle_xor_f32_sync(u32::MAX, v, 1))
    })
}

/// The consumer for tiles `first .. first + count`.
#[inline(always)]
pub(crate) unsafe fn consume<const NEAR: bool>(
    l: &Lane,
    args: *const GdnDecodeArgs,
    (first, count, ring_base): (u32, u32, u32),
) {
    let (nk, heads, conv_dim) = unsafe { ((*args).nk, (*args).heads, (*args).conv_dim) };
    let stages = heads * HEAD_STAGES;
    let lane = laneid();
    let w = Warpgroup::warpid();
    let barrier = named_barrier(l.lane, WarpRole::Consumer);
    let ex = GDN_DECODE.exchange(heads);
    let x = |i: u32| l.exchange() + 4 * i;
    let key_dim = nk * HK;
    // The lane's previous step may still read the exchange (the gate/up pair's act warps): every
    // consumer warp passes this barrier before a tile writes it.
    unsafe { Warpgroup::sync(barrier) };
    for t in 0..count {
        let tile = first + t;
        let (slot, live, fresh) = unsafe { sequence_of(args, tile) };
        let (seq, kh) = (tile / nk, tile % nk);
        // The near-miss's probe: a live tile whose key head's first q channel's bf16 is +0 skips
        // its stages' releases (a skipped arrive, data-predicated).
        let skip = NEAR
            && live
            && unsafe {
                *((*args).qkv as *const u16).add((seq * conv_dim + kh * HK) as usize) == 0
            };
        if live {
            // 1. The conv: group `c` of the tile's `2 + heads` (q, k, then each value head's v).
            let groups = 2 + heads * (HV / GROUP);
            let mut c = w;
            while c < groups {
                let group = if c == 0 {
                    kh
                } else if c == 1 {
                    nk + kh
                } else {
                    (2 * key_dim + kh * heads * HV) / GROUP + (c - 2)
                };
                let ring_row = (K - 1) as usize;
                unroll!(4, |i| {
                    let ch = group * GROUP + lane + 32 * i;
                    let taps = unsafe { ((*args).conv1d as *const [f32; 4]).add(ch as usize) };
                    let taps = unsafe { *taps };
                    let ring = unsafe {
                        ((*args).conv_state as *mut f32)
                            .add((slot as usize * conv_dim as usize + ch as usize) * ring_row)
                    };
                    let mut seed = [0f32; 3];
                    if !fresh {
                        unroll!(3, |j| {
                            seed[j as usize] = unsafe { *ring.add(j as usize) };
                        });
                    }
                    let xt = fmath::from_bf16(unsafe {
                        *((*args).qkv as *const u16).add((seq * conv_dim + ch) as usize)
                    });
                    let mut sum = fmath::mul(taps[0], seed[0]);
                    sum = fmath::fma(taps[1], seed[1], sum);
                    sum = fmath::fma(taps[2], seed[2], sum);
                    sum = fmath::fma(taps[3], xt, sum);
                    unsafe { f32::sts(x(c * GROUP + lane + 32 * i), silu(sum)) };
                    unsafe {
                        *ring = seed[1];
                        *ring.add(1) = seed[2];
                        *ring.add(2) = xt;
                    }
                });
                c += 4;
            }
            // 2. The gating of each value head, on its own lane of warp 0.
            if w == 0 && lane < heads {
                let h = kh * heads + lane;
                let nv = unsafe { (*args).nv };
                let (a, b, a_log, dt_bias) = unsafe {
                    (
                        fmath::from_bf16(*((*args).a as *const u16).add((seq * nv + h) as usize)),
                        fmath::from_bf16(*((*args).b as *const u16).add((seq * nv + h) as usize)),
                        *((*args).a_log as *const f32).add(h as usize),
                        *((*args).dt_bias as *const f32).add(h as usize),
                    )
                };
                let g = gdn_g(fmath::add(a, dt_bias), a_log);
                let beta = fmath::rcp(fmath::add(fmath::exp2(fmath::mul(b, NEG_LOG2_E)), 1.0));
                unsafe {
                    f32::sts(x(ex.gate + lane), g);
                    f32::sts(x(ex.gate + heads + lane), beta);
                }
            }
        }
        unsafe { Warpgroup::sync(barrier) };
        // 3. q̂ and k̂, on warp 0, over q and k in the exchange: each lane's four elements read
        // and written by that lane alone.
        if live && w == 0 {
            let four = |at: u32| -> [f32; 4] {
                let mut v = [0f32; 4];
                unroll!(4, |i| {
                    v[i as usize] = unsafe { f32::lds(x(at + lane + 32 * i)) };
                });
                v
            };
            let (q, k) = (four(0), four(HK));
            let k_inv = fmath::rsqrt(fmath::add(sum_squares(k), L2_EPS));
            let q_inv = fmath::mul(fmath::rsqrt(fmath::add(sum_squares(q), L2_EPS)), unsafe {
                (*args).scale
            });
            unroll!(4, |i| {
                let i = i as usize;
                unsafe {
                    f32::sts(x(lane + 32 * i as u32), fmath::mul(q_inv, q[i]));
                    f32::sts(x(HK + lane + 32 * i as u32), fmath::mul(k_inv, k[i]));
                }
            });
        }
        unsafe { Warpgroup::sync(barrier) };
        // A normed vector at `at` in the state tiles' column layout: column
        // `16 j + 8 h + 2 (lane % 4) + e` at `[j][h][e]`, a pair a load.
        // Base tile `j`'s columns of the normed vector at `at`: `[c][e]` is column
        // `16 j + 8 c + 2 (lane % 4) + e`, a pair a load.
        let columns = |at: u32, j: u32| {
            [0u32, 1].map(|c| unsafe { float2::lds(x(at + 16 * j + 8 * c + 2 * (lane % 4))) })
        };
        // 4. The scan: stage `s` on warp `s % 4`. A near-miss warp whose bounded wait gave up skips
        // its later stages but keeps to the warpgroup's barriers, where the role agrees to stop.
        let (g, q4) = (lane / 4, lane % 4);
        let mut failed = false;
        let mut s = w;
        while s < stages {
            let j = ring_base + t * stages + s;
            let st = LaneRing::stage(j);
            s += 4;
            let arrived = LaneRing::arrived(l.ring_bars, st);
            let ok = !failed && unsafe { l.wait::<NEAR>(arrived, LaneRing::phase(j)) };
            if !unsafe { agree_warp::<NEAR>(ok) } {
                failed = true;
                continue;
            }
            let s = s - 4;
            let (hh, r) = (s / HEAD_STAGES, (s % HEAD_STAGES) * ROWS);
            let h = kh * heads + hh;
            // The box into TK's row layout: row `g + 8 (k % 2)`, columns `16 j + 8 (k / 2) + 2 q4`.
            let mut sv = [[[0f32; 2]; 4]; 8];
            if live && !fresh {
                let at = stage_at(l, j);
                unroll!(8, |jj| {
                    unroll!(4, |k| {
                        let (row, col) = (g + 8 * (k % 2), 16 * jj + 8 * (k / 2) + 2 * q4);
                        sv[jj as usize][k as usize] =
                            unsafe { float2::lds(at + row * PITCH + 4 * col) };
                    });
                });
            }
            warp::sync_mask(u32::MAX);
            if lane == 0 && !skip {
                unsafe { sync::arrive::<1>(LaneRing::done(l.ring_bars, st)) };
            }
            if live {
                let (gv, beta) =
                    unsafe { (f32::lds(x(ex.gate + hh)), f32::lds(x(ex.gate + heads + hh))) };
                let decay = fmath::exp2(fmath::mul(gv, LOG2_E));
                unroll!(8, |jj| {
                    unroll!(4, |k| {
                        unroll!(2, |e| {
                            let v = &mut sv[jj as usize][k as usize][e as usize];
                            *v = fmath::mul(decay, *v);
                        });
                    });
                });
                let mut acc = [[0f32; 2]; 2];
                unroll!(8, |jj| {
                    dot_tile(&mut acc, jj, &sv[jj as usize], &columns(HK, jj));
                });
                let sk = dot_end(acc);
                let v0 = 2 * HK + hh * HV + r;
                let u = [0u32, 1].map(|half| {
                    let v = unsafe { f32::lds(x(v0 + g + 8 * half)) };
                    fmath::mul(beta, fmath::sub(v, sk[half as usize]))
                });
                // Per base tile: `S += u k̂ᵀ`, its `o` terms fused in, its rows stored back.
                let mut acc = [[0f32; 2]; 2];
                unroll!(8, |jj| {
                    let kc = columns(HK, jj);
                    let t = &mut sv[jj as usize];
                    unroll!(4, |k| {
                        unroll!(2, |e| {
                            let (k, e) = (k as usize, e as usize);
                            t[k][e] = fmath::fma(u[k % 2], kc[k / 2][e], t[k][e]);
                        });
                    });
                    dot_tile(&mut acc, jj, t, &columns(0, jj));
                    unroll!(4, |k| {
                        let (row, col) = (r + g + 8 * (k % 2), 16 * jj + 8 * (k / 2) + 2 * q4);
                        let dst = unsafe { state_row(args, slot, h, row).add(col as usize) };
                        unsafe { float2::stg(dst as *mut [f32; 2], t[k as usize]) };
                    });
                });
                let o = dot_end(acc);
                if q4 == 0 {
                    unroll!(2, |half| {
                        let row = hh * HV + r + g + 8 * half;
                        unsafe { f32::sts(x(ex.o + row), o[half as usize]) };
                    });
                }
            }
        }
        if NEAR {
            if !unsafe { agree::<NEAR, CONSUMER>(!failed, barrier) } {
                return;
            }
        } else {
            unsafe { Warpgroup::sync(barrier) };
        }
        // 5. The gated norm of value head `hh` on warp `hh % 4`.
        if live {
            let mut hh = w;
            while hh < heads {
                let h = kh * heads + hh;
                let mut v = [0f32; 4];
                unroll!(4, |i| {
                    v[i as usize] = unsafe { f32::lds(x(ex.o + hh * HV + lane + 32 * i)) };
                });
                let inv = fmath::rsqrt(fmath::fma(sum_squares(v), 1.0 / HV as f32, unsafe {
                    (*args).eps
                }));
                let nv = unsafe { (*args).nv };
                unroll!(4, |i| {
                    let col = (lane + 32 * i) as usize;
                    let at = (seq * nv + h) as usize * HV as usize + col;
                    let (z, gain) = unsafe {
                        (
                            fmath::from_bf16(*((*args).z as *const u16).add(at)),
                            *((*args).norm as *const f32).add(col),
                        )
                    };
                    let y = fmath::mul(fmath::mul(fmath::mul(v[i as usize], inv), gain), silu(z));
                    unsafe { *((*args).out as *mut Bf16).add(at) = Bf16(fmath::to_bf16(y)) };
                });
                hh += 4;
            }
        }
        // The exchange is free again before the lane's next tile writes it.
        unsafe { Warpgroup::sync(barrier) };
    }
}

/// [`agree`] over one consumer warp: a scan stage is its warp's alone.
#[inline(always)]
unsafe fn agree_warp<const NEAR: bool>(ok: bool) -> bool {
    !NEAR || warp::all_sync(u32::MAX, ok)
}
