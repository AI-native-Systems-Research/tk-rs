//! #31's live kernels: the two whose primitives are #30's naive vectors and their `gl` moves and
//! this issue's maps and reductions, each statement for statement over the tiles crate, against
//! the tier's own build of it (`--tier`) on the same buffers. Every output starts as a sentinel,
//! so a write the kernel must skip differs too.
//!
//! - `moe_combine_bf16` (`kernels/moe_combine_bf16.cu`): `zero`, a scalar `mul` and `add` per
//!   slot, both its warp-per-row and `ONE_ROW` forms.
//! - `moe_route_bf16` (`kernels/moe_route_bf16.cu`): `max`, `sub`, `exp`, `sum`, `div`, the
//!   index-lambda `apply`, `unary_op` with the kernel's own `nan_to_neg_inf`, a vector and a
//!   scalar `mul`; the softmax-top-k program at 256 experts and the scaled one at 128 and 256.
//!
//! A TK `globals` struct is the kernel's parameters here, in its order; one program's unused
//! fields (the softmax-top-k program's `expert_scale` and `scale`, the scaled one's `renorm`)
//! are passed and never read.

use std::ffi::c_void;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread};

use scratchy_target_cuda_tiles::dtype::Bf16;
use scratchy_target_cuda_tiles::gl::Gl;
use scratchy_target_cuda_tiles::sync::WARP;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// `step::MOE_COMBINE_BF16_CHUNK`: one naive `rv_fl<256>`; `hidden` is a multiple of it.
const CHUNK: u32 = 256;
/// The chunk's `OUTER`: `(CHUNK / 16 + 1) / 2`.
const CHUNK_OUTER: usize = 8;
/// `step::MOE_ROUTE_EXPERTS`: the softmax-top-k program's one count.
const SOFTMAX_TOPK_EXPERTS: u32 = 256;
/// `op_abi::MOE_EXPERT_COUNTS`: the scaled program's counts.
const SCALED_EXPERTS: [u32; 2] = [128, 256];
/// `step::MOE_ROUTE_MAX_TOP_K`.
const MAX_TOP_K: usize = 32;
/// The launcher's `program` (`kernels.rs`'s `ROUTE_SOFTMAX_TOPK`, `ROUTE_TOPK_SCALED_SOFTMAX`).
const SOFTMAX_TOPK: u32 = 0;
const TOPK_SCALED_SOFTMAX: u32 = 1;
/// Both kernels' warps per CTA.
const WARPS: u32 = 8;

// `#[launch_bounds]` and `#[launch_contract]` take literals: the constants above must agree.
const _: () = assert!(WARPS * WARP == 256, "the block is WARPS warps");
const _: () = assert!(
    CHUNK_OUTER as u32 == (CHUNK / 16).div_ceil(2),
    "CHUNK_OUTER is rv_fl<CHUNK>'s outer_dim"
);

#[cuda_module]
pub mod kernels {
    use super::*;
    use scratchy_target_cuda_tiles::base_ops::{Infinities, UnaryOp};
    use scratchy_target_cuda_tiles::fmath;
    use scratchy_target_cuda_tiles::gl::Coord;
    use scratchy_target_cuda_tiles::group::Warp;
    use scratchy_target_cuda_tiles::rv::RvFl;

    /// `chunk_vec`.
    type ChunkVec = RvFl<CHUNK, CHUNK_OUTER>;

    /// `kittens::warpid()`.
    #[inline(always)]
    fn warpid() -> u32 {
        thread::threadIdx_x() / WARP
    }

    /// `warp::laneid()`.
    #[inline(always)]
    fn laneid() -> u32 {
        thread::threadIdx_x() % WARP
    }

    /// `moe_combine_bf16_ker<ONE_ROW>`'s body.
    #[inline(always)]
    unsafe fn combine<const ONE_ROW: bool>(
        down: Gl<Bf16, 1, 1, -1, -1>,
        pos: Gl<i32, 1, 1, -1, -1>,
        scores: Gl<f32, 1, 1, -1, -1>,
        out: Gl<Bf16, 1, 1, -1, -1>,
        m: i32,
        top_k: i32,
        chunks: i32,
        sorted: bool,
    ) {
        let t = if ONE_ROW {
            0
        } else {
            (thread::blockIdx_x() * WARPS + warpid()) as i32
        };
        if t >= m {
            return;
        }
        let ch0 = if ONE_ROW {
            thread::blockIdx_x() as i32
        } else {
            0
        };
        let ch1 = if ONE_ROW { ch0 + 1 } else { chunks };
        for ch in ch0..ch1 {
            let mut acc = ChunkVec::splat(0.0);
            Warp::zero(&mut acc);
            let mut d = ChunkVec::splat(0.0);
            for j in 0..top_k {
                let pair = t * top_k + j;
                let row = if sorted {
                    unsafe { *pos.ptr(Coord::new(0, 0, 0, pair)) }
                } else {
                    pair
                };
                let s = unsafe { *scores.ptr(Coord::new(0, 0, t, j)) };
                unsafe { d.load(down, Coord::new(0, 0, row, ch)) };
                let t = d;
                Warp::mul(&mut d, t, s);
                let t = acc;
                Warp::add(&mut acc, t, d);
            }
            unsafe { acc.store(out, Coord::new(0, 0, t, ch)) };
        }
    }

    /// `moe_combine_bf16_ker<false>`: a warp per token row.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn moe_combine_bf16(
        down: Gl<Bf16, 1, 1, -1, -1>,
        pos: Gl<i32, 1, 1, -1, -1>,
        scores: Gl<f32, 1, 1, -1, -1>,
        out: Gl<Bf16, 1, 1, -1, -1>,
        m: i32,
        top_k: i32,
        chunks: i32,
        sorted: bool,
    ) {
        unsafe { combine::<false>(down, pos, scores, out, m, top_k, chunks, sorted) }
    }

    /// `moe_combine_bf16_ker<true>`: one warp a CTA, one CTA a chunk of row 0 (launched with 32
    /// threads under the same `__launch_bounds__`).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (32, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn moe_combine_bf16_one_row(
        down: Gl<Bf16, 1, 1, -1, -1>,
        pos: Gl<i32, 1, 1, -1, -1>,
        scores: Gl<f32, 1, 1, -1, -1>,
        out: Gl<Bf16, 1, 1, -1, -1>,
        m: i32,
        top_k: i32,
        chunks: i32,
        sorted: bool,
    ) {
        unsafe { combine::<true>(down, pos, scores, out, m, top_k, chunks, sorted) }
    }

    /// `scratchy::ops::nan_to_neg_inf` (`kernels/scratchy_ops.cuh`): a NaN as −inf.
    pub struct NanToNegInf;
    impl UnaryOp<f32> for NanToNegInf {
        #[inline(always)]
        fn op(x: f32) -> f32 {
            if x.is_nan() { f32::NEG_INFTY } else { x }
        }
    }

    /// `moe_route_bf16_ker<EXPERTS, SCALED>`; `OUTER` is `expert_vec`'s.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn moe_route_bf16<
        const EXPERTS: i32,
        const L: u32,
        const OUTER: usize,
        const SCALED: bool,
    >(
        logits: Gl<Bf16, 1, 1, -1, EXPERTS>,
        topk_idx: Gl<i32, 1, 1, -1, -1>,
        scores: Gl<f32, 1, 1, -1, -1>,
        expert_scale: Gl<Bf16, 1, 1, 1, EXPERTS>,
        m: i32,
        top_k: i32,
        renorm: bool,
        scale: f32,
    ) {
        const {
            assert!(
                SCALED || EXPERTS as u32 == SOFTMAX_TOPK_EXPERTS,
                "the softmax-top-k program is at 256 only"
            );
            assert!(L as i32 == EXPERTS, "expert_vec is rv_fl<EXPERTS>")
        };
        type ExpertVec<const L: u32, const O: usize> = RvFl<L, O>;
        let t = (thread::blockIdx_x() * WARPS + warpid()) as i32;
        if t >= m {
            return;
        }
        const NEG_INF: f32 = f32::NEG_INFTY;
        let mut p = ExpertVec::<L, OUTER>::splat(0.0);
        unsafe { p.load(logits, Coord::new(0, 0, t, 0)) };
        if !SCALED {
            let mut mx = 0.0;
            Warp::max_val(&mut mx, p);
            let t = p;
            Warp::sub(&mut p, t, mx);
            let t = p;
            Warp::exp(&mut p, t);
            let mut total = 0.0;
            Warp::sum_val(&mut total, p);
            let t = p;
            Warp::div(&mut p, t, total);
        }
        let mut key = ExpertVec::<L, OUTER>::splat(0.0);
        Warp::unary_op::<NanToNegInf, _>(&mut key, p);
        let mut taken = ExpertVec::<L, OUTER>::splat(0.0);
        Warp::zero(&mut taken);
        let mut probe = ExpertVec::<L, OUTER>::splat(0.0);

        let mut picked = [0i32; MAX_TOP_K];
        let mut prob = [0f32; MAX_TOP_K];
        #[unroll]
        for j in 0..MAX_TOP_K {
            if j as i32 >= top_k {
                break;
            }
            Warp::apply(&mut probe, key, move |i, k| {
                if taken.data[(i as u32 / WARP) as usize] != 0.0 {
                    NEG_INF
                } else {
                    k
                }
            });
            let mut v = 0.0;
            Warp::max_val(&mut v, probe);
            Warp::apply(&mut probe, key, move |i, k| {
                if taken.data[(i as u32 / WARP) as usize] == 0.0 && fmath::eq(k, v) {
                    i as f32
                } else {
                    -1.0
                }
            });
            let mut idx = 0.0;
            Warp::max_val(&mut idx, probe);
            let idx = idx as i32;
            let t = taken;
            Warp::apply(
                &mut taken,
                t,
                move |i, was| if i == idx { 1.0 } else { was },
            );
            picked[j] = idx;
            if !SCALED {
                // The pick's probability: the one element of `p` at `idx`, every other lane's 0.
                Warp::apply(&mut probe, p, move |i, x| if i == idx { x } else { 0.0 });
                Warp::sum_val(&mut prob[j], probe);
            }
        }
        if SCALED {
            // The scaled logits of the picks, a softmax over them, then the per-expert scale.
            let mut s = ExpertVec::<L, OUTER>::splat(0.0);
            Warp::mul(&mut s, p, scale);
            let t = s;
            Warp::apply(&mut s, t, move |i, x| {
                if taken.data[(i as u32 / WARP) as usize] != 0.0 {
                    x
                } else {
                    NEG_INF
                }
            });
            let mut mx = 0.0;
            Warp::max_val(&mut mx, s);
            let t = s;
            Warp::sub(&mut s, t, mx);
            let t = s;
            Warp::exp(&mut s, t);
            let t = s;
            Warp::apply(&mut s, t, move |i, x| {
                if taken.data[(i as u32 / WARP) as usize] != 0.0 {
                    x
                } else {
                    0.0
                }
            });
            let mut total = 0.0;
            Warp::sum_val(&mut total, s);
            let t = s;
            Warp::div(&mut s, t, total);
            let mut pes = ExpertVec::<L, OUTER>::splat(0.0);
            unsafe { pes.load(expert_scale, Coord::new(0, 0, 0, 0)) };
            let t = s;
            Warp::mul(&mut s, t, pes);
            #[unroll]
            for j in 0..MAX_TOP_K {
                if j as i32 >= top_k {
                    break;
                }
                let idx = picked[j];
                // The pick's score: the one element of `s` at `idx`, every other lane's 0.
                Warp::apply(&mut probe, s, move |i, x| if i == idx { x } else { 0.0 });
                Warp::sum_val(&mut prob[j], probe);
            }
        }

        let mut sum = 0.0f32;
        let mut renorm_on = false;
        if !SCALED {
            renorm_on = renorm;
        }
        if renorm_on {
            #[unroll]
            for j in 0..MAX_TOP_K {
                if (j as i32) < top_k {
                    sum = fmath::add(sum, prob[j]);
                }
            }
        }
        if laneid() == 0 {
            #[unroll]
            for j in 0..MAX_TOP_K {
                if (j as i32) < top_k {
                    // Round j is the j-th best: slot `top_k − 1 − j`, so the slots ascend.
                    let slot = top_k - 1 - j as i32;
                    unsafe {
                        *topk_idx.ptr(Coord::new(0, 0, t, slot)) = picked[j];
                        *scores.ptr(Coord::new(0, 0, t, slot)) = if renorm_on {
                            fmath::div(prob[j], sum)
                        } else {
                            prob[j]
                        };
                    }
                }
            }
        }
    }
}

/// `scratchy_cuda_moe_combine_bf16(down, pos, scores, out, m, top_k, hidden, down_rows, sorted,
/// stream)`.
type TkCombine = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
) -> i32;
/// `scratchy_cuda_moe_route_bf16(logits, expert_scale, topk_idx, scores, m, experts, top_k,
/// renorm, program, scale, stream)`.
type TkRoute = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    f32,
    *mut c_void,
) -> i32;

/// One combine launch's shape.
#[derive(Clone, Copy)]
struct CombineShape {
    m: u32,
    top_k: u32,
    hidden: u32,
    down_rows: u32,
    sorted: bool,
}

/// The port's combine launch, as TK's launcher grids it: `m == 1` the `ONE_ROW` instance.
fn combine_ours(
    k: &kernels::LoadedModule,
    s: &CudaStream,
    sh: CombineShape,
    bufs: [u64; 4],
) -> Res<()> {
    let [down, pos, scores, out] = bufs;
    let pairs = sh.m * sh.top_k;
    let pos_or_any = if sh.sorted { pos } else { scores };
    let dg = Gl::<Bf16, 1, 1, -1, -1>::new(down as *mut Bf16, 1, 1, sh.down_rows, sh.hidden);
    let pg = Gl::<i32, 1, 1, -1, -1>::new(pos_or_any as *mut i32, 1, 1, 1, pairs);
    let sg = Gl::<f32, 1, 1, -1, -1>::new(scores as *mut f32, 1, 1, sh.m, sh.top_k);
    let og = Gl::<Bf16, 1, 1, -1, -1>::new(out as *mut Bf16, 1, 1, sh.m, sh.hidden);
    let (m, top_k, chunks) = (sh.m as i32, sh.top_k as i32, (sh.hidden / CHUNK) as i32);
    // SAFETY: every buffer is live and sized for the launch's shape.
    unsafe {
        if sh.m == 1 {
            let cfg = LaunchConfig1D::new(sh.hidden / CHUNK, WARP, 0);
            let prep = k.prepare_moe_combine_bf16_one_row(cfg)?;
            k.moe_combine_bf16_one_row(s, &prep, dg, pg, sg, og, m, top_k, chunks, sh.sorted)?;
        } else {
            let cfg = LaunchConfig1D::new(sh.m.div_ceil(WARPS), WARPS * WARP, 0);
            let prep = k.prepare_moe_combine_bf16(cfg)?;
            k.moe_combine_bf16(s, &prep, dg, pg, sg, og, m, top_k, chunks, sh.sorted)?;
        }
    }
    Ok(())
}

/// One route launch's shape.
#[derive(Clone, Copy)]
struct RouteShape {
    m: u32,
    experts: u32,
    top_k: u32,
    renorm: bool,
    scale: f32,
}

/// The port's route launch at `EXPERTS` (`OUTER` its vector's).
fn route_ours<const EXPERTS: i32, const L: u32, const OUTER: usize, const SCALED: bool>(
    k: &kernels::LoadedModule,
    s: &CudaStream,
    sh: RouteShape,
    bufs: [u64; 4],
) -> Res<()> {
    let [logits, expert_scale, topk_idx, scores] = bufs;
    let lg = Gl::<Bf16, 1, 1, -1, EXPERTS>::new(logits as *mut Bf16, 1, 1, sh.m, sh.experts);
    let ig = Gl::<i32, 1, 1, -1, -1>::new(topk_idx as *mut i32, 1, 1, sh.m, sh.top_k);
    let sg = Gl::<f32, 1, 1, -1, -1>::new(scores as *mut f32, 1, 1, sh.m, sh.top_k);
    let eg = Gl::<Bf16, 1, 1, 1, EXPERTS>::new(expert_scale as *mut Bf16, 1, 1, 1, sh.experts);
    let cfg = LaunchConfig1D::new(sh.m.div_ceil(WARPS), WARPS * WARP, 0);
    let prep = k.prepare_moe_route_bf16::<EXPERTS, L, OUTER, SCALED>(cfg)?;
    // SAFETY: every buffer is live and sized for the launch's shape.
    unsafe {
        k.moe_route_bf16::<EXPERTS, L, OUTER, SCALED>(
            s,
            &prep,
            lg,
            ig,
            sg,
            eg,
            sh.m as i32,
            sh.top_k as i32,
            sh.renorm,
            sh.scale,
        )?
    };
    Ok(())
}

/// A deterministic bf16 fill of `n` elements: every byte value (NaN, infinities and
/// subnormals included).
fn fill(n: usize, salt: u32) -> Vec<u8> {
    (0..n as u32 * 2)
        .map(|i| (i.wrapping_mul(2_654_435_761u32.wrapping_add(salt)) >> 13) as u8)
        .collect()
}

/// `n` finite bf16 values of either sign over 2^-6 .. 2^6, with repeats (ties), a few zeros and
/// subnormals: logits a softmax and the top-k rounds rank meaningfully.
fn logits(n: usize, salt: u32) -> Vec<u8> {
    (0..n as u32)
        .flat_map(|i| {
            let h = i
                .wrapping_mul(2_654_435_761u32.wrapping_add(salt))
                .rotate_left(7)
                ^ salt;
            let bits: u16 = match h % 23 {
                0 => 0x0000,
                1 => 0x8000,
                2 => 0x0011,
                3 => 0x3f80,
                _ => {
                    (((h >> 5) & 0x8000) | ((121 + (h >> 8) % 12) << 7) | ((h >> 20) & 0x7f)) as u16
                }
            };
            bits.to_le_bytes()
        })
        .collect()
}

/// f32 scores in (0, 1), and every `pos` a row below `down_rows`.
fn scores(n: usize, salt: u32) -> Vec<u8> {
    (0..n as u32)
        .flat_map(|i| {
            let h = i.wrapping_mul(0x9E37_79B9 ^ salt) >> 9;
            (h as f32 / (1u32 << 23) as f32).to_le_bytes()
        })
        .collect()
}

/// Prints a case's verdict; returns whether ours and TK's are identical.
fn verdict(name: &str, a: &[u8], b: &[u8]) -> bool {
    let differ = a.iter().zip(b).filter(|(x, y)| x != y).count();
    if differ == 0 {
        println!("FIXTURE live/{name} IDENTICAL ({} bytes)", a.len());
        return true;
    }
    let first = (0..a.len()).find(|&j| a[j] != b[j]).unwrap_or(0);
    println!(
        "FIXTURE live/{name} DIFFER {differ}/{} bytes, first at {first}",
        a.len()
    );
    false
}

/// Runs every case through both builds; returns how many differ.
pub fn run(
    ctx: &std::sync::Arc<CudaContext>,
    stream: &CudaStream,
    tier: &libloading::Library,
) -> Res<u32> {
    let module = unsafe { kernels::load(ctx) }?;
    let (tk_combine, tk_route): (TkCombine, TkRoute) = unsafe {
        (
            *tier.get(b"scratchy_cuda_moe_combine_bf16")?,
            *tier.get(b"scratchy_cuda_moe_route_bf16")?,
        )
    };
    let mut failed = 0;
    let sentinel = |n: usize| DeviceBuffer::from_host(stream, &vec![0xA5u8; n]);

    // The one-row form; a partial last CTA, gathered and sorted; every slot `MAX_TOP_K`.
    let combines = [
        (1, 8, 1024, 8, false),
        (1, 4, 512, 9, true),
        (13, 8, 512, 104, true),
        (9, 3, 256, 40, false),
        (5, 32, 256, 160, true),
    ];
    for (m, top_k, hidden, down_rows, sorted) in combines {
        let sh = CombineShape {
            m,
            top_k,
            hidden,
            down_rows,
            sorted,
        };
        let pairs = (m * top_k) as usize;
        let down = DeviceBuffer::from_host(stream, &fill((down_rows * hidden) as usize, hidden))?;
        // A permutation of the pairs into `down_rows`, as the sort writes it.
        let pos: Vec<u8> = (0..pairs as u32)
            .flat_map(|q| ((q * 7 + 3) % down_rows).to_le_bytes())
            .collect();
        let pos = DeviceBuffer::from_host(stream, &pos)?;
        let sc = DeviceBuffer::from_host(stream, &scores(pairs, m ^ top_k))?;
        let out_bytes = (m * hidden * 2) as usize;
        let (ours, theirs) = (sentinel(out_bytes)?, sentinel(out_bytes)?);
        let ptrs = [down.cu_deviceptr(), pos.cu_deviceptr(), sc.cu_deviceptr()];
        combine_ours(
            &module,
            stream,
            sh,
            [ptrs[0], ptrs[1], ptrs[2], ours.cu_deviceptr()],
        )?;
        let e = unsafe {
            tk_combine(
                ptrs[0] as *const c_void,
                if sorted {
                    ptrs[1] as *const c_void
                } else {
                    std::ptr::null()
                },
                ptrs[2] as *const c_void,
                theirs.cu_deviceptr() as *mut c_void,
                m,
                top_k,
                hidden,
                down_rows,
                u32::from(sorted),
                stream.cu_stream() as *mut c_void,
            )
        };
        assert_eq!(e, 0, "TK's moe_combine_bf16 returned {e}");
        stream.synchronize()?;
        let (a, b) = (ours.to_host_vec(stream)?, theirs.to_host_vec(stream)?);
        let name = format!(
            "moe_combine_bf16_m{m}_k{top_k}_h{hidden}_s{}",
            u32::from(sorted)
        );
        if !verdict(&name, &a, &b) {
            failed += 1;
        }
    }

    // Both programs and both scaled counts; renorm on and off; every top-k up to `MAX_TOP_K`; a
    // partial last CTA; and a row of every-byte bf16 (NaN and infinities) in each.
    let scale = 1.0 / 2048f32.sqrt();
    let routes = [
        (3, 256, 8, true, SOFTMAX_TOPK),
        (11, 256, 32, false, SOFTMAX_TOPK),
        (5, 128, 8, false, TOPK_SCALED_SOFTMAX),
        (9, 256, 4, false, TOPK_SCALED_SOFTMAX),
        (2, 128, 32, false, TOPK_SCALED_SOFTMAX),
    ];
    for (m, experts, top_k, renorm, program) in routes {
        let sh = RouteShape {
            m,
            experts,
            top_k,
            renorm,
            scale,
        };
        let n = (m * experts) as usize;
        let mut lg = logits(n, m * 31 + experts);
        // The last row: every byte value, so NaN and infinite logits.
        let row = experts as usize * 2;
        lg[n * 2 - row..].copy_from_slice(&fill(experts as usize, top_k));
        let lg = DeviceBuffer::from_host(stream, &lg)?;
        let es = DeviceBuffer::from_host(stream, &logits(experts as usize, 5))?;
        let out = (m * top_k * 4) as usize;
        let (idx_a, sc_a, idx_b, sc_b) = (
            sentinel(out)?,
            sentinel(out)?,
            sentinel(out)?,
            sentinel(out)?,
        );
        let ours = [
            lg.cu_deviceptr(),
            es.cu_deviceptr(),
            idx_a.cu_deviceptr(),
            sc_a.cu_deviceptr(),
        ];
        match (program, experts) {
            (SOFTMAX_TOPK, _) => route_ours::<256, 256, 8, false>(&module, stream, sh, ours)?,
            (_, e) if e == SCALED_EXPERTS[0] => {
                route_ours::<128, 128, 4, true>(&module, stream, sh, ours)?
            }
            _ => route_ours::<256, 256, 8, true>(&module, stream, sh, ours)?,
        }
        let e = unsafe {
            tk_route(
                lg.cu_deviceptr() as *const c_void,
                if program == TOPK_SCALED_SOFTMAX {
                    es.cu_deviceptr() as *const c_void
                } else {
                    std::ptr::null()
                },
                idx_b.cu_deviceptr() as *mut c_void,
                sc_b.cu_deviceptr() as *mut c_void,
                m,
                experts,
                top_k,
                u32::from(renorm),
                program,
                scale,
                stream.cu_stream() as *mut c_void,
            )
        };
        assert_eq!(e, 0, "TK's moe_route_bf16 returned {e}");
        stream.synchronize()?;
        let mut a = idx_a.to_host_vec(stream)?;
        a.extend(sc_a.to_host_vec(stream)?);
        let mut b = idx_b.to_host_vec(stream)?;
        b.extend(sc_b.to_host_vec(stream)?);
        let name = format!(
            "moe_route_bf16_p{program}_m{m}_e{experts}_k{top_k}_r{}",
            u32::from(renorm)
        );
        if !verdict(&name, &a, &b) {
            failed += 1;
        }
    }
    Ok(failed)
}
