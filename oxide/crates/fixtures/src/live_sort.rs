//! #53's live kernels: the e4m3 MoE sort (`kernels/moe_sort.cu`, `launch_sort_fp8`), its three
//! stream-ordered launches statement for statement over the tiles crate, against the tier's own
//! build of it (`--tier`: `scratchy_cuda_moe_sort_fp8_m64`, the tapes' sort, and
//! `scratchy_cuda_moe_sort_fp8` at 128-row tiles) on the same buffers. Every output starts as a
//! sentinel, so a write the sort must skip (a tile past the live ones, a row outside a live tile)
//! differs too.
//!
//! - `moe_sort_count_ker<EXPERTS>`: `Warp::zero_sv` on the counters, lane 0's serial count through
//!   `sv::operator[]` and `gl::operator[]`, the counters' `Warp::store_sv`;
//! - `moe_sort_offsets_ker<EXPERTS, TILE>`: the naive `rv<int>` loads, stores and `add`, the
//!   register-to-shared store, and scratchy's `exclusive_scan_sv<tile_pad_at<TILE>>`;
//! - `moe_sort_scatter_fp8_ker`: the descriptor-free bulk copies through each warp's
//!   `sv_fp8e4m3<4096>`, and the padding rows from a `Warp::zero_sv`'d buffer.
//!
//! The kernels take the fields of TK's `globals` struct each reads, in its order (`sort_globals`'
//! for the count and the offsets, all of `sort_fp8_globals`' for the scatter). TK's counters are a
//! static `__shared__ sv_int<EXPERTS>`; a Rust `static` cannot depend on a generic, so both
//! instances take the larger expert count's vector and use its head.

use std::ffi::c_void;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::shared::{SharedArray, cvta_generic_to_shared_u32};
use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, ptx_asm, thread, warp};

use scratchy_target_cuda_tiles::dtype::Fp8e4m3;
use scratchy_target_cuda_tiles::fmath;
use scratchy_target_cuda_tiles::gl::Gl;
use scratchy_target_cuda_tiles::group::Warp;
use scratchy_target_cuda_tiles::st::Shared;
use scratchy_target_cuda_tiles::sv::{Sv, SvFp8e4m3};
use scratchy_target_cuda_tiles::sync::WARP;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// `op_abi::MOE_EXPERT_COUNTS`: the expert counts the sort is instantiated at.
const EXPERT_COUNTS: [u32; 2] = [128, 256];
/// `step::MOE_SORT_CHUNK`: pairs per `chunk_hist` row, one warp of the count each.
const CHUNK: i32 = 256;
/// The scatter's warps per CTA.
const WARPS: u32 = 8;
/// `ROW_CHUNK_BYTES`: the e4m3 bytes one bulk copy moves at most, one warp's buffer.
const ROW_CHUNK_BYTES: i32 = 4096;
/// `op_abi::CUDA_FP8_EXPERT_TILE_ROWS` (the tapes' `_m64`) and `CUDA_EXPERT_TILE_ROWS`.
const TILES: [u32; 2] = [64, 128];

/// `idx_gl`, `q_gl`, `scale_gl`.
type IdxGl = Gl<i32, 1, 1, -1, -1>;
type QGl = Gl<Fp8e4m3, 1, 1, -1, -1>;
type ScaleGl = Gl<f32, 1, 1, 1, -1>;
/// The counters at the larger expert count, the static both instances take.
type MaxCountSv = Sv<i32, { EXPERT_COUNTS[1] }>;
/// The scatter's per-warp buffer.
type BufSv = SvFp8e4m3<{ ROW_CHUNK_BYTES as u32 }>;

// `#[launch_bounds]` and `#[launch_contract]` take literals: the constants above must agree.
const _: () = assert!(WARPS * WARP == 256, "the scatter's block is WARPS warps");
const _: () = assert!(
    EXPERT_COUNTS[0] % WARPS == 0 && EXPERT_COUNTS[1] % WARPS == 0,
    "the padding CTAs hold whole warps of experts"
);

#[cuda_module]
pub mod kernels {
    use super::*;
    use scratchy_target_cuda_tiles::gl::Coord;
    use scratchy_target_cuda_tiles::rv::Rv;
    use scratchy_target_cuda_tiles::scratchy_ops::{TilePadAt, exclusive_scan_sv};
    use scratchy_target_cuda_tiles::{sync, tma};

    const FULL: u32 = 0xffff_ffff;

    /// `warp::laneid()`.
    #[inline(always)]
    fn laneid() -> u32 {
        thread::threadIdx_x() % WARP
    }

    /// Element `i` of a `[1, n]` view.
    #[inline(always)]
    fn at<T: scratchy_target_cuda_tiles::dtype::Dtype, const R: i32>(
        g: Gl<T, 1, 1, R, -1>,
        i: i32,
    ) -> *mut T {
        g.ptr(Coord::new(0, 0, 0, i))
    }

    /// `scratchy::ops::fp8_scale::op<float>` (`kernels/scratchy_ops.cuh`):
    /// `fmaxf(__fdiv_rn(amax, E4M3_MAX), MIN_SCALE)`; under `--use_fast_math` `__fdiv_rn` is
    /// `div.rn.ftz.f32` and `fmaxf` `max.ftz.f32`.
    #[inline(always)]
    fn fp8_scale(amax: f32) -> f32 {
        const E4M3_MAX: f32 = 448.0;
        const MIN_SCALE: f32 = 1.0 / (448.0 * 512.0);
        let q: f32;
        unsafe {
            ptx_asm!("div.rn.ftz.f32 %0, %1, %2;", out("=f") q, in("f") amax, in("f") E4M3_MAX, options(register_only))
        };
        fmath::max(q, MIN_SCALE)
    }

    /// `moe_sort_count_ker<EXPERTS>`: one warp per chunk.
    #[kernel]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, block = (32, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn moe_sort_count<const EXPERTS: u32>(
        topk_idx: IdxGl,
        chunk_hist: IdxGl,
        pos: IdxGl,
        pairs: i32,
    ) {
        const {
            assert!(
                EXPERTS == EXPERT_COUNTS[0] || EXPERTS == EXPERT_COUNTS[1],
                "the expert counts the sort is instantiated at"
            )
        };
        static mut CNT: SharedArray<u8, { MaxCountSv::BYTES as usize }, 128> = SharedArray::UNINIT;
        let cnt = Sv::<i32, EXPERTS>::at(unsafe {
            cvta_generic_to_shared_u32(&raw const CNT as *const u8)
        });
        let c = thread::blockIdx_x() as i32;
        unsafe {
            Warp::zero_sv(cnt);
            warp::sync_mask(FULL);
            if laneid() == 0 {
                let first = c * CHUNK;
                let last = (first + CHUNK).min(pairs);
                for p in first..last {
                    let e = *at(topk_idx, p) as u32;
                    *at(pos, p) = *cnt.ptr(e);
                    *cnt.ptr(e) += 1;
                }
            }
            warp::sync_mask(FULL);
            Warp::store_sv(chunk_hist, cnt, Coord::new(0, 0, c, 0));
        }
    }

    /// `moe_sort_offsets_ker<EXPERTS, TILE>`: one warp, each run padded to `TILE` rows. `OUTER` is
    /// `count_rv<EXPERTS>`'s.
    #[kernel]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, block = (32, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn moe_sort_offsets<const EXPERTS: u32, const OUTER: usize, const TILE: i32>(
        chunk_hist: IdxGl,
        counts: IdxGl,
        offsets: IdxGl,
        tile_expert: IdxGl,
        chunks: i32,
    ) {
        const {
            assert!(
                EXPERTS == EXPERT_COUNTS[0] || EXPERTS == EXPERT_COUNTS[1],
                "the expert counts the sort is instantiated at"
            )
        };
        static mut SCAN: SharedArray<u8, { MaxCountSv::BYTES as usize }, 128> = SharedArray::UNINIT;
        let scan = Sv::<i32, EXPERTS>::at(unsafe {
            cvta_generic_to_shared_u32(&raw const SCAN as *const u8)
        });
        let mut run = Rv::<i32, EXPERTS, OUTER>::splat(0);
        let mut h = Rv::<i32, EXPERTS, OUTER>::splat(0);
        Warp::zero(&mut run);
        unsafe {
            for c in 0..chunks {
                // Each lane loads and stores the same elements of the row, so the store over the
                // row it just read needs no barrier.
                h.load(chunk_hist, Coord::new(0, 0, c, 0));
                run.store(chunk_hist, Coord::new(0, 0, c, 0));
                let t = run;
                Warp::add(&mut run, t, h);
            }
            run.store(counts, Coord::new(0, 0, 0, 0));
            run.store_sv(scan);
            warp::sync_mask(FULL);
            if laneid() == 0 {
                let total = exclusive_scan_sv::<TilePadAt<TILE>, i32, EXPERTS>(scan);
                *at(offsets, EXPERTS as i32) = total;
                for e in 0..EXPERTS as i32 {
                    let end = if e + 1 < EXPERTS as i32 {
                        *scan.ptr(e as u32 + 1)
                    } else {
                        total
                    };
                    for t in *scan.ptr(e as u32) / TILE..end / TILE {
                        *at(tile_expert, t) = e;
                    }
                }
            }
            warp::sync_mask(FULL);
            Warp::store_sv(offsets, scan, Coord::new(0, 0, 0, 0));
        }
    }

    /// `moe_sort_scatter_fp8_ker`: one warp per pair, then one warp per expert's padding.
    #[kernel]
    #[launch_bounds(256, 1)]
    #[launch_contract(domain = 1, block = (256, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn moe_sort_scatter_fp8(
        xq: QGl,
        x_scale: ScaleGl,
        topk_idx: IdxGl,
        chunk_hist: IdxGl,
        counts: IdxGl,
        offsets: IdxGl,
        pos: IdxGl,
        rows: QGl,
        row_scale: ScaleGl,
        pairs: i32,
        top_k: i32,
        hidden: i32,
        pair_ctas: i32,
    ) {
        static mut BUF: SharedArray<u8, { (WARPS * BufSv::BYTES) as usize }, 128> =
            SharedArray::UNINIT;
        static mut ARRIVED: SharedArray<u64, { WARPS as usize }, 8> = SharedArray::UNINIT;
        let w = thread::threadIdx_x() / WARP;
        // `buf[w]`.
        let buf = BufSv::at(
            unsafe { cvta_generic_to_shared_u32(&raw const BUF as *const u8) } + w * BufSv::BYTES,
        );
        let arrived =
            unsafe { cvta_generic_to_shared_u32(&raw const ARRIVED as *const u8) } + 8 * w;

        let block = thread::blockIdx_x() as i32;
        let row_chunks = (hidden - 1) / ROW_CHUNK_BYTES + 1;
        unsafe {
            if block >= pair_ctas {
                let e = (block - pair_ctas) * WARPS as i32 + w as i32;
                let first = *at(offsets, e) + *at(counts, e);
                let last = *at(offsets, e + 1);
                if first >= last {
                    return;
                }
                // The zero row's bytes (+0) and scale (`fp8_scale(0)`).
                Warp::zero_sv(buf);
                warp::sync_mask(FULL);
                let zero_scale = fp8_scale(0.0);
                for r in first..last {
                    for k in 0..row_chunks {
                        let c0 = k * ROW_CHUNK_BYTES;
                        let bytes = ROW_CHUNK_BYTES.min(hidden - c0) as u32;
                        tma::warp::store_async_bytes(
                            rows.ptr(Coord::new(0, 0, r, c0)),
                            buf.idx(0),
                            bytes,
                        );
                    }
                    if laneid() == 0 {
                        *at(row_scale, r) = zero_scale;
                    }
                }
                tma::warp::store_async_wait::<0>();
                return;
            }
            let p = block * WARPS as i32 + w as i32;
            if p >= pairs {
                return;
            }
            let e = *at(topk_idx, p);
            let row =
                *at(offsets, e) + *chunk_hist.ptr(Coord::new(0, 0, p / CHUNK, e)) + *at(pos, p);
            // Every lane has read the rank before lane 0 overwrites it.
            warp::sync_mask(FULL);
            let token = p / top_k;
            if laneid() == 0 {
                *at(pos, p) = row;
                *at(row_scale, row) = *at(x_scale, token);
                sync::init_semaphore::<0, 1>(arrived);
            }
            warp::sync_mask(FULL);
            for k in 0..row_chunks {
                let c0 = k * ROW_CHUNK_BYTES;
                let bytes = ROW_CHUNK_BYTES.min(hidden - c0) as u32;
                // The previous chunk's store must have read the buffer before this load
                // overwrites it.
                tma::warp::store_async_read_wait::<0>();
                warp::sync_mask(FULL);
                tma::warp::expect_bytes(arrived, bytes);
                tma::warp::load_async_bytes(
                    buf.idx(0),
                    xq.ptr(Coord::new(0, 0, token, c0)),
                    bytes,
                    arrived,
                );
                sync::wait(arrived, (k % 2) as u32);
                tma::warp::store_async_bytes(
                    rows.ptr(Coord::new(0, 0, row, c0)),
                    buf.idx(0),
                    bytes,
                );
            }
            tma::warp::store_async_wait::<0>();
        }
    }
}

/// `scratchy_cuda_moe_sort_fp8{,_m64}(xq, x_scale, topk_idx, chunk_hist, counts, offsets,
/// tile_expert, pos, rows, row_scale, m, experts, top_k, hidden, max_tiles, stream)`.
type TkSort = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
) -> i32;

/// One case's shape.
#[derive(Clone, Copy)]
struct Shape {
    m: u32,
    experts: u32,
    top_k: u32,
    hidden: u32,
    tile: u32,
}

impl Shape {
    fn pairs(self) -> u32 {
        self.m * self.top_k
    }
    fn chunks(self) -> u32 {
        self.pairs().div_ceil(CHUNK as u32)
    }
    /// `tape::moe_tiles_at`'s bound, `(P + (t − 1)·min(E, P)) / t`: the tapes' `max_tiles`.
    fn max_tiles(self) -> u32 {
        (self.pairs() + (self.tile - 1) * self.experts.min(self.pairs())) / self.tile
    }
    fn capacity(self) -> u32 {
        self.max_tiles() * self.tile
    }
}

/// The device buffers of one sort: the inputs, then the outputs in the launcher's order.
struct Bufs {
    xq: u64,
    x_scale: u64,
    topk_idx: u64,
    out: [u64; 7],
}

/// `launch_sort_fp8<EXPERTS, TILE>`'s three launches of the port.
fn sort_ours<const EXPERTS: u32, const OUTER: usize, const TILE: i32>(
    k: &kernels::LoadedModule,
    s: &CudaStream,
    sh: Shape,
    b: &Bufs,
) -> Res<()> {
    let [
        chunk_hist,
        counts,
        offsets,
        tile_expert,
        pos,
        rows,
        row_scale,
    ] = b.out;
    let (pairs, chunks, cap) = (sh.pairs(), sh.chunks(), sh.capacity());
    let pair_ctas = pairs.div_ceil(WARPS);
    let idx = |p: u64, r: u32, c: u32| IdxGl::new(p as *mut i32, 1, 1, r, c);
    let ig = idx(b.topk_idx, 1, pairs);
    let hg = idx(chunk_hist, chunks, EXPERTS);
    let cg = idx(counts, 1, EXPERTS);
    let og = idx(offsets, 1, EXPERTS + 1);
    let tg = idx(tile_expert, 1, sh.max_tiles());
    let pg = idx(pos, 1, pairs);
    let xg = QGl::new(b.xq as *mut Fp8e4m3, 1, 1, sh.m, sh.hidden);
    let sg = ScaleGl::new(b.x_scale as *mut f32, 1, 1, 1, sh.m);
    let rg = QGl::new(rows as *mut Fp8e4m3, 1, 1, cap, sh.hidden);
    let rsg = ScaleGl::new(row_scale as *mut f32, 1, 1, 1, cap);
    // SAFETY: every buffer is live and sized for the launch's shape.
    unsafe {
        let prep = k.prepare_moe_sort_count::<EXPERTS>(LaunchConfig1D::new(chunks, WARP, 0))?;
        k.moe_sort_count::<EXPERTS>(s, &prep, ig, hg, pg, pairs as i32)?;
        let prep =
            k.prepare_moe_sort_offsets::<EXPERTS, OUTER, TILE>(LaunchConfig1D::new(1, WARP, 0))?;
        k.moe_sort_offsets::<EXPERTS, OUTER, TILE>(s, &prep, hg, cg, og, tg, chunks as i32)?;
        let grid = pair_ctas + EXPERTS / WARPS;
        let prep = k.prepare_moe_sort_scatter_fp8(LaunchConfig1D::new(grid, WARPS * WARP, 0))?;
        k.moe_sort_scatter_fp8(
            s,
            &prep,
            xg,
            sg,
            ig,
            hg,
            cg,
            og,
            pg,
            rg,
            rsg,
            pairs as i32,
            sh.top_k as i32,
            sh.hidden as i32,
            pair_ctas as i32,
        )?;
    }
    Ok(())
}

/// The port at `sh`'s expert count and tile.
fn ours(k: &kernels::LoadedModule, s: &CudaStream, sh: Shape, b: &Bufs) -> Res<()> {
    match (sh.experts, sh.tile) {
        (128, 64) => sort_ours::<128, 4, 64>(k, s, sh, b),
        (128, 128) => sort_ours::<128, 4, 128>(k, s, sh, b),
        (256, 64) => sort_ours::<256, 8, 64>(k, s, sh, b),
        (256, 128) => sort_ours::<256, 8, 128>(k, s, sh, b),
        _ => Err("no sort instance at this shape".into()),
    }
}

/// A deterministic word hash.
fn hash(i: u32, salt: u32) -> u32 {
    (i ^ salt).wrapping_mul(2_654_435_761).rotate_left(13) ^ i
}

/// `n` deterministic bytes (every value: NaN and infinity scales included).
fn bytes(n: usize, salt: u32) -> Vec<u8> {
    (0..n as u32).map(|i| (hash(i, salt) >> 7) as u8).collect()
}

/// A routing: pair `p = t · top_k + j`'s expert.
type Route = fn(u32, u32, u32, u32) -> u32;

/// A router's: token `t`'s `top_k` distinct experts (31 is odd, so `31 j` is distinct mod `E`).
fn routed(t: u32, j: u32, _top_k: u32, e: u32) -> u32 {
    (hash(t, 7) + 31 * j) % e
}
/// Any expert per pair, repeats within a token included.
fn hashed(t: u32, j: u32, top_k: u32, e: u32) -> u32 {
    hash(t * top_k + j, 3) % e
}
/// Nearly every pair to the last expert (one run over many chunks), every fifth to expert 3: every
/// other expert has zero pairs.
fn skewed(t: u32, j: u32, top_k: u32, e: u32) -> u32 {
    if (t * top_k + j) % 5 == 0 { 3 } else { e - 1 }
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
    let tk64: TkSort = unsafe { *tier.get(b"scratchy_cuda_moe_sort_fp8_m64")? };
    let tk128: TkSort = unsafe { *tier.get(b"scratchy_cuda_moe_sort_fp8")? };
    let sh = |m, experts, top_k, hidden, tile| Shape {
        m,
        experts,
        top_k,
        hidden,
        tile,
    };
    // The tapes' buckets (m 512 … 4096, top_k 8) at both models' experts and hidden (35B-A3B 256
    // and 2048, Gemma 4 128 and 2816), decode's m = 1 and the sorted threshold (64 pairs), a
    // partial last chunk and pair CTA, a row of two bulk copies (the second partial), a run over
    // many chunks with every other expert empty, and the 128-row tile.
    let cases: [(Shape, Route, &str); 11] = [
        (sh(1, 256, 8, 2048, 64), routed, "routed"),
        (sh(8, 256, 8, 2048, 64), routed, "routed"),
        (sh(37, 128, 8, 2816, 64), hashed, "hashed"),
        (sh(512, 256, 8, 2048, 64), routed, "routed"),
        (sh(512, 128, 8, 2816, 64), routed, "routed"),
        (sh(4096, 256, 8, 2048, 64), routed, "routed"),
        (sh(4096, 128, 8, 2816, 64), routed, "routed"),
        (sh(2048, 128, 8, 2816, 64), skewed, "skewed"),
        (sh(100, 256, 8, 4112, 64), hashed, "hashed"),
        (sh(300, 256, 8, 2048, 128), hashed, "hashed"),
        (sh(5, 128, 3, 2816, 128), hashed, "hashed"),
    ];
    let mut failed = 0;
    for (sh, route, rname) in cases {
        let (pairs, cap) = (sh.pairs(), sh.capacity());
        let idx: Vec<u8> = (0..pairs)
            .flat_map(|p| {
                (route(p / sh.top_k, p % sh.top_k, sh.top_k, sh.experts) as i32).to_le_bytes()
            })
            .collect();
        let xq = DeviceBuffer::from_host(stream, &bytes((sh.m * sh.hidden) as usize, sh.hidden))?;
        let xs = DeviceBuffer::from_host(stream, &bytes(4 * sh.m as usize, sh.m))?;
        let ti = DeviceBuffer::from_host(stream, &idx)?;
        // The outputs' bytes, in the launcher's order.
        let sizes = [
            4 * sh.chunks() * sh.experts,
            4 * sh.experts,
            4 * (sh.experts + 1),
            4 * sh.max_tiles(),
            4 * pairs,
            cap * sh.hidden,
            4 * cap,
        ];
        let mut sides = Vec::new();
        for _ in 0..2 {
            let mut side = Vec::new();
            for n in sizes {
                side.push(DeviceBuffer::from_host(stream, &vec![0xA5u8; n as usize])?);
            }
            sides.push(side);
        }
        let ptrs = |side: &Vec<DeviceBuffer<u8>>| -> [u64; 7] {
            core::array::from_fn(|i| side[i].cu_deviceptr())
        };
        let b = Bufs {
            xq: xq.cu_deviceptr(),
            x_scale: xs.cu_deviceptr(),
            topk_idx: ti.cu_deviceptr(),
            out: ptrs(&sides[0]),
        };
        ours(&module, stream, sh, &b)?;
        let t = ptrs(&sides[1]).map(|p| p as *mut c_void);
        let tk = if sh.tile == TILES[0] { tk64 } else { tk128 };
        let e = unsafe {
            tk(
                b.xq as *const c_void,
                b.x_scale as *const c_void,
                b.topk_idx as *const c_void,
                t[0],
                t[1],
                t[2],
                t[3],
                t[4],
                t[5],
                t[6],
                sh.m,
                sh.experts,
                sh.top_k,
                sh.hidden,
                sh.max_tiles(),
                stream.cu_stream() as *mut c_void,
            )
        };
        assert_eq!(e, 0, "TK's moe_sort_fp8 returned {e}");
        stream.synchronize()?;
        let name = format!(
            "moe_sort_fp8_m{}_e{}_k{}_h{}_t{}_{rname}",
            sh.m, sh.experts, sh.top_k, sh.hidden, sh.tile
        );
        let (mut a, mut z) = (Vec::new(), Vec::new());
        for (x, y) in sides[0].iter().zip(&sides[1]) {
            a.extend(x.to_host_vec(stream)?);
            z.extend(y.to_host_vec(stream)?);
        }
        if !verdict(&name, &a, &z) {
            failed += 1;
        }
    }
    Ok(failed)
}
