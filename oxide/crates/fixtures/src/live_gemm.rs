//! #36's live kernel: `gemm_bf16.cu`'s `matmul_template<2, N_BLOCK, 8>` played by
//! `prototype::lcf::kernel`, statement for statement over the tiles crate, against the tier's own
//! build (`--tier`) on the same buffers. The shared lcf facts are the tiles crate's types
//! ([`Roles`]: the warp split and its 40/232 `setmaxnreg`; [`Lcf`]: the ring, the finish block, the
//! semaphores and their phases); lcf's persistent task loop is written here, inline (#36's split).
//!
//! - `gemm_bf16_abt` (`N_BLOCK = 4`, 256-column tiles, WGMMA n256 as two n128 parts);
//! - `gemm_col64_bf16_abt` (`N_BLOCK = 1`, 64-column tiles, n64).
//!
//! The cases are the live shapes of the three FP8 models' tapes (lm_head at `m = 128`, the 35B's
//! `[m, 2048, 4096]` and its router at `n = 256`, Gemma's router on col64) and near-misses: more
//! tasks than CTAs with a partial super-row, K steps fewer than and not a multiple of the stages,
//! one task of one K step. The gate is bit-identity; every output starts as a sentinel. One case of
//! each instance is timed.

use std::ffi::c_void;
use std::time::Instant;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::shared::{DynamicSharedArray, SharedArray, cvta_generic_to_shared_u32};
use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread};

use scratchy_target_cuda_tiles::dtype::Bf16;
use scratchy_target_cuda_tiles::gl::Gl;
use scratchy_target_cuda_tiles::lcf::{Lcf, Roles};
use scratchy_target_cuda_tiles::st::StBf;
use scratchy_target_cuda_tiles::tma::TensorMap;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// `matmul_layout`'s `base_tile`, and the `gl`'s map of it (axis 2, a tile's default).
type Base = StBf<64, 64>;
type Map = TensorMap<Base, 2>;
/// `matmul_template`'s `M_BLOCK` and `SUPER_M` (`gemm_bf16_abt_mmt`, `gemm_col64_bf16_abt_mmt`).
const M_BLOCK: usize = 2;
const SUPER_M: i32 = 8;
/// `NUM_CONSUMER_WARPS = M_BLOCK*4`, `INPUT_PIPE_STAGES = 4`, `PRODUCER_BARRIER_ARRIVALS = 1`.
const CONSUMER_WARPS: u32 = 4 * M_BLOCK as u32;
const STAGES: u32 = 4;
/// lcf's warps: two consumer warpgroups at 232 registers, one producer warpgroup at 40.
type GemmRoles = Roles<CONSUMER_WARPS, 4, 232, 40>;
/// lcf over `input_block { a[M_BLOCK], b[N] }` and `finish_block { c[M_BLOCK][N] }`.
type GemmLcf<const N: usize> =
    Lcf<GemmRoles, STAGES, 1, [Base; M_BLOCK], [Base; N], [[Base; N]; M_BLOCK]>;
/// `H100_SXM_SMS` (`machine::H100_SXM`'s): the persistent grid.
const GRID: u32 = scratchy_target_cuda_facts::machine::H100_SXM.sms;

// `#[launch_bounds]` and `#[launch_contract]` take literals: the types above must agree with them.
const _: () = assert!(GemmRoles::NUM_THREADS == 384, "the block is lcf's");
const _: () = assert!(GemmLcf::<4>::SMEM == 231424 && GemmLcf::<1>::SMEM == 231424);
const _: () = assert!(GemmLcf::<4>::SEMAPHORES == 2 * STAGES as usize + 1);

#[cuda_module]
pub mod kernels {
    use super::*;
    use scratchy_target_cuda_tiles::gl::Coord;
    use scratchy_target_cuda_tiles::group::{Group, Warp, Warpgroup, everyone, laneid, warpid};
    use scratchy_target_cuda_tiles::mma::mma_async_wait;
    use scratchy_target_cuda_tiles::mma_bf16::mma_abt;
    use scratchy_target_cuda_tiles::rt::RtFl;
    use scratchy_target_cuda_tiles::st::{Shared, nth};
    use scratchy_target_cuda_tiles::{sync, tma, unroll};

    /// `matmul_template::common_setup`: task `task_iter`'s tile `(x, y)` (row block, column block)
    /// at this thread's warpgroup (`x·M_BLOCK + id`, `y·N_BLOCK`) and its K steps, or `None` when
    /// no task is left (`num_iters = -1`).
    #[inline(always)]
    fn common_setup<const N_BLOCK: usize>(
        task_iter: i32,
        c_rows: i32,
        c_cols: i32,
        a_cols: i32,
    ) -> Option<(i32, i32, i32)> {
        let (rblocks, cblocks) = (
            c_rows / (M_BLOCK as i32 * 64),
            c_cols / (N_BLOCK as i32 * 64),
        );
        let super_rows = (rblocks / SUPER_M) * SUPER_M;
        let final_rows = rblocks - super_rows;
        let super_repeat = SUPER_M * cblocks;
        let task_id = task_iter * thread::gridDim_x() as i32 + thread::blockIdx_x() as i32;
        let (x, y) = if task_id < super_rows * cblocks {
            (
                SUPER_M * (task_id / super_repeat) + task_id % SUPER_M,
                (task_id % super_repeat) / SUPER_M,
            )
        } else if task_id < rblocks * cblocks {
            let remainder_id = task_id - super_rows * cblocks;
            (
                super_rows + (remainder_id % final_rows),
                remainder_id / final_rows,
            )
        } else {
            return None;
        };
        let num_iters = a_cols / 64;
        // The producer sets 0.
        let g = Warpgroup::groupid();
        let id = if g == CONSUMER_WARPS / 4 { 0 } else { g as i32 };
        Some((x * M_BLOCK as i32 + id, y * N_BLOCK as i32, num_iters))
    }

    /// `lcf::kernel<matmul_template<2, N_BLOCK, 8>>`: `C = A · Bᵀ` over `A [m, k]`, `B [n, k]`,
    /// `C [m, n]` bf16 (`c_rows = m`, `c_cols = n`, `a_cols = k`). `BN = 64·N_BLOCK` (the
    /// `b_stack_tile`'s rows, the `wide_tile`'s columns) and `W = 4·N_BLOCK` (the accumulator's
    /// base tiles) are its derived widths.
    #[kernel]
    #[launch_bounds(384, 1)]
    #[launch_contract(domain = 1, block = (384, 1, 1), dynamic_shared = 231424, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn gemm_bf16_abt<const N_BLOCK: usize, const BN: u32, const W: usize>(
        #[grid_constant] a: &Map,
        #[grid_constant] b: &Map,
        #[grid_constant] c: &Map,
        c_rows: i32,
        c_cols: i32,
        a_cols: i32,
    ) {
        const {
            assert!(
                BN == 64 * N_BLOCK as u32,
                "b_stack_tile is st_bf<64·N_BLOCK, 64>"
            );
            assert!(W == 4 * N_BLOCK, "accum is rt_fl<16, N_BLOCK·64>");
            assert!(GemmLcf::<N_BLOCK>::SEMAPHORES == 2 * STAGES as usize + 1);
        };
        static mut BARS: SharedArray<u64, { 2 * STAGES as usize + 1 }, 8> = SharedArray::UNINIT;
        let shm = unsafe { cvta_generic_to_shared_u32(DynamicSharedArray::<u8, 16>::get_raw()) };
        let bars = unsafe { cvta_generic_to_shared_u32(&raw const BARS as *const u8) };
        let inputs = GemmLcf::<N_BLOCK>::inputs(shm);
        let finish = GemmLcf::<N_BLOCK>::finish_at(shm);
        let arrived = |s: u32| GemmLcf::<N_BLOCK>::inputs_arrived(bars, s);
        let finished = |s: u32| GemmLcf::<N_BLOCK>::inputs_finished(bars, s);
        let finish_finished = GemmLcf::<N_BLOCK>::finish_finished(bars);
        // `***_finished` phase bits start as 1s, `***_arrived` as 0s.
        let mut bits = GemmLcf::<N_BLOCK>::phase_bits();

        unsafe {
            if GemmRoles::is_producer() {
                // A single warp does these.
                if warpid() == CONSUMER_WARPS {
                    GemmLcf::<N_BLOCK>::init_semaphores(bars);
                }
                // Every warp arrives here: the semaphores' initialization is visible to all.
                everyone::sync(15);
                // `producer::load`: one thread sets the byte count and issues every TMA load.
                let load = |ring: u32, x: i32, y: i32, iter: i32| {
                    if Warpgroup::laneid() == 0 {
                        tma::expect_bytes(arrived(ring), GemmLcf::<N_BLOCK>::STAGE_BYTES);
                        let (sa, sb) = (
                            GemmLcf::<N_BLOCK>::a_at(inputs, ring),
                            GemmLcf::<N_BLOCK>::b_at(inputs, ring),
                        );
                        unroll!(M_BLOCK, |i| {
                            tma::load_async(
                                nth::<Base>(sa, i as u32),
                                a,
                                Coord::new(0, 0, x + i as i32, iter),
                                arrived(ring),
                            );
                        });
                        // B is [N, K]: tile row = N block, tile column = K step.
                        unroll!(N_BLOCK, |i| {
                            tma::load_async(
                                nth::<Base>(sb, i as u32),
                                b,
                                Coord::new(0, 0, y + i as i32, iter),
                                arrived(ring),
                            );
                        });
                    }
                };
                let mut task_iter = 0;
                loop {
                    let Some((x, y, num_iters)) =
                        common_setup::<N_BLOCK>(task_iter, c_rows, c_cols, a_cols)
                    else {
                        break;
                    };
                    let mut input_ring = 0;
                    GemmRoles::decrease_producer_registers();
                    let mut load_iter = 0;
                    // Fill the pipeline up to the finish block.
                    while load_iter < GemmLcf::<N_BLOCK>::SAFE_STAGES as i32
                        && load_iter < num_iters
                    {
                        sync::wait(finished(input_ring), bits.get::<1>(input_ring));
                        bits.update::<1>(input_ring);
                        load(input_ring, x, y, load_iter);
                        input_ring = GemmLcf::<N_BLOCK>::advance(input_ring);
                        load_iter += 1;
                    }
                    // The consumers' previous finish is done before the rest overwrites it.
                    sync::wait(
                        finish_finished,
                        GemmLcf::<N_BLOCK>::finish_phase(task_iter as u32),
                    );
                    while load_iter < num_iters {
                        sync::wait(finished(input_ring), bits.get::<1>(input_ring));
                        bits.update::<1>(input_ring);
                        load(input_ring, x, y, load_iter);
                        input_ring = GemmLcf::<N_BLOCK>::advance(input_ring);
                        load_iter += 1;
                    }
                    // The producer warps finish before the consumers proceed.
                    Group::<{ GemmRoles::PRODUCER_WARPS }>::sync(13);
                    task_iter += 1;
                }
            } else {
                everyone::sync(15);
                let mut accum = RtFl::<1, W>::new();
                let mut task_iter = 0;
                loop {
                    let Some((x, y, num_iters)) =
                        common_setup::<N_BLOCK>(task_iter, c_rows, c_cols, a_cols)
                    else {
                        break;
                    };
                    let mut input_ring = 0;
                    // `consumer::setup`.
                    GemmRoles::increase_consumer_registers();
                    Warp::zero(&mut accum);
                    let g = Warpgroup::groupid();
                    for _ in 0..num_iters {
                        // Wait for memory to arrive; the phase changes at half the ring's rate.
                        sync::wait(arrived(input_ring), bits.get::<0>(input_ring));
                        bits.update::<0>(input_ring);
                        // `consumer::compute`: this consumer's 64 rows × 64 K by B's N rows × 64 K.
                        mma_abt::<BN, 64, W>(
                            &mut accum,
                            nth::<Base>(GemmLcf::<N_BLOCK>::a_at(inputs, input_ring), g),
                            StBf::<BN, 64>::at(GemmLcf::<N_BLOCK>::b_at(inputs, input_ring)),
                        );
                        // The WGMMA reads shared memory asynchronously: wait before handing
                        // the input block back.
                        mma_async_wait::<0>();
                        if laneid() == 0 {
                            sync::arrive::<1>(finished(input_ring));
                        }
                        input_ring = GemmLcf::<N_BLOCK>::advance(input_ring);
                    }
                    // The finish block is not overwritten until every consumer warp is done.
                    Group::<CONSUMER_WARPS>::sync(14);
                    // `consumer::finish`: `finish.c[g]`, its N_BLOCK tiles one `wide_tile`.
                    let row = nth::<[Base; N_BLOCK]>(finish, g);
                    Warpgroup::store(StBf::<64, BN>::at(row[0].base), &accum);
                    Warpgroup::sync(g + 4);
                    if Warpgroup::laneid() == 0 {
                        unroll!(N_BLOCK, |i| {
                            tma::store_async(c, row[i], Coord::new(0, 0, x, y + i as i32));
                            // The store has read the finish block before it is reused.
                            tma::store_async_read_wait::<0>();
                        });
                    }
                    Warp::zero(&mut accum);
                    if laneid() == 0 {
                        sync::arrive::<1>(finish_finished);
                    }
                    Group::<CONSUMER_WARPS>::sync(14);
                    task_iter += 1;
                }
            }
        }
    }
}

type TkGemm = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    u32,
    u32,
    u32,
    *mut c_void,
) -> i32;
type TkPrepare = unsafe extern "C" fn() -> i32;

/// `n` bf16 of magnitude 2^-8 .. 2^2, both signs, every mantissa: sums that neither overflow nor
/// vanish, from a seeded LCG.
fn operand(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(2 * n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let r = (s >> 33) as u32;
        let v = (r & 0x8000) | ((119 + (r >> 16) % 11) << 7) | (r & 0x7F);
        out.extend_from_slice(&(v as u16).to_le_bytes());
    }
    out
}

/// Prints a case's verdict; returns whether ours and TK's are identical.
fn verdict(name: &str, a: &[u8], b: &[u8]) -> bool {
    let differ = a.iter().zip(b).filter(|(x, y)| x != y).count();
    // A case that wrote nothing would compare sentinel to sentinel.
    let written = b.iter().any(|&x| x != 0xA5);
    if differ == 0 && written {
        println!("FIXTURE live_gemm/{name} IDENTICAL ({} bytes)", a.len());
        return true;
    }
    let first = (0..a.len()).find(|&j| a[j] != b[j]).unwrap_or(0);
    println!(
        "FIXTURE live_gemm/{name} DIFFER {differ}/{} bytes, first at {first}{}",
        a.len(),
        if written { "" } else { " (TK wrote nothing)" }
    );
    false
}

/// The port's launch, `launch_abt`'s: the three maps, `H100_SXM_SMS` CTAs of lcf's block.
fn ours(
    m: &kernels::LoadedModule,
    s: &CudaStream,
    col64: bool,
    (a, b, c): (u64, u64, u64),
    (rows, cols, k): (u32, u32, u32),
) -> Res<()> {
    let map = |p: u64, r: u32, cl: u32| {
        Map::new(Gl::<Bf16, 1, 1, -1, -1>::new(p as *mut Bf16, 1, 1, r, cl))
            .map_err(|e| format!("cuTensorMapEncodeTiled: {e}"))
    };
    let (am, bm, cm) = (map(a, rows, k)?, map(b, cols, k)?, map(c, rows, cols)?);
    let cfg = LaunchConfig1D::new(GRID, GemmRoles::NUM_THREADS, GemmLcf::<4>::SMEM);
    let (r, cl, kk) = (rows as i32, cols as i32, k as i32);
    if col64 {
        let prep = m.prepare_gemm_bf16_abt::<1, 64, 4>(cfg)?;
        // SAFETY: the maps cover live buffers of the launch's shape.
        unsafe { m.gemm_bf16_abt::<1, 64, 4>(s, &prep, am, bm, cm, r, cl, kk)? };
    } else {
        let prep = m.prepare_gemm_bf16_abt::<4, 256, 16>(cfg)?;
        // SAFETY: as above.
        unsafe { m.gemm_bf16_abt::<4, 256, 16>(s, &prep, am, bm, cm, r, cl, kk)? };
    }
    Ok(())
}

/// One case: `(name, col64, m, n, k, timed)`.
type Case = (&'static str, bool, u32, u32, u32, bool);

const CASES: &[Case] = &[
    // Live: lm_head at m = 128 (35B, 27B, Gemma).
    (
        "lm_head_35b_128x248320x2048",
        false,
        128,
        248320,
        2048,
        true,
    ),
    (
        "lm_head_27b_128x248320x5120",
        false,
        128,
        248320,
        5120,
        false,
    ),
    (
        "lm_head_gemma_128x262144x2816",
        false,
        128,
        262144,
        2816,
        false,
    ),
    // Live: the 35B's [m, 2048, 4096] and its router at n = 256, at the end buckets.
    ("dense_35b_512x2048x4096", false, 512, 2048, 4096, false),
    ("dense_35b_4096x2048x4096", false, 4096, 2048, 4096, true),
    ("router_35b_512x256x2048", false, 512, 256, 2048, false),
    ("router_35b_4096x256x2048", false, 4096, 256, 2048, false),
    // Live: Gemma's router on 64-column tiles.
    (
        "col64_router_gemma_512x128x2816",
        true,
        512,
        128,
        2816,
        false,
    ),
    (
        "col64_router_gemma_4096x128x2816",
        true,
        4096,
        128,
        2816,
        true,
    ),
    // Near-misses: 170 tasks over 132 CTAs, a partial super-row, 5 K steps (past the 3 safe
    // stages, not a multiple of 4); one task of one K step; col64 with no full super-row and 3 K
    // steps.
    ("near_2176x2560x320", false, 2176, 2560, 320, false),
    ("near_128x256x64", false, 128, 256, 64, false),
    ("col64_near_384x704x192", true, 384, 704, 192, false),
];

/// Microseconds a launch, the mean of `REPS` after one warm-up.
fn time(s: &CudaStream, mut f: impl FnMut() -> Res<()>) -> Res<f64> {
    const REPS: u32 = 20;
    f()?;
    s.synchronize()?;
    let t = Instant::now();
    for _ in 0..REPS {
        f()?;
    }
    s.synchronize()?;
    Ok(t.elapsed().as_secs_f64() * 1e6 / f64::from(REPS))
}

/// Runs every case through both builds; returns how many differ.
pub fn run(
    ctx: &std::sync::Arc<CudaContext>,
    stream: &CudaStream,
    tier: &libloading::Library,
) -> Res<u32> {
    let module = unsafe { kernels::load(ctx) }?;
    let (gemm, gemm64, prep, prep64): (TkGemm, TkGemm, TkPrepare, TkPrepare) = unsafe {
        (
            *tier.get(b"scratchy_cuda_gemm_bf16_abt")?,
            *tier.get(b"scratchy_cuda_gemm_col64_bf16_abt")?,
            *tier.get(b"scratchy_cuda_gemm_bf16_abt_prepare")?,
            *tier.get(b"scratchy_cuda_gemm_col64_bf16_abt_prepare")?,
        )
    };
    let (e, e64) = unsafe { (prep(), prep64()) };
    assert!(e == 0 && e64 == 0, "TK's prepare returned {e}, {e64}");
    let raw = stream.cu_stream() as *mut c_void;
    // One A and one B for every case: each reads its `[m, k]` and `[n, k]` prefix.
    let a_len = CASES.iter().map(|c| c.2 * c.4).max().unwrap_or(0) as usize;
    let b_len = CASES
        .iter()
        .map(|c| c.3 as usize * c.4 as usize)
        .max()
        .unwrap_or(0);
    let a = DeviceBuffer::from_host(stream, &operand(a_len, 0xA))?;
    let b = DeviceBuffer::from_host(stream, &operand(b_len, 0xB))?;
    let mut failed = 0;
    for &(name, col64, m, n, k, timed) in CASES {
        let sentinel = vec![0xA5u8; 2 * m as usize * n as usize];
        let (c_ours, c_tk) = (
            DeviceBuffer::from_host(stream, &sentinel)?,
            DeviceBuffer::from_host(stream, &sentinel)?,
        );
        let ptrs = (a.cu_deviceptr(), b.cu_deviceptr(), c_ours.cu_deviceptr());
        let run_ours = || ours(&module, stream, col64, ptrs, (m, n, k));
        let launch = if col64 { gemm64 } else { gemm };
        let run_tk = || -> Res<()> {
            let e = unsafe {
                launch(
                    a.cu_deviceptr() as *const c_void,
                    b.cu_deviceptr() as *const c_void,
                    c_tk.cu_deviceptr() as *mut c_void,
                    m,
                    n,
                    k,
                    raw,
                )
            };
            if e != 0 {
                return Err(format!("{name}: TK's launch returned {e}").into());
            }
            Ok(())
        };
        run_ours()?;
        run_tk()?;
        stream.synchronize()?;
        if !verdict(
            name,
            &c_ours.to_host_vec(stream)?,
            &c_tk.to_host_vec(stream)?,
        ) {
            failed += 1;
        }
        if timed {
            let (t_ours, t_tk) = (time(stream, run_ours)?, time(stream, run_tk)?);
            println!("TIME live_gemm/{name} ours {t_ours:.2} us, TK {t_tk:.2} us");
        }
    }
    Ok(failed)
}
