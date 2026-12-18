//! #29's live kernels: the two whose only primitives are TMA's, each statement for statement over
//! the tiles crate, against the tier's own build of it (`--tier`: the tier's `.o`, build.rs's flags
//! and constants header, linked into one library) on the same buffers. A copy kernel's output is
//! its input's bytes, so the gate is bit-identity; every output buffer starts as a sentinel, so a
//! write past a tail differs too.
//!
//! - `gather_last_row_bf16` (`kernels/gather_last_row_bf16.cu`): a `gl<int>` element read, then
//!   the descriptor-free bulk copy through shared memory.
//! - `gate_split_bf16` (`kernels/gate_split_bf16.cu`): plain `st_bf<16, 256>` maps, a 2-stage
//!   ring, `store_async_read_wait`, and its `ONE_ROW` form.

use std::ffi::c_void;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::shared::{DynamicSharedArray, SharedArray, cvta_generic_to_shared_u32};
use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread, warp};

use scratchy_target_cuda_tiles::dtype::Bf16;
use scratchy_target_cuda_tiles::gl::Gl;
use scratchy_target_cuda_tiles::ring::Ring;
use scratchy_target_cuda_tiles::st::StBf;
use scratchy_target_cuda_tiles::sync::WARP;
use scratchy_target_cuda_tiles::tma::TensorMap;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// `gather_last_row_bf16.cu`'s `CHUNK`: the bf16 elements one bulk copy moves at most.
const CHUNK: i32 = 4096;
/// `step::GATHER_LAST_ROW_BF16_COLS`: `cols` is a multiple of it.
const GATHER_VEC: u32 = 8;

/// `gate_split_bf16.cu`'s tile: one 16-row block of one 256-wide head, plain.
type SplitTile = StBf<16, 256, false>;
/// Its ring: 2 stages of a query and a gate tile, `tma_swizzle_allocator`'s 1,024 bytes of slack.
type SplitRing = Ring<2, 1024, SplitTile, SplitTile>;

// `#[launch_contract]` takes literals: the types above must agree with them.
const _: () = assert!(
    SplitRing::SMEM == 33792,
    "gate_split's dynamic_shared is SplitRing::SMEM"
);
const _: () = assert!(WARP == 32, "both kernels' block is one warp");
const _: () = assert!(CHUNK == 4096, "gather's buffer is CHUNK bf16");

#[cuda_module]
pub mod kernels {
    use super::*;
    use scratchy_target_cuda_tiles::alloc::TmaSwizzleAllocator;
    use scratchy_target_cuda_tiles::gl::Coord;
    use scratchy_target_cuda_tiles::sync;
    use scratchy_target_cuda_tiles::tma;

    /// `gather_last_row_bf16_ker`.
    #[kernel]
    #[launch_bounds(32, 1)]
    #[launch_contract(domain = 1, block = (32, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn gather_last_row_bf16(
        sequence: Gl<i32, 1, 1, 1, -1>,
        x: Gl<Bf16, 1, 1, -1, -1>,
        rows: i32,
        cols: i32,
    ) {
        static mut BUF: SharedArray<u8, 8192, 16> = SharedArray::UNINIT;
        static mut ARRIVED: SharedArray<u64, 1, 8> = SharedArray::UNINIT;
        let buf = unsafe { cvta_generic_to_shared_u32(&raw const BUF as *const u8) };
        let arrived = unsafe { cvta_generic_to_shared_u32(&raw const ARRIVED as *const u8) };

        let src = unsafe { *sequence.ptr(Coord::new(0, 0, 0, 1)) } - 1;
        if src <= 0 || src >= rows {
            return;
        }
        let c0 = thread::blockIdx_x() as i32 * CHUNK;
        let bytes = CHUNK.min(cols - c0) as u32 * 2;
        unsafe {
            if thread::threadIdx_x() % WARP == 0 {
                sync::init_semaphore::<0, 1>(arrived);
            }
            warp::sync_mask(0xffff_ffff);
            tma::warp::expect_bytes(arrived, bytes);
            tma::warp::load_async_bytes(buf, x.ptr(Coord::new(0, 0, src, c0)), bytes, arrived);
            sync::wait(arrived, 0);
            tma::warp::store_async_bytes(x.ptr(Coord::new(0, 0, 0, c0)), buf, bytes);
            tma::warp::store_async_wait::<0>();
        }
    }

    /// `gate_split_bf16_ker<ONE_ROW>`.
    #[kernel]
    #[launch_bounds(32, 1)]
    #[launch_contract(domain = 1, block = (32, 1, 1), dynamic_shared = 33792, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn gate_split_bf16<const ONE_ROW: bool>(
        #[grid_constant] qg: &TensorMap<SplitTile, 2>,
        #[grid_constant] q: &TensorMap<SplitTile, 2>,
        #[grid_constant] gate: &TensorMap<SplitTile, 2>,
        heads: i32,
    ) {
        static mut ARRIVED: SharedArray<u64, { SplitRing::STAGES as usize }, 8> =
            SharedArray::UNINIT;
        let smem = DynamicSharedArray::<u8, 16>::get_raw();
        let mut al = TmaSwizzleAllocator::new(unsafe { cvta_generic_to_shared_u32(smem) });
        // TK's `q_smem[STAGES]` then `g_smem[STAGES]`: the ring's A tiles, then its B tiles.
        let ring: [SplitTile; 2 * SplitRing::STAGES as usize] = al.allocate();
        let base = ring[0].base;
        let (q_smem, g_smem) = (
            |s: u32| SplitRing::a(base, s),
            |s: u32| SplitRing::b(base, s),
        );
        let bars = unsafe { cvta_generic_to_shared_u32(&raw const ARRIVED as *const u8) };
        let arrived = |s: u32| SplitRing::arrived(bars, s);

        let row_block = if ONE_ROW {
            0
        } else {
            thread::blockIdx_x() as i32
        };
        let first = if ONE_ROW {
            thread::blockIdx_x() as i32
        } else {
            0
        };
        let heads = if ONE_ROW { 1 } else { heads };
        unsafe {
            if thread::threadIdx_x() % WARP == 0 {
                for s in 0..SplitRing::STAGES {
                    sync::init_semaphore::<0, 1>(arrived(s));
                }
            }
            warp::sync_mask(0xffff_ffff);

            let issue = |k: i32| {
                let stage = SplitRing::stage(k as u32);
                let h = first + k;
                tma::warp::expect_bytes(arrived(stage), 2 * SplitTile::TX_BYTES);
                tma::warp::load_async(
                    q_smem(stage),
                    qg,
                    Coord::new(0, 0, row_block, 2 * h),
                    arrived(stage),
                );
                tma::warp::load_async(
                    g_smem(stage),
                    qg,
                    Coord::new(0, 0, row_block, 2 * h + 1),
                    arrived(stage),
                );
            };
            issue(0);
            for k in 0..heads {
                let stage = SplitRing::stage(k as u32);
                let h = first + k;
                tma::warp::store_async_read_wait::<0>();
                warp::sync_mask(0xffff_ffff);
                if k + 1 < heads {
                    issue(k + 1);
                }
                sync::wait(arrived(stage), SplitRing::phase(k as u32));
                let at = Coord::new(0, 0, row_block, h);
                tma::warp::store_async(q, q_smem(stage), at);
                tma::warp::store_async(gate, g_smem(stage), at);
            }
            tma::warp::store_async_wait::<0>();
        }
    }
}

use scratchy_target_cuda_tiles::tma::TmaBox;

type TkGather = unsafe extern "C" fn(*mut c_void, *const c_void, u32, u32, *mut c_void) -> i32;
type TkSplit = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
    *mut c_void,
) -> i32;

/// A deterministic bf16 fill of `n` elements: every byte value, no period along a row.
fn fill(n: usize, salt: u32) -> Vec<u8> {
    (0..n as u32 * 2)
        .map(|i| (i.wrapping_mul(2_654_435_761u32.wrapping_add(salt)) >> 13) as u8)
        .collect()
}

/// The sentinel an output starts as.
fn sentinel(n: usize) -> Vec<u8> {
    vec![0xA5; n * 2]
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

/// `scratchy_cuda_gather_last_row_bf16`'s launch of the port: one warp per `CHUNK` columns.
fn gather_ours(
    m: &kernels::LoadedModule,
    s: &CudaStream,
    x: u64,
    seq: u64,
    rows: u32,
    cols: u32,
) -> Res<()> {
    let sg = Gl::<i32, 1, 1, 1, -1>::new(seq as *mut i32, 1, 1, 1, 2);
    let xg = Gl::<Bf16, 1, 1, -1, -1>::new(x as *mut Bf16, 1, 1, rows, cols);
    let cfg = LaunchConfig1D::new(cols.div_ceil(CHUNK as u32), WARP, 0);
    let prep = m.prepare_gather_last_row_bf16(cfg)?;
    // SAFETY: `x` holds `rows · cols` bf16 and `seq` 2 i32, both live.
    unsafe { m.gather_last_row_bf16(s, &prep, sg, xg, rows as i32, cols as i32)? };
    Ok(())
}

/// `scratchy_cuda_gate_split_bf16`'s launch of the port.
fn split_ours(
    m: &kernels::LoadedModule,
    s: &CudaStream,
    qg: u64,
    q: u64,
    g: u64,
    rows: u32,
    heads: u32,
) -> Res<()> {
    let half = heads * SplitTile::COLS;
    let map = |p: u64, cols: u32| {
        TensorMap::<SplitTile, 2>::new(Gl::<Bf16, 1, 1, -1, -1>::new(
            p as *mut Bf16,
            1,
            1,
            rows,
            cols,
        ))
        .map_err(|e| format!("cuTensorMapEncodeTiled: {e}"))
    };
    let (qgm, qm, gm) = (map(qg, 2 * half)?, map(q, half)?, map(g, half)?);
    if rows == 1 {
        let prep =
            m.prepare_gate_split_bf16::<true>(LaunchConfig1D::new(heads, WARP, SplitRing::SMEM))?;
        // SAFETY: the maps cover live buffers of the launch's shape.
        unsafe { m.gate_split_bf16::<true>(s, &prep, qgm, qm, gm, heads as i32)? };
    } else {
        let grid = rows.div_ceil(SplitTile::ROWS);
        let prep =
            m.prepare_gate_split_bf16::<false>(LaunchConfig1D::new(grid, WARP, SplitRing::SMEM))?;
        // SAFETY: as above.
        unsafe { m.gate_split_bf16::<false>(s, &prep, qgm, qm, gm, heads as i32)? };
    }
    Ok(())
}

/// Runs every case through both builds; returns how many differ.
pub fn run(
    ctx: &std::sync::Arc<CudaContext>,
    stream: &CudaStream,
    tier: &libloading::Library,
) -> Res<u32> {
    let module = unsafe { kernels::load(ctx) }?;
    let (gather, split): (TkGather, TkSplit) = unsafe {
        (
            *tier.get(b"scratchy_cuda_gather_last_row_bf16")?,
            *tier.get(b"scratchy_cuda_gate_split_bf16")?,
        )
    };
    let raw = |s: &CudaStream| s.cu_stream() as *mut c_void;
    let mut failed = 0;

    // (rows, cols, q_len): a partial last chunk, a whole one, and the three no-copy q_lens.
    for (rows, cols, q_len) in [
        (128, 5120, 77),
        (64, 8192, 64),
        (128, 4104, 2),
        (128, 5120, 1),
        (128, 5120, 0),
        (128, 5120, 129),
    ] {
        assert_eq!(cols % GATHER_VEC, 0, "the launcher's shape rule");
        let x = fill((rows * cols) as usize, cols ^ q_len);
        let seq: Vec<u8> = [5u32, q_len].iter().flat_map(|v| v.to_le_bytes()).collect();
        let (a, b) = (
            DeviceBuffer::from_host(stream, &x)?,
            DeviceBuffer::from_host(stream, &x)?,
        );
        let sq = DeviceBuffer::from_host(stream, &seq)?;
        gather_ours(
            &module,
            stream,
            a.cu_deviceptr(),
            sq.cu_deviceptr(),
            rows,
            cols,
        )?;
        let e = unsafe {
            gather(
                b.cu_deviceptr() as *mut c_void,
                sq.cu_deviceptr() as *const c_void,
                rows,
                cols,
                raw(stream),
            )
        };
        assert_eq!(e, 0, "TK's gather returned {e}");
        stream.synchronize()?;
        let name = format!("gather_{rows}x{cols}_q{q_len}");
        if !verdict(&name, &a.to_host_vec(stream)?, &b.to_host_vec(stream)?) {
            failed += 1;
        }
    }

    // (rows, heads): the one-row form, a whole block, a partial last block, and a model's width.
    for (rows, heads) in [(1, 24), (16, 4), (37, 4), (130, 24)] {
        let half = heads * SplitTile::COLS;
        let qg = fill((rows * 2 * half) as usize, rows * heads);
        let n = (rows * half) as usize;
        let src = DeviceBuffer::from_host(stream, &qg)?;
        let bufs = [0; 4].map(|_| DeviceBuffer::from_host(stream, &sentinel(n)));
        let [qa, ga, qb, gb] = bufs;
        let (qa, ga, qb, gb) = (qa?, ga?, qb?, gb?);
        split_ours(
            &module,
            stream,
            src.cu_deviceptr(),
            qa.cu_deviceptr(),
            ga.cu_deviceptr(),
            rows,
            heads,
        )?;
        let e = unsafe {
            split(
                src.cu_deviceptr() as *const c_void,
                qb.cu_deviceptr() as *mut c_void,
                gb.cu_deviceptr() as *mut c_void,
                rows,
                half,
                SplitTile::COLS,
                raw(stream),
            )
        };
        assert_eq!(e, 0, "TK's gate_split returned {e}");
        stream.synchronize()?;
        let mut ours = qa.to_host_vec(stream)?;
        ours.extend(ga.to_host_vec(stream)?);
        let mut theirs = qb.to_host_vec(stream)?;
        theirs.extend(gb.to_host_vec(stream)?);
        if !verdict(&format!("gate_split_{rows}x{heads}"), &ours, &theirs) {
            failed += 1;
        }
    }
    Ok(failed)
}
