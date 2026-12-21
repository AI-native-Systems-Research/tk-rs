//! #36's unit fixture: lcf's phase bits ([`PhaseBits`], [`Ring::advance`]) and a small lcf kernel
//! ([`Roles`], [`Lcf`], the task loop inline) against `tk/lcf.cu`, which runs the same cases through
//! ThunderKittens (`get_phasebit`/`update_phasebit`/`ring_advance`, `prototype::lcf::kernel`).
//! The pipeline cases record the data each stage passed from the 4 producer warps to the 8
//! consumer warps and what the finish block passed, over tasks of 0 to 33 K steps on 3 and 4
//! stages, so a wrong phase, stage or arrival count reads a stale or foreign tag (or hangs). The
//! case list (order and names) is `lcf.cu`'s `NAMES`.

use std::ffi::{CStr, c_char, c_void};

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::shared::{DynamicSharedArray, SharedArray, cvta_generic_to_shared_u32};
use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread};

use scratchy_target_cuda_tiles::lcf::{Lcf, Roles};
use scratchy_target_cuda_tiles::ring::{PhaseBits, Ring};
use scratchy_target_cuda_tiles::st::StFl;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// `lcf.cu`'s `TASKS`, `MAXIT`, `CWARPS` and `PIPE`.
const TASKS: u32 = 10;
const MAXIT: u32 = 33;
const CWARPS: u32 = 8;
const PIPE: u32 = TASKS * MAXIT * CWARPS * 4;
const OUT_WORDS: u32 = PIPE + TASKS * CWARPS;
/// Each task's K steps: none, fewer than, equal to and past the stages, the most `MAXIT`.
const ITERS: [i32; TASKS as usize] = [5, 1, 0, 7, 3, 2, 16, 9, 4, 33];

type Block = StFl<16, 16>;
type ToyRoles = Roles<CWARPS, 4, 232, 40>;
/// `toy<N>`: `input_block { st_fl<16, 16> t; }`, `finish_block` the same, the default
/// `PRODUCER_BARRIER_ARRIVALS` (one a producer warp).
type ToyLcf<const N: u32> = Lcf<ToyRoles, N, 4, Block, [Block; 0], Block>;
/// The most semaphores a case's ring has (4 stages).
const MAX_SEMAPHORES: usize = 9;

const _: () = assert!(ToyRoles::NUM_THREADS == 384 && ToyLcf::<4>::SMEM == 231424);
const _: () = assert!(ToyLcf::<4>::SEMAPHORES == MAX_SEMAPHORES);
const _: () = assert!(ITERS[9] as u32 == MAXIT);

#[cuda_module]
pub mod kernels {
    use super::*;
    use scratchy_target_cuda_tiles::group::{Group, Warpgroup, everyone, laneid, warpid};
    use scratchy_target_cuda_tiles::sync;
    use scratchy_target_cuda_tiles::util::Move;

    /// `phasebits_ker<N>`.
    #[kernel]
    #[launch_contract(domain = 1, block = (1, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn phasebits<const N: u32>(iters: *const i32, out: *mut u32) {
        let mut bits: PhaseBits = Ring::<N, 0, Block, Block, true>::phase_bits();
        let mut o = 0;
        for t in 0..TASKS as usize {
            let n = unsafe { *iters.add(t) };
            let mut ring = 0;
            for _ in 0..n {
                unsafe { *out.add(o) = (1 << 16) | (ring << 8) | bits.get::<1>(ring) };
                o += 1;
                bits.update::<1>(ring);
                ring = Ring::<N, 0, Block, Block, true>::advance(ring);
            }
            ring = 0;
            for _ in 0..n {
                unsafe { *out.add(o) = (ring << 8) | bits.get::<0>(ring) };
                o += 1;
                bits.update::<0>(ring);
                ring = Ring::<N, 0, Block, Block, true>::advance(ring);
            }
        }
    }

    /// `lcf::kernel<toy<N>>`.
    #[kernel]
    #[launch_bounds(384, 1)]
    #[launch_contract(domain = 1, block = (384, 1, 1), dynamic_shared = 231424, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn pipeline<const N: u32>(out: *mut u32, iters: *const i32) {
        const { assert!(ToyLcf::<N>::SEMAPHORES <= MAX_SEMAPHORES) };
        static mut BARS: SharedArray<u64, MAX_SEMAPHORES, 8> = SharedArray::UNINIT;
        let shm = unsafe { cvta_generic_to_shared_u32(DynamicSharedArray::<u8, 16>::get_raw()) };
        let bars = unsafe { cvta_generic_to_shared_u32(&raw const BARS as *const u8) };
        let inputs = ToyLcf::<N>::inputs(shm);
        let finish = ToyLcf::<N>::finish(shm).base;
        let finish_finished = ToyLcf::<N>::finish_finished(bars);
        let mut bits = ToyLcf::<N>::phase_bits();
        // `toy::common_setup`: the task and its K steps, or `None`.
        let setup = |task_iter: i32| -> Option<(i32, i32)> {
            let task = task_iter * thread::gridDim_x() as i32 + thread::blockIdx_x() as i32;
            if task >= TASKS as i32 {
                return None;
            }
            Some((task, unsafe { *iters.add(task as usize) }))
        };
        unsafe {
            if ToyRoles::is_producer() {
                if warpid() == CWARPS {
                    ToyLcf::<N>::init_semaphores(bars);
                }
                everyone::sync(15);
                // `toy::producer::load`.
                let load = |ring: u32, task: i32, iter: i32| {
                    if laneid() == 0 {
                        let w = Warpgroup::warpid();
                        let tag = ((task as u32) << 16) | ((iter as u32) << 4) | w;
                        i32::sts(ToyLcf::<N>::a_at(inputs, ring) + 4 * w, tag as i32);
                        sync::arrive::<1>(ToyLcf::<N>::inputs_arrived(bars, ring));
                    }
                };
                let mut task_iter = 0;
                loop {
                    let Some((task, num_iters)) = setup(task_iter) else {
                        break;
                    };
                    let mut input_ring = 0;
                    ToyRoles::decrease_producer_registers();
                    let mut load_iter = 0;
                    while load_iter < ToyLcf::<N>::SAFE_STAGES as i32 && load_iter < num_iters {
                        let f = ToyLcf::<N>::inputs_finished(bars, input_ring);
                        sync::wait(f, bits.get::<1>(input_ring));
                        bits.update::<1>(input_ring);
                        load(input_ring, task, load_iter);
                        input_ring = ToyLcf::<N>::advance(input_ring);
                        load_iter += 1;
                    }
                    sync::wait(finish_finished, ToyLcf::<N>::finish_phase(task_iter as u32));
                    while load_iter < num_iters {
                        let f = ToyLcf::<N>::inputs_finished(bars, input_ring);
                        sync::wait(f, bits.get::<1>(input_ring));
                        bits.update::<1>(input_ring);
                        load(input_ring, task, load_iter);
                        input_ring = ToyLcf::<N>::advance(input_ring);
                        load_iter += 1;
                    }
                    Group::<{ ToyRoles::PRODUCER_WARPS }>::sync(13);
                    task_iter += 1;
                }
            } else {
                everyone::sync(15);
                let mut task_iter = 0;
                loop {
                    let Some((task, num_iters)) = setup(task_iter) else {
                        break;
                    };
                    let mut input_ring = 0;
                    ToyRoles::increase_consumer_registers();
                    for it in 0..num_iters {
                        let a = ToyLcf::<N>::inputs_arrived(bars, input_ring);
                        sync::wait(a, bits.get::<0>(input_ring));
                        bits.update::<0>(input_ring);
                        // `toy::consumer::compute`.
                        if laneid() == 0 {
                            let w = ToyLcf::<N>::a_at(inputs, input_ring);
                            let o = (((task as u32 * MAXIT + it as u32) * CWARPS + warpid()) * 4)
                                as usize;
                            for k in 0..4 {
                                *out.add(o + k) = i32::lds(w + 4 * k as u32) as u32;
                            }
                            sync::arrive::<1>(ToyLcf::<N>::inputs_finished(bars, input_ring));
                        }
                        input_ring = ToyLcf::<N>::advance(input_ring);
                    }
                    Group::<CWARPS>::sync(14);
                    // `toy::consumer::finish`.
                    let g = Warpgroup::groupid();
                    if laneid() == 0 {
                        let v = task as u32 * CWARPS + warpid() + 1;
                        i32::sts(finish + 4 * warpid(), v as i32);
                    }
                    Warpgroup::sync(g + 4);
                    if Warpgroup::laneid() == 0 {
                        for k in 0..4 {
                            let o = (PIPE + task as u32 * CWARPS + g * 4 + k) as usize;
                            *out.add(o) = i32::lds(finish + 4 * (g * 4 + k)) as u32;
                        }
                    }
                    if laneid() == 0 {
                        sync::arrive::<1>(finish_finished);
                    }
                    Group::<CWARPS>::sync(14);
                    task_iter += 1;
                }
            }
        }
    }
}

type TkCases = unsafe extern "C" fn() -> i32;
type TkName = unsafe extern "C" fn(i32) -> *const c_char;
type TkRun = unsafe extern "C" fn(i32, *const c_void, *mut c_void, *mut c_void) -> i32;
type Ours = fn(&kernels::LoadedModule, &CudaStream, u64, u64) -> Res<()>;

fn phasebits<const N: u32>(
    m: &kernels::LoadedModule,
    s: &CudaStream,
    it: u64,
    out: u64,
) -> Res<()> {
    let prep = m.prepare_phasebits::<N>(LaunchConfig1D::new(1, 1, 0))?;
    // SAFETY: `it` holds `TASKS` ints and `out` `OUT_WORDS` words.
    unsafe { m.phasebits::<N>(s, &prep, it as *const i32, out as *mut u32)? };
    Ok(())
}

fn pipeline<const N: u32>(m: &kernels::LoadedModule, s: &CudaStream, it: u64, out: u64) -> Res<()> {
    let cfg = LaunchConfig1D::new(2, ToyRoles::NUM_THREADS, ToyLcf::<N>::SMEM);
    let prep = m.prepare_pipeline::<N>(cfg)?;
    // SAFETY: as above.
    unsafe { m.pipeline::<N>(s, &prep, out as *mut u32, it as *const i32)? };
    Ok(())
}

const CASES: &[(&str, Ours)] = &[
    ("phasebits_s1", phasebits::<1>),
    ("phasebits_s3", phasebits::<3>),
    ("phasebits_s4", phasebits::<4>),
    ("phasebits_s16", phasebits::<16>),
    ("pipeline_s3", pipeline::<3>),
    ("pipeline_s4", pipeline::<4>),
];

/// Runs every case through both builds; returns how many differ.
pub fn run(
    ctx: &std::sync::Arc<CudaContext>,
    stream: &CudaStream,
    tk: &libloading::Library,
) -> Res<u32> {
    let module = unsafe { kernels::load(ctx) }?;
    let (cases, name, run): (TkCases, TkName, TkRun) = unsafe {
        (
            *tk.get(b"tkfix_lcf_cases")?,
            *tk.get(b"tkfix_lcf_name")?,
            *tk.get(b"tkfix_lcf_run")?,
        )
    };
    let n = unsafe { cases() };
    assert_eq!(
        n as usize,
        CASES.len(),
        "lcf.cu has {n} cases, lcf.rs {}",
        CASES.len()
    );
    let iters: Vec<u8> = ITERS.iter().flat_map(|v| v.to_le_bytes()).collect();
    let iters = DeviceBuffer::from_host(stream, &iters)?;
    let sentinel = vec![0xA5u8; 4 * OUT_WORDS as usize];
    let mut failed = 0;
    for (i, &(case, ours)) in CASES.iter().enumerate() {
        let theirs_name = unsafe { CStr::from_ptr(name(i as i32)) }.to_str()?;
        assert_eq!(theirs_name, case, "case {i}: lcf.cu names it {theirs_name}");
        let (a, b) = (
            DeviceBuffer::from_host(stream, &sentinel)?,
            DeviceBuffer::from_host(stream, &sentinel)?,
        );
        ours(&module, stream, iters.cu_deviceptr(), a.cu_deviceptr())?;
        let e = unsafe {
            run(
                i as i32,
                iters.cu_deviceptr() as *const c_void,
                b.cu_deviceptr() as *mut c_void,
                stream.cu_stream() as *mut c_void,
            )
        };
        assert_eq!(e, 0, "{case}: TK's launch returned {e}");
        stream.synchronize()?;
        let (a, b) = (a.to_host_vec(stream)?, b.to_host_vec(stream)?);
        let differ = (0..a.len() / 4)
            .filter(|&j| a[4 * j..4 * j + 4] != b[4 * j..4 * j + 4])
            .count();
        let written = b.iter().any(|&x| x != 0xA5);
        if differ == 0 && written {
            println!("FIXTURE lcf/{case} IDENTICAL ({} bytes)", a.len());
        } else {
            println!(
                "FIXTURE lcf/{case} DIFFER {differ}/{} words{}",
                a.len() / 4,
                if written { "" } else { " (TK wrote nothing)" }
            );
            failed += 1;
        }
    }
    Ok(failed)
}
