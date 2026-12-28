//! SCRATCH (#83 3.1): where a one-row norm and its quantization live across SMs. One cooperative
//! launch of one CTA per SM plays the norm's dependency chain `rounds` times: the GEMV before it
//! (its `cols / 64` tiles, one CTA each) stores its slice of the row and arrives on a counter, then
//!
//! - `hop`: every CTA waits for the row and loads it (no norm: the chain's floor);
//! - `broadcast`: CTA 0 waits, norms and quantizes the row and stores it, then arrives on a second
//!   counter that every CTA waits for before loading the quantized row;
//! - `recompute`: every CTA waits, loads the row and its gain, and norms and quantizes it itself.
//!
//! Each CTA ends a round holding the quantized row and its scale in shared memory, which the next
//! GEMV's tiles read. The norm is `rms_norm_quant_row.cu`'s order on one warpgroup (its 16 warps'
//! chunk sums, each warp's chunks added in order, then their tree), so both placements' bytes are
//! the legacy kernel's: the gate. Timed against the legacy launch.

use std::ffi::c_void;
use std::time::Instant;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::shared::{DynamicSharedArray, SharedArray, cvta_generic_to_shared_u32};
use cuda_device::{
    cooperative_launch, cuda_module, kernel, launch_bounds, launch_contract, ptx_asm, thread, warp,
};

use scratchy_target_cuda_facts::machine::H100_SXM;
use scratchy_target_cuda_tiles::grid_sync::{GridCounter, Target, fence_proxy_async_global};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const SMS: u32 = H100_SXM.sms;
const BLOCK: u32 = 128;
const SMEM: u32 = 120 * 1024;
/// A B8 tile's output columns: the GEMV before the norm stores the row in these slices.
const TILE_COLS: u32 = 64;
/// `step::NORM_ROW_COLS`, and the legacy kernel's warps.
const CHUNK: u32 = 256;
const LEGACY_WARPS: u32 = 16;
/// Chunks a warp of the warpgroup holds: the widest row, 8,192 columns.
const SLOTS: usize = 8;
const ROUNDS: u32 = 2000;

const HOP: u32 = 0;
const BROADCAST: u32 = 1;
const RECOMPUTE: u32 = 2;

/// Shared offsets: the bf16 row, its gain, the e4m3 row, the chunk sums, the warps' maxima, the
/// scale.
const XS: u32 = 0;
const GS: u32 = 16384;
const QS: u32 = 32768;
const SS: u32 = 40960;
const AM: u32 = SS + 4 * 32;
const SC: u32 = AM + 16;

const _: () = assert!(BLOCK == 128 && SMEM == 122880 && 2 * SMEM > 228 * 1024);
const _: () = assert!(SLOTS as u32 * 4 * CHUNK == 8192 && SC % 16 == 0);

const E4M3_MAX: f32 = 448.0;
const MIN_SCALE: f32 = f32::from_bits(0x3692_4925);

#[cuda_module]
pub mod kernels {
    use super::*;
    use scratchy_target_cuda_tiles::convert::e4m3_from_f32;
    use scratchy_target_cuda_tiles::dtype::Bf16;
    use scratchy_target_cuda_tiles::util::Move;
    use scratchy_target_cuda_tiles::{fmath, sync, tma, unroll};

    /// `rsqrtf` under `--use_fast_math`.
    #[inline(always)]
    fn rsqrt(a: f32) -> f32 {
        let r: f32;
        unsafe {
            ptx_asm!("rsqrt.approx.ftz.f32 %0, %1;", out("=f") r, in("f") a, options(register_only))
        };
        r
    }

    #[inline(always)]
    unsafe fn sts_u8(at: u32, v: u32) {
        unsafe { ptx_asm!("st.shared.u8 [%0], %1;", in("r") at, in("r") v, clobber("memory")) };
    }

    /// `rms_norm_quant_row_ker<NORM, true>` of the row at `xs` (its gain at `gs`) on the CTA's
    /// four warps: the e4m3 row at `qs`, its scale at `SC`.
    #[inline(always)]
    unsafe fn norm(base: u32, cols: u32, (eps, rcp, offset): (f32, f32, f32)) {
        let (w, lane) = (thread::threadIdx_x() / 32, thread::threadIdx_x() % 32);
        let chunks = cols / CHUNK;
        let (xs, gs, qs, ss) = (base + XS, base + GS, base + QS, base + SS);
        let mut x = [[0f32; 8]; SLOTS];
        unsafe {
            // Each chunk's `warp::sum(x · x)`: a lane's 8 in order (nvcc's FMUL then FFMAs), then
            // the shuffle tree.
            unroll!(SLOTS, |j| {
                let c = w + 4 * j as u32;
                if c < chunks {
                    unroll!(8, |i| {
                        let at = xs + 2 * (c * CHUNK + i as u32 * 32 + lane);
                        x[j][i] = fmath::from_bf16(Bf16::lds(at).0);
                    });
                    let mut acc = fmath::mul(x[j][0], x[j][0]);
                    unroll!(7, |i| {
                        acc = fmath::fma(x[j][i + 1], x[j][i + 1], acc);
                    });
                    unroll!(5, |s| {
                        acc = fmath::add(acc, warp::shuffle_down_f32_sync(u32::MAX, acc, 16 >> s));
                    });
                    if lane == 0 {
                        f32::sts(ss + 4 * c, acc);
                    }
                }
            });
            thread::sync_threads();
            // The legacy warp `l`'s partial (its chunks `l` and `l + 16`, from 0), then the
            // 16 partials' tree (rv_fl<16>: no shuffle by 16), in every warp.
            let mut p = 0f32;
            if lane < LEGACY_WARPS {
                if lane < chunks {
                    p = fmath::add(0.0, f32::lds(ss + 4 * lane));
                }
                if lane + LEGACY_WARPS < chunks {
                    p = fmath::add(p, f32::lds(ss + 4 * (lane + LEGACY_WARPS)));
                }
            }
            unroll!(4, |s| {
                p = fmath::add(p, warp::shuffle_down_f32_sync(u32::MAX, p, 8 >> s));
            });
            let total = warp::shuffle_f32_sync(u32::MAX, p, 0);
            let inv = rsqrt(fmath::fma(total, rcp, eps));
            let mut amax = 0f32;
            unroll!(SLOTS, |j| {
                let c = w + 4 * j as u32;
                if c < chunks {
                    unroll!(8, |i| {
                        let at = gs + 2 * (c * CHUNK + i as u32 * 32 + lane);
                        let g = fmath::add(fmath::from_bf16(Bf16::lds(at).0), offset);
                        let y = fmath::round_bf16(fmath::mul(fmath::mul(x[j][i], inv), g));
                        x[j][i] = y;
                        amax = fmath::max(amax, fmath::abs(y));
                    });
                }
            });
            unroll!(5, |s| {
                amax = fmath::max(amax, warp::shuffle_xor_f32_sync(u32::MAX, amax, 16 >> s));
            });
            if lane == 0 {
                f32::sts(base + AM + 4 * w, amax);
            }
            thread::sync_threads();
            unroll!(4, |i| {
                amax = fmath::max(amax, f32::lds(base + AM + 4 * i as u32));
            });
            let scale = fmath::max(fmath::div_rn(amax, E4M3_MAX), MIN_SCALE);
            unroll!(SLOTS, |j| {
                let c = w + 4 * j as u32;
                if c < chunks {
                    unroll!(8, |i| {
                        let d = fmath::div_rn(x[j][i], scale);
                        let v = fmath::max(-E4M3_MAX, fmath::min(d, E4M3_MAX));
                        let at = qs + c * CHUNK + i as u32 * 32 + lane;
                        sts_u8(at, u32::from(e4m3_from_f32(v).0));
                    });
                }
            });
            if thread::threadIdx_x() == 0 {
                f32::sts(base + SC, scale);
            }
            thread::sync_threads();
        }
    }

    /// One placement's chain, `rounds` times. Counters: the row's, the broadcast's, the ack.
    #[kernel]
    #[cooperative_launch]
    #[launch_bounds(128, 1)]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 122880, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn place<const MODE: u32>(
        x_src: *const u16,
        gain: *const u16,
        xbuf: *mut u16,
        qbuf: *mut u8,
        sbuf: *mut f32,
        counters: *mut u32,
        out_q: *mut u8,
        out_s: *mut f32,
        cols: u32,
        eps: f32,
        rcp: f32,
        offset: f32,
        rounds: u32,
    ) {
        static mut BAR: SharedArray<u64, 1, 8> = SharedArray::UNINIT;
        let (me, tid) = (thread::blockIdx_x(), thread::threadIdx_x());
        let smem = DynamicSharedArray::<u8, 16>::get_raw();
        let (base, bar) = unsafe {
            (
                cvta_generic_to_shared_u32(smem),
                cvta_generic_to_shared_u32(&raw const BAR as *const u8),
            )
        };
        let tiles = cols / TILE_COLS;
        let (row, bcast, ack) = unsafe {
            (
                GridCounter::new(counters),
                GridCounter::new(counters.add(1)),
                GridCounter::new(counters.add(2)),
            )
        };
        let mut phase = 0u32;
        unsafe {
            if tid == 0 {
                sync::init_semaphore::<0, 1>(bar);
            }
            thread::sync_threads();
            for r in 0..rounds {
                let buf = (r % 2) as usize;
                let xb = xbuf.add(buf * cols as usize);
                let qb = qbuf.add(buf * cols as usize);
                let sb = sbuf.add(4 * buf);
                // The GEMV's tiles: each stores its slice once every reader of this buffer's last
                // round is done, then arrives.
                if me < tiles {
                    if tid == 0 && r >= 2 {
                        ack.wait(Target(0).after(SMS * (r - 1)));
                    }
                    thread::sync_threads();
                    if tid < TILE_COLS {
                        let at = (me * TILE_COLS + tid) as usize;
                        *xb.add(at) = *x_src.add(at);
                    }
                    thread::sync_threads();
                    if tid == 0 {
                        row.arrive::<1>();
                    }
                }
                let row_at = Target(0).after(tiles * (r + 1));
                let norms = MODE == RECOMPUTE || (MODE == BROADCAST && me == 0);
                if tid == 0 {
                    let bytes = if norms { 4 * cols } else { 2 * cols };
                    tma::expect_bytes(bar, bytes);
                    if norms {
                        tma::load_async_bytes(base + GS, gain, 2 * cols, bar);
                    }
                    row.wait(row_at);
                    fence_proxy_async_global();
                    tma::load_async_bytes(base + XS, xb as *const u16, 2 * cols, bar);
                }
                sync::wait(bar, phase % 2);
                phase += 1;
                if norms {
                    norm(base, cols, (eps, rcp, offset));
                }
                if MODE == BROADCAST {
                    if me == 0 && tid == 0 {
                        ptx_asm!("fence.proxy.async.shared::cta;", clobber("memory"));
                        tma::store_async_bytes(qb, base + QS, cols);
                        *sb = f32::lds(base + SC);
                        tma::store_async_wait::<0>();
                        bcast.arrive::<1>();
                    }
                    if me != 0 {
                        if tid == 0 {
                            tma::expect_bytes(bar, cols + 16);
                            bcast.wait(Target(0).after(r + 1));
                            fence_proxy_async_global();
                            tma::load_async_bytes(base + QS, qb as *const u8, cols, bar);
                            tma::load_async_bytes(base + SC, sb as *const f32, 16, bar);
                        }
                        sync::wait(bar, phase % 2);
                        phase += 1;
                    }
                }
                thread::sync_threads();
                if MODE != HOP && r + 1 == rounds {
                    let q = out_q.add((me * cols) as usize);
                    let mut c = tid;
                    while c < cols {
                        let v: u32;
                        ptx_asm!("ld.shared.u8 %0, [%1];", out("=r") v, in("r") base + QS + c);
                        *q.add(c as usize) = v as u8;
                        c += BLOCK;
                    }
                    if tid == 0 {
                        *out_s.add(me as usize) = f32::lds(base + SC);
                    }
                }
                if tid == 0 {
                    ack.arrive::<1>();
                }
            }
        }
    }
}

type TkNorm = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
    f32,
    f32,
    *mut c_void,
) -> i32;

/// A deterministic bf16 fill of `n` finite values in about ±`range`.
fn fill(n: usize, salt: u32, range: f32) -> Vec<u16> {
    (0..n as u32)
        .map(|i| {
            let h = i
                .wrapping_mul(2_654_435_761)
                .wrapping_add(salt.wrapping_mul(40_503))
                >> 8;
            let f = (h as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * range;
            (f.to_bits() >> 16) as u16
        })
        .collect()
}

fn bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Runs every case; returns how many differ from the legacy kernel.
pub fn run(
    ctx: &std::sync::Arc<CudaContext>,
    stream: &CudaStream,
    tier: &libloading::Library,
) -> Res<u32> {
    let m = unsafe { kernels::load(ctx) }?;
    let tk: TkNorm = unsafe { *tier.get(b"scratchy_cuda_rms_norm_quant_row")? };
    let raw = stream.cu_stream() as *mut c_void;
    let cfg = LaunchConfig1D::new(SMS, BLOCK, SMEM);
    let eps = f32::from_bits(897_988_541);
    let mut failed = 0;
    // The three models' one-row norms: the 27B's and the 35B's zero-centred gains, Gemma's stored.
    for (name, cols, offset) in [
        ("27b", 5120u32, 1.0f32),
        ("gemma", 2816, 0.0),
        ("35b", 2048, 1.0),
    ] {
        let rcp = 1.0f32 / cols as f32;
        let x = DeviceBuffer::from_host(stream, &bytes(&fill(cols as usize, cols, 6.0)))?;
        let g = DeviceBuffer::from_host(stream, &bytes(&fill(cols as usize, cols + 7, 1.0)))?;
        let y = DeviceBuffer::<u8>::zeroed(stream, 2 * cols as usize)?;
        let q_ref = DeviceBuffer::<u8>::zeroed(stream, cols as usize)?;
        let s_ref = DeviceBuffer::<u8>::zeroed(stream, 16)?;
        let legacy = || unsafe {
            tk(
                x.cu_deviceptr() as *const c_void,
                std::ptr::null(),
                g.cu_deviceptr() as *const c_void,
                y.cu_deviceptr() as *mut c_void,
                std::ptr::null_mut(),
                q_ref.cu_deviceptr() as *mut c_void,
                s_ref.cu_deviceptr() as *mut c_void,
                1,
                cols,
                0,
                eps,
                offset,
                raw,
            )
        };
        assert_eq!(legacy(), 0, "the legacy norm refused");
        stream.synchronize()?;
        let (want_q, want_s) = (q_ref.to_host_vec(stream)?, s_ref.to_host_vec(stream)?);
        let t = Instant::now();
        for _ in 0..ROUNDS {
            legacy();
        }
        stream.synchronize()?;
        let legacy_us = t.elapsed().as_secs_f64() * 1e6 / f64::from(ROUNDS);
        println!("TIME norm_place/{name}_{cols}/legacy_launch {legacy_us:.3} us");

        let xbuf = DeviceBuffer::<u8>::zeroed(stream, 4 * cols as usize)?;
        let qbuf = DeviceBuffer::<u8>::zeroed(stream, 2 * cols as usize)?;
        let sbuf = DeviceBuffer::<u8>::zeroed(stream, 32)?;
        let out_q = DeviceBuffer::<u8>::zeroed(stream, (SMS * cols) as usize)?;
        let out_s = DeviceBuffer::<u8>::zeroed(stream, 4 * SMS as usize)?;
        for (mode, label) in [
            (HOP, "hop"),
            (BROADCAST, "broadcast"),
            (RECOMPUTE, "recompute"),
        ] {
            for rounds in [1, ROUNDS] {
                let counters = DeviceBuffer::<u32>::zeroed(stream, 4)?;
                let args = (
                    x.cu_deviceptr() as *const u16,
                    g.cu_deviceptr() as *const u16,
                    xbuf.cu_deviceptr() as *mut u16,
                    qbuf.cu_deviceptr() as *mut u8,
                    sbuf.cu_deviceptr() as *mut f32,
                    counters.cu_deviceptr() as *mut u32,
                    out_q.cu_deviceptr() as *mut u8,
                    out_s.cu_deviceptr() as *mut f32,
                );
                stream.synchronize()?;
                let t = Instant::now();
                // SAFETY: every buffer is live and sized for SMS CTAs and `cols`.
                unsafe {
                    match mode {
                        HOP => {
                            let p = m.prepare_place::<HOP>(cfg)?;
                            m.place::<HOP>(
                                stream, &p, args.0, args.1, args.2, args.3, args.4, args.5, args.6,
                                args.7, cols, eps, rcp, offset, rounds,
                            )?
                        }
                        BROADCAST => {
                            let p = m.prepare_place::<BROADCAST>(cfg)?;
                            m.place::<BROADCAST>(
                                stream, &p, args.0, args.1, args.2, args.3, args.4, args.5, args.6,
                                args.7, cols, eps, rcp, offset, rounds,
                            )?
                        }
                        _ => {
                            let p = m.prepare_place::<RECOMPUTE>(cfg)?;
                            m.place::<RECOMPUTE>(
                                stream, &p, args.0, args.1, args.2, args.3, args.4, args.5, args.6,
                                args.7, cols, eps, rcp, offset, rounds,
                            )?
                        }
                    }
                }
                stream.synchronize()?;
                let us = t.elapsed().as_secs_f64() * 1e6 / f64::from(rounds);
                if rounds == ROUNDS {
                    println!("TIME norm_place/{name}_{cols}/{label} {us:.3} us a round");
                }
                if mode == HOP || rounds != 1 {
                    continue;
                }
                let (q, s) = (out_q.to_host_vec(stream)?, out_s.to_host_vec(stream)?);
                let mut differ = 0;
                for sm in 0..SMS as usize {
                    let qs = &q[sm * cols as usize..(sm + 1) * cols as usize];
                    differ += qs.iter().zip(&want_q).filter(|(a, b)| a != b).count();
                    differ += usize::from(s[4 * sm..4 * sm + 4] != want_s[..4]);
                }
                let case = format!("norm_place/{name}_{cols}/{label}");
                if differ == 0 {
                    println!("FIXTURE {case} IDENTICAL ({SMS} rows of {cols} bytes and a scale)");
                } else {
                    println!("FIXTURE {case} DIFFER {differ} bytes or scales");
                    failed += 1;
                }
            }
        }
    }
    Ok(failed)
}
