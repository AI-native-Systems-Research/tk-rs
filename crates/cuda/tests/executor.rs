// SPDX-License-Identifier: Apache-2.0
//! The megakernel's executor on the H100 (#67, #62 §6): B8 programs the compiler's passes build
//! (`sm_assign::program`: the partition, the colouring, the sync insertion and the deadlock check)
//! played by the executor over all 132 SMs, against today's B8 launch (`kernels::gemv_fp8_b8`) on
//! the same inputs, bit for bit (A4: same tiles, same reduction order).
//!
//! - One-step programs: dense, the residual epilogue, the K tail, groups of two and three members,
//!   fewer tiles than SMs and more than two a lane.
//! - A two-step program whose second step reads the first's output through a grid counter
//!   (B8 → B8 over the 27B's down shape, its input a bf16 row the test re-quantizes in between
//!   with the legacy quantize, so the chain's bits are the legacy chain's).
//! - Repeated launches of one uploaded segment: its counters are never reset, each launch's
//!   targets ride on the epochs, and every launch's bits are the first's.
//! - The template ABI's near-miss (E5): the executor whose B8 skips its internal ring release on a
//!   data predicate reports the hang that skip causes, on the SMs it hits only, and the correct
//!   executor plays the same data to the legacy bits.
//! - Every B8 shape the FP8 decode tapes play, timed by CUDA events against its legacy launch with
//!   L2 flushed before each (#68's per-step time).
//! - The MLP (#69): gate/up → act quantization → down, one megakernel program over synthetic rows
//!   at m = 8, 16, 32 and 64 (B8's 32-row box to 32, the wide 64-row box past it), its counters
//!   and deadlock check the compiler's, against the legacy chain's launches on the same rows
//!   (B8 at `pairs = m` into f32, `act_quant_fp8`, B8 for the down) bit for bit; each layer timed
//!   against its bytes floor (weights plus activations over 3.35 TB/s) and the legacy chain.
//!
//! - The bf16 GEMVs (#83 3.3): every bf16 decode GEMV shape of the FP8 tapes (the three
//!   lm_heads, the 35B's GDN groups, its residual out-projection and, since 3.4, its one-column
//!   shared-expert gate) and a near-miss of both
//!   tails, at m = 1, 8, 16, 32 and 64, against an f64 reference beside the legacy launches
//!   (`gemv_bf16_abt` and its split, residual and group forms, one launch a row): a named change
//!   of reduction order (WGMMA's f32 over 16-element K chunks for the legacy kernel's per-lane
//!   sums over 256-element chunks and a shuffle tree), held to the legacy error, not its bits;
//!   each timed in three cache modes; and the template ABI's near-miss over a bf16 weight.
//! - The fp8 GEMV groups at any `n` (#83 3.4): the 27B's GDN a + b ({48, 48} × 5,120, masked
//!   tiles) and a near-miss of both tails ({40, 100} × 576), at m = 1, 8, 16, 32 and 64, off the
//!   quantized rows the norm writes, against an f64 reference of the dequantized e4m3 inputs
//!   beside the legacy `gemv_group_fp8_abt` (one launch a row, its prologue quantizing the same
//!   bytes): a named change of reduction order and accumulator, held to S3's f64 bound as every
//!   fp8 tensor-core GEMV since FP8 S8 T1, the legacy error printed beside it; each timed in three
//!   cache modes.
//! - The GDN decode (#83 3.4): the 27B's and the 35B's geometry at m = 1, 8, 16, 32 and 64 and a
//!   bucket of eight with three live sequences, against the legacy `gdn_decode` launched once a
//!   sequence on the same bytes, bit for bit (same tiles' values, same reduction orders): the
//!   output, every conv ring and every state; each timed in three cache modes; and the template
//!   ABI's near-miss over a GDN tile.
//!
//! Built only under `nvcc` (`required-features`). No GPU fails rather than skips.

pub mod common {
    pub mod fp8;
    pub mod numerics;
    pub mod watchdog;
}

use std::time::Instant;

use common::fp8::{e4m3_value, quantize_rows};
use common::numerics::{bf16_in, bf16_inputs, f32_inputs};
use scratchy_target_cuda::kernel_consts::NO_SLOT;
use scratchy_target_cuda::kernels::{self, B8Store};
use scratchy_target_cuda::program::{MegaSegment, PROGRAM_SMS};
use scratchy_target_cuda::runtime::{CudaDevice, DeviceBuffer, DeviceSegment, Entry, Operands};
use scratchy_target_cuda::step::{
    CudaStep, GateUpActBf16, GateUpKernel, GateUpTcFp8, GatedDeltaNetBf16, GatedOp, GemmBf16,
    GemmGroupBf16, GemvGroupBf16, GemvSplit, GroupMember, QuantRowsFp8, fp8_weight,
    gemv_scratch_bytes,
};
use scratchy_target_cuda::tape::{ArenaOffset, WeightIx};
use scratchy_target_cuda_compiler::canonical::fold_act_quants;
use scratchy_target_cuda_compiler::sm_assign::{program, sm_run, static_program};

fn h100() -> CudaDevice {
    common::watchdog::arm();
    CudaDevice::open()
        .unwrap_or_else(|e| panic!("the `nvcc` feature's tests need an sm_90 GPU (H100): {e}"))
}

/// A splitmix64 stream, fixed by `seed`.
fn stream(seed: u64) -> impl FnMut() -> u64 {
    let mut state = seed;
    move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// An arena slot, by number: 2 MiB apart, wider than any operand here.
const SLOT: u64 = 1 << 21;
const SLOTS: u64 = 16;

/// One weight's device bytes: `[n, k]` e4m3 then `[n]` f32 scales (`step::fp8_weight`). A
/// scale of 0 at row `zero_row` (a tile's first) when given: the near-miss's predicate.
fn weight(n: u32, k: u32, seed: u64, zero_rows: &[u32]) -> Vec<u8> {
    let at = fp8_weight(n, k).unwrap();
    let mut next = stream(seed);
    let mut w: Vec<u8> = (0..n as usize * k as usize)
        .map(|_| {
            let z = next();
            let b = (z % 0x7F) as u8;
            if z & (1 << 40) != 0 { b | 0x80 } else { b }
        })
        .collect();
    w.resize(at.scale as usize, 0);
    for r in 0..n {
        let s = if zero_rows.contains(&r) {
            0.0f32
        } else {
            (1.0 + (next() % 1024) as f32 / 512.0) / 1024.0
        };
        w.extend(s.to_le_bytes());
    }
    w
}

/// The quant scratch's bytes for a `k`-wide bf16 row: `quant_rows_fp8`'s, from the host
/// quantizer (bit-identical to the kernel, `tests/quant_rows_fp8.rs`).
fn quant_bytes(row: &[u16], k: u32) -> Vec<u8> {
    let (q, s) = quantize_rows(row, 1, k as usize);
    let at = QuantRowsFp8 {
        x: ArenaOffset(0),
        q: ArenaOffset(0),
        rows: 1,
        cols: k,
    }
    .scale_at()
    .unwrap() as usize;
    let mut b = q;
    b.resize(at, 0);
    b.extend(s[0].to_le_bytes());
    b
}

/// A test's world: the arena and the weights, uploaded.
struct World {
    arena: DeviceBuffer,
    weights: Vec<DeviceBuffer>,
}

impl World {
    fn operands(&self) -> Operands<'_> {
        Operands {
            arena: self.arena.ptr(),
            weights: &self.weights,
            gdn: &[],
        }
    }

    /// Bytes `at .. at + len` of the arena.
    fn read(&self, at: u64, len: usize) -> Vec<u8> {
        let all: Vec<u8> = (self.arena.download().unwrap().iter())
            .flat_map(|h| h.to_le_bytes())
            .collect();
        all[at as usize..at as usize + len].to_vec()
    }
}

/// A world with `weights` and an arena of `SLOTS` slots, poisoned (0xA5), the activation row's
/// quant scratch at slot 0 and a residual row at slot 1 (bf16, `n_max` wide).
fn world(device: &CudaDevice, weights: &[Vec<u8>], k: u32, seed: u64) -> World {
    let mut arena = vec![0xA5u8; (SLOTS * SLOT) as usize];
    let row = bf16_inputs(k as usize, seed);
    let q = quant_bytes(&row, k);
    arena[..q.len()].copy_from_slice(&q);
    let residual = bf16_inputs(32_768, seed ^ 0xFF);
    for (i, r) in residual.iter().enumerate() {
        arena[SLOT as usize + 2 * i..][..2].copy_from_slice(&r.to_le_bytes());
    }
    World {
        arena: DeviceBuffer::upload_bytes(device, &arena).unwrap(),
        weights: (weights.iter())
            .map(|w| DeviceBuffer::upload_bytes(device, w).unwrap())
            .collect(),
    }
}

/// The legacy B8 launch of `step` into the world (`worker.rs`'s `GemvTcFp8`/`GemvGroupTcFp8`
/// arms), synchronized.
fn legacy(device: &CudaDevice, w: &World, step: &CudaStep) {
    let _bound = device.bind().unwrap();
    legacy_async(w, step);
    sync(device);
}

/// [`legacy`]'s launch on the legacy default stream, not waited for. The caller's context is
/// current.
fn legacy_async(w: &World, step: &CudaStep) {
    let slot = |a: ArenaOffset| w.arena.ptr().wrapping_byte_add(a.0 as usize);
    let weight = |b: WeightIx, n: u32, k: u32| {
        let p = w.weights[b.0 as usize].ptr();
        let at = fp8_weight(n, k).unwrap().scale as usize;
        (p.cast_const(), p.wrapping_byte_add(at).cast_const())
    };
    let rows = |a: ArenaOffset, k: u32| {
        let at = QuantRowsFp8 {
            x: a,
            q: a,
            rows: 1,
            cols: k,
        }
        .scale_at()
        .unwrap();
        (
            slot(a).cast_const(),
            slot(ArenaOffset(a.0 + at)).cast_const(),
        )
    };
    let r = match *step {
        CudaStep::GemvTcFp8(g) => {
            let (q, s) = rows(g.a, g.k);
            let res = g.residual.map(|r| [slot(r).cast_const()]);
            unsafe {
                kernels::gemv_fp8_b8(
                    (q, s, 1),
                    &[(weight(g.b, g.n, g.k), slot(g.c), g.n)],
                    g.k,
                    (1, 1, None),
                    B8Store::Bf16 {
                        residual: res.as_ref().map(|r| &r[..]),
                    },
                    std::ptr::null_mut(),
                )
            }
        }
        CudaStep::GemvGroupTcFp8(g) => {
            let (q, s) = rows(g.a, g.k);
            let members: Vec<_> = (g.members().iter().flatten())
                .map(|m| (weight(m.b, m.n, g.k), slot(m.c), m.n))
                .collect();
            unsafe {
                kernels::gemv_fp8_b8(
                    (q, s, 1),
                    &members,
                    g.k,
                    (1, 1, None),
                    B8Store::Bf16 { residual: None },
                    std::ptr::null_mut(),
                )
            }
        }
        _ => unreachable!("a B8 step"),
    };
    r.expect("the legacy B8 launch");
}

fn sync(device: &CudaDevice) {
    let _ = DeviceBuffer::upload_bytes(device, &[0u8; 16]).unwrap();
}

/// `steps`' one megakernel segment, as `#[forward]` emits it.
fn segment(steps: &[CudaStep]) -> &'static MegaSegment {
    let levels: Vec<u32> = (0..steps.len() as u32).collect();
    let built = program(steps, &levels).expect("the compiler builds the program");
    match static_program(&built) {
        [m] => m,
        s => panic!("one megakernel segment, got {}", s.len()),
    }
}

/// One launch of `entry` over `seg` on the legacy default stream, synchronized.
fn play(device: &CudaDevice, seg: &DeviceSegment, entry: Entry) {
    let bound = device.bind().unwrap();
    unsafe {
        device
            .executor()
            .launch(&bound, entry, seg, std::ptr::null_mut())
            .expect("the executor's cooperative launch")
    };
    sync(device);
}

fn gemv(a: u64, b: u32, c: u64, n: u32, k: u32, residual: Option<u64>) -> CudaStep {
    CudaStep::GemvTcFp8(GemmBf16 {
        a: ArenaOffset(a * SLOT),
        b: WeightIx(b),
        c: ArenaOffset(c * SLOT),
        m: 1,
        n,
        k,
        residual: residual.map(|r| ArenaOffset(r * SLOT)),
    })
}

fn group(k: u32, ns: &[u32]) -> CudaStep {
    let m = |i: usize| GroupMember {
        b: WeightIx(i as u32),
        c: ArenaOffset((2 + i as u64) * SLOT),
        n: ns[i],
    };
    CudaStep::GemvGroupTcFp8(GemmGroupBf16 {
        a: ArenaOffset(0),
        m: 1,
        k,
        first: m(0),
        second: m(1),
        third: (ns.len() > 2).then(|| m(2)),
    })
}

/// Each output of `step`: `(arena byte, bytes)`.
fn outputs(step: &CudaStep) -> Vec<(u64, usize)> {
    match *step {
        CudaStep::GemvTcFp8(g) => vec![(g.c.0, 2 * g.n as usize)],
        CudaStep::GemvGroupTcFp8(g) => (g.members().iter().flatten())
            .map(|m| (m.c.0, 2 * m.n as usize))
            .collect(),
        _ => unreachable!(),
    }
}

/// One-step case: the executor's bits against the legacy launch's, on a fresh world each.
fn one_step(device: &CudaDevice, name: &str, step: CudaStep, ns: &[u32], k: u32) -> bool {
    let weights: Vec<Vec<u8>> = (ns.iter().enumerate())
        .map(|(i, &n)| weight(n, k, 0x5EED ^ i as u64, &[]))
        .collect();
    let seg = segment(&[step]);
    let theirs = world(device, &weights, k, 7);
    legacy(device, &theirs, &step);
    let ours = world(device, &weights, k, 7);
    let dev = DeviceSegment::upload(device, seg, &[step], ours.operands()).expect("upload");
    play(device, &dev, Entry::Executor);
    let mut diff = 0;
    for (at, len) in outputs(&step) {
        let (a, b) = (ours.read(at, len), theirs.read(at, len));
        diff += a.iter().zip(&b).filter(|(x, y)| x != y).count();
        assert!(
            b.iter().any(|&x| x != 0xA5),
            "{name}: the legacy launch wrote its output"
        );
    }
    println!(
        "EXEC {name} {} {diff} bytes differ",
        if diff == 0 { "IDENTICAL" } else { "DIFFERS" }
    );
    diff == 0
}

#[test]
fn the_executor_plays_one_step_programs_to_the_legacy_b8s_bits() {
    let device = h100();
    let cases: &[(&str, CudaStep, &[u32], u32)] = &[
        // 80 tiles: fewer than SMs.
        ("dense-5120", gemv(0, 0, 2, 5120, 5120, None), &[5120], 5120),
        // The 27B's down: 80 tiles of 68 stages, its residual.
        (
            "residual-down",
            gemv(0, 0, 2, 5120, 17_408, Some(1)),
            &[5120],
            17_408,
        ),
        // Gemma's K tail (k % 128 = 64).
        ("tail-2112", gemv(0, 0, 2, 2816, 2112, None), &[2816], 2112),
        ("tail-704", gemv(0, 0, 2, 2816, 704, None), &[2816], 704),
        // 544 tiles: more than two a lane on most SMs.
        (
            "gate-up-pair",
            group(5120, &[17_408, 17_408]),
            &[17_408, 17_408],
            5120,
        ),
        (
            "qkv-three",
            group(5120, &[6144, 1024, 1024]),
            &[6144, 1024, 1024],
            5120,
        ),
    ];
    let mut failed = 0;
    for &(name, step, ns, k) in cases {
        if !one_step(&device, name, step, ns, k) {
            failed += 1;
        }
    }
    assert_eq!(failed, 0, "every case bit-identical to the legacy B8");
}

#[test]
fn a_two_step_program_waits_for_its_producer_through_a_grid_counter() {
    // Step 0 writes slot 2 from the row at slot 0; step 1 reads slot 2 as its residual (a B8
    // program has no quantize, so a step's input row cannot be another's output): the
    // read-after-write edge `sm_assign` turns into a grid counter step 1 waits on.
    let device = h100();
    let (k, n) = (5120, 5120);
    let first = gemv(0, 0, 2, n, k, None);
    let second = gemv(0, 1, 3, n, k, Some(2));
    let steps = [first, second];
    let seg = segment(&steps);
    assert_eq!(seg.steps.len(), 2);
    assert_eq!(seg.steps[1].waits, &[0], "step 1 waits on step 0's counter");
    let weights = [weight(n, k, 1, &[]), weight(n, k, 2, &[])];
    let theirs = world(&device, &weights, k, 11);
    legacy(&device, &theirs, &first);
    legacy(&device, &theirs, &second);
    let ours = world(&device, &weights, k, 11);
    let dev = DeviceSegment::upload(&device, seg, &steps, ours.operands()).expect("upload");
    play(&device, &dev, Entry::Executor);
    let bytes = 2 * n as usize;
    let first_out = ours.read(2 * SLOT, bytes);
    let out = ours.read(3 * SLOT, bytes);
    assert_eq!(first_out, theirs.read(2 * SLOT, bytes), "step 0's bits");
    assert_eq!(out, theirs.read(3 * SLOT, bytes), "step 1 read step 0's");
    // Every later launch rides on the epochs: the counters keep their sums, the bits stay.
    let t = Instant::now();
    for launch in 0..50 {
        play(&device, &dev, Entry::Executor);
        assert_eq!(
            ours.read(3 * SLOT, bytes),
            out,
            "launch {launch}'s bits are the first's"
        );
    }
    println!(
        "EXEC two-step 51 launches IDENTICAL ({:.1} ms for 50 with readback)",
        t.elapsed().as_secs_f64() * 1e3
    );
}

#[test]
fn the_template_near_miss_skipping_an_internal_arrive_is_caught() {
    // 4096 rows over k 17,408 (64 tiles, 68 stages each: 17 ring wraps): tile 5's first weight
    // scale is 0, so the near-miss's consumer skips that tile's ring releases and its producer's
    // refill waits on a phase that never completes.
    let device = h100();
    let (k, n) = (17_408, 4096);
    let zero = [5 * 64];
    let step = gemv(0, 0, 2, n, k, None);
    let seg = segment(&[step]);
    let weights = [weight(n, k, 3, &zero)];
    let theirs = world(&device, &weights, k, 13);
    legacy(&device, &theirs, &step);
    let ours = world(&device, &weights, k, 13);
    let dev = DeviceSegment::upload(&device, seg, &[step], ours.operands()).expect("upload");
    play(&device, &dev, Entry::NearMiss);
    let stalls = dev.stalls().unwrap();
    let hit: Vec<usize> = (stalls.iter().enumerate())
        .filter(|(_, s)| **s != 0)
        .map(|(sm, _)| sm)
        .collect();
    // Tile 5's SM (64 tiles over 132 SMs, one each, on lane 0): stage 4's.
    let sm = (0..PROGRAM_SMS as u32)
        .find(|&sm| sm_run(64, sm) == (5, 1))
        .expect("tile 5 runs alone on one SM") as usize;
    println!("EXEC near-miss stalled SMs {hit:?}");
    assert_eq!(
        hit,
        vec![sm],
        "the skip hangs its own SM's ring, and only it"
    );
    // The correct executor plays the same data, the zero scale included, to the legacy bits.
    let fresh = world(&device, &weights, k, 13);
    let dev = DeviceSegment::upload(&device, seg, &[step], fresh.operands()).expect("upload");
    play(&device, &dev, Entry::Executor);
    assert_eq!(
        fresh.read(2 * SLOT, 2 * n as usize),
        theirs.read(2 * SLOT, 2 * n as usize),
        "the executor publishes every release whatever the data"
    );
    println!("EXEC near-miss OBSERVED, executor IDENTICAL");
}

unsafe extern "C" {
    fn cudaEventCreate(event: *mut CudaEvent) -> i32;
    fn cudaEventRecord(event: CudaEvent, stream: *mut std::ffi::c_void) -> i32;
    fn cudaEventSynchronize(event: CudaEvent) -> i32;
    fn cudaEventElapsedTime(ms: *mut f32, start: CudaEvent, end: CudaEvent) -> i32;
    fn cudaEventDestroy(event: CudaEvent) -> i32;
    fn cudaMalloc(ptr: *mut *mut std::ffi::c_void, bytes: usize) -> i32;
    fn cudaMemsetAsync(
        ptr: *mut std::ffi::c_void,
        value: i32,
        bytes: usize,
        stream: *mut std::ffi::c_void,
    ) -> i32;
}

type CudaEvent = *mut std::ffi::c_void;

/// The median µs of 20 launches of `launch` after 3 warm-ups, each between two CUDA events on the
/// legacy default stream, `before` run (untimed, on the same stream) before each.
fn timed(mut before: impl FnMut(), mut launch: impl FnMut()) -> f64 {
    let (mut start, mut end): (CudaEvent, CudaEvent) = (std::ptr::null_mut(), std::ptr::null_mut());
    // SAFETY: plain runtime calls on the default stream with out-pointers to locals; each event is
    // destroyed below.
    unsafe {
        assert_eq!(cudaEventCreate(&mut start), 0, "cudaEventCreate");
        assert_eq!(cudaEventCreate(&mut end), 0, "cudaEventCreate");
    }
    let mut times = Vec::new();
    for i in 0..23 {
        let mut ms = 0.0f32;
        before();
        // SAFETY: as above.
        unsafe {
            assert_eq!(cudaEventRecord(start, std::ptr::null_mut()), 0, "record");
            launch();
            assert_eq!(cudaEventRecord(end, std::ptr::null_mut()), 0, "record");
            assert_eq!(cudaEventSynchronize(end), 0, "synchronize");
            assert_eq!(cudaEventElapsedTime(&mut ms, start, end), 0, "elapsed");
        }
        if i >= 3 {
            times.push(f64::from(ms) * 1e3);
        }
    }
    // SAFETY: both events were created above and are no longer used.
    unsafe {
        cudaEventDestroy(start);
        cudaEventDestroy(end);
    }
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// Every B8 step the three FP8 models' decode tapes play (`tape_dump`'s `m1.jsonl`, by shape),
/// each as the executor's one-step program against its legacy launch, timed by CUDA events with
/// L2 flushed of the weight before each (a 120 MiB B8 over other bytes), so both read the
/// weight from HBM as the decode does. Each executor launch is one cooperative launch of 132
/// CTAs; the legacy one a grid of the step's tiles. Recorded per step here; the PR gates on it.
#[test]
fn every_decode_b8_step_is_timed_against_its_legacy_launch() {
    let device = h100();
    let flush_n = 24_576u32;
    let flush_k = 5120u32;
    let flush_w = [weight(flush_n, flush_k, 99, &[])];
    let flush = world(&device, &flush_w, flush_k, 98);
    let flush_step = gemv(0, 0, 2, flush_n, flush_k, None);
    let shapes: &[(&str, u32, u32, bool)] = &[
        ("27b o/out (residual)", 5120, 6144, true),
        ("27b down (residual)", 5120, 17_408, true),
        ("35b shared down", 2048, 512, false),
        ("35b o/out (residual)", 2048, 4096, true),
        ("gemma 2112", 2816, 2112, false),
        ("gemma 4096", 2816, 4096, false),
        ("gemma 8192", 2816, 8192, false),
    ];
    let mut worst = 0f64;
    for &(name, n, k, residual) in shapes {
        let step = gemv(0, 0, 2, n, k, residual.then_some(1));
        let w = world(&device, &[weight(n, k, 21, &[])], k, 23);
        let seg = segment(&[step]);
        let dev = DeviceSegment::upload(&device, seg, &[step], w.operands()).expect("upload");
        let bound = device.bind().unwrap();
        let ours = timed(
            || legacy_async(&flush, &flush_step),
            || unsafe {
                device
                    .executor()
                    .launch(&bound, Entry::Executor, &dev, std::ptr::null_mut())
                    .expect("the executor's launch")
            },
        );
        let theirs = timed(
            || legacy_async(&flush, &flush_step),
            || legacy_async(&w, &step),
        );
        worst = worst.max(ours / theirs);
        println!(
            "EXEC_TIME {name} n={n} k={k} executor_us {ours:.2} legacy_us {theirs:.2} ratio {:.3}",
            ours / theirs
        );
    }
    println!("EXEC_TIME worst ratio {worst:.3}");
}

/// The quant scratch's bytes for `rows` `k`-wide bf16 rows: `quant_rows_fp8`'s, from the host
/// quantizer, the e4m3 rows then their scales at `scale_at`.
fn quant_rows_bytes(x: &[u16], rows: u32, k: u32) -> Vec<u8> {
    let (q, s) = quantize_rows(x, rows as usize, k as usize);
    let at = QuantRowsFp8 {
        x: ArenaOffset(0),
        q: ArenaOffset(0),
        rows,
        cols: k,
    }
    .scale_at()
    .unwrap() as usize;
    let mut b = q;
    b.resize(at, 0);
    for v in s {
        b.extend(v.to_le_bytes());
    }
    b
}

/// The MLP's slots (`MLP_SLOT` apart, wider than any operand at m = 64): the quantized input rows,
/// the act (bf16), the act's quantization, the residual, the down's output; the legacy chain's
/// f32 gate and up rows, two slots each.
const MLP_SLOT: u64 = 8 << 20;
const MLP_IN: u64 = 0;
const MLP_ACT: u64 = 1;
const MLP_Q_ACT: u64 = 2;
const MLP_RESIDUAL: u64 = 3;
const MLP_OUT: u64 = 4;
const MLP_GATE_F32: u64 = 5;
const MLP_UP_F32: u64 = 7;
const MLP_SLOTS: u64 = 9;

/// One MLP layer: `hidden` columns in and out, `inter` between, its act.
#[derive(Clone, Copy)]
struct Mlp {
    name: &'static str,
    hidden: u32,
    inter: u32,
    act: GatedOp,
    residual: bool,
}

impl Mlp {
    /// The three steps the decode lowering emits for the layer at `m` rows (`canonical`'s
    /// `gemv_tc` and `quantize_fp8_inputs`): the gate/up pair, its act's quantization, the down.
    fn steps(&self, m: u32) -> [CudaStep; 3] {
        let at = |s: u64| ArenaOffset(s * MLP_SLOT);
        let proj = |b: u32, n: u32| GemmBf16 {
            a: at(MLP_IN),
            b: WeightIx(b),
            c: at(MLP_ACT),
            m,
            n,
            k: self.hidden,
            residual: None,
        };
        let gate_up = GateUpTcFp8 {
            fold: GateUpActBf16 {
                gate: proj(0, self.inter),
                up: proj(1, self.inter),
                out: at(MLP_ACT),
                kernel: GateUpKernel::GemvFp8(GemvSplit { splits: 1 }),
                act: self.act,
            },
        };
        let quant = gate_up.act_quant(at(MLP_Q_ACT));
        let down = GemmBf16 {
            a: at(MLP_Q_ACT),
            b: WeightIx(2),
            c: at(MLP_OUT),
            m,
            n: self.hidden,
            k: self.inter,
            residual: self.residual.then(|| at(MLP_RESIDUAL)),
        };
        [
            CudaStep::GateUpTcFp8(gate_up),
            CudaStep::ActQuantFp8(quant),
            CudaStep::GemvTcFp8(down),
        ]
    }

    /// The steps the program plays at `m` rows: [`Self::steps`] under the lowering's fold, which
    /// at one row folds the quantization into the down (`fold_act_quants`).
    fn program(&self, m: u32) -> Vec<CudaStep> {
        let steps = self.steps(m);
        fold_act_quants(steps.to_vec(), vec![0, 1, 2]).0
    }

    fn weights(&self) -> [Vec<u8>; 3] {
        [
            weight(self.inter, self.hidden, 0x6A7E, &[]),
            weight(self.inter, self.hidden, 0x0F, &[]),
            weight(self.hidden, self.inter, 0xD0, &[]),
        ]
    }

    /// The layer's bytes floor at `m` rows: its three weights (e4m3 and their scales) once, the
    /// input's quantized rows read, the act written and read back as bf16, its quantization
    /// written and read back, the residual read and the output written; over 3.35 TB/s, in µs.
    fn floor_us(&self, m: u32) -> f64 {
        let (h, i, m) = (u64::from(self.hidden), u64::from(self.inter), u64::from(m));
        let w = 2 * (fp8_weight(self.inter, self.hidden).unwrap().scale + 4 * i)
            + fp8_weight(self.hidden, self.inter).unwrap().scale
            + 4 * h;
        let residual = if self.residual { m * h * 2 } else { 0 };
        let acts = m * (h + 4) + 2 * (m * i * 2) + 2 * (m * (i + 4)) + residual + m * h * 2;
        (w + acts) as f64 / 3.35e12 * 1e6
    }
}

/// The MLP's world: the arena (`MLP_SLOTS` slots, poisoned 0xA5) with `m` quantized input rows and
/// a bf16 residual, and the layer's three weights.
fn mlp_world(device: &CudaDevice, mlp: &Mlp, weights: &[Vec<u8>], m: u32, seed: u64) -> World {
    let mut arena = vec![0xA5u8; (MLP_SLOTS * MLP_SLOT) as usize];
    let x = bf16_inputs((m * mlp.hidden) as usize, seed);
    let q = quant_rows_bytes(&x, m, mlp.hidden);
    arena[..q.len()].copy_from_slice(&q);
    let residual = bf16_inputs((m * mlp.hidden) as usize, seed ^ 0xFF);
    let r = (MLP_RESIDUAL * MLP_SLOT) as usize;
    for (i, v) in residual.iter().enumerate() {
        arena[r + 2 * i..][..2].copy_from_slice(&v.to_le_bytes());
    }
    World {
        arena: DeviceBuffer::upload_bytes(device, &arena).unwrap(),
        weights: (weights.iter())
            .map(|w| DeviceBuffer::upload_bytes(device, w).unwrap())
            .collect(),
    }
}

/// The legacy chain of `steps` (the worker's launches before the port): B8 at `pairs = m` into
/// the f32 gate and up rows, `act_quant_fp8` of them into the act and its quantization, B8 at
/// `pairs = m` for the down. On the legacy default stream, not waited for.
fn mlp_legacy_async(w: &World, steps: &[CudaStep; 3]) {
    mlp_legacy_part_async(w, steps, 0..3);
}

/// The launches of `parts` of [`mlp_legacy_async`]'s chain: 0 the gate/up, 1 the act + quantize,
/// 2 the down.
fn mlp_legacy_part_async(w: &World, steps: &[CudaStep; 3], parts: std::ops::Range<usize>) {
    let slot = |s: u64| w.arena.ptr().wrapping_byte_add((s * MLP_SLOT) as usize);
    let off = |a: ArenaOffset| w.arena.ptr().wrapping_byte_add(a.0 as usize);
    let weight = |b: WeightIx, n: u32, k: u32| {
        let p = w.weights[b.0 as usize].ptr();
        let at = fp8_weight(n, k).unwrap().scale as usize;
        (p.cast_const(), p.wrapping_byte_add(at).cast_const())
    };
    let rows = |a: ArenaOffset, m: u32, k: u32| {
        let at = QuantRowsFp8 {
            x: a,
            q: a,
            rows: m,
            cols: k,
        }
        .scale_at()
        .unwrap();
        (off(a).cast_const(), off(ArenaOffset(a.0 + at)).cast_const())
    };
    let [
        CudaStep::GateUpTcFp8(t),
        CudaStep::ActQuantFp8(q),
        CudaStep::GemvTcFp8(d),
    ] = *steps
    else {
        unreachable!("an MLP's steps")
    };
    let (g, u) = (t.fold.gate, t.fold.up);
    let (gate, up) = (slot(MLP_GATE_F32), slot(MLP_UP_F32));
    let (x, xs) = rows(g.a, g.m, g.k);
    let (qa, sa) = rows(q.q, q.rows, q.cols);
    let (dx, ds) = rows(d.a, d.m, d.k);
    let res = d.residual.map(|r| [off(r).cast_const()]);
    // SAFETY: every pointer is the arena's or a weight's, each slot wider than its operand at
    // m = 64; the launches are the worker's legacy arms on the default stream.
    unsafe {
        if parts.contains(&0) {
            kernels::gemv_fp8_b8(
                (x, xs, g.m),
                &[
                    (weight(g.b, g.n, g.k), gate, g.n),
                    (weight(u.b, u.n, u.k), up, u.n),
                ],
                g.k,
                (g.m, 1, None),
                B8Store::F32,
                std::ptr::null_mut(),
            )
            .expect("the legacy gate/up");
        }
        if parts.contains(&1) {
            kernels::act_quant_fp8(
                (gate.cast_const(), up.cast_const()),
                (qa.cast_mut(), sa.cast_mut(), off(t.fold.out)),
                (q.rows, q.cols),
                t.fold.act.code(),
                std::ptr::null_mut(),
            )
            .expect("the legacy act + quantize");
        }
        if parts.contains(&2) {
            kernels::gemv_fp8_b8(
                (dx, ds, d.m),
                &[(weight(d.b, d.n, d.k), off(d.c), d.n)],
                d.k,
                (d.m, 1, None),
                B8Store::Bf16 {
                    residual: res.as_ref().map(|r| &r[..]),
                },
                std::ptr::null_mut(),
            )
            .expect("the legacy down");
        }
    }
}

/// The MLPs of the FP8 decode tapes: the 27B's SwiGLU (its down's residual), the 35B's shared
/// expert, Gemma's GeGLU.
const MLPS: [Mlp; 3] = [
    Mlp {
        name: "27b",
        hidden: 5120,
        inter: 17_408,
        act: GatedOp::Silu,
        residual: true,
    },
    Mlp {
        name: "35b-shared",
        hidden: 2048,
        inter: 512,
        act: GatedOp::Silu,
        residual: false,
    },
    Mlp {
        name: "gemma",
        hidden: 2816,
        inter: 2112,
        act: GatedOp::Gelu,
        residual: false,
    },
];

/// The bucket sizes #69 measures.
const MLP_MS: [u32; 4] = [8, 16, 32, 64];

#[test]
fn the_mlp_program_plays_the_legacy_chains_bits_at_every_m() {
    let device = h100();
    let mut failed = 0;
    for mlp in &MLPS {
        let weights = mlp.weights();
        for m in [1].into_iter().chain(MLP_MS) {
            let steps = mlp.steps(m);
            let ours_steps = mlp.program(m);
            let folded = ours_steps.len() == 2;
            assert_eq!(folded, m == 1, "{} m={m}: the fold takes one row", mlp.name);
            let seg = segment(&ours_steps);
            let waits: Vec<&[u32]> = seg.steps.iter().map(|s| s.waits).collect();
            let want: &[&[u32]] = match folded {
                // The down quantizes the pair's act itself: it waits on the pair.
                true => &[&[], &[0]],
                // The quantization waits on the gate/up, the down on the quantization.
                false => &[&[], &[0], &[1]],
            };
            assert_eq!(waits, want, "{} m={m}: one segment of the MLP", mlp.name);
            let theirs = mlp_world(&device, mlp, &weights, m, 31 + u64::from(m));
            {
                let _bound = device.bind().unwrap();
                mlp_legacy_async(&theirs, &steps);
                sync(&device);
            }
            let ours = mlp_world(&device, mlp, &weights, m, 31 + u64::from(m));
            let dev =
                DeviceSegment::upload(&device, seg, &ours_steps, ours.operands()).expect("upload");
            // Three launches, the last's bits read: every launch writes each of the pair's partial
            // row maxima again (`executor::amax_parts`).
            for _ in 0..3 {
                play(&device, &dev, Entry::Executor);
            }
            let (h, i, mm) = (mlp.hidden as usize, mlp.inter as usize, m as usize);
            let q_bytes = QuantRowsFp8 {
                x: ArenaOffset(0),
                q: ArenaOffset(0),
                rows: m,
                cols: mlp.inter,
            }
            .bytes()
            .unwrap() as usize;
            let mut line = format!("EXEC_MLP {} m={m}", mlp.name);
            let mut ok = true;
            // A folded program writes no quantization: its slot is left as it was poisoned.
            if folded {
                let q = ours.read(MLP_Q_ACT * MLP_SLOT, q_bytes);
                assert!(
                    q.iter().all(|&x| x == 0xA5),
                    "{} m={m}: the folded down writes no quantization",
                    mlp.name
                );
            }
            let compared = [
                ("act", MLP_ACT, 2 * mm * i),
                ("q_act", MLP_Q_ACT, q_bytes),
                ("out", MLP_OUT, 2 * mm * h),
            ];
            for &(what, at, len) in compared.iter().filter(|c| !folded || c.0 != "q_act") {
                let (a, b) = (
                    ours.read(at * MLP_SLOT, len),
                    theirs.read(at * MLP_SLOT, len),
                );
                assert!(
                    b.iter().any(|&x| x != 0xA5),
                    "{} m={m}: the legacy chain wrote its {what}",
                    mlp.name
                );
                let diff = a.iter().zip(&b).filter(|(x, y)| x != y).count();
                ok &= diff == 0;
                line += &format!(" {what} {diff}");
            }
            println!(
                "{line} bytes differ: {}",
                if ok { "IDENTICAL" } else { "DIFFERS" }
            );
            if !ok {
                failed += 1;
            }
        }
    }
    assert_eq!(failed, 0, "every MLP bit-identical to the legacy chain");
}

/// Every MLP layer at every m, timed by CUDA events (L2 flushed before each): the program's one
/// launch, the legacy chain's three, and the layer's bytes floor. Recorded per layer; #69 reports
/// them.
#[test]
fn every_mlp_layer_is_timed_against_its_bytes_floor() {
    let device = h100();
    let flush_n = 24_576u32;
    let flush_k = 5120u32;
    let flush_w = [weight(flush_n, flush_k, 99, &[])];
    let flush = world(&device, &flush_w, flush_k, 98);
    let flush_step = gemv(0, 0, 2, flush_n, flush_k, None);
    for mlp in &MLPS {
        let weights = mlp.weights();
        for m in [1].into_iter().chain(MLP_MS) {
            let steps = mlp.steps(m);
            let ours_steps = mlp.program(m);
            let seg = segment(&ours_steps);
            let w = mlp_world(&device, mlp, &weights, m, 41);
            let dev =
                DeviceSegment::upload(&device, seg, &ours_steps, w.operands()).expect("upload");
            let bound = device.bind().unwrap();
            let ours = timed(
                || legacy_async(&flush, &flush_step),
                || unsafe {
                    device
                        .executor()
                        .launch(&bound, Entry::Executor, &dev, std::ptr::null_mut())
                        .expect("the executor's launch")
                },
            );
            let theirs = timed(
                || legacy_async(&flush, &flush_step),
                || mlp_legacy_async(&w, &steps),
            );
            // The pair, the pair and its quantization (which takes the pair's row maxima, so
            // never runs alone), and the down, each a program, against the same legacy launches;
            // a folded down takes the pair's row maxima too, so it is timed only in the whole.
            let mut parts = String::new();
            let split: &[(std::ops::Range<usize>, &str)] = match ours_steps.len() {
                2 => &[(0..1, "pair")],
                _ => &[(0..1, "pair"), (0..2, "pair+quant"), (2..3, "down")],
            };
            for (range, what) in split {
                let one = &steps[range.clone()];
                let seg = segment(one);
                let dev = DeviceSegment::upload(&device, seg, one, w.operands()).expect("upload");
                let ours = timed(
                    || legacy_async(&flush, &flush_step),
                    || unsafe {
                        device
                            .executor()
                            .launch(&bound, Entry::Executor, &dev, std::ptr::null_mut())
                            .expect("the executor's launch")
                    },
                );
                let theirs = timed(
                    || legacy_async(&flush, &flush_step),
                    || mlp_legacy_part_async(&w, &steps, range.clone()),
                );
                parts += &format!(" {what} {ours:.2}/{theirs:.2}");
            }
            let floor = mlp.floor_us(m);
            println!(
                "EXEC_MLP_PARTS {} m={m} executor/legacy us:{parts}",
                mlp.name
            );
            println!(
                "EXEC_MLP_TIME {} m={m} executor_us {ours:.2} legacy_us {theirs:.2} floor_us \
                 {floor:.2} executor/floor {:.3} legacy/floor {:.3}",
                mlp.name,
                ours / floor,
                theirs / floor
            );
        }
    }
}

// ── The bf16 GEMVs (#83 3.3) ───────────────────────────────────────────────────────────────────

/// The legacy kernel a bf16 case's step replaced, which the fixture measures it against.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Bf16Legacy {
    /// `gemv_bf16_abt` and its split, residual and group forms, one launch a row (#83 3.3).
    Gemv,
    /// `gemm_narrow_bf16_abt`, one launch of every row (the one-row narrow GEMM before 3.4).
    Narrow,
}

/// One bf16 GEMV of the FP8 decode tapes: its members' rows (one for a dense GEMV, two for a
/// group), its `k`, whether it adds a residual, the stride of the weight rows the f64 reference
/// checks (1: every row; an lm_head's a subsample, with its last row), and its legacy kernel.
struct Bf16Case {
    name: &'static str,
    ns: &'static [u32],
    k: u32,
    residual: bool,
    every: usize,
    legacy: Bf16Legacy,
}

const BF16_CASES: [Bf16Case; 8] = [
    Bf16Case {
        name: "27b-lm_head",
        ns: &[248_320],
        k: 5120,
        residual: false,
        every: 97,
        legacy: Bf16Legacy::Gemv,
    },
    Bf16Case {
        name: "35b-lm_head",
        ns: &[248_320],
        k: 2048,
        residual: false,
        every: 97,
        legacy: Bf16Legacy::Gemv,
    },
    Bf16Case {
        name: "gemma-lm_head",
        ns: &[262_144],
        k: 2816,
        residual: false,
        every: 97,
        legacy: Bf16Legacy::Gemv,
    },
    Bf16Case {
        name: "35b-gdn-qkv/z",
        ns: &[8192, 4096],
        k: 2048,
        residual: false,
        every: 1,
        legacy: Bf16Legacy::Gemv,
    },
    Bf16Case {
        name: "35b-gdn-a/b",
        ns: &[32, 32],
        k: 2048,
        residual: false,
        every: 1,
        legacy: Bf16Legacy::Gemv,
    },
    Bf16Case {
        name: "35b-out-proj",
        ns: &[2048],
        k: 4096,
        residual: true,
        every: 1,
        legacy: Bf16Legacy::Gemv,
    },
    // The 35B's shared-expert gate (#83 3.4: a one-row narrow GEMM is the GEMV): one weight row,
    // its tile's 63 others TMA's zero fill and never stored.
    Bf16Case {
        name: "35b-shared-gate",
        ns: &[1],
        k: 2048,
        residual: false,
        every: 1,
        legacy: Bf16Legacy::Narrow,
    },
    // The near-miss of both tails no tape shape has: a last tile of 40 rows (1,000 = 15·64 + 40)
    // and a K tail of 8 columns (520 = 4·128 + 8, its zeroed atom 56 two-byte elements).
    Bf16Case {
        name: "tails-1000x520",
        ns: &[1000],
        k: 520,
        residual: true,
        every: 1,
        legacy: Bf16Legacy::Gemv,
    },
];

/// The bucket sizes the bf16 GEMVs are measured at: B8's narrow epilogue, its box, the wide box.
const BF16_MS: [u32; 5] = [1, 8, 16, 32, 64];

/// The bytes past each output that no store may reach (a last tile's rows past `n`).
const BF16_GUARD: u64 = 4096;

/// The arena's slots: the input rows, the residual, each member's output, the legacy partials.
const BF16_X: u64 = 0;
const BF16_RESIDUAL: u64 = 1;
const BF16_OUT: u64 = 2;
const BF16_PARTIALS: u64 = 4;
const BF16_SLOTS: u64 = 5;

impl Bf16Case {
    /// The step the decode tape lowers it to, at `m` rows over slots of `slot` bytes.
    fn step(&self, m: u32, slot: u64) -> CudaStep {
        let at = |s: u64| ArenaOffset(s * slot);
        let member = |i: usize| GroupMember {
            b: WeightIx(i as u32),
            c: at(BF16_OUT + i as u64),
            n: self.ns[i],
        };
        match self.ns {
            [n] => CudaStep::Gemv(GemmBf16 {
                a: at(BF16_X),
                b: WeightIx(0),
                c: at(BF16_OUT),
                m,
                n: *n,
                k: self.k,
                residual: self.residual.then(|| at(BF16_RESIDUAL)),
            }),
            _ => CudaStep::GemvGroup(GemmGroupBf16 {
                a: at(BF16_X),
                m,
                k: self.k,
                first: member(0),
                second: member(1),
                third: None,
            }),
        }
    }

    /// The K-split partials the legacy launches of one row take: the worker's GEMV scratch.
    fn partials(&self) -> u64 {
        match self.step(1, 0) {
            CudaStep::Gemv(g) => {
                gemv_scratch_bytes(g.n, 1, GemvSplit::of(g.n, g.k, 1).splits).unwrap()
            }
            CudaStep::GemvGroup(g) => GemvGroupBf16::of(g).gemv_scratch_before(3).unwrap(),
            _ => unreachable!("a bf16 GEMV"),
        }
    }

    /// A slot's bytes at `m` rows: the widest operand, an output's guard, 1 MiB-aligned.
    fn slot(&self, m: u32) -> u64 {
        let (m, k) = (u64::from(m), u64::from(self.k));
        let n = u64::from(*self.ns.iter().max().unwrap());
        [m * k * 2, m * n * 2 + BF16_GUARD, self.partials()]
            .into_iter()
            .max()
            .unwrap()
            .next_multiple_of(1 << 20)
    }

    /// Every member's `[n, k]` bf16 weight, splitmix64 in [-1, 1].
    fn weights(&self) -> Vec<Vec<u16>> {
        (self.ns.iter().enumerate())
            .map(|(i, &n)| bf16_inputs(n as usize * self.k as usize, 0xB16 ^ ((i as u64) << 8)))
            .collect()
    }

    /// The weight bytes one play streams.
    fn weight_bytes(&self) -> u64 {
        self.ns
            .iter()
            .map(|&n| 2 * u64::from(n) * u64::from(self.k))
            .sum()
    }
}

/// A bf16 case's arena at `m` rows, poisoned (0xA5), its input rows and residual (each member's
/// `[m, n]`; only a dense GEMV reads it) written; and those rows.
fn bf16_arena(
    device: &CudaDevice,
    case: &Bf16Case,
    m: u32,
    seed: u64,
) -> (DeviceBuffer, Vec<u16>, Vec<u16>) {
    let slot = case.slot(m);
    let mut host = vec![0xA5u8; (BF16_SLOTS * slot) as usize];
    let x = bf16_inputs((m * case.k) as usize, seed);
    let residual = bf16_inputs((m * case.ns[0]) as usize, seed ^ 0xFF);
    let mut put = |at: u64, words: &[u16]| {
        for (i, w) in words.iter().enumerate() {
            host[at as usize + 2 * i..][..2].copy_from_slice(&w.to_le_bytes());
        }
    };
    put(BF16_X * slot, &x);
    put(BF16_RESIDUAL * slot, &residual);
    let arena = DeviceBuffer::upload_bytes(device, &host).unwrap();
    (arena, x, residual)
}

/// The legacy launches of `step` (the worker's `Gemv` and `GemvGroup` arms before #83 3.3, at the
/// split `GemvSplit::of` picks, one a row; or its `GemmNarrow` arm before 3.4, one launch), on the
/// legacy default stream, not waited for.
fn bf16_legacy_async(
    arena: &DeviceBuffer,
    weights: &[DeviceBuffer],
    case: &Bf16Case,
    step: &CudaStep,
    slot: u64,
) {
    let at = |a: ArenaOffset, bytes: u64| arena.ptr().wrapping_byte_add((a.0 + bytes) as usize);
    let partials = ArenaOffset(BF16_PARTIALS * slot);
    let null = std::ptr::null_mut();
    match *step {
        CudaStep::Gemv(g) if case.legacy == Bf16Legacy::Narrow => {
            let b = weights[g.b.0 as usize].ptr().cast_const();
            // SAFETY: as the GEMV arm's; the narrow GEMM takes every row in one launch.
            let r = unsafe {
                kernels::gemm_narrow_bf16_abt(
                    at(g.a, 0).cast_const(),
                    b,
                    at(g.c, 0),
                    (g.m, g.n, g.k),
                    null,
                )
            };
            r.expect("the legacy narrow GEMM");
        }
        CudaStep::Gemv(g) => {
            let b = weights[g.b.0 as usize].ptr().cast_const();
            let (n, k) = (u64::from(g.n), u64::from(g.k));
            let splits = GemvSplit::of(g.n, g.k, 1).splits;
            let parts = at(partials, 0);
            for row in 0..u64::from(g.m) {
                let (a, c) = (at(g.a, 2 * row * k).cast_const(), at(g.c, 2 * row * n));
                // SAFETY: every pointer is the arena's or the weight's, each slot wider than its
                // operand, the partials slot the split's scratch; the worker's legacy launches.
                let r = unsafe {
                    match g.residual {
                        Some(r) => kernels::gemv_bf16_residual(
                            (a, b, c),
                            parts,
                            (g.n, g.k, splits),
                            at(r, 2 * row * n).cast_const(),
                            null,
                        ),
                        None if splits == 1 => kernels::gemv_bf16_abt(a, b, c, (g.n, g.k), null),
                        None => {
                            kernels::gemv_split_bf16_abt((a, b, c), parts, (g.n, g.k, splits), null)
                        }
                    }
                };
                r.expect("the legacy bf16 GEMV");
            }
        }
        CudaStep::GemvGroup(g) => {
            let gw = GemvGroupBf16::of(g);
            let present: Vec<(usize, GroupMember)> = (g.members().iter().enumerate())
                .filter_map(|(i, m)| m.map(|m| (i, m)))
                .collect();
            let splits: Vec<u32> = gw.splits().iter().flatten().map(|s| s.splits).collect();
            let parts: Vec<*mut std::ffi::c_void> = (present.iter().zip(&splits))
                .map(|(&(i, _), &sp)| match sp {
                    1 => null,
                    _ => at(partials, gw.gemv_scratch_before(i).unwrap()),
                })
                .collect();
            for row in 0..u64::from(g.m) {
                let members: Vec<_> = (present.iter())
                    .map(|(_, mm)| {
                        let b = weights[mm.b.0 as usize].ptr().cast_const();
                        (b, at(mm.c, 2 * row * u64::from(mm.n)), mm.n)
                    })
                    .collect();
                let a = at(g.a, 2 * row * u64::from(g.k)).cast_const();
                // SAFETY: as the dense arm's; each member's partials after the ones before it.
                unsafe { kernels::gemv_group_bf16_abt(a, &members, &parts, (g.k, &splits), null) }
                    .expect("the legacy bf16 GEMV group");
            }
        }
        _ => unreachable!("a bf16 GEMV"),
    }
}

/// A bf16 word as the f64 it is.
fn bf16_f64(b: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(b) << 16))
}

/// `Σ x[c, :] · w[j, :]` in f64 for each of the `m` activation rows `c` and each weight row `j` of
/// `rows`: `[rows.len(), m]`, split across threads by weight row.
fn bf16_reference(x: &[u16], w: &[u16], m: usize, k: usize, rows: &[usize]) -> Vec<f64> {
    let x: Vec<f64> = x.iter().map(|&b| bf16_f64(b)).collect();
    let mut out = vec![0f64; rows.len() * m];
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get());
    let per = rows.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (chunk, cells) in out.chunks_mut(per * m).enumerate() {
            let x = &x;
            s.spawn(move || {
                for (r, cell) in cells.chunks_mut(m).enumerate() {
                    let wr = &w[rows[chunk * per + r] * k..][..k];
                    let wr: Vec<f64> = wr.iter().map(|&b| bf16_f64(b)).collect();
                    for (c, v) in cell.iter_mut().enumerate() {
                        *v = (x[c * k..][..k].iter().zip(&wr)).map(|(a, b)| a * b).sum();
                    }
                }
            });
        }
    });
    out
}

/// One output's errors against its f64 reference.
#[derive(Default)]
struct Errs {
    max: f64,
    sq: f64,
    count: u64,
    /// The largest |reference|: the scale of the one bf16 ulp the rule allows.
    mag: f64,
}

impl Errs {
    fn add(&mut self, gpu: u16, want: f64) {
        let e = (bf16_f64(gpu) - want).abs();
        self.max = if e.is_nan() {
            f64::INFINITY
        } else {
            self.max.max(e)
        };
        self.sq += e * e;
        self.count += 1;
        self.mag = self.mag.max(want.abs());
    }

    fn rms(&self) -> f64 {
        (self.sq / self.count as f64).sqrt()
    }
}

/// One bf16 ulp at magnitude `v`: `2^(⌊log₂ v⌋ − 7)`.
fn bf16_ulp(v: f64) -> f64 {
    2f64.powi(v.log2().floor() as i32 - 7)
}

/// The correctness rule of the bf16 GEMV (a named change of reduction order, #15): against an f64
/// reference of the same bf16 inputs, the executor's max abs error at most the legacy launches'
/// plus one bf16 ulp of the outputs' magnitude, its RMS error at most 1.25× theirs; every output
/// written, and no store past a member's `n` rows (its guard still poisoned). Both are one f32 sum
/// rounded once to bf16 (twice with a residual), so their errors are that rounding's and differ
/// only where the f32 sums' orders tip a rounding: an output's error grows by at most one ulp.
#[test]
fn the_bf16_gemvs_play_within_the_legacy_gemvs_error() {
    let device = h100();
    let mut failed = 0;
    for case in &BF16_CASES {
        let hosts = case.weights();
        let weights: Vec<DeviceBuffer> = (hosts.iter())
            .map(|w| DeviceBuffer::upload(&device, w).unwrap())
            .collect();
        for m in BF16_MS {
            let slot = case.slot(m);
            let step = case.step(m, slot);
            let (theirs, x, residual) = bf16_arena(&device, case, m, 61 + u64::from(m));
            {
                let _bound = device.bind().unwrap();
                bf16_legacy_async(&theirs, &weights, case, &step, slot);
                sync(&device);
            }
            let (ours, _, _) = bf16_arena(&device, case, m, 61 + u64::from(m));
            let seg = segment(&[step]);
            let operands = Operands {
                arena: ours.ptr(),
                weights: &weights,
                gdn: &[],
            };
            let dev = DeviceSegment::upload(&device, seg, &[step], operands).expect("upload");
            play(&device, &dev, Entry::Executor);
            let (ours, theirs) = (ours.download().unwrap(), theirs.download().unwrap());
            let (mut e_ours, mut e_theirs) = (Errs::default(), Errs::default());
            let (mm, k) = (m as usize, case.k as usize);
            let mut ok = true;
            for (i, &n) in case.ns.iter().enumerate() {
                let n = n as usize;
                let out = ((BF16_OUT + i as u64) * slot / 2) as usize;
                let ours_out = &ours[out..][..mm * n];
                let unwritten = ours_out.iter().filter(|&&w| w == 0xA5A5).count();
                let guard = &ours[out + mm * n..][..(BF16_GUARD / 2) as usize];
                let past = guard.iter().filter(|&&w| w != 0xA5A5).count();
                ok &= unwritten == 0 && past == 0;
                if unwritten + past > 0 {
                    println!(
                        "EXEC_BF16 {} m={m} member {i}: {unwritten} outputs unwritten, {past} \
                         words past n written",
                        case.name
                    );
                }
                let mut rows: Vec<usize> = (0..n).step_by(case.every).collect();
                if rows.last() != Some(&(n - 1)) {
                    rows.push(n - 1);
                }
                let want = bf16_reference(&x, &hosts[i], mm, k, &rows);
                for (r, &j) in rows.iter().enumerate() {
                    for c in 0..mm {
                        let add = match case.residual {
                            true => bf16_f64(residual[c * n + j]),
                            false => 0.0,
                        };
                        let v = want[r * mm + c] + add;
                        e_ours.add(ours[out + c * n + j], v);
                        let t = theirs[out + c * n + j];
                        assert_ne!(t, 0xA5A5, "{} m={m}: the legacy launch wrote", case.name);
                        e_theirs.add(t, v);
                    }
                }
            }
            let ulp = bf16_ulp(e_ours.mag.max(e_theirs.mag));
            let max_ok = e_ours.max <= e_theirs.max + ulp;
            let rms_ok = e_ours.rms() <= 1.25 * e_theirs.rms();
            ok &= max_ok && rms_ok;
            println!(
                "EXEC_BF16 {} m={m} checked {} ours max {:.4e} rms {:.4e} legacy max {:.4e} rms \
                 {:.4e} ulp {ulp:.4e} rms_ratio {:.3}: {}",
                case.name,
                e_ours.count,
                e_ours.max,
                e_ours.rms(),
                e_theirs.max,
                e_theirs.rms(),
                e_ours.rms() / e_theirs.rms(),
                if ok { "PASS" } else { "FAIL" }
            );
            failed += u32::from(!ok);
        }
    }
    assert_eq!(failed, 0, "every bf16 GEMV within the legacy GEMV's error");
}

/// Every bf16 case at every m, timed by CUDA events in each cache mode: warm (back to back), L2
/// flushed (a 125 MB legacy GEMV first), and decode's (an 8 GB write past L2 and the TLB's
/// reach, then the near-miss entry, which evicts the executor's instructions), the executor's
/// one launch against the legacy launches (one a row), with each one's weight read rate.
#[test]
fn every_decode_bf16_gemv_is_timed_against_its_legacy_launches() {
    let device = h100();
    let flush_n = 24_576u32;
    let flush_k = 5120u32;
    let flush_w = [weight(flush_n, flush_k, 99, &[])];
    let flush = world(&device, &flush_w, flush_k, 98);
    let flush_step = gemv(0, 0, 2, flush_n, flush_k, None);
    const BIG: usize = 8 << 30;
    let mut big = std::ptr::null_mut();
    {
        let _bound = device.bind().unwrap();
        // SAFETY: an out-pointer to a local; never freed (the test process exits).
        assert_eq!(unsafe { cudaMalloc(&mut big, BIG) }, 0, "cudaMalloc 8 GB");
    }
    for case in &BF16_CASES {
        let weights: Vec<DeviceBuffer> = (case.weights().iter())
            .map(|w| DeviceBuffer::upload(&device, w).unwrap())
            .collect();
        let gb = case.weight_bytes() as f64 / 1e9;
        for m in BF16_MS {
            let slot = case.slot(m);
            let step = case.step(m, slot);
            let (arena, _, _) = bf16_arena(&device, case, m, 71);
            let seg = segment(&[step]);
            let operands = Operands {
                arena: arena.ptr(),
                weights: &weights,
                gdn: &[],
            };
            let dev = DeviceSegment::upload(&device, seg, &[step], operands).expect("upload");
            let bound = device.bind().unwrap();
            let launch = |entry| unsafe {
                device
                    .executor()
                    .launch(&bound, entry, &dev, std::ptr::null_mut())
                    .expect("the executor's launch")
            };
            for mode in ["warm", "flushed", "decode"] {
                let before = || match mode {
                    "warm" => {}
                    "flushed" => legacy_async(&flush, &flush_step),
                    _ => {
                        // SAFETY: `big` is `BIG` bytes of this device, on the default stream.
                        let r = unsafe { cudaMemsetAsync(big, 0, BIG, std::ptr::null_mut()) };
                        assert_eq!(r, 0, "memset");
                        launch(Entry::NearMiss);
                    }
                };
                let ours = timed(before, || launch(Entry::Executor));
                let theirs = timed(before, || {
                    bf16_legacy_async(&arena, &weights, case, &step, slot)
                });
                println!(
                    "EXEC_BF16_TIME {} m={m} {mode} executor_us {ours:.2} legacy_us {theirs:.2} \
                     ratio {:.3} executor_GBps {:.0} legacy_GBps {:.0}",
                    case.name,
                    ours / theirs,
                    gb / (ours * 1e-6),
                    gb / (theirs * 1e-6)
                );
            }
        }
    }
}

/// The template ABI's near-miss over a bf16 weight: tile 5's first weight element is +0, so the
/// near-miss's consumer skips that tile's ring releases (its probe for an unscaled weight) and
/// its producer's refill waits on a phase that never completes: the hang its own SM reports. The
/// executor plays the same data, every output written, the same bits on a second play.
#[test]
fn the_template_near_miss_catches_a_skipped_arrive_in_the_bf16_gemv() {
    let device = h100();
    let (n, k) = (4096u32, 17_408u32);
    let mut w = bf16_inputs(n as usize * k as usize, 0xB16E);
    w[5 * 64 * k as usize] = 0;
    // No other tile's probe is +0: the hang is tile 5's alone.
    for t in (0..n / 64).filter(|&t| t != 5) {
        if w[(t * 64 * k) as usize] == 0 {
            w[(t * 64 * k) as usize] = 0x3F80;
        }
    }
    let weights = [DeviceBuffer::upload(&device, &w).unwrap()];
    let case = Bf16Case {
        name: "near-miss",
        ns: &[4096],
        k,
        residual: false,
        every: 1,
        legacy: Bf16Legacy::Gemv,
    };
    let slot = case.slot(1);
    let step = case.step(1, slot);
    let seg = segment(&[step]);
    let run = |entry| {
        let (arena, _, _) = bf16_arena(&device, &case, 1, 81);
        let operands = Operands {
            arena: arena.ptr(),
            weights: &weights,
            gdn: &[],
        };
        let dev = DeviceSegment::upload(&device, seg, &[step], operands).expect("upload");
        play(&device, &dev, entry);
        let out = arena.download().unwrap();
        let at = (BF16_OUT * slot / 2) as usize;
        (dev.stalls().unwrap(), out[at..][..n as usize].to_vec())
    };
    let (stalls, _) = run(Entry::NearMiss);
    let hit: Vec<usize> = (stalls.iter().enumerate())
        .filter(|(_, s)| **s != 0)
        .map(|(sm, _)| sm)
        .collect();
    let sm = (0..PROGRAM_SMS as u32)
        .find(|&sm| sm_run(64, sm) == (5, 1))
        .expect("tile 5 runs alone on one SM") as usize;
    println!("EXEC_BF16 near-miss stalled SMs {hit:?}");
    assert_eq!(
        hit,
        vec![sm],
        "the skip hangs its own SM's ring, and only it"
    );
    let (_, first) = run(Entry::Executor);
    assert!(first.iter().all(|&w| w != 0xA5A5), "every output written");
    assert_eq!(
        run(Entry::Executor).1,
        first,
        "the same bits on a second play"
    );
    println!("EXEC_BF16 near-miss OBSERVED, executor deterministic");
}

// ── The fp8 GEMV groups at any n (#83 3.4) ─────────────────────────────────────────────────────

/// One fp8 GEMV group the decode tapes play on the CUDA cores before #83 3.4: its members' rows and
/// its `k`.
struct Fp8Case {
    name: &'static str,
    ns: &'static [u32],
    k: u32,
}

const FP8_CASES: [Fp8Case; 2] = [
    // The 27B's GDN a + b: two 48-row members, each one tile masked to 48 of its 64 rows.
    Fp8Case {
        name: "27b-gdn-a/b",
        ns: &[48, 48],
        k: 5120,
    },
    // The near-miss of both tails no tape shape has: members of 40 rows (one tile) and 100 (a
    // whole tile, then 36), over a K tail of 64 columns (576 = 2·256 + 64, half an atom zeroed).
    Fp8Case {
        name: "tails-40+100x576",
        ns: &[40, 100],
        k: 576,
    },
];

/// The arena's slots: the bf16 input rows, their quantization, each member's output, the legacy
/// partials.
const FP8_X: u64 = 0;
const FP8_Q: u64 = 1;
const FP8_OUT: u64 = 2;
const FP8_PARTIALS: u64 = 4;
const FP8_SLOTS: u64 = 5;

impl Fp8Case {
    fn group(&self, m: u32, slot: u64, a: u64) -> GemmGroupBf16 {
        let member = |i: usize| GroupMember {
            b: WeightIx(i as u32),
            c: ArenaOffset((FP8_OUT + i as u64) * slot),
            n: self.ns[i],
        };
        GemmGroupBf16 {
            a: ArenaOffset(a * slot),
            m,
            k: self.k,
            first: member(0),
            second: member(1),
            third: None,
        }
    }

    /// The step the decode tape lowers it to at `m` rows: the tensor-core group off the quantized
    /// rows.
    fn step(&self, m: u32, slot: u64) -> CudaStep {
        CudaStep::GemvGroupTcFp8(self.group(m, slot, FP8_Q))
    }

    /// The CUDA-core group it was (`GemvGroupFp8`, at each member's split), off the bf16 rows.
    fn legacy(&self, m: u32, slot: u64) -> GemvGroupBf16 {
        GemvGroupBf16::of(self.group(m, slot, FP8_X))
    }

    /// A slot's bytes at `m` rows: the widest operand, an output's guard, 1 MiB-aligned.
    fn slot(&self, m: u32) -> u64 {
        let (m, k) = (u64::from(m), u64::from(self.k));
        let n = u64::from(*self.ns.iter().max().unwrap());
        let partials = self.legacy(1, 0).gemv_scratch_before(3).unwrap();
        [
            m * k * 2,
            m * k + 4 * m + 512,
            m * n * 2 + BF16_GUARD,
            partials,
        ]
        .into_iter()
        .max()
        .unwrap()
        .next_multiple_of(1 << 20)
    }

    /// Every member's fp8 weight buffer (`step::fp8_weight`).
    fn weights(&self) -> Vec<Vec<u8>> {
        (self.ns.iter().enumerate())
            .map(|(i, &n)| weight(n, self.k, 0xF8 ^ ((i as u64) << 8), &[]))
            .collect()
    }

    fn weight_bytes(&self) -> u64 {
        (self.ns.iter())
            .map(|&n| fp8_weight(n, self.k).unwrap().bytes)
            .sum()
    }
}

/// An fp8 case's arena at `m` rows, poisoned (0xA5): its bf16 input rows and their
/// quantization (`quant_rows_fp8`'s bytes and scales, which the norm before the group writes);
/// and those quantized bytes and scales.
fn fp8_arena(
    device: &CudaDevice,
    case: &Fp8Case,
    m: u32,
    seed: u64,
) -> (DeviceBuffer, Vec<u8>, Vec<f32>) {
    let slot = case.slot(m);
    let mut host = vec![0xA5u8; (FP8_SLOTS * slot) as usize];
    let x = bf16_inputs((m * case.k) as usize, seed);
    for (i, w) in x.iter().enumerate() {
        host[(FP8_X * slot) as usize + 2 * i..][..2].copy_from_slice(&w.to_le_bytes());
    }
    let q = quant_rows_bytes(&x, m, case.k);
    host[(FP8_Q * slot) as usize..][..q.len()].copy_from_slice(&q);
    let (bytes, scales) = quantize_rows(&x, m as usize, case.k as usize);
    let arena = DeviceBuffer::upload_bytes(device, &host).unwrap();
    (arena, bytes, scales)
}

/// The legacy launches of `g` (the worker's `GemvGroupFp8` arm before #83 3.4, at the splits
/// `GemvGroupBf16::of` picks, its prologue quantizing the bf16 row), one a row, on the legacy
/// default stream, not waited for.
fn fp8_legacy_async(arena: &DeviceBuffer, weights: &[DeviceBuffer], g: &GemvGroupBf16, slot: u64) {
    let at = |a: ArenaOffset, bytes: u64| arena.ptr().wrapping_byte_add((a.0 + bytes) as usize);
    let group = g.group;
    let present: Vec<(usize, GroupMember)> = (group.members().iter().enumerate())
        .filter_map(|(i, m)| m.map(|m| (i, m)))
        .collect();
    let splits: Vec<u32> = g.splits().iter().flatten().map(|s| s.splits).collect();
    let partials = ArenaOffset(FP8_PARTIALS * slot);
    let parts: Vec<*mut std::ffi::c_void> = (present.iter().zip(&splits))
        .map(|(&(i, _), &sp)| match sp {
            1 => std::ptr::null_mut(),
            _ => at(partials, g.gemv_scratch_before(i).unwrap()),
        })
        .collect();
    for row in 0..u64::from(group.m) {
        let members: Vec<_> = (present.iter())
            .map(|(_, mm)| {
                let p = weights[mm.b.0 as usize].ptr();
                let s = fp8_weight(mm.n, group.k).unwrap().scale as usize;
                let b = (p.cast_const(), p.wrapping_byte_add(s).cast_const());
                (b, at(mm.c, 2 * row * u64::from(mm.n)), mm.n)
            })
            .collect();
        let a = at(group.a, 2 * row * u64::from(group.k)).cast_const();
        // SAFETY: every pointer is the arena's or a weight's, each slot wider than its operand,
        // each member's partials after the ones before it; the worker's legacy launch.
        unsafe {
            kernels::gemv_group_fp8_abt(
                a,
                &members,
                &parts,
                (group.k, &splits),
                std::ptr::null_mut(),
            )
        }
        .expect("the legacy fp8 GEMV group");
    }
}

/// `(Σ q[c, :] · w[j, :]) · w_scale[j] · a_scale[c]` in f64 over the dequantized e4m3 rows `q` and
/// weight `w` (its scales after its bytes, `step::fp8_weight`), for each weight row `j` and each of
/// the `m` activation rows `c`: `[n, m]`.
fn fp8_reference(
    q: &[u8],
    a_scale: &[f32],
    w: &[u8],
    (m, n, k): (usize, usize, usize),
) -> Vec<(f64, f64)> {
    let lut: Vec<f64> = (0..=255u8).map(e4m3_value).collect();
    let at = fp8_weight(n as u32, k as u32).unwrap().scale as usize;
    let w_scale =
        |j: usize| f64::from(f32::from_le_bytes(w[at + 4 * j..][..4].try_into().unwrap()));
    let mut out = vec![(0f64, 0f64); n * m];
    for j in 0..n {
        let wr = &w[j * k..][..k];
        for c in 0..m {
            let (mut dot, mut abs) = (0f64, 0f64);
            for (&a, &b) in q[c * k..][..k].iter().zip(wr) {
                let v = lut[a as usize] * lut[b as usize];
                dot += v;
                abs += v.abs();
            }
            let s = w_scale(j) * f64::from(a_scale[c]);
            out[j * m + c] = (dot * s, abs * s);
        }
    }
    out
}

/// S3's f64 bound on one output (`tests/gemm_fp8.rs`'s, `tests/gemv_fp8_b8.rs`'s): `|gpu − ref|
/// ≤ 2⁻⁷·|ref| + 2⁻¹¹·S`, `S` the sum of the products' magnitudes. Its ratio (at most 1 inside).
fn s3_ratio(gpu: u16, (r, s): (f64, f64)) -> f64 {
    let g = bf16_f64(gpu);
    let bound = r.abs() / 128.0 + s / 2048.0;
    match g.is_finite() {
        true => (g - r).abs() / bound.max(f64::MIN_POSITIVE),
        false => f64::INFINITY,
    }
}

/// The correctness rule of the fp8 GEMV group on the tensor cores (a named change of reduction
/// order, #15): both sides multiply the same e4m3 bytes (the norm's quantization and the legacy
/// prologue's are `quant_rows_fp8`'s, bit for bit: `tests/row_ops.rs`, `tests/gemv_fp8.rs`), so the
/// reference is f64 over the dequantized inputs and the difference is the sum's order and its
/// accumulator alone: WGMMA's fp8 accumulation over 32-element K chunks for the legacy kernel's
/// f32 sums over its K split of 256-element chunks, a shuffle tree and the splits' reduce. The
/// rule is the fp8 tensor-core GEMV's since FP8 S8 T1 (`kernels/gemv_fp8_tc.cu`: "the approved
/// kind, against S3's f64 bound"): every output inside S3's bound ([`s3_ratio`]), as every B8 shape
/// of the decode tapes (`tests/gemv_fp8_b8.rs`); every output written, and no store past a member's
/// `n` rows (its guard still poisoned). The legacy launches' errors against the same reference are
/// printed beside ours (max, RMS and their ratio), reported, not gated: WGMMA's fp8 accumulator
/// keeps fewer bits than an f32 FMA chain, so at `k` = 5,120 its RMS error is above the CUDA-core
/// kernel's while inside the bound every fp8 tensor-core GEMV on the tapes meets.
#[test]
fn the_fp8_gemv_groups_play_inside_s3_s_bound() {
    let device = h100();
    let mut failed = 0;
    for case in &FP8_CASES {
        let hosts = case.weights();
        let weights: Vec<DeviceBuffer> = (hosts.iter())
            .map(|w| DeviceBuffer::upload_bytes(&device, w).unwrap())
            .collect();
        for m in BF16_MS {
            let slot = case.slot(m);
            let step = case.step(m, slot);
            let seed = 91 + u64::from(m);
            let (theirs, q, a_scale) = fp8_arena(&device, case, m, seed);
            {
                let _bound = device.bind().unwrap();
                fp8_legacy_async(&theirs, &weights, &case.legacy(m, slot), slot);
                sync(&device);
            }
            let (ours, _, _) = fp8_arena(&device, case, m, seed);
            let seg = segment(&[step]);
            let operands = Operands {
                arena: ours.ptr(),
                weights: &weights,
                gdn: &[],
            };
            let dev = DeviceSegment::upload(&device, seg, &[step], operands).expect("upload");
            play(&device, &dev, Entry::Executor);
            let (ours, theirs) = (ours.download().unwrap(), theirs.download().unwrap());
            let (mut e_ours, mut e_theirs) = (Errs::default(), Errs::default());
            let (mut out_of_bound, mut worst, mut legacy_worst) = (0usize, 0f64, 0f64);
            let (mm, k) = (m as usize, case.k as usize);
            let mut ok = true;
            for (i, &n) in case.ns.iter().enumerate() {
                let n = n as usize;
                let out = ((FP8_OUT + i as u64) * slot / 2) as usize;
                let ours_out = &ours[out..][..mm * n];
                let unwritten = ours_out.iter().filter(|&&w| w == 0xA5A5).count();
                let guard = &ours[out + mm * n..][..(BF16_GUARD / 2) as usize];
                let past = guard.iter().filter(|&&w| w != 0xA5A5).count();
                ok &= unwritten == 0 && past == 0;
                if unwritten + past > 0 {
                    println!(
                        "EXEC_FP8 {} m={m} member {i}: {unwritten} outputs unwritten, {past} \
                         words past n written",
                        case.name
                    );
                }
                let want = fp8_reference(&q, &a_scale, &hosts[i], (mm, n, k));
                for j in 0..n {
                    for c in 0..mm {
                        let v = want[j * mm + c];
                        let g = ours[out + c * n + j];
                        e_ours.add(g, v.0);
                        let ratio = s3_ratio(g, v);
                        out_of_bound += usize::from(ratio.is_nan() || ratio > 1.0);
                        worst = worst.max(ratio);
                        let t = theirs[out + c * n + j];
                        assert_ne!(t, 0xA5A5, "{} m={m}: the legacy launch wrote", case.name);
                        e_theirs.add(t, v.0);
                        legacy_worst = legacy_worst.max(s3_ratio(t, v));
                    }
                }
            }
            ok &= out_of_bound == 0;
            println!(
                "EXEC_FP8 {} m={m} checked {} out_of_bound {out_of_bound} worst_ratio {worst:.3} \
                 (legacy {legacy_worst:.3}); ours max {:.4e} rms {:.4e}, legacy max {:.4e} rms \
                 {:.4e}, rms_ratio {:.3}: {}",
                case.name,
                e_ours.count,
                e_ours.max,
                e_ours.rms(),
                e_theirs.max,
                e_theirs.rms(),
                e_ours.rms() / e_theirs.rms(),
                if ok { "PASS" } else { "FAIL" }
            );
            failed += u32::from(!ok);
        }
    }
    assert_eq!(failed, 0, "every fp8 GEMV group inside S3's bound");
}

/// Every fp8 case at every m, timed by CUDA events in each cache mode (warm, L2 flushed, decode's;
/// as [`every_decode_bf16_gemv_is_timed_against_its_legacy_launches`]), the executor's one launch
/// off the quantized rows against the legacy launches (one a row, each quantizing its row in its
/// prologue), with each one's weight read rate.
#[test]
fn every_decode_fp8_gemv_group_is_timed_against_its_legacy_launches() {
    let device = h100();
    let flush_n = 24_576u32;
    let flush_k = 5120u32;
    let flush_w = [weight(flush_n, flush_k, 99, &[])];
    let flush = world(&device, &flush_w, flush_k, 98);
    let flush_step = gemv(0, 0, 2, flush_n, flush_k, None);
    const BIG: usize = 8 << 30;
    let mut big = std::ptr::null_mut();
    {
        let _bound = device.bind().unwrap();
        // SAFETY: an out-pointer to a local; never freed (the test process exits).
        assert_eq!(unsafe { cudaMalloc(&mut big, BIG) }, 0, "cudaMalloc 8 GB");
    }
    for case in &FP8_CASES {
        let weights: Vec<DeviceBuffer> = (case.weights().iter())
            .map(|w| DeviceBuffer::upload_bytes(&device, w).unwrap())
            .collect();
        let gb = case.weight_bytes() as f64 / 1e9;
        for m in BF16_MS {
            let slot = case.slot(m);
            let step = case.step(m, slot);
            let legacy = case.legacy(m, slot);
            let (arena, _, _) = fp8_arena(&device, case, m, 101);
            let seg = segment(&[step]);
            let operands = Operands {
                arena: arena.ptr(),
                weights: &weights,
                gdn: &[],
            };
            let dev = DeviceSegment::upload(&device, seg, &[step], operands).expect("upload");
            let bound = device.bind().unwrap();
            let launch = |entry| unsafe {
                device
                    .executor()
                    .launch(&bound, entry, &dev, std::ptr::null_mut())
                    .expect("the executor's launch")
            };
            for mode in ["warm", "flushed", "decode"] {
                let before = || match mode {
                    "warm" => {}
                    "flushed" => legacy_async(&flush, &flush_step),
                    _ => {
                        // SAFETY: `big` is `BIG` bytes of this device, on the default stream.
                        let r = unsafe { cudaMemsetAsync(big, 0, BIG, std::ptr::null_mut()) };
                        assert_eq!(r, 0, "memset");
                        launch(Entry::NearMiss);
                    }
                };
                let ours = timed(before, || launch(Entry::Executor));
                let theirs = timed(before, || fp8_legacy_async(&arena, &weights, &legacy, slot));
                println!(
                    "EXEC_FP8_TIME {} m={m} {mode} executor_us {ours:.2} legacy_us {theirs:.2} \
                     ratio {:.3} executor_GBps {:.0} legacy_GBps {:.0}",
                    case.name,
                    ours / theirs,
                    gb / (ours * 1e-6),
                    gb / (theirs * 1e-6)
                );
            }
        }
    }
}

// ── The GDN decode (#83 3.4) ───────────────────────────────────────────────────────────────────

/// A GDN decode case: qwen3.5's 16 key heads, 128/128 dims and conv kernel 4, `nv` value heads.
#[derive(Clone, Copy)]
struct GdnCase {
    name: &'static str,
    nv: u32,
}

const GDN_NK: u32 = 16;
const GDN_HEAD: u32 = 128;
const GDN_K: u32 = 4;
const GDN_CASES: [GdnCase; 2] = [
    GdnCase {
        name: "27b",
        nv: 48,
    },
    GdnCase {
        name: "35b",
        nv: 32,
    },
];
/// The pool's slots: more than the widest bucket's sequences, so the slots are a permutation.
const GDN_SLOTS: u32 = 72;
/// An f32 the executor and the legacy kernel must not read: a fresh slot's ring and state.
const GDN_POISON: u32 = 0x7FC0_0001;
/// A padding row's bf16 inputs: NaN.
const GDN_PAD: u16 = 0x7FC1;

/// One GDN world's host bytes: the arena (`qkv`, `z`, `a`, `b`, `out` and the sequence region,
/// each 256-aligned), the bundle, and the layer's conv ring and state buffers.
struct GdnWorld {
    arena: Vec<u8>,
    bundle: Vec<u8>,
    conv: Vec<u8>,
    ssm: Vec<u8>,
    step: GatedDeltaNetBf16,
    /// Each sequence's `[slot, q_len, fresh, 0]`.
    rows: Vec<[u32; 4]>,
}

/// Where a case's operands sit in the arena at `s` sequences.
fn gdn_offsets(case: GdnCase, s: u32) -> [u64; 7] {
    let (cd, vd) = (gdn_conv_dim(case), u64::from(case.nv * GDN_HEAD));
    let s = u64::from(s);
    let mut at = 0u64;
    let mut next = |bytes: u64| {
        let here = at;
        at = (at + bytes).next_multiple_of(256);
        here
    };
    let qkv = next(2 * s * cd);
    let z = next(2 * s * vd);
    let a = next(2 * s * u64::from(case.nv));
    let b = next(2 * s * u64::from(case.nv));
    let out = next(2 * s * vd);
    let seq = next(16 * s);
    [qkv, z, a, b, out, seq, at]
}

fn gdn_conv_dim(case: GdnCase) -> u64 {
    u64::from(2 * GDN_NK * GDN_HEAD + case.nv * GDN_HEAD)
}

/// f32 bytes of full-mantissa values uniform in `[-r, r]`.
fn f32_bytes(len: usize, seed: u64, r: f32) -> Vec<u8> {
    let mut next = stream(seed);
    (0..len)
        .flat_map(|_| {
            let u = (next() >> 40) as f32 / (1u64 << 24) as f32;
            ((2.0 * u - 1.0) * r).to_le_bytes()
        })
        .collect()
}

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|h| h.to_le_bytes()).collect()
}

/// A case's world at bucket `m` (`m` sequences, one row each), the first `live` of them real:
/// sequence `i`'s slot `(37 i + 5) % GDN_SLOTS` (distinct), fresh when `i % 3 == 1` (its slot's
/// ring and state poisoned, so a read shows), every other slot's random; the rest padding
/// sequences, `[NO_SLOT, 0, 0, 0]` over NaN inputs. Each live row's key heads' first q value is
/// not +0 (the near-miss's probe), unless `probe` names it.
fn gdn_world(case: GdnCase, m: u32, live: u32, seed: u64, probe: Option<(u32, u32)>) -> GdnWorld {
    let (cd, vd, nv) = (gdn_conv_dim(case), u64::from(case.nv * GDN_HEAD), case.nv);
    let [qkv, z, a, b, out, seq, total] = gdn_offsets(case, m);
    let mut arena = vec![0xA5u8; total as usize];
    let rows: Vec<[u32; 4]> = (0..m)
        .map(|i| match i < live {
            true => [(37 * i + 5) % GDN_SLOTS, 1, u32::from(i % 3 == 1), 0],
            false => [NO_SLOT, 0, 0, 0],
        })
        .collect();
    let mut put = |at: u64, bytes: &[u8]| {
        arena[at as usize..][..bytes.len()].copy_from_slice(bytes);
    };
    let row_in = |len: u64, salt: u64, lo_hi: (f64, f64)| {
        let mut v = bf16_in((u64::from(m) * len) as usize, seed ^ salt, lo_hi);
        for r in live as usize..m as usize {
            v[r * len as usize..][..len as usize].fill(GDN_PAD);
        }
        v
    };
    let mut x = row_in(cd, 1, (-1.0, 1.0));
    for r in 0..live {
        for kh in 0..GDN_NK {
            let at = (u64::from(r) * cd + u64::from(kh * GDN_HEAD)) as usize;
            if probe == Some((r, kh)) {
                x[at] = 0;
            } else if x[at] == 0 {
                x[at] = 0x3F80;
            }
        }
    }
    put(qkv, &u16_bytes(&x));
    put(z, &u16_bytes(&row_in(vd, 2, (-1.0, 1.0))));
    put(a, &u16_bytes(&row_in(u64::from(nv), 3, (-2.0, 2.0))));
    put(b, &u16_bytes(&row_in(u64::from(nv), 4, (-2.0, 2.0))));
    let seq_bytes: Vec<u8> = rows
        .iter()
        .flatten()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    put(seq, &seq_bytes);
    let step = GatedDeltaNetBf16 {
        qkv: ArenaOffset(qkv),
        z: ArenaOffset(z),
        a: ArenaOffset(a),
        b: ArenaOffset(b),
        bundle: WeightIx(0),
        out: ArenaOffset(out),
        scratch: ArenaOffset(0),
        sequence: ArenaOffset(seq),
        layer: 0,
        rows: m,
        num_k_heads: GDN_NK,
        num_v_heads: nv,
        head_k: GDN_HEAD,
        head_v: GDN_HEAD,
        conv_kernel: GDN_K,
        eps_bits: 1e-6f32.to_bits(),
    };
    let l = step.bundle_layout().expect("the bundle fits");
    let mut bundle = vec![0u8; l.bytes as usize];
    let mut part = |at: u64, v: Vec<f32>| {
        let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        bundle[at as usize..][..bytes.len()].copy_from_slice(&bytes);
    };
    let n = |x: u64| x as usize;
    part(
        l.conv1d,
        f32_inputs(n(cd) * GDN_K as usize, seed ^ 5, (-0.5, 0.5)),
    );
    part(l.a_log, f32_inputs(n(u64::from(nv)), seed ^ 6, (-1.0, 0.5)));
    part(
        l.dt_bias,
        f32_inputs(n(u64::from(nv)), seed ^ 7, (-0.5, 0.5)),
    );
    part(l.norm, f32_inputs(GDN_HEAD as usize, seed ^ 8, (0.5, 1.5)));
    let (ring, state) = gdn_slot_elems(case);
    let mut conv = f32_bytes(ring * GDN_SLOTS as usize, seed ^ 9, 1.0);
    let mut ssm = f32_bytes(state * GDN_SLOTS as usize, seed ^ 10, 0.3);
    for r in rows.iter().filter(|r| r[1] == 1 && r[2] == 1) {
        let poison = GDN_POISON.to_le_bytes();
        for (buf, elems) in [(&mut conv, ring), (&mut ssm, state)] {
            for e in 0..elems {
                buf[4 * (r[0] as usize * elems + e)..][..4].copy_from_slice(&poison);
            }
        }
    }
    GdnWorld {
        arena,
        bundle,
        conv,
        ssm,
        step,
        rows,
    }
}

/// A slot's f32: its conv ring's and its state's.
fn gdn_slot_elems(case: GdnCase) -> (usize, usize) {
    (
        gdn_conv_dim(case) as usize * (GDN_K as usize - 1),
        (case.nv * GDN_HEAD * GDN_HEAD) as usize,
    )
}

/// A world on the device.
struct GdnBufs {
    arena: DeviceBuffer,
    bundle: [DeviceBuffer; 1],
    conv: DeviceBuffer,
    ssm: DeviceBuffer,
    gdn: [(*mut std::ffi::c_void, *mut std::ffi::c_void); 1],
}

impl GdnBufs {
    fn new(device: &CudaDevice, w: &GdnWorld) -> Self {
        let up = |b: &[u8]| DeviceBuffer::upload_bytes(device, b).unwrap();
        let (conv, ssm) = (up(&w.conv), up(&w.ssm));
        let gdn = [(conv.ptr(), ssm.ptr())];
        Self {
            arena: up(&w.arena),
            bundle: [up(&w.bundle)],
            conv,
            ssm,
            gdn,
        }
    }

    fn operands(&self) -> Operands<'_> {
        Operands {
            arena: self.arena.ptr(),
            weights: &self.bundle,
            gdn: &self.gdn,
        }
    }

    /// The arena's, the conv ring's and the state's bytes.
    fn read(&self) -> [Vec<u8>; 3] {
        [&self.arena, &self.conv, &self.ssm].map(|b| u16_bytes(&b.download().unwrap()))
    }
}

/// The legacy `gdn_decode` of each live sequence of `w`, one launch a sequence on its own row, on
/// the default stream, not waited for. The caller's context is current.
fn gdn_legacy_async(case: GdnCase, w: &GdnWorld, b: &GdnBufs) {
    use scratchy_target_cuda::kernels::{GdnDecodeOperands, gdn_decode};
    let g = w.step;
    let l = g.bundle_layout().unwrap();
    let (cd, vd, nv) = (
        gdn_conv_dim(case) as usize,
        (case.nv * GDN_HEAD) as usize,
        case.nv as usize,
    );
    let at = |o: ArenaOffset, bytes: usize| b.arena.ptr().wrapping_byte_add(o.0 as usize + bytes);
    let part = |o: u64| b.bundle[0].ptr().wrapping_byte_add(o as usize).cast_const();
    let (ring, state) = gdn_slot_elems(case);
    for (i, _) in w.rows.iter().enumerate().filter(|(_, r)| r[1] == 1) {
        let o = GdnDecodeOperands {
            qkv: at(g.qkv, 2 * i * cd).cast_const(),
            a: at(g.a, 2 * i * nv).cast_const(),
            b: at(g.b, 2 * i * nv).cast_const(),
            z: at(g.z, 2 * i * vd).cast_const(),
            w: part(l.conv1d),
            a_log: part(l.a_log),
            dt_bias: part(l.dt_bias),
            norm: part(l.norm),
            out: at(g.out, 2 * i * vd),
        };
        // SAFETY: every operand is its row's of the arena, the bundle its parts', the pool
        // `GDN_SLOTS` slots at `gdn_slot_elems`' strides, the sequence row `q_len` 1; null is the
        // default stream.
        unsafe {
            gdn_decode(
                &o,
                (b.conv.ptr(), ring as u64),
                (b.ssm.ptr(), state as u64),
                at(g.sequence, 16 * i).cast_const(),
                (GDN_NK, case.nv, GDN_HEAD, GDN_HEAD, GDN_K),
                (g.scale(), g.eps()),
                std::ptr::null_mut(),
            )
        }
        .expect("the legacy GDN decode");
    }
}

/// One case at bucket `m`, `live` sequences real: the executor's output, conv rings and state
/// against the legacy launches' on the same bytes, byte for byte; each sequence's row, ring and
/// state are then its own m = 1 bits (the legacy launch is one sequence's). Padding rows and every
/// slot no live sequence names are left as they were.
fn gdn_case(device: &CudaDevice, case: GdnCase, m: u32, live: u32) -> bool {
    let w = gdn_world(
        case,
        m,
        live,
        0x6D17 ^ (u64::from(m) << 8) ^ u64::from(case.nv),
        None,
    );
    let step = CudaStep::GdnDecode(w.step);
    let seg = segment(&[step]);
    assert_eq!(seg.steps.len(), 1, "the GDN decode is one megakernel step");
    let theirs = GdnBufs::new(device, &w);
    {
        let _bound = device.bind().unwrap();
        gdn_legacy_async(case, &w, &theirs);
        sync(device);
    }
    let ours = GdnBufs::new(device, &w);
    let dev = DeviceSegment::upload(device, seg, &[step], ours.operands()).expect("upload");
    play(device, &dev, Entry::Executor);
    let (a, b) = (ours.read(), theirs.read());
    let diff = |x: &[u8], y: &[u8]| x.iter().zip(y).filter(|(p, q)| p != q).count();
    let [arena, ring, state] = [0, 1, 2].map(|i| diff(&a[i], &b[i]));
    let [.., out, _, _] = gdn_offsets(case, m);
    let vd = 2 * (case.nv * GDN_HEAD) as usize;
    let pad_written = (live as usize..m as usize)
        .filter(|&r| {
            a[0][out as usize + r * vd..][..vd]
                .iter()
                .any(|&x| x != 0xA5)
        })
        .count();
    let untouched = |got: &[u8], host: &[u8], elems: usize| {
        (0..GDN_SLOTS as usize)
            .filter(|&s| !w.rows.iter().any(|r| r[1] == 1 && r[0] as usize == s))
            .filter(|&s| got[4 * s * elems..][..4 * elems] != host[4 * s * elems..][..4 * elems])
            .count()
    };
    let (re, se) = gdn_slot_elems(case);
    let others = untouched(&a[1], &w.conv, re) + untouched(&a[2], &w.ssm, se);
    let legacy_wrote = b[0][out as usize..][..vd].iter().any(|&x| x != 0xA5);
    let ok = arena + ring + state + pad_written + others == 0 && legacy_wrote;
    println!(
        "EXEC_GDN {} m={m} live={live} arena_bytes_differ {arena} ring_bytes_differ {ring} \
         state_bytes_differ {state} padding_rows_written {pad_written} other_slots_changed \
         {others} {}",
        case.name,
        if ok { "IDENTICAL" } else { "DIFFERS" }
    );
    ok
}

/// The GDN decode (#83 3.4) plays the legacy `gdn_decode`'s bits, a launch a sequence, at every
/// decode bucket of the 27B's and the 35B's geometry: distinct slots, a third of them fresh (their
/// slots poisoned), the others from random state; and a bucket of eight with three live sequences,
/// whose padding sequences are predicated off by their `[NO_SLOT, 0, 0, 0]` rows and write nothing.
#[test]
fn the_gdn_decode_plays_the_legacy_launches_bits_at_every_m() {
    let device = h100();
    let mut failed = 0;
    for case in GDN_CASES {
        for m in BF16_MS {
            failed += usize::from(!gdn_case(&device, case, m, m));
        }
        failed += usize::from(!gdn_case(&device, case, 8, 3));
    }
    assert_eq!(
        failed, 0,
        "every GDN decode bit-identical to the legacy launches"
    );
}

/// Every GDN case at every m, timed by CUDA events in the three cache modes of
/// [`every_decode_bf16_gemv_is_timed_against_its_legacy_launches`], the executor's one launch
/// against the legacy launches (one a sequence), with each one's state rate (every live slot's
/// state read and written; none fresh here).
#[test]
fn every_gdn_decode_is_timed_against_its_legacy_launches() {
    let device = h100();
    let flush_n = 24_576u32;
    let flush_k = 5120u32;
    let flush_w = [weight(flush_n, flush_k, 99, &[])];
    let flush = world(&device, &flush_w, flush_k, 98);
    let flush_step = gemv(0, 0, 2, flush_n, flush_k, None);
    const BIG: usize = 8 << 30;
    let mut big = std::ptr::null_mut();
    {
        let _bound = device.bind().unwrap();
        // SAFETY: an out-pointer to a local; never freed (the test process exits).
        assert_eq!(unsafe { cudaMalloc(&mut big, BIG) }, 0, "cudaMalloc 8 GB");
    }
    for case in GDN_CASES {
        for m in BF16_MS {
            let mut w = gdn_world(case, m, m, 0x71AE, None);
            // No fresh sequence: every tile reads its slot's state.
            for r in &mut w.rows {
                r[2] = 0;
            }
            let [.., seq, _] = gdn_offsets(case, m);
            let seq_bytes: Vec<u8> = w
                .rows
                .iter()
                .flatten()
                .flat_map(|x| x.to_le_bytes())
                .collect();
            w.arena[seq as usize..][..seq_bytes.len()].copy_from_slice(&seq_bytes);
            let step = CudaStep::GdnDecode(w.step);
            let bufs = GdnBufs::new(&device, &w);
            let seg = segment(&[step]);
            let dev =
                DeviceSegment::upload(&device, seg, &[step], bufs.operands()).expect("upload");
            let gb = 2.0 * f64::from(m) * gdn_slot_elems(case).1 as f64 * 4.0 / 1e9;
            let bound = device.bind().unwrap();
            let launch = |entry| unsafe {
                device
                    .executor()
                    .launch(&bound, entry, &dev, std::ptr::null_mut())
                    .expect("the executor's launch")
            };
            for mode in ["warm", "flushed", "decode"] {
                let before = || match mode {
                    "warm" => {}
                    "flushed" => legacy_async(&flush, &flush_step),
                    _ => {
                        // SAFETY: `big` is `BIG` bytes of this device, on the default stream.
                        let r = unsafe { cudaMemsetAsync(big, 0, BIG, std::ptr::null_mut()) };
                        assert_eq!(r, 0, "memset");
                        launch(Entry::NearMiss);
                    }
                };
                let ours = timed(before, || launch(Entry::Executor));
                let theirs = timed(before, || gdn_legacy_async(case, &w, &bufs));
                println!(
                    "EXEC_GDN_TIME {} m={m} {mode} executor_us {ours:.2} legacy_us {theirs:.2} \
                     ratio {:.3} executor_state_GBps {:.0} legacy_state_GBps {:.0}",
                    case.name,
                    ours / theirs,
                    gb / (ours * 1e-6),
                    gb / (theirs * 1e-6)
                );
            }
        }
    }
}

/// The template ABI's near-miss over the GDN decode: tile 5's (the one sequence's key head 5)
/// first q value is +0, so the near-miss's consumer skips that tile's stage releases and its
/// producer's refill waits on a phase that never completes: the hang its own SM reports. The
/// executor plays the same data to the legacy launch's bits.
#[test]
fn the_template_near_miss_catches_a_skipped_arrive_in_the_gdn_decode() {
    let device = h100();
    let case = GDN_CASES[0];
    let w = gdn_world(case, 1, 1, 0x4E4D, Some((0, 5)));
    assert_eq!(w.rows[0][2], 0, "the probed sequence reads its state");
    let step = CudaStep::GdnDecode(w.step);
    let seg = segment(&[step]);
    let near = GdnBufs::new(&device, &w);
    let dev = DeviceSegment::upload(&device, seg, &[step], near.operands()).expect("upload");
    play(&device, &dev, Entry::NearMiss);
    let hit: Vec<usize> = (dev.stalls().unwrap().iter().enumerate())
        .filter(|(_, s)| **s != 0)
        .map(|(sm, _)| sm)
        .collect();
    let sm = (0..PROGRAM_SMS as u32)
        .find(|&sm| sm_run(GDN_NK, sm) == (5, 1))
        .expect("tile 5 runs alone on one SM") as usize;
    println!("EXEC_GDN near-miss stalled SMs {hit:?}");
    assert_eq!(
        hit,
        vec![sm],
        "the skip hangs its own SM's ring, and only it"
    );
    let theirs = GdnBufs::new(&device, &w);
    {
        let _bound = device.bind().unwrap();
        gdn_legacy_async(case, &w, &theirs);
        sync(&device);
    }
    let ours = GdnBufs::new(&device, &w);
    let dev = DeviceSegment::upload(&device, seg, &[step], ours.operands()).expect("upload");
    play(&device, &dev, Entry::Executor);
    assert!(
        ours.read() == theirs.read(),
        "the executor publishes every release whatever the data"
    );
    println!("EXEC_GDN near-miss OBSERVED, executor IDENTICAL");
}
