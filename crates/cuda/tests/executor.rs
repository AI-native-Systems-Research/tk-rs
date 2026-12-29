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
//! - The folded norm (#85): a one-row norm folded into each tensor-core consumer (a GEMV, a group,
//!   the gate/up pair) at the 27B's, Gemma's and the widest row's columns, against the legacy
//!   `rms_norm_quant_row` + B8 chain bit for bit, its bf16 row where it stores it; each timed.
//!
//! Built only under `nvcc` (`required-features`). No GPU fails rather than skips.

pub mod common {
    pub mod fp8;
    pub mod numerics;
    pub mod watchdog;
}

use std::time::Instant;

use common::fp8::quantize_rows;
use common::numerics::bf16_inputs;
use scratchy_target_cuda::kernels::{self, B8Store};
use scratchy_target_cuda::program::{MegaSegment, PROGRAM_SMS};
use scratchy_target_cuda::runtime::{CudaDevice, DeviceBuffer, DeviceSegment, Entry, Operands};
use scratchy_target_cuda::step::{
    CudaStep, GainConvention, GateUpActBf16, GateUpKernel, GateUpTcFp8, GatedOp, GemmBf16,
    GemmGroupBf16, GemvSplit, GroupMember, NormConsumer, NormKernel, NormTcFp8, QuantRowsFp8,
    RmsNormBf16, RmsNormQuantFp8, fp8_weight,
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

/// The folded norm's slots (`MLP_SLOT` apart): the norm's input row, its bf16 `y`, its
/// quantization (the legacy chain's), the GEMV's outputs, the legacy pair's f32 rows.
const NORM_X: u64 = 0;
const NORM_Y: u64 = 1;
const NORM_Q: u64 = 2;
const NORM_OUT: u64 = 3;
const NORM_F32: u64 = 6;
/// The legacy act's quantization (its bytes, then its scale half a slot on), which nothing
/// compares.
const NORM_ACT_Q: u64 = 8;
const NORM_SLOTS: u64 = 9;

/// One folded-norm case: the norm's columns and gain convention, the GEMV it folds into and
/// whether it stores its bf16 row.
struct NormCase {
    name: &'static str,
    cols: u32,
    convention: GainConvention,
    consumer: fn(u32) -> CudaStep,
    writes_y: bool,
}

fn norm_at(s: u64) -> ArenaOffset {
    ArenaOffset(s * MLP_SLOT)
}

/// The norm of `cols` columns as the decode lowering emits it, its quantization at `NORM_Q`.
fn norm_quant(cols: u32, convention: GainConvention) -> RmsNormQuantFp8 {
    RmsNormQuantFp8 {
        norm: RmsNormBf16 {
            x: norm_at(NORM_X),
            gain: WeightIx(0),
            y: norm_at(NORM_Y),
            rows: 1,
            cols,
            eps_bits: 1e-6f32.to_bits(),
            convention,
            kernel: NormKernel::Row,
        },
        q: norm_at(NORM_Q),
    }
}

/// The 27B's and Gemma's consumers, reading the quantization.
fn norm_gemv(k: u32) -> CudaStep {
    CudaStep::GemvTcFp8(GemmBf16 {
        a: norm_at(NORM_Q),
        b: WeightIx(1),
        c: norm_at(NORM_OUT),
        m: 1,
        n: 6144,
        k,
        residual: None,
    })
}

fn norm_group(k: u32) -> CudaStep {
    let m = |i: u32, n| GroupMember {
        b: WeightIx(1 + i),
        c: norm_at(NORM_OUT + u64::from(i)),
        n,
    };
    CudaStep::GemvGroupTcFp8(GemmGroupBf16 {
        a: norm_at(NORM_Q),
        m: 1,
        k,
        first: m(0, 4096),
        second: m(1, 2048),
        third: Some(m(2, 2048)),
    })
}

fn norm_gate_up(k: u32) -> CudaStep {
    let proj = |b, c| GemmBf16 {
        a: norm_at(NORM_Q),
        b: WeightIx(b),
        c: norm_at(c),
        m: 1,
        n: 17_408,
        k,
        residual: None,
    };
    CudaStep::GateUpTcFp8(GateUpTcFp8 {
        fold: GateUpActBf16 {
            gate: proj(1, NORM_F32),
            up: proj(2, NORM_F32 + 1),
            out: norm_at(NORM_OUT),
            kernel: GateUpKernel::GemvFp8(GemvSplit { splits: 1 }),
            act: GatedOp::Silu,
        },
    })
}

/// The consumer's weights, `(n, k)` each in member order.
fn norm_weights(step: &CudaStep) -> Vec<(u32, u32)> {
    match *step {
        CudaStep::GemvTcFp8(g) => vec![(g.n, g.k)],
        CudaStep::GemvGroupTcFp8(g) => (g.members().iter().flatten()).map(|m| (m.n, g.k)).collect(),
        CudaStep::GateUpTcFp8(t) => vec![(t.fold.gate.n, t.fold.gate.k); 2],
        _ => unreachable!("a tensor-core consumer"),
    }
}

/// The consumer's outputs `(arena byte, bytes)`: a pair's act, or each member's.
fn norm_outputs(step: &CudaStep) -> Vec<(u64, usize)> {
    match *step {
        CudaStep::GateUpTcFp8(t) => vec![(t.fold.out.0, 2 * t.fold.gate.n as usize)],
        s => outputs(&s),
    }
}

/// The norm's world: the arena (poisoned 0xA5) with the norm's input row, the gain (bf16, about
/// ±1, so `offset + gain` spans both conventions' range) then the consumer's weights.
fn norm_world(device: &CudaDevice, case: &NormCase, seed: u64) -> World {
    let mut arena = vec![0xA5u8; (NORM_SLOTS * MLP_SLOT) as usize];
    let x = bf16_inputs(case.cols as usize, seed);
    for (i, v) in x.iter().enumerate() {
        arena[2 * i..][..2].copy_from_slice(&v.to_le_bytes());
    }
    let gain: Vec<u8> = (bf16_inputs(case.cols as usize, seed ^ 0x6A1).iter())
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let consumer = (case.consumer)(case.cols);
    let mut weights = vec![gain];
    for (i, (n, k)) in norm_weights(&consumer).into_iter().enumerate() {
        weights.push(weight(n, k, 0x4E0 ^ i as u64, &[]));
    }
    World {
        arena: DeviceBuffer::upload_bytes(device, &arena).unwrap(),
        weights: (weights.iter())
            .map(|w| DeviceBuffer::upload_bytes(device, w).unwrap())
            .collect(),
    }
}

/// The legacy chain: `rms_norm_quant_row` into `y` and the quantization, then the consumer's
/// legacy launches from the quantization. On the legacy default stream, not waited for.
fn norm_legacy_async(w: &World, norm: &RmsNormQuantFp8, consumer: &CudaStep) {
    let off = |a: ArenaOffset| w.arena.ptr().wrapping_byte_add(a.0 as usize);
    let n = norm.norm;
    let scale = norm.quant_write().scale_at().unwrap();
    // SAFETY: every pointer is the arena's or a weight's, each slot wider than its operand.
    unsafe {
        kernels::rms_norm_quant_row(
            (
                off(n.x).cast_const(),
                std::ptr::null(),
                w.weights[0].ptr().cast_const(),
            ),
            (off(n.y), std::ptr::null_mut()),
            Some((off(norm.q), off(ArenaOffset(norm.q.0 + scale)))),
            (1, n.cols),
            (0, n.eps(), n.convention.offset()),
            std::ptr::null_mut(),
        )
        .expect("the legacy norm");
    }
    match *consumer {
        CudaStep::GateUpTcFp8(t) => {
            let (g, u) = (t.fold.gate, t.fold.up);
            let weight = |b: WeightIx, n: u32, k: u32| {
                let p = w.weights[b.0 as usize].ptr();
                let at = fp8_weight(n, k).unwrap().scale as usize;
                (p.cast_const(), p.wrapping_byte_add(at).cast_const())
            };
            let (gate, up) = (off(g.c), off(u.c));
            // SAFETY: as above; the worker's legacy gate/up arms (f32 rows, then the act).
            unsafe {
                kernels::gemv_fp8_b8(
                    (
                        off(g.a).cast_const(),
                        off(ArenaOffset(g.a.0 + scale)).cast_const(),
                        1,
                    ),
                    &[
                        (weight(g.b, g.n, g.k), gate, g.n),
                        (weight(u.b, u.n, u.k), up, u.n),
                    ],
                    g.k,
                    (1, 1, None),
                    B8Store::F32,
                    std::ptr::null_mut(),
                )
                .expect("the legacy gate/up");
                kernels::act_quant_fp8(
                    (gate.cast_const(), up.cast_const()),
                    (
                        off(norm_at(NORM_ACT_Q)),
                        off(ArenaOffset(norm_at(NORM_ACT_Q).0 + MLP_SLOT / 2)),
                        off(t.fold.out),
                    ),
                    (1, g.n),
                    t.fold.act.code(),
                    std::ptr::null_mut(),
                )
                .expect("the legacy act");
            }
        }
        s => legacy_async(w, &s),
    }
}

const NORM_CASES: [NormCase; 5] = [
    NormCase {
        name: "27b qkvz group",
        cols: 5120,
        convention: GainConvention::OnePlusScale,
        consumer: |k| match norm_group(k) {
            CudaStep::GemvGroupTcFp8(g) => CudaStep::GemvGroupTcFp8(GemmGroupBf16 {
                first: GroupMember {
                    n: 10_240,
                    ..g.first
                },
                second: GroupMember {
                    n: 6144,
                    ..g.second
                },
                third: None,
                ..g
            }),
            _ => unreachable!(),
        },
        writes_y: true,
    },
    NormCase {
        name: "27b gate/up",
        cols: 5120,
        convention: GainConvention::OnePlusScale,
        consumer: norm_gate_up,
        writes_y: false,
    },
    NormCase {
        name: "27b gemv",
        cols: 5120,
        convention: GainConvention::OnePlusScale,
        consumer: norm_gemv,
        writes_y: false,
    },
    NormCase {
        name: "gemma qkv group",
        cols: 2816,
        convention: GainConvention::Scale,
        consumer: norm_group,
        writes_y: false,
    },
    NormCase {
        name: "widest row gemv",
        cols: 8192,
        convention: GainConvention::Scale,
        consumer: norm_gemv,
        writes_y: true,
    },
];

/// The folded norm (#85): the norm folded into each consumer, one megakernel step, against the
/// legacy `rms_norm_quant_row` + B8 chain on the same row, bit for bit: the consumer's outputs,
/// and the bf16 `y` where the fold stores it (else left as poisoned). Three launches, the last
/// read; then the step timed against the chain and against its consumer alone in the executor, in
/// each cache mode.
#[test]
fn the_folded_norm_plays_the_legacy_norm_and_gemvs_bits() {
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
    let mut failed = 0;
    for case in &NORM_CASES {
        let norm = norm_quant(case.cols, case.convention);
        let consumer = (case.consumer)(case.cols);
        let folded = NormTcFp8 {
            norm: norm.norm,
            writes_y: case.writes_y,
            consumer: NormConsumer::of(consumer, norm.norm.x).unwrap(),
        };
        assert!(folded.folds(), "{}", case.name);
        let steps = [CudaStep::NormTcFp8(folded)];
        let seg = segment(&steps);
        let theirs = norm_world(&device, case, 51);
        {
            let _bound = device.bind().unwrap();
            norm_legacy_async(&theirs, &norm, &consumer);
            sync(&device);
        }
        let ours = norm_world(&device, case, 51);
        let dev = DeviceSegment::upload(&device, seg, &steps, ours.operands()).expect("upload");
        for _ in 0..3 {
            play(&device, &dev, Entry::Executor);
        }
        let mut line = format!("EXEC_NORM {}", case.name);
        let mut ok = true;
        let y_bytes = 2 * case.cols as usize;
        let y = ours.read(NORM_Y * MLP_SLOT, y_bytes);
        if case.writes_y {
            let diff = (y.iter().zip(&theirs.read(NORM_Y * MLP_SLOT, y_bytes)))
                .filter(|(a, b)| a != b)
                .count();
            ok &= diff == 0;
            line += &format!(" y {diff}");
        } else {
            assert!(y.iter().all(|&b| b == 0xA5), "{}: no y stored", case.name);
        }
        for (at, len) in norm_outputs(&consumer) {
            let (a, b) = (ours.read(at, len), theirs.read(at, len));
            assert!(
                b.iter().any(|&x| x != 0xA5),
                "{}: the legacy chain wrote",
                case.name
            );
            let diff = a.iter().zip(&b).filter(|(x, y)| x != y).count();
            ok &= diff == 0;
            line += &format!(" out@{} {diff}", at / MLP_SLOT);
        }
        println!(
            "{line} bytes differ: {}",
            if ok { "IDENTICAL" } else { "DIFFERS" }
        );
        failed += u32::from(!ok);
        // The consumer alone in the executor, over the legacy chain's quantization: what the fold
        // adds is the folded step's time past it.
        let alone = DeviceSegment::upload(
            &device,
            segment(&[consumer]),
            &[consumer],
            theirs.operands(),
        )
        .expect("upload");
        let bound = device.bind().unwrap();
        let launch = |seg: &DeviceSegment| unsafe {
            device
                .executor()
                .launch(&bound, Entry::Executor, seg, std::ptr::null_mut())
                .expect("the executor's launch")
        };
        // Each cache mode: warm (back to back); L2 flushed (a 125 MB legacy GEMV first); decode's
        // (an 8 GB write past L2 and the TLB's reach, then other code: the near-miss entry, which
        // evicts the executor's instructions), which #69 found predicts the graph.
        for mode in ["warm", "flushed", "decode"] {
            let before = || match mode {
                "warm" => {}
                "flushed" => legacy_async(&flush, &flush_step),
                _ => unsafe {
                    assert_eq!(
                        cudaMemsetAsync(big, 0, BIG, std::ptr::null_mut()),
                        0,
                        "memset"
                    );
                    device
                        .executor()
                        .launch(&bound, Entry::NearMiss, &alone, std::ptr::null_mut())
                        .expect("the near-miss launch");
                },
            };
            let t_ours = timed(before, || launch(&dev));
            let t_alone = timed(before, || launch(&alone));
            // SCRATCH: one more launch each, then each SM's stamp spans (median over SMs that
            // played): entry -> after prologue -> 1st stage landed -> 1st stage done -> K loop
            // done -> epilogue done.
            for (what, seg) in [("fold", &dev), ("alone", &alone)] {
                before();
                launch(seg);
                sync(&device);
                let st = seg.stamps().unwrap();
                let mut spans = vec![Vec::new(); 10];
                for sm in 0..PROGRAM_SMS {
                    let w = &st[16 * sm..16 * sm + 6];
                    if w[0] == 0 || w[5] == 0 {
                        continue;
                    }
                    for i in 0..5 {
                        spans[i].push(f64::from(w[i + 1].wrapping_sub(w[i])) / 1e3);
                    }
                    // Inside the prologue: prefetch, pass 1, barrier, reduce+rsqrt, pass 2.
                    let p = &st[16 * sm..16 * sm + 16];
                    if p[6] != 0 {
                        let marks = [p[0], p[6], p[7], p[8], p[9], p[10]];
                        for i in 0..5 {
                            spans[5 + i].push(f64::from(marks[i + 1].wrapping_sub(marks[i])) / 1e3);
                        }
                    }
                }
                let med: Vec<String> = (spans.iter_mut())
                    .map(|v| {
                        v.sort_by(f64::total_cmp);
                        format!("{:.2}", v.get(v.len() / 2).copied().unwrap_or(0.0))
                    })
                    .collect();
                println!(
                    "SCRATCH_STAMPS {} {mode} {what} sms {} prologue/first-wait/first-stage/rest/epilogue | prefetch/pass1/barrier/reduce/pass2 {}",
                    case.name,
                    spans[0].len(),
                    med.join(" ")
                );
            }
            let t_theirs = timed(before, || norm_legacy_async(&theirs, &norm, &consumer));
            println!(
                "EXEC_NORM_TIME {} {mode} executor_us {t_ours:.2} gemv_alone_us {t_alone:.2} \
                 legacy_us {t_theirs:.2} fold_us {:.2} ratio {:.3}",
                case.name,
                t_ours - t_alone,
                t_ours / t_theirs
            );
        }
    }
    assert_eq!(
        failed, 0,
        "every folded norm bit-identical to the legacy chain"
    );
}
