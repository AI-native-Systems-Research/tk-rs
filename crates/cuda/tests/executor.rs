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
use scratchy_target_cuda::program::{MegaSegment, Segment};
use scratchy_target_cuda::runtime::{CudaDevice, DeviceBuffer, DeviceSegment, Entry, Operands};
use scratchy_target_cuda::step::{
    CudaStep, GemmBf16, GemmGroupBf16, GroupMember, QuantRowsFp8, fp8_weight,
};
use scratchy_target_cuda::tape::{ArenaOffset, WeightIx};
use scratchy_target_cuda_compiler::sm_assign::{program, static_program};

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
    let _bound = device.bind().unwrap();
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
    sync(device);
}

fn sync(device: &CudaDevice) {
    let _ = DeviceBuffer::upload_bytes(device, &[0u8; 16]).unwrap();
}

/// `steps`' one megakernel segment, as `#[forward]` emits it.
fn segment(steps: &[CudaStep]) -> &'static MegaSegment {
    let levels: Vec<u32> = (0..steps.len() as u32).collect();
    let built = program(steps, &levels).expect("the compiler builds the program");
    let p = Box::leak(Box::new(static_program(&built)));
    match p.segments {
        [Segment::Mega(m)] => m,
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
    // Tile 5 is SM 5's (64 tiles over 132 SMs, one each, on lane 0).
    println!("EXEC near-miss stalled SMs {hit:?}");
    assert_eq!(
        hit,
        vec![5],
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

#[test]
fn the_executor_is_no_slower_than_the_legacy_b8_on_the_27bs_gate_up() {
    // Recorded, not gated here (#68 gates the per-step time): one launch each, back to back.
    let device = h100();
    let (k, ns) = (5120, [17_408u32, 17_408]);
    let step = group(k, &ns);
    let weights: Vec<Vec<u8>> = (0..2)
        .map(|i| weight(ns[i], k, 9 + i as u64, &[]))
        .collect();
    let w = world(&device, &weights, k, 17);
    let seg = segment(&[step]);
    let dev = DeviceSegment::upload(&device, seg, &[step], w.operands()).expect("upload");
    let time = |f: &dyn Fn()| {
        for _ in 0..10 {
            f();
        }
        let t = Instant::now();
        for _ in 0..100 {
            f();
        }
        t.elapsed().as_secs_f64() * 1e6 / 100.0
    };
    let ours = time(&|| play(&device, &dev, Entry::Executor));
    let theirs = time(&|| legacy(&device, &w, &step));
    println!("EXEC_TIME gate-up executor_us {ours:.1} legacy_us {theirs:.1} (each with a sync)");
}
