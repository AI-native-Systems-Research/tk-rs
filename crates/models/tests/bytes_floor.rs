// SPDX-License-Identifier: Apache-2.0
//! THE BYTES FLOOR: per CUDA tape this build compiled, the HBM bytes each step must move at least
//! once, over the H100 SXM's bandwidth, per opcode (#16, phase 0 of #15).
//!
//! Every byte count is a type's: each step's [`CudaStep::extents`], through [`CudaStep::parts`]
//! as `CudaTape::validate` walks them. On top of them this file states only the floor's rules:
//! - a part's read of what an earlier part of its step wrote stays on chip;
//! - a write counts where a later step reads it, or the forward downloads it (the result): a
//!   backward liveness pass over the arena;
//! - a gathered weight counts what its rows touch, not its reach: the embedding's rows, a MoE
//!   bundle's router, and of an expert bank the experts the bucket's `m` rows pick under uniform
//!   routing, `E·(1 − (1 − k/E)^m)`, each the projection's `[n, k]`;
//! - a weight the step reads ([`CudaStep::weights_mut`]) that no part's extents states (a rope
//!   append's head-norm gains) counts whole;
//! - the sorted MoE rows (the MoE scratch's, and their quantized copy in the quant scratch) count
//!   the bucket's `m · top_k` pairs of their padded rows;
//! - KV: e4m3 K and V ([`KV_ELEM_BYTES`]), written for the new rows, read over the chunk (prefill)
//!   or each sequence's [`DECODE_CONTEXT`] (decode; a windowed layer at most its window);
//! - GDN state: f32 conv and ssm state ([`GdnStateLayout`]), read and written back once per
//!   sequence (each decode row its own) and layer.
//!
//! Not modelled: FLOPs, expert-tile padding, the greedy argmax after the tape; the last-row
//! gather counts the tensor it declares, not the one row it moves.
//!
//! It prints one table per tape after a `BYTES_FLOOR` line, writes each step's floor to
//! `CARGO_TARGET_TMPDIR/bytes-floor/<stem>/m<bucket>.csv` (one line per step, in launch order, for
//! `scripts/join.sh`), and asserts that every part states
//! its extents, no touch exceeds its reach, and every loaded weight is read by some step of every
//! tape. It needs no toolchain and no GPU; CI runs it once per FP8 model, as `tape_dump`. To see
//! the tables:
//!
//! ```text
//! cargo test -p scratchy-target-cuda-models --features scratchy-models/qwen3.6-35b-a3b,\
//! scratchy-quantizations/fp8-dynamic-per-channel --test bytes_floor -- --nocapture
//! ```

// The models register through `inventory`; nothing here names one, so link the crate.
extern crate scratchy_target_cuda_models as _;

use std::collections::BTreeMap;
use std::path::PathBuf;

use scratchy_state_decoder_gdn::layout::GdnStateLayout;
use scratchy_target_cuda::registry::{self, CudaModelEntry};
use scratchy_target_cuda::step::{CudaStep, KvUse, MoeWeight, StepExtents, fp8_weight};
use scratchy_target_cuda::tape::{
    ArenaSpan, CUDA_ACT_BYTES, CudaTape, GdnTape, KV_ELEM_BYTES, KvTape,
};

/// HBM bytes per second: the H100 SXM's HBM3 (#4's convention).
const HBM_BYTES_PER_S: f64 = 3.35e12;

/// Each decode sequence's context, in tokens.
const DECODE_CONTEXT: u64 = 1024;

/// `s` as the byte range `[start, end)` of its arena.
fn range(s: ArenaSpan) -> (u64, u64) {
    (s.offset.0, s.offset.0 + s.bytes)
}

/// Byte ranges `[start, end)` of one arena, sorted and disjoint.
#[derive(Clone, Default)]
struct Ranges(Vec<(u64, u64)>);

impl Ranges {
    fn of(s: ArenaSpan) -> Ranges {
        let mut r = Ranges::default();
        r.add(range(s));
        r
    }

    fn add(&mut self, (a, b): (u64, u64)) {
        if a < b {
            self.0.push((a, b));
        }
        self.0.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(self.0.len());
        for &(s, e) in &self.0 {
            match merged.last_mut() {
                Some(last) if s <= last.1 => last.1 = last.1.max(e),
                _ => merged.push((s, e)),
            }
        }
        self.0 = merged;
    }

    fn sub(&mut self, (a, b): (u64, u64)) {
        self.0 = (self.0.iter())
            .flat_map(|&(s, e)| [(s, e.min(a)), (s.max(b), e)])
            .filter(|(s, e)| s < e)
            .collect();
    }

    fn and(&self, other: &Ranges) -> Ranges {
        let mut out = Ranges::default();
        for &(s, e) in &self.0 {
            for &(t, f) in &other.0 {
                out.add((s.max(t), e.min(f)));
            }
        }
        out
    }

    fn bytes(&self) -> u64 {
        self.0.iter().map(|(s, e)| e - s).sum()
    }

    fn covers(&self, s: ArenaSpan) -> bool {
        Ranges::of(s).and(self).bytes() == s.bytes
    }

    fn overlaps(&self, s: ArenaSpan) -> bool {
        Ranges::of(s).and(self).bytes() > 0
    }
}

/// One tape's facts the touch rules read.
struct Cx<'t> {
    tape: &'t CudaTape,
    /// The distinct experts the bucket's rows pick, uniformly: `E·(1 − (1 − k/E)^m)`.
    experts_touched: f64,
    /// The sorted MoE rows' regions, and the share of their padded rows the pairs fill.
    sorted: Ranges,
    fill: f64,
}

impl<'t> Cx<'t> {
    fn of(tape: &'t CudaTape) -> Self {
        let m = f64::from(tape.bucket_m);
        let mut cx = Cx {
            tape,
            experts_touched: 0.0,
            sorted: Ranges::default(),
            fill: 1.0,
        };
        if let Some(moe) = &tape.moe {
            let (e, k) = (f64::from(moe.experts), f64::from(moe.top_k));
            cx.experts_touched = e * (1.0 - (1.0 - k / e).powf(m));
            if let Some(s) = &moe.sort {
                for r in [s.rows, moe.gate, moe.up, moe.act, moe.down] {
                    cx.sorted.add(range(r));
                }
                // A quant write of sorted rows writes them, quantized, into the quant scratch. No
                // other write lands there, so every byte of it is sorted rows too.
                let parts: Vec<(CudaStep, StepExtents)> = (tape.steps.iter())
                    .flat_map(|s| s.parts())
                    .flatten()
                    .filter_map(|p| Some((p, p.extents()?)))
                    .collect();
                let of_sorted = |(p, e): &&(CudaStep, StepExtents)| {
                    matches!(p, CudaStep::ExpertActQuant(_) | CudaStep::QuantRowsFp8(_))
                        && e.reads[0].is_some_and(|x| cx.sorted.covers(x))
                };
                let mut quantized = Ranges::default();
                for (_, e) in parts.iter().filter(of_sorted) {
                    quantized.add(range(e.writes));
                }
                for (p, e) in parts.iter().filter(|pe| !of_sorted(pe)) {
                    for w in std::iter::once(e.writes).chain(e.second_write) {
                        assert!(
                            !quantized.overlaps(w),
                            "{p:?} writes over quantized sorted rows"
                        );
                    }
                }
                for &r in &quantized.0 {
                    cx.sorted.add(r);
                }
                cx.fill = m * k / f64::from(moe.max_tiles * moe.tile_rows);
            }
        }
        cx
    }

    /// `r`'s bytes, the sorted rows' at the pairs' share.
    fn touched(&self, r: &Ranges) -> f64 {
        r.bytes() as f64 - (1.0 - self.fill) * r.and(&self.sorted).bytes() as f64
    }

    /// What `part` reads of its weight when that is less than its reach: the embedding's gathered
    /// rows, a router's bf16 `[experts, hidden]` (byte 0 of a bundle), an expert projection's
    /// `[n, k]` of the experts picked. `None`: all of it.
    fn weight_touch(&self, part: &CudaStep, reach: u64) -> Option<f64> {
        let (weight, (n, k)) = match *part {
            CudaStep::Embed(e) => {
                return Some((reach / u64::from(e.vocab) * u64::from(e.rows)) as f64);
            }
            CudaStep::RouterLogits(r) => {
                let router = u64::from(r.experts) * u64::from(r.hidden) * CUDA_ACT_BYTES;
                return Some(router as f64);
            }
            CudaStep::ExpertGemm(g) => (g.weight, g.n_k()),
            CudaStep::ExpertGemv(g) => (g.gemv.weight, g.gemv.n_k()),
            CudaStep::ExpertGemvTcFp8(g) | CudaStep::ExpertGemvQuantTcFp8(g) => (g.weight, g.n_k()),
            CudaStep::ExpertGateUpTcFp8(t) => (t.fold.gate.weight, t.fold.gate.n_k()),
            _ => return None,
        };
        let one = match weight {
            MoeWeight::Fp8Bundle | MoeWeight::Fp8Own => {
                fp8_weight(n, k)
                    .expect("an expert's fp8 [n, k] fits u64")
                    .bytes
            }
            MoeWeight::Bundle | MoeWeight::Own => u64::from(n) * u64::from(k) * CUDA_ACT_BYTES,
        };
        Some(self.experts_touched * one as f64)
    }
}

/// The KV bytes `part` moves of layer index `layer`.
fn kv_bytes(part: &CudaStep, layer: u32, kv_use: KvUse, kv: &KvTape) -> f64 {
    let class = kv.classes[usize::from(kv.layer_class[layer as usize])];
    // A token's K and V in the layer's pool (`KvTape::pool_layout`).
    let token = 2 * u64::from(class.kv_heads) * u64::from(class.head_dim) * KV_ELEM_BYTES;
    let tokens = match (*part, kv_use) {
        // Each decode row is its own sequence, reading its context (a window's last keys).
        (CudaStep::AttnDecode(d), KvUse::Read) => {
            let keys = class
                .window
                .map_or(DECODE_CONTEXT, |w| DECODE_CONTEXT.min(u64::from(w)));
            u64::from(d.attn.rows) * keys
        }
        // The chunk's K and V, read once.
        (CudaStep::AttnPrefill(a), KvUse::Read) => u64::from(a.rows),
        (CudaStep::RopeAppend(r), KvUse::Write) => u64::from(r.rows),
        _ => panic!("{part:?}: no KV rule for its {kv_use:?}"),
    };
    (tokens * token) as f64
}

/// The GDN state bytes `part` moves.
fn gdn_bytes(part: &CudaStep, g: &GdnTape) -> f64 {
    let l = GdnStateLayout::new(
        1,
        g.num_k_heads,
        g.num_v_heads,
        g.head_k,
        g.head_v,
        g.conv_kernel,
    );
    let slot = (l.conv_elems_per_slot() + l.ssm_elems_per_slot()) * size_of::<f32>();
    let sequences = match *part {
        CudaStep::GdnDecode(d) => d.rows as usize,
        CudaStep::GatedDeltaNet(_) => 1,
        _ => panic!("{part:?}: no GDN state rule"),
    };
    // Read, then written back.
    (2 * sequences * slot) as f64
}

/// One step: the arena it reads from outside itself, every span it writes, and the bytes it
/// moves of weights, KV and GDN state.
#[derive(Default)]
struct Traffic {
    reads: Ranges,
    writes: Ranges,
    weights: f64,
    kv: f64,
    gdn: f64,
}

fn traffic(step: &CudaStep, cx: &Cx, weight_read: &mut [bool]) -> Traffic {
    let mut t = Traffic::default();
    let mut named = Vec::new();
    for part in step.parts().into_iter().flatten() {
        let e = (part.extents()).unwrap_or_else(|| panic!("{part:?}: its extents overflow u64"));
        for r in e.reads.into_iter().flatten() {
            let mut outside = Ranges::of(r);
            for &w in &t.writes.0 {
                outside.sub(w);
            }
            for &o in &outside.0 {
                t.reads.add(o);
            }
        }
        for w in std::iter::once(e.writes).chain(e.second_write) {
            t.writes.add(range(w));
        }
        if let Some(w) = e.weight {
            let touch = cx.weight_touch(&part, w.bytes).unwrap_or(w.bytes as f64);
            assert!(
                touch <= w.bytes as f64,
                "{part:?}: touches {touch} B of {}",
                w.bytes
            );
            t.weights += touch;
            named.push(w.ix);
        }
        if let Some((layer, kv_use)) = e.kv {
            let kv = cx
                .tape
                .kv
                .as_ref()
                .expect("a KV step's tape has a KV cache");
            t.kv += kv_bytes(&part, layer, kv_use, kv);
        }
        if e.gdn.is_some() {
            let g = cx
                .tape
                .gdn
                .as_ref()
                .expect("a GDN step's tape has GDN layers");
            t.gdn += gdn_bytes(&part, g);
        }
    }
    // Every weight the step reads; one no part's extents states counts whole.
    let mut s = *step;
    for ix in s.weights_mut().into_iter().map(|w| *w) {
        if !named.contains(&ix) {
            t.weights += cx.tape.weight_bytes[ix.0 as usize] as f64;
        }
        weight_read[ix.0 as usize] = true;
    }
    t
}

/// An opcode's steps and bytes: weights, activations, KV, GDN state.
#[derive(Default)]
struct Op {
    steps: u32,
    bytes: [f64; 4],
}

impl Op {
    fn add(&mut self, other: &Op) {
        self.steps += other.steps;
        for (a, b) in self.bytes.iter_mut().zip(other.bytes) {
            *a += b;
        }
    }

    fn total(&self) -> f64 {
        self.bytes.iter().sum()
    }
}

/// The tape's steps in launch order, each its opcode and its floor's bytes.
fn floor(tape: &CudaTape) -> Vec<(String, Op)> {
    let cx = Cx::of(tape);
    let mut weight_read = vec![false; tape.weight_bytes.len()];
    let steps: Vec<Traffic> = (tape.steps.iter())
        .map(|s| traffic(s, &cx, &mut weight_read))
        .collect();
    let unread: Vec<usize> = (0..weight_read.len())
        .filter(|&ix| tape.weight_bytes[ix] > 0 && !weight_read[ix])
        .collect();
    assert!(
        unread.is_empty(),
        "m{}: loaded weights no step reads: {unread:?}",
        tape.bucket_m
    );

    let mut live = Ranges::of(tape.result);
    let mut written = vec![0.0; steps.len()];
    for (i, t) in steps.iter().enumerate().rev() {
        written[i] = cx.touched(&t.writes.and(&live));
        for &w in &t.writes.0 {
            live.sub(w);
        }
        for &r in &t.reads.0 {
            live.add(r);
        }
    }

    (tape.steps.iter().zip(&steps).zip(written))
        .map(|((s, t), w)| {
            // Every variant is a tuple variant: its `Debug` starts with its name.
            let name = format!("{s:?}");
            let op = name.split('(').next().unwrap_or(&name).to_owned();
            let step = Op {
                steps: 1,
                bytes: [t.weights, cx.touched(&t.reads) + w, t.kv, t.gdn],
            };
            (op, step)
        })
        .collect()
}

/// Each step's floor, one CSV line per step in launch order, for the nsys join
/// (`scripts/join.sh`): `CARGO_TARGET_TMPDIR/bytes-floor/<stem>/m<bucket>.csv`.
fn write_steps(stem: &str, tape: &CudaTape, steps: &[(String, Op)]) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("bytes-floor")
        .join(stem);
    std::fs::create_dir_all(&dir).expect("the floor directory");
    let mut text = String::from("step,opcode,weights_B,act_B,kv_B,gdn_B,floor_ns\n");
    for (i, (op, o)) in steps.iter().enumerate() {
        let [w, a, kv, g] = o.bytes;
        let ns = o.total() / HBM_BYTES_PER_S * 1e9;
        text += &format!("{i},{op},{w:.0},{a:.0},{kv:.0},{g:.0},{ns:.1}\n");
    }
    let path = dir.join(format!("m{}.csv", tape.bucket_m));
    std::fs::write(path, text).expect("write a floor file");
}

fn print_floor(stem: &str, tape: &CudaTape, steps: &[(String, Op)]) {
    let mut ops: BTreeMap<&str, Op> = BTreeMap::new();
    for (op, o) in steps {
        ops.entry(op.as_str()).or_default().add(o);
    }
    let mut all = Op::default();
    for o in ops.values() {
        all.add(o);
    }
    let us = |b: f64| b / HBM_BYTES_PER_S * 1e6;
    println!(
        "BYTES_FLOOR {stem} m{}: {:.3} GB over {} steps, {:.3} ms at {:.2} TB/s, decode context {}",
        tape.bucket_m,
        all.total() / 1e9,
        all.steps,
        us(all.total()) / 1e3,
        HBM_BYTES_PER_S / 1e12,
        DECODE_CONTEXT,
    );
    println!("| opcode | steps | weights GB | act GB | KV GB | GDN state GB | floor µs | share |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    let mut rows: Vec<(&str, &Op)> = ops.iter().map(|(&k, o)| (k, o)).collect();
    rows.sort_by(|a, b| b.1.total().total_cmp(&a.1.total()));
    for (op, o) in rows.into_iter().chain([("all", &all)]) {
        let [w, a, kv, g] = o.bytes.map(|b| b / 1e9);
        println!(
            "| {op} | {} | {w:.6} | {a:.6} | {kv:.6} | {g:.6} | {:.1} | {:.1}% |",
            o.steps,
            us(o.total()),
            100.0 * o.total() / all.total(),
        );
    }
    println!();
}

#[test]
fn every_cuda_tape_prints_its_bytes_floor() {
    let mut entries: Vec<&CudaModelEntry> = registry::entries().collect();
    entries.sort_by_key(|e| e.stem);
    assert!(!entries.is_empty(), "no CUDA model in this build's scope");
    for e in entries {
        for tape in e.tapes {
            let steps = floor(tape);
            print_floor(e.stem, tape, &steps);
            write_steps(e.stem, tape, &steps);
        }
    }
}

#[test]
fn ranges_merge_cut_and_meet() {
    let mut r = Ranges::default();
    for s in [(30, 40), (0, 10), (5, 20), (20, 20)] {
        r.add(s);
    }
    assert_eq!(r.0, [(0, 20), (30, 40)]);
    r.sub((10, 35));
    assert_eq!(r.0, [(0, 10), (35, 40)]);
    let mut o = Ranges::default();
    o.add((5, 38));
    assert_eq!(r.and(&o).0, [(5, 10), (35, 38)]);
    assert_eq!(r.and(&o).bytes(), 8);
}
