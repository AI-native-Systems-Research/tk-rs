// SPDX-License-Identifier: Apache-2.0
//! The attention gate split folded into its q/k/v group's store (#83 3.4,
//! `canonical::fold_gate_splits`): the match at both Qwen models' shapes and at every bucket size a
//! megakernel group plays, and every near-miss of its one shape predicate. No toolchain and no GPU.

use scratchy_target_cuda::program::template_of;
use scratchy_target_cuda::step::{
    CudaStep, GateSplitBf16, GateSplitStore, GemmGroupBf16, GemvGroupBf16, GemvGroupSplitTcFp8,
    GroupMember, NormKernel, RmsNormBf16,
};
use scratchy_target_cuda::tape::{ArenaOffset, WeightIx};
use scratchy_target_cuda::template::HeadSplit;
use scratchy_target_cuda_compiler::canonical::fold_gate_splits;
use scratchy_target_cuda_compiler::sm_assign::program;

/// A fixture's arena slots, by number: 2 MiB apart, wider than any operand at 64 rows.
const SLOT: u64 = 1 << 21;
const QG: u64 = 2;
const K: u64 = 3;
const V: u64 = 4;
const Q: u64 = 5;
const GATE: u64 = 6;
const OTHER: u64 = 7;

const fn at(slot: u64) -> ArenaOffset {
    ArenaOffset(slot * SLOT)
}

/// A q/k/v layer's shape: the hidden it reads, its heads' `head_dim`, the q+gate rows (two
/// `head_dim`s a head) and the k and v rows.
#[derive(Clone, Copy)]
struct Qkv {
    name: &'static str,
    k: u32,
    qg: u32,
    kv: u32,
}

/// The 27B's (24 heads) and the 35B's (16 heads), each at head dim 256.
const SHAPES: [Qkv; 2] = [
    Qkv {
        name: "27b",
        k: 5120,
        qg: 12_288,
        kv: 1024,
    },
    Qkv {
        name: "35b",
        k: 2048,
        qg: 8192,
        kv: 512,
    },
];

const HEAD_DIM: u32 = 256;

/// The q/k/v group at `m` rows, its q+gate member writing `qg`.
fn group(s: Qkv, m: u32) -> GemmGroupBf16 {
    let member = |b: u32, c: u64, n: u32| GroupMember {
        b: WeightIx(b),
        c: at(c),
        n,
    };
    GemmGroupBf16 {
        a: at(0),
        m,
        k: s.k,
        first: member(0, QG, s.qg),
        second: member(1, K, s.kv),
        third: Some(member(2, V, s.kv)),
    }
}

/// The split of the group's q+gate into the query and the gate, as the lowering emits it.
fn split(s: Qkv, m: u32) -> GateSplitBf16 {
    GateSplitBf16 {
        qg: at(QG),
        q: at(Q),
        gate: at(GATE),
        rows: m,
        half_cols: s.qg / 2,
        head_dim: HEAD_DIM,
    }
}

/// A norm of the query, the split's reader on the decode tape (Qwen's q head norm).
fn q_norm(x: u64, m: u32, cols: u32) -> CudaStep {
    CudaStep::RmsNorm(RmsNormBf16 {
        x: at(x),
        gain: WeightIx(9),
        y: at(OTHER),
        rows: m,
        cols,
        eps_bits: 1e-6f32.to_bits(),
        convention: scratchy_target_cuda::step::GainConvention::OnePlusScale,
        kernel: NormKernel::of(m, cols),
    })
}

fn fold(steps: &[CudaStep]) -> Vec<CudaStep> {
    let levels = (0..steps.len() as u32).collect();
    let (out, levels) = fold_gate_splits(steps.to_vec(), levels);
    assert_eq!(out.len(), levels.len(), "a level a step");
    out
}

/// Whether `steps` folds: the group and the split became one step, the rest unchanged.
fn folds(steps: &[CudaStep]) -> bool {
    let out = fold(steps);
    match out.len() + 1 == steps.len() {
        true => {
            assert_eq!(
                &out[1..],
                &steps[2..],
                "the steps after the fold are as they were"
            );
            true
        }
        false => {
            assert_eq!(out, steps, "a near-miss leaves every step as it was");
            false
        }
    }
}

#[test]
fn the_qkv_groups_split_folds_into_its_store_at_every_bucket() {
    for s in SHAPES {
        for m in [1, 8, 16, 32, 64] {
            let g = group(s, m);
            let steps = [
                CudaStep::GemvGroupTcFp8(g),
                CudaStep::GateSplit(split(s, m)),
                q_norm(Q, m, s.qg / 2),
            ];
            let out = fold(&steps);
            let want = CudaStep::GemvGroupSplitTcFp8(GemvGroupSplitTcFp8 {
                group: g,
                split: GateSplitStore {
                    member: 0,
                    q: at(Q),
                    gate: at(GATE),
                    head_dim: HEAD_DIM,
                },
            });
            assert_eq!(out, [want, steps[2]], "{} m={m}", s.name);
            // The same template, tiles and stages as the group: a store permutation.
            assert_eq!(
                template_of(&out[0]),
                template_of(&steps[0]),
                "{} m={m}",
                s.name
            );
            // Its parts: the split member writes the query and the gate, the others their own.
            let parts = out[0].parts();
            let e0 = parts[0].and_then(|p| p.extents()).unwrap();
            let half = 2 * u64::from(m) * u64::from(s.qg / 2);
            assert_eq!(
                (e0.writes.offset, e0.writes.bytes),
                (at(Q), half),
                "{} m={m}",
                s.name
            );
            assert_eq!(
                e0.second_write.map(|w| (w.offset, w.bytes)),
                Some((at(GATE), half))
            );
            for (i, c) in [(1, K), (2, V)] {
                let e = parts[i].and_then(|p| p.extents()).unwrap();
                assert_eq!(e.writes.offset, at(c), "{} m={m} member {i}", s.name);
            }
            // And the program builds: one segment, its one step.
            let built = program(&out[..1], &[0]).expect("the folded group's program");
            assert_eq!(built.len(), 1, "{} m={m}", s.name);
        }
    }
}

#[test]
fn the_split_member_may_be_any_member() {
    let s = SHAPES[0];
    let mut g = group(s, 1);
    (g.first, g.second) = (g.second, g.first);
    let steps = [
        CudaStep::GemvGroupTcFp8(g),
        CudaStep::GateSplit(split(s, 1)),
    ];
    let out = fold(&steps);
    let [CudaStep::GemvGroupSplitTcFp8(t)] = out[..] else {
        panic!("folds: {out:?}");
    };
    assert_eq!(t.split.member, 1);
}

#[test]
fn a_later_step_may_read_qg_once_a_step_rewrote_it() {
    let s = SHAPES[0];
    let steps = [
        CudaStep::GemvGroupTcFp8(group(s, 1)),
        CudaStep::GateSplit(split(s, 1)),
        // Writes all of `qg` (a norm of its `[24, 512]` rows into it) before the reader.
        CudaStep::RmsNorm(RmsNormBf16 {
            y: at(QG),
            ..match q_norm(OTHER, 1, s.qg) {
                CudaStep::RmsNorm(n) => n,
                _ => unreachable!(),
            }
        }),
        q_norm(QG, 1, s.qg),
    ];
    assert!(folds(&steps));
}

#[test]
fn a_split_whose_qg_another_step_reads_stays() {
    let s = SHAPES[0];
    let steps = [
        CudaStep::GemvGroupTcFp8(group(s, 1)),
        CudaStep::GateSplit(split(s, 1)),
        q_norm(Q, 1, s.qg / 2),
        q_norm(QG, 1, s.qg),
    ];
    assert!(!folds(&steps));
}

#[test]
fn a_split_of_no_members_output_stays() {
    let s = SHAPES[0];
    for qg in [OTHER, K] {
        let steps = [
            CudaStep::GemvGroupTcFp8(group(s, 1)),
            CudaStep::GateSplit(GateSplitBf16 {
                qg: at(qg),
                ..split(s, 1)
            }),
        ];
        assert!(!folds(&steps), "qg at slot {qg}");
    }
}

#[test]
fn a_split_of_other_rows_than_the_groups_stays() {
    let s = SHAPES[0];
    for (m, rows) in [(1, 2), (8, 1), (16, 8)] {
        let steps = [
            CudaStep::GemvGroupTcFp8(group(s, m)),
            CudaStep::GateSplit(GateSplitBf16 {
                rows,
                ..split(s, m)
            }),
        ];
        assert!(!folds(&steps), "m={m} rows={rows}");
    }
}

#[test]
fn a_split_of_other_columns_than_the_members_stays() {
    let s = SHAPES[0];
    for half_cols in [s.qg / 2 - 256, s.qg / 2 + 256, s.qg] {
        let steps = [
            CudaStep::GemvGroupTcFp8(group(s, 1)),
            CudaStep::GateSplit(GateSplitBf16 {
                half_cols,
                ..split(s, 1)
            }),
        ];
        assert!(!folds(&steps), "half_cols={half_cols}");
    }
}

#[test]
fn a_split_whose_head_dim_is_not_whole_tiles_stays() {
    // 96 does not divide a tile's 64 rows nor they it; 32 splits a tile between a query and a
    // gate; 0 is no head. Each over a q+gate of whole heads, so the head dim alone refuses.
    for head_dim in [96u32, 32, 0] {
        assert!(!HeadSplit { head_dim }.takes(12_288), "{head_dim}");
        let s = SHAPES[0];
        let steps = [
            CudaStep::GemvGroupTcFp8(group(s, 1)),
            CudaStep::GateSplit(GateSplitBf16 {
                head_dim,
                ..split(s, 1)
            }),
        ];
        assert!(!folds(&steps), "head_dim={head_dim}");
    }
    // A head dim of whole tiles takes: 64 and 128, each over whole heads.
    for head_dim in [64u32, 128] {
        let s = SHAPES[0];
        let steps = [
            CudaStep::GemvGroupTcFp8(group(s, 1)),
            CudaStep::GateSplit(GateSplitBf16 {
                head_dim,
                ..split(s, 1)
            }),
        ];
        assert!(folds(&steps), "head_dim={head_dim}");
    }
}

#[test]
fn a_split_after_a_legacy_producer_stays() {
    let s = SHAPES[0];
    let g = group(s, 1);
    let prefill = group(s, 512);
    for (what, producer, m) in [
        // The CUDA-core one-row group (no tensor cores), the prefill's fp8 GEMM group, the bf16
        // megakernel group (not the fp8 group's store).
        (
            "GemvGroupFp8",
            CudaStep::GemvGroupFp8(GemvGroupBf16::of(g)),
            1,
        ),
        ("GemmGroupFp8", CudaStep::GemmGroupFp8(prefill), 512),
        ("GemvGroup", CudaStep::GemvGroup(g), 1),
    ] {
        let steps = [producer, CudaStep::GateSplit(split(s, m))];
        assert!(!folds(&steps), "{what}");
    }
}

#[test]
fn a_split_not_right_after_its_group_stays() {
    let s = SHAPES[0];
    let steps = [
        CudaStep::GemvGroupTcFp8(group(s, 1)),
        q_norm(K, 1, s.kv),
        CudaStep::GateSplit(split(s, 1)),
    ];
    assert!(!folds(&steps));
}

#[test]
fn a_split_writing_over_the_groups_operands_stays() {
    let s = SHAPES[0];
    // The query over the group's input, the gate over its k member's output.
    for (q, gate) in [(0, GATE), (Q, K)] {
        let steps = [
            CudaStep::GemvGroupTcFp8(group(s, 1)),
            CudaStep::GateSplit(GateSplitBf16 {
                q: at(q),
                gate: at(gate),
                ..split(s, 1)
            }),
        ];
        assert!(!folds(&steps), "q at {q}, gate at {gate}");
    }
}
