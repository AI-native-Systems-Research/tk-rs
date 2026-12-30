// SPDX-License-Identifier: Apache-2.0
//! Stage 4's fixtures (#63): the segment rule, the partition by B8's shape, the assignment's
//! balance, and the counters, each with its near-misses. No toolchain and no GPU.

use scratchy_target_cuda::executor::{FOLD_LANDING, amax_parts};
use scratchy_target_cuda::machine::WarpRole;
use scratchy_target_cuda::program::{Entry, PROGRAM_SMS, SyncOp, Template};
use scratchy_target_cuda::step::{
    CudaStep, ExpertGateUpActBf16, ExpertGateUpTcFp8, ExpertGemvBf16, ExpertProjection,
    GateUpActBf16, GateUpKernel, GateUpTcFp8, GatedOp, GemmBf16, GemmGroupBf16, GemvSplit,
    GroupMember, MoeWeight, PairRows, QuantRowsFp8, RmsNormBf16, act_quant_fold_takes,
};
use scratchy_target_cuda::tape::{ArenaOffset, WeightIx};
use scratchy_target_cuda::template::{ACT_QUANT, B8, B8_WIDE};
use scratchy_target_cuda_compiler::canonical::fold_act_quants;
use scratchy_target_cuda_compiler::sm_assign::{
    BuiltMega, BuiltSegment, Ported, ProgramError, program, sm_run, template_of,
};

const SMS: u32 = PROGRAM_SMS as u32;
/// A fixture's arena slots, by number: 64 KiB apart, wider than any operand here.
const SLOT: u64 = 1 << 16;

/// A B8 GEMV of `n` rows over `k`, reading `a` and writing `c`.
fn gemv(a: u64, c: u64, n: u32, k: u32) -> CudaStep {
    CudaStep::GemvTcFp8(GemmBf16 {
        a: ArenaOffset(a * SLOT),
        b: WeightIx(0),
        c: ArenaOffset(c * SLOT),
        m: 1,
        n,
        k,
        residual: None,
    })
}

/// [`gemv`] over `m` activation rows.
fn gemv_m(m: u32, n: u32, k: u32) -> CudaStep {
    match gemv(0, 1, n, k) {
        CudaStep::GemvTcFp8(g) => CudaStep::GemvTcFp8(GemmBf16 { m, ..g }),
        _ => unreachable!(),
    }
}

/// The MLP's slots: 4 MiB apart, wider than any of its operands at 64 rows.
const MLP_SLOT: u64 = 1 << 22;

/// The MLP's gate/up pair of `n` columns over `k`, `m` rows, writing MLP slot 1.
fn gate_up(m: u32, n: u32, k: u32) -> GateUpTcFp8 {
    let proj = |b| GemmBf16 {
        a: ArenaOffset(0),
        b: WeightIx(b),
        c: ArenaOffset(MLP_SLOT),
        m,
        n,
        k,
        residual: None,
    };
    GateUpTcFp8 {
        fold: GateUpActBf16 {
            gate: proj(0),
            up: proj(1),
            out: ArenaOffset(MLP_SLOT),
            kernel: GateUpKernel::GemvFp8(GemvSplit { splits: 1 }),
            act: GatedOp::Silu,
        },
    }
}

/// A legacy step: a norm.
fn norm(x: u64, out: u64) -> CudaStep {
    CudaStep::RmsNorm(RmsNormBf16 {
        x: ArenaOffset(x * SLOT),
        gain: WeightIx(1),
        y: ArenaOffset(out * SLOT),
        rows: 1,
        cols: 5120,
        eps_bits: 1e-6f32.to_bits(),
        convention: scratchy_target_cuda::step::GainConvention::Scale,
        kernel: scratchy_target_cuda::step::NormKernel::Row,
    })
}

/// Every step at its tape position's level: the levels a chain has.
fn flat(steps: &[CudaStep]) -> Vec<u32> {
    (0..steps.len() as u32).collect()
}

fn megas(segments: &[BuiltSegment]) -> Vec<&BuiltMega> {
    (segments.iter())
        .filter_map(|s| match s {
            BuiltSegment::Mega(m) => Some(m),
            BuiltSegment::Legacy { .. } => None,
        })
        .collect()
}

#[test]
fn b8_steps_are_ported_by_opcode_and_tiled_by_b8s_shape() {
    assert_eq!(
        template_of(&gemv(0, 1, 17_408, 5120)),
        Some(Ported {
            template: Template::GemvTcNarrow,
            tiles: B8.tiles(17_408),
            stages: B8.k_steps(5120),
        })
    );
    let group = CudaStep::GemvGroupTcFp8(GemmGroupBf16 {
        a: ArenaOffset(0),
        m: 1,
        k: 5120,
        first: GroupMember {
            b: WeightIx(0),
            c: ArenaOffset(8192),
            n: 6144,
        },
        second: GroupMember {
            b: WeightIx(1),
            c: ArenaOffset(65536),
            n: 1024,
        },
        third: Some(GroupMember {
            b: WeightIx(2),
            c: ArenaOffset(131072),
            n: 1024,
        }),
    });
    assert_eq!(
        template_of(&group).map(|p| (p.template, p.tiles, p.stages)),
        Some((Template::GemvTcNarrow, 96 + 16 + 16, 20))
    );
}

#[test]
fn a_ring_step_takes_b8s_box_to_32_rows_and_the_wide_box_past_them() {
    // The match: a block of the box's rows a weight stream, the box by `m` alone; B8's narrow
    // epilogue through 8 rows, the full one from 9 (the near-miss).
    for (m, template, blocks) in [
        (1, Template::GemvTcNarrow, 1),
        (8, Template::GemvTcNarrow, 1),
        (9, Template::GemvTc, 1),
        (32, Template::GemvTc, 1),
        (33, Template::GemvTcWide, 1),
        (64, Template::GemvTcWide, 1),
        (65, Template::GemvTcWide, 2),
    ] {
        let shape = if template != Template::GemvTcWide {
            B8
        } else {
            B8_WIDE
        };
        assert_eq!(
            template_of(&gemv_m(m, 5120, 17_408)),
            Some(Ported {
                template,
                tiles: B8.tiles(5120) * blocks,
                stages: shape.k_steps(17_408),
            }),
            "m={m}"
        );
    }
    // The pair: 32 output columns a tile, its gate's and up's rows; the same box rule.
    for (m, template) in [
        (1, Template::GateUpTcNarrow),
        (8, Template::GateUpTcNarrow),
        (9, Template::GateUpTc),
        (32, Template::GateUpTc),
    ]
    .into_iter()
    .chain([(33, Template::GateUpTcWide), (64, Template::GateUpTcWide)])
    {
        let p = template_of(&CudaStep::GateUpTcFp8(gate_up(m, 17_408, 5120))).unwrap();
        assert_eq!((p.template, p.tiles), (template, 17_408 / 32), "m={m}");
        assert_eq!(p.stages, template.shape().unwrap().k_steps(5120), "m={m}");
    }
    // The quantization: one tile a row's 2,048 columns, no ring.
    let q = gate_up(8, 17_408, 5120).act_quant(ArenaOffset(2 * MLP_SLOT));
    assert_eq!(
        template_of(&CudaStep::ActQuantFp8(q)),
        Some(Ported {
            template: Template::QuantAct,
            tiles: 8 * 17_408u32.div_ceil(ACT_QUANT.cols),
            stages: 0,
        })
    );
}

#[test]
fn the_quant_rows_step_stays_legacy_and_the_act_quantization_is_ported() {
    // Near-miss: the same operands as a `QuantRowsFp8` (the input's quantization, another
    // opcode) has no template.
    let q = QuantRowsFp8 {
        x: ArenaOffset(SLOT),
        q: ArenaOffset(2 * SLOT),
        rows: 8,
        cols: 17_408,
    };
    assert_eq!(template_of(&CudaStep::QuantRowsFp8(q)), None);
    assert!(template_of(&CudaStep::ActQuantFp8(q)).is_some());
}

#[test]
fn the_mlp_is_one_segment_each_step_waiting_on_the_last() {
    for m in [1, 8, 16, 32, 64] {
        let t = gate_up(m, 17_408, 5120);
        let down = CudaStep::GemvTcFp8(GemmBf16 {
            a: ArenaOffset(2 * MLP_SLOT),
            b: WeightIx(2),
            c: ArenaOffset(3 * MLP_SLOT),
            m,
            n: 5120,
            k: 17_408,
            residual: None,
        });
        let steps = [
            CudaStep::GateUpTcFp8(t),
            CudaStep::ActQuantFp8(t.act_quant(ArenaOffset(2 * MLP_SLOT))),
            down,
        ];
        let segments = program(&steps, &flat(&steps)).unwrap();
        let [BuiltSegment::Mega(mega)] = segments.as_slice() else {
            panic!("m={m}: one segment, got {segments:?}")
        };
        let waits: Vec<&[u32]> = mega.steps.iter().map(|s| s.waits.as_slice()).collect();
        assert_eq!(waits, [&[][..], &[0], &[1]], "m={m}");
        let pair = template_of(&steps[0]).unwrap().tiles;
        let quant = template_of(&steps[1]).unwrap().tiles;
        assert_eq!(mega.counters[0].arrivals, pair, "m={m}: every pair tile");
        assert_eq!(mega.counters[1].arrivals, quant, "m={m}: every quant tile");
        // The quantization's tiles load nothing by TMA and run on the consumer warps alone: their
        // waits are the consumer's, unfenced; the down's producer fences its TMA loads.
        let ops = mega.lanes.iter().flatten().flatten();
        let fenced = |role| {
            ops.clone()
                .any(|op| matches!(op, SyncOp::FenceProxyAsync { role: r } if *r == role))
        };
        let quant_waits = ops.clone().any(|op| {
            matches!(
                op,
                SyncOp::Wait {
                    counter: 0,
                    role: WarpRole::Producer,
                    ..
                }
            )
        });
        assert!(
            !quant_waits,
            "m={m}: no producer waits on the pair for the quantization"
        );
        assert!(
            fenced(WarpRole::Producer),
            "m={m}: the down's TMA loads are fenced"
        );
        assert!(!fenced(WarpRole::Consumer), "m={m}: no consumer fences");
    }
}

#[test]
fn an_act_quantization_takes_its_pairs_row_maxima_from_its_segment() {
    // Its amax is the pair's row maxima: a quantization with no pair of its act before it in its
    // segment does not compile.
    let t = gate_up(8, 17_408, 5120);
    let q = t.act_quant(ArenaOffset(2 * MLP_SLOT));
    let pair = CudaStep::GateUpTcFp8(t);
    let quant = CudaStep::ActQuantFp8(q);
    assert!(program(&[pair, quant], &flat(&[pair, quant])).is_ok());
    // Near-misses: no pair; the pair in another segment (a legacy step between); a pair of other
    // rows; a later write of the act between the pair and the quantization.
    let alone = [quant];
    assert_eq!(
        program(&alone, &flat(&alone)),
        Err(ProgramError::Unpaired { step: 0 })
    );
    let split = [pair, norm(9, 10), quant];
    assert_eq!(
        program(&split, &flat(&split)),
        Err(ProgramError::Unpaired { step: 2 })
    );
    let other_rows = [CudaStep::GateUpTcFp8(gate_up(16, 17_408, 5120)), quant];
    assert_eq!(
        program(&other_rows, &flat(&other_rows)),
        Err(ProgramError::Unpaired { step: 1 })
    );
    let overwrite = CudaStep::GemvTcFp8(GemmBf16 {
        a: ArenaOffset(0),
        b: WeightIx(3),
        c: ArenaOffset(MLP_SLOT),
        m: 8,
        n: 17_408,
        k: 5120,
        residual: None,
    });
    let overwritten = [pair, overwrite, quant];
    assert_eq!(
        program(&overwritten, &flat(&overwritten)),
        Err(ProgramError::Unpaired { step: 2 })
    );
}

#[test]
fn a_step_with_no_template_is_legacy_whatever_its_shape() {
    // Near-misses: a norm, and the fp8 GEMV on the CUDA cores (B8's operands, another kernel).
    assert_eq!(template_of(&norm(0, 1)), None);
    let cuda_core = CudaStep::GemvFp8(scratchy_target_cuda::step::GemvBf16 {
        gemm: GemmBf16 {
            a: ArenaOffset(0),
            b: WeightIx(0),
            c: ArenaOffset(4096),
            m: 1,
            n: 17_408,
            k: 5120,
            residual: None,
        },
        split: scratchy_target_cuda::step::GemvSplit { splits: 1 },
    });
    assert_eq!(template_of(&cuda_core), None);
}

#[test]
fn every_tile_runs_once_and_the_sms_differ_by_at_most_one() {
    for tiles in [1, 2, 64, 131, 132, 133, 272, 544, 3880] {
        let mut next = 0;
        let (mut most, mut least) = (0, u32::MAX);
        for sm in 0..SMS {
            let (first, count) = sm_run(tiles, sm);
            if count > 0 {
                assert_eq!(first, next, "{tiles} tiles: SM {sm}'s run is contiguous");
            }
            next += count;
            most = most.max(count);
            least = least.min(count);
        }
        assert_eq!(next, tiles, "{tiles} tiles: every tile once");
        assert!(
            most - least <= 1,
            "{tiles} tiles: {most} vs {least} on one SM"
        );
    }
}

#[test]
fn the_segment_rule_splits_at_every_legacy_step() {
    let steps = [
        norm(0, 1),
        gemv(1, 2, 1024, 5120),
        gemv(2, 3, 5120, 1024),
        norm(3, 4),
        norm(4, 5),
        gemv(5, 6, 1024, 5120),
    ];
    let segments = program(&steps, &flat(&steps)).unwrap();
    let shape: Vec<String> = (segments.iter())
        .map(|s| match s {
            BuiltSegment::Legacy { first, count } => format!("L{first}+{count}"),
            BuiltSegment::Mega(m) => format!("M{}", m.steps.len()),
        })
        .collect();
    assert_eq!(shape, ["L0+1", "M2", "L3+2", "M1"]);
}

#[test]
fn a_reader_waits_on_its_producer_for_every_tile_and_an_unrelated_step_does_not() {
    // gate → down (reads gate's output); a third GEMV reads neither's output (near-miss).
    let steps = [
        gemv(0, 1, 1024, 5120),
        gemv(1, 2, 5120, 1024),
        gemv(0, 3, 1024, 5120),
    ];
    let segments = program(&steps, &flat(&steps)).unwrap();
    let m = megas(&segments)[0];
    assert!(m.steps[0].waits.is_empty());
    assert_eq!(m.steps[1].waits, [0]);
    // One counter, the gate's: no step waits on the down or the third.
    assert_eq!(m.counters.len(), 1);
    assert_eq!(m.steps[0].arrives, Some(0));
    assert_eq!(m.counters[0].arrivals, B8.tiles(1024));
    assert_eq!((m.steps[1].arrives, m.steps[2].arrives), (None, None));
    assert!(
        m.steps[2].waits.is_empty(),
        "reads only the segment's input"
    );
}

#[test]
fn a_step_that_overwrites_what_an_earlier_step_reads_or_writes_waits_on_it() {
    // Write after read: the second GEMV writes the first's input, which other SMs may still read.
    // Write after write: the third writes the second's output. A fourth touches neither (near-miss).
    let steps = [
        gemv(0, 1, 1024, 5120),
        gemv(2, 0, 1024, 5120),
        gemv(3, 0, 1024, 5120),
        gemv(4, 5, 1024, 5120),
    ];
    let segments = program(&steps, &flat(&steps)).unwrap();
    let m = megas(&segments)[0];
    assert_eq!(m.steps[1].waits, [0], "write after read");
    assert_eq!(
        m.steps[2].waits,
        [0, 1],
        "write after read and write after write"
    );
    assert!(m.steps[3].waits.is_empty(), "disjoint");
}

#[test]
fn a_step_of_fewer_tiles_than_sms_touches_only_its_tiles_sms() {
    let segments = program(&[gemv(0, 1, 1024, 5120)], &[0]).unwrap();
    let m = megas(&segments)[0];
    let touched: Vec<&Vec<Entry>> = m.streams.iter().filter(|s| !s.is_empty()).collect();
    assert_eq!(touched.len(), 16);
    assert!(touched.iter().all(|s| s.len() == 1 && s[0].count == 1));
}

#[test]
fn a_steps_tiles_spread_evenly_over_the_grid() {
    // 16 tiles: tile j on SM ⌊132 j / 16⌋, never packed onto SMs 0..16 (which share TPCs).
    let sms: Vec<u32> = (0..SMS).filter(|&sm| sm_run(16, sm).1 > 0).collect();
    let want: Vec<u32> = (0..16).map(|j| j * SMS / 16).collect();
    assert_eq!(sms, want);
    // 136 tiles: the 4 SMs of two tiles a third of the grid apart, not SMs 0..4.
    let twos: Vec<u32> = (0..SMS).filter(|&sm| sm_run(136, sm).1 == 2).collect();
    assert_eq!(twos.len(), 4);
    assert!(
        twos.windows(2).all(|w| w[1] - w[0] >= SMS / 4 - 1),
        "{twos:?}"
    );
}

/// The routed experts' projection `proj` of a MoE of `hidden` and `inter` (8 picks of 1 row over
/// 128 experts): the gate and up over the token row in MLP slot 0, into slot 1; the down over the
/// picks' quantized act rows in slot 2, into slot 3.
fn expert(proj: ExpertProjection, hidden: u32, inter: u32) -> ExpertGemvBf16 {
    let (a, rows, c) = match proj {
        ExpertProjection::Down => (2, PairRows::Pair, 3),
        ExpertProjection::Gate | ExpertProjection::Up => (0, PairRows::Token, 1),
    };
    ExpertGemvBf16 {
        a: ArenaOffset(a * MLP_SLOT),
        rows,
        bundle: WeightIx(0),
        weight: MoeWeight::Fp8Own,
        proj,
        topk_idx: ArenaOffset(4 * MLP_SLOT),
        c: ArenaOffset(c * MLP_SLOT),
        m: 1,
        top_k: 8,
        experts: 128,
        hidden,
        inter,
    }
}

/// The routed experts' gate/up, act quantization and down of [`expert`]'s MoE.
fn expert_mlp(hidden: u32, inter: u32) -> [CudaStep; 3] {
    let t = ExpertGateUpTcFp8 {
        fold: ExpertGateUpActBf16 {
            gate: expert(ExpertProjection::Gate, hidden, inter),
            up: expert(ExpertProjection::Up, hidden, inter),
            out: ArenaOffset(MLP_SLOT),
            act: GatedOp::Silu,
        },
    };
    [
        CudaStep::ExpertGateUpTcFp8(t),
        CudaStep::ActQuantFp8(t.act_quant(ArenaOffset(2 * MLP_SLOT))),
        CudaStep::ExpertGemvTcFp8(expert(ExpertProjection::Down, hidden, inter)),
    ]
}

#[test]
fn the_experts_mlp_is_one_segment_a_tile_a_pick() {
    // The match, at the 35B's and Gemma's shapes: the expert forms tile each pick's expert (the
    // pair's 32 gate rows, B8's 64 rows), the quantization takes the picks' rows, and the down
    // waits on the quantization, the quantization on the pair.
    for (hidden, inter) in [(2048, 512), (2816, 704)] {
        let steps = expert_mlp(hidden, inter);
        let ported: Vec<_> = (steps.iter())
            .map(|s| template_of(s).map(|p| (p.template, p.tiles)))
            .collect();
        assert_eq!(
            ported,
            [
                Some((Template::GateUpTcExpert, 8 * B8.pair_tiles(inter))),
                Some((Template::QuantAct, ACT_QUANT.tiles(8, inter))),
                Some((Template::GemvTcExpert, 8 * B8.tiles(hidden))),
            ]
        );
        let segments = program(&steps, &flat(&steps)).unwrap();
        let [BuiltSegment::Mega(mega)] = segments.as_slice() else {
            panic!("{hidden}x{inter}: one segment, got {segments:?}")
        };
        let waits: Vec<&[u32]> = mega.steps.iter().map(|s| s.waits.as_slice()).collect();
        assert_eq!(waits, [&[][..], &[0], &[1]], "{hidden}x{inter}");
    }
}

#[test]
fn an_expert_form_whose_rows_are_not_whole_tiles_is_refused() {
    // Near-misses: a down of 32 rows past B8's tiles; a gate/up of 16 rows past the pair's. Each
    // last tile of an expert would read the next expert's rows.
    let down = CudaStep::ExpertGemvTcFp8(expert(ExpertProjection::Down, 2048 + 32, 512));
    assert_eq!(
        program(&[down], &[0]),
        Err(ProgramError::ExpertTiles { step: 0 })
    );
    let [pair, ..] = expert_mlp(2048, 512 + 16);
    assert_eq!(
        program(&[pair], &[0]),
        Err(ProgramError::ExpertTiles { step: 0 })
    );
    // The match beside them: a pair of whole 32-row tiles that are not whole 64-row ones.
    let [pair, ..] = expert_mlp(2048, 512 + 32);
    assert!(program(&[pair], &[0]).is_ok());
}

#[test]
fn an_expert_form_whose_picks_its_segment_writes_is_refused() {
    // Its preload reads the picks before its waits. The match is the experts' MLP above, its
    // picks written before the segment. Near-misses: a ported step before it writing the picks,
    // and one writing their last word; beside them, one writing just past them.
    let [pair, ..] = expert_mlp(2048, 512);
    let picks = ArenaOffset(4 * MLP_SLOT);
    let writer = |c: u64| {
        CudaStep::GemvTcFp8(GemmBf16 {
            a: ArenaOffset(6 * MLP_SLOT),
            b: WeightIx(1),
            c: ArenaOffset(c),
            m: 1,
            n: 64,
            k: 2048,
            residual: None,
        })
    };
    for c in [picks.0, picks.0 + 8 * 4 - 2] {
        assert_eq!(
            program(&[writer(c), pair], &[0, 1]),
            Err(ProgramError::PreloadRouted { step: 1 }),
            "{c:#x}"
        );
    }
    assert!(program(&[writer(picks.0 + 8 * 4), pair], &[0, 1]).is_ok());
}

#[test]
fn an_experts_act_quantization_takes_its_pairs_row_maxima_from_its_segment() {
    // The match is the experts' MLP above. Near-misses: the quantization of the token's rows (one
    // row, not the picks'); a dense pair's act at the experts' act's offset.
    let [pair, quant, _] = expert_mlp(2048, 512);
    let CudaStep::ActQuantFp8(q) = quant else {
        unreachable!()
    };
    let token = CudaStep::ActQuantFp8(QuantRowsFp8 { rows: 1, ..q });
    assert_eq!(
        program(&[pair, token], &flat(&[pair, token])),
        Err(ProgramError::Unpaired { step: 1 })
    );
    let dense = CudaStep::GateUpTcFp8(gate_up(1, 512, 2048));
    assert_eq!(
        program(&[dense, quant], &flat(&[dense, quant])),
        Err(ProgramError::Unpaired { step: 1 })
    );
}

#[test]
fn the_experts_down_takes_its_act_quantization_folded_in() {
    // The match, at the 35B's and Gemma's shapes: the pair, then the down over the pair's bf16
    // act at the quantization's level, one segment, the down waiting on the pair.
    for (hidden, inter) in [(2048, 512), (2816, 704)] {
        let [pair, _, down] = expert_mlp(hidden, inter);
        let CudaStep::ExpertGemvTcFp8(d) = down else {
            unreachable!()
        };
        let steps = expert_mlp(hidden, inter);
        let (folded, levels) = fold_act_quants(steps.to_vec(), vec![0, 1, 2]);
        let want = CudaStep::ExpertGemvQuantTcFp8(ExpertGemvBf16 {
            a: ArenaOffset(MLP_SLOT),
            ..d
        });
        assert_eq!(folded, [pair, want], "{hidden}x{inter}");
        assert_eq!(levels, [0, 1]);
        assert_eq!(
            template_of(&want).map(|p| (p.template, p.tiles)),
            Some((Template::GemvQuantTcExpert, 8 * B8.tiles(hidden)))
        );
        let segments = program(&folded, &levels).unwrap();
        let [BuiltSegment::Mega(mega)] = segments.as_slice() else {
            panic!("{hidden}x{inter}: one segment, got {segments:?}")
        };
        let waits: Vec<&[u32]> = mega.steps.iter().map(|s| s.waits.as_slice()).collect();
        assert_eq!(waits, [&[][..], &[0]], "{hidden}x{inter}");
    }
}

#[test]
fn the_experts_act_quantization_is_not_folded_into_a_down_it_does_not_match() {
    // Near-misses, each left as it was: a down over the token's rows (the gate's form); a down of
    // another input; a step between the quantization and the down; a dense pair's quantization
    // before the experts' down; another reader of the quantization after the down.
    let unchanged = |steps: &[CudaStep], what: &str| assert_eq!(fold(steps), steps, "{what}");
    let [pair, quant, down] = expert_mlp(2048, 512);
    let CudaStep::ExpertGemvTcFp8(d) = down else {
        unreachable!()
    };
    let with = |g: ExpertGemvBf16| [pair, quant, CudaStep::ExpertGemvTcFp8(g)];
    unchanged(
        &with(ExpertGemvBf16 {
            rows: PairRows::Token,
            ..d
        }),
        "the token's rows",
    );
    unchanged(
        &with(ExpertGemvBf16 {
            a: ArenaOffset(5 * MLP_SLOT),
            ..d
        }),
        "another input",
    );
    unchanged(&[pair, quant, norm(9, 10), down], "a step before the down");
    let dense = CudaStep::GateUpTcFp8(gate_up(8, 512, 2048));
    unchanged(&[dense, quant, down], "a dense pair's quantization");
    let again = CudaStep::ExpertGemvTcFp8(ExpertGemvBf16 {
        c: ArenaOffset(5 * MLP_SLOT),
        ..d
    });
    unchanged(&[pair, quant, down, again], "a second reader");
}

#[test]
fn a_folded_experts_down_takes_its_pairs_row_maxima_from_its_segment() {
    // Its amax is the experts' pair's: alone it does not compile; over the token's rows (the
    // gate's form, whose picks share one row) it is unfoldable.
    let [pair, ..] = expert_mlp(2048, 512);
    let [_, down] = <[CudaStep; 2]>::try_from(fold(&expert_mlp(2048, 512))).unwrap();
    assert!(program(&[pair, down], &[0, 1]).is_ok());
    assert_eq!(
        program(&[down], &[0]),
        Err(ProgramError::Unpaired { step: 0 })
    );
    let CudaStep::ExpertGemvQuantTcFp8(d) = down else {
        unreachable!()
    };
    let token = CudaStep::ExpertGemvQuantTcFp8(ExpertGemvBf16 {
        rows: PairRows::Token,
        ..d
    });
    assert_eq!(
        program(&[pair, token], &[0, 1]),
        Err(ProgramError::Unfoldable { step: 1 })
    );
}

#[test]
fn a_template_with_no_tiles_is_refused() {
    assert_eq!(
        program(&[gemv(0, 1, 0, 5120)], &[0]),
        Err(ProgramError::NoTiles { step: 0 })
    );
}

#[test]
fn the_levels_are_one_per_step() {
    assert_eq!(
        program(&[gemv(0, 1, 1024, 5120)], &[]),
        Err(ProgramError::Levels {
            steps: 1,
            levels: 0
        })
    );
}

/// The MLP's down of `m` rows reading the quantization at MLP slot 2, writing slot 3.
fn mlp_down(m: u32) -> GemmBf16 {
    GemmBf16 {
        a: ArenaOffset(2 * MLP_SLOT),
        b: WeightIx(2),
        c: ArenaOffset(3 * MLP_SLOT),
        m,
        n: 5120,
        k: 17_408,
        residual: None,
    }
}

/// The MLP at `m` rows as `quantize_fp8_inputs` emits it: the pair, its act's quantization into
/// MLP slot 2, the down.
fn mlp(m: u32) -> [CudaStep; 3] {
    let t = gate_up(m, 17_408, 5120);
    [
        CudaStep::GateUpTcFp8(t),
        CudaStep::ActQuantFp8(t.act_quant(ArenaOffset(2 * MLP_SLOT))),
        CudaStep::GemvTcFp8(mlp_down(m)),
    ]
}

fn fold(steps: &[CudaStep]) -> Vec<CudaStep> {
    fold_act_quants(steps.to_vec(), flat(steps)).0
}

#[test]
fn a_one_row_down_takes_its_act_quantization_folded_in() {
    // The match: the pair, then the down reading the pair's bf16 act, at the quantization's level.
    let steps = mlp(1);
    let (folded, levels) = fold_act_quants(steps.to_vec(), vec![0, 1, 2]);
    let want = CudaStep::GemvQuantTcFp8(GemmBf16 {
        a: ArenaOffset(MLP_SLOT),
        ..mlp_down(1)
    });
    assert_eq!(folded, [steps[0], want]);
    assert_eq!(levels, [0, 1]);
    // Every other step is as it was, before and after.
    let around = [norm(9, 10), steps[0], steps[1], steps[2], norm(10, 11)];
    assert_eq!(fold(&around), [around[0], steps[0], want, around[4]]);
}

#[test]
fn an_act_quantization_is_not_folded_into_a_down_it_does_not_match() {
    // Near-misses, each left as it was: more than one row (`act_quant_fold_takes`); a down of
    // other columns, of other rows or another input; a step between the pair and the
    // quantization or between the quantization and the down; a quantization of another act;
    // another reader of the quantization after the down, before the slot's next write; a
    // CUDA-core GEMV as the down.
    let unchanged = |steps: &[CudaStep], what: &str| assert_eq!(fold(steps), steps, "{what}");
    for m in [8, 16, 32, 64] {
        unchanged(&mlp(m), &format!("m={m}"));
    }
    let [pair, quant, down] = mlp(1);
    let CudaStep::GemvTcFp8(d) = down else {
        unreachable!()
    };
    let with = |g: GemmBf16| [pair, quant, CudaStep::GemvTcFp8(g)];
    unchanged(&with(GemmBf16 { k: 8192, ..d }), "other columns");
    unchanged(&with(GemmBf16 { m: 2, ..d }), "other rows");
    unchanged(
        &with(GemmBf16 {
            a: ArenaOffset(4 * MLP_SLOT),
            ..d
        }),
        "another input",
    );
    unchanged(&[pair, norm(9, 10), quant, down], "a step after the pair");
    unchanged(&[pair, quant, norm(9, 10), down], "a step before the down");
    let CudaStep::ActQuantFp8(q) = quant else {
        unreachable!()
    };
    let other_act = CudaStep::ActQuantFp8(QuantRowsFp8 {
        x: ArenaOffset(4 * MLP_SLOT),
        ..q
    });
    unchanged(&[pair, other_act, down], "a quantization of another act");
    let again = CudaStep::GemvTcFp8(GemmBf16 {
        c: ArenaOffset(5 * MLP_SLOT),
        ..d
    });
    unchanged(&[pair, quant, down, again], "a second reader");
    // A reader past the slot's next write reads that write's rows: the fold still fires.
    let next = mlp(1);
    let folded = fold(&[pair, quant, down, next[0], next[1], next[2]]);
    assert_eq!(folded.len(), 4, "each MLP folds: {folded:?}");
    let cuda_core = CudaStep::GemvFp8(scratchy_target_cuda::step::GemvBf16::of(d));
    unchanged(&[pair, quant, cuda_core], "a CUDA-core down");
}

#[test]
fn the_folded_mlp_is_one_segment_its_down_waiting_on_the_pair() {
    let folded = fold(&mlp(1));
    let segments = program(&folded, &flat(&folded)).unwrap();
    let [BuiltSegment::Mega(mega)] = segments.as_slice() else {
        panic!("one segment, got {segments:?}")
    };
    let p = template_of(&folded[1]).unwrap();
    assert_eq!(
        p,
        Ported {
            template: Template::GemvQuantTc,
            tiles: B8.tiles(5120),
            stages: B8.k_steps(17_408),
        }
    );
    let waits: Vec<&[u32]> = mega.steps.iter().map(|s| s.waits.as_slice()).collect();
    assert_eq!(waits, [&[][..], &[0]]);
    assert_eq!(
        mega.counters[0].arrivals,
        template_of(&folded[0]).unwrap().tiles,
        "every pair tile"
    );
}

#[test]
fn a_folded_down_takes_its_pairs_row_maxima_from_its_segment() {
    // Its scale is the pair's row maxima, as the quantization's: with no pair of its act earlier
    // in its segment it does not compile.
    let [pair, down] = fold(&mlp(1))[..] else {
        panic!("the MLP folds")
    };
    assert!(program(&[pair, down], &flat(&[pair, down])).is_ok());
    let alone = [down];
    assert_eq!(
        program(&alone, &flat(&alone)),
        Err(ProgramError::Unpaired { step: 0 })
    );
    let split = [pair, norm(9, 10), down];
    assert_eq!(
        program(&split, &flat(&split)),
        Err(ProgramError::Unpaired { step: 2 })
    );
    let CudaStep::GemvQuantTcFp8(d) = down else {
        unreachable!()
    };
    let other_cols = CudaStep::GemvQuantTcFp8(GemmBf16 { k: 8192, ..d });
    assert_eq!(
        program(&[pair, other_cols], &flat(&[pair, other_cols])),
        Err(ProgramError::Unpaired { step: 1 })
    );
}

#[test]
fn a_folded_down_lands_its_pairs_row_maxima_with_its_first_stage() {
    // The fold's shape predicate: one row, and the pair's partial row maxima (two a pair tile)
    // whole 16-byte copies that fit the first stage's activation box past its quantized row.
    assert!(FOLD_LANDING.lands(amax_parts(17_408)) && act_quant_fold_takes(1, 17_408));
    let most = FOLD_LANDING.parts[0].1 + FOLD_LANDING.parts[1].1;
    assert_eq!(most, (2 * 31 * 128 - 2 * B8.k_step) / 4);
    // The widest pair that lands, and the next pair tiles past it: too many parts.
    let widest = most / 4 * 4 / 2 * 32;
    assert!(act_quant_fold_takes(1, widest));
    assert!(!act_quant_fold_takes(1, widest + 64));
    // A pair of an odd tile count: its parts are not whole 16-byte copies.
    assert!(!act_quant_fold_takes(1, 32 * 3));
    assert!(!act_quant_fold_takes(2, 17_408), "more than one row");
    // A folded down at a shape the fold does not take does not compile.
    let wide = gate_up(1, widest + 64, 5120);
    let pair = CudaStep::GateUpTcFp8(wide);
    let down = CudaStep::GemvQuantTcFp8(GemmBf16 {
        a: ArenaOffset(MLP_SLOT),
        k: widest + 64,
        ..mlp_down(1)
    });
    assert_eq!(
        program(&[pair, down], &flat(&[pair, down])),
        Err(ProgramError::Unfoldable { step: 1 })
    );
    // Nor does the fold make one.
    let unfolded = [
        pair,
        CudaStep::ActQuantFp8(wide.act_quant(ArenaOffset(2 * MLP_SLOT))),
        CudaStep::GemvTcFp8(GemmBf16 {
            k: widest + 64,
            ..mlp_down(1)
        }),
    ];
    assert_eq!(fold(&unfolded), unfolded);
}
