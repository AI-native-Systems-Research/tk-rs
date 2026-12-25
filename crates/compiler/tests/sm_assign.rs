// SPDX-License-Identifier: Apache-2.0
//! Stage 4's fixtures (#63): the segment rule, the partition by B8's shape, the assignment's
//! balance, and the counters, each with its near-misses. No toolchain and no GPU.

use scratchy_target_cuda::program::{Entry, PROGRAM_SMS, Template};
use scratchy_target_cuda::step::{CudaStep, GemmBf16, GemmGroupBf16, GroupMember, RmsNormBf16};
use scratchy_target_cuda::tape::{ArenaOffset, WeightIx};
use scratchy_target_cuda::template::B8;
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
            template: Template::GemvTc,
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
        Some((Template::GemvTc, 96 + 16 + 16, 20))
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
