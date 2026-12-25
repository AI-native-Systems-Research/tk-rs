// SPDX-License-Identifier: Apache-2.0
//! Stage 5's fixtures (#64): the TkTape's colours, the lanes a template takes of the executor's
//! warp roles, list scheduling over the wave levels, and the colouring's law with its
//! over-capacity and order near-misses. No toolchain and no GPU.

use scratchy_target_cuda::machine::WarpRole;
use scratchy_target_cuda::program::{DeviceOp, Entry, PROGRAM_SMS, Template};
use scratchy_target_cuda::step::{CudaStep, GemmBf16};
use scratchy_target_cuda::tape::{ArenaOffset, WeightIx};
use scratchy_target_cuda::template::{B8, B8_LANES};
use scratchy_target_cuda_compiler::sm_assign::{
    BuiltMega, BuiltSegment, BuiltStep, program, sm_run,
};
use scratchy_target_cuda_compiler::warp_colour::{ColourError, check, play_order};

/// A fixture's arena slots, by number: 64 KiB apart, wider than any operand here.
const SLOT: u64 = 1 << 16;

/// A B8 GEMV of `n` rows over `k`, reading slot `a` and writing slot `c`.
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

fn mega(steps: &[CudaStep], levels: &[u32]) -> BuiltMega {
    match program(steps, levels).unwrap().as_slice() {
        [BuiltSegment::Mega(m)] => m.clone(),
        other => panic!("one megakernel segment, got {other:?}"),
    }
}

/// Each step's tiles on each lane of every SM.
fn per_lane(m: &BuiltMega, step: u32) -> Vec<[u32; 2]> {
    (m.streams.iter())
        .map(|s| {
            let mut lanes = [0; 2];
            for e in s.iter().filter(|e| e.step == step) {
                lanes[e.lane as usize] += e.count;
            }
            lanes
        })
        .collect()
}

#[test]
fn a_tiles_loads_are_the_producers_and_its_mma_epilogue_and_store_the_consumers() {
    assert_eq!(DeviceOp::TmaLoad.role(), WarpRole::Producer);
    for op in [DeviceOp::Wgmma, DeviceOp::Epilogue, DeviceOp::Store] {
        assert_eq!(op.role(), WarpRole::Consumer, "{op:?}");
    }
    // A 5120-wide B8 tile: 20 stages, a load each on the producer, an MMA each and the epilogue
    // and the store on the consumer.
    let ops = Template::GemvTc.tile_ops().per_role(B8.k_steps(5120));
    assert_eq!(ops, [20, 22]);
}

#[test]
fn b8_takes_two_lanes_as_its_two_ctas_to_an_sm_do_today() {
    assert_eq!(Template::GemvTc.lanes(), B8_LANES);
    assert_eq!(B8_LANES.get(), 2);
}

#[test]
fn an_sms_tiles_split_evenly_over_its_lanes() {
    // 272 tiles over 132 SMs: 8 SMs take 3 and the rest 2. Two lanes: 2 and 1, or 1 and 1.
    let m = mega(&[gemv(0, 1, 17_408, 5120)], &[0]);
    let mut threes = 0;
    for (sm, lanes) in per_lane(&m, 0).into_iter().enumerate() {
        let three = sm_run(272, sm as u32).1 == 3;
        threes += usize::from(three);
        let want = if three { [2, 1] } else { [1, 1] };
        assert_eq!(lanes, want, "SM {sm}");
    }
    assert_eq!(threes, 8);
    // Every entry's tiles are contiguous, the lanes' in lane order.
    for s in &m.streams {
        for pair in s.windows(2) {
            assert_eq!(pair[0].first + pair[0].count, pair[1].first);
        }
    }
}

#[test]
fn a_ready_step_of_a_lower_level_plays_before_an_earlier_step_of_a_higher_one() {
    // Step 1 reads step 0's output (level 1); step 2 reads neither (level 0). Wave order plays 2
    // before 1; tape order would not.
    let steps = [
        gemv(0, 1, 1024, 5120),
        gemv(1, 2, 1024, 1024),
        gemv(0, 3, 1024, 5120),
    ];
    let m = mega(&steps, &[0, 1, 0]);
    assert_eq!(play_order(&m.steps), [0, 2, 1]);
    let played: Vec<u32> = m.streams[0].iter().map(|e| e.step).collect();
    assert_eq!(played, [0, 2, 1]);
}

#[test]
fn a_step_waits_its_turn_whatever_its_level() {
    // Near-miss: step 1 overwrites step 0's input (write after read), a hazard the levels need not
    // carry. At level 0 it still plays after step 0, because it waits on it.
    let steps = [gemv(0, 1, 1024, 5120), gemv(2, 0, 1024, 5120)];
    let m = mega(&steps, &[3, 0]);
    assert_eq!(m.steps[1].waits, [0]);
    assert_eq!(play_order(&m.steps), [0, 1]);
}

fn colourable() -> BuiltMega {
    mega(&[gemv(0, 1, 1024, 5120), gemv(1, 2, 1024, 1024)], &[0, 1])
}

#[test]
fn the_colourings_own_streams_pass_its_check() {
    let m = colourable();
    assert_eq!(check(&m.steps, &m.streams), Ok(()));
}

#[test]
fn a_lane_past_the_segments_lanes_is_refused() {
    let mut m = colourable();
    let e = m.streams[0][0];
    m.streams[0][0] = Entry { lane: 2, ..e };
    assert_eq!(
        check(&m.steps, &m.streams),
        Err(ColourError::OverCapacity {
            sm: 0,
            step: e.step,
            lane: 2,
            lanes: 2
        })
    );
}

#[test]
fn a_tile_on_two_lanes_or_on_none_is_refused() {
    let mut m = colourable();
    let e = m.streams[0][0];
    m.streams[0].push(e);
    assert_eq!(
        check(&m.steps, &m.streams),
        Err(ColourError::Coverage {
            step: e.step,
            tile: e.first
        })
    );
    let mut m = colourable();
    m.streams[0].remove(0);
    assert!(matches!(
        check(&m.steps, &m.streams),
        Err(ColourError::Coverage { .. })
    ));
}

#[test]
fn a_lane_playing_a_reader_before_its_producer_is_refused() {
    // Step 1 waits on step 0. SM 0 plays one tile of each, which the colouring puts on its two
    // lanes; on one lane, in order, they pass, and swapped they are refused.
    let mut m = colourable();
    let s = &mut m.streams[0];
    assert_eq!((s[0].step, s[0].lane, s[1].step, s[1].lane), (0, 0, 1, 1));
    s[1].lane = 0;
    assert_eq!(check(&m.steps, &m.streams), Ok(()));
    m.streams[0].swap(0, 1);
    assert_eq!(
        check(&m.steps, &m.streams),
        Err(ColourError::Order {
            sm: 0,
            lane: 0,
            step: 1
        })
    );
}

#[test]
fn streams_not_one_per_sm_and_a_step_outside_the_segment_are_refused() {
    let m = colourable();
    assert_eq!(
        check(&m.steps, &m.streams[1..]),
        Err(ColourError::Streams {
            streams: PROGRAM_SMS - 1
        })
    );
    let mut m = colourable();
    m.streams[0][0].step = 7;
    assert_eq!(
        check(&m.steps, &m.streams),
        Err(ColourError::Step { sm: 0, step: 7 })
    );
    let none: [BuiltStep; 0] = [];
    assert_eq!(check(&none, &m.streams), Err(ColourError::Empty));
}
