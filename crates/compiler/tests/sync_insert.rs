// SPDX-License-Identifier: Apache-2.0
//! Stage 6's fixtures (#65): the arrives and waits the inserter derives from a segment's edges,
//! the barrier class each crossing takes, the ring parity it carries, and the law's near-misses:
//! each visibility rule broken once, and refused. No toolchain and no GPU.

use scratchy_target_cuda::executor::RING_STAGES;
use scratchy_target_cuda::machine::{BarrierClass, WarpRole};
use scratchy_target_cuda::program::{DeviceOp, SyncOp, Template, TileOps};
use scratchy_target_cuda::step::{
    CudaStep, ExpertGateUpActBf16, ExpertGateUpTcFp8, ExpertGemvBf16, ExpertProjection, GatedOp,
    GemmBf16, MoeWeight, PairRows,
};
use scratchy_target_cuda::tape::{ArenaOffset, WeightIx};
use scratchy_target_cuda::template::B8;
use scratchy_target_cuda_compiler::sm_assign::{BuiltMega, BuiltSegment, program};
use scratchy_target_cuda_compiler::sync_insert::{
    SyncError, check, check_with, counter_classes, insert_with, preload_loads,
};

/// A fixture's arena slots, by number: 64 KiB apart, wider than any operand here.
const SLOT: u64 = 1 << 16;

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

fn mega(steps: &[CudaStep]) -> BuiltMega {
    let levels: Vec<u32> = (0..steps.len() as u32).collect();
    match program(steps, &levels).unwrap().as_slice() {
        [BuiltSegment::Mega(m)] => m.clone(),
        other => panic!("one megakernel segment, got {other:?}"),
    }
}

/// gate → down: the down reads every gate tile, which run on every SM.
fn chain() -> BuiltMega {
    mega(&[gemv(0, 1, 17_408, 5120), gemv(1, 2, 5120, 17_408)])
}

/// The routed experts' projection `proj` of the 35B's MoE (8 picks of 1 row, hidden 2048, inter
/// 512): the gate and up over the token row in slot 0, into slot 1; the down over the pair's bf16
/// act in slot 1, into slot 3; the picks in slot 4.
fn expert(proj: ExpertProjection) -> ExpertGemvBf16 {
    let (a, rows, c) = match proj {
        ExpertProjection::Down => (1, PairRows::Pair, 3),
        ExpertProjection::Gate | ExpertProjection::Up => (0, PairRows::Token, 1),
    };
    ExpertGemvBf16 {
        a: ArenaOffset(a * SLOT),
        rows,
        bundle: WeightIx(0),
        weight: MoeWeight::Fp8Own,
        proj,
        topk_idx: ArenaOffset(4 * SLOT),
        c: ArenaOffset(c * SLOT),
        m: 1,
        top_k: 8,
        experts: 256,
        hidden: 2048,
        inter: 512,
    }
}

/// The experts' gate/up → down, its act quantization folded in: every down tile waits on every
/// gate/up tile, which run on every SM.
fn experts() -> BuiltMega {
    let pair = CudaStep::ExpertGateUpTcFp8(ExpertGateUpTcFp8 {
        fold: ExpertGateUpActBf16 {
            gate: expert(ExpertProjection::Gate),
            up: expert(ExpertProjection::Up),
            out: ArenaOffset(SLOT),
            act: GatedOp::Silu,
        },
    });
    let down = CudaStep::ExpertGemvQuantTcFp8(expert(ExpertProjection::Down));
    mega(&[pair, down])
}

/// A template whose tile stores by TMA (rule 3's): B8's ops with the store on the async proxy.
fn tma_stored(_: Template) -> TileOps {
    TileOps {
        per_stage: &[DeviceOp::TmaLoad, DeviceOp::Wgmma],
        per_tile: &[DeviceOp::Epilogue, DeviceOp::TmaStore],
        preloads: true,
    }
}

#[test]
fn a_reader_of_another_sms_tiles_acquires_on_both_roles_and_fences_its_tma_loads() {
    let m = chain();
    assert_eq!(
        counter_classes(&m, Template::tile_ops),
        [BarrierClass::GridCounter]
    );
    // SM 0 takes 3 gate tiles (2 on lane 0, 1 on lane 1) and the down's first tile, on lane 1,
    // the lane that finishes its gate tiles first.
    let ops = &m.lanes[0][1];
    let gate = m.steps[0].arrives.expect("the down waits on the gate");
    assert_eq!(m.steps[1].arrives, None, "no step waits on the down");
    let want = [
        SyncOp::Play {
            entry: 1,
            ring_base: 0,
        },
        SyncOp::Arrive {
            role: WarpRole::Consumer,
            counter: gate,
            count: 1,
            class: BarrierClass::GridCounter,
        },
        SyncOp::Wait {
            role: WarpRole::Producer,
            counter: gate,
            class: BarrierClass::GridCounter,
        },
        SyncOp::FenceProxyAsync {
            role: WarpRole::Producer,
        },
        SyncOp::Wait {
            role: WarpRole::Consumer,
            counter: gate,
            class: BarrierClass::GridCounter,
        },
        SyncOp::Play {
            entry: 2,
            ring_base: B8.k_steps(5120),
        },
    ];
    assert_eq!(ops.as_slice(), want);
}

#[test]
fn an_independent_step_takes_no_wait_and_every_counter_its_tiles_arrivals() {
    // Near-miss of the chain: the second reads only the segment's input.
    let m = mega(&[gemv(0, 1, 1024, 5120), gemv(0, 2, 1024, 5120)]);
    let waits = (m.lanes.iter().flatten().flatten())
        .filter(|op| matches!(op, SyncOp::Wait { .. }))
        .count();
    assert_eq!(waits, 0);
    assert_eq!(check(&m, &m.lanes), Ok(()));
}

#[test]
fn a_lane_acquires_a_counter_once_a_forward() {
    // Two readers of the gate on one lane: the second needs no second acquire.
    let m = mega(&[
        gemv(0, 1, 17_408, 5120),
        gemv(1, 2, 1024, 17_408),
        gemv(1, 3, 1024, 17_408),
    ]);
    for lane in m.lanes.iter().flatten() {
        let waits = (lane.iter())
            .filter(|op| {
                matches!(
                    op,
                    SyncOp::Wait {
                        role: WarpRole::Producer,
                        ..
                    }
                )
            })
            .count();
        assert!(waits <= 1, "{lane:?}");
    }
}

#[test]
fn a_tma_store_drains_before_its_release() {
    let m = chain();
    let lanes = insert_with(&m, tma_stored).unwrap();
    let ops = &lanes[0][1];
    let drain = ops
        .iter()
        .position(|op| matches!(op, SyncOp::DrainStores { .. }));
    let arrive = ops
        .iter()
        .position(|op| matches!(op, SyncOp::Arrive { .. }));
    assert!(drain.unwrap() < arrive.unwrap(), "{ops:?}");
    // B8's ordinary stores take no drain.
    let plain =
        (m.lanes.iter().flatten().flatten()).any(|op| matches!(op, SyncOp::DrainStores { .. }));
    assert!(!plain);
}

/// The programs with the first op matching `hit` on SM 0's lane `lane` removed.
fn without(
    lanes: &[Vec<Vec<SyncOp>>],
    lane: usize,
    hit: fn(&SyncOp) -> bool,
) -> Vec<Vec<Vec<SyncOp>>> {
    let mut lanes = lanes.to_vec();
    let at = lanes[0][lane]
        .iter()
        .position(hit)
        .expect("the op is there");
    lanes[0][lane].remove(at);
    lanes
}

#[test]
fn rule_1_a_read_with_no_acquire_is_refused() {
    let m = chain();
    let cut = without(&m.lanes, 1, |op| {
        matches!(
            op,
            SyncOp::Wait {
                role: WarpRole::Consumer,
                ..
            }
        )
    });
    assert_eq!(
        check(&m, &cut),
        Err(SyncError::NoAcquire {
            sm: 0,
            lane: 1,
            step: 1,
            counter: m.steps[0].arrives.unwrap()
        })
    );
}

#[test]
fn rule_2_a_tma_load_of_another_sms_stores_with_no_proxy_fence_is_refused() {
    let m = chain();
    let cut = without(&m.lanes, 1, |op| {
        matches!(op, SyncOp::FenceProxyAsync { .. })
    });
    assert_eq!(
        check(&m, &cut),
        Err(SyncError::NoProxyFence {
            sm: 0,
            lane: 1,
            step: 1
        })
    );
    // The fence before the acquire is no fence: moved ahead of its wait, still refused.
    let mut early = m.lanes.clone();
    let ops = &mut early[0][1];
    let fence = ops
        .iter()
        .position(|op| matches!(op, SyncOp::FenceProxyAsync { .. }))
        .unwrap();
    let f = ops.remove(fence);
    ops.insert(fence - 1, f);
    assert!(matches!(
        check(&m, &early),
        Err(SyncError::NoProxyFence { .. })
    ));
}

#[test]
fn rule_3_a_release_before_the_tma_stores_drain_is_refused() {
    let m = chain();
    let lanes = insert_with(&m, tma_stored).unwrap();
    assert_eq!(check_with(&m, &lanes, tma_stored), Ok(()));
    let cut = without(&lanes, 0, |op| matches!(op, SyncOp::DrainStores { .. }));
    assert_eq!(
        check_with(&m, &cut, tma_stored),
        Err(SyncError::Undrained {
            sm: 0,
            lane: 0,
            step: 0
        })
    );
}

#[test]
fn an_unreleased_play_and_a_short_counter_are_refused() {
    let m = chain();
    let cut = without(&m.lanes, 0, |op| matches!(op, SyncOp::Arrive { .. }));
    assert_eq!(
        check(&m, &cut),
        Err(SyncError::Unreleased {
            sm: 0,
            lane: 0,
            step: 0
        })
    );
    // A stray second release of a play: the counter's arrivals pass its target.
    let mut over = m.lanes.clone();
    let release = over[0][0][1];
    over[0][0].push(release);
    assert_eq!(
        check(&m, &over),
        Err(SyncError::Arrivals {
            counter: m.steps[0].arrives.unwrap(),
            arrivals: m.steps[0].tiles + 2,
            target: m.steps[0].tiles
        })
    );
}

#[test]
fn a_step_no_step_waits_on_releases_nothing_and_a_release_of_it_is_refused() {
    let m = chain();
    let down = (m.lanes.iter().flatten().flatten())
        .filter(|op| matches!(op, SyncOp::Arrive { counter, .. } if Some(*counter) != m.steps[0].arrives))
        .count();
    assert_eq!(down, 0, "the down's tiles release nothing");
    // A release after SM 0 lane 1's down play, on the gate's counter: nothing waits for it.
    let mut dead = m.lanes.clone();
    let ops = &mut dead[0][1];
    let play = ops
        .iter()
        .rposition(|op| matches!(op, SyncOp::Play { .. }))
        .unwrap();
    ops.insert(
        play + 1,
        SyncOp::Arrive {
            role: WarpRole::Consumer,
            counter: m.steps[0].arrives.unwrap(),
            count: 1,
            class: BarrierClass::GridCounter,
        },
    );
    assert_eq!(
        check(&m, &dead),
        Err(SyncError::DeadRelease {
            sm: 0,
            lane: 1,
            step: 1
        })
    );
    // A wait on a step with no counter: the down's counter taken away from a reader of it.
    let three = mega(&[
        gemv(0, 1, 17_408, 5120),
        gemv(1, 2, 5120, 17_408),
        gemv(2, 3, 1024, 5120),
    ]);
    let mut lost = three.clone();
    lost.steps[1].arrives = None;
    assert_eq!(
        check(&lost, &three.lanes),
        Err(SyncError::NoCounter { step: 2 })
    );
}

#[test]
fn a_wrong_class_and_a_wrong_ring_index_are_refused() {
    let m = chain();
    let mut class = m.lanes.clone();
    if let SyncOp::Arrive { class: c, .. } = &mut class[0][0][1] {
        *c = BarrierClass::Mbarrier;
    }
    assert_eq!(
        check(&m, &class),
        Err(SyncError::Class {
            counter: m.steps[0].arrives.unwrap()
        })
    );
    let mut ring = m.lanes.clone();
    let at = (ring[0][0].iter())
        .rposition(|op| matches!(op, SyncOp::Play { .. }))
        .unwrap();
    if let SyncOp::Play { ring_base, .. } = &mut ring[0][0][at] {
        *ring_base += 1;
    }
    assert!(matches!(check(&m, &ring), Err(SyncError::Ring { .. })));
}

#[test]
fn a_play_dropped_or_out_of_order_is_refused() {
    let m = chain();
    let cut = without(&m.lanes, 0, |op| matches!(op, SyncOp::Play { .. }));
    assert_eq!(check(&m, &cut), Err(SyncError::Plays { sm: 0, lane: 0 }));
}

/// B8's ops on a template whose weight is written by a step (no preload).
fn no_preload(_: Template) -> TileOps {
    TileOps {
        preloads: false,
        ..Template::GemvTc.tile_ops()
    }
}

#[test]
fn a_waiting_expert_play_preloads_its_first_stages_weights_and_every_near_miss_is_refused() {
    let m = experts();
    // The match: every down play that waits, and only those, takes one preload of its ring's
    // first loads, a tile's stages past the ring's capped at the ring (68 → 4, 3 → 3); the
    // down's tile is B8's 2 stages of inter 512.
    assert_eq!((preload_loads(68), preload_loads(3)), (RING_STAGES, 3));
    let preloads = |lanes: &[Vec<Vec<SyncOp>>]| {
        (lanes.iter().flatten().flatten())
            .filter(|op| matches!(op, SyncOp::Preload { .. }))
            .copied()
            .collect::<Vec<_>>()
    };
    let down_plays = (m.streams.iter().flatten()).filter(|e| e.step == 1).count();
    let got = preloads(&m.lanes);
    assert_eq!(got.len(), down_plays);
    let stages = B8.k_steps(512);
    assert!((got.iter()).all(|op| matches!(*op, SyncOp::Preload { loads, .. } if loads == stages)));
    assert_eq!(check(&m, &m.lanes), Ok(()));
    // Near-miss: a dense chain's down waits the same way, and takes none: its preload costs more
    // than it saves (#69).
    assert!(preloads(&chain().lanes).is_empty());
    // A template that does not preload takes none, and a preload of it is refused.
    let none = insert_with(&m, no_preload).unwrap();
    assert!(preloads(&none).is_empty());
    assert!(matches!(
        check_with(&m, &m.lanes, no_preload),
        Err(SyncError::Preload { .. })
    ));
    // Near-misses on the first lane with a preload: one load more, another ring index, another
    // entry, and moved before the release ahead of it (its next op no longer its play).
    let (sm, lane, at) = (m.lanes.iter().enumerate())
        .flat_map(|(sm, l)| l.iter().enumerate().map(move |(lane, ops)| (sm, lane, ops)))
        .find_map(|(sm, lane, ops)| {
            let at = ops
                .iter()
                .position(|op| matches!(op, SyncOp::Preload { .. }))?;
            Some((sm, lane, at))
        })
        .unwrap();
    let SyncOp::Preload { entry, .. } = m.lanes[sm][lane][at] else {
        unreachable!()
    };
    assert!(at > 0, "a release before the preload");
    let with = |f: &dyn Fn(&mut Vec<SyncOp>)| {
        let mut lanes = m.lanes.clone();
        f(&mut lanes[sm][lane]);
        check(&m, &lanes)
    };
    let set = |op: &mut SyncOp, d: (u32, u32, u32)| {
        if let SyncOp::Preload {
            entry,
            ring_base,
            loads,
        } = op
        {
            (*entry, *ring_base, *loads) = (*entry + d.0, *ring_base + d.1, *loads + d.2);
        }
    };
    for d in [(0, 0, 1), (0, 1, 0), (1, 0, 0)] {
        assert_eq!(
            with(&|ops| set(&mut ops[at], d)),
            Err(SyncError::Preload {
                sm: sm as u32,
                lane: lane as u32,
                entry: entry + d.0
            }),
            "{d:?}"
        );
    }
    assert!(matches!(
        with(&|ops| {
            let p = ops.remove(at);
            ops.insert(at - 1, p);
        }),
        Err(SyncError::Preload { .. })
    ));
}
