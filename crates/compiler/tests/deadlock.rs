// SPDX-License-Identifier: Apache-2.0
//! Stage 7's fixtures (#66): the deadlock check accepts the synced programs the passes build, and
//! refuses one near-miss of each of its five properties, naming the property. No toolchain and no
//! GPU.

use scratchy_target_cuda::counter::Target;
use scratchy_target_cuda::executor::RING_STAGES;
use scratchy_target_cuda::machine::{BarrierClass, WarpRole};
use scratchy_target_cuda::program::{DeviceOp, SyncOp, Template, TileOps};
use scratchy_target_cuda::step::{
    CudaStep, ExpertGateUpActBf16, ExpertGateUpTcFp8, ExpertGemvBf16, ExpertProjection, GatedOp,
    GemmBf16, MoeWeight, PairRows,
};
use scratchy_target_cuda::tape::{ArenaOffset, WeightIx};
use scratchy_target_cuda::template::B8;
use scratchy_target_cuda_compiler::canonical::fold_act_quants;
use scratchy_target_cuda_compiler::deadlock::{
    Blocked, Deadlock, check, check_with, template_stages,
};
use scratchy_target_cuda_compiler::sm_assign::{BuiltMega, BuiltSegment, program};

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

/// gate → down: every down tile waits on every gate tile, on every SM.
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
/// gate/up tile, on every SM; the down preloads.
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

fn under(m: &BuiltMega, lanes: &[Vec<Vec<SyncOp>>]) -> Result<(), Deadlock> {
    check_with(m, lanes, Template::tile_ops, template_stages)
}

#[test]
fn the_passes_programs_are_accepted() {
    assert_eq!(check(&chain()), Ok(()));
    let three = mega(&[
        gemv(0, 1, 17_408, 5120),
        gemv(1, 2, 5120, 17_408),
        gemv(2, 3, 1024, 5120),
    ]);
    assert_eq!(check(&three), Ok(()));
}

#[test]
fn the_mlp_programs_are_accepted_at_every_box() {
    // gate/up → act quantization → down: the pair and the down over B8's box to 32 rows and the
    // wide box past them, the quantization with no ring between them on the same lanes; and at
    // one row the pair → the down that quantizes its input.
    use scratchy_target_cuda::step::{
        GateUpActBf16, GateUpKernel, GateUpTcFp8, GatedOp, GemvSplit,
    };
    const MLP_SLOT: u64 = 1 << 22;
    for m in [1, 8, 32, 33, 64] {
        let proj = |b| GemmBf16 {
            a: ArenaOffset(0),
            b: WeightIx(b),
            c: ArenaOffset(MLP_SLOT),
            m,
            n: 17_408,
            k: 5120,
            residual: None,
        };
        let t = GateUpTcFp8 {
            fold: GateUpActBf16 {
                gate: proj(0),
                up: proj(1),
                out: ArenaOffset(MLP_SLOT),
                kernel: GateUpKernel::GemvFp8(GemvSplit { splits: 1 }),
                act: GatedOp::Silu,
            },
        };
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
        assert_eq!(check(&mega(&steps)), Ok(()), "m={m}");
        // The one-row down with the quantization folded in: the pair, then the down.
        let (folded, _) = fold_act_quants(steps.to_vec(), vec![0, 1, 2]);
        assert_eq!(folded.len(), 3 - usize::from(m == 1), "m={m}");
        assert_eq!(check(&mega(&folded)), Ok(()), "m={m}: folded");
    }
}

#[test]
fn property_1_a_wait_no_arrival_can_meet_is_refused() {
    // A lane waits on a step's own counter before playing it: the counter never reaches its
    // target. gate → down → out: the down's counter is the out's.
    let m = mega(&[
        gemv(0, 1, 17_408, 5120),
        gemv(1, 2, 5120, 17_408),
        gemv(2, 3, 1024, 5120),
    ]);
    let mut lanes = m.lanes.clone();
    let down = m.steps[1].arrives.expect("the out waits on the down");
    let ops = &mut lanes[0][1];
    let play = (ops.iter())
        .position(|op| matches!(*op, SyncOp::Play { entry, .. } if m.streams[0][entry as usize].step == 1))
        .expect("SM 0 plays the down's first tile on lane 1");
    ops.insert(
        play,
        SyncOp::Wait {
            role: WarpRole::Consumer,
            counter: down,
            class: BarrierClass::GridCounter,
        },
    );
    let Err(Deadlock::ProgramOrder { blocked }) = under(&m, &lanes) else {
        panic!("not refused by program order");
    };
    assert!(blocked.contains(&(
        0,
        1,
        WarpRole::Consumer,
        Blocked::Counter {
            counter: down,
            have: m.counters[down as usize].arrivals - 1,
            need: m.counters[down as usize].arrivals
        }
    )));
    let msg = Deadlock::ProgramOrder { blocked }.to_string();
    assert!(msg.starts_with("property 1 (program order)"), "{msg}");
}

#[test]
fn property_1_a_cycle_across_sms_is_refused() {
    // SM 0's gate release moved after the down's wait: SM 0 waits for every gate tile, its own
    // among them, before it releases them.
    let m = chain();
    let mut lanes = m.lanes.clone();
    let ops = &mut lanes[0][1];
    let arrive = ops
        .iter()
        .position(|op| matches!(op, SyncOp::Arrive { .. }))
        .unwrap();
    let a = ops.remove(arrive);
    ops.push(a);
    assert!(matches!(
        under(&m, &lanes),
        Err(Deadlock::ProgramOrder { .. })
    ));
}

/// A tile that holds every stage's load until its last (a per-tile WGMMA over the whole ring):
/// it fits only a ring of a tile's stages.
fn holds_the_tile(_: Template) -> TileOps {
    TileOps {
        per_stage: &[DeviceOp::TmaLoad],
        per_tile: &[DeviceOp::Wgmma, DeviceOp::Epilogue, DeviceOp::Store],
        preloads: false,
    }
}

#[test]
fn property_2_a_tile_deeper_than_its_ring_is_refused() {
    // A gate tile's 20 stages, held at once, through B8's 4-stage ring: the producer stops at
    // load 4 and the consumer at its tile's last load.
    let m = chain();
    let got = check_with(&m, &m.lanes, holds_the_tile, template_stages);
    assert_eq!(
        got,
        Err(Deadlock::RingCapacity {
            sm: 0,
            lane: 0,
            load: template_stages(Template::GemvTc)
        })
    );
    assert!(
        got.unwrap_err()
            .to_string()
            .starts_with("property 2 (ring capacity)")
    );
    // Accepted: the same tiles through a ring as deep as the deepest (the down's, k = 17,408).
    assert_eq!(B8.k_steps(17_408), 68);
    assert_eq!(check_with(&m, &m.lanes, holds_the_tile, |_| 68), Ok(()));
    // Near-miss: one stage short of it, refused on the down's lane.
    assert!(matches!(
        check_with(&m, &m.lanes, holds_the_tile, |_| 67),
        Err(Deadlock::RingCapacity { .. })
    ));
}

#[test]
fn property_3_a_program_not_one_cta_per_sm_is_refused() {
    let m = chain();
    let got = under(&m, &m.lanes[..131]);
    assert_eq!(got, Err(Deadlock::CoResidency { sms: 131 }));
    assert!(
        got.unwrap_err()
            .to_string()
            .starts_with("property 3 (co-residency)")
    );
}

#[test]
fn property_4_a_ring_index_a_phase_off_is_refused() {
    // SM 0 lane 1's down play starts its ring a full ring past its last load: its producer's first
    // load of it would wait on a barrier two phases past the parity it reads.
    let m = chain();
    let mut lanes = m.lanes.clone();
    let ops = &mut lanes[0][1];
    let at = (ops.iter())
        .rposition(|op| matches!(op, SyncOp::Play { .. }))
        .unwrap();
    let SyncOp::Play { ring_base, .. } = &mut ops[at] else {
        unreachable!()
    };
    *ring_base += 2 * template_stages(Template::GemvTc);
    let got = under(&m, &lanes);
    assert!(
        matches!(got, Err(Deadlock::PhaseAliasing { sm: 0, lane: 1, .. })),
        "{got:?}"
    );
    assert!(
        got.unwrap_err()
            .to_string()
            .starts_with("property 4 (phase aliasing)")
    );
}

#[test]
fn property_5_a_counter_past_its_compares_lead_is_refused() {
    // One release of more arrivals than the modular compare tells apart.
    let m = chain();
    let mut lanes = m.lanes.clone();
    let release = (lanes[0][0].iter_mut())
        .find_map(|op| match op {
            SyncOp::Arrive { count, .. } => Some(count),
            _ => None,
        })
        .unwrap();
    *release = Target::MAX_LEAD;
    let got = under(&m, &lanes);
    assert!(
        matches!(got, Err(Deadlock::CounterWrap { counter: 0, .. })),
        "{got:?}"
    );
    assert!(
        got.unwrap_err()
            .to_string()
            .starts_with("property 5 (counter wrap)")
    );
}

#[test]
fn a_preload_past_its_ring_is_refused_and_the_inserters_pass() {
    // The experts' preloads (each down tile's 2 weight boxes before the wait) pass.
    let m = experts();
    let first = (m.lanes.iter().enumerate())
        .flat_map(|(sm, l)| l.iter().enumerate().map(move |(lane, ops)| (sm, lane, ops)))
        .find(|(_, _, ops)| ops.iter().any(|op| matches!(op, SyncOp::Preload { .. })));
    let Some((sm, lane, _)) = first else {
        panic!("the experts' down preloads")
    };
    assert_eq!(under(&m, &m.lanes), Ok(()));
    // Near-miss: weight boxes past the ring, into the stage the play's first load still holds.
    let mut lanes = m.lanes.clone();
    for op in lanes[sm][lane].iter_mut() {
        if let SyncOp::Preload { loads, .. } = op {
            *loads = RING_STAGES + 1;
        }
    }
    let got = under(&m, &lanes);
    assert!(
        matches!(got, Err(Deadlock::PhaseAliasing { sm: s, lane: l, .. })
            if (s, l) == (sm as u32, lane as u32)),
        "{got:?}"
    );
}
