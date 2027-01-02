// SPDX-License-Identifier: Apache-2.0
//! ONE BUCKET'S MEGAKERNEL PROGRAM, AS STATIC DATA (#62 §2, §6; #15 stage 4, E2).
//!
//! A tape's steps split into segments (#15 T1, the segment rule): each maximal run of steps whose
//! opcode has a megakernel template ([`template_of`]) is one [`MegaSegment`], one persistent
//! cooperative launch of one CTA per SM; each other step stays a launch of today's chain. A
//! segment's boundary is a kernel boundary, so it brings the visibility rules for free. The tape
//! holds its megakernel segments (`CudaTape::mega`), and `CudaTape::validate` refuses a tape that
//! plays a ported step any other way.
//!
//! Inside a megakernel segment, the program is E2's encoding: one stream per SM of run-length
//! [`Entry`]s, `(step, tile range)`, in the order that SM plays them, and one [`Counter`] per
//! cross-SM dependency, which the step that produces its value arrives on and the steps that read
//! it wait for. Every field is a constant the compiler emits; the executor reads it and decides
//! nothing.
//!
//! The TkTape (#62 §3, stage 5) is this program over TK-level device ops: a template's tile is the
//! [`DeviceOp`]s its [`TileOps`] list, each op coloured by the [`WarpRole`] that runs it
//! ([`DeviceOp::role`]). An SM runs [`Template::lanes`] lanes of a template at once, each lane one
//! producer share and one consumer share of the executor's warps with its own ring; the warp
//! colouring gives every [`Entry`] its lane, so each lane's tiles are the entries naming it, in
//! stream order.

use serde::Serialize;

use crate::executor::{LANES, Op, lane_slot};
use crate::machine::{BarrierClass, H100_SXM, WarpRole};
use crate::step::CudaStep;
use crate::step::act_quant_fold_takes;
use crate::tape::sequences;
use crate::template::{
    ACT_QUANT, ACT_QUANT_LANES, B8, B8_BF16, B8_BF16_LANES, B8_BF16_WIDE, B8_BF16_WIDE_LANES,
    B8_LANES, B8_WIDE, B8_WIDE_LANES, GATE_UP_LANES, GDN_DECODE, GDN_DECODE_LANES, GemvElem,
    GemvTcShape, Lanes, narrow_epilogue, wide_box,
};

/// The SMs a program is written for: one stream each, one CTA on each at launch.
pub const PROGRAM_SMS: usize = H100_SXM.sms as usize;

/// What a megakernel template computes: one variant per opcode the executor dispatches. The
/// executor's dispatch and the partition pass's tile count both read it; neither reads `CudaStep`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub enum Template {
    /// B8 (`template::B8`): a tile is 64 output rows of one member over the whole K, against one
    /// block of 32 activation rows.
    GemvTc,
    /// [`Self::GemvTc`] of at most `template::NARROW_ROWS` rows: its epilogue only theirs
    /// (`template::narrow_epilogue`).
    GemvTcNarrow,
    /// [`Self::GemvTc`] over `template::B8_WIDE`'s 64-row block.
    GemvTcWide,
    /// The gate/up pair over B8's block: a tile is 32 output columns, the gate's and the up's same
    /// rows over the whole K, then their act.
    GateUpTc,
    /// [`Self::GateUpTc`] of at most `template::NARROW_ROWS` rows, as [`Self::GemvTcNarrow`].
    GateUpTcNarrow,
    /// [`Self::GateUpTc`] over `template::B8_WIDE`'s block.
    GateUpTcWide,
    /// The act's quantization (`template::ACT_QUANT`): a tile is 2,048 columns of one row.
    QuantAct,
    /// [`Self::GemvTc`] of one row whose tile quantizes its input, a gate/up pair's act, into its
    /// activation box itself (`step::CudaStep::GemvQuantTcFp8`): its ring loads the weight and the
    /// stage's bf16 chunk of the act. Its one row takes the narrow epilogue.
    GemvQuantTc,
    /// The bf16 GEMV (`template::B8_BF16`, #83 3.3): [`Self::GemvTc`]'s tile over bf16 boxes,
    /// unscaled, any `n` (its last tile's rows past `n` never stored).
    GemvBf16,
    /// [`Self::GemvBf16`] of at most `template::NARROW_ROWS` rows, as [`Self::GemvTcNarrow`].
    GemvBf16Narrow,
    /// [`Self::GemvBf16`] over `template::B8_BF16_WIDE`'s 64-row block.
    GemvBf16Wide,
    /// The GDN decode (`template::GDN_DECODE`, #83 3.4): a tile is one sequence's one key head,
    /// its value heads' state streamed through the lane's ring a 16-row box a stage.
    GdnDecode,
}

const _: () = {
    let mut m = 1;
    while m <= B8_WIDE.act_rows {
        assert!(
            !act_quant_fold_takes(m, B8.rows) || narrow_epilogue(m),
            "a folded quantization's rows take the narrow epilogue"
        );
        m += 1;
    }
};

impl Template {
    /// The GEMV template of a step of `m` activation rows over `elem` boxes: B8's box (or its
    /// bf16 twin's), its epilogue narrow to `template::NARROW_ROWS` rows
    /// (`template::narrow_epilogue`), or the wide box past B8's (`template::wide_box`).
    pub const fn gemv(elem: GemvElem, m: u32) -> Self {
        match (elem, wide_box(m), narrow_epilogue(m)) {
            (GemvElem::E4m3, true, _) => Self::GemvTcWide,
            (GemvElem::E4m3, false, true) => Self::GemvTcNarrow,
            (GemvElem::E4m3, false, false) => Self::GemvTc,
            (GemvElem::Bf16, true, _) => Self::GemvBf16Wide,
            (GemvElem::Bf16, false, true) => Self::GemvBf16Narrow,
            (GemvElem::Bf16, false, false) => Self::GemvBf16,
        }
    }

    /// The gate/up pair's template of a step of `m` activation rows, as [`Self::gemv`].
    pub const fn gate_up(m: u32) -> Self {
        if wide_box(m) {
            Self::GateUpTcWide
        } else if narrow_epilogue(m) {
            Self::GateUpTcNarrow
        } else {
            Self::GateUpTc
        }
    }

    /// The GEMV shape a ring template's tile plays; `None` for the quantization.
    pub const fn shape(self) -> Option<&'static GemvTcShape> {
        match self {
            Self::GemvTc
            | Self::GemvTcNarrow
            | Self::GateUpTc
            | Self::GateUpTcNarrow
            | Self::GemvQuantTc => Some(&B8),
            Self::GemvTcWide | Self::GateUpTcWide => Some(&B8_WIDE),
            Self::GemvBf16 | Self::GemvBf16Narrow => Some(&B8_BF16),
            Self::GemvBf16Wide => Some(&B8_BF16_WIDE),
            Self::QuantAct | Self::GdnDecode => None,
        }
    }

    /// The device ops one tile runs.
    pub const fn tile_ops(self) -> TileOps {
        match self {
            // A ring stage per K step: its TMA load, then the WGMMA over it; then the epilogue (the
            // scales, the residual or the act) and the store of the tile's outputs. A folded
            // quantization's TMA load brings its stage's chunk of the pair's bf16 act, which the
            // WGMMA's warps quantize into the activation box; a play's first load also brings its
            // pair's partial row maxima (`executor::FOLD_LANDING`).
            Self::GemvTc
            | Self::GemvTcNarrow
            | Self::GemvTcWide
            | Self::GateUpTc
            | Self::GateUpTcNarrow
            | Self::GateUpTcWide
            | Self::GemvQuantTc
            | Self::GemvBf16
            | Self::GemvBf16Narrow
            | Self::GemvBf16Wide => TileOps {
                per_stage: &[DeviceOp::TmaLoad, DeviceOp::Wgmma],
                per_tile: &[DeviceOp::Epilogue, DeviceOp::Store],
            },
            // The row's amax (its pair's row maxima) and its chunk's bytes, from ordinary loads.
            Self::QuantAct => TileOps {
                per_stage: &[],
                per_tile: &[DeviceOp::Epilogue, DeviceOp::Store],
            },
            // A ring stage per state box: its bulk load, then the scan over it; then the conv's
            // ring, the state and the gated norm's output, by ordinary stores.
            Self::GdnDecode => TileOps {
                per_stage: &[DeviceOp::TmaLoad, DeviceOp::Scan],
                per_tile: &[DeviceOp::Epilogue, DeviceOp::Store],
            },
        }
    }

    /// The lanes of this template one SM runs at once (`template::Lanes`, checked against the
    /// executor's warp roles and shared memory where it is declared).
    pub const fn lanes(self) -> Lanes {
        match self {
            Self::GemvTc | Self::GemvTcNarrow | Self::GemvQuantTc => B8_LANES,
            Self::GemvTcWide => B8_WIDE_LANES,
            Self::GateUpTc | Self::GateUpTcNarrow | Self::GateUpTcWide => GATE_UP_LANES,
            Self::QuantAct => ACT_QUANT_LANES,
            Self::GemvBf16 | Self::GemvBf16Narrow => B8_BF16_LANES,
            Self::GemvBf16Wide => B8_BF16_WIDE_LANES,
            Self::GdnDecode => GDN_DECODE_LANES,
        }
    }

    /// The ring stages one tile of a GEMV step of `k` columns loads: the tile's per-stage ops'
    /// trip count, and the colouring's latency for it. None for the quantization and the GDN
    /// decode (whose stages are its value heads', `template_of`'s).
    pub const fn stages(self, k: u32) -> u32 {
        match self.shape() {
            Some(shape) => shape.k_steps(k),
            None => 0,
        }
    }
}

/// A ported step's template, its tiles and each tile's ring stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ported {
    pub template: Template,
    pub tiles: u32,
    pub stages: u32,
}

/// The template a step plays in the megakernel, its tile count and a tile's stages; `None` for a
/// step whose opcode is not ported (a legacy step). The one place an opcode joins the megakernel:
/// one lowering per opcode (#15), so a step is ported or legacy by its opcode, never by its shape.
/// The compiler's segment rule reads it, and so does [`crate::tape::CudaTape::validate`], which
/// refuses a tape whose program plays a step the other way.
pub fn template_of(step: &CudaStep) -> Option<Ported> {
    // A ring template's tiles: one stream of the weight per block of the box's activation rows.
    let ring = |template: Template, tiles: u32, m: u32, k: u32| {
        let blocks = template.shape().map_or(1, |s| s.blocks(m));
        Ported {
            template,
            tiles: tiles * blocks,
            stages: template.stages(k),
        }
    };
    let e4m3 = |m| Template::gemv(GemvElem::E4m3, m);
    let bf16 = |m| Template::gemv(GemvElem::Bf16, m);
    let group = |g: &crate::step::GemmGroupBf16, shape: &GemvTcShape| {
        (g.members().iter().flatten())
            .map(|m| shape.tiles(m.n))
            .sum()
    };
    match *step {
        CudaStep::GemvTcFp8(g) => Some(ring(e4m3(g.m), B8.tiles(g.n), g.m, g.k)),
        CudaStep::GemvGroupTcFp8(g) => Some(ring(e4m3(g.m), group(&g, &B8), g.m, g.k)),
        CudaStep::Gemv(g) => Some(ring(bf16(g.m), B8_BF16.tiles(g.n), g.m, g.k)),
        CudaStep::GemvGroup(g) => Some(ring(bf16(g.m), group(&g, &B8_BF16), g.m, g.k)),
        CudaStep::GateUpTcFp8(t) => {
            let g = t.fold.gate;
            Some(ring(Template::gate_up(g.m), B8.pair_tiles(g.n), g.m, g.k))
        }
        CudaStep::GemvQuantTcFp8(g) => Some(ring(Template::GemvQuantTc, B8.tiles(g.n), g.m, g.k)),
        CudaStep::ActQuantFp8(q) => Some(Ported {
            template: Template::QuantAct,
            tiles: ACT_QUANT.tiles(q.rows, q.cols),
            stages: 0,
        }),
        // A key head of each of the bucket's sequences (`tape::sequences`), each its value heads'
        // state boxes; `validate` holds the step to the geometry the template takes.
        CudaStep::GdnDecode(g) => Some(Ported {
            template: Template::GdnDecode,
            tiles: GDN_DECODE.tiles(sequences(g.rows), g.num_k_heads),
            stages: GDN_DECODE.stages(g.num_v_heads / g.num_k_heads.max(1)),
        }),
        _ => None,
    }
}

/// A TK-level device op: the TkTape's vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub enum DeviceOp {
    /// A TMA load of one ring stage (`tma::load_async`).
    TmaLoad,
    /// A warpgroup MMA over one ring stage (`mma::mma_abt`).
    Wgmma,
    /// The register epilogue over a tile's accumulators.
    Epilogue,
    /// The store of a tile's outputs to the global arena, by ordinary (generic-proxy) stores.
    Store,
    /// The consumer's pass over one ring stage by ordinary shared loads (a GDN state box into
    /// registers), which it releases before it computes on them.
    Scan,
    /// The store of a tile's outputs to the global arena by TMA (the async proxy), which drains
    /// (`cp.async.bulk.wait_group 0`) before the tile's release (#62 §4 rule 3).
    TmaStore,
}

impl DeviceOp {
    /// The warp colour of the op: the role whose warps run it. The one place an op is coloured;
    /// it is `WarpRole`'s own statement of what each role does.
    pub const fn role(self) -> WarpRole {
        match self {
            Self::TmaLoad => WarpRole::Producer,
            Self::Wgmma | Self::Scan | Self::Epilogue | Self::Store | Self::TmaStore => {
                WarpRole::Consumer
            }
        }
    }
}

/// The device ops of one tile: `per_stage` once per ring stage, in order, then `per_tile` once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileOps {
    pub per_stage: &'static [DeviceOp],
    pub per_tile: &'static [DeviceOp],
}

impl TileOps {
    /// Every op of the tile, once each.
    pub fn ops(&self) -> impl Iterator<Item = DeviceOp> + '_ {
        self.per_stage.iter().chain(self.per_tile).copied()
    }

    /// Whether the tile runs `op`.
    pub fn runs(&self, op: DeviceOp) -> bool {
        self.ops().any(|o| o == op)
    }

    /// The role that stores the tile's outputs: the role that releases them.
    pub fn storer(&self) -> Option<WarpRole> {
        (self.ops())
            .find(|o| matches!(o, DeviceOp::Store | DeviceOp::TmaStore))
            .map(DeviceOp::role)
    }

    /// Whether `role` runs an op of the tile.
    pub fn on(&self, role: WarpRole) -> bool {
        self.ops().any(|o| o.role() == role)
    }

    /// The ops a tile of `stages` ring stages runs, coloured, per role in `WarpRole::ALL` order.
    pub fn per_role(&self, stages: u32) -> [u32; WarpRole::ALL.len()] {
        let mut ops = [0; WarpRole::ALL.len()];
        for op in self.per_stage {
            ops[op.role().index()] += stages;
        }
        for op in self.per_tile {
            ops[op.role().index()] += 1;
        }
        ops
    }
}

/// One run of a step's tiles on one SM's lane: tiles `first .. first + count` of step `step`, in
/// order, on lane `lane` (below its template's [`Template::lanes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Entry {
    /// The step's index in its tape.
    pub step: u32,
    pub first: u32,
    pub count: u32,
    pub lane: u32,
}

/// A cross-SM dependency's counter: every tile of `producer` arrives on it once, so a reader of
/// the value waits for `arrivals` past its forward's base.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Counter {
    /// The step whose tiles arrive.
    pub producer: u32,
    /// Its arrivals a forward: the producer's tile count, so a reader sees every tile's writes.
    pub arrivals: u32,
}

/// One step's place in a megakernel segment: the template that computes it, its tiles, the
/// counter it arrives on and the counters it waits for before its first tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct MegaStep {
    /// The step's index in its tape.
    pub step: u32,
    pub template: Template,
    pub tiles: u32,
    /// Its ring stages a tile ([`Template::stages`] of its K).
    pub stages: u32,
    /// Its wave level (scratchy's `wave_levels`, `CudaCanonical::levels`): the warp colouring's
    /// priority.
    pub level: u32,
    /// The index of the counter this step's tiles arrive on (in [`MegaSegment::counters`]); none
    /// when no later step of the segment waits on it.
    pub arrives: Option<u32>,
    /// The counters it waits for, by index; at most [`MAX_WAITS`].
    pub waits: &'static [u32],
}

/// The most cross-SM dependencies one step waits for: a step reads at most four arena operands
/// (`step::StepExtents::reads`).
pub const MAX_WAITS: usize = 4;

/// One persistent launch: its steps, its counters, and each SM's stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct MegaSegment {
    pub steps: &'static [MegaStep],
    pub counters: &'static [Counter],
    /// One stream per SM, [`PROGRAM_SMS`] of them, each its SM's entries in play order: a lane
    /// plays the entries naming it, in this order.
    pub streams: &'static [&'static [Entry]],
    /// Per SM, per lane: the lane's synced program (#65), its [`SyncOp`]s in order.
    pub lanes: &'static [&'static [&'static [SyncOp]]],
}

/// One op of a lane's synced program (#62 §4, stage 6): one-sided, its pairing derived from the
/// program's edges (a [`Self::Wait`] on a counter pairs with every [`Self::Arrive`] on it), never
/// stated. A TMA load's expected bytes are the load's attribute, not a sync op.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum SyncOp {
    /// The lane's `role` acquires counter `counter` (in [`MegaSegment::counters`]) at its
    /// forward's target, `arrivals` past the forward's base: the role's elected thread spins with
    /// an acquire (`GridCounter::wait` for a [`BarrierClass::GridCounter`]), then the role's named
    /// barrier (`template::named_barrier`) passes its warps (#62 §4 rule 1).
    Wait {
        #[serde(serialize_with = "serialize_role")]
        role: WarpRole,
        counter: u32,
        #[serde(serialize_with = "serialize_class")]
        class: BarrierClass,
    },
    /// `fence.proxy.async.global` by the lane's `role`, after its acquire and before a TMA load
    /// that reads another SM's ordinary stores (rule 2).
    FenceProxyAsync {
        #[serde(serialize_with = "serialize_role")]
        role: WarpRole,
    },
    /// The lane plays the tiles of its SM's stream entry `entry`, its ring's first load of them
    /// its `ring_base`-th: the ring's stage and phase parity are `Ring::stage`/`Ring::phase` of it.
    Play { entry: u32, ring_base: u32 },
    /// The lane's `role` drains its TMA stores (`cp.async.bulk.wait_group 0`) before its release
    /// (rule 3).
    DrainStores {
        #[serde(serialize_with = "serialize_role")]
        role: WarpRole,
    },
    /// The lane's `role` releases `count` arrivals on counter `counter`: the role's named barrier
    /// first, so every warp's stores precede the elected thread's release add. Unconditional: no
    /// data decides whether it runs.
    Arrive {
        #[serde(serialize_with = "serialize_role")]
        role: WarpRole,
        counter: u32,
        count: u32,
        #[serde(serialize_with = "serialize_class")]
        class: BarrierClass,
    },
}

impl MegaSegment {
    /// The segment as the executor reads it (`executor`'s ABI): every lane's synced program as
    /// [`Op`]s, SM by SM and lane by lane, back to back, and each lane's `(first op, ops)` at
    /// [`lane_slot`]. A play names its step by its place in [`Self::steps`] and carries its stream
    /// entry's tiles; a wait carries its counter's arrivals a launch. Barrier classes are not
    /// encoded: the compiler admits a segment only when the executor plays every class in it
    /// (`executor::plays`, `sm_assign`'s `ProgramError::Unplayable`).
    pub fn device_program(&self) -> (Vec<Op>, Vec<u32>) {
        let mut ops = Vec::new();
        let mut lanes = vec![0u32; 2 * lane_slot(PROGRAM_SMS as u32, 0)];
        for (sm, programs) in self.lanes.iter().enumerate() {
            for (lane, program) in programs.iter().enumerate().take(LANES as usize) {
                let slot = lane_slot(sm as u32, lane as u32);
                lanes[2 * slot] = ops.len() as u32;
                lanes[2 * slot + 1] = program.len() as u32;
                ops.extend(program.iter().map(|op| self.device_op(sm, op)));
            }
        }
        (ops, lanes)
    }

    fn device_op(&self, sm: usize, op: &SyncOp) -> Op {
        match *op {
            SyncOp::Wait { role, counter, .. } => {
                Op::wait(role, counter, self.counters[counter as usize].arrivals)
            }
            SyncOp::FenceProxyAsync { role } => Op::fence_proxy_async(role),
            SyncOp::Play { entry, ring_base } => {
                let e = self.streams[sm][entry as usize];
                let at = (self.steps.iter())
                    .position(|s| s.step == e.step)
                    .expect("a stream names only its segment's steps");
                Op::play(at as u32, e.first, e.count, ring_base)
            }
            SyncOp::DrainStores { role } => Op::drain_stores(role),
            SyncOp::Arrive {
                role,
                counter,
                count,
                ..
            } => Op::arrive(role, counter, count),
        }
    }
}

/// A [`WarpRole`] as its variant, for the emitted statics (the facts crate holds no serde).
fn serialize_role<S: serde::Serializer>(role: &WarpRole, s: S) -> Result<S::Ok, S::Error> {
    let variant = match role {
        WarpRole::Producer => "Producer",
        WarpRole::Consumer => "Consumer",
    };
    s.serialize_unit_variant("WarpRole", role.index() as u32, variant)
}

/// A [`BarrierClass`] as its variant, for the emitted statics.
fn serialize_class<S: serde::Serializer>(class: &BarrierClass, s: S) -> Result<S::Ok, S::Error> {
    let (index, variant) = match class {
        BarrierClass::Named => (0, "Named"),
        BarrierClass::Mbarrier => (1, "Mbarrier"),
        BarrierClass::GridCounter => (2, "GridCounter"),
        BarrierClass::PeerFlag => (3, "PeerFlag"),
    };
    s.serialize_unit_variant("BarrierClass", index, variant)
}
