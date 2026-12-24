// SPDX-License-Identifier: Apache-2.0
//! THE EXECUTOR'S DEVICE ABI (#67, #62 §6), ONE PLACE FOR THE HOST AND THE DEVICE.
//!
//! A megakernel segment reaches the device as flat data the runtime writes once at load (E2, T5)
//! and the executor (`oxide/crates/executor`) reads; neither restates the layout:
//!
//! - **Ops.** Each SM's lanes' synced programs (`program::SyncOp`, stage 6), each op one [`Op`]
//!   of [`OP_WORDS`] words, every lane's ops back to back. A [`Op::play`] carries its stream
//!   entry's step, tiles and ring base itself, so the device reads no stream beside the ops.
//! - **Lanes.** Per SM, per lane ([`LANES`] of them), the `(first op, ops)` of its program:
//!   [`lane_slot`] is its index.
//! - **Steps.** Per step of the segment, by its place in the segment, its template's operands: a
//!   [`GemvTcArgs`] for [`TemplateId::GemvTc`].
//! - **Counters.** One `u32` grid counter per counter of the segment, never reset, and its
//!   arrivals a launch; one epoch per SM, the launches that SM has played: a wait's target is
//!   [`target`] of the two.
//!
//! The executor fetches its lanes' ops into shared memory [`CHUNK`] ops at a time, double
//! buffered (TK's `prototype/interpreter/`). The maps, steps, ops and lanes table are one
//! read-only head, back to back before the counters, which the grid prefetches into L2 at start,
//! each CTA its [`PREFETCH_LINE`]s.

use crate::counter::Target;
use crate::machine::{BarrierClass, H100_SXM, H100_WARP_SPEC, WarpRole};
use crate::template::{B8, B8_LANES, Footprint, SMEM_ALIGN};
use crate::tma::TileBox;

/// The lanes the executor runs on one SM: the most any template takes (B8's, today's only).
pub const LANES: u32 = B8_LANES.get();

/// The executor's CTA: every warp of [`H100_WARP_SPEC`], one CTA on each SM.
pub const THREADS: u32 = H100_WARP_SPEC.threads(&H100_SXM);

/// The executor's entry point in its cubin, and the near-miss's (E5): the names `build.rs` holds
/// the built cubin to and the runtime loads.
pub const ENTRY: &str = "executor";
pub const NEAR_MISS_ENTRY: &str = "executor_near_miss";

/// Words in one [`Op`].
pub const OP_WORDS: usize = 8;

/// Ops a lane's instruction buffer holds: what one fetch moves.
pub const CHUNK: u32 = 8;

/// One instruction buffer's bytes; a lane holds two.
pub const CHUNK_BYTES: u32 = CHUNK * OP_WORDS as u32 * 4;

/// The bytes one `prefetch.global.L2` of the segment's head brings in: an L2 line.
pub const PREFETCH_LINE: usize = 128;

/// One tensor map's bytes in the head, each at a multiple of them (`CUtensorMap`'s 64-byte
/// alignment, and a whole L2 line).
pub const MAP_BYTES: usize = 128;

/// What one lane of the executor takes of its CTA: the widest template lane, B8's.
pub const LANE_FOOTPRINT: Footprint = B8.footprint();

/// The warps of the producer warpgroup that fetch a lane's ops, beside its template's producer
/// warps: one a lane.
pub const FETCH_WARPS: u32 = 1;

/// The warp arrivals that release one of a lane's instruction buffers: every warp of the lane that
/// reads its ops (its template's producer and consumer warps).
pub const OP_READERS: u32 = LANE_FOOTPRINT.producer_warps + LANE_FOOTPRINT.consumer_warps;

/// The executor's dynamic shared memory: the alignment room, each lane's ring, then each lane's
/// two instruction buffers.
pub const SMEM: u32 = SMEM_ALIGN + LANES * (LANE_FOOTPRINT.smem + 2 * CHUNK_BYTES);

const _: () = assert!(
    SMEM <= H100_SXM.smem_per_block,
    "the executor's rings and instruction buffers fit a CTA's shared memory"
);
const _: () = assert!(
    LANE_FOOTPRINT.smem.is_multiple_of(SMEM_ALIGN) && CHUNK_BYTES.is_multiple_of(16),
    "each lane's ring starts 1024-aligned and each instruction buffer 16-aligned"
);
const _: () = assert!(
    LANES * (LANE_FOOTPRINT.producer_warps + FETCH_WARPS)
        <= H100_WARP_SPEC.role(WarpRole::Producer).warps
        && LANES * LANE_FOOTPRINT.consumer_warps <= H100_WARP_SPEC.role(WarpRole::Consumer).warps,
    "each lane's warps are its own"
);

/// Whether the executor plays a sync op of barrier class `class`: a grid counter's acquire and
/// release. The compiler refuses a segment with a counter of any other class at expansion
/// (`sm_assign`), so a program the executor cannot play does not compile.
pub const fn plays(class: BarrierClass) -> bool {
    matches!(class, BarrierClass::GridCounter)
}

/// The slot of SM `sm`'s lane `lane` in the lanes table.
pub const fn lane_slot(sm: u32, lane: u32) -> usize {
    (sm * LANES + lane) as usize
}

/// The target a wait on a counter of `arrivals` a launch acquires, on an SM that has played
/// `epoch` launches: every arrival of this launch on top of every earlier launch's. Modular, as
/// the counter is ([`Target`]).
pub const fn target(epoch: u32, arrivals: u32) -> Target {
    Target(epoch.wrapping_mul(arrivals)).after(arrivals)
}

/// What an [`Op`] does: `program::SyncOp`'s variants, one each.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpCode {
    Wait = 1,
    FenceProxyAsync = 2,
    Play = 3,
    DrainStores = 4,
    Arrive = 5,
}

/// One op of a lane's program: its [`OpCode`], the role that runs it (a play's both roles), then
/// its operands.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Op(pub [u32; OP_WORDS]);

impl Op {
    const fn of(code: OpCode, role: u32, a: u32, b: u32, c: u32, d: u32) -> Self {
        Self([code as u32, role, a, b, c, d, 0, 0])
    }

    /// The lane's `role` acquires counter `counter`, of `arrivals` a launch, at its launch's
    /// [`target`].
    pub const fn wait(role: WarpRole, counter: u32, arrivals: u32) -> Self {
        Self::of(OpCode::Wait, role.index() as u32, counter, arrivals, 0, 0)
    }

    /// `fence.proxy.async.global` by the lane's `role`.
    pub const fn fence_proxy_async(role: WarpRole) -> Self {
        Self::of(OpCode::FenceProxyAsync, role.index() as u32, 0, 0, 0, 0)
    }

    /// The lane plays tiles `first .. first + count` of the segment's step `step`, its ring's
    /// first load of them its `ring_base`-th.
    pub const fn play(step: u32, first: u32, count: u32, ring_base: u32) -> Self {
        Self::of(OpCode::Play, 0, step, first, count, ring_base)
    }

    /// The lane's `role` drains its TMA stores.
    pub const fn drain_stores(role: WarpRole) -> Self {
        Self::of(OpCode::DrainStores, role.index() as u32, 0, 0, 0, 0)
    }

    /// The lane's `role` releases `count` arrivals on counter `counter`.
    pub const fn arrive(role: WarpRole, counter: u32, count: u32) -> Self {
        Self::of(OpCode::Arrive, role.index() as u32, counter, count, 0, 0)
    }

    pub const fn code(&self) -> u32 {
        self.0[0]
    }

    /// The role index (`WarpRole::index`) that runs a wait, fence, drain or arrive.
    pub const fn role(&self) -> u32 {
        self.0[1]
    }

    /// A wait's or an arrive's counter; a play's step.
    pub const fn a(&self) -> u32 {
        self.0[2]
    }

    /// A wait's arrivals a launch; an arrive's count; a play's first tile.
    pub const fn b(&self) -> u32 {
        self.0[3]
    }

    /// A play's tile count.
    pub const fn c(&self) -> u32 {
        self.0[4]
    }

    /// A play's ring base.
    pub const fn d(&self) -> u32 {
        self.0[5]
    }
}

/// The template a step plays: the first word of its operands.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemplateId {
    /// B8 (`template::B8`), dense, one activation row, bf16 store.
    GemvTc = 1,
}

/// The members a [`GemvTcArgs`] holds: B8's.
pub const GEMV_TC_MEMBERS: usize = 3;

/// One B8 step's operands, as the executor reads them: the activation row's tensor map and
/// per-row scale, and per member its weight's map, its weight scales, its output and residual
/// (`[1, n]` bf16; 0 with `add` 0) and its rows; the first tile of members 1 and 2 (the tile
/// count for an absent one), the K steps and the K tail (`[tail_from, tail_to)` of the last
/// step's columns, empty when `k` is a multiple of 128). Every address a device address; every
/// map 64-aligned global memory the runtime encoded at load.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemvTcArgs {
    pub template: u32,
    pub start1: u32,
    pub start2: u32,
    pub k_steps: u32,
    pub tail_from: u32,
    pub tail_to: u32,
    pub add: u32,
    pub _pad: u32,
    pub x_map: u64,
    pub a_scale: u64,
    pub w_map: [u64; GEMV_TC_MEMBERS],
    pub w_scale: [u64; GEMV_TC_MEMBERS],
    pub out: [u64; GEMV_TC_MEMBERS],
    pub residual: [u64; GEMV_TC_MEMBERS],
    pub n: [u32; GEMV_TC_MEMBERS],
    pub _pad2: u32,
}

impl GemvTcArgs {
    /// The K steps and the K tail of a `k`-wide row (`gemv_fp8_tc.cu`'s `b8_tail`).
    pub const fn k_shape(k: u32) -> (u32, u32, u32) {
        let rem = k - (k - 1) / B8.k_step * B8.k_step;
        let atom = GEMV_TC_WEIGHT.swizzle_bytes / GEMV_TC_WEIGHT.elem_bytes;
        (B8.k_steps(k), rem, rem.div_ceil(atom) * atom)
    }
}

/// B8's weight box (`st_fp8e4m3<64, 256>`, 128-byte swizzle): what the runtime encodes a weight's
/// map by and the executor's weight tile is (`oxide/crates/executor` holds its type to it).
pub const GEMV_TC_WEIGHT: TileBox = TileBox {
    elem_bytes: 1,
    rows: B8.rows,
    cols: B8.k_step,
    swizzle_bytes: 128,
};

/// B8's activation box (`st_fp8e4m3<32, 256>`, 128-byte swizzle).
pub const GEMV_TC_ACT: TileBox = TileBox {
    elem_bytes: 1,
    rows: B8.act_rows,
    cols: B8.k_step,
    swizzle_bytes: 128,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_lanes_fit_with_their_instruction_buffers() {
        assert_eq!(LANES, 2);
        assert_eq!(THREADS, 384);
        assert_eq!(SMEM, 1024 + 2 * (98_304 + 512));
        assert_eq!(core::mem::size_of::<Op>(), 32);
        assert_eq!(core::mem::size_of::<GemvTcArgs>(), 160);
    }

    #[test]
    fn the_executor_plays_grid_counters_only() {
        assert!(plays(BarrierClass::GridCounter));
        for c in [
            BarrierClass::Named,
            BarrierClass::Mbarrier,
            BarrierClass::PeerFlag,
        ] {
            assert!(!plays(c));
        }
    }

    #[test]
    fn the_k_tail_is_b8s() {
        assert_eq!(GemvTcArgs::k_shape(5120), (20, 256, 256));
        assert_eq!(GemvTcArgs::k_shape(2112), (9, 64, 128));
        assert_eq!(GemvTcArgs::k_shape(704), (3, 192, 256));
    }

    #[test]
    fn a_target_is_this_launchs_arrivals_on_every_earlier_launchs() {
        assert_eq!(target(0, 132), Target(132));
        assert_eq!(target(2, 132), Target(396));
        // Past the wrap, the target wraps with the counter.
        let e = u32::MAX / 132 + 1;
        assert_eq!(
            target(e, 132),
            Target(e.wrapping_mul(132).wrapping_add(132))
        );
    }
}
