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
//! - **Steps.** Per step of the segment, by its place in the segment, its template's operands, one
//!   [`STEP_BYTES`] record each, its first word its [`TemplateId`]: a [`GemvTcArgs`] for a GEMV
//!   or a gate/up pair, a [`QuantActArgs`] for the act's quantization, a [`GdnDecodeArgs`] for
//!   the GDN decode.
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
use crate::template::{
    ACT_QUANT, ACT_QUANT_LANES, B8, B8_BF16, B8_BF16_LANES, B8_BF16_WIDE, B8_BF16_WIDE_LANES,
    B8_LANES, B8_WIDE, B8_WIDE_LANES, Footprint, GATE_UP_BOX_COLS, GATE_UP_FOOTPRINT,
    GATE_UP_LANES, GATE_UP_ROWS, GDN_DECODE, GDN_DECODE_LANES, GemvTcShape, SMEM_ALIGN,
};
use crate::tma::TileBox;

/// The lanes the executor runs on one SM: every template's.
pub const LANES: u32 = B8_LANES.get();

const _: () = assert!(
    B8_WIDE_LANES.get() == LANES
        && GATE_UP_LANES.get() == LANES
        && ACT_QUANT_LANES.get() == LANES
        && B8_BF16_LANES.get() == LANES
        && B8_BF16_WIDE_LANES.get() == LANES
        && GDN_DECODE_LANES.get() == LANES,
    "every template runs the executor's lanes"
);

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

/// What one lane of the executor takes of its CTA: the widest template lane, the gate/up pair's
/// (B8's ring, then its exchange).
pub const LANE_FOOTPRINT: Footprint = GATE_UP_FOOTPRINT;

const _: () = assert!(
    B8.footprint().smem <= LANE_FOOTPRINT.smem
        && B8_WIDE.footprint().smem <= LANE_FOOTPRINT.smem
        && B8_BF16.footprint().smem <= LANE_FOOTPRINT.smem
        && B8_BF16_WIDE.footprint().smem <= LANE_FOOTPRINT.smem
        && ACT_QUANT.footprint().smem <= LANE_FOOTPRINT.smem
        && GDN_DECODE.footprint().smem <= LANE_FOOTPRINT.smem,
    "every template's lane fits the executor's"
);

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
    /// B8 (`template::B8`): dense, bf16 store, its `m` activation rows WGMMA's columns.
    GemvTc = 1,
    /// [`Self::GemvTc`] over [`B8_WIDE`]'s box.
    GemvTcWide = 2,
    /// The gate/up pair over B8's box: the gate's and the up's f32 sums, then the act of the two,
    /// rounded once to bf16.
    GateUpTc = 3,
    /// [`Self::GateUpTc`] over [`B8_WIDE`]'s box.
    GateUpTcWide = 4,
    /// The act's quantization (`template::ACT_QUANT`).
    QuantAct = 5,
    /// [`Self::GemvTc`] of one row whose input is a gate/up pair's bf16 act, quantized by the
    /// tile itself: each stage's chunk of the row, loaded beside its weight, into the activation
    /// box, at the scale of the pair's partial row maxima. Its epilogue is the narrow one.
    GemvQuantTc = 6,
    /// [`Self::GemvTc`] whose epilogue takes only the first `template::NARROW_ROWS` rows.
    GemvTcNarrow = 7,
    /// [`Self::GateUpTc`] whose epilogue takes only the first `template::NARROW_ROWS` rows.
    GateUpTcNarrow = 8,
    /// The bf16 GEMV (`template::B8_BF16`, #83 3.3): [`Self::GemvTc`]'s K loop over bf16 boxes
    /// and bf16 WGMMAs, its epilogue unscaled (no weight or activation scales), its stores masked
    /// to the member's `n` rows (a last tile's rows past them are TMA's zero fill).
    GemvBf16 = 9,
    /// [`Self::GemvBf16`] whose epilogue takes only the first `template::NARROW_ROWS` rows.
    GemvBf16Narrow = 10,
    /// [`Self::GemvBf16`] over `template::B8_BF16_WIDE`'s box.
    GemvBf16Wide = 11,
    /// The GDN decode (`template::GDN_DECODE`, #83 3.4): a tile is one sequence's one key head.
    GdnDecode = 12,
}

/// The bytes of one step's operands: every template's record is this size.
pub const STEP_BYTES: usize = 192;

/// The stages of a lane's ring: one sequence of loads over every template the lane plays (its
/// semaphores' phases), so every ring template takes them.
pub const RING_STAGES: u32 = B8.stages;

const _: () = assert!(
    B8_WIDE.stages == RING_STAGES
        && B8_BF16.stages == RING_STAGES
        && B8_BF16_WIDE.stages == RING_STAGES
);

/// A GDN sequence row's slot when it is a padding sequence's (`[NO_SLOT, 0, 0, 0]`), and a KV
/// slot or block id that is none.
pub const NO_SLOT: u32 = u32::MAX;

/// The gate/up pair's act codes (`step::GatedOp::code`, which the runtime holds to them): SwiGLU's
/// `silu(gate) · up` and GeGLU's `gelu_tanh(gate) · up`.
pub const ACT_SILU: u32 = 0;
pub const ACT_GELU: u32 = 1;

/// The partial row maxima of a gate/up pair over `n` columns: one per gate warp of each of its
/// tiles a block (`template::GemvTcShape::pair_tiles`, two gate warps a tile), each a row's `|act|`
/// maximum over the warp's 16 columns. Each is written once a launch, so none is reset; the
/// quantization takes their max (exact in any order). Row `r`'s are `[r · parts, (r + 1) · parts)`.
pub const fn amax_parts(n: u32) -> u32 {
    2 * B8.pair_tiles(n)
}

/// Where a folded quantization's ring stage lands its loads in its activation box ([`GEMV_TC_ACT`]:
/// two 128-byte swizzle atoms of B8's activation rows). Each atom's row 0 holds the quantized row
/// the tile writes, the one WGMMA column a store reads at one row (`step::act_quant_fold_takes`),
/// so every load lands past it: the stage's bf16 chunk of the row at `chunk` (atom 1's row 1), and
/// with the play's first stage its pair's partial row maxima ([`amax_parts`]), the first
/// `parts[0].1` at `parts[0].0` (atom 0's rows 1..), the rest at `parts[1].0` (past the chunk).
/// Each is a byte offset in the box; each part is an f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FoldLanding {
    pub chunk: u32,
    pub parts: [(u32, u32); 2],
}

impl FoldLanding {
    /// Whether a play's first stage lands `parts` partial row maxima: at most both runs, in whole
    /// 16-byte bulk copies (four parts each).
    pub const fn lands(&self, parts: u32) -> bool {
        parts <= self.parts[0].1 + self.parts[1].1 && parts.is_multiple_of(4)
    }
}

pub const FOLD_LANDING: FoldLanding = {
    let b = GEMV_TC_ACT;
    let atom = b.rows * b.swizzle_bytes;
    let chunk = atom + b.swizzle_bytes;
    let rest = chunk + 2 * b.cols;
    FoldLanding {
        chunk,
        parts: [
            (b.swizzle_bytes, (atom - b.swizzle_bytes) / 4),
            (rest, (2 * atom - rest) / 4),
        ],
    }
};

const _: () = {
    let b = GEMV_TC_ACT;
    let l = FOLD_LANDING;
    assert!(
        b.elem_bytes == 1 && b.cols == B8.k_step && b.cols / b.swizzle_bytes == 2,
        "a folded stage's activation box is B8's: two atoms of e4m3"
    );
    assert!(
        l.chunk.is_multiple_of(16)
            && l.parts[0].0.is_multiple_of(16)
            && l.parts[1].0.is_multiple_of(16)
            && l.parts[0].1.is_multiple_of(4),
        "each landing is 16-aligned, and the first run whole bulk copies"
    );
};

/// The members a [`GemvTcArgs`] holds: B8's.
pub const GEMV_TC_MEMBERS: usize = 3;

/// One GEMV or gate/up pair step's operands, as the executor reads them: the activation rows'
/// tensor map (`[m, k]` of the template's element) and per-row scales, and per member its
/// weight's map, its weight scales, its output and residual (`[m, n]` bf16; its output with `add`
/// 0) and its rows; the
/// first tile of members 1 and 2 of a block (the block's tiles for an absent one), the tiles a
/// block of the box's activation rows takes (`blocks`, block-major: tile `t` is block
/// `t / block_tiles`), the K steps and the K tail (`[tail_from, tail_to)` of the last step's
/// columns, empty when `k` is a multiple of 128 bytes), the rows `m` and the gate/up's act code
/// (`step::GatedOp::code`). A pair's member 0 is its gate, member 1 its up, its output member 0's;
/// its `amax` is its act's partial row maxima ([`amax_parts`] a row, `m` rows). A
/// [`TemplateId::GemvQuantTc`] loads its pair's with its play's first stage: `parts` of them, and
/// its input row as the pair's bf16 act at `x_bf16`, `k` columns. A GEMV reads none of the four.
/// An unscaled (bf16) GEMV has no `a_scale` (0), and its `w_scale` is each member's own `[n, k]`
/// bf16 weight, which only the near-miss reads (its probe: a tile's first row's first element).
/// Every address a device address; every map 64-aligned global memory the runtime encoded at
/// load.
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
    pub m: u32,
    pub block_tiles: u32,
    pub act: u32,
    pub amax: u64,
    pub x_map: u64,
    pub a_scale: u64,
    pub w_map: [u64; GEMV_TC_MEMBERS],
    pub w_scale: [u64; GEMV_TC_MEMBERS],
    pub out: [u64; GEMV_TC_MEMBERS],
    pub residual: [u64; GEMV_TC_MEMBERS],
    pub n: [u32; GEMV_TC_MEMBERS],
    pub parts: u32,
    pub x_bf16: u64,
    pub k: u32,
    pub _pad: u32,
}

impl GemvTcArgs {
    /// The K steps and the K tail of a `k`-wide row at `shape`'s K step (`gemv_fp8_tc.cu`'s
    /// `b8_tail` at B8's): the last step's `[from, to)` past `k`, `to` its whole 128-byte atoms
    /// (an atom's elements are `shape`'s: 128 e4m3, 64 bf16).
    pub const fn k_shape(shape: &GemvTcShape, k: u32) -> (u32, u32, u32) {
        let rem = k - (k - 1) / shape.k_step * shape.k_step;
        let atom = GEMV_SWIZZLE_BYTES / shape.elem.bytes();
        (shape.k_steps(k), rem, rem.div_ceil(atom) * atom)
    }
}

/// One act quantization step's operands: the bf16 activation `x [m, n]`, its e4m3 bytes `q [m, n]`
/// and per-row f32 scales `scale [m]`, the tiles a row takes (`template::ACT_QUANT`'s chunks), and
/// its gate/up pair's partial row maxima (the pair's [`GemvTcArgs::amax`], `parts` a row).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantActArgs {
    pub template: u32,
    pub m: u32,
    pub n: u32,
    pub chunks: u32,
    pub parts: u32,
    pub _pad0: u32,
    pub x: u64,
    pub q: u64,
    pub scale: u64,
    pub amax: u64,
    pub _pad: [u64; 17],
}

/// One GDN decode step's operands (`template::GDN_DECODE`): its geometry (`nk` key heads, `nv`
/// value heads, `heads = nv / nk` a key head, the conv's `conv_dim` channels), the query scale and
/// the gated norm's `eps`; the GDN sequence region (`[S, 4]` u32, `[slot, q_len, fresh, 0]` a
/// sequence); its arena operands, each `[S, ·]` bf16 (`qkv [S, conv_dim]`, `z` and `out
/// [S, nv · head_v]`, `a` and `b [S, nv]`); its weight bundle's parts (`step::gdn_bundle`, all
/// f32: `conv1d [conv_dim, K]`, `a_log` and `dt_bias [nv]`, `norm [head_v]`); and its layer's
/// state buffers, slot `slot`'s conv ring `[conv_dim, K − 1]` at `slot · conv_dim · (K − 1)` f32
/// and its state `[nv, head_v, head_k]` at `slot · nv · head_v · head_k`. Tile `t` is sequence
/// `t / nk`'s key head `t % nk`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GdnDecodeArgs {
    pub template: u32,
    pub nk: u32,
    pub nv: u32,
    pub heads: u32,
    pub conv_dim: u32,
    pub scale: f32,
    pub eps: f32,
    pub _pad0: u32,
    pub sequence: u64,
    pub qkv: u64,
    pub z: u64,
    pub a: u64,
    pub b: u64,
    pub out: u64,
    pub conv1d: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub norm: u64,
    pub conv_state: u64,
    pub ssm_state: u64,
    pub _pad: [u64; 8],
}

const _: () = assert!(
    size_of::<GemvTcArgs>() == STEP_BYTES
        && size_of::<QuantActArgs>() == STEP_BYTES
        && size_of::<GdnDecodeArgs>() == STEP_BYTES,
    "every template's operands are one record size"
);

/// The swizzle span of every tensor-core GEMV box: 128 bytes, TK's widest.
pub const GEMV_SWIZZLE_BYTES: u32 = 128;

/// `shape`'s weight box: `rows × k_step` of its element, 128-byte swizzled. The one rule every
/// GEMV weight box below is, so the runtime's map and the executor's tile are one shape.
pub const fn weight_box(shape: &GemvTcShape) -> TileBox {
    TileBox {
        elem_bytes: shape.elem.bytes(),
        rows: shape.rows,
        cols: shape.k_step,
        swizzle_bytes: GEMV_SWIZZLE_BYTES,
    }
}

/// `shape`'s activation box: `act_rows × k_step` of its element, 128-byte swizzled.
pub const fn act_box(shape: &GemvTcShape) -> TileBox {
    TileBox {
        rows: shape.act_rows,
        ..weight_box(shape)
    }
}

/// B8's weight box (`st_fp8e4m3<64, 256>`, 128-byte swizzle): what the runtime encodes a weight's
/// map by and the executor's weight tile is (`oxide/crates/executor` holds its type to it).
pub const GEMV_TC_WEIGHT: TileBox = weight_box(&B8);

/// B8's activation box (`st_fp8e4m3<32, 256>`, 128-byte swizzle).
pub const GEMV_TC_ACT: TileBox = act_box(&B8);

/// [`B8_WIDE`]'s weight box (`st_fp8e4m3<64, 128>`).
pub const GEMV_TC_WIDE_WEIGHT: TileBox = weight_box(&B8_WIDE);

/// [`B8_WIDE`]'s activation box (`st_fp8e4m3<64, 128>`).
pub const GEMV_TC_WIDE_ACT: TileBox = act_box(&B8_WIDE);

/// [`B8_BF16`]'s weight box (`st_bf<64, 128>`) and activation box (`st_bf<32, 128>`).
pub const GEMV_BF16_WEIGHT: TileBox = weight_box(&B8_BF16);
pub const GEMV_BF16_ACT: TileBox = act_box(&B8_BF16);

/// [`B8_BF16_WIDE`]'s weight box (`st_bf<64, 64>`) and activation box (`st_bf<64, 64>`).
pub const GEMV_BF16_WIDE_WEIGHT: TileBox = weight_box(&B8_BF16_WIDE);
pub const GEMV_BF16_WIDE_ACT: TileBox = act_box(&B8_BF16_WIDE);

/// The gate/up pair's weight box over either activation box (`st_fp8e4m3<32, 128>`): one half of
/// one 128-byte atom of its weight tile.
pub const GATE_UP_WEIGHT: TileBox = TileBox {
    elem_bytes: 1,
    rows: GATE_UP_ROWS,
    cols: GATE_UP_BOX_COLS,
    swizzle_bytes: GEMV_SWIZZLE_BYTES,
};

const _: () = {
    let (w, a) = (GEMV_BF16_WEIGHT, GEMV_BF16_ACT);
    let (ww, wa) = (GEMV_BF16_WIDE_WEIGHT, GEMV_BF16_WIDE_ACT);
    assert!(
        w.bytes() == GEMV_TC_WEIGHT.bytes()
            && a.bytes() == GEMV_TC_ACT.bytes()
            && ww.bytes() == GEMV_TC_WIDE_WEIGHT.bytes()
            && wa.bytes() == GEMV_TC_WIDE_ACT.bytes(),
        "each bf16 box is its fp8 twin's bytes"
    );
    assert!(
        w.cols * w.elem_bytes == 2 * GEMV_SWIZZLE_BYTES
            && ww.cols * ww.elem_bytes == GEMV_SWIZZLE_BYTES,
        "a bf16 K step is whole 128-byte atoms"
    );
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_lanes_fit_with_their_instruction_buffers() {
        assert_eq!(LANES, 2);
        assert_eq!(THREADS, 384);
        assert_eq!(SMEM, 1024 + 2 * (98_304 + 8192 + 512));
        assert_eq!(core::mem::size_of::<Op>(), 32);
        assert_eq!(core::mem::size_of::<GemvTcArgs>(), 192);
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
        assert_eq!(GemvTcArgs::k_shape(&B8, 5120), (20, 256, 256));
        assert_eq!(GemvTcArgs::k_shape(&B8, 2112), (9, 64, 128));
        assert_eq!(GemvTcArgs::k_shape(&B8, 704), (3, 192, 256));
        // At the wide box's 128-wide K step a tail is one atom's.
        assert_eq!(GemvTcArgs::k_shape(&B8_WIDE, 5120), (40, 128, 128));
        assert_eq!(GemvTcArgs::k_shape(&B8_WIDE, 2112), (17, 64, 128));
        assert_eq!(GemvTcArgs::k_shape(&B8_WIDE, 704), (6, 64, 128));
        // bf16: a 128-byte atom is 64 elements, so a `k` that is a multiple of 8 but not of 64
        // has a tail; the bf16 GEMV's `k` is any multiple of 8 (`step::GEMV_BF16_MULTIPLE`).
        assert_eq!(GemvTcArgs::k_shape(&B8_BF16, 5120), (40, 128, 128));
        assert_eq!(GemvTcArgs::k_shape(&B8_BF16, 2816), (22, 128, 128));
        assert_eq!(GemvTcArgs::k_shape(&B8_BF16, 2112), (17, 64, 64));
        assert_eq!(GemvTcArgs::k_shape(&B8_BF16, 520), (5, 8, 64));
        assert_eq!(GemvTcArgs::k_shape(&B8_BF16_WIDE, 4096), (64, 64, 64));
        assert_eq!(GemvTcArgs::k_shape(&B8_BF16_WIDE, 520), (9, 8, 64));
    }

    #[test]
    fn the_bf16_boxes_are_their_shapes_in_two_byte_elements() {
        assert_eq!(
            (
                GEMV_BF16_WEIGHT.elem_bytes,
                GEMV_BF16_WEIGHT.rows,
                GEMV_BF16_WEIGHT.cols
            ),
            (2, 64, 128)
        );
        assert_eq!((GEMV_BF16_ACT.rows, GEMV_BF16_ACT.cols), (32, 128));
        assert_eq!(
            (GEMV_BF16_WIDE_WEIGHT.rows, GEMV_BF16_WIDE_WEIGHT.cols),
            (64, 64)
        );
        assert_eq!((GEMV_BF16_WIDE_ACT.rows, GEMV_BF16_WIDE_ACT.cols), (64, 64));
        assert_eq!(
            GEMV_TC_WEIGHT,
            TileBox {
                elem_bytes: 1,
                rows: 64,
                cols: 256,
                swizzle_bytes: 128
            }
        );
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
