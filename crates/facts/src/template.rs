// SPDX-License-Identifier: Apache-2.0
//! EACH TEMPLATE'S TILE SHAPE (#62 §2).
//!
//! A template's device code (`oxide/`) writes its shared tiles and its ring from these consts, and
//! the partition pass (`crates/compiler`) splits a step into the tiles the template computes by
//! the same consts: one shape, read by both, so a tile instruction is always one template tile.
//!
//! The decode GEMVs take `m` activation rows (#69): a WGMMA column is one row, so one activation
//! box of `act_rows` rows rides one stream of the weight ([`GemvTcShape::blocks`] past it), the
//! rows past `m` TMA's zero fill: [`B8`]'s box to 32 rows, [`B8_WIDE`]'s past them ([`wide_box`],
//! the one place a box is picked). To [`NARROW_ROWS`] rows B8's epilogue takes only the
//! accumulator columns those rows are ([`narrow_epilogue`]): the code a play runs once is the
//! code it fetches cold (#69).
//!
//! The decode bf16 GEMVs (#83 3.3) play [`B8_BF16`] and [`B8_BF16_WIDE`]: B8's shapes over bf16
//! boxes at half the K step, each box the bytes of its fp8 twin's, picked by the same two rules.

use crate::machine::{H100_SXM, H100_WARP_SPEC, MachineFacts, WarpRole, WarpSpecFacts};

/// The element a tensor-core GEMV's weight and activation boxes hold, and what its weight carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemvElem {
    /// e4m3, a per-channel fp8 weight's: its rows' f32 scales beside it, and the activation rows
    /// quantized with theirs.
    E4m3,
    /// bf16, an unquantized weight's (the lm_head, the 35B's GDN projections): no scales.
    Bf16,
}

impl GemvElem {
    /// One element's bytes.
    pub const fn bytes(self) -> u32 {
        match self {
            Self::E4m3 => 1,
            Self::Bf16 => 2,
        }
    }

    /// Whether the weight's rows and the activation's carry f32 scales the epilogue applies.
    pub const fn scaled(self) -> bool {
        matches!(self, Self::E4m3)
    }
}

/// The tensor-core decode GEMV's shape (B8, `oxide/crates/spike-b8`): a CTA's `rows` weight rows
/// over the whole K, `k_step` columns a ring stage, against an activation box of `act_rows` rows
/// (WGMMA's N: one activation row a column), through a ring of `stages`, every box of `elem`s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemvTcShape {
    /// Weight rows a tile: the WGMMA's M side.
    pub rows: u32,
    /// K columns a ring stage loads.
    pub k_step: u32,
    /// The activation box's rows: the WGMMA's N side.
    pub act_rows: u32,
    /// Ring stages.
    pub stages: u32,
    /// The boxes' element.
    pub elem: GemvElem,
}

impl GemvTcShape {
    /// The tiles one member of `n` output rows takes: one a `rows` rows.
    pub const fn tiles(&self, n: u32) -> u32 {
        n.div_ceil(self.rows)
    }

    /// The ring stages a `k`-wide row takes: the K loop's trip count.
    pub const fn k_steps(&self, k: u32) -> u32 {
        k.div_ceil(self.k_step)
    }

    /// The activation blocks `m` rows take: one an `act_rows` rows, each block's tiles one stream
    /// of the weight.
    pub const fn blocks(&self, m: u32) -> u32 {
        m.div_ceil(self.act_rows)
    }

    /// The gate/up pair's tiles over `n` output columns, one block (`Template::GateUpTc`): a tile's
    /// weight rows are [`GATE_UP_ROWS`] gate rows, then the same rows of the up.
    pub const fn pair_tiles(&self, n: u32) -> u32 {
        n.div_ceil(GATE_UP_ROWS)
    }

    /// The bytes the pair's up warps hand its gate warps a tile: two warps' accumulators
    /// (`rt_fl<16, act_rows>`, `act_rows / 2` f32 a thread).
    pub const fn pair_exchange(&self) -> u32 {
        2 * 32 * (self.act_rows / 2) * 4
    }
}

/// The bytes a lane's consumer warps exchange through shared memory, past the widest ring (B8's):
/// the pair's up values at the widest box, or the quantization's four warp maxima.
pub const EXCHANGE_BYTES: u32 = B8_WIDE.pair_exchange();

/// B8: 64 weight rows by a 256-wide K step, against WGMMA's n32, through 4 stages.
pub const B8: GemvTcShape = GemvTcShape {
    rows: 64,
    k_step: 256,
    act_rows: 32,
    stages: 4,
    elem: GemvElem::E4m3,
};

/// B8 past its box's rows: the same 64 weight rows against WGMMA's n64, a 64-row activation box,
/// through B8's 4 stages at half its K step. A lane's ring is one sequence of loads over every
/// template it plays (its semaphores' phases), so every template takes B8's stages; each of this
/// shape's stages (its weight box, then its activation box, 16 KiB) lies inside B8's weight box of
/// the same stage, so a lane can play the two in either order.
pub const B8_WIDE: GemvTcShape = GemvTcShape {
    rows: B8.rows,
    k_step: B8.k_step / 2,
    act_rows: 64,
    stages: B8.stages,
    elem: GemvElem::E4m3,
};

/// The bf16 B8 (#83 3.3): [`B8`] at half its K step, so each of its boxes is [`B8`]'s bytes, its
/// rows' and its activation rows' as B8's: a lane's ring plays it and the fp8 templates in any
/// order behind the same semaphores, phases and ring bases.
pub const B8_BF16: GemvTcShape = GemvTcShape {
    k_step: B8.k_step / 2,
    elem: GemvElem::Bf16,
    ..B8
};

/// [`B8_WIDE`]'s bf16 twin, as [`B8_BF16`] is [`B8`]'s.
pub const B8_BF16_WIDE: GemvTcShape = GemvTcShape {
    k_step: B8_WIDE.k_step / 2,
    elem: GemvElem::Bf16,
    ..B8_WIDE
};

/// Whether `shape` is `twin` in another element: the same rows, activation rows and stages, and
/// each box the twin's bytes, so every stage lies where the twin's does.
const fn twin(shape: &GemvTcShape, twin: &GemvTcShape) -> bool {
    shape.rows == twin.rows
        && shape.act_rows == twin.act_rows
        && shape.stages == twin.stages
        && shape.weight_bytes() == twin.weight_bytes()
        && shape.act_bytes() == twin.act_bytes()
}

const _: () = assert!(
    twin(&B8_BF16, &B8) && twin(&B8_BF16_WIDE, &B8_WIDE),
    "each bf16 shape's boxes are its fp8 twin's bytes, so one lane ring plays both"
);

/// Whether a GEMV of `m` activation rows plays [`B8_WIDE`]: past the rows [`B8`]'s box holds.
pub const fn wide_box(m: u32) -> bool {
    m > B8.act_rows
}

/// The activation rows the narrow epilogue stores: one of WGMMA's 8-column groups (a thread's
/// accumulator values `(j, k, e)` at `16·j + 8·(k / 2) < NARROW_ROWS`), its other values never
/// computed past the K loop.
pub const NARROW_ROWS: u32 = 8;

/// Whether a GEMV of `m` activation rows on [`B8`]'s box takes the narrow epilogue: its rows are
/// [`NARROW_ROWS`]'s. Every value past them is a column no store reads, so the epilogue drops it
/// at compile time; in decode the executor's code is cold at every play (other kernels and the
/// weights' stream evict it), and each value an unrolled epilogue holds is code it fetches.
pub const fn narrow_epilogue(m: u32) -> bool {
    m <= NARROW_ROWS
}

const _: () = assert!(
    NARROW_ROWS.is_multiple_of(8) && NARROW_ROWS <= B8.act_rows,
    "the narrow epilogue's rows are whole 8-column groups of B8's box"
);

const _: () = assert!(
    B8_WIDE.stages == B8.stages && B8_WIDE.stage_bytes() <= B8.rows * B8.k_step,
    "the wide box's stages are B8's, each inside B8's weight box of its stage"
);

/// How a tensor-core GEMV form's tiles cover a member's `n` output rows, either element: the one
/// rule the lowering picks the tensor cores by (`step::gemv_tc_takes`, `step::gemv_bf16_takes`) and
/// the executor masks a tile's rows by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemvRows {
    /// Any non-zero `n`: a last tile's weight rows past `n` are TMA's zero fill, their scales
    /// never loaded and their outputs never stored. The GEMV and the GEMV group (#83 3.3, 3.4).
    Masked,
    /// `n` a non-zero multiple of [`B8`]'s rows, so every row of every tile is the member's: the
    /// gate/up pair (a tile the gate's and the up's same [`GATE_UP_ROWS`] rows) and the expert
    /// forms (the legacy B8 launch's, `gemv_fp8_tc.cu`'s `N_MULTIPLE`).
    Whole,
}

impl GemvRows {
    /// The rows a ring template's tiles take: a gate/up pair's whole, a GEMV's masked.
    pub const fn of_ring(pair: bool) -> Self {
        if pair { Self::Whole } else { Self::Masked }
    }

    /// Whether a tile's rows past the member's `n` are masked (a constant of the template).
    pub const fn masked(self) -> bool {
        matches!(self, Self::Masked)
    }

    /// Whether a member of `n` rows is one this form takes (at most `i32::MAX`, as a map's rows).
    pub const fn takes(self, n: u32) -> bool {
        n != 0
            && n <= i32::MAX as u32
            && match self {
                Self::Masked => true,
                Self::Whole => n.is_multiple_of(B8.rows),
            }
    }
}

/// A GEMV member's output stored head-split (#83 3.4, the Qwen attention's `attn_output_gate`): its
/// `n` weight rows are heads of `2 · head_dim`, each the head's query then its gate, and row `r` of
/// head `h = r / (2·head_dim)`, lane `d = r % (2·head_dim)`, goes to column `h·head_dim + d` of the
/// query `[m, n/2]` when `d < head_dim`, else to column `h·head_dim + d − head_dim` of the gate
/// `[m, n/2]`: `kernels/gate_split_bf16.cu`'s permutation. The one place that law is stated: the
/// lowering folds a split into its GEMV by [`Self::takes`], and the executor's epilogue stores a
/// tile by [`Self::tile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadSplit {
    pub head_dim: u32,
}

impl HeadSplit {
    /// Whether a member of `n` rows stores this split: `head_dim` a non-zero multiple of a tile's
    /// [`B8`] rows (so each tile's rows are one head's query or its gate, never both: 256 is four
    /// tiles of each), and `n` whole heads of query and gate.
    pub const fn takes(self, n: u32) -> bool {
        self.head_dim != 0
            && self.head_dim.is_multiple_of(B8.rows)
            && n != 0
            && n.is_multiple_of(2 * self.head_dim)
    }

    /// Where a tile whose first weight row is `first_row` (a multiple of [`B8`]'s rows) stores:
    /// whether it is a gate's rows, and its first row's column in the query or the gate. Its row
    /// `first_row + l` is that column plus `l`.
    pub const fn tile(self, first_row: u32) -> (bool, u32) {
        let head = first_row / (2 * self.head_dim);
        let lane = first_row % (2 * self.head_dim);
        let gate = lane >= self.head_dim;
        let d = if gate { lane - self.head_dim } else { lane };
        (gate, head * self.head_dim + d)
    }
}

const _: () = assert!(
    B8_WIDE.rows == B8.rows && B8_BF16.rows == B8.rows && B8_BF16_WIDE.rows == B8.rows,
    "every GEMV shape's tile is B8's rows, so a head split's tiles are one head half whatever \
     the box"
);

/// The gate/up pair's output columns a tile: its weight tile's first half the gate's rows (its
/// consumer warps 0 and 1), its second half the same rows of the up (warps 2 and 3).
pub const GATE_UP_ROWS: u32 = B8.rows / 2;

/// The pair's weight box: [`GATE_UP_ROWS`] rows of one 128-byte swizzle atom, two an atom of its
/// weight tile (the gate's half, then the up's), each at its place in the GEMV's weight tile, so
/// the WGMMAs and the K tail read the GEMV's tile.
pub const GATE_UP_BOX_COLS: u32 = 128;

/// The quantization of a tensor-core gate/up's activation (`Template::QuantAct`): a tile is `cols`
/// columns of one activation row. The row's amax is the max of its pair's partials
/// (`executor::amax_parts`, exact in any order); each of a lane's 128 consumer threads quantizes
/// `cols / 128` consecutive columns of the tile's, 16 bytes of bf16 at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActQuantShape {
    pub cols: u32,
}

impl ActQuantShape {
    /// The consumer warps a lane's tile runs on: one warpgroup.
    pub const WARPS: u32 = 4;

    /// The columns one consumer thread quantizes.
    pub const fn thread_cols(&self) -> u32 {
        self.cols / (Self::WARPS * 32)
    }

    /// The tiles one row of `n` columns takes.
    pub const fn chunks(&self, n: u32) -> u32 {
        n.div_ceil(self.cols)
    }

    /// The tiles `m` rows of `n` columns take, row-major: tile `t` is row `t / chunks`.
    pub const fn tiles(&self, m: u32, n: u32) -> u32 {
        m * self.chunks(n)
    }

    /// What one lane holds: its consumer warpgroup (its producer warp idle) and no ring: its
    /// values move through registers, its warps' maxima through the lane's exchange. One alignment
    /// unit stands for its dynamic share.
    pub const fn footprint(&self) -> Footprint {
        Footprint {
            producer_warps: 1,
            consumer_warps: Self::WARPS,
            smem: SMEM_ALIGN,
        }
    }
}

/// The quantization: 2,048 columns a tile, 16 a thread (two 16-byte loads).
pub const ACT_QUANT: ActQuantShape = ActQuantShape { cols: 2048 };

const _: () = assert!(
    ACT_QUANT.thread_cols() == 16
        && GATE_UP_ROWS == 2 * 16
        && B8.k_step.is_multiple_of(GATE_UP_BOX_COLS)
        && B8_WIDE.k_step.is_multiple_of(GATE_UP_BOX_COLS),
    "a quantizing thread's columns are two 16-byte loads; a pair half is two warps' rows; a K step \
     is whole pair boxes"
);

impl GemvTcShape {
    /// One stage's weight box: `rows × k_step` elements.
    pub const fn weight_bytes(&self) -> u32 {
        self.rows * self.k_step * self.elem.bytes()
    }

    /// One stage's activation box: `act_rows × k_step` elements.
    pub const fn act_bytes(&self) -> u32 {
        self.act_rows * self.k_step * self.elem.bytes()
    }

    /// One ring stage's bytes: its weight box and its activation box.
    pub const fn stage_bytes(&self) -> u32 {
        self.weight_bytes() + self.act_bytes()
    }

    /// What one lane of the template holds: one producer warp issuing the ring's loads, one
    /// consumer warpgroup (WGMMA's M of 64 is one warpgroup's), and the ring's stages.
    pub const fn footprint(&self) -> Footprint {
        Footprint {
            producer_warps: 1,
            consumer_warps: 4,
            smem: self.stages * self.stage_bytes(),
        }
    }
}

/// One lane of the gate/up pair over either box: the GEMV's warps, B8's ring (the widest), then
/// the exchange.
pub const GATE_UP_FOOTPRINT: Footprint = Footprint {
    producer_warps: 1,
    consumer_warps: 4,
    smem: B8.footprint().smem + EXCHANGE_BYTES,
};

const _: () = assert!(
    B8_WIDE.footprint().smem <= B8.footprint().smem
        && B8.pair_exchange() <= EXCHANGE_BYTES
        && GATE_UP_FOOTPRINT.smem.is_multiple_of(SMEM_ALIGN),
    "every box's ring is inside B8's, every exchange inside the lane's, and the lane 1024-aligned"
);

/// What one lane of a template takes of the executor's CTA: the warps of each role it runs on and
/// the shared memory its ring holds. A lane plays one tile at a time; an SM's lanes play theirs at
/// once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Footprint {
    pub producer_warps: u32,
    pub consumer_warps: u32,
    pub smem: u32,
}

/// The alignment room a CTA's shared memory keeps once, below its rings (TK's
/// `tma_swizzle_allocator`: a swizzled box's base is 1024-aligned).
pub const SMEM_ALIGN: u32 = 1024;

/// How many lanes of a template one SM runs at once: the most that fit the executor's warp roles
/// and its shared memory, at least one. The warp colouring (#64) gives each tile a lane below
/// this, and the executor runs one ring per lane.
///
/// Built only by [`Lanes::new`], in `const` evaluation, so a template that does not fit one lane
/// does not compile. Five consumer warpgroups exceed the executor's two:
///
/// ```compile_fail
/// use scratchy_target_cuda_facts::machine::{H100_SXM, H100_WARP_SPEC};
/// use scratchy_target_cuda_facts::template::{Footprint, Lanes};
/// const WIDE: Lanes = Lanes::new(
///     &Footprint { producer_warps: 1, consumer_warps: 20, smem: 1024 },
///     &H100_WARP_SPEC,
///     &H100_SXM,
/// );
/// ```
///
/// Five producer warps exceed the producer warpgroup's four:
///
/// ```compile_fail
/// use scratchy_target_cuda_facts::machine::{H100_SXM, H100_WARP_SPEC};
/// use scratchy_target_cuda_facts::template::{Footprint, Lanes};
/// const LOADS: Lanes = Lanes::new(
///     &Footprint { producer_warps: 5, consumer_warps: 4, smem: 1024 },
///     &H100_WARP_SPEC,
///     &H100_SXM,
/// );
/// ```
///
/// A ring one byte past the shared memory a CTA can hold:
///
/// ```compile_fail
/// use scratchy_target_cuda_facts::machine::{H100_SXM, H100_WARP_SPEC};
/// use scratchy_target_cuda_facts::template::{Footprint, Lanes, SMEM_ALIGN};
/// const DEEP: Lanes = Lanes::new(
///     &Footprint { producer_warps: 1, consumer_warps: 4, smem: 227 * 1024 - SMEM_ALIGN + 1 },
///     &H100_WARP_SPEC,
///     &H100_SXM,
/// );
/// ```
///
/// At exactly the capacity, one lane:
///
/// ```
/// use scratchy_target_cuda_facts::machine::{H100_SXM, H100_WARP_SPEC};
/// use scratchy_target_cuda_facts::template::{Footprint, Lanes, SMEM_ALIGN};
/// const FULL: Lanes = Lanes::new(
///     &Footprint { producer_warps: 4, consumer_warps: 8, smem: 227 * 1024 - SMEM_ALIGN },
///     &H100_WARP_SPEC,
///     &H100_SXM,
/// );
/// assert_eq!(FULL.get(), 1);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lanes(u32);

impl Lanes {
    pub const fn new(fp: &Footprint, spec: &WarpSpecFacts, machine: &MachineFacts) -> Self {
        assert!(
            fp.producer_warps > 0 && fp.consumer_warps > 0 && fp.smem > 0,
            "a template lane runs on both roles and holds a ring"
        );
        let producers = spec.role(WarpRole::Producer).warps / fp.producer_warps;
        let consumers = spec.role(WarpRole::Consumer).warps / fp.consumer_warps;
        let smem = (machine.smem_per_block - SMEM_ALIGN) / fp.smem;
        let lanes = min(min(producers, consumers), smem);
        assert!(
            lanes > 0,
            "a template lane exceeds the executor's warp roles or its shared memory"
        );
        assert!(
            named_barrier(lanes - 1, WarpRole::ALL[WarpRole::ALL.len() - 1])
                < machine.named_barriers,
            "the lanes' roles take more named barriers than a CTA has"
        );
        Self(lanes)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

/// The hardware named barrier (`bar.sync id, threads`) one role of one lane syncs its warps on:
/// the drain before its release and the broadcast after its acquire (#65). One per lane and role,
/// past id 0 (`__syncthreads`'); [`Lanes::new`] holds every lane's within the CTA's.
pub const fn named_barrier(lane: u32, role: WarpRole) -> u32 {
    1 + lane * WarpRole::ALL.len() as u32 + role.index() as u32
}

const fn min(a: u32, b: u32) -> u32 {
    if a < b { a } else { b }
}

/// B8's lanes on the H100: two (its 98,304-byte ring twice in 227 KiB; a consumer warpgroup each
/// of the executor's two), as today's B8 runs two CTAs to an SM.
pub const B8_LANES: Lanes = Lanes::new(&B8.footprint(), &H100_WARP_SPEC, &H100_SXM);

/// [`B8_WIDE`]'s lanes, the gate/up pair's, and the quantization's: two each.
pub const B8_WIDE_LANES: Lanes = Lanes::new(&B8_WIDE.footprint(), &H100_WARP_SPEC, &H100_SXM);
pub const GATE_UP_LANES: Lanes = Lanes::new(&GATE_UP_FOOTPRINT, &H100_WARP_SPEC, &H100_SXM);
pub const ACT_QUANT_LANES: Lanes = Lanes::new(&ACT_QUANT.footprint(), &H100_WARP_SPEC, &H100_SXM);

/// The bf16 shapes' lanes: their fp8 twins' footprints, two each.
pub const B8_BF16_LANES: Lanes = Lanes::new(&B8_BF16.footprint(), &H100_WARP_SPEC, &H100_SXM);
pub const B8_BF16_WIDE_LANES: Lanes =
    Lanes::new(&B8_BF16_WIDE.footprint(), &H100_WARP_SPEC, &H100_SXM);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_member_takes_a_tile_per_64_rows_rounding_up() {
        assert_eq!(B8.tiles(17_408), 272);
        assert_eq!(B8.tiles(64), 1);
        assert_eq!(B8.tiles(65), 2);
        assert_eq!(B8.k_steps(5120), 20);
        assert_eq!(B8.k_steps(2112), 9);
    }

    #[test]
    fn a_gemvs_tiles_are_masked_and_a_pairs_whole() {
        assert_eq!(GemvRows::of_ring(false), GemvRows::Masked);
        assert_eq!(GemvRows::of_ring(true), GemvRows::Whole);
        // Masked: any non-zero `n`, the 27B's GDN a + b's 48 among them.
        for n in [1, 40, 48, 64, 100, 5120] {
            assert!(GemvRows::Masked.takes(n), "{n}");
        }
        // Whole: a tile's every row, so only multiples of B8's 64 (the near-misses 48 and 100).
        assert_eq!(
            [64, 128, 17_408, 48, 100].map(|n| GemvRows::Whole.takes(n)),
            [true, true, true, false, false]
        );
        for rows in [GemvRows::Masked, GemvRows::Whole] {
            assert!(!rows.takes(0) && !rows.takes(1 << 31), "{rows:?}");
        }
    }

    #[test]
    fn b8_runs_two_lanes_to_an_sm_by_its_consumer_warpgroups_and_its_ring() {
        assert_eq!(B8.footprint().smem, 98_304);
        assert_eq!(B8_LANES.get(), 2);
    }

    #[test]
    fn past_b8s_box_the_wide_box_takes_64_rows_in_b8s_stages() {
        assert_eq!(B8_WIDE.footprint().smem, 4 * (64 + 64) * 128);
        assert_eq!((B8_WIDE.k_steps(5120), B8_WIDE.k_steps(2112)), (40, 17));
        // The box by rows: B8's through 32, the wide one from 33 (the near-miss).
        assert_eq!(
            (wide_box(1), wide_box(32), wide_box(33), wide_box(64)),
            (false, false, true, true)
        );
        // The narrow epilogue through 8 rows, the full one from 9 (the near-miss).
        assert_eq!(
            (narrow_epilogue(1), narrow_epilogue(8), narrow_epilogue(9)),
            (true, true, false)
        );
        for l in [B8_WIDE_LANES, GATE_UP_LANES, ACT_QUANT_LANES] {
            assert_eq!(l.get(), 2);
        }
        // One block to each box's rows; one row past the wide box's takes two.
        assert_eq!(
            (B8.blocks(32), B8_WIDE.blocks(64), B8_WIDE.blocks(65)),
            (1, 1, 2)
        );
        assert_eq!((B8.pair_tiles(17_408), B8_WIDE.pair_tiles(512)), (544, 16));
        assert_eq!((B8.pair_exchange(), B8_WIDE.pair_exchange()), (4096, 8192));
        assert_eq!(GATE_UP_FOOTPRINT.smem, 98_304 + 8192);
        assert_eq!(ACT_QUANT.tiles(8, 17_408), 8 * 9);
        assert_eq!(ACT_QUANT.tiles(1, 2112), 2);
    }

    #[test]
    fn the_bf16_shapes_are_their_fp8_twins_at_half_the_k_step() {
        // Each stage's bytes, and each box's, the twin's: one ring behind the same semaphores.
        assert_eq!((B8_BF16.stage_bytes(), B8.stage_bytes()), (24_576, 24_576));
        assert_eq!(
            (B8_BF16_WIDE.stage_bytes(), B8_WIDE.stage_bytes()),
            (16_384, 16_384)
        );
        assert_eq!(B8_BF16.weight_bytes(), B8.weight_bytes());
        assert_eq!(B8_BF16_WIDE.act_bytes(), B8_WIDE.act_bytes());
        assert_eq!(B8_BF16.footprint(), B8.footprint());
        assert_eq!(B8_BF16_WIDE.footprint(), B8_WIDE.footprint());
        assert_eq!((B8_BF16.k_step, B8_BF16_WIDE.k_step), (128, 64));
        for l in [B8_BF16_LANES, B8_BF16_WIDE_LANES] {
            assert_eq!(l.get(), 2);
        }
        // Tiles by 64 output rows, rounding up: the 35B's GDN a/b (32), its hidden (2,048), the
        // lm_head's vocabulary (248,320).
        assert_eq!(
            (
                B8_BF16.tiles(32),
                B8_BF16.tiles(2048),
                B8_BF16.tiles(248_320)
            ),
            (1, 32, 3880)
        );
        assert_eq!(
            (B8_BF16.k_steps(5120), B8_BF16_WIDE.k_steps(5120)),
            (40, 80)
        );
        assert_eq!((GemvElem::E4m3.bytes(), GemvElem::Bf16.bytes()), (1, 2));
        assert!(GemvElem::E4m3.scaled() && !GemvElem::Bf16.scaled());
    }

    #[test]
    fn a_head_split_stores_each_tile_in_one_head_half() {
        let s = HeadSplit { head_dim: 256 };
        // The 27B's q+gate (24 heads, 12,288 rows) and the 35B's (16 heads, 8,192).
        assert!(s.takes(12_288) && s.takes(8192));
        // Rows not whole heads of query and gate, and head dims off a tile's rows (the
        // near-misses): 256 rows is one head's query alone; 96 and 0 split a tile or nothing.
        assert!(!s.takes(256) && !s.takes(12_288 + 256) && !s.takes(0));
        for hd in [0, 96, 32] {
            assert!(!HeadSplit { head_dim: hd }.takes(12_288), "{hd}");
        }
        assert!(HeadSplit { head_dim: 64 }.takes(128));
        // Head 0's query, its gate, head 1's query, head 23's last gate tile.
        assert_eq!(s.tile(0), (false, 0));
        assert_eq!(s.tile(192), (false, 192));
        assert_eq!(s.tile(256), (true, 0));
        assert_eq!(s.tile(448), (true, 192));
        assert_eq!(s.tile(512), (false, 256));
        assert_eq!(s.tile(12_288 - 64), (true, 23 * 256 + 192));
    }

    #[test]
    fn each_lane_and_role_takes_its_own_named_barrier_past_syncthreads() {
        let ids: [u32; 4] = [
            named_barrier(0, WarpRole::Producer),
            named_barrier(0, WarpRole::Consumer),
            named_barrier(1, WarpRole::Producer),
            named_barrier(1, WarpRole::Consumer),
        ];
        assert_eq!(ids, [1, 2, 3, 4]);
        assert!(ids.iter().all(|&id| id < H100_SXM.named_barriers));
    }
}
