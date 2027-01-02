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

/// The GDN decode (#83 3.4, `Template::GdnDecode`): a tile is one sequence's one key head and its
/// `heads = nv / nk` value heads. Its consumer warpgroup runs the conv of the key head's q and k
/// channels and its value heads' v channels, their gating and the l2 norms of q and k into the
/// lane's exchange; then the scan over the value heads' f32 state, one `stage_rows × head_k` box a
/// ring stage, each stage one consumer warp's (stage `i` of a tile warp `i % 4`'s: it reads the box
/// into its registers and releases it alone); then each value head's gated norm. No two tiles share
/// a conv ring or a state row, so a tile waits on no other. Its dims are the ones it is written
/// for: `head_k` and `head_v` 128, conv kernel 4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnDecodeShape {
    pub head_k: u32,
    pub head_v: u32,
    pub conv_kernel: u32,
    /// State rows a ring stage: one warp's `rt_fl<16, head_k>` tile, as `gdn_decode.cu`'s.
    pub stage_rows: u32,
}

impl GdnDecodeShape {
    /// The conv channels a tile runs: its key head's q and k, then its value heads' v.
    pub const fn channels(&self, heads: u32) -> u32 {
        2 * self.head_k + heads * self.head_v
    }

    /// Where the exchange holds a tile's f32 values ([`GdnExchange`]).
    pub const fn exchange(&self, heads: u32) -> GdnExchange {
        let o = self.channels(heads);
        let gate = o + heads * self.head_v;
        GdnExchange {
            o,
            gate,
            end: gate + 2 * heads,
        }
    }

    /// The most value heads a key head may have: the most whose tile's values fit the exchange.
    pub const fn max_heads(&self) -> u32 {
        let mut heads = 1;
        while self.exchange(heads + 1).end * 4 <= EXCHANGE_BYTES {
            heads += 1;
        }
        heads
    }

    /// Whether the template takes a GDN layer of `nk` key heads and `nv` value heads of these dims
    /// and conv kernel: its own dims, `nv` whole key heads' value heads, at most
    /// [`Self::max_heads`] a key head.
    pub const fn takes(&self, nk: u32, nv: u32, head_k: u32, head_v: u32, kernel: u32) -> bool {
        head_k == self.head_k
            && head_v == self.head_v
            && kernel == self.conv_kernel
            && nk > 0
            && nv > 0
            && nv.is_multiple_of(nk)
            && nv / nk <= self.max_heads()
    }

    /// The tiles of a step over `sequences` sequences: one a key head of each, sequence-major.
    pub const fn tiles(&self, sequences: u32, nk: u32) -> u32 {
        sequences * nk
    }

    /// The ring stages one tile loads: its value heads' state rows, `stage_rows` a stage.
    pub const fn stages(&self, heads: u32) -> u32 {
        heads * self.head_v / self.stage_rows
    }

    /// One stage's bytes: its box of f32 state, what its loads land.
    pub const fn stage_bytes(&self) -> u32 {
        self.stage_rows * self.head_k * 4
    }

    /// A state row's pitch in a stage, in bytes: its `head_k` f32 then 32 bytes, so the eight
    /// rows a warp's lanes read at once (`rt_fl<16, 128>`'s rows `g` and `g + 8`) start eight
    /// banks apart, and a 64-bit load of them takes its two wavefronts, no more. Each row is one
    /// bulk copy.
    pub const fn row_pitch(&self) -> u32 {
        self.head_k * 4 + 32
    }

    /// The bytes a stage's rows span at their pitch.
    pub const fn stage_span(&self) -> u32 {
        self.stage_rows * self.row_pitch()
    }

    /// What one lane holds: B8's warps, B8's ring (stage `s`'s state box inside stage `s`'s
    /// weight box), then the exchange past it: the gate/up pair's lane.
    pub const fn footprint(&self) -> Footprint {
        Footprint {
            producer_warps: 1,
            consumer_warps: 4,
            smem: B8.footprint().smem + EXCHANGE_BYTES,
        }
    }
}

/// A GDN decode tile's f32 values in the lane's exchange, by their first float: the conv's
/// outputs (q, then k, then each value head's v) at 0, overwritten by q̂ and k̂ once normed; each
/// value head's scan outputs at `o`; each value head's `g` then each one's `β` at `gate`. `end`
/// is the floats a tile takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnExchange {
    pub o: u32,
    pub gate: u32,
    pub end: u32,
}

/// The GDN decode's shape: qwen3.5's dims, a warp's 16-row state tile a stage.
pub const GDN_DECODE: GdnDecodeShape = GdnDecodeShape {
    head_k: 128,
    head_v: 128,
    conv_kernel: 4,
    stage_rows: 16,
};

const _: () = assert!(
    GDN_DECODE.stage_span() <= B8.weight_bytes()
        && GDN_DECODE.row_pitch().is_multiple_of(16)
        && (GDN_DECODE.head_k * 4).is_multiple_of(16)
        && (GDN_DECODE.head_v / GDN_DECODE.stage_rows).is_multiple_of(B8.stages)
        && GDN_DECODE.footprint().consumer_warps == B8.stages
        && GDN_DECODE.footprint().smem == GATE_UP_FOOTPRINT.smem,
    "a state stage lies inside B8's weight box of its stage, each row one bulk copy; a value head's stages \
     are whole rounds of the ring, so consumer warp `w` owns stage `w` of the play's every round"
);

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

/// The GDN decode's lanes: two.
pub const GDN_DECODE_LANES: Lanes = Lanes::new(&GDN_DECODE.footprint(), &H100_WARP_SPEC, &H100_SXM);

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
    fn a_gdn_tile_is_a_sequences_key_head_within_one_lane() {
        let g = GDN_DECODE;
        // The 27B (nk 16, nv 48) and the 35B (nk 16, nv 32).
        assert!(g.takes(16, 48, 128, 128, 4) && g.takes(16, 32, 128, 128, 4));
        assert_eq!((g.stages(3), g.stages(2)), (24, 16));
        assert_eq!((g.tiles(1, 16), g.tiles(64, 16)), (16, 1024));
        assert_eq!(
            g.exchange(3),
            GdnExchange {
                o: 640,
                gate: 1024,
                end: 1030
            }
        );
        assert_eq!(g.max_heads(), 6);
        assert_eq!((g.stage_bytes(), g.stage_span()), (8192, 8704));
        assert_eq!(g.footprint().smem, 98_304 + 8192);
        assert_eq!(GDN_DECODE_LANES.get(), 2);
        // The near-misses: a dim, the conv kernel, heads that do not divide or overflow the
        // exchange, no key head.
        assert!(!g.takes(16, 48, 128, 256, 4));
        assert!(!g.takes(16, 48, 64, 128, 4));
        assert!(!g.takes(16, 48, 128, 128, 3));
        assert!(!g.takes(16, 40, 128, 128, 4));
        assert!(g.takes(16, 96, 128, 128, 4) && !g.takes(16, 112, 128, 128, 4));
        assert!(!g.takes(0, 48, 128, 128, 4) && !g.takes(16, 0, 128, 128, 4));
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
