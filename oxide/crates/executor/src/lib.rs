//! The megakernel's executor (#67, #62 §6, #15 stage 7, B5, E2, E5): one persistent CTA on each
//! SM, launched cooperatively, that plays its SM's lanes' synced programs (stage 6's `SyncOp`s,
//! encoded as `executor::Op`s) and dispatches each play to its template. The program is data: the
//! device code is one body per template, whatever the tape.
//!
//! The CTA is `H100_WARP_SPEC`'s: the producer warpgroup first (warps 0–3), then the two consumer
//! warpgroups. Lane `l` (`executor::LANES` of them) runs on producer warp `l` (its template's
//! loads), producer warp `LANES + l` (the fetch of its ops) and consumer warpgroup `1 + l` (its
//! template's WGMMAs, epilogue and stores), over its own ring and its own two instruction buffers:
//!
//! - **Ops** reach shared memory `executor::CHUNK` at a time, double buffered, by bulk copy (TK's
//!   `prototype/interpreter/`): the fetch warp loads chunk `c` into buffer `c % 2` once every
//!   reader of chunk `c - 2` released it. The buffers are a two-stage [`Ring`], so the stage and
//!   phase arithmetic is the ring's own.
//! - **Rings.** Every semaphore is initialized once, before the task loop (E5): a lane's ring is
//!   one sequence of loads across its plays, load `j` its `ring_base + tile · stages + step`-th,
//!   and the deadlock check proved its phases (#66).
//! - **Sync ops** run on the role they name: a wait's elected thread polls the grid counter to the
//!   launch's target (`executor::target`) and acquires, then the role's named barrier passes its
//!   warps; an arrive drains the role through the same barrier, then its elected thread releases.
//!   Every arrive runs whatever the data says.
//! - **B8** (`Template::GemvTc`) is `gemv_fp8_tc.cu`'s `gemv_fp8_b8_ker` for one tile (the
//!   spike's port, `spike-b8`), dense: same boxes, same K loop, same WGMMAs. Its activation box
//!   holds up to 32 rows of the step's `m`, each a WGMMA column, so one stream of the weight
//!   serves every row; the epilogue takes each row's column where the legacy launch, one pair a
//!   CTA with the other columns TMA's zero fill, sums the row (`row_sum` of one column and zeros:
//!   the column `+ 0`, which is what [`column`] computes), then the same scales and residual.
//!   Past 32 rows (`Template::GemvTcWide`) the box is 64 rows at half the K step, its stage `s`
//!   inside B8's stage `s` weight box, so one lane's ring plays both.
//!   To 8 rows (`Template::GemvTcNarrow`, `GateUpTcNarrow`) the epilogue holds only those rows'
//!   values: a play runs its epilogue once, from code other kernels evicted (#69).
//!   A group's head-split member (`GemvTcArgs::split_member`, #83 3.4) stores each tile's rows to
//!   its head's query or gate (`template::HeadSplit`) instead of its own output: the same values.
//! - **The bf16 GEMV** (`Template::GemvBf16`, its narrow and wide forms; #83 3.3) is the same
//!   ring template over bf16 boxes ([`Elem`]): B8's K loop at half the K step, so each box is its
//!   fp8 twin's bytes at its twin's place and the lane's one ring plays both. Its WGMMA is bf16's
//!   (`mma_bf16::mma_abt`, m64n32k16 or m64n64k16), its epilogue unscaled: each value
//!   [`column`]'s, rounded once to bf16, or with a residual `with_residual`'s two roundings. Its
//!   `n` is any: a last tile's weight rows past `n` are TMA's zero fill, and never stored.
//! - **The gate/up pair** (`Template::GateUpTc`) is the same K loop over a weight tile of 32 gate
//!   rows then the same 32 up rows (four TMA boxes a stage, each half an atom of B8's tile): warps
//!   0–1 hold the gate's sums, warps 2–3 the up's. The up warps hand their scaled sums through the
//!   lane's exchange to the gate warps, which apply `act_quant_fp8.cu`'s act on the two f32 values
//!   and store it rounded once to bf16: the legacy B8 f32 store then act, bit for bit.
//!   Each gate warp stores its activation rows' `|act|` maxima over its 16 columns, partials of
//!   the row's amax `act_quant_fp8.cu` takes (a max, exact in any order).
//! - **The quantization** (`Template::QuantAct`): `quant_rows_fp8` of the act's rows, as
//!   `act_quant_fp8.cu` computes it: every tile takes its row's amax from its pair's partials,
//!   then `fp8_scale` and each element's `fp8_quant_pre` and e4m3 cast over its 2,048 columns.
//!
//! [`executor_near_miss`] is the template ABI's near-miss (E5): the same executor whose B8 skips
//! its internal ring release on a data predicate (a tile whose first weight scale is 0). Its waits
//! are bounded, so the hang the skip causes is reported, never waited out.
#![no_std]

use cuda_device::shared::{DynamicSharedArray, SharedArray, cvta_generic_to_shared_u32};
use cuda_device::{kernel, launch_bounds, ptx_asm, thread, warp};

use scratchy_target_cuda_facts::counter::Target;
use scratchy_target_cuda_facts::executor::{
    ACT_GELU, ACT_SILU, CHUNK, CHUNK_BYTES, FOLD_LANDING, GATE_UP_WEIGHT, GEMV_BF16_ACT,
    GEMV_BF16_WEIGHT, GEMV_BF16_WIDE_ACT, GEMV_BF16_WIDE_WEIGHT, GEMV_TC_ACT, GEMV_TC_WEIGHT,
    GEMV_TC_WIDE_ACT, GEMV_TC_WIDE_WEIGHT, GemvTcArgs, LANE_FOOTPRINT, LANES, MAP_BYTES,
    OP_READERS, OP_WORDS, OpCode, PREFETCH_LINE, QuantActArgs, RING_STAGES, SMEM, STEP_BYTES,
    THREADS, TemplateId, amax_parts, lane_slot, target,
};
use scratchy_target_cuda_facts::machine::{H100_WARP_SPEC, WarpRole};
use scratchy_target_cuda_facts::template::{
    ACT_QUANT, B8, B8_BF16, B8_BF16_WIDE, B8_WIDE, EXCHANGE_BYTES, GATE_UP_BOX_COLS, GATE_UP_ROWS,
    GemvElem, GemvRows, GemvTcShape, HeadSplit, NARROW_ROWS, SMEM_ALIGN, named_barrier,
};
use scratchy_target_cuda_tiles::convert::{e4m3x2_from_f32x2, e4m3x4_from_f32x4};
use scratchy_target_cuda_tiles::dtype::{Bf16, Dtype, Fp8e4m3};
use scratchy_target_cuda_tiles::fmath;
use scratchy_target_cuda_tiles::gl::Coord;
use scratchy_target_cuda_tiles::grid_sync::{GridCounter, acquire, fence_proxy_async_global};
use scratchy_target_cuda_tiles::group::{Group, Warp, Warpgroup, laneid, warpid};
use scratchy_target_cuda_tiles::mma::{self, mma_async_wait, mma_fence};
use scratchy_target_cuda_tiles::mma_bf16;
use scratchy_target_cuda_tiles::ring::Ring;
use scratchy_target_cuda_tiles::rt::RtFl;
use scratchy_target_cuda_tiles::st::{Shared, St, StFp8e4m3};
use scratchy_target_cuda_tiles::sync::{self, WARP};
use scratchy_target_cuda_tiles::tma::{self, TensorMap};
use scratchy_target_cuda_tiles::unroll;
use scratchy_target_cuda_tiles::util::{Move, float4};

/// A ring template's element (`template::GemvElem`): its boxes' type and its WGMMA, which each
/// impl issues `#[inline(always)]`, so the `wgmma.mma_async`s stay in their caller's body
/// (`ring_consume`; ptxas serializes them across a call, C7510, #82).
trait Elem: Dtype {
    /// The shapes' element this type is.
    const ELEM: GemvElem;
    /// Whether the epilogue applies the weight's and the activation's f32 scales.
    const SCALED: bool = Self::ELEM.scaled();

    /// `warpgroup::mma_ABt(d, a, b)` over one `C`-wide K step of this element.
    unsafe fn mma_abt<const N: u32, const C: u32, const ACC: usize>(
        d: &mut RtFl<1, ACC>,
        a: W<Self, C>,
        b: X<Self, N, C>,
    );
}

impl Elem for Fp8e4m3 {
    const ELEM: GemvElem = GemvElem::E4m3;
    #[inline(always)]
    unsafe fn mma_abt<const N: u32, const C: u32, const ACC: usize>(
        d: &mut RtFl<1, ACC>,
        a: W<Self, C>,
        b: X<Self, N, C>,
    ) {
        unsafe { mma::mma_abt(d, a, b) }
    }
}

impl Elem for Bf16 {
    const ELEM: GemvElem = GemvElem::Bf16;
    #[inline(always)]
    unsafe fn mma_abt<const N: u32, const C: u32, const ACC: usize>(
        d: &mut RtFl<1, ACC>,
        a: W<Self, C>,
        b: X<Self, N, C>,
    ) {
        unsafe { mma_bf16::mma_abt(d, a, b) }
    }
}

/// A ring template's weight box (`C` its K step) and its activation box (`N` rows, WGMMA's N), of
/// element `T`: B8's `W<e4m3, 256>`, `X<e4m3, 32, 256>` (`executor::GEMV_TC_WEIGHT`/`GEMV_TC_ACT`),
/// the wide box's `W<e4m3, 128>`, `X<e4m3, 64, 128>`; the bf16 twins' `W<bf16, 128>`,
/// `X<bf16, 32, 128>` and `W<bf16, 64>`, `X<bf16, 64, 64>`.
type W<T, const C: u32> = St<T, { B8.rows }, C>;
type X<T, const N: u32, const C: u32> = St<T, N, C>;

/// A ring template's ring: B8's every stage's weight box then every stage's activation box (no
/// slack: the CTA keeps the alignment room once, `executor::SMEM`); the wide box's stage `s` its
/// weight box then its activation box at B8's stage `s` weight box (`BLOCKS`, one B8 weight box a
/// stage). Every ring has the lane's stages, and each bf16 ring's boxes are its fp8 twin's bytes
/// at its twin's offsets, so its semaphores, phases and stages are the lane's.
type GemvRing<T, const N: u32, const C: u32, const BLOCKS: bool> =
    Ring<RING_STAGES, 0, W<T, C>, X<T, N, C>, BLOCKS>;
type LaneRing = GemvRing<Fp8e4m3, B8N, B8C, false>;
type WideRing = GemvRing<Fp8e4m3, WN, WC, true>;
type Bf16Ring = GemvRing<Bf16, BN, BC, false>;
type Bf16WideRing = GemvRing<Bf16, BWN, BWC, true>;

/// Each ring template's activation rows (WGMMA's N), K step and accumulator width (`rt_fl<16, N>`'s
/// base tiles), from its shape.
const B8N: u32 = B8.act_rows;
const B8C: u32 = B8.k_step;
const B8ACC: usize = (B8N / 16) as usize;
const WN: u32 = B8_WIDE.act_rows;
const WC: u32 = B8_WIDE.k_step;
const WACC: usize = (WN / 16) as usize;
const BN: u32 = B8_BF16.act_rows;
const BC: u32 = B8_BF16.k_step;
const BACC: usize = (BN / 16) as usize;
const BWN: u32 = B8_BF16_WIDE.act_rows;
const BWC: u32 = B8_BF16_WIDE.k_step;
const BWACC: usize = (BWN / 16) as usize;

/// Whether ring `R` of element `T` is `shape`'s: its element, and each stage's bytes.
const fn is_ring<T: Elem, const N: u32, const C: u32, const BLOCKS: bool>(
    shape: &GemvTcShape,
) -> bool {
    matches!(
        (T::ELEM, shape.elem),
        (GemvElem::E4m3, GemvElem::E4m3) | (GemvElem::Bf16, GemvElem::Bf16)
    ) && N == shape.act_rows
        && C == shape.k_step
        && GemvRing::<T, N, C, BLOCKS>::STAGE_BYTES == shape.stage_bytes()
}

/// The gate/up pair's weight box: half an atom of its weight tile (`executor::GATE_UP_WEIGHT`).
type P = StFp8e4m3<GATE_UP_ROWS, GATE_UP_BOX_COLS>;

/// One instruction buffer: `CHUNK` ops at a shared offset.
#[derive(Clone, Copy)]
struct OpChunk(u32);

impl Shared for OpChunk {
    const BYTES: u32 = CHUNK_BYTES;
    #[inline(always)]
    fn at(base: u32) -> Self {
        Self(base)
    }
}

/// A lane's two instruction buffers, as a ring.
type OpRing = Ring<2, 0, OpChunk, [OpChunk; 0]>;

/// A lane's semaphores: its ring's, then its instruction buffers'.
const LANE_SEMAPHORES: usize = LaneRing::SEMAPHORES + OpRing::SEMAPHORES;
const SEMAPHORES: usize = LANES as usize * LANE_SEMAPHORES;

/// The producer and consumer warps of the CTA, and the registers each role runs at.
const PRODUCER_WARPS: u32 = H100_WARP_SPEC.role(WarpRole::Producer).warps;
const PRODUCER_REGS: u32 = H100_WARP_SPEC.role(WarpRole::Producer).regs;
const CONSUMER_REGS: u32 = H100_WARP_SPEC.role(WarpRole::Consumer).regs;
const PRODUCER: u32 = WarpRole::Producer.index() as u32;
const CONSUMER: u32 = WarpRole::Consumer.index() as u32;

// The types above are the facts' shapes, and `#[launch_bounds]` takes a literal.
const _: () = assert!(LaneRing::SMEM + EXCHANGE_BYTES == LANE_FOOTPRINT.smem);
const _: () = assert!(
    is_ring::<Fp8e4m3, B8N, B8C, false>(&B8)
        && is_ring::<Fp8e4m3, WN, WC, true>(&B8_WIDE)
        && is_ring::<Bf16, BN, BC, false>(&B8_BF16)
        && is_ring::<Bf16, BWN, BWC, true>(&B8_BF16_WIDE),
    "each ring template's ring is its shape's"
);
const _: () = assert!(
    WideRing::STAGE_STRIDE == W::<Fp8e4m3, B8C>::BYTES && WideRing::STAGES == LaneRing::STAGES,
    "the wide ring's stage `s` lies inside B8's stage `s` weight box, behind the same semaphores"
);
const _: () = assert!(
    Bf16Ring::STAGES == LaneRing::STAGES
        && Bf16Ring::STAGE_STRIDE == LaneRing::STAGE_STRIDE
        && Bf16Ring::SMEM == LaneRing::SMEM
        && W::<Bf16, BC>::BYTES == W::<Fp8e4m3, B8C>::BYTES
        && X::<Bf16, BN, BC>::BYTES == X::<Fp8e4m3, B8N, B8C>::BYTES
        && Bf16WideRing::STAGES == WideRing::STAGES
        && Bf16WideRing::STAGE_STRIDE == WideRing::STAGE_STRIDE
        && W::<Bf16, BWC>::BYTES == W::<Fp8e4m3, WC>::BYTES
        && X::<Bf16, BWN, BWC>::BYTES == X::<Fp8e4m3, WN, WC>::BYTES,
    "each bf16 ring's stage `s` is its fp8 twin's, box for box: the lane's one ring plays both"
);
/// Whether the `R × C` shared tile of `T` is the box `b` a map is encoded by.
const fn is_box<T: Dtype, const R: u32, const C: u32>(
    b: scratchy_target_cuda_facts::tma::TileBox,
) -> bool {
    let t = (St::<T, R, C>::ROWS, St::<T, R, C>::COLS);
    t.0 == b.rows
        && t.1 == b.cols
        && T::BYTES == b.elem_bytes
        && St::<T, R, C>::SWIZZLE_BYTES == b.swizzle_bytes
}
const _: () = assert!(
    is_box::<Fp8e4m3, { B8.rows }, B8C>(GEMV_TC_WEIGHT)
        && is_box::<Fp8e4m3, B8N, B8C>(GEMV_TC_ACT)
        && is_box::<Fp8e4m3, { B8.rows }, WC>(GEMV_TC_WIDE_WEIGHT)
        && is_box::<Fp8e4m3, WN, WC>(GEMV_TC_WIDE_ACT)
        && is_box::<Fp8e4m3, GATE_UP_ROWS, GATE_UP_BOX_COLS>(GATE_UP_WEIGHT)
        && is_box::<Bf16, { B8.rows }, BC>(GEMV_BF16_WEIGHT)
        && is_box::<Bf16, BN, BC>(GEMV_BF16_ACT)
        && is_box::<Bf16, { B8.rows }, BWC>(GEMV_BF16_WIDE_WEIGHT)
        && is_box::<Bf16, BWN, BWC>(GEMV_BF16_WIDE_ACT),
    "the executor's boxes are the ones the runtime encodes the maps by"
);
const _: () = assert!(
    W::<Fp8e4m3, B8C>::ROWS * W::<Fp8e4m3, B8C>::SWIZZLE_ELEMENTS == 2 * P::BYTES,
    "a weight tile's atom is the pair's gate box, then its up box"
);
const _: () = assert!(
    core::mem::size_of::<GemvTcArgs>() == STEP_BYTES
        && core::mem::size_of::<QuantActArgs>() == STEP_BYTES
);
const _: () = assert!(THREADS == 384, "launch_bounds' block is THREADS");
const _: () = assert!(H100_WARP_SPEC.first_warp(WarpRole::Producer) == 0);
const _: () = assert!(LANE_FOOTPRINT.producer_warps == 1 && LANE_FOOTPRINT.consumer_warps == 4);
const _: () = assert!(OP_WORDS == 8);

/// How long a near-miss wait spins before it reports a hang: 20 ms, past any wait a correct
/// program makes on a ring or a counter.
const BOUND_NS: u64 = 20_000_000;

#[inline(always)]
fn now_ns() -> u64 {
    let t: u64;
    unsafe { ptx_asm!("mov.u64 %0, %%globaltimer;", out("=l") t) };
    t
}

/// The CTA's shared state a lane's code takes: its semaphores, its ring, its exchange and
/// instruction buffers, the stall flag (the near-miss's), the epoch.
#[derive(Clone, Copy)]
struct Lane {
    lane: u32,
    /// The ring's semaphores, then the instruction buffers'.
    ring_bars: u32,
    op_bars: u32,
    ring: u32,
    ops: u32,
    /// The generic address of the ring's base (the K tail's zeroing writes through it).
    ring_ptr: *mut u8,
    stalled: u32,
    epoch: u32,
}

impl Lane {
    /// The consumer warps' exchange, past the ring (`template::EXCHANGE_BYTES`).
    #[inline(always)]
    fn exchange(&self) -> u32 {
        self.ring + LaneRing::SMEM
    }

    /// Whether this lane's CTA saw a hang (the near-miss's flag; never set otherwise).
    #[inline(always)]
    unsafe fn stalled<const NEAR: bool>(&self) -> bool {
        NEAR && unsafe { i32::lds(self.stalled) } != 0
    }

    /// `sync::wait`, bounded in the near-miss: whether this thread saw the phase complete. Past
    /// [`BOUND_NS`] it sets the stall flag; once the flag is set it gives up. The caller makes the
    /// answer its role's ([`agree`]), so a role's warps never diverge on it.
    #[inline(always)]
    unsafe fn wait<const NEAR: bool>(&self, bar: u32, phase: u32) -> bool {
        unsafe {
            if !NEAR {
                sync::wait(bar, phase);
                return true;
            }
            let t0 = now_ns();
            loop {
                if sync::try_wait(bar, phase) {
                    return true;
                }
                if self.stalled::<NEAR>() {
                    return false;
                }
                if now_ns() - t0 > BOUND_NS {
                    i32::sts(self.stalled, 1);
                }
            }
        }
    }

    /// `GridCounter::wait`, bounded in the near-miss as [`Self::wait`].
    #[inline(always)]
    unsafe fn grid_wait<const NEAR: bool>(&self, c: GridCounter, t: Target) {
        unsafe {
            if !NEAR {
                c.wait(t);
                return;
            }
            let t0 = now_ns();
            while !self.stalled::<NEAR>() {
                if t.reached(c.poll()) {
                    acquire();
                    return;
                }
                if now_ns() - t0 > BOUND_NS {
                    i32::sts(self.stalled, 1);
                }
            }
        }
    }
}

/// Whether every thread of the calling role (of `ROLE`, on named barrier `barrier`) passed `ok`:
/// the near-miss's bounded waits made one answer for the role's warps. Always true outside it.
#[inline(always)]
unsafe fn agree<const NEAR: bool, const ROLE: u32>(ok: bool, barrier: u32) -> bool {
    if !NEAR {
        return true;
    }
    if ROLE == PRODUCER {
        return warp::all_sync(u32::MAX, ok);
    }
    let all: u32;
    unsafe {
        ptx_asm!(
            "{\n.reg .pred p, q;\nsetp.ne.u32 q, %1, 0;\nbar.red.and.pred p, %2, 128, q;\nselp.u32 %0, 1, 0, p;\n}",
            out("=r") all,
            in("r") u32::from(ok),
            in("r") barrier,
            clobber("memory"),
        )
    };
    all != 0
}

/// Member `m`'s entry of a member array in global memory, by address (a run-time index into a
/// register array would put it on the stack).
#[inline(always)]
unsafe fn member<T: Copy>(a: *const [T; 3], m: u32) -> T {
    unsafe { *a.cast::<T>().add(m as usize) }
}

/// The member of a B8 step's tile, and the tile's index in it.
#[inline(always)]
unsafe fn member_of(args: *const GemvTcArgs, tile: u32) -> (u32, u32) {
    let (s1, s2) = unsafe { ((*args).start1, (*args).start2) };
    if tile >= s2 {
        (2, tile - s2)
    } else if tile >= s1 {
        (1, tile - s1)
    } else {
        (0, tile)
    }
}

/// The tile `tile` of a ring step: its block of activation rows, its member and its index in the
/// member (a pair's member is its gate). A step on B8's box is one block (`template::wide_box`:
/// the box takes every row of the steps it plays), so only the wide box's tiles divide.
#[inline(always)]
unsafe fn tile_of<const N: u32, const PAIR: bool>(
    args: *const GemvTcArgs,
    tile: u32,
) -> (u32, u32, u32) {
    let (block, at) = if N > B8.act_rows {
        let block_tiles = unsafe { (*args).block_tiles };
        (tile / block_tiles, tile % block_tiles)
    } else {
        (0, tile)
    };
    let (member, local) = if PAIR {
        (0, at)
    } else {
        unsafe { member_of(args, at) }
    };
    (block, member, local)
}

/// One ring stage's loads, issued by the producer's lane 0 at ring stage `st`, K step `j` of a tile
/// of activation block `block`, index `local` in its member, whose map is `w_map`: the
/// activation box (with `FOLD`, the stage's bf16 chunk of the row instead, which the consumer
/// quantizes into the box: its columns to `k`, and at the play's `first` load the pair's partial
/// row maxima, `executor::FOLD_LANDING`), then the weight tile (one box, or the pair's gate and up
/// halves of each atom).
#[inline(always)]
unsafe fn ring_issue<
    T: Elem,
    const N: u32,
    const C: u32,
    const BLOCKS: bool,
    const PAIR: bool,
    const FOLD: bool,
>(
    l: &Lane,
    args: *const GemvTcArgs,
    (st, j, first): (u32, u32, bool),
    (block, local, w_map): (u32, u32, u64),
) {
    unsafe {
        let arrived = GemvRing::<T, N, C, BLOCKS>::arrived(l.ring_bars, st);
        if FOLD {
            let k = (*args).k;
            let cols = if k - j * C < C { k - j * C } else { C };
            let parts = if first { (*args).parts } else { 0 };
            tma::expect_bytes(arrived, W::<T, C>::BYTES + 2 * cols + 4 * parts);
            let xs = GemvRing::<T, N, C, BLOCKS>::b(l.ring, st);
            let src = ((*args).x_bf16 as *const Bf16).add((j * C) as usize);
            tma::load_async_bytes(xs.base + FOLD_LANDING.chunk, src, 2 * cols, arrived);
            let row = (*args).amax as *const f32;
            let [(at0, run0), (at1, _)] = FOLD_LANDING.parts;
            let head = if parts < run0 { parts } else { run0 };
            if head > 0 {
                tma::load_async_bytes(xs.base + at0, row, 4 * head, arrived);
            }
            if parts > head {
                let rest = row.add(head as usize);
                tma::load_async_bytes(xs.base + at1, rest, 4 * (parts - head), arrived);
            }
        } else {
            tma::expect_bytes(arrived, GemvRing::<T, N, C, BLOCKS>::STAGE_BYTES);
            let x = &*((*args).x_map as *const TensorMap<X<T, N, C>, 2>);
            let xs = GemvRing::<T, N, C, BLOCKS>::b(l.ring, st);
            tma::load_async(xs, x, Coord::new(0, 0, block as i32, j as i32), arrived);
        }
        let ws = GemvRing::<T, N, C, BLOCKS>::a(l.ring, st);
        if PAIR {
            // The up's map is the one after the gate's (`GemvTcArgs::w_map`).
            let gate = &*(w_map as *const TensorMap<P, 2>);
            let up = &*((w_map + MAP_BYTES as u64) as *const TensorMap<P, 2>);
            unroll!(C / GATE_UP_BOX_COLS, |a| {
                let col = (j * (C / GATE_UP_BOX_COLS) + a) as i32;
                let half = ws.base + a * 2 * P::BYTES;
                let row = Coord::new(0, 0, local as i32, col);
                tma::load_async(P::at(half), gate, row, arrived);
                tma::load_async(P::at(half + P::BYTES), up, row, arrived);
            });
        } else {
            let b = &*(w_map as *const TensorMap<W<T, C>, 2>);
            let row = Coord::new(0, 0, local as i32, j as i32);
            tma::load_async(ws, b, row, arrived);
        }
    }
}

/// A tile's activation block, its index in its member, and its member's weight map.
#[inline(always)]
unsafe fn tile_coords<const N: u32, const PAIR: bool>(
    args: *const GemvTcArgs,
    tile: u32,
) -> (u32, u32, u64) {
    unsafe {
        let (block, m, local) = tile_of::<N, PAIR>(args, tile);
        (block, local, member(&raw const (*args).w_map, m))
    }
}

/// A ring template's producer for tiles `first .. first + count` of `args`' step, its ring's loads
/// from the `ring_base`-th: the lane's producer warp, its lane 0 issuing ([`ring_issue`]).
/// `issued` is left one past the last load issued.
///
/// The executor reads a tile's coordinates once, so a stage's refill wait is followed by its
/// issue alone. The near-miss keeps one load index live and derives the rest at the issue: its
/// bounded waits take the producer's registers the coordinates would hold.
#[inline(always)]
unsafe fn ring_produce<
    const NEAR: bool,
    T: Elem,
    const N: u32,
    const C: u32,
    const BLOCKS: bool,
    const PAIR: bool,
    const FOLD: bool,
>(
    l: &Lane,
    args: *const GemvTcArgs,
    (first, count, ring_base): (u32, u32, u32),
    issued: &mut u32,
) {
    let refill = |at: u32| unsafe {
        if at < RING_STAGES {
            return true;
        }
        let st = GemvRing::<T, N, C, BLOCKS>::stage(at);
        let done = GemvRing::<T, N, C, BLOCKS>::done(l.ring_bars, st);
        let ok = l.wait::<NEAR>(done, GemvRing::<T, N, C, BLOCKS>::refill_phase(at));
        agree::<NEAR, PRODUCER>(ok, 0)
    };
    if NEAR {
        let end = ring_base + count * unsafe { (*args).k_steps };
        for at in ring_base..end {
            if !refill(at) {
                return;
            }
            if laneid() == 0 {
                unsafe {
                    let k_steps = (*args).k_steps;
                    let (t, j) = ((at - ring_base) / k_steps, (at - ring_base) % k_steps);
                    let tile = tile_coords::<N, PAIR>(args, first + t);
                    let st = GemvRing::<T, N, C, BLOCKS>::stage(at);
                    let first = at == ring_base;
                    ring_issue::<T, N, C, BLOCKS, PAIR, FOLD>(l, args, (st, j, first), tile);
                }
            }
            *issued = at + 1;
        }
        return;
    }
    let k_steps = unsafe { (*args).k_steps };
    for t in 0..count {
        let tile = unsafe { tile_coords::<N, PAIR>(args, first + t) };
        for j in 0..k_steps {
            let at = ring_base + t * k_steps + j;
            if !refill(at) {
                return;
            }
            if laneid() == 0 {
                let st = GemvRing::<T, N, C, BLOCKS>::stage(at);
                let first = at == ring_base;
                unsafe { ring_issue::<T, N, C, BLOCKS, PAIR, FOLD>(l, args, (st, j, first), tile) };
            }
            *issued = at + 1;
        }
    }
}

/// One accumulator column's value as the legacy launch's `row_sum` makes it: the column plus the
/// zero fill's columns, `+ 0` (`add.ftz`: a denormal flushes, `-0` becomes `+0`).
#[inline(always)]
fn column(v: f32) -> f32 {
    fmath::add(v, 0.0)
}

/// `scratchy::ops::silu_mul` (`g / (1 + __expf(-g)) · u`) as nvcc emits it under
/// `--use_fast_math` (`act_quant_fp8.cu`'s PTX): `-g · log2 e` folded to one multiply.
#[inline(always)]
fn silu_mul(g: f32, u: f32) -> f32 {
    const NEG_LOG2_E: f32 = f32::from_bits(0xBFB8_AA3B);
    let e = fmath::exp2(fmath::mul(g, NEG_LOG2_E));
    fmath::mul(fmath::div(g, fmath::add(e, 1.0)), u)
}

/// `scratchy::ops::gelu_tanh_mul` (`0.5 · g · (1 + tanh(√(2/π) · (g + 0.044715 · g³))) · u`) as
/// nvcc emits it: `g + 0.044715 · g · g · g` contracted to one fma.
#[inline(always)]
fn gelu_tanh_mul(g: f32, u: f32) -> f32 {
    const CUBIC: f32 = f32::from_bits(0x3D37_2713);
    const SQRT_2_OVER_PI: f32 = f32::from_bits(0x3F4C_422A);
    let h = fmath::mul(g, 0.5);
    let c = fmath::mul(g, fmath::mul(g, CUBIC));
    let t = fmath::tanh(fmath::mul(fmath::fma(g, c, g), SQRT_2_OVER_PI));
    fmath::mul(u, fmath::mul(h, fmath::add(t, 1.0)))
}

/// A ring template's consumer for the same tiles: the lane's consumer warpgroup. The K loop is
/// B8's; then each value the thread holds (`rt_fl<16, N>`'s row `g + 8·(k % 2)`, column
/// `16·j + 8·(k / 2) + 2·(lane % 4) + e`) is one output: weight row by activation row, the
/// activation rows past `m` unstored, and in a masked template (`template::GemvRows`, every
/// GEMV's) the weight rows past the member's `n`, their scales unloaded. `NARROW`
/// (`template::narrow_epilogue`) holds only the values of the first [`NARROW_ROWS`] activation
/// rows past the K loop, the others dropped at compile time. An unscaled element's
/// values are the sums themselves. The near-miss skips its ring release for a tile whose first
/// weight scale is 0 (an unscaled weight's: whose first row's first element is `+0`).
#[inline(always)]
unsafe fn ring_consume<
    const NEAR: bool,
    T: Elem,
    const N: u32,
    const C: u32,
    const ACC: usize,
    const BLOCKS: bool,
    const PAIR: bool,
    const FOLD: bool,
    const NARROW: bool,
>(
    l: &Lane,
    args: *const GemvTcArgs,
    (first, count, ring_base): (u32, u32, u32),
) {
    // Each operand is read where it is used, not held across the K loop: the accumulators take
    // the consumer's registers.
    let k_steps = unsafe { (*args).k_steps };
    let tid = Warpgroup::laneid();
    let w = Warpgroup::warpid();
    let (g, q) = (laneid() / 4, laneid() % 4);
    let barrier = named_barrier(l.lane, WarpRole::Consumer);
    // A folded quantization's row scale, once a play from its first stage ([`fold_scale_of`]).
    let mut fold_scale = 0.0f32;
    for t in 0..count {
        let (block, m, local) = unsafe { tile_of::<N, PAIR>(args, first + t) };
        let first_row = if PAIR {
            local * GATE_UP_ROWS
        } else {
            local * B8.rows
        };
        let s0 = unsafe { member(&raw const (*args).w_scale, m) } as *const f32;
        let skip = NEAR
            && if T::SCALED {
                (unsafe { *s0.add(first_row as usize) }) == 0.0
            } else {
                let w0 = unsafe {
                    *s0.cast::<u16>()
                        .add(first_row as usize * (*args).k as usize)
                };
                w0 == 0
            };
        // The epilogue's inputs, loaded before the K loop so their latency runs under it: the
        // thread's two weight rows' scales (`16·(w % H) + g` and `+ 8`, `H` the warps a member's
        // rows take), the up's same rows for a pair, each of its activation columns' scale and,
        // with a residual, each value's residual; only for the step's rows (a column past them is
        // never stored). The residual is the step's input: no step writes it while this one runs.
        let (rows, a_scale) = unsafe { ((*args).m, (*args).a_scale as *const f32) };
        let half = if PAIR { w % 2 } else { w };
        let wrow = |k: u32| first_row + 16 * half + g + 8 * (k % 2);
        let col = |j: u32, k: u32, e: u32| block * N + 16 * j + 8 * (k / 2) + 2 * q + e;
        // Whether value `(j, k, ·)` is a column the epilogue takes: a constant once unrolled.
        let held = |j: u32, k: u32| !NARROW || 16 * j + 8 * (k / 2) < NARROW_ROWS;
        let mut w_s = [0f32; 2];
        let mut a_s = [[[0f32; 2]; 2]; ACC];
        // Whether weight row `wrow(k)` is one of the member's `n` (`template::GemvRows`): a
        // constant true for a template whose every tile's rows are (the pair's).
        let masked = GemvRows::of_ring(PAIR).masked();
        let in_n = |n: u32, k: u32| !masked || wrow(k) < n;
        if T::SCALED {
            let s = if PAIR && w >= 2 {
                unsafe { (*args).w_scale[1] as *const f32 }
            } else {
                s0
            };
            // A row past `n` has no scale: its value is never stored.
            let n = if masked {
                unsafe { member(&raw const (*args).n, m) }
            } else {
                0
            };
            unroll!(2, |k| {
                if in_n(n, k) {
                    w_s[k as usize] = unsafe { *s.add(wrow(k) as usize) };
                }
            });
            unroll!(ACC, |j| {
                unroll!(2, |kk| {
                    unroll!(2, |e| {
                        let c = col(j as u32, 2 * kk, e);
                        if held(j as u32, 2 * kk) && c < rows {
                            if !FOLD {
                                a_s[j][kk as usize][e as usize] =
                                    unsafe { *a_scale.add(c as usize) };
                            }
                        }
                    });
                });
            });
        }
        let mut r = [[[0f32; 2]; 4]; ACC];
        if !PAIR && unsafe { (*args).add } != 0 {
            let (residual, n) = unsafe {
                (
                    member(&raw const (*args).residual, m) as *const Bf16,
                    member(&raw const (*args).n, m),
                )
            };
            unroll!(ACC, |j| {
                unroll!(4, |k| {
                    unroll!(2, |e| {
                        let c = col(j as u32, k, e);
                        if held(j as u32, k) && c < rows && in_n(n, k) {
                            let at = c as usize * n as usize + wrow(k) as usize;
                            r[j][k as usize][e as usize] =
                                fmath::from_bf16(unsafe { *residual.add(at) }.0);
                        }
                    });
                });
            });
        }
        let mut acc = RtFl::<1, ACC>::new();
        Warp::zero(&mut acc);
        for j in 0..k_steps {
            let at = ring_base + t * k_steps + j;
            let st = GemvRing::<T, N, C, BLOCKS>::stage(at);
            let ws = GemvRing::<T, N, C, BLOCKS>::a(l.ring, st);
            let xs = GemvRing::<T, N, C, BLOCKS>::b(l.ring, st);
            unsafe {
                let arrived = GemvRing::<T, N, C, BLOCKS>::arrived(l.ring_bars, st);
                let ok = l.wait::<NEAR>(arrived, GemvRing::<T, N, C, BLOCKS>::phase(at));
                if !agree::<NEAR, CONSUMER>(ok, barrier) {
                    return;
                }
                if FOLD {
                    if t == 0 && j == 0 {
                        fold_scale = fold_scale_of(xs.base, (*args).parts);
                    }
                    // The stage's activation row 0: its two columns of the landed bf16 chunk,
                    // quantized into the box (0 past `k`). Rows 1.. are WGMMA columns no store
                    // reads (`m` is 1, `act_quant_fold_takes`).
                    let col = j * C + 2 * tid;
                    let v = if col < (*args).k {
                        i32::lds(xs.base + FOLD_LANDING.chunk + 4 * tid) as u32
                    } else {
                        0
                    };
                    let q = |b: u32| {
                        let d = fmath::div_rn(fmath::from_bf16(b as u16), fold_scale);
                        fmath::max(-E4M3_MAX, fmath::min(d, E4M3_MAX))
                    };
                    let pair = e4m3x2_from_f32x2([q(v), q(v >> 16)]).0;
                    Bf16::sts(xs.idx(0, 2 * tid), Bf16(pair));
                }
                // Read at the last step only: a load between the wait and the WGMMAs is on every
                // stage's path.
                let tail = j == k_steps - 1 && (*args).tail_from < (*args).tail_to;
                if tail {
                    // `b8_zero_tail`: the K tail read past `k`, zeroed before the WGMMAs read it,
                    // across the stage's weight rows then its activation rows (a folded stage's
                    // row 0 is zero there already, its other rows unstored, its chunk unread).
                    let (tail_from, tail_to) = ((*args).tail_from, (*args).tail_to);
                    let width = tail_to - tail_from;
                    let wr = W::<T, C>::ROWS;
                    let rows = if FOLD { wr } else { wr + X::<T, N, C>::ROWS };
                    let mut i = tid;
                    while i < rows * width {
                        let (row, col) = (i / width, tail_from + i % width);
                        let at = if row < wr {
                            ws.idx(row, col)
                        } else {
                            xs.idx(row - wr, col)
                        };
                        // One element's zero: its bytes.
                        let p = l.ring_ptr.add((at - l.ring) as usize);
                        if T::BYTES == 2 {
                            *p.cast::<u16>() = 0;
                        } else {
                            *p = 0;
                        }
                        i += Warpgroup::GROUP_THREADS;
                    }
                }
                if FOLD || tail {
                    mma_fence(&mut acc);
                    Warpgroup::sync(barrier);
                }
                T::mma_abt::<N, C, ACC>(&mut acc, ws, xs);
                mma_async_wait::<0>();
                if tid == 0 && !skip {
                    sync::arrive::<1>(GemvRing::<T, N, C, BLOCKS>::done(l.ring_bars, st));
                }
            }
        }
        // Value `(j, k, e)`'s output: weight row `wrow(k)` by activation row `col(j, k, e)`, the
        // legacy order of its two scales; an unscaled element's, the sum.
        let scaled = |j: usize, k: u32, e: u32| {
            let v = column(acc.tiles[0][j].data[k as usize].0[e as usize]);
            if !T::SCALED {
                return v;
            }
            let a = if FOLD {
                fold_scale
            } else {
                a_s[j][(k / 2) as usize][e as usize]
            };
            fmath::mul(fmath::mul(v, w_s[(k % 2) as usize]), a)
        };
        if PAIR {
            // Warps 0–1 the gate's rows, warps 2–3 the same rows of the up: the up's scaled values
            // through the exchange, the gate's warps the act and the store.
            let slot = |j: usize, k: u32, e: u32| {
                l.exchange() + 4 * ((j as u32 * 8 + k * 2 + e) * 64 + half * 32 + laneid())
            };
            if w >= 2 {
                unroll!(ACC, |j| {
                    unroll!(4, |k| {
                        unroll!(2, |e| {
                            if held(j as u32, k) {
                                unsafe { f32::sts(slot(j, k, e), scaled(j, k, e)) };
                            }
                        });
                    });
                });
            }
            unsafe { Warpgroup::sync(barrier) };
            if w < 2 {
                let (out, n, act) =
                    unsafe { ((*args).out[0] as *mut Bf16, (*args).n[0], (*args).act) };
                // Each activation row's `|act|` maximum over the thread's two weight rows, then
                // over the warp's 16 (lanes `4·g + q`, the same columns at every `g`).
                let mut mx = [[[0f32; 2]; 2]; ACC];
                unroll!(ACC, |j| {
                    unroll!(4, |k| {
                        unroll!(2, |e| {
                            let c = col(j as u32, k, e);
                            if held(j as u32, k) && c < rows {
                                let u = unsafe { f32::lds(slot(j, k, e)) };
                                let gv = scaled(j, k, e);
                                let a = if act == ACT_GELU {
                                    gelu_tanh_mul(gv, u)
                                } else {
                                    silu_mul(gv, u)
                                };
                                let b = fmath::to_bf16(a);
                                let at = c as usize * n as usize + wrow(k) as usize;
                                unsafe { *out.add(at) = Bf16(b) };
                                let m = &mut mx[j][(k / 2) as usize][e as usize];
                                *m = fmath::max(*m, fmath::abs(fmath::from_bf16(b)));
                            }
                        });
                    });
                });
                // Warp `half` of tile `local`'s partial for each of its activation rows.
                let (amax, parts) = unsafe { ((*args).amax as *mut f32, amax_parts(n)) };
                let part = 2 * local + half;
                unroll!(ACC, |j| {
                    unroll!(2, |kk| {
                        unroll!(2, |e| {
                            let mut v = mx[j][kk as usize][e as usize];
                            if held(j as u32, 2 * kk) {
                                unroll!(3, |i| {
                                    v = fmath::max(
                                        v,
                                        warp::shuffle_xor_f32_sync(u32::MAX, v, 4 << i),
                                    );
                                });
                            }
                            let c = col(j as u32, 2 * kk, e);
                            if g == 0 && held(j as u32, 2 * kk) && c < rows {
                                unsafe { *amax.add((c * parts + part) as usize) = v };
                            }
                        });
                    });
                });
            }
            unsafe { Warpgroup::sync(barrier) };
        } else {
            let (mut out, n, add) = unsafe {
                (
                    member(&raw const (*args).out, m) as *mut Bf16,
                    member(&raw const (*args).n, m),
                    (*args).add,
                )
            };
            // A head-split member's tile (`template::HeadSplit`, the fp8 group's only): its rows
            // one head's query or gate, at `first_row - shift` of the `[m, n/2]` half.
            let (mut stride, mut shift) = (n, 0);
            if T::SCALED && !FOLD {
                let head_dim = unsafe { (*args).split_head_dim };
                if head_dim != 0 && m == unsafe { (*args).split_member } {
                    let (gate, at) = HeadSplit { head_dim }.tile(first_row);
                    if gate {
                        out = unsafe { (*args).split_gate } as *mut Bf16;
                    }
                    (stride, shift) = (n / 2, first_row - at);
                }
            }
            unroll!(ACC, |j| {
                unroll!(4, |k| {
                    unroll!(2, |e| {
                        let c = col(j as u32, k, e);
                        if held(j as u32, k) && c < rows && in_n(n, k) {
                            let at = c as usize * stride as usize + (wrow(k) - shift) as usize;
                            let mut v = scaled(j, k, e);
                            if add != 0 {
                                v = fmath::add(fmath::round_bf16(v), r[j][k as usize][e as usize]);
                            }
                            unsafe { *out.add(at) = Bf16(fmath::to_bf16(v)) };
                        }
                    });
                });
            });
        }
    }
}

/// A folded quantization's row scale: the max of the row's `parts` partial maxima, which its
/// play's first stage landed in the box at `xs` (`executor::FOLD_LANDING`), each warp reducing
/// all of them itself (a max, exact in any order), so no warp waits on another; then
/// `quant_rows_fp8`'s scale of it.
#[inline(always)]
unsafe fn fold_scale_of(xs: u32, parts: u32) -> f32 {
    let [(at0, run0), (at1, _)] = FOLD_LANDING.parts;
    let mut amax = 0.0f32;
    let mut i = laneid();
    while i < parts / 4 {
        let at = if i < run0 / 4 {
            at0 + 16 * i
        } else {
            at1 + 16 * (i - run0 / 4)
        };
        let v = unsafe { float4::lds(xs + at) };
        amax = fmath::max(
            amax,
            fmath::max(fmath::max(v[0], v[1]), fmath::max(v[2], v[3])),
        );
        i += WARP;
    }
    unroll!(5, |i| {
        amax = fmath::max(amax, warp::shuffle_xor_f32_sync(u32::MAX, amax, 16 >> i));
    });
    fmath::max(fmath::div_rn(amax, E4M3_MAX), MIN_SCALE)
}

/// `scratchy::ops::fp8_scale`'s smallest scale, `1 / (448 · 512)`, as nvcc writes it.
const MIN_SCALE: f32 = f32::from_bits(0x3692_4925);
const E4M3_MAX: f32 = 448.0;

/// The quantization's consumer for tiles `first .. first + count` of `args`' step: tile `t` is
/// chunk `t % chunks` of row `t / chunks`. The row's amax is the max of its gate/up pair's
/// partials (`executor::amax_parts` a row, each one gate warp's: an exact max, in any order), the
/// warps' maxima meeting through the lane's exchange (two slots of four by the tile's parity, so
/// one barrier a tile orders them); then each thread quantizes its 16 columns of the chunk, and the
/// chunk-0 tile's thread 0 writes the row's scale.
#[inline(always)]
unsafe fn quant_consume(l: &Lane, args: *const QuantActArgs, (first, count): (u32, u32)) {
    let (n, chunks, parts) = unsafe { ((*args).n, (*args).chunks, (*args).parts) };
    let (x, q, scale_of, amax_of) = unsafe {
        (
            (*args).x as *const Bf16,
            (*args).q as *mut u8,
            (*args).scale as *mut f32,
            (*args).amax as *const f32,
        )
    };
    let tid = Warpgroup::laneid();
    let w = Warpgroup::warpid();
    let barrier = named_barrier(l.lane, WarpRole::Consumer);
    let bf16s = |v: [f32; 4]| {
        let mut f = [0f32; 8];
        unroll!(4, |i| {
            let b = v[i as usize].to_bits();
            f[2 * i as usize] = fmath::from_bf16(b as u16);
            f[2 * i as usize + 1] = fmath::from_bf16((b >> 16) as u16);
        });
        f
    };
    for t in 0..count {
        let tile = first + t;
        let (r, c) = (tile / chunks, tile % chunks);
        let col = c * ACT_QUANT.cols + ACT_QUANT.thread_cols() * tid;
        let at = r as usize * n as usize + col as usize;
        let mut v = [[0f32; 4]; 2];
        if col < n {
            unroll!(2, |h| {
                v[h as usize] =
                    unsafe { float4::ldg(x.add(at + 8 * h as usize) as *const [f32; 4]) };
            });
        }
        // The row's partials, four in flight a round.
        let row = unsafe { amax_of.add((r * parts) as usize) };
        let mut amax = 0.0f32;
        let mut p = tid;
        while p < parts {
            let mut a = [0f32; 4];
            unroll!(4, |u| {
                let at = p + u * Warpgroup::GROUP_THREADS;
                if at < parts {
                    a[u as usize] = unsafe { *row.add(at as usize) };
                }
            });
            unroll!(4, |u| {
                amax = fmath::max(amax, a[u as usize]);
            });
            p += 4 * Warpgroup::GROUP_THREADS;
        }
        unroll!(5, |i| {
            amax = fmath::max(amax, warp::shuffle_xor_f32_sync(u32::MAX, amax, 16 >> i));
        });
        let slots = l.exchange() + 16 * (t % 2);
        unsafe {
            if laneid() == 0 {
                f32::sts(slots + 4 * w, amax);
            }
            Warpgroup::sync(barrier);
            unroll!(4, |i| {
                amax = fmath::max(amax, f32::lds(slots + 4 * i));
            });
        }
        let scale = fmath::max(fmath::div_rn(amax, E4M3_MAX), MIN_SCALE);
        if c == 0 && tid == 0 {
            unsafe { *scale_of.add(r as usize) = scale };
        }
        if col < n {
            let mut bytes = [0f32; 4];
            unroll!(2, |h| {
                let v = bf16s(v[h as usize]);
                unroll!(2, |p| {
                    let mut four = [0f32; 4];
                    unroll!(4, |i| {
                        let d = fmath::div_rn(v[(4 * p + i) as usize], scale);
                        four[i as usize] = fmath::max(-E4M3_MAX, fmath::min(d, E4M3_MAX));
                    });
                    bytes[(2 * h + p) as usize] = f32::from_bits(e4m3x4_from_f32x4(four).0);
                });
            });
            unsafe { float4::stg(q.add(at) as *mut [f32; 4], bytes) };
        }
    }
    // The exchange is free again before the lane's next tile writes it.
    if count > 0 {
        unsafe { Warpgroup::sync(barrier) };
    }
}

/// A ring template's side for `ROLE`.
#[inline(always)]
unsafe fn ring_play<
    const NEAR: bool,
    const ROLE: u32,
    T: Elem,
    const N: u32,
    const C: u32,
    const ACC: usize,
    const BLOCKS: bool,
    const PAIR: bool,
    const FOLD: bool,
    const NARROW: bool,
>(
    l: &Lane,
    args: *const GemvTcArgs,
    tiles: (u32, u32, u32),
    issued: &mut u32,
) {
    unsafe {
        if ROLE == PRODUCER {
            ring_produce::<NEAR, T, N, C, BLOCKS, PAIR, FOLD>(l, args, tiles, issued);
        } else {
            ring_consume::<NEAR, T, N, C, ACC, BLOCKS, PAIR, FOLD, NARROW>(l, args, tiles);
        }
    }
}

/// The lane's fetch warp: every chunk of its ops into its instruction buffers, lane 0 issuing.
#[inline(always)]
unsafe fn fetch(l: &Lane, ops: *const u32, (first, count): (u32, u32)) {
    for c in 0..count.div_ceil(CHUNK) {
        let s = OpRing::stage(c);
        unsafe {
            if c >= OpRing::STAGES {
                sync::wait(OpRing::done(l.op_bars, s), OpRing::refill_phase(c));
            }
            if laneid() == 0 {
                let n = if count - c * CHUNK < CHUNK {
                    count - c * CHUNK
                } else {
                    CHUNK
                };
                let bytes = n * OP_WORDS as u32 * 4;
                let arrived = OpRing::arrived(l.op_bars, s);
                tma::expect_bytes(arrived, bytes);
                let src = ops.add(((first + c * CHUNK) * OP_WORDS as u32) as usize);
                tma::load_async_bytes(OpRing::a(l.ops, s).0, src, bytes, arrived);
            }
        }
    }
}

/// One role of a lane playing its program: every op in order, the ones naming another role
/// skipped, each play dispatched to its template's side for `ROLE`.
#[inline(always)]
unsafe fn play<const NEAR: bool, const ROLE: u32>(
    l: &Lane,
    steps: *const GemvTcArgs,
    counters: *mut u32,
    (_, count): (u32, u32),
) {
    // The role's elected thread and its named barrier's threads.
    let elected = if ROLE == PRODUCER {
        laneid() == 0
    } else {
        Warpgroup::laneid() == 0
    };
    let barrier = named_barrier(l.lane, WarpRole::ALL[ROLE as usize]);
    let role_sync = |id: u32| unsafe {
        if ROLE == PRODUCER {
            Warp::sync(id)
        } else {
            Warpgroup::sync(id)
        }
    };
    let mut issued = 0u32;
    for i in 0..count {
        let (c, k) = (i / CHUNK, i % CHUNK);
        let s = OpRing::stage(c);
        unsafe {
            if k == 0 {
                sync::wait(OpRing::arrived(l.op_bars, s), OpRing::phase(c));
            }
            let at = OpRing::a(l.ops, s).0 + k * OP_WORDS as u32 * 4;
            let word = |w: u32| i32::lds(at + 4 * w) as u32;
            let (code, role, a, b) = (word(0), word(1), word(2), word(3));
            if code == OpCode::Play as u32 {
                let (n, ring_base) = (word(4), word(5));
                let args = steps.add(a as usize);
                let tiles = (b, n, ring_base);
                let template = (*args).template;
                if template == TemplateId::GemvTc as u32 {
                    ring_play::<NEAR, ROLE, Fp8e4m3, B8N, B8C, B8ACC, false, false, false, false>(
                        l,
                        args,
                        tiles,
                        &mut issued,
                    );
                } else if template == TemplateId::GemvTcNarrow as u32 {
                    ring_play::<NEAR, ROLE, Fp8e4m3, B8N, B8C, B8ACC, false, false, false, true>(
                        l,
                        args,
                        tiles,
                        &mut issued,
                    );
                } else if template == TemplateId::GemvTcWide as u32 {
                    ring_play::<NEAR, ROLE, Fp8e4m3, WN, WC, WACC, true, false, false, false>(
                        l,
                        args,
                        tiles,
                        &mut issued,
                    );
                } else if template == TemplateId::GateUpTc as u32 {
                    ring_play::<NEAR, ROLE, Fp8e4m3, B8N, B8C, B8ACC, false, true, false, false>(
                        l,
                        args,
                        tiles,
                        &mut issued,
                    );
                } else if template == TemplateId::GateUpTcNarrow as u32 {
                    ring_play::<NEAR, ROLE, Fp8e4m3, B8N, B8C, B8ACC, false, true, false, true>(
                        l,
                        args,
                        tiles,
                        &mut issued,
                    );
                } else if template == TemplateId::GateUpTcWide as u32 {
                    ring_play::<NEAR, ROLE, Fp8e4m3, WN, WC, WACC, true, true, false, false>(
                        l,
                        args,
                        tiles,
                        &mut issued,
                    );
                } else if template == TemplateId::GemvQuantTc as u32 {
                    ring_play::<NEAR, ROLE, Fp8e4m3, B8N, B8C, B8ACC, false, false, true, true>(
                        l,
                        args,
                        tiles,
                        &mut issued,
                    );
                } else if template == TemplateId::GemvBf16 as u32 {
                    ring_play::<NEAR, ROLE, Bf16, BN, BC, BACC, false, false, false, false>(
                        l,
                        args,
                        tiles,
                        &mut issued,
                    );
                } else if template == TemplateId::GemvBf16Narrow as u32 {
                    ring_play::<NEAR, ROLE, Bf16, BN, BC, BACC, false, false, false, true>(
                        l,
                        args,
                        tiles,
                        &mut issued,
                    );
                } else if template == TemplateId::GemvBf16Wide as u32 {
                    ring_play::<NEAR, ROLE, Bf16, BWN, BWC, BWACC, true, false, false, false>(
                        l,
                        args,
                        tiles,
                        &mut issued,
                    );
                } else if template == TemplateId::QuantAct as u32 && ROLE == CONSUMER {
                    quant_consume(l, args.cast::<QuantActArgs>(), (b, n));
                }
            } else if role == ROLE {
                if code == OpCode::Wait as u32 {
                    if elected {
                        let counter = GridCounter::new(counters.add(a as usize));
                        l.grid_wait::<NEAR>(counter, target(l.epoch, b));
                    }
                    role_sync(barrier);
                } else if code == OpCode::FenceProxyAsync as u32 {
                    fence_proxy_async_global();
                } else if code == OpCode::DrainStores as u32 {
                    tma::store_async_wait::<0>();
                } else if code == OpCode::Arrive as u32 {
                    role_sync(barrier);
                    if elected {
                        GridCounter::new(counters.add(a as usize)).arrive_count(b);
                    }
                }
            }
            if k == CHUNK - 1 || i == count - 1 {
                warp::sync_mask(u32::MAX);
                if laneid() == 0 {
                    sync::arrive::<1>(OpRing::done(l.op_bars, s));
                }
            }
        }
    }
    // The near-miss's producer stops issuing at a hang: its loads in flight land before the CTA
    // exits (one a stage, each the latest of its stage).
    if NEAR && ROLE == PRODUCER {
        let from = if issued > LaneRing::STAGES {
            issued - LaneRing::STAGES
        } else {
            0
        };
        for at in from..issued {
            let arrived = LaneRing::arrived(l.ring_bars, LaneRing::stage(at));
            let t0 = now_ns();
            while !unsafe { sync::try_wait(arrived, LaneRing::phase(at)) }
                && now_ns() - t0 < BOUND_NS
            {}
        }
    }
}

/// CTA `sm`'s share of the segment's read-only head `[head, end)` (its maps, operands, ops and
/// lanes table) into L2, lines `sm, sm + 132, ..` (one CTA a SM), then every map of the head
/// (`[head, steps)`) into the SM's descriptor cache. Every CTA's first reads are a chain of them
/// (its lanes slot, its ops, its step's operands, the step's maps), each a miss after the layers
/// between two launches flushed L2; striped over the grid, the misses are taken at once.
#[inline(always)]
unsafe fn prefetch_head(head: *const u8, (steps, end): (*const u8, *const u8), sm: u32) {
    let lines = (end as usize - head as usize).div_ceil(PREFETCH_LINE);
    let mut line = sm as usize;
    while line < lines {
        let at = unsafe { head.add(line * PREFETCH_LINE) };
        unsafe { ptx_asm!("prefetch.global.L2 [%0];", in("l") at, clobber("memory")) };
        line += thread::gridDim_x() as usize;
    }
    // `gl::prefetch_tma`'s instruction, on each map's address whatever its box.
    let mut map = head;
    while map < steps {
        unsafe {
            ptx_asm!("{prefetch.tensormap [%0];}", in("l") map, clobber("memory"));
            map = map.add(MAP_BYTES);
        }
    }
}

/// The executor's body: `NEAR` the near-miss's.
#[inline(always)]
unsafe fn run<const NEAR: bool>(
    (bars, stalled): (u32, u32),
    head: *const u8,
    ops: *const u32,
    lanes: *const u32,
    steps: *const GemvTcArgs,
    counters: *mut u32,
    epochs: *mut u32,
    stalls: *mut u32,
) {
    let (tid, sm) = (thread::threadIdx_x(), thread::blockIdx_x());
    // The near-miss takes no prefetch: a speed hint its hang does not depend on, and the
    // registers its bounded waits need.
    if !NEAR && tid == 0 {
        unsafe { prefetch_head(head, (steps as *const u8, counters as *const u8), sm) };
    }
    // Read through a volatile load, so the end's bump below re-derives its address instead of
    // keeping this one live across the play.
    let epoch = unsafe { epochs.add(sm as usize).read_volatile() };
    let smem = DynamicSharedArray::<u8, 1024>::get_raw();
    let base = unsafe { cvta_generic_to_shared_u32(smem) };
    let lane_of = |lane: u32| Lane {
        lane,
        ring_bars: bars + 8 * LANE_SEMAPHORES as u32 * lane,
        op_bars: bars + 8 * (LANE_SEMAPHORES as u32 * lane + LaneRing::SEMAPHORES as u32),
        ring: base + LANE_FOOTPRINT.smem * lane,
        ops: base + LANE_FOOTPRINT.smem * LANES + 2 * CHUNK_BYTES * lane,
        ring_ptr: unsafe { smem.add((LANE_FOOTPRINT.smem * lane) as usize) },
        stalled,
        epoch,
    };
    // Each warp's lane and that lane's program, read before the setup below so the read's latency
    // runs under it: the warp's first op fetch waits on nothing else.
    let w = warpid();
    let lane = if w < PRODUCER_WARPS {
        w % LANES
    } else {
        (w - PRODUCER_WARPS) / Warpgroup::GROUP_WARPS
    };
    let program = unsafe {
        let slot = lane_slot(sm, lane);
        (*lanes.add(2 * slot), *lanes.add(2 * slot + 1))
    };
    unsafe {
        if tid == 0 {
            for lane in 0..LANES {
                let l = lane_of(lane);
                for s in 0..LaneRing::STAGES {
                    sync::init_semaphore::<0, 1>(LaneRing::arrived(l.ring_bars, s));
                    sync::init_semaphore::<1, 0>(LaneRing::done(l.ring_bars, s));
                }
                for s in 0..OpRing::STAGES {
                    sync::init_semaphore::<0, 1>(OpRing::arrived(l.op_bars, s));
                    sync::init_semaphore_count(OpRing::done(l.op_bars, s), OP_READERS);
                }
            }
            i32::sts(stalled, 0);
        }
        thread::sync_threads();
        if w < PRODUCER_WARPS {
            Warpgroup::decrease_registers::<PRODUCER_REGS>();
            if w < LANES {
                play::<NEAR, PRODUCER>(&lane_of(lane), steps, counters, program);
            } else if w < 2 * LANES {
                fetch(&lane_of(lane), ops, program);
            }
        } else {
            Warpgroup::increase_registers::<CONSUMER_REGS>();
            // Re-read after the setup, not held across it: the consumer's play keeps only its op
            // count, and a value live from the kernel's entry is one ptxas spills in the bf16
            // ring's body (8 bytes, both entries). The line is the one this warp just read.
            let slot = lane_slot(sm, lane);
            let program = (program.0, lanes.add(2 * slot + 1).read_volatile());
            play::<NEAR, CONSUMER>(&lane_of(lane), steps, counters, program);
        }
        thread::sync_threads();
        // The first consumer thread bumps the epoch: it holds `epochs` across the play at the
        // consumer role's registers, not the producer's. Re-read, not held across the play: only
        // this store writes it, after every read.
        if tid == PRODUCER_WARPS * WARP {
            let at = epochs.add(thread::blockIdx_x() as usize);
            at.write_volatile(at.read_volatile().wrapping_add(1));
            if NEAR {
                *stalls.add(sm as usize) = i32::lds(stalled) as u32;
            }
        }
    }
}

/// The executor: grid one CTA on each of the device's SMs, `executor::THREADS` threads,
/// `executor::SMEM` bytes of dynamic shared memory, launched cooperatively. `head` is the start of
/// the segment's read-only data, which runs to `counters`; `ops` is every lane's program, `lanes`
/// each lane's `(first op, ops)` by `executor::lane_slot`, `steps` the segment's steps' operands,
/// `counters` its grid counters, `epochs` the launches each SM has played (read, then bumped at
/// the end). `stalls` is unwritten.
#[kernel]
#[launch_bounds(384, 1)]
pub unsafe fn executor(
    head: *const u8,
    ops: *const u32,
    lanes: *const u32,
    steps: *const GemvTcArgs,
    counters: *mut u32,
    epochs: *mut u32,
    stalls: *mut u32,
) {
    static mut BARS: SharedArray<u64, SEMAPHORES, 8> = SharedArray::UNINIT;
    static mut STALLED: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
    unsafe {
        let shared = (
            cvta_generic_to_shared_u32(&raw const BARS as *const u8),
            cvta_generic_to_shared_u32(&raw const STALLED as *const u8),
        );
        run::<false>(shared, head, ops, lanes, steps, counters, epochs, stalls)
    }
}

/// [`executor`] with the ring templates' near-miss: a consumer skips its ring release for a tile
/// whose first weight scale is 0 (a bf16 GEMV's: whose first weight element is `+0`), and every
/// ring and counter wait is bounded; it prefetches no head. `stalls[sm]` is 1 when SM `sm` saw a
/// wait run past the bound (the skip's hang), else 0.
#[kernel]
#[launch_bounds(384, 1)]
pub unsafe fn executor_near_miss(
    head: *const u8,
    ops: *const u32,
    lanes: *const u32,
    steps: *const GemvTcArgs,
    counters: *mut u32,
    epochs: *mut u32,
    stalls: *mut u32,
) {
    static mut BARS: SharedArray<u64, SEMAPHORES, 8> = SharedArray::UNINIT;
    static mut STALLED: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
    unsafe {
        let shared = (
            cvta_generic_to_shared_u32(&raw const BARS as *const u8),
            cvta_generic_to_shared_u32(&raw const STALLED as *const u8),
        );
        run::<true>(shared, head, ops, lanes, steps, counters, epochs, stalls)
    }
}

/// The executor's dynamic shared memory, for its launcher's check.
pub const DYNAMIC_SMEM: u32 = SMEM;
const _: () = assert!(SMEM > SMEM_ALIGN);
const _: () = assert!(WARP == 32);
const _: () = assert!(Group::<1>::GROUP_THREADS == WARP);
const _: () = assert!(ACT_SILU != ACT_GELU && ACT_QUANT.thread_cols() == 16);
const _: () = assert!(
    B8.pair_exchange() <= EXCHANGE_BYTES && B8_WIDE.pair_exchange() <= EXCHANGE_BYTES,
    "the pair's up values fit the exchange: `ACC · 8` values a thread, of 64 threads"
);
