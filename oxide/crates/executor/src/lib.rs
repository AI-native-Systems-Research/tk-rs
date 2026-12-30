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
//! - **The expert forms** (`Template::GemvTcExpert`, `GateUpTcExpert`) are B8 and the pair over
//!   `gemv_fp8_tc.cu`'s `EXPERT` contract, narrow: a tile is one pick's (`GemvTcArgs::pick_tiles`
//!   a pick), its activation box row 0 the pick's row alone (the `[a_rows, 1, k]` view, every
//!   other row TMA's zero fill), its weight rows its expert's (`topk[pick]`), its epilogue the one
//!   column, stored at the pick's row: the legacy expert launch's CTA for that pick, bit for bit.
//!
//! [`executor_near_miss`] is the template ABI's near-miss (E5): the same executor whose B8 skips
//! its internal ring release on a data predicate (a tile whose first weight scale is 0). Its waits
//! are bounded, so the hang the skip causes is reported, never waited out. It does not dispatch the
//! expert forms: their arms alone spill its bounded waits' registers (8 bytes), and the near-miss
//! tests the ring's release, which the dense B8 shares.
#![no_std]

use cuda_device::shared::{DynamicSharedArray, SharedArray, cvta_generic_to_shared_u32};
use cuda_device::{kernel, launch_bounds, ptx_asm, thread, warp};

use scratchy_target_cuda_facts::counter::Target;
use scratchy_target_cuda_facts::executor::{
    ACT_GELU, ACT_SILU, CHUNK, CHUNK_BYTES, FOLD_LANDING, GATE_UP_WEIGHT, GEMV_TC_ACT,
    GEMV_TC_WEIGHT, GEMV_TC_WIDE_ACT, GEMV_TC_WIDE_WEIGHT, GemvTcArgs, LANE_COUNT, LANE_FOOTPRINT, LANE_STRIDE,
    LANES, MAP_BYTES, OP_READERS, OP_WORDS, OpCode, PREFETCH_LINE, QuantActArgs, RING_STAGES, SMEM,
    STEP_BYTES, THREADS, TemplateId, amax_parts, lane_slot, target,
};
use scratchy_target_cuda_facts::machine::{H100_WARP_SPEC, WarpRole};
use scratchy_target_cuda_facts::template::{
    ACT_QUANT, B8, B8_WIDE, EXCHANGE_BYTES, GATE_UP_BOX_COLS, GATE_UP_ROWS, NARROW_ROWS,
    SMEM_ALIGN, named_barrier,
};
use scratchy_target_cuda_tiles::convert::{e4m3x2_from_f32x2, e4m3x4_from_f32x4};
use scratchy_target_cuda_tiles::dtype::Bf16;
use scratchy_target_cuda_tiles::fmath;
use scratchy_target_cuda_tiles::gl::Coord;
use scratchy_target_cuda_tiles::grid_sync::{GridCounter, acquire, fence_proxy_async_global};
use scratchy_target_cuda_tiles::group::{Group, Warp, Warpgroup, laneid, warpid};
use scratchy_target_cuda_tiles::mma::{mma_abt, mma_async_wait, mma_fence};
use scratchy_target_cuda_tiles::ring::Ring;
use scratchy_target_cuda_tiles::rt::RtFl;
use scratchy_target_cuda_tiles::st::{Shared, StFp8e4m3};
use scratchy_target_cuda_tiles::sync::{self, WARP};
use scratchy_target_cuda_tiles::tma::{self, TensorMap};
use scratchy_target_cuda_tiles::unroll;
use scratchy_target_cuda_tiles::util::{Move, float4};

/// A ring template's weight box (`C` its K step) and its activation box (`N` rows, WGMMA's N):
/// B8's `W<256>`, `X<32, 256>` (`executor::GEMV_TC_WEIGHT`/`GEMV_TC_ACT`), the wide box's
/// `W<128>`, `X<64, 128>`.
type W<const C: u32> = StFp8e4m3<{ B8.rows }, C>;
type X<const N: u32, const C: u32> = StFp8e4m3<N, C>;

/// A ring template's ring: B8's every stage's weight box then every stage's activation box (no
/// slack: the CTA keeps the alignment room once, `executor::SMEM`); the wide box's stage `s` its
/// weight box then its activation box at B8's stage `s` weight box (`BLOCKS`, one B8 weight box a
/// stage). Every ring has the lane's stages, so its semaphores and phases are the lane's.
type GemvRing<const N: u32, const C: u32, const BLOCKS: bool> =
    Ring<RING_STAGES, 0, W<C>, X<N, C>, BLOCKS>;
type LaneRing = GemvRing<B8N, B8C, false>;
type WideRing = GemvRing<WN, WC, true>;

/// Each ring template's activation rows (WGMMA's N), K step and accumulator width (`rt_fl<16, N>`'s
/// base tiles), from its shape.
const B8N: u32 = B8.act_rows;
const B8C: u32 = B8.k_step;
const B8ACC: usize = (B8N / 16) as usize;
const WN: u32 = B8_WIDE.act_rows;
const WC: u32 = B8_WIDE.k_step;
const WACC: usize = (WN / 16) as usize;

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
    LaneRing::STAGE_BYTES == B8.stage_bytes() && WideRing::STAGE_BYTES == B8_WIDE.stage_bytes()
);
const _: () = assert!(
    WideRing::STAGE_STRIDE == W::<B8C>::BYTES && WideRing::STAGES == LaneRing::STAGES,
    "the wide ring's stage `s` lies inside B8's stage `s` weight box, behind the same semaphores"
);
/// Whether the `R × C` e4m3 shared tile is the box `b` a map is encoded by.
const fn is_box<const R: u32, const C: u32>(b: scratchy_target_cuda_facts::tma::TileBox) -> bool {
    let t = (StFp8e4m3::<R, C>::ROWS, StFp8e4m3::<R, C>::COLS);
    t.0 == b.rows && t.1 == b.cols && StFp8e4m3::<R, C>::SWIZZLE_BYTES == b.swizzle_bytes
}
const _: () = assert!(
    is_box::<{ B8.rows }, B8C>(GEMV_TC_WEIGHT)
        && is_box::<B8N, B8C>(GEMV_TC_ACT)
        && is_box::<{ B8.rows }, WC>(GEMV_TC_WIDE_WEIGHT)
        && is_box::<WN, WC>(GEMV_TC_WIDE_ACT)
        && is_box::<GATE_UP_ROWS, GATE_UP_BOX_COLS>(GATE_UP_WEIGHT),
    "the executor's boxes are the ones the runtime encodes the maps by"
);
const _: () = assert!(
    W::<B8C>::ROWS * W::<B8C>::SWIZZLE_ELEMENTS == 2 * P::BYTES,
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
    /// The generic address of the ring's base (the K tail's zeroing writes through it).
    ring_ptr: *mut u8,
    stalled: u32,
    /// The shared word holding the CTA's epoch (past the stall flag): read at each grid wait, not
    /// held in a register across the play.
    epoch: u32,
}

impl Lane {
    /// The lane's instruction buffers, past its ring and exchange (`executor::LANE_STRIDE`).
    #[inline(always)]
    fn ops(&self) -> u32 {
        self.ring + LANE_FOOTPRINT.smem
    }

    /// The lane's op count, past its instruction buffers (`executor::LANE_COUNT`).
    #[inline(always)]
    fn count(&self) -> u32 {
        self.ring + LANE_COUNT
    }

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

/// The tile `tile` of a ring step: its block of activation rows, its member, its index in the
/// member (a pair's member is its gate), its pick and the pick's expert. A step on B8's box is one
/// block (`template::wide_box`: the box takes every row of the steps it plays), so only the wide
/// box's tiles divide. The expert form (`EXPERT`, `GemvTcArgs::pick_tiles`): the pick's tiles are
/// its expert's, its block its activation row (`pick / row_div`); a dense tile's pick and expert
/// are 0.
#[inline(always)]
unsafe fn tile_of<const N: u32, const PAIR: bool, const EXPERT: bool>(
    args: *const GemvTcArgs,
    tile: u32,
) -> (u32, u32, u32, u32, u32) {
    let (block, at, pick, expert) = if EXPERT {
        unsafe {
            let pick_tiles = (*args).pick_tiles;
            let pick = tile / pick_tiles;
            let expert = *((*args).topk as *const i32).add(pick as usize) as u32;
            (pick / (*args).row_div, tile % pick_tiles, pick, expert)
        }
    } else if N > B8.act_rows {
        let block_tiles = unsafe { (*args).block_tiles };
        (tile / block_tiles, tile % block_tiles, 0, 0)
    } else {
        (0, tile, 0, 0)
    };
    let (member, local) = if PAIR {
        (0, at)
    } else {
        unsafe { member_of(args, at) }
    };
    (block, member, local, pick, expert)
}

/// What a [`ring_issue`] issues of its stage: both boxes and the stage's arrival; the weight
/// alone, its bytes expected with no arrival (a preload, before the play's waits); or the
/// activation and the arrival alone (the play of a preloaded stage).
const ISSUE_ALL: u32 = 0;
const ISSUE_WEIGHT: u32 = 1;
const ISSUE_ACT: u32 = 2;

/// One ring stage's loads, issued by the producer's lane 0 at ring stage `st`, K step `j` of a tile
/// of activation block `block`, weight tile `local` of its member's map `w_map`, `part` of them
/// (`ISSUE_*`): the activation box (with `FOLD`, the stage's bf16 chunk of the row instead, which
/// the consumer quantizes into the box: its columns to `k`, and at the play's `first` load the
/// pair's partial row maxima, `executor::FOLD_LANDING`; with `EXPERT`, depth `block` of the
/// `[a_rows, 1, k]` view: its row alone, the box's other rows TMA's zero fill), then the weight
/// tile (one box, or the pair's gate and up halves of each atom). Whatever the split, the stage's
/// phase completes once: at its one arrival, every byte of both landed.
#[inline(always)]
unsafe fn ring_issue<
    const N: u32,
    const C: u32,
    const BLOCKS: bool,
    const PAIR: bool,
    const FOLD: bool,
    const EXPERT: bool,
>(
    l: &Lane,
    args: *const GemvTcArgs,
    (st, j, first, part): (u32, u32, bool, u32),
    (block, local, w_map): (u32, u32, u64),
) {
    unsafe {
        let arrived = GemvRing::<N, C, BLOCKS>::arrived(l.ring_bars, st);
        let weight = if part == ISSUE_ALL { W::<C>::BYTES } else { 0 };
        if part == ISSUE_WEIGHT {
            tma::expect_tx(arrived, W::<C>::BYTES);
        } else if FOLD {
            let k = (*args).k;
            let cols = if k - j * C < C { k - j * C } else { C };
            let parts = if first { (*args).parts } else { 0 };
            tma::expect_bytes(arrived, weight + 2 * cols + 4 * parts);
            let xs = GemvRing::<N, C, BLOCKS>::b(l.ring, st);
            // The expert form's row is its pick's (`block`), its maxima that row's.
            let (x_row, amax_row) = if EXPERT {
                (block * k, block * (*args).parts)
            } else {
                (0, 0)
            };
            let src = ((*args).x_bf16 as *const Bf16).add((x_row + j * C) as usize);
            tma::load_async_bytes(xs.base + FOLD_LANDING.chunk, src, 2 * cols, arrived);
            let row = ((*args).amax as *const f32).add(amax_row as usize);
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
            tma::expect_bytes(arrived, weight + X::<N, C>::BYTES);
            let x = &*((*args).x_map as *const TensorMap<X<N, C>, 2>);
            let xs = GemvRing::<N, C, BLOCKS>::b(l.ring, st);
            let at = if EXPERT {
                Coord::new(0, block as i32, 0, j as i32)
            } else {
                Coord::new(0, 0, block as i32, j as i32)
            };
            tma::load_async(xs, x, at, arrived);
        }
        if part == ISSUE_ACT {
            return;
        }
        let ws = GemvRing::<N, C, BLOCKS>::a(l.ring, st);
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
            let b = &*(w_map as *const TensorMap<W<C>, 2>);
            let row = Coord::new(0, 0, local as i32, j as i32);
            tma::load_async(ws, b, row, arrived);
        }
    }
}

/// A tile's activation block, its weight tile in its member's map (an expert form's past its
/// expert's first, `GemvTcArgs::expert_tiles` a expert), and its member's weight map.
#[inline(always)]
unsafe fn tile_coords<const N: u32, const PAIR: bool, const EXPERT: bool>(
    args: *const GemvTcArgs,
    tile: u32,
) -> (u32, u32, u64) {
    unsafe {
        let (block, m, local, _, expert) = tile_of::<N, PAIR, EXPERT>(args, tile);
        let first = if EXPERT {
            expert * (*args).expert_tiles
        } else {
            0
        };
        (block, first + local, member(&raw const (*args).w_map, m))
    }
}

/// Whether the lane's producer may write its ring's load `at`: its stage's earlier load released
/// (the near-miss's bounded wait, agreed across the warp).
#[inline(always)]
unsafe fn ring_refill<const NEAR: bool, const N: u32, const C: u32, const BLOCKS: bool>(
    l: &Lane,
    at: u32,
) -> bool {
    if at < RING_STAGES {
        return true;
    }
    unsafe {
        let st = GemvRing::<N, C, BLOCKS>::stage(at);
        let done = GemvRing::<N, C, BLOCKS>::done(l.ring_bars, st);
        let ok = l.wait::<NEAR>(done, GemvRing::<N, C, BLOCKS>::refill_phase(at));
        agree::<NEAR, PRODUCER>(ok, 0)
    }
}

/// A ring template's producer for tiles `first .. first + count` of `args`' step, its ring's loads
/// from the `ring_base`-th: the lane's producer warp, its lane 0 issuing ([`ring_issue`]). Loads
/// below `split` issue `BELOW` (`ISSUE_*`): a play's preloaded loads their activation alone
/// (`ISSUE_ACT`); a preload (`program::SyncOp::Preload`, one tile) its loads' weights alone
/// (`ISSUE_WEIGHT`), stopping at `split`. Every other load issues whole (a play of `ISSUE_ALL`,
/// its split a constant). `issued` is left one past the last load issued.
///
/// The executor reads a tile's coordinates once, so a stage's refill wait is followed by its
/// issue alone. The near-miss keeps one load index live and derives the rest at the issue: its
/// bounded waits take the producer's registers the coordinates would hold.
#[inline(always)]
unsafe fn ring_produce<
    const NEAR: bool,
    const N: u32,
    const C: u32,
    const BLOCKS: bool,
    const PAIR: bool,
    const FOLD: bool,
    const EXPERT: bool,
    const BELOW: u32,
>(
    l: &Lane,
    args: *const GemvTcArgs,
    (first, count, ring_base): (u32, u32, u32),
    split: u32,
    issued: &mut u32,
) {
    let part = |at: u32| if at < split { BELOW } else { ISSUE_ALL };
    // A preloaded stage's refill wait passed at its preload: its release's phase is still the
    // barrier's last (the next needs this load's arrival), so the wait passes again at once.
    let refill = |at: u32| unsafe { ring_refill::<NEAR, N, C, BLOCKS>(l, at) };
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
                    let tile = tile_coords::<N, PAIR, EXPERT>(args, first + t);
                    let st = GemvRing::<N, C, BLOCKS>::stage(at);
                    let first = if EXPERT { j == 0 } else { at == ring_base };
                    let issue = (st, j, first, part(at));
                    ring_issue::<N, C, BLOCKS, PAIR, FOLD, EXPERT>(l, args, issue, tile);
                }
            }
            *issued = at + 1;
        }
        return;
    }
    let k_steps = unsafe { (*args).k_steps };
    for t in 0..count {
        let tile = unsafe { tile_coords::<N, PAIR, EXPERT>(args, first + t) };
        for j in 0..k_steps {
            let at = ring_base + t * k_steps + j;
            if BELOW == ISSUE_WEIGHT && at == split {
                return;
            }
            if !refill(at) {
                return;
            }
            if laneid() == 0 {
                let st = GemvRing::<N, C, BLOCKS>::stage(at);
                // A folded play lands its row's maxima with its first stage; an expert form's
                // rows are its tiles' picks', so each tile's first stage lands its own.
                let first = if EXPERT { j == 0 } else { at == ring_base };
                let issue = (st, j, first, part(at));
                unsafe { ring_issue::<N, C, BLOCKS, PAIR, FOLD, EXPERT>(l, args, issue, tile) };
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
/// activation rows past `m` unstored. `NARROW` (`template::narrow_epilogue`) holds only the values
/// of the first [`NARROW_ROWS`] activation rows past the K loop, the others dropped at compile
/// time. The expert form (`EXPERT`, narrow) stores column 0 alone, its pick's: output row the
/// pick, at its activation row's scale, its weight rows and scales its expert's. The near-miss
/// skips its ring release for a tile whose first weight scale is 0.
#[inline(always)]
unsafe fn ring_consume<
    const NEAR: bool,
    const N: u32,
    const C: u32,
    const ACC: usize,
    const BLOCKS: bool,
    const PAIR: bool,
    const FOLD: bool,
    const NARROW: bool,
    const EXPERT: bool,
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
        let (block, m, local, pick, expert) =
            unsafe { tile_of::<N, PAIR, EXPERT>(args, first + t) };
        let first_row = if PAIR {
            local * GATE_UP_ROWS
        } else {
            local * B8.rows
        };
        // A member's scales, from its tile's expert's (`GemvTcArgs::expert_rows` a expert).
        let s0 = unsafe {
            let s = member(&raw const (*args).w_scale, m) as *const f32;
            if EXPERT {
                s.add((expert * (*args).expert_rows) as usize)
            } else {
                s
            }
        };
        let skip = NEAR && unsafe { *s0.add(first_row as usize) } == 0.0;
        // The epilogue's inputs, loaded before the K loop so their latency runs under it: the
        // thread's two weight rows' scales (`16·(w % H) + g` and `+ 8`, `H` the warps a member's
        // rows take), the up's same rows for a pair, each of its activation columns' scale and,
        // with a residual, each value's residual; only for the step's rows (a column past them is
        // never stored). The residual is the step's input: no step writes it while this one runs.
        // An expert tile's one column is its pick's: its output row the pick, its scale its
        // activation row's (the box's row 0, `block`).
        let (rows, a_scale) = unsafe {
            let rows = if EXPERT { 1 } else { (*args).m };
            (rows, (*args).a_scale as *const f32)
        };
        let (out_row, a_row) = if EXPERT { (pick, block) } else { (0, 0) };
        let half = if PAIR { w % 2 } else { w };
        let wrow = |k: u32| first_row + 16 * half + g + 8 * (k % 2);
        let col = |j: u32, k: u32, e: u32| {
            let base = if EXPERT { 0 } else { block * N };
            base + 16 * j + 8 * (k / 2) + 2 * q + e
        };
        // Whether value `(j, k, ·)` is a column the epilogue takes: a constant once unrolled.
        let held = |j: u32, k: u32| !NARROW || 16 * j + 8 * (k / 2) < NARROW_ROWS;
        let mut w_s = [0f32; 2];
        let mut a_s = [[[0f32; 2]; 2]; ACC];
        unsafe {
            let s = if PAIR && w >= 2 {
                let up = (*args).w_scale[1] as *const f32;
                if EXPERT {
                    up.add((expert * (*args).expert_rows) as usize)
                } else {
                    up
                }
            } else {
                s0
            };
            unroll!(2, |k| {
                w_s[k as usize] = *s.add(wrow(k) as usize);
            });
            unroll!(ACC, |j| {
                unroll!(2, |kk| {
                    unroll!(2, |e| {
                        let c = col(j as u32, 2 * kk, e);
                        if held(j as u32, 2 * kk) && c < rows {
                            if !FOLD {
                                a_s[j][kk as usize][e as usize] =
                                    *a_scale.add((a_row + c) as usize);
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
                        if held(j as u32, k) && c < rows {
                            let at = (out_row + c) as usize * n as usize + wrow(k) as usize;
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
            let st = GemvRing::<N, C, BLOCKS>::stage(at);
            let ws = GemvRing::<N, C, BLOCKS>::a(l.ring, st);
            let xs = GemvRing::<N, C, BLOCKS>::b(l.ring, st);
            unsafe {
                let arrived = GemvRing::<N, C, BLOCKS>::arrived(l.ring_bars, st);
                let ok = l.wait::<NEAR>(arrived, GemvRing::<N, C, BLOCKS>::phase(at));
                if !agree::<NEAR, CONSUMER>(ok, barrier) {
                    return;
                }
                if FOLD {
                    if (t == 0 || EXPERT) && j == 0 {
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
                    let wr = W::<C>::ROWS;
                    let rows = if FOLD { wr } else { wr + X::<N, C>::ROWS };
                    let mut i = tid;
                    while i < rows * width {
                        let (row, col) = (i / width, tail_from + i % width);
                        let at = if row < wr {
                            ws.idx(row, col)
                        } else {
                            xs.idx(row - wr, col)
                        };
                        *l.ring_ptr.add((at - l.ring) as usize) = 0;
                        i += Warpgroup::GROUP_THREADS;
                    }
                }
                if FOLD || tail {
                    mma_fence(&mut acc);
                    Warpgroup::sync(barrier);
                }
                mma_abt(&mut acc, ws, xs);
                mma_async_wait::<0>();
                if tid == 0 && !skip {
                    sync::arrive::<1>(GemvRing::<N, C, BLOCKS>::done(l.ring_bars, st));
                }
            }
        }
        // Value `(j, k, e)`'s output: weight row `wrow(k)` by activation row `col(j, k, e)`, the
        // legacy order of its two scales.
        let scaled = |j: usize, k: u32, e: u32| {
            let v = column(acc.tiles[0][j].data[k as usize].0[e as usize]);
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
                                let at = (out_row + c) as usize * n as usize + wrow(k) as usize;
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
                                unsafe { *amax.add(((out_row + c) * parts + part) as usize) = v };
                            }
                        });
                    });
                });
            }
            unsafe { Warpgroup::sync(barrier) };
        } else {
            let (out, n, add) = unsafe {
                (
                    member(&raw const (*args).out, m) as *mut Bf16,
                    member(&raw const (*args).n, m),
                    (*args).add,
                )
            };
            unroll!(ACC, |j| {
                unroll!(4, |k| {
                    unroll!(2, |e| {
                        let c = col(j as u32, k, e);
                        if held(j as u32, k) && c < rows {
                            let at = (out_row + c) as usize * n as usize + wrow(k) as usize;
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

/// A ring template's side for `ROLE`: a play of `tiles` (`first, count, ring_base`), its loads
/// below `split` the activation alone with `EXPERT` (the expert forms' preload,
/// `TileOps::preloads`), every load whole otherwise ([`ring_produce`]).
#[inline(always)]
unsafe fn ring_play<
    const NEAR: bool,
    const ROLE: u32,
    const N: u32,
    const C: u32,
    const ACC: usize,
    const BLOCKS: bool,
    const PAIR: bool,
    const FOLD: bool,
    const NARROW: bool,
    const EXPERT: bool,
>(
    l: &Lane,
    args: *const GemvTcArgs,
    tiles: (u32, u32, u32),
    split: u32,
    issued: &mut u32,
) {
    unsafe {
        if ROLE == PRODUCER && EXPERT {
            ring_produce::<NEAR, N, C, BLOCKS, PAIR, FOLD, EXPERT, ISSUE_ACT>(
                l, args, tiles, split, issued,
            );
        } else if ROLE == PRODUCER {
            ring_produce::<NEAR, N, C, BLOCKS, PAIR, FOLD, EXPERT, ISSUE_ALL>(
                l, args, tiles, split, issued,
            );
        } else {
            ring_consume::<NEAR, N, C, ACC, BLOCKS, PAIR, FOLD, NARROW, EXPERT>(l, args, tiles);
        }
    }
}

/// The lane's fetch warp: every chunk of its ops, from its `first`, into its instruction buffers,
/// lane 0 issuing.
#[inline(always)]
unsafe fn fetch(l: &Lane, ops: *const u32, first: u32) {
    let count = unsafe { i32::lds(l.count()) as u32 };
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
                tma::load_async_bytes(OpRing::a(l.ops(), s).0, src, bytes, arrived);
            }
        }
    }
}

/// One role of a lane playing its program: every op in order, the ones naming another role
/// skipped, each play dispatched to its template's side for `ROLE`. The producer reads its op
/// count from the lane's shared memory afresh at each op (`Lane::count`), and its instruction
/// buffers are a constant past its ring (`Lane::ops`): neither holds one of its 40 registers
/// across a play, which the folded expert down's issue takes. The consumer reads it once.
#[inline(always)]
unsafe fn play<const NEAR: bool, const ROLE: u32>(
    l: &Lane,
    steps: *const GemvTcArgs,
    counters: *mut u32,
) {
    let held = unsafe { i32::lds(l.count()) as u32 };
    let count = || {
        if ROLE == PRODUCER {
            unsafe { i32::lds(l.count()) as u32 }
        } else {
            held
        }
    };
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
    let mut i = 0;
    while i < count() {
        let (c, k) = (i / CHUNK, i % CHUNK);
        let s = OpRing::stage(c);
        unsafe {
            if k == 0 {
                sync::wait(OpRing::arrived(l.op_bars, s), OpRing::phase(c));
            }
            let at = OpRing::a(l.ops(), s).0 + k * OP_WORDS as u32 * 4;
            let word = |w: u32| i32::lds(at + 4 * w) as u32;
            let (code, role, a, b) = (word(0), word(1), word(2), word(3));
            // A preload is its producer's alone: its consumer takes it as no op. The near-miss
            // takes none (a speed hint its hang does not depend on), so its plays issue every
            // load whole.
            let preload = code == OpCode::Preload as u32;
            if code == OpCode::Play as u32 || (!NEAR && preload && role == ROLE) {
                let (n, ring_base) = (word(4), word(5));
                let args = steps.add(a as usize);
                let template = (*args).template;
                // A preload is one tile's first `n` loads, their weights: the expert forms' alone
                // (`TileOps::preloads`, which sync insertion's check holds every preload to), the
                // gate/up's or the down's. A play's first `word(6)` loads then take their
                // activation alone (an expert form's; a dense play issues every load whole).
                let (tiles, pre) = ((b, n, ring_base), ring_base + if NEAR { 0 } else { word(6) });
                if preload {
                    if ROLE == PRODUCER {
                        let (tile, split) = ((b, 1, ring_base), ring_base + n);
                        if template == TemplateId::GateUpTcExpert as u32 {
                            ring_produce::<NEAR, B8N, B8C, false, true, false, true, ISSUE_WEIGHT>(
                                l,
                                args,
                                tile,
                                split,
                                &mut issued,
                            );
                        } else {
                            ring_produce::<NEAR, B8N, B8C, false, false, false, true, ISSUE_WEIGHT>(
                                l,
                                args,
                                tile,
                                split,
                                &mut issued,
                            );
                        }
                    }
                } else if template == TemplateId::GemvTc as u32 {
                    ring_play::<NEAR, ROLE, B8N, B8C, B8ACC, false, false, false, false, false>(
                        l,
                        args,
                        tiles,
                        pre,
                        &mut issued,
                    );
                } else if template == TemplateId::GemvTcNarrow as u32 {
                    ring_play::<NEAR, ROLE, B8N, B8C, B8ACC, false, false, false, true, false>(
                        l,
                        args,
                        tiles,
                        pre,
                        &mut issued,
                    );
                } else if template == TemplateId::GemvTcWide as u32 {
                    ring_play::<NEAR, ROLE, WN, WC, WACC, true, false, false, false, false>(
                        l,
                        args,
                        tiles,
                        pre,
                        &mut issued,
                    );
                } else if template == TemplateId::GateUpTc as u32 {
                    ring_play::<NEAR, ROLE, B8N, B8C, B8ACC, false, true, false, false, false>(
                        l,
                        args,
                        tiles,
                        pre,
                        &mut issued,
                    );
                } else if template == TemplateId::GateUpTcNarrow as u32 {
                    ring_play::<NEAR, ROLE, B8N, B8C, B8ACC, false, true, false, true, false>(
                        l,
                        args,
                        tiles,
                        pre,
                        &mut issued,
                    );
                } else if template == TemplateId::GateUpTcWide as u32 {
                    ring_play::<NEAR, ROLE, WN, WC, WACC, true, true, false, false, false>(
                        l,
                        args,
                        tiles,
                        pre,
                        &mut issued,
                    );
                } else if template == TemplateId::GemvQuantTc as u32 {
                    ring_play::<NEAR, ROLE, B8N, B8C, B8ACC, false, false, true, true, false>(
                        l,
                        args,
                        tiles,
                        pre,
                        &mut issued,
                    );
                } else if !NEAR && template == TemplateId::GemvTcExpert as u32 {
                    ring_play::<NEAR, ROLE, B8N, B8C, B8ACC, false, false, false, true, true>(
                        l,
                        args,
                        tiles,
                        pre,
                        &mut issued,
                    );
                } else if !NEAR && template == TemplateId::GemvQuantTcExpert as u32 {
                    ring_play::<NEAR, ROLE, B8N, B8C, B8ACC, false, false, true, true, true>(
                        l,
                        args,
                        tiles,
                        pre,
                        &mut issued,
                    );
                } else if !NEAR && template == TemplateId::GateUpTcExpert as u32 {
                    ring_play::<NEAR, ROLE, B8N, B8C, B8ACC, false, true, false, true, true>(
                        l,
                        args,
                        tiles,
                        pre,
                        &mut issued,
                    );
                } else if template == TemplateId::QuantAct as u32 && ROLE == CONSUMER {
                    quant_consume(l, args.cast::<QuantActArgs>(), (b, n));
                }
            } else if role == ROLE {
                if code == OpCode::Wait as u32 {
                    if elected {
                        let counter = GridCounter::new(counters.add(a as usize));
                        let epoch = i32::lds(l.epoch) as u32;
                        l.grid_wait::<NEAR>(counter, target(epoch, b));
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
            if k == CHUNK - 1 || i + 1 == count() {
                warp::sync_mask(u32::MAX);
                if laneid() == 0 {
                    sync::arrive::<1>(OpRing::done(l.op_bars, s));
                }
            }
        }
        i += 1;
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
        ring: base + LANE_STRIDE * lane,
        ring_ptr: unsafe { smem.add((LANE_STRIDE * lane) as usize) },
        stalled,
        epoch: stalled + 4,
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
            i32::sts(stalled + 4, epoch as i32);
        }
        // The lane's producer warp stores its op count for every role of the lane to read past
        // the barrier: no register holds it across the register split.
        if w < LANES {
            i32::sts(lane_of(lane).count(), program.1 as i32);
        }
        thread::sync_threads();
        if w < PRODUCER_WARPS {
            Warpgroup::decrease_registers::<PRODUCER_REGS>();
            if w < LANES {
                play::<NEAR, PRODUCER>(&lane_of(lane), steps, counters);
            } else if w < 2 * LANES {
                fetch(&lane_of(lane), ops, program.0);
            }
        } else {
            Warpgroup::increase_registers::<CONSUMER_REGS>();
            play::<NEAR, CONSUMER>(&lane_of(lane), steps, counters);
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
    static mut STALLED: SharedArray<u32, 2, 4> = SharedArray::UNINIT;
    unsafe {
        let shared = (
            cvta_generic_to_shared_u32(&raw const BARS as *const u8),
            cvta_generic_to_shared_u32(&raw const STALLED as *const u8),
        );
        run::<false>(shared, head, ops, lanes, steps, counters, epochs, stalls)
    }
}

/// [`executor`] with the ring templates' near-miss: a consumer skips its ring release for a tile
/// whose first weight scale is 0, and every ring and counter wait is bounded; it prefetches no head. `stalls[sm]` is 1 when SM `sm`
/// saw a wait run past the bound (the skip's hang), else 0.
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
    static mut STALLED: SharedArray<u32, 2, 4> = SharedArray::UNINIT;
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
