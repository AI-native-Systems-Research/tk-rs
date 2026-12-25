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
//! - **Sync ops** run on the role they name: a wait's elected thread spins on the grid counter's
//!   acquire to the launch's target (`executor::target`), then the role's named barrier passes its
//!   warps; an arrive drains the role through the same barrier, then its elected thread releases.
//!   Every arrive runs whatever the data says.
//! - **B8** (`Template::GemvTc`) is `gemv_fp8_tc.cu`'s `gemv_fp8_b8_ker` for one tile, statement
//!   for statement (the spike's port, `spike-b8`), dense and one row: same boxes, same K loop,
//!   same WGMMAs and epilogue, so every tile's bits are the legacy launch's.
//!
//! [`executor_near_miss`] is the template ABI's near-miss (E5): the same executor whose B8 skips
//! its internal ring release on a data predicate (a tile whose first weight scale is 0). Its waits
//! are bounded, so the hang the skip causes is reported, never waited out.
#![no_std]

use cuda_device::shared::{DynamicSharedArray, SharedArray, cvta_generic_to_shared_u32};
use cuda_device::{kernel, launch_bounds, ptx_asm, thread, warp};

use scratchy_target_cuda_facts::counter::Target;
use scratchy_target_cuda_facts::executor::{
    CHUNK, CHUNK_BYTES, GEMV_TC_ACT, GEMV_TC_WEIGHT, GemvTcArgs, LANE_FOOTPRINT, LANES, MAP_BYTES,
    OP_READERS, OP_WORDS, OpCode, PREFETCH_LINE, SMEM, THREADS, TemplateId, lane_slot, target,
};
use scratchy_target_cuda_facts::machine::{H100_WARP_SPEC, WarpRole};
use scratchy_target_cuda_facts::template::{B8, SMEM_ALIGN, named_barrier};
use scratchy_target_cuda_tiles::dtype::Bf16;
use scratchy_target_cuda_tiles::fmath;
use scratchy_target_cuda_tiles::gl::Coord;
use scratchy_target_cuda_tiles::grid_sync::{GridCounter, fence_proxy_async_global};
use scratchy_target_cuda_tiles::group::{Group, Warp, Warpgroup, laneid, warpid};
use scratchy_target_cuda_tiles::mma::{mma_abt, mma_async_wait, mma_fence};
use scratchy_target_cuda_tiles::ring::Ring;
use scratchy_target_cuda_tiles::rt::{ColVecOf, RtFl16x32};
use scratchy_target_cuda_tiles::st::{Shared, StFp8e4m3};
use scratchy_target_cuda_tiles::sync::{self, WARP};
use scratchy_target_cuda_tiles::tma::{self, TensorMap};
use scratchy_target_cuda_tiles::util::Move;

/// B8's boxes (`template::B8`, `executor::GEMV_TC_WEIGHT`/`GEMV_TC_ACT`), and a lane's ring of
/// them: no slack, since the CTA keeps the alignment room once (`executor::SMEM`).
type W = StFp8e4m3<{ B8.rows }, { B8.k_step }>;
type X = StFp8e4m3<{ B8.act_rows }, { B8.k_step }>;
type LaneRing = Ring<{ B8.stages }, 0, W, X>;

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
const _: () = assert!(LaneRing::SMEM == LANE_FOOTPRINT.smem);
const _: () = assert!(LaneRing::STAGE_BYTES == B8.stage_bytes());
const _: () = assert!(
    W::ROWS == GEMV_TC_WEIGHT.rows
        && W::COLS == GEMV_TC_WEIGHT.cols
        && W::SWIZZLE_BYTES == GEMV_TC_WEIGHT.swizzle_bytes
        && X::ROWS == GEMV_TC_ACT.rows
        && X::COLS == GEMV_TC_ACT.cols
        && X::SWIZZLE_BYTES == GEMV_TC_ACT.swizzle_bytes,
    "the executor's boxes are the ones the runtime encodes the maps by"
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

/// The CTA's shared state a lane's code takes: its semaphores, its ring and instruction buffers,
/// the stall flag (the near-miss's), the epoch.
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
    #[inline(always)]
    fn w_s(&self, s: u32) -> W {
        LaneRing::a(self.ring, s)
    }
    #[inline(always)]
    fn x_s(&self, s: u32) -> X {
        LaneRing::b(self.ring, s)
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
                if t.reached(c.load()) {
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

/// B8's producer for tiles `first .. first + count` of `args`' step, its ring's loads from the
/// `ring_base`-th: the lane's producer warp, its lane 0 issuing. `issued` is left one past the
/// last load issued.
#[inline(always)]
unsafe fn gemv_produce<const NEAR: bool>(
    l: &Lane,
    args: *const GemvTcArgs,
    (first, count, ring_base): (u32, u32, u32),
    issued: &mut u32,
) {
    let k_steps = unsafe { (*args).k_steps };
    let x = unsafe { &*((*args).x_map as *const TensorMap<X, 2>) };
    for t in 0..count {
        let (m, local) = unsafe { member_of(args, first + t) };
        let b = unsafe { &*(member(&raw const (*args).w_map, m) as *const TensorMap<W, 2>) };
        for j in 0..k_steps {
            let at = ring_base + t * k_steps + j;
            let st = LaneRing::stage(at);
            unsafe {
                if at >= LaneRing::STAGES {
                    let done = LaneRing::done(l.ring_bars, st);
                    let ok = l.wait::<NEAR>(done, LaneRing::refill_phase(at));
                    if !agree::<NEAR, PRODUCER>(ok, 0) {
                        return;
                    }
                }
                if laneid() == 0 {
                    let arrived = LaneRing::arrived(l.ring_bars, st);
                    tma::expect_bytes(arrived, LaneRing::STAGE_BYTES);
                    tma::load_async(l.x_s(st), x, Coord::new(0, 0, 0, j as i32), arrived);
                    tma::load_async(
                        l.w_s(st),
                        b,
                        Coord::new(0, 0, local as i32, j as i32),
                        arrived,
                    );
                }
            }
            *issued = at + 1;
        }
    }
}

/// B8's consumer for the same tiles: the lane's consumer warpgroup. The near-miss skips its ring
/// release for a tile whose first weight scale is 0.
#[inline(always)]
unsafe fn gemv_consume<const NEAR: bool>(
    l: &Lane,
    args: *const GemvTcArgs,
    (first, count, ring_base): (u32, u32, u32),
) {
    let (k_steps, tail_from, tail_to, add) = unsafe {
        (
            (*args).k_steps,
            (*args).tail_from,
            (*args).tail_to,
            (*args).add,
        )
    };
    let a_scale = unsafe { *((*args).a_scale as *const f32) };
    let tid = Warpgroup::laneid();
    let barrier = named_barrier(l.lane, WarpRole::Consumer);
    for t in 0..count {
        let (m, local) = unsafe { member_of(args, first + t) };
        let s = unsafe { member(&raw const (*args).w_scale, m) } as *const f32;
        let skip = NEAR && unsafe { *s.add((local * W::ROWS) as usize) } == 0.0;
        let mut acc = RtFl16x32::new();
        Warp::zero(&mut acc);
        for j in 0..k_steps {
            let at = ring_base + t * k_steps + j;
            let st = LaneRing::stage(at);
            unsafe {
                let ok = l.wait::<NEAR>(LaneRing::arrived(l.ring_bars, st), LaneRing::phase(at));
                if !agree::<NEAR, CONSUMER>(ok, barrier) {
                    return;
                }
                if j == k_steps - 1 && tail_from < tail_to {
                    // `b8_zero_tail`: the K tail read past `k`, zeroed before the WGMMAs read it,
                    // across the stage's weight rows then its activation rows.
                    let width = tail_to - tail_from;
                    let mut i = tid;
                    while i < (W::ROWS + X::ROWS) * width {
                        let (row, col) = (i / width, tail_from + i % width);
                        let at = if row < W::ROWS {
                            l.w_s(st).idx(row, col)
                        } else {
                            l.x_s(st).idx(row - W::ROWS, col)
                        };
                        *l.ring_ptr.add((at - l.ring) as usize) = 0;
                        i += Warpgroup::GROUP_THREADS;
                    }
                    mma_fence(&mut acc);
                    Warpgroup::sync(barrier);
                }
                mma_abt(&mut acc, l.w_s(st), l.x_s(st));
                mma_async_wait::<0>();
                if tid == 0 && !skip {
                    sync::arrive::<1>(LaneRing::done(l.ring_bars, st));
                }
            }
        }
        // Warp `w` holds weight rows `16w .. 16w + 16` of the tile; column 0 is theirs.
        let row = local * W::ROWS + RtFl16x32::ROWS * Warpgroup::warpid();
        unsafe {
            let mut v = ColVecOf::<RtFl16x32>::new();
            Warp::row_sum(&mut v, acc);
            let mut side = ColVecOf::<RtFl16x32>::new();
            side.load_ptr(s.add(row as usize));
            let t = v;
            Warp::mul(&mut v, t, side);
            let t = v;
            Warp::mul(&mut v, t, a_scale);
            if add != 0 {
                let [x, y] = v.data[0][0].0;
                v.data[0][0] = scratchy_target_cuda_tiles::dtype::F32x2([
                    fmath::round_bf16(x),
                    fmath::round_bf16(y),
                ]);
                let r = member(&raw const (*args).residual, m) as *const Bf16;
                side.load_ptr(r.add(row as usize));
                let t = v;
                Warp::add(&mut v, t, side);
            }
            let c = member(&raw const (*args).out, m) as *mut Bf16;
            v.store_ptr(c.add(row as usize));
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
                if (*args).template == TemplateId::GemvTc as u32 {
                    if ROLE == PRODUCER {
                        gemv_produce::<NEAR>(l, args, (b, n, ring_base), &mut issued);
                    } else {
                        gemv_consume::<NEAR>(l, args, (b, n, ring_base));
                    }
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
    let epoch = unsafe { *epochs.add(sm as usize) };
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
            play::<NEAR, CONSUMER>(&lane_of(lane), steps, counters, program);
        }
        thread::sync_threads();
        if tid == 0 {
            *epochs.add(sm as usize) = epoch.wrapping_add(1);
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

/// [`executor`] with B8's near-miss: its consumer skips its ring release for a tile whose first
/// weight scale is 0, and every ring and counter wait is bounded; it prefetches no head. `stalls[sm]` is 1 when SM `sm`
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
