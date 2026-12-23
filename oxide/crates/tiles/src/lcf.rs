//! `prototype::lcf`'s shared facts (TK/prototype/lcf/lcf.cuh, TK/prototype/common/templates.cuh):
//! the producer/consumer warp split with its `setmaxnreg` register budget ([`Roles`]), and the
//! kernel's shared memory and semaphores ([`Lcf`]): the input ring (a [`Ring`] in lcf's layout),
//! the finish block's place on top of it, how many stages a task may fill before the previous
//! task's finish is done, the semaphores' arrivals and the finish semaphore's phase.
//!
//! lcf's persistent task loop is not here: a kernel writes it inline (#36's decision), and in the
//! megakernel the executor owns the grid. A kernel built on these plays, per task, TK's loop:
//! `PhaseBits` from [`Ring::phase_bits`], the ring restarting at stage 0, the producer filling
//! [`Lcf::SAFE_STAGES`] stages, waiting [`Lcf::finish_phase`], then the rest.

use core::marker::PhantomData;

use scratchy_target_cuda_facts::machine::H100_SXM;

use crate::group::{Warpgroup, warpid};
use crate::ring::{BLOCK_ALIGN, PhaseBits, Ring};
use crate::st::Shared;
use crate::sync::{self, WARP};

/// `kittens::MAX_SHARED_MEMORY` for sm_90 (TK/common/util.cuh): the shared memory a block may ask
/// for, the declared machine's (`machine::H100_SXM`).
pub const MAX_SHARED_MEMORY: u32 = H100_SXM.smem_per_block;
/// The H100's register file: 64K 32-bit registers an SM, the declared machine's.
pub const REGISTER_FILE: u32 = H100_SXM.regs_per_sm;

/// A kernel's warps: `CONSUMER_WARPS` consumers (warps `0 ..`), then `PRODUCER_WARPS` producers,
/// one block an SM; after setup the producers run at `PRODUCER_REGS` registers a thread
/// (`warpgroup::decrease_registers`) and the consumers at `CONSUMER_REGS`
/// (`warpgroup::increase_registers`): the GEMMs' 40/232, attention's 24/240. Both sets fit the
/// register file together, checked here.
pub struct Roles<
    const CONSUMER_WARPS: u32,
    const PRODUCER_WARPS: u32,
    const CONSUMER_REGS: u32,
    const PRODUCER_REGS: u32,
>;

impl<
    const CONSUMER_WARPS: u32,
    const PRODUCER_WARPS: u32,
    const CONSUMER_REGS: u32,
    const PRODUCER_REGS: u32,
> Roles<CONSUMER_WARPS, PRODUCER_WARPS, CONSUMER_REGS, PRODUCER_REGS>
{
    const SPLIT: bool = {
        assert!(
            CONSUMER_WARPS > 0 && CONSUMER_WARPS % 4 == 0,
            "consumers are whole warpgroups (setmaxnreg is warpgroup-wide)"
        );
        assert!(
            PRODUCER_WARPS > 0 && PRODUCER_WARPS % 4 == 0,
            "producers are whole warpgroups (setmaxnreg is warpgroup-wide)"
        );
        assert!(
            CONSUMER_REGS % 8 == 0 && PRODUCER_REGS % 8 == 0,
            "n_reg must be a multiple of 8"
        );
        assert!(
            PRODUCER_REGS >= 24 && CONSUMER_REGS <= 256,
            "setmaxnreg's range is 24 ..= 256"
        );
        assert!(
            PRODUCER_REGS <= CONSUMER_REGS,
            "producers give registers up to consumers"
        );
        assert!(
            (CONSUMER_WARPS * CONSUMER_REGS + PRODUCER_WARPS * PRODUCER_REGS) * WARP
                <= REGISTER_FILE,
            "both roles' registers fit the register file"
        );
        true
    };
    pub const CONSUMER_WARPS: u32 = if Self::SPLIT { CONSUMER_WARPS } else { 0 };
    pub const PRODUCER_WARPS: u32 = PRODUCER_WARPS;
    /// `NUM_WARPS_v`, `NUM_THREADS_v`: the block.
    pub const NUM_WARPS: u32 = Self::CONSUMER_WARPS + PRODUCER_WARPS;
    pub const NUM_THREADS: u32 = Self::NUM_WARPS * WARP;
    /// `NUM_CONSUMER_WARPGROUPS_v`.
    pub const CONSUMER_WARPGROUPS: u32 = Self::CONSUMER_WARPS / 4;

    /// lcf's `warpid() >= NUM_CONSUMER_WARPS`: this thread's warp is a producer.
    #[inline(always)]
    pub fn is_producer() -> bool {
        warpid() >= Self::CONSUMER_WARPS
    }

    /// A producer's setup: `warpgroup::decrease_registers<PRODUCER_REGS>()`.
    #[inline(always)]
    pub unsafe fn decrease_producer_registers() {
        unsafe { Warpgroup::decrease_registers::<PRODUCER_REGS>() };
    }

    /// A consumer's setup: `warpgroup::increase_registers<CONSUMER_REGS>()`.
    #[inline(always)]
    pub unsafe fn increase_consumer_registers() {
        unsafe { Warpgroup::increase_registers::<CONSUMER_REGS>() };
    }
}

/// The consumer warp count a [`Lcf`] takes from its kernel's [`Roles`], so the kernel states it once.
pub trait ConsumerWarps {
    const CONSUMER_WARPS: u32;
}

impl<
    const CONSUMER_WARPS: u32,
    const PRODUCER_WARPS: u32,
    const CONSUMER_REGS: u32,
    const PRODUCER_REGS: u32,
> ConsumerWarps for Roles<CONSUMER_WARPS, PRODUCER_WARPS, CONSUMER_REGS, PRODUCER_REGS>
{
    const CONSUMER_WARPS: u32 =
        Roles::<CONSUMER_WARPS, PRODUCER_WARPS, CONSUMER_REGS, PRODUCER_REGS>::CONSUMER_WARPS;
}

/// lcf's shared memory and semaphores for `R`'s consumer warps, `STAGES` input stages
/// of `A` then `B` (`input_block`), `PRODUCER_ARRIVALS` arrivals completing a stage's
/// `inputs_arrived` (`PRODUCER_BARRIER_ARRIVALS`), and the finish block `F`; one block an SM, no
/// scratch block (`padder<empty>`: 1024 bytes), `MAX_SHARED_MEMORY_v`'s default.
pub struct Lcf<
    R: ConsumerWarps,
    const STAGES: u32,
    const PRODUCER_ARRIVALS: u32,
    A: Shared,
    B: Shared,
    F: Shared,
>(PhantomData<(R, A, B, F)>);

impl<
    R: ConsumerWarps,
    const STAGES: u32,
    const PRODUCER_ARRIVALS: u32,
    A: Shared,
    B: Shared,
    F: Shared,
> Lcf<R, STAGES, PRODUCER_ARRIVALS, A, B, F>
{
    /// `MAX_SHARED_MEMORY_v`: `MAX_SHARED_MEMORY / NUM_BLOCKS - 512`.
    const MAX: u32 = MAX_SHARED_MEMORY - 512;
    /// `sizeof(scratch_alloc_block)`: an empty scratch block's padder.
    const SCRATCH: u32 = BLOCK_ALIGN;
    /// `FINISH_BLOCK_OFFSET`.
    const FINISH_BLOCK_OFFSET: u32 = (Self::MAX - 1024) - F::BYTES;
    const LAYOUT: bool = {
        assert!(
            STAGES >= 1 && STAGES <= 16,
            "Invalid number of input pipe stages"
        );
        assert!(
            STAGES * Ring::<STAGES, 0, A, B, true>::STAGE_STRIDE + Self::SCRATCH
                <= Self::MAX - 1024,
            "Shared memory usage exceeds limits"
        );
        assert!(
            Self::MAX - 1024 >= F::BYTES,
            "Finish block is too large for shared memory."
        );
        assert!(
            Self::FINISH_BLOCK_OFFSET >= 1024 + Self::SCRATCH,
            "the finish block sits above the scratch block"
        );
        true
    };
    pub const STAGES: u32 = if Self::LAYOUT { STAGES } else { 0 };
    /// `SAFE_STAGES_BETWEEN_BLOCKS`: the stages below the finish block, at most `STAGES`; a task's
    /// producer fills these before it waits for the previous task's finish.
    pub const SAFE_STAGES: u32 = {
        let non_finish = Self::FINISH_BLOCK_OFFSET - 1024 - Self::SCRATCH;
        let safe = non_finish / Ring::<STAGES, 0, A, B, true>::STAGE_STRIDE;
        if safe < Self::STAGES { safe } else { STAGES }
    };
    /// The launch's dynamic shared memory: the budget less lcf's 1024 bytes of alignment room
    /// (`MAX_SHARED_MEMORY - 1024`, the launchers' `*_SMEM_BYTES`).
    pub const SMEM: u32 = MAX_SHARED_MEMORY - 1024;
    /// What a stage's `inputs_arrived` expects: `sizeof(input_block)`.
    pub const STAGE_BYTES: u32 = Ring::<STAGES, 0, A, B, true>::STAGE_BYTES;
    /// `inputs_arrived[STAGES]`, `inputs_finished[STAGES]`, `finish_finished`.
    pub const SEMAPHORES: usize = 2 * Self::STAGES as usize + 1;

    /// The first input block: the allocator's first 1024-aligned offset past the scratch block,
    /// from the dynamic shared memory's offset `shm`.
    #[inline(always)]
    pub fn inputs(shm: u32) -> u32 {
        shm.div_ceil(BLOCK_ALIGN) * BLOCK_ALIGN + Self::SCRATCH
    }
    /// Stage `s`'s `input.a`, `input.b`, by offset, from [`Self::inputs`].
    #[inline(always)]
    pub fn a_at(inputs: u32, s: u32) -> u32 {
        Ring::<STAGES, 0, A, B, true>::a_at(inputs, s)
    }
    #[inline(always)]
    pub fn b_at(inputs: u32, s: u32) -> u32 {
        Ring::<STAGES, 0, A, B, true>::b_at(inputs, s)
    }
    /// `finish_smem`: `shm + FINISH_BLOCK_OFFSET`, rounded down to 1024 (the swizzle's alignment).
    #[inline(always)]
    pub fn finish_at(shm: u32) -> u32 {
        (shm + Self::FINISH_BLOCK_OFFSET) / BLOCK_ALIGN * BLOCK_ALIGN
    }
    #[inline(always)]
    pub fn finish(shm: u32) -> F {
        F::at(Self::finish_at(shm))
    }
    #[inline(always)]
    pub fn inputs_arrived(bars: u32, s: u32) -> u32 {
        Ring::<STAGES, 0, A, B, true>::arrived(bars, s)
    }
    #[inline(always)]
    pub fn inputs_finished(bars: u32, s: u32) -> u32 {
        Ring::<STAGES, 0, A, B, true>::done(bars, s)
    }
    #[inline(always)]
    pub fn finish_finished(bars: u32) -> u32 {
        bars + 16 * Self::STAGES
    }
    /// `ring_advance<STAGES>(ring)`.
    #[inline(always)]
    pub fn advance(ring: u32) -> u32 {
        Ring::<STAGES, 0, A, B, true>::advance(ring)
    }
    /// The bitfield every thread starts with.
    #[inline(always)]
    pub fn phase_bits() -> PhaseBits {
        let _ = Self::LAYOUT;
        Ring::<STAGES, 0, A, B, true>::phase_bits()
    }
    /// The phase of `finish_finished` task `task_iter`'s producer waits on: `(task_iter % 2) ^ 1`
    /// (the previous task's finish; task 0's passes at once).
    #[inline(always)]
    pub fn finish_phase(task_iter: u32) -> u32 {
        (task_iter % 2) ^ 1
    }

    /// The semaphores' initialization, by each lane of warp `NUM_CONSUMER_WARPS`:
    /// `inputs_arrived` at `PRODUCER_BARRIER_ARRIVALS`, `inputs_finished` and `finish_finished` at
    /// `CONSUMER_BARRIER_ARRIVALS` (one arrival a consumer warp).
    #[inline(always)]
    pub unsafe fn init_semaphores(bars: u32) {
        unsafe {
            for i in 0..Self::STAGES {
                sync::init_semaphore::<PRODUCER_ARRIVALS, 0>(Self::inputs_arrived(bars, i));
                sync::init_semaphore_count(Self::inputs_finished(bars, i), R::CONSUMER_WARPS);
            }
            sync::init_semaphore_count(Self::finish_finished(bars), R::CONSUMER_WARPS);
        }
    }
}
