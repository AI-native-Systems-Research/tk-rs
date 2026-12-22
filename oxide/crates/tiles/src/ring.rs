//! A TMA ring: `STAGES` stages of one `A` tile and one `B` tile, each stage behind an `arrived`
//! semaphore (the producer's loads landed) and a `done` semaphore (the consumers released it), in
//! one of two layouts:
//!
//! - `BLOCKS = false`, `gemv_fp8_tc.cu`'s: every stage's `A` first, then every stage's `B`, from a
//!   1024-aligned base, with TK's `SLACK` bytes of dynamic shared memory on top
//!   (`tma_swizzle_allocator`'s alignment room, kept so both builds have the same occupancy);
//! - `BLOCKS = true`, `prototype::lcf`'s (TK/prototype/lcf/lcf.cuh, TK/prototype/common/
//!   templates.cuh): stage `s` is one `padder<input_block>` (its `A`, then its `B`), each
//!   [`BLOCK_ALIGN`]-aligned, so a stage's stride is its bytes rounded up to that.
//!
//! The stage and phase arithmetic lives here once. A ring played as one sequence of loads: load `j`
//! uses stage `j % STAGES`, waits for `arrived` at phase `(j / STAGES) % 2`, and, from
//! `j = STAGES` on, first waits for `done` of the load `STAGES` before it, at phase
//! `((j - STAGES) / STAGES) % 2`. A ring that restarts at stage 0 for every task (lcf's) tracks each
//! stage's phase in a [`PhaseBits`] instead (TK/common/util.cuh's `get_phasebit`,
//! `update_phasebit`, `ring_advance`).

use core::marker::PhantomData;

use crate::st::Shared;

/// lcf's `FORCE_ALIGN` default: a `padder`'s alignment.
pub const BLOCK_ALIGN: u32 = 1024;

pub struct Ring<
    const STAGES: u32,
    const SLACK: u32,
    A: Shared,
    B: Shared,
    const BLOCKS: bool = false,
>(PhantomData<(A, B)>);

impl<const STAGES: u32, const SLACK: u32, A: Shared, B: Shared, const BLOCKS: bool>
    Ring<STAGES, SLACK, A, B, BLOCKS>
{
    const SHAPE: bool = {
        assert!(STAGES > 0, "a ring has a stage");
        true
    };
    pub const STAGES: u32 = if Self::SHAPE { STAGES } else { 0 };
    /// One stage's bytes: what its `arrived` semaphore expects (`sizeof(input_block)`).
    pub const STAGE_BYTES: u32 = A::BYTES + B::BYTES;
    /// The distance between two stages' `A`s: `sizeof(padder<input_block>)` for `BLOCKS`.
    pub const STAGE_STRIDE: u32 = if BLOCKS {
        Self::STAGE_BYTES.div_ceil(BLOCK_ALIGN) * BLOCK_ALIGN
    } else {
        A::BYTES
    };
    /// The ring's dynamic shared memory: its stages and `SLACK`.
    pub const SMEM: u32 = if BLOCKS {
        Self::STAGES * Self::STAGE_STRIDE + SLACK
    } else {
        Self::STAGES * Self::STAGE_BYTES + SLACK
    };
    /// Its semaphores: `arrived` then `done`, one each per stage, 8 bytes apiece.
    pub const SEMAPHORES: usize = 2 * Self::STAGES as usize;

    /// Stage `s`'s `A`, by its offset.
    #[inline(always)]
    pub fn a_at(base: u32, s: u32) -> u32 {
        base + Self::STAGE_STRIDE * s
    }
    /// Stage `s`'s `B`, by its offset.
    #[inline(always)]
    pub fn b_at(base: u32, s: u32) -> u32 {
        if BLOCKS {
            base + Self::STAGE_STRIDE * s + A::BYTES
        } else {
            base + Self::STAGES * A::BYTES + B::BYTES * s
        }
    }
    #[inline(always)]
    pub fn a(base: u32, s: u32) -> A {
        A::at(Self::a_at(base, s))
    }
    #[inline(always)]
    pub fn b(base: u32, s: u32) -> B {
        B::at(Self::b_at(base, s))
    }
    #[inline(always)]
    pub fn arrived(bars: u32, s: u32) -> u32 {
        bars + 8 * s
    }
    #[inline(always)]
    pub fn done(bars: u32, s: u32) -> u32 {
        bars + 8 * Self::STAGES + 8 * s
    }
    /// Load `j`'s stage.
    #[inline(always)]
    pub fn stage(j: u32) -> u32 {
        j % Self::STAGES
    }
    /// The phase load `j`'s `arrived` completes.
    #[inline(always)]
    pub fn phase(j: u32) -> u32 {
        (j / Self::STAGES) % 2
    }
    /// The phase of `done` the producer waits on before load `j` refills its stage (`j >= STAGES`).
    #[inline(always)]
    pub fn refill_phase(j: u32) -> u32 {
        ((j - Self::STAGES) / Self::STAGES) % 2
    }
    /// `ring_advance<STAGES>(ring)`: the stage after `ring`.
    #[inline(always)]
    pub fn advance(ring: u32) -> u32 {
        (ring + 1) % Self::STAGES
    }
    /// The ring's phase bits, as lcf starts them: `0xFFFF0000`.
    #[inline(always)]
    pub fn phase_bits() -> PhaseBits {
        const {
            assert!(
                STAGES <= PhaseBits::STAGES,
                "a phase bitfield holds 16 stages a half"
            )
        };
        PhaseBits(0xFFFF_0000)
    }
}

/// lcf's `semaphore_bitfield`: stage `s`'s `arrived` phase at bit `s` (half 0, starting at 0) and
/// its `done` phase at bit `s + 16` (half 1, starting at 1, the phase before a fresh barrier's
/// first, which a wait passes at once). Each thread keeps its own copy across tasks.
#[derive(Clone, Copy)]
pub struct PhaseBits(pub u32);

impl PhaseBits {
    /// The stages one half holds.
    pub const STAGES: u32 = 16;

    /// `get_phasebit<HALF>(bitfield, ring)`.
    #[inline(always)]
    pub fn get<const HALF: u32>(self, ring: u32) -> u32 {
        const { assert!(HALF <= 1, "a bitfield has two halves") };
        (self.0 >> (ring + HALF * Self::STAGES)) & 1
    }

    /// `update_phasebit<HALF>(bitfield, ring)`.
    #[inline(always)]
    pub fn update<const HALF: u32>(&mut self, ring: u32) {
        const { assert!(HALF <= 1, "a bitfield has two halves") };
        self.0 ^= 1 << (ring + HALF * Self::STAGES);
    }
}
