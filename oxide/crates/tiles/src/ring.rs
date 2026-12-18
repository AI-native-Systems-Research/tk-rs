//! A TMA ring: `STAGES` stages of one `A` tile and one `B` tile, each stage behind an `arrived`
//! semaphore (the producer's loads landed) and a `done` semaphore (the consumers released it). The
//! layout is `gemv_fp8_tc.cu`'s: every stage's `A` first, then every stage's `B`, from a 1024-aligned
//! base, with TK's `SLACK` bytes of dynamic shared memory on top (`tma_swizzle_allocator`'s
//! alignment room, kept so both builds have the same occupancy).
//!
//! The stage and phase arithmetic lives here once: load `j` uses stage `j % STAGES`, waits for
//! `arrived` at phase `(j / STAGES) % 2`, and, from `j = STAGES` on, first waits for `done` of the
//! load `STAGES` before it, at phase `((j - STAGES) / STAGES) % 2`.

use core::marker::PhantomData;

use crate::st::Shared;

pub struct Ring<const STAGES: u32, const SLACK: u32, A: Shared, B: Shared>(PhantomData<(A, B)>);

impl<const STAGES: u32, const SLACK: u32, A: Shared, B: Shared> Ring<STAGES, SLACK, A, B> {
    const SHAPE: bool = {
        assert!(STAGES > 0, "a ring has a stage");
        true
    };
    pub const STAGES: u32 = if Self::SHAPE { STAGES } else { 0 };
    /// One stage's bytes: what its `arrived` semaphore expects.
    pub const STAGE_BYTES: u32 = A::BYTES + B::BYTES;
    /// The kernel's dynamic shared memory.
    pub const SMEM: u32 = Self::STAGES * Self::STAGE_BYTES + SLACK;
    /// Its semaphores: `arrived` then `done`, one each per stage, 8 bytes apiece.
    pub const SEMAPHORES: usize = 2 * Self::STAGES as usize;

    #[inline(always)]
    pub fn a(base: u32, s: u32) -> A {
        A::at(base + A::BYTES * s)
    }
    #[inline(always)]
    pub fn b(base: u32, s: u32) -> B {
        B::at(base + Self::STAGES * A::BYTES + B::BYTES * s)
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
}
