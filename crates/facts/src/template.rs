// SPDX-License-Identifier: Apache-2.0
//! EACH TEMPLATE'S TILE SHAPE (#62 §2).
//!
//! A template's device code (`oxide/`) writes its shared tiles and its ring from these consts, and
//! the partition pass (`crates/compiler`) splits a step into the tiles the template computes by
//! the same consts: one shape, read by both, so a tile instruction is always one template tile.

use crate::machine::{H100_SXM, H100_WARP_SPEC, MachineFacts, WarpRole, WarpSpecFacts};

/// The tensor-core decode GEMV's shape (B8, `oxide/crates/spike-b8`): a CTA's `rows` weight rows
/// over the whole K, `k_step` columns a ring stage, against an activation box of `act_rows` rows
/// (WGMMA's N: one real row, the rest TMA's zero fill), through a ring of `stages`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemvTcShape {
    /// Weight rows a tile: the WGMMA's M side, and the multiple every `n` and `k` is.
    pub rows: u32,
    /// K columns a ring stage loads.
    pub k_step: u32,
    /// The activation box's rows: the WGMMA's N side.
    pub act_rows: u32,
    /// Ring stages.
    pub stages: u32,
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
}

/// B8: 64 weight rows by a 256-wide K step, against WGMMA's n32, through 4 stages.
pub const B8: GemvTcShape = GemvTcShape {
    rows: 64,
    k_step: 256,
    act_rows: 32,
    stages: 4,
};

impl GemvTcShape {
    /// One ring stage's bytes: a `rows × k_step` e4m3 weight box and an `act_rows × k_step` e4m3
    /// activation box.
    pub const fn stage_bytes(&self) -> u32 {
        (self.rows + self.act_rows) * self.k_step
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
    fn b8_runs_two_lanes_to_an_sm_by_its_consumer_warpgroups_and_its_ring() {
        assert_eq!(B8.footprint().smem, 98_304);
        assert_eq!(B8_LANES.get(), 2);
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
