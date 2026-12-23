// SPDX-License-Identifier: Apache-2.0
//! EACH TEMPLATE'S TILE SHAPE (#62 §2).
//!
//! A template's device code (`oxide/`) writes its shared tiles and its ring from these consts, and
//! the partition pass (`crates/compiler`) splits a step into the tiles the template computes by
//! the same consts: one shape, read by both, so a tile instruction is always one template tile.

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
}
