//! `st_fp8e4m3<R, C>`: an R×C e4m3 shared tile, 128-byte swizzled (TK/types/shared/st.cuh), and its
//! K-major WGMMA descriptor (TK/types/shared/descriptor.cuh).
//!
//! A C-byte row is `C / 128` 128-byte atoms, stored as `C / 128` R×128 sub-tiles back to back (atom
//! 0 = columns 0..128 of every row, then atom 1, …); inside an atom, row `r`'s 16-byte chunk `c / 16`
//! is XORed with `r % 8`: TMA's `SWIZZLE_128B` of a `{128, R, C / 128}` box. The tile's base is
//! 1024-aligned, so the swizzle reads only `r` and `c`.

/// A shared tile a [`crate::ring::Ring`] stage holds: its size, and itself at a shared offset.
pub trait Tile: Copy {
    const BYTES: u32;
    fn at(base: u32) -> Self;
}

/// The shared-window offset of an R×C e4m3 tile, 1024-aligned.
#[derive(Clone, Copy)]
pub struct StFp8<const R: u32, const C: u32> {
    pub base: u32,
}

impl<const R: u32, const C: u32> StFp8<R, C> {
    /// The shape TK's 128B swizzle and its descriptor take: rows in whole 8-row swizzle groups,
    /// columns in whole 128-byte atoms. A tile off that shape does not compile.
    const SHAPE: bool = {
        assert!(
            R > 0 && R % 8 == 0,
            "an st_fp8's rows are a multiple of 8 (the 128B swizzle's group)"
        );
        assert!(
            C > 0 && C % Self::ATOM_COLS == 0,
            "an st_fp8's columns are whole 128-byte atoms"
        );
        true
    };
    pub const ROWS: u32 = if Self::SHAPE { R } else { 0 };
    pub const COLS: u32 = if Self::SHAPE { C } else { 0 };
    pub const BYTES: u32 = Self::ROWS * Self::COLS;
    /// The 128B swizzle's span in e4m3 elements (one byte each).
    pub const ATOM_COLS: u32 = 128;
    /// The atoms of a row, and one atom's R rows in bytes.
    pub const ATOMS: u32 = Self::COLS / Self::ATOM_COLS;
    pub const ATOM: u32 = Self::ROWS * Self::ATOM_COLS;
    /// The 32-wide K chunks one e4m3 WGMMA (k32) consumes.
    pub const CHUNKS: u32 = Self::COLS / 32;

    /// Element `(r, c)`'s shared offset (`st::idx`).
    #[inline(always)]
    pub fn idx(self, r: u32, c: u32) -> u32 {
        self.base
            + (c / Self::ATOM_COLS) * Self::ATOM
            + r * Self::ATOM_COLS
            + ((c % Self::ATOM_COLS) ^ ((r % 8) << 4))
    }

    /// The K-major, 128B-swizzle descriptor of its first 32-wide K chunk (`st_descriptor<ST, 0>`):
    /// start `>> 4`, LBO 16 B, SBO 1024 B (8 rows × 128 B), swizzle mode 1 (128B), base offset 0.
    #[inline(always)]
    pub fn descriptor(self) -> u64 {
        (u64::from(self.base >> 4) & 0x3FFF) | (1u64 << 16) | (64u64 << 32) | (1u64 << 62)
    }

    /// The descriptor of K chunk `k` (`0..CHUNKS`) of 32 columns (`chunk_descriptor<32>(k)`): an
    /// add to the whole word, `(k % 4) · 32` bytes inside an atom and `k / 4` atoms on.
    #[inline(always)]
    pub fn chunk_descriptor(self, k: u32) -> u64 {
        self.descriptor() + u64::from(((k % 4) * 32 + (k / 4) * Self::ATOM) >> 4)
    }
}

impl<const R: u32, const C: u32> Tile for StFp8<R, C> {
    const BYTES: u32 = StFp8::<R, C>::BYTES;
    #[inline(always)]
    fn at(base: u32) -> Self {
        Self { base }
    }
}
