//! `st<T, rows, cols, swizzle, swizzle_bytes>`: a shared tile (TK/types/shared/st.cuh), its
//! `st_subtile` view, and its WGMMA shared-memory descriptor (TK/types/shared/descriptor.cuh).
//!
//! A tile is its shared-window offset; every shape fact is a const generic or derived from one, and
//! a shape TK's `static_assert`s refuse does not compile here either. A swizzled tile stores its
//! columns as `cols / swizzle_elements` sub-tiles of `rows × swizzle_bytes` back to back, and XORs
//! each 16-byte chunk's address bits 4–6 with bits 7–9 (`((addr % (swizzle_bytes·8)) >> 7) << 4`):
//! TMA's `SWIZZLE_{32,64,128}B` of the same box. The swizzle reads the address, so a tile sits at
//! an allocator's 1024-aligned offset ([`crate::alloc`]); the shared window's base is aligned past
//! that, so its offsets and TK's generic addresses agree in those bits.

use core::marker::PhantomData;

use crate::dtype::{BASE_TILE_DIM, Dtype, aligned_size, tile_col_dim, tile_row_dim};

/// A shared TK type at a shared-window offset: its size (`sizeof`, the stride of an array of it),
/// and itself at an offset. Arrays of shared types are shared types, so an allocation of
/// `[[A; STAGES]; WARPS]` is TK's `allocate<A, WARPS, STAGES>`.
pub trait Shared: Copy {
    const BYTES: u32;
    fn at(base: u32) -> Self;
}

impl<A: Shared, const N: usize> Shared for [A; N] {
    const BYTES: u32 = A::BYTES * N as u32;
    #[inline(always)]
    fn at(base: u32) -> Self {
        core::array::from_fn(|i| A::at(base + A::BYTES * i as u32))
    }
}

/// `arr[i]` of an array of `A` at offset `base`, at a run-time `i`, by address: an array value
/// indexed at run time would sit in local memory.
#[inline(always)]
pub fn nth<A: Shared>(base: u32, i: u32) -> A {
    A::at(base + A::BYTES * i)
}

/// `st<T, R, C, SWIZZLE, SB>`; `SB` 0 is TK's default, the swizzle the row width allows.
#[derive(Clone, Copy)]
pub struct St<T: Dtype, const R: u32, const C: u32, const SWIZZLE: bool = true, const SB: u32 = 0> {
    pub base: u32,
    _t: PhantomData<T>,
}

/// `st_bf<R, C, SWIZZLE, SB>`.
pub type StBf<const R: u32, const C: u32, const SWIZZLE: bool = true, const SB: u32 = 0> =
    St<crate::dtype::Bf16, R, C, SWIZZLE, SB>;
/// `st_fl<R, C, SWIZZLE, SB>`.
pub type StFl<const R: u32, const C: u32, const SWIZZLE: bool = true, const SB: u32 = 0> =
    St<f32, R, C, SWIZZLE, SB>;
/// `st_fp8e4m3<R, C, SWIZZLE, SB>`.
pub type StFp8e4m3<const R: u32, const C: u32, const SWIZZLE: bool = true, const SB: u32 = 0> =
    St<crate::dtype::Fp8e4m3, R, C, SWIZZLE, SB>;

impl<T: Dtype, const R: u32, const C: u32, const SWIZZLE: bool, const SB: u32>
    St<T, R, C, SWIZZLE, SB>
{
    /// TK's `static_assert`s on the shape.
    const SHAPE: bool = {
        assert!(R > 0 && C > 0, "an st has rows and columns");
        assert!(
            !SWIZZLE || R % tile_row_dim::<T>() == 0,
            "Rows must be divisible by the tile dimension"
        );
        assert!(
            (SWIZZLE && C % tile_col_dim::<T>() == 0) || (!SWIZZLE && C % BASE_TILE_DIM == 0),
            "Cols must be divisible by the tile dimension"
        );
        assert!(
            SB == 0 || SB == 32 || SB == 64 || SB == 128,
            "swizzle_bytes is 0, 32, 64 or 128"
        );
        true
    };
    pub const ROWS: u32 = if Self::SHAPE { R } else { 0 };
    pub const COLS: u32 = if Self::SHAPE { C } else { 0 };
    pub const NUM_ELEMENTS: u32 = Self::ROWS * Self::COLS;
    /// `swizzle_bytes`: `SB`, or the widest swizzle whose span divides the row.
    pub const SWIZZLE_BYTES: u32 = if SB > 0 {
        SB
    } else {
        let tiles = Self::COLS / tile_col_dim::<T>();
        match T::BYTES {
            1 | 2 => {
                if tiles % 4 == 0 {
                    128
                } else if tiles % 2 == 0 {
                    64
                } else {
                    32
                }
            }
            4 => {
                if tiles % 2 == 0 {
                    128
                } else {
                    64
                }
            }
            _ => panic!("no swizzle for this element size"),
        }
    };
    /// One swizzle span in elements (`idx`'s `subtile_cols`), and the spans of a row: TMA's box
    /// is `{SWIZZLE_ELEMENTS, ROWS, ATOMS}`.
    pub const SWIZZLE_ELEMENTS: u32 = Self::SWIZZLE_BYTES / T::BYTES;
    pub const ATOMS: u32 = Self::COLS / Self::SWIZZLE_ELEMENTS;
    /// `sizeof(st)`: `data[rows*cols]`, 128-byte aligned.
    pub const BYTES: u32 = aligned_size(Self::NUM_ELEMENTS * T::BYTES);

    /// Element `(r, c)`'s shared offset (`idx(uint32_t ptr, int2 coord)`).
    #[inline(always)]
    pub fn idx(self, r: u32, c: u32) -> u32 {
        if SWIZZLE {
            let swizzle_repeat = Self::SWIZZLE_BYTES * 8;
            let subtile_cols = Self::SWIZZLE_ELEMENTS;
            let outer_idx = c / subtile_cols;
            let addr = self.base
                + T::BYTES
                    * (outer_idx * Self::ROWS * subtile_cols + r * subtile_cols + c % subtile_cols);
            let swizzle = ((addr % swizzle_repeat) >> 7) << 4;
            addr ^ swizzle
        } else {
            self.base + T::BYTES * (r * Self::COLS + c)
        }
    }
}

impl<T: Dtype, const R: u32, const C: u32> St<T, R, C> {
    /// `subtile<SR, SC>(int2{rr, cc})`: the `(rr, cc)`-th `SR × SC` block. TK builds the view of
    /// `st<T, R, C>` (default swizzle) from `*this`, so only such a tile has one.
    #[inline(always)]
    pub fn subtile<const SR: u32, const SC: u32>(
        self,
        rr: u32,
        cc: u32,
    ) -> StSubtile<T, R, C, SR, SC> {
        StSubtile::new(self, rr, cc)
    }
}

impl<T: Dtype, const R: u32, const C: u32, const SWIZZLE: bool, const SB: u32> Shared
    for St<T, R, C, SWIZZLE, SB>
{
    const BYTES: u32 = St::<T, R, C, SWIZZLE, SB>::BYTES;
    #[inline(always)]
    fn at(base: u32) -> Self {
        Self {
            base,
            _t: PhantomData,
        }
    }
}

/// `st_subtile<st<T, R, C>, SR, SC>`: an `SR × SC` view into a parent `st` at a block offset.
#[derive(Clone, Copy)]
pub struct StSubtile<T: Dtype, const R: u32, const C: u32, const SR: u32, const SC: u32> {
    pub data: u32,
    pub row_offset: u32,
    pub col_offset: u32,
    _t: PhantomData<T>,
}

impl<T: Dtype, const R: u32, const C: u32, const SR: u32, const SC: u32>
    StSubtile<T, R, C, SR, SC>
{
    /// `st::subtile`'s and `st_subtile`'s `static_assert`s.
    const SHAPE: bool = {
        assert!(SR > 0 && SC > 0, "Subtile dimensions must be positive.");
        assert!(
            St::<T, R, C>::ROWS % tile_row_dim::<T>() == 0,
            "Underlying rows must be divisible by the tile dimension"
        );
        assert!(
            C % tile_col_dim::<T>() == 0,
            "Underlying cols must be divisible by the tile dimension"
        );
        assert!(
            SR % tile_row_dim::<T>() == 0,
            "Subtile rows must be divisible by the base tile row dimension."
        );
        assert!(
            SC % tile_col_dim::<T>() == 0,
            "Subtile cols must be divisible by the base tile col dimension."
        );
        assert!(
            R % SR == 0,
            "Parent tile rows must be divisible by subtile rows."
        );
        assert!(
            C % SC == 0,
            "Parent tile cols must be divisible by subtile cols."
        );
        true
    };
    pub const ROWS: u32 = if Self::SHAPE { SR } else { 0 };
    pub const COLS: u32 = if Self::SHAPE { SC } else { 0 };

    #[inline(always)]
    fn new(src: St<T, R, C>, rr: u32, cc: u32) -> Self {
        Self {
            data: src.base,
            row_offset: rr * Self::ROWS,
            col_offset: cc * Self::COLS,
            _t: PhantomData,
        }
    }

    /// Element `(r, c)` of the view, as the parent's (`st_subtile::idx(uint32_t, int2)`, its
    /// swizzled branch: the parent always is).
    #[inline(always)]
    pub fn idx(self, r: u32, c: u32) -> u32 {
        let (r, c) = (r + self.row_offset, c + self.col_offset);
        let swizzle_bytes = St::<T, R, C>::SWIZZLE_BYTES;
        let swizzle_repeat = swizzle_bytes * 8;
        let subtile_cols = swizzle_bytes / T::BYTES;
        let outer_idx = c / subtile_cols;
        let underlying_rows = St::<T, R, C>::ROWS;
        let addr = self.data
            + T::BYTES
                * (outer_idx * underlying_rows * subtile_cols
                    + r * subtile_cols
                    + c % subtile_cols);
        let swizzle = ((addr % swizzle_repeat) >> 7) << 4;
        addr ^ swizzle
    }
}

/// `detail::matrix_descriptor_encode_addr` and `_encode_offset` (sm_90: 14 bits of `x >> 4`).
#[inline(always)]
const fn encode(x: u64) -> u64 {
    (x >> 4) & 0x3FFF
}

/// `detail::matrix_descriptor_raw`.
#[inline(always)]
const fn matrix_descriptor_raw(
    addr: u32,
    leading_dim_offset: u32,
    stride_dim_offset: u32,
    swizzle_mode: u64,
) -> u64 {
    encode(addr as u64)
        | encode(leading_dim_offset as u64) << 16
        | encode(stride_dim_offset as u64) << 32
        | swizzle_mode << 62
}

/// `st_descriptor<ST, MN_major>`: a swizzled tile's WGMMA descriptor. K-major (`MN_MAJOR` false)
/// is an `M × K` A or `N × K` B; MN-major a `K × M` or `K × N`. It takes only swizzled tiles (TK's
/// "Non-swizzled descriptor is not supported yet"), so the type has no `SWIZZLE` parameter.
#[derive(Clone, Copy)]
pub struct StDescriptor<T: Dtype, const R: u32, const C: u32, const SB: u32, const MN_MAJOR: bool> {
    pub base_desc: u64,
    _t: PhantomData<T>,
}

impl<T: Dtype, const R: u32, const C: u32, const SB: u32, const MN_MAJOR: bool>
    StDescriptor<T, R, C, SB, MN_MAJOR>
{
    const SWIZZLE_BYTES: u32 = St::<T, R, C, true, SB>::SWIZZLE_BYTES;
    /// `ST::rows / TILE_ROW_DIM<T>`.
    const ROW_TILES: u32 = St::<T, R, C, true, SB>::ROWS / tile_row_dim::<T>();

    /// `st_descriptor(const ST &tile)`.
    #[inline(always)]
    pub fn new(tile: St<T, R, C, true, SB>) -> Self {
        let base_desc = if MN_MAJOR {
            match Self::SWIZZLE_BYTES {
                128 => matrix_descriptor_raw(tile.base, 2048 * Self::ROW_TILES, 1024, 1),
                64 => matrix_descriptor_raw(tile.base, 1024 * Self::ROW_TILES, 512, 2),
                _ => matrix_descriptor_raw(tile.base, 512 * Self::ROW_TILES, 256, 3),
            }
        } else {
            match Self::SWIZZLE_BYTES {
                128 => matrix_descriptor_raw(tile.base, 16, 1024, 1),
                64 => matrix_descriptor_raw(tile.base, 16, 512, 2),
                _ => matrix_descriptor_raw(tile.base, 16, 256, 3),
            }
        };
        Self {
            base_desc,
            _t: PhantomData,
        }
    }

    /// `chunk_descriptor<32>(chunk_idx)`: K chunk `chunk_idx` of 32 bytes (sm_90 takes only
    /// 32-byte chunks).
    #[inline(always)]
    pub fn chunk_descriptor(self, chunk_idx: u32) -> u64 {
        const CHUNK_BYTES: u32 = 32;
        let atom_stride = Self::ROW_TILES * Self::SWIZZLE_BYTES * 16;
        if MN_MAJOR {
            self.base_desc + encode(u64::from(chunk_idx * Self::SWIZZLE_BYTES * 16))
        } else {
            let chunks_per_atom = if CHUNK_BYTES <= Self::SWIZZLE_BYTES {
                Self::SWIZZLE_BYTES / CHUNK_BYTES
            } else {
                1
            };
            self.base_desc
                + encode(u64::from(
                    (chunk_idx % chunks_per_atom) * CHUNK_BYTES
                        + (chunk_idx / chunks_per_atom) * atom_stride,
                ))
        }
    }

    /// Not TK's: the granularity, in N (or M) elements, a band of the tile starts at. K-major, a
    /// core matrix's 8 rows (the swizzle repeats every 8 rows too); MN-major, one swizzle atom's
    /// columns (`swizzle_bytes / sizeof(T)`), the leading-dimension stride's unit.
    pub const BAND: u32 = if MN_MAJOR {
        Self::SWIZZLE_BYTES / T::BYTES
    } else {
        8
    };

    /// Not TK's: K chunk `chunk_idx` of the tile's N (or M) elements from `n` on, the operand of an
    /// N-split WGMMA ([`crate::mma`], [`crate::mma_bf16`]). K-major, element row `n` is at
    /// `n · swizzle_bytes` within its atom; MN-major, column `n` starts atom `n / BAND`, whose
    /// columns are `rows · swizzle_bytes` apart (the descriptor's leading-dimension offset,
    /// `st::idx`'s outer stride).
    /// `n` is a multiple of [`Self::BAND`] (the caller asserts it), so the band keeps the tile's
    /// swizzle phase and descriptor fields.
    #[inline(always)]
    pub fn band_chunk_descriptor(self, chunk_idx: u32, n: u32) -> u64 {
        let offset = if MN_MAJOR {
            (n / Self::BAND) * St::<T, R, C, true, SB>::ROWS * Self::SWIZZLE_BYTES
        } else {
            n * Self::SWIZZLE_BYTES
        };
        self.chunk_descriptor(chunk_idx) + encode(u64::from(offset))
    }
}

/// `ducks::st::all`: a shared tile or a subtile view of one, as the group memory operations read
/// it. `DATA` is `&data[0]`'s shared offset; `idx` is the tile's `idx(shared_addr, {r, c})`; a
/// view adds its block offset, which `offsets` gives for the paths that address the parent
/// directly (`row_offset`, `col_offset`; 0 for a tile).
pub trait StView: Copy {
    type T: Dtype;
    const ROWS: u32;
    const COLS: u32;
    const UNDERLYING_ROWS: u32;
    const UNDERLYING_COLS: u32;
    const SWIZZLE_BYTES: u32;
    fn data(self) -> u32;
    fn idx(self, r: u32, c: u32) -> u32;
    fn offsets(self) -> (u32, u32);
}

impl<T: Dtype, const R: u32, const C: u32, const SWIZZLE: bool, const SB: u32> StView
    for St<T, R, C, SWIZZLE, SB>
{
    type T = T;
    const ROWS: u32 = St::<T, R, C, SWIZZLE, SB>::ROWS;
    const COLS: u32 = St::<T, R, C, SWIZZLE, SB>::COLS;
    const UNDERLYING_ROWS: u32 = St::<T, R, C, SWIZZLE, SB>::ROWS;
    const UNDERLYING_COLS: u32 = St::<T, R, C, SWIZZLE, SB>::COLS;
    const SWIZZLE_BYTES: u32 = St::<T, R, C, SWIZZLE, SB>::SWIZZLE_BYTES;
    #[inline(always)]
    fn data(self) -> u32 {
        self.base
    }
    #[inline(always)]
    fn idx(self, r: u32, c: u32) -> u32 {
        St::idx(self, r, c)
    }
    #[inline(always)]
    fn offsets(self) -> (u32, u32) {
        (0, 0)
    }
}

impl<T: Dtype, const R: u32, const C: u32, const SR: u32, const SC: u32> StView
    for StSubtile<T, R, C, SR, SC>
{
    type T = T;
    const ROWS: u32 = StSubtile::<T, R, C, SR, SC>::ROWS;
    const COLS: u32 = StSubtile::<T, R, C, SR, SC>::COLS;
    const UNDERLYING_ROWS: u32 = St::<T, R, C>::ROWS;
    const UNDERLYING_COLS: u32 = St::<T, R, C>::COLS;
    const SWIZZLE_BYTES: u32 = St::<T, R, C>::SWIZZLE_BYTES;
    #[inline(always)]
    fn data(self) -> u32 {
        self.data
    }
    #[inline(always)]
    fn idx(self, r: u32, c: u32) -> u32 {
        StSubtile::idx(self, r, c)
    }
    #[inline(always)]
    fn offsets(self) -> (u32, u32) {
        (self.row_offset, self.col_offset)
    }
}
