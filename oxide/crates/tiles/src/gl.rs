//! `gl<T, b, d, r, c>`: a 4-D global layout (TK/types/global/gl.cuh), and `coord<BASE>`
//! (TK/types/global/util.cuh).
//!
//! Each dimension is a const generic: `> 0` is fixed at compile time, `-1` is read at run time
//! (`make_dim_t`). The TMA descriptors a `gl` carries (its `TMA_Types...`) are #29's
//! ([`crate::tma`]); this is the pointer, the shape and the indexing.

use core::marker::PhantomData;

use crate::dtype::Dtype;
use crate::st::St;
use crate::sv::Sv;

/// `dim`: the axes of a `gl` and a `coord`.
pub mod dim {
    pub const BATCH: i32 = 0;
    pub const DEPTH: i32 = 1;
    pub const ROW: i32 = 2;
    pub const COL: i32 = 3;
}

/// What a `coord` counts in (`coord<BASE>`): elements (`ducks::default_type`), tiles or vectors.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Unit,
    Tile,
    Vec,
}

/// A `coord`'s `BASE`: its kind, and the extent one step covers.
pub trait CoordBase: Copy {
    const KIND: Kind;
    const ROWS: u32 = 0;
    const COLS: u32 = 0;
    const LENGTH: u32 = 0;
}

/// `ducks::default_type`: a coordinate in elements.
#[derive(Clone, Copy)]
pub struct Unit;

impl CoordBase for Unit {
    const KIND: Kind = Kind::Unit;
}
impl<T: Dtype, const R: u32, const C: u32, const SWIZZLE: bool, const SB: u32> CoordBase
    for St<T, R, C, SWIZZLE, SB>
{
    const KIND: Kind = Kind::Tile;
    const ROWS: u32 = St::<T, R, C, SWIZZLE, SB>::ROWS;
    const COLS: u32 = St::<T, R, C, SWIZZLE, SB>::COLS;
}
impl<T: Dtype, const L: u32> CoordBase for Sv<T, L> {
    const KIND: Kind = Kind::Vec;
    const LENGTH: u32 = Sv::<T, L>::LENGTH;
}

/// `coord<BASE>`: a named `int4` of tensor coordinates, in units of `BASE`.
#[derive(Clone, Copy)]
pub struct Coord<B: CoordBase = Unit> {
    pub b: i32,
    pub d: i32,
    pub r: i32,
    pub c: i32,
    _b: PhantomData<B>,
}

impl<B: CoordBase> Coord<B> {
    /// `coord(b, d, r, c)`.
    #[inline(always)]
    pub fn new(b: i32, d: i32, r: i32, c: i32) -> Self {
        Self {
            b,
            d,
            r,
            c,
            _b: PhantomData,
        }
    }
    /// `coord(d, r, c)`.
    #[inline(always)]
    pub fn drc(d: i32, r: i32, c: i32) -> Self {
        Self::new(0, d, r, c)
    }
    /// `coord(r, c)`.
    #[inline(always)]
    pub fn rc(r: i32, c: i32) -> Self {
        Self::new(0, 0, r, c)
    }
    /// `coord(c)`.
    #[inline(always)]
    pub fn col(c: i32) -> Self {
        Self::new(0, 0, 0, c)
    }

    /// `coord(const coord<U> &other)`: the same numbers, counted in another base.
    #[inline(always)]
    pub fn cast<U: CoordBase>(self) -> Coord<U> {
        Coord::new(self.b, self.d, self.r, self.c)
    }

    /// `unit_coord<ROW_AXIS, COL_AXIS>()`: the coordinate in elements. A tile's rows step on
    /// `ROW_AXIS` and its columns on `COL_AXIS` (3); a vector's `ROW_AXIS` is -1.
    #[inline(always)]
    pub fn unit_coord<const ROW_AXIS: i32, const COL_AXIS: i32>(self) -> Coord<Unit> {
        // The asserts of the kind's own branch (a const block runs for every instantiation).
        const {
            match B::KIND {
                Kind::Tile => {
                    assert!(
                        ROW_AXIS != COL_AXIS,
                        "row and column axes must be different"
                    );
                    assert!(
                        ROW_AXIS >= 0 && ROW_AXIS <= 3,
                        "row axis must be between 0 and 3"
                    );
                    assert!(
                        COL_AXIS >= 0 && COL_AXIS <= 3,
                        "column axis must be between 0 and 3"
                    );
                    assert!(COL_AXIS == 3, "for now, column axis must be 3");
                }
                Kind::Vec => {
                    assert!(
                        ROW_AXIS == -1,
                        "row axis must be be -1 for a vector coordinate to be converted to a unit coordinate"
                    );
                    assert!(
                        COL_AXIS >= 0 && COL_AXIS <= 3,
                        "column axis must be between 0 and 3"
                    );
                    assert!(COL_AXIS == 3, "for now, column axis must be 3");
                }
                Kind::Unit => {}
            }
        }
        match B::KIND {
            Kind::Tile => {
                let rows = B::ROWS as i32;
                Coord::new(
                    if ROW_AXIS == 0 { self.b * rows } else { self.b },
                    if ROW_AXIS == 1 { self.d * rows } else { self.d },
                    if ROW_AXIS == 2 { self.r * rows } else { self.r },
                    self.c * B::COLS as i32,
                )
            }
            Kind::Vec => Coord::new(self.b, self.d, self.r, self.c * B::LENGTH as i32),
            Kind::Unit => self.cast(),
        }
    }

    /// `dim<AXIS>()`.
    #[inline(always)]
    pub fn dim<const AXIS: i32>(self) -> i32 {
        const { assert!(AXIS >= 0 && AXIS <= 3, "axis must be between 0 and 3") };
        match AXIS {
            0 => self.b,
            1 => self.d,
            2 => self.r,
            _ => self.c,
        }
    }
}

/// `gl<T, B, D, R, C>`: a pointer and four dimensions, each fixed (`> 0`) or run-time (`-1`).
#[derive(Clone, Copy)]
pub struct Gl<T: Dtype, const B: i32, const D: i32, const R: i32, const C: i32> {
    pub raw_ptr: *mut T,
    batch_internal: u32,
    depth_internal: u32,
    rows_internal: u32,
    cols_internal: u32,
}

/// `gl3<T, D, R, C>`, `gl2<T, R, C>`, `gl1<T, C>`.
pub type Gl3<T, const D: i32, const R: i32, const C: i32> = Gl<T, 1, D, R, C>;
pub type Gl2<T, const R: i32, const C: i32> = Gl<T, 1, 1, R, C>;
pub type Gl1<T, const C: i32> = Gl<T, 1, 1, 1, C>;

impl<T: Dtype, const B: i32, const D: i32, const R: i32, const C: i32> Gl<T, B, D, R, C> {
    /// `ducks::gl::cdim` or `rdim`: each dimension is positive or -1.
    const DIMS: bool = {
        assert!(B > 0 || B == -1, "Invalid compile-time dimension value");
        assert!(D > 0 || D == -1, "Invalid compile-time dimension value");
        assert!(R > 0 || R == -1, "Invalid compile-time dimension value");
        assert!(C > 0 || C == -1, "Invalid compile-time dimension value");
        true
    };

    /// `gl(data, batch, depth, rows, cols)`. A compile-time dimension's argument is unused (TK
    /// takes `nullptr` there).
    #[inline(always)]
    pub fn new(raw_ptr: *mut T, batch: u32, depth: u32, rows: u32, cols: u32) -> Self {
        let _ = Self::DIMS;
        Self {
            raw_ptr,
            batch_internal: batch,
            depth_internal: depth,
            rows_internal: rows,
            cols_internal: cols,
        }
    }

    #[inline(always)]
    pub fn batch(self) -> u32 {
        if B > 0 { B as u32 } else { self.batch_internal }
    }
    #[inline(always)]
    pub fn depth(self) -> u32 {
        if D > 0 { D as u32 } else { self.depth_internal }
    }
    #[inline(always)]
    pub fn rows(self) -> u32 {
        if R > 0 { R as u32 } else { self.rows_internal }
    }
    #[inline(always)]
    pub fn cols(self) -> u32 {
        if C > 0 { C as u32 } else { self.cols_internal }
    }

    /// `numel()`.
    #[inline(always)]
    pub fn numel(self) -> u64 {
        u64::from(self.batch())
            * u64::from(self.depth())
            * u64::from(self.rows())
            * u64::from(self.cols())
    }

    /// `&operator[](coord<>)`: element `(b, d, r, c)`'s address.
    #[inline(always)]
    pub fn ptr(self, idx: Coord<Unit>) -> *mut T {
        let i = ((idx.b as u64 * u64::from(self.depth()) + idx.d as u64) * u64::from(self.rows())
            + idx.r as u64)
            * u64::from(self.cols())
            + idx.c as u64;
        self.raw_ptr.wrapping_add(i as usize)
    }

    /// `shape<AXIS>()`.
    #[inline(always)]
    pub fn shape<const AXIS: i32>(self) -> u64 {
        const { assert!(AXIS >= 0 && AXIS <= 3, "Axis must be 0, 1, 2, or 3.") };
        u64::from(match AXIS {
            0 => self.batch(),
            1 => self.depth(),
            2 => self.rows(),
            _ => self.cols(),
        })
    }

    /// `stride<AXIS>()`, in elements.
    #[inline(always)]
    pub fn stride<const AXIS: i32>(self) -> u64 {
        const { assert!(AXIS >= 0 && AXIS <= 3, "Axis must be 0, 1, 2, or 3.") };
        match AXIS {
            0 => u64::from(self.depth()) * u64::from(self.rows()) * u64::from(self.cols()),
            1 => u64::from(self.rows()) * u64::from(self.cols()),
            2 => u64::from(self.cols()),
            _ => 1,
        }
    }
}
