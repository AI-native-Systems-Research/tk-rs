//! A group's register-tile moves: shared ↔ register (TK/ops/group/memory/tile/shared_to_register.cuh)
//! and global ↔ register (TK/ops/group/memory/tile/global_to_register.cuh), row layout, over the
//! shared and global accesses of TK/ops/thread/util/util.cuh's `move<T>`.
//!
//! `Warp::load(&mut rt, st)` is TK's `warp::load(rt, st)`; `Warpgroup::load` splits a 4·`rows`
//! shared tile into the four warps' row blocks (`local_warpid`). A shared tile's element size picks
//! the path, as TK's `if constexpr` on `sizeof(ST::dtype)` does: `ldmatrix`/`stmatrix` for 2- and
//! 1-byte elements, eight swizzled `ld/st.shared.f32` for 4-byte ones (which apply the swizzle
//! arithmetic even to an unswizzled tile, as TK's do).

use cuda_device::{ptx_asm, thread};

use crate::convert::Convertor;
use crate::dtype::{Bf16, Bf16x2, F32x2, Fp8e4m3, Fp8e4m3x4};
use crate::gl::{Coord, Gl, dim};
use crate::group::{Group, laneid};
use crate::rt::{GroupRt, Rt, RtDtype};
use crate::st::StView;
use crate::sync::WARP;
use crate::unroll;

/// `move<bf16_2>::ldsm4` and `move<fp8e4m3_4>::ldsm4` (the same instruction).
#[inline(always)]
unsafe fn ldsm4(src: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") src,
        )
    };
    [a, b, c, d]
}

/// `move<bf16_2>::stsm4` and `move<fp8e4m3_4>::stsm4`.
#[inline(always)]
unsafe fn stsm4(dst: u32, s: [u32; 4]) {
    unsafe {
        ptx_asm!(
            "stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%4], {%0, %1, %2, %3};\n",
            in("r") s[0], in("r") s[1], in("r") s[2], in("r") s[3], in("r") dst,
        )
    };
}

/// `move<float>::lds`.
#[inline(always)]
unsafe fn lds_f32(src: u32) -> f32 {
    let r: f32;
    unsafe { ptx_asm!("ld.shared.f32 %0, [%1];\n", out("=f") r, in("r") src) };
    r
}

/// `move<float>::sts`.
#[inline(always)]
unsafe fn sts_f32(dst: u32, v: f32) {
    unsafe { ptx_asm!("st.shared.f32 [%1], %0;\n", in("f") v, in("r") dst) };
}

/// A shared tile's element: the path one base tile's four packed values take between its
/// shared tile and a lane's registers. `row` and `col` are the base tile's origin in the tile
/// (`(local_warpid·height + i)·tile_size_row` and `j·tile_size_col`, the register tile's); each
/// path adds the lane's part.
pub trait StMove: RtDtype {
    unsafe fn load_base<S: StView<T = Self>>(src: S, row: u32, col: u32) -> [Self::Packed; 4];
    unsafe fn store_base<S: StView<T = Self>>(dst: S, row: u32, col: u32, tmp: [Self::Packed; 4]);
}

/// The 16-bit path: one `ldmatrix.x4` / `stmatrix.x4` at `(row + lane % 16, col + (lane / 16)·8)`.
impl StMove for Bf16 {
    #[inline(always)]
    unsafe fn load_base<S: StView<T = Self>>(src: S, row: u32, col: u32) -> [Bf16x2; 4] {
        let warp_laneid = laneid();
        let row = row + (warp_laneid % 16);
        let col = col + (warp_laneid / 16) * 8;
        let t = unsafe { ldsm4(src.idx(row, col)) };
        [Bf16x2(t[0]), Bf16x2(t[1]), Bf16x2(t[2]), Bf16x2(t[3])]
    }
    #[inline(always)]
    unsafe fn store_base<S: StView<T = Self>>(dst: S, row: u32, col: u32, tmp: [Bf16x2; 4]) {
        let warp_laneid = laneid();
        let row = row + (warp_laneid % 16);
        let col = col + (warp_laneid / 16) * 8;
        unsafe { stsm4(dst.idx(row, col), [tmp[0].0, tmp[1].0, tmp[2].0, tmp[3].0]) };
    }
}

/// The 8-bit path: the same instructions at `(row + lane % 16, col + (lane / 16)·16)`.
impl StMove for Fp8e4m3 {
    #[inline(always)]
    unsafe fn load_base<S: StView<T = Self>>(src: S, row: u32, col: u32) -> [Fp8e4m3x4; 4] {
        let warp_laneid = laneid();
        let warp_group_16 = warp_laneid / 16;
        let lane_in_16 = warp_laneid % 16;
        let row = row + (lane_in_16 % 16);
        let col = col + warp_group_16 * 16;
        let t = unsafe { ldsm4(src.idx(row, col)) };
        [
            Fp8e4m3x4(t[0]),
            Fp8e4m3x4(t[1]),
            Fp8e4m3x4(t[2]),
            Fp8e4m3x4(t[3]),
        ]
    }
    #[inline(always)]
    unsafe fn store_base<S: StView<T = Self>>(dst: S, row: u32, col: u32, tmp: [Fp8e4m3x4; 4]) {
        let warp_laneid = laneid();
        let warp_group_16 = warp_laneid / 16;
        let lane_in_16 = warp_laneid % 16;
        let row = row + (lane_in_16 % 16);
        let col = col + warp_group_16 * 16;
        unsafe { stsm4(dst.idx(row, col), [tmp[0].0, tmp[1].0, tmp[2].0, tmp[3].0]) };
    }
}

/// The 32-bit path's two row addresses and their XOR masks: `(row, col)` and `(row + 8, col)` in
/// the underlying tile, swizzled, with lanes `q = 2, 3` (`blit`) trading the pair's halves.
#[inline(always)]
fn addrs_f32<S: StView<T = f32>>(s: S, row: u32, col: u32) -> (u32, u32, u32, u32, bool) {
    let warp_laneid = laneid();
    let (ro, co) = s.offsets();
    let row = row + (warp_laneid / 4) + ro;
    let col = col + 2 * (warp_laneid % 4) + co;
    let blit = 4 * ((warp_laneid % 4) / 2);
    let swizzle_repeat = S::SWIZZLE_BYTES * 8;
    let subtile_cols = S::SWIZZLE_BYTES / 4;
    let outer_idx = col / subtile_cols;
    let shared_addr = s.data();
    let addr_1 = shared_addr
        + 4 * (outer_idx * S::UNDERLYING_ROWS * subtile_cols
            + row * subtile_cols
            + col % subtile_cols);
    let addr_2 = shared_addr
        + 4 * (outer_idx * S::UNDERLYING_ROWS * subtile_cols
            + (row + 8) * subtile_cols
            + col % subtile_cols);
    let swizzle_1 = blit ^ (((addr_1 % swizzle_repeat) >> 7) << 4);
    let swizzle_2 = blit ^ (((addr_2 % swizzle_repeat) >> 7) << 4);
    (addr_1, addr_2, swizzle_1, swizzle_2, blit != 0)
}

/// `T2{t.y, t.x}`.
#[inline(always)]
fn swap(t: F32x2) -> F32x2 {
    F32x2([t.0[1], t.0[0]])
}

/// The 32-bit path: eight `ld/st.shared.f32`. TK trades the halves of a `blit` lane's pairs in
/// the register tile's type, after the load's conversion and before the store's; this path does it
/// in `float2`, the other side of an element-wise conversion, which gives the same registers.
impl StMove for f32 {
    #[inline(always)]
    unsafe fn load_base<S: StView<T = Self>>(src: S, row: u32, col: u32) -> [F32x2; 4] {
        let (addr_1, addr_2, swizzle_1, swizzle_2, blit) = addrs_f32(src, row, col);
        let mut tmp = [F32x2([0.0; 2]); 4];
        unsafe {
            tmp[0].0[0] = lds_f32(addr_1 ^ swizzle_1);
            tmp[0].0[1] = lds_f32((addr_1 + 4) ^ swizzle_1);
            tmp[2].0[0] = lds_f32((addr_1 + 32) ^ swizzle_1);
            tmp[2].0[1] = lds_f32((addr_1 + 36) ^ swizzle_1);
            tmp[1].0[0] = lds_f32(addr_2 ^ swizzle_2);
            tmp[1].0[1] = lds_f32((addr_2 + 4) ^ swizzle_2);
            tmp[3].0[0] = lds_f32((addr_2 + 32) ^ swizzle_2);
            tmp[3].0[1] = lds_f32((addr_2 + 36) ^ swizzle_2);
        }
        if blit {
            tmp = [swap(tmp[0]), swap(tmp[1]), swap(tmp[2]), swap(tmp[3])];
        }
        tmp
    }
    #[inline(always)]
    unsafe fn store_base<S: StView<T = Self>>(dst: S, row: u32, col: u32, tmp: [F32x2; 4]) {
        let (addr_1, addr_2, swizzle_1, swizzle_2, blit) = addrs_f32(dst, row, col);
        let tmp = if blit {
            [swap(tmp[0]), swap(tmp[1]), swap(tmp[2]), swap(tmp[3])]
        } else {
            tmp
        };
        unsafe {
            sts_f32(addr_1 ^ swizzle_1, tmp[0].0[0]);
            sts_f32((addr_1 + 4) ^ swizzle_1, tmp[0].0[1]);
            sts_f32((addr_1 + 32) ^ swizzle_1, tmp[2].0[0]);
            sts_f32((addr_1 + 36) ^ swizzle_1, tmp[2].0[1]);
            sts_f32(addr_2 ^ swizzle_2, tmp[1].0[0]);
            sts_f32((addr_2 + 4) ^ swizzle_2, tmp[1].0[1]);
            sts_f32((addr_2 + 32) ^ swizzle_2, tmp[3].0[0]);
            sts_f32((addr_2 + 36) ^ swizzle_2, tmp[3].0[1]);
        }
    }
}

/// `load(RT &dst, const ST &src)`'s and `store`'s `static_assert`s: the shared tile is the group's
/// register tiles stacked, as wide as one.
const fn check_st<const GROUP_WARPS: u32, S: StView, T: RtDtype, const H: usize, const W: usize>() {
    assert!(
        S::ROWS / Rt::<T, H, W>::ROWS == GROUP_WARPS,
        "Group load / store requires tile height to be a multiple of the RT height."
    );
    assert!(
        S::ROWS % Rt::<T, H, W>::ROWS == 0,
        "Group load / store requires tile height to be a multiple of the RT height."
    );
    assert!(
        S::COLS == Rt::<T, H, W>::COLS,
        "Group load / store requires tile widths to match."
    );
}

/// [`Group::load`]'s body .
#[inline(always)]
unsafe fn load_st<const GROUP_WARPS: u32, T: RtDtype, S: StView, const H: usize, const W: usize>(
    dst: &mut Rt<T, H, W>,
    src: S,
) where
    S::T: StMove,
    T::Packed: Convertor<<S::T as RtDtype>::Packed>,
{
    const { check_st::<GROUP_WARPS, S, T, H, W>() };
    let local_warpid = Group::<GROUP_WARPS>::local_warpid();
    unroll!(H, |i| {
        unroll!(W, |j| {
            let row = (local_warpid * H as u32 + i as u32) * Rt::<T, H, W>::TILE_SIZE_ROW;
            let col = j as u32 * Rt::<T, H, W>::TILE_SIZE_COL;
            let tmp = unsafe { S::T::load_base(src, row, col) };
            let d = &mut dst.tiles[i][j].data;
            d[0] = Convertor::convert(tmp[0]);
            d[1] = Convertor::convert(tmp[1]);
            d[2] = Convertor::convert(tmp[2]);
            d[3] = Convertor::convert(tmp[3]);
        });
    });
}

/// [`Group::store`]'s body.
#[inline(always)]
unsafe fn store_st<const GROUP_WARPS: u32, T: RtDtype, S: StView, const H: usize, const W: usize>(
    dst: S,
    src: &Rt<T, H, W>,
) where
    S::T: StMove,
    <S::T as RtDtype>::Packed: Convertor<T::Packed>,
{
    const { check_st::<GROUP_WARPS, S, T, H, W>() };
    let local_warpid = Group::<GROUP_WARPS>::local_warpid();
    unroll!(H, |i| {
        unroll!(W, |j| {
            let row = (local_warpid * H as u32 + i as u32) * Rt::<T, H, W>::TILE_SIZE_ROW;
            let col = j as u32 * Rt::<T, H, W>::TILE_SIZE_COL;
            let d = &src.tiles[i][j].data;
            let tmp = [
                Convertor::convert(d[0]),
                Convertor::convert(d[1]),
                Convertor::convert(d[2]),
                Convertor::convert(d[3]),
            ];
            unsafe { S::T::store_base(dst, row, col, tmp) };
        });
    });
}

/// [`Group::load_gl`]'s body.
#[inline(always)]
unsafe fn load_gl<
    const GROUP_WARPS: u32,
    T: RtDtype,
    U: RtDtype,
    const H: usize,
    const W: usize,
    const B: i32,
    const D: i32,
    const R: i32,
    const C: i32,
>(
    dst: &mut Rt<T, H, W>,
    src: Gl<U, B, D, R, C>,
    idx: Coord<GroupRt<T, H, W, GROUP_WARPS>>,
) where
    T::Packed: Convertor<U::Packed>,
{
    let src_ptr = src.ptr(idx.unit_coord::<{ dim::ROW }, 3>()) as *const U;
    let row_stride = src.stride::<{ dim::ROW }>() as usize;
    let pack_size = U::PACK;
    let half_col = Rt::<T, H, W>::TILE_SIZE_COL / 2;
    let warp_laneid = thread::threadIdx_x() % WARP;
    let row_offset = Rt::<T, H, W>::ROWS * Group::<GROUP_WARPS>::local_warpid();
    let at = |row: u32, col: u32| -> U::Packed {
        let p = src_ptr.wrapping_add(row as usize * row_stride + col as usize);
        unsafe { *(p as *const U::Packed) }
    };
    unroll!(H, |i| {
        let row = row_offset + i as u32 * Rt::<T, H, W>::TILE_SIZE_ROW + warp_laneid / 4;
        unroll!(W, |j| {
            let col = j as u32 * Rt::<T, H, W>::TILE_SIZE_COL + pack_size * (warp_laneid % 4);
            dst.tiles[i][j].data[0] = Convertor::convert(at(row, col));
            dst.tiles[i][j].data[2] = Convertor::convert(at(row, col + half_col));
        });
        unroll!(W, |j| {
            let col = j as u32 * Rt::<T, H, W>::TILE_SIZE_COL + pack_size * (warp_laneid % 4);
            dst.tiles[i][j].data[1] = Convertor::convert(at(row + 8, col));
            dst.tiles[i][j].data[3] = Convertor::convert(at(row + 8, col + half_col));
        });
    });
}

/// [`Group::store_gl`]'s body.
#[inline(always)]
unsafe fn store_gl<
    const GROUP_WARPS: u32,
    T: RtDtype,
    U: RtDtype,
    const H: usize,
    const W: usize,
    const B: i32,
    const D: i32,
    const R: i32,
    const C: i32,
>(
    dst: Gl<U, B, D, R, C>,
    src: &Rt<T, H, W>,
    idx: Coord<GroupRt<T, H, W, GROUP_WARPS>>,
) where
    U::Packed: Convertor<T::Packed>,
{
    let dst_ptr = dst.ptr(idx.unit_coord::<{ dim::ROW }, 3>());
    let row_stride = dst.stride::<{ dim::ROW }>() as usize;
    let pack_size = U::PACK;
    let half_col = Rt::<T, H, W>::TILE_SIZE_COL / 2;
    let warp_laneid = thread::threadIdx_x() % WARP;
    let row_offset = Rt::<T, H, W>::ROWS * Group::<GROUP_WARPS>::local_warpid();
    let put = |row: u32, col: u32, v: U::Packed| {
        let p = dst_ptr.wrapping_add(row as usize * row_stride + col as usize);
        unsafe { *(p as *mut U::Packed) = v };
    };
    unroll!(H, |i| {
        let row = row_offset + i as u32 * Rt::<T, H, W>::TILE_SIZE_ROW + warp_laneid / 4;
        unroll!(W, |j| {
            let col = j as u32 * Rt::<T, H, W>::TILE_SIZE_COL + pack_size * (warp_laneid % 4);
            let d = &src.tiles[i][j].data;
            put(row, col, Convertor::convert(d[0]));
            put(row, col + half_col, Convertor::convert(d[2]));
        });
        unroll!(W, |j| {
            let col = j as u32 * Rt::<T, H, W>::TILE_SIZE_COL + pack_size * (warp_laneid % 4);
            let d = &src.tiles[i][j].data;
            put(row + 8, col, Convertor::convert(d[1]));
            put(row + 8, col + half_col, Convertor::convert(d[3]));
        });
    });
}

impl<const GROUP_WARPS: u32> Group<GROUP_WARPS> {
    /// `load(RT &dst, const ST &src)`: this warp's row block of `src` into `dst`.
    #[inline(always)]
    pub unsafe fn load<T: RtDtype, S: StView, const H: usize, const W: usize>(
        dst: &mut Rt<T, H, W>,
        src: S,
    ) where
        S::T: StMove,
        T::Packed: Convertor<<S::T as RtDtype>::Packed>,
    {
        unsafe { load_st::<GROUP_WARPS, T, S, H, W>(dst, src) }
    }

    /// `store(ST &dst, const RT &src)`: `src` into this warp's row block of `dst`.
    #[inline(always)]
    pub unsafe fn store<T: RtDtype, S: StView, const H: usize, const W: usize>(
        dst: S,
        src: &Rt<T, H, W>,
    ) where
        S::T: StMove,
        <S::T as RtDtype>::Packed: Convertor<T::Packed>,
    {
        unsafe { store_st::<GROUP_WARPS, T, S, H, W>(dst, src) }
    }

    /// `load(RT &dst, const GL &src, const COORD &idx)` (row axis 2, the form every live kernel
    /// uses): the group's tile at `idx`, this warp's row block, straight from global memory.
    #[inline(always)]
    pub unsafe fn load_gl<
        T: RtDtype,
        U: RtDtype,
        const H: usize,
        const W: usize,
        const B: i32,
        const D: i32,
        const R: i32,
        const C: i32,
    >(
        dst: &mut Rt<T, H, W>,
        src: Gl<U, B, D, R, C>,
        idx: Coord<GroupRt<T, H, W, GROUP_WARPS>>,
    ) where
        T::Packed: Convertor<U::Packed>,
    {
        unsafe { load_gl::<GROUP_WARPS, T, U, H, W, B, D, R, C>(dst, src, idx) }
    }

    /// `store(const GL &dst, const RT &src, const COORD &idx)` (row axis 2).
    #[inline(always)]
    pub unsafe fn store_gl<
        T: RtDtype,
        U: RtDtype,
        const H: usize,
        const W: usize,
        const B: i32,
        const D: i32,
        const R: i32,
        const C: i32,
    >(
        dst: Gl<U, B, D, R, C>,
        src: &Rt<T, H, W>,
        idx: Coord<GroupRt<T, H, W, GROUP_WARPS>>,
    ) where
        U::Packed: Convertor<T::Packed>,
    {
        unsafe { store_gl::<GROUP_WARPS, T, U, H, W, B, D, R, C>(dst, src, idx) }
    }
}
