//! TK's TMA (#29): the tensor map a `gl` carries for a shared type (TK/types/global/tma.cuh,
//! TK/types/global/gl.cuh's `descriptor_dict`), tile and vector loads and stores through it
//! (TK/ops/thread/memory/tile/tma.cuh, TK/ops/group/memory/{tile,vec}/tma.cuh), the
//! descriptor-free bulk copies, the transaction count and the store waits
//! (TK/ops/thread/util/tma.cuh, TK/ops/group/util/tma.cuh).
//!
//! The vertical slice: the `NORMAL` cache policy only (no live kernel names another), the thread
//! scope (`tma::`) and the warp scope (`warp::tma::`, [`warp`]); no prefetch, no reduce-stores,
//! no cluster forms (no live kernel names one; #38 ports the cluster rank and barrier).
//!
//! A map's box is one shared type `S` along one axis, both in its type: [`TensorMap<S, AXIS>`] is
//! TK's `get_tma<S, AXIS>()`, so a load through a map built for another tile, vector or axis does
//! not compile. A kernel takes it as a `#[grid_constant] &TensorMap<S, AXIS>` (TK passes the whole
//! `gl`, descriptors inside, as its `__grid_constant__` argument; the map's bytes are the same).

use core::ffi::c_void;
use core::marker::PhantomData;
use core::mem::MaybeUninit;

use cuda_core::sys::{
    CUresult, CUtensorMap, CUtensorMapFloatOOBfill_enum_CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    CUtensorMapInterleave_enum_CU_TENSOR_MAP_INTERLEAVE_NONE,
    CUtensorMapL2promotion_enum_CU_TENSOR_MAP_L2_PROMOTION_NONE, CUtensorMapSwizzle,
    CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_32B,
    CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_64B,
    CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_128B,
    CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_NONE, cuTensorMapEncodeTiled,
    cudaError_enum_CUDA_SUCCESS,
};
use cuda_device::ptx_asm;
use cuda_device::thread;
use cuda_device::tma::TmaDescriptor;

use crate::dtype::Dtype;
use crate::gl::{Coord, CoordBase, Gl};
use crate::st::{Shared, St};
use crate::sv::Sv;
use crate::sync::WARP;

/// `cuTensorMapEncodeTiled`'s geometry for one shared type along one axis: `create_tensor_map`'s
/// `tma_dim`, `gmem_shape`, `gmem_stride`, `smem_shape`, `smem_stride` and `tma_swizzle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub dim: u32,
    pub gmem_shape: [u64; 5],
    pub gmem_stride: [u64; 4],
    pub smem_shape: [u32; 5],
    pub smem_stride: [u32; 5],
    pub swizzle: CUtensorMapSwizzle,
}

/// A shared type a tensor map's box is one of (`ducks::st::all`, `ducks::sv::all`).
pub trait TmaBox: Shared + CoordBase {
    type T: Dtype;
    /// `size_info<S>::bytes`: the bytes one box moves, `tma::expect`'s count.
    const TX_BYTES: u32;
    /// `descriptor_copy_helper_v<S>`: the axis a `gl` maps it along when none is named.
    const DEFAULT_AXIS: i32;

    /// `create_tensor_map<S, AXIS>`'s geometry over a `[batch, depth, rows, cols]` view.
    fn geometry<const AXIS: i32>(batch: u64, depth: u64, rows: u64, cols: u64) -> Geometry;

    /// `warp::tma::load_async(dst, src, idx, bar)`.
    unsafe fn warp_load_async<const AXIS: i32>(self, map: u64, idx: Coord<Self>, bar: u32);

    /// `warp::tma::store_async(dst, src, idx)`.
    unsafe fn warp_store_async<const AXIS: i32>(self, map: u64, idx: Coord<Self>);
}

/// `kittens::tma::descriptor<S, AXIS>` as a `gl` holds it: one encoded `CUtensorMap` whose box is
/// one `S` along `AXIS`.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct TensorMap<S: TmaBox, const AXIS: i32> {
    desc: TmaDescriptor,
    _s: PhantomData<S>,
}

impl<S: TmaBox, const AXIS: i32> TensorMap<S, AXIS> {
    /// `create_tensor_map<S, AXIS>(&map, src.raw_ptr, batch, depth, rows, cols)` (host). The
    /// driver's refusal (a pointer not 16-byte aligned, a stride not a multiple of 16 bytes: the
    /// run-time facts TK's `assert`s name) is returned, never thrown.
    pub fn new<const B: i32, const D: i32, const R: i32, const C: i32>(
        src: Gl<S::T, B, D, R, C>,
    ) -> Result<Self, CUresult> {
        let g = S::geometry::<AXIS>(
            u64::from(src.batch()),
            u64::from(src.depth()),
            u64::from(src.rows()),
            u64::from(src.cols()),
        );
        let mut map = MaybeUninit::<CUtensorMap>::uninit();
        // SAFETY: every array outlives the call and holds `g.dim` entries (or `g.dim - 1` strides).
        let r = unsafe {
            cuTensorMapEncodeTiled(
                map.as_mut_ptr(),
                <S::T as Dtype>::TMA_FORMAT,
                g.dim,
                src.raw_ptr as *mut c_void,
                g.gmem_shape.as_ptr(),
                g.gmem_stride.as_ptr(),
                g.smem_shape.as_ptr(),
                g.smem_stride.as_ptr(),
                CUtensorMapInterleave_enum_CU_TENSOR_MAP_INTERLEAVE_NONE,
                g.swizzle,
                CUtensorMapL2promotion_enum_CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CUtensorMapFloatOOBfill_enum_CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
            )
        };
        if r != cudaError_enum_CUDA_SUCCESS {
            return Err(r);
        }
        // SAFETY: the driver wrote the map's 128 bytes; `TmaDescriptor` adopts them as words.
        let words = unsafe { map.as_ptr().cast::<[u64; 16]>().read() };
        Ok(Self {
            desc: unsafe { TmaDescriptor::from_raw_words(words) },
            _s: PhantomData,
        })
    }

    /// The map's 128 bytes, as the device reads them.
    pub fn bytes(&self) -> [u8; 128] {
        // SAFETY: `TmaDescriptor` is 128 bytes of plain words.
        unsafe { core::ptr::from_ref(&self.desc).cast::<[u8; 128]>().read() }
    }

    /// The map's generic address (`reinterpret_cast<uint64_t>(get_tma<S, AXIS>())`).
    #[inline(always)]
    fn addr(&self) -> u64 {
        core::ptr::from_ref(self) as u64
    }
}

/// `CU_TENSOR_MAP_SWIZZLE_*` for a swizzle span in bytes.
const fn swizzle_mode(bytes: u32) -> CUtensorMapSwizzle {
    match bytes {
        32 => CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_32B,
        64 => CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_64B,
        128 => CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_128B,
        _ => CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_NONE,
    }
}

impl<T: Dtype, const R: u32, const C: u32, const SW: bool, const SB: u32> St<T, R, C, SW, SB> {
    /// `create_tensor_map`'s static checks on the box (its `smem_shape` `assert`s, here at compile
    /// time): every box dimension at most 256 elements, the inner one whole 16-byte units, and a
    /// swizzled inner span within the swizzle.
    const BOX: bool = {
        let inner = if SW {
            Self::SWIZZLE_ELEMENTS
        } else {
            Self::COLS
        };
        assert!(
            inner <= 256 && Self::ROWS <= 256,
            "a TMA box dimension holds at most 256 elements"
        );
        assert!(
            !SW || Self::ATOMS <= 256,
            "a TMA box dimension holds at most 256 elements"
        );
        assert!(
            (inner * T::BYTES) % 16 == 0,
            "a TMA box's inner dimension is whole 16-byte units"
        );
        assert!(
            !SW || inner * T::BYTES <= Self::SWIZZLE_BYTES,
            "a swizzled box's inner span fits its swizzle"
        );
        true
    };

    /// `detail::tma_coords<ST, axis>`: a unit coordinate as the 5-D map's `{x, y, z, w}`.
    #[inline(always)]
    fn tma_coords<const AXIS: i32>(u: Coord) -> [i32; 4] {
        let swizzle_elements = Self::SWIZZLE_ELEMENTS as i32;
        match AXIS {
            2 => [u.r, u.c / swizzle_elements, u.d, u.b],
            1 => [u.d, u.c / swizzle_elements, u.r, u.b],
            _ => [u.b, u.c / swizzle_elements, u.r, u.d],
        }
    }

    /// `tma::load_async<AXIS, NORMAL>(dst, src, idx, bar)`: one thread issues it.
    #[inline(always)]
    unsafe fn load_one<const AXIS: i32>(self, map: u64, idx: Coord<Self>, bar: u32) {
        let u = idx.unit_coord::<AXIS, 3>();
        let dst = self.base;
        if SW {
            let [x, y, z, w] = Self::tma_coords::<AXIS>(u);
            unsafe {
                ptx_asm!(
                    "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6, %7}], [%2];",
                    in("r") dst, in("l") map, in("r") bar,
                    in("n") 0, in("r") x, in("r") y, in("r") z, in("r") w,
                    clobber("memory"),
                )
            };
        } else {
            unsafe {
                ptx_asm!(
                    "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2];",
                    in("r") dst, in("l") map, in("r") bar,
                    in("r") u.c, in("r") u.r, in("r") u.d, in("r") u.b,
                    clobber("memory"),
                )
            };
        }
    }

    /// `tma::store_async<AXIS, NORMAL>(dst, src, idx)`: one thread issues it, then commits it as
    /// its own bulk group.
    #[inline(always)]
    unsafe fn store_one<const AXIS: i32>(self, map: u64, idx: Coord<Self>) {
        let u = idx.unit_coord::<AXIS, 3>();
        let src = self.base;
        if SW {
            let [x, y, z, w] = Self::tma_coords::<AXIS>(u);
            unsafe {
                ptx_asm!("fence.proxy.async.shared::cta;\n", clobber("memory"));
                ptx_asm!(
                    "cp.async.bulk.tensor.5d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4, %5, %6}], [%1];",
                    in("l") map, in("r") src,
                    in("n") 0, in("r") x, in("r") y, in("r") z, in("r") w,
                    clobber("memory"),
                )
            };
        } else {
            unsafe {
                ptx_asm!("fence.proxy.async.shared::cta;\n", clobber("memory"));
                ptx_asm!(
                    "cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4, %5}], [%1];",
                    in("l") map, in("r") src,
                    in("r") u.c, in("r") u.r, in("r") u.d, in("r") u.b,
                    clobber("memory"),
                )
            };
        }
        store_commit_group();
    }
}

impl<T: Dtype, const R: u32, const C: u32, const SW: bool, const SB: u32> TmaBox
    for St<T, R, C, SW, SB>
{
    type T = T;
    const TX_BYTES: u32 = Self::NUM_ELEMENTS * T::BYTES;
    const DEFAULT_AXIS: i32 = 2;

    fn geometry<const AXIS: i32>(batch: u64, depth: u64, rows: u64, cols: u64) -> Geometry {
        const {
            assert!(
                AXIS == 0 || AXIS == 1 || AXIS == 2,
                "axis must be 0, 1, or 2"
            );
            assert!(
                SW || AXIS == 2,
                "For non-swizzled tiles, only axis 2 is supported."
            );
        };
        let _ = Self::BOX;
        let size = u64::from(T::BYTES);
        let mut gmem_shape = [0u64; 5];
        let mut gmem_stride = [0u64; 4];
        let mut smem_shape = [0u32; 5];
        let smem_stride = [1u32; 5];
        if SW {
            let swizzle_elements = u64::from(Self::SWIZZLE_ELEMENTS);
            gmem_shape[0] = swizzle_elements;
            gmem_shape[2] = (cols + swizzle_elements - 1) / swizzle_elements;
            gmem_stride[1] = u64::from(Self::SWIZZLE_BYTES);
            match AXIS {
                2 => {
                    gmem_shape[1] = rows;
                    gmem_shape[3] = depth;
                    gmem_shape[4] = batch;
                    gmem_stride[0] = cols * size;
                    gmem_stride[2] = rows * cols * size;
                    gmem_stride[3] = depth * rows * cols * size;
                }
                1 => {
                    gmem_shape[1] = depth;
                    gmem_shape[3] = rows;
                    gmem_shape[4] = batch;
                    gmem_stride[0] = rows * cols * size;
                    gmem_stride[2] = cols * size;
                    gmem_stride[3] = depth * rows * cols * size;
                }
                _ => {
                    gmem_shape[1] = batch;
                    gmem_shape[3] = rows;
                    gmem_shape[4] = depth;
                    gmem_stride[0] = depth * rows * cols * size;
                    gmem_stride[2] = cols * size;
                    gmem_stride[3] = rows * cols * size;
                }
            }
            smem_shape[0] = Self::SWIZZLE_ELEMENTS;
            smem_shape[1] = Self::ROWS;
            smem_shape[2] = Self::COLS / Self::SWIZZLE_ELEMENTS;
            smem_shape[3] = 1;
            smem_shape[4] = 1;
        } else {
            gmem_shape[0] = cols;
            gmem_shape[1] = rows;
            gmem_shape[2] = depth;
            gmem_shape[3] = batch;
            gmem_stride[0] = cols * size;
            gmem_stride[1] = rows * cols * size;
            gmem_stride[2] = depth * rows * cols * size;
            smem_shape[0] = Self::COLS;
            smem_shape[1] = Self::ROWS;
            smem_shape[2] = 1;
            smem_shape[3] = 1;
        }
        Geometry {
            dim: if SW { 5 } else { 4 },
            gmem_shape,
            gmem_stride,
            smem_shape,
            smem_stride,
            swizzle: if SW {
                swizzle_mode(Self::SWIZZLE_BYTES)
            } else {
                CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_NONE
            },
        }
    }

    #[inline(always)]
    unsafe fn warp_load_async<const AXIS: i32>(self, map: u64, idx: Coord<Self>, bar: u32) {
        if thread::threadIdx_x() % WARP == 0 {
            unsafe { self.load_one::<AXIS>(map, idx, bar) };
        }
    }

    #[inline(always)]
    unsafe fn warp_store_async<const AXIS: i32>(self, map: u64, idx: Coord<Self>) {
        if thread::threadIdx_x() % WARP == 0 {
            unsafe { self.store_one::<AXIS>(map, idx) };
        }
    }
}

impl<T: Dtype, const L: u32> TmaBox for Sv<T, L> {
    type T = T;
    const TX_BYTES: u32 = Self::LENGTH * T::BYTES;
    const DEFAULT_AXIS: i32 = -1;

    fn geometry<const AXIS: i32>(batch: u64, depth: u64, rows: u64, cols: u64) -> Geometry {
        const {
            assert!(
                AXIS == -1,
                "for vector TMA, row axis must be -1 as it's unused"
            );
            assert!(L <= 256 || (L * T::BYTES) % 128 == 0);
        };
        let size = u64::from(T::BYTES);
        Geometry {
            dim: 4,
            gmem_shape: [cols, rows, depth, batch, 0],
            gmem_stride: [
                cols * size,
                cols * rows * size,
                cols * rows * depth * size,
                0,
            ],
            smem_shape: [Self::TMA_DIM1, 1, 1, 1, 0],
            smem_stride: [1, 1, 1, 1, 1],
            swizzle: CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_NONE,
        }
    }

    /// Lane `i` loads pieces `i`, `i + 32`, … of `TMA_DIM2`, each `TMA_DIM1` elements.
    #[inline(always)]
    unsafe fn warp_load_async<const AXIS: i32>(self, map: u64, idx: Coord<Self>, bar: u32) {
        let u = idx.unit_coord::<-1, 3>();
        let dst = self.base;
        let mut i = thread::threadIdx_x() % WARP;
        while i < Self::TMA_DIM2 {
            let c = u.c + (i * Self::TMA_DIM1) as i32;
            let dst_i = dst + i * Self::TMA_DIM1 * T::BYTES;
            unsafe {
                ptx_asm!(
                    "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2];",
                    in("r") dst_i, in("l") map, in("r") bar,
                    in("r") c, in("r") u.r, in("r") u.d, in("r") u.b,
                    clobber("memory"),
                )
            };
            i += WARP;
        }
    }

    /// Lane `i` stores pieces `i`, `i + 32`, …; every lane then commits its group.
    #[inline(always)]
    unsafe fn warp_store_async<const AXIS: i32>(self, map: u64, idx: Coord<Self>) {
        let u = idx.unit_coord::<-1, 3>();
        let src = self.base;
        let mut i = thread::threadIdx_x() % WARP;
        while i < Self::TMA_DIM2 {
            let c = u.c + (i * Self::TMA_DIM1) as i32;
            let src_i = src + i * Self::TMA_DIM1 * T::BYTES;
            unsafe {
                ptx_asm!("fence.proxy.async.shared::cta;\n", clobber("memory"));
                ptx_asm!(
                    "cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4, %5}], [%1];",
                    in("l") map, in("r") src_i,
                    in("r") c, in("r") u.r, in("r") u.d, in("r") u.b,
                    clobber("memory"),
                )
            };
            i += WARP;
        }
        store_commit_group();
    }
}

/// A shared tile: the box the thread-scope tensor loads and stores move.
pub trait TmaTile: TmaBox {
    #[doc(hidden)]
    unsafe fn thread_load_async<const AXIS: i32>(self, map: u64, idx: Coord<Self>, bar: u32);
    #[doc(hidden)]
    unsafe fn thread_store_async<const AXIS: i32>(self, map: u64, idx: Coord<Self>);
}

impl<T: Dtype, const R: u32, const C: u32, const SW: bool, const SB: u32> TmaTile
    for St<T, R, C, SW, SB>
{
    #[inline(always)]
    unsafe fn thread_load_async<const AXIS: i32>(self, map: u64, idx: Coord<Self>, bar: u32) {
        unsafe { self.load_one::<AXIS>(map, idx, bar) }
    }
    #[inline(always)]
    unsafe fn thread_store_async<const AXIS: i32>(self, map: u64, idx: Coord<Self>) {
        unsafe { self.store_one::<AXIS>(map, idx) }
    }
}

/// `tma::load_async<AXIS, NORMAL>(dst, src, idx, bar)`: tile `idx` of `src` into `dst`,
/// completing on `bar`. The calling thread issues it.
#[inline(always)]
pub unsafe fn load_async<S: TmaTile, const AXIS: i32>(
    dst: S,
    src: &TensorMap<S, AXIS>,
    idx: Coord<S>,
    bar: u32,
) {
    unsafe { dst.thread_load_async::<AXIS>(src.addr(), idx, bar) }
}

/// `tma::store_async<AXIS, NORMAL>(dst, src, idx)`: `src` to tile `idx` of `dst`, committed as
/// one bulk group. The calling thread issues it.
#[inline(always)]
pub unsafe fn store_async<S: TmaTile, const AXIS: i32>(
    dst: &TensorMap<S, AXIS>,
    src: S,
    idx: Coord<S>,
) {
    unsafe { src.thread_store_async::<AXIS>(dst.addr(), idx) }
}

/// `tma::expect_bytes(bar, bytes)`: arrive on `bar`, expecting `bytes` of transactions.
#[inline(always)]
pub unsafe fn expect_bytes(bar: u32, bytes: u32) {
    unsafe {
        ptx_asm!(
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n",
            in("r") bar, in("r") bytes,
        )
    };
}

/// `tma::expect(bar, s)`: [`expect_bytes`] of one `S`.
#[inline(always)]
pub unsafe fn expect<S: TmaBox>(bar: u32) {
    unsafe { expect_bytes(bar, S::TX_BYTES) }
}

/// `tma::store_commit_group()`.
#[inline(always)]
pub fn store_commit_group() {
    unsafe { ptx_asm!("cp.async.bulk.commit_group;") };
}

/// `tma::store_async_wait<N>()`: wait until at most `N` committed store groups are pending.
#[inline(always)]
pub fn store_async_wait<const N: u32>() {
    unsafe { ptx_asm!("cp.async.bulk.wait_group %0;", in("n") N, clobber("memory")) };
}

/// `tma::store_async_read_wait<N>()`: wait until at most `N` committed store groups are still
/// reading shared memory.
#[inline(always)]
pub fn store_async_read_wait<const N: u32>() {
    unsafe { ptx_asm!("cp.async.bulk.wait_group.read %0;", in("n") N, clobber("memory")) };
}

/// `tma::load_async(dst, src, bytes, bar)`, descriptor-free: `bytes` from global `src` to shared
/// offset `dst`, completing on `bar`.
#[inline(always)]
pub unsafe fn load_async_bytes<T>(dst: u32, src: *const T, bytes: u32, bar: u32) {
    unsafe {
        ptx_asm!(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n",
            in("r") dst, in("l") src, in("r") bytes, in("r") bar,
            clobber("memory"),
        )
    };
}

/// `tma::store_async(dst, src, bytes)`, descriptor-free: `bytes` from shared offset `src` to
/// global `dst`, committed as one bulk group.
#[inline(always)]
pub unsafe fn store_async_bytes<T>(dst: *mut T, src: u32, bytes: u32) {
    unsafe {
        ptx_asm!("fence.proxy.async.shared::cta;\n", clobber("memory"));
        ptx_asm!(
            "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n",
            in("l") dst, in("r") src, in("r") bytes,
            clobber("memory"),
        )
    };
    store_commit_group();
}

/// `warp::tma::`: the group scope of one warp. A tile or a descriptor-free copy is issued by lane
/// 0; a vector by every lane, a piece each; the commit and the waits run on every lane, as TK's.
pub mod warp {
    use super::*;

    pub use super::{store_async_read_wait, store_async_wait, store_commit_group};

    #[inline(always)]
    fn lane0() -> bool {
        thread::threadIdx_x() % WARP == 0
    }

    /// `warp::tma::load_async<AXIS, NORMAL>(dst, src, idx, bar)`.
    #[inline(always)]
    pub unsafe fn load_async<S: TmaBox, const AXIS: i32>(
        dst: S,
        src: &TensorMap<S, AXIS>,
        idx: Coord<S>,
        bar: u32,
    ) {
        unsafe { dst.warp_load_async::<AXIS>(src.addr(), idx, bar) }
    }

    /// `warp::tma::store_async<AXIS, NORMAL>(dst, src, idx)`.
    #[inline(always)]
    pub unsafe fn store_async<S: TmaBox, const AXIS: i32>(
        dst: &TensorMap<S, AXIS>,
        src: S,
        idx: Coord<S>,
    ) {
        unsafe { src.warp_store_async::<AXIS>(dst.addr(), idx) }
    }

    /// `warp::tma::expect_bytes(bar, bytes)`.
    #[inline(always)]
    pub unsafe fn expect_bytes(bar: u32, bytes: u32) {
        if lane0() {
            unsafe { super::expect_bytes(bar, bytes) };
        }
    }

    /// `warp::tma::expect(bar, s)`.
    #[inline(always)]
    pub unsafe fn expect<S: TmaBox>(bar: u32) {
        unsafe { expect_bytes(bar, S::TX_BYTES) }
    }

    /// `warp::tma::load_async(dst, src, bytes, bar)`, descriptor-free.
    #[inline(always)]
    pub unsafe fn load_async_bytes<T>(dst: u32, src: *const T, bytes: u32, bar: u32) {
        if lane0() {
            unsafe { super::load_async_bytes(dst, src, bytes, bar) };
        }
    }

    /// `warp::tma::store_async(dst, src, bytes)`, descriptor-free.
    #[inline(always)]
    pub unsafe fn store_async_bytes<T>(dst: *mut T, src: u32, bytes: u32) {
        if lane0() {
            unsafe { super::store_async_bytes(dst, src, bytes) };
        }
    }
}
