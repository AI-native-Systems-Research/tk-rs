//! TK's tile TMA load (TK/ops/thread/memory/tile/tma.cuh, swizzled `NORMAL` branch) of an
//! `st_fp8e4m3<R, C>` from a 5-D map `{128, rows, ⌈k/128⌉, depth, batch}` with box
//! `{128, R, C / 128, 1, 1}` (TK/types/global/tma.cuh; the host side is the harness's `tensor_map`,
//! which takes its box from the same tile type).

use cuda_device::ptx_asm;
use cuda_device::tma::TmaDescriptor;

use crate::st::StFp8e4m3;

/// `load_async(dst, map, {batch, depth, tile, j}, bar)`: rows from `tile · R`, K atoms from
/// `j · C / 128`. One thread issues it (`warp::tma::load_async` gates on lane 0).
#[inline(always)]
pub unsafe fn load_async<const R: u32, const C: u32>(
    dst: StFp8e4m3<R, C>,
    map: *const TmaDescriptor,
    bar: u32,
    batch: u32,
    depth: u32,
    tile: u32,
    j: u32,
) {
    let row = tile * StFp8e4m3::<R, C>::ROWS;
    let atom = j * StFp8e4m3::<R, C>::ATOMS;
    let dst = dst.base;
    unsafe {
        ptx_asm!(
            "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {0, %3, %4, %5, %6}], [%2];",
            in("r") dst,
            in("l") map,
            in("r") bar,
            in("r") row,
            in("r") atom,
            in("r") depth,
            in("r") batch,
            clobber("memory"),
        )
    };
}
