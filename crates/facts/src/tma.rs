// SPDX-License-Identifier: Apache-2.0
//! A TMA TENSOR MAP'S GEOMETRY, ONE LAW FOR THE HOST AND THE DEVICE (#67, T5).
//!
//! TK's `create_tensor_map<ST, axis>` (TK/types/global/tma.cuh) turns a shared tile or vector type
//! and a `[batch, depth, rows, cols]` view of global memory into `cuTensorMapEncodeTiled`'s
//! arguments. The function is pure arithmetic over the element size, the box and the view: here
//! it is stated once over plain numbers, so the kernel tier (`tiles::tma`, which names the box by
//! its shared type) and the runtime (`crates/cuda`, which encodes the megakernel's maps at load,
//! T5) both call it, and neither restates it.

/// `cuTensorMapEncodeTiled`'s geometry for one box along one axis: `create_tensor_map`'s
/// `tma_dim`, `gmem_shape`, `gmem_stride`, `smem_shape`, `smem_stride`, and the swizzle span in
/// bytes (0: none), which the caller turns into the driver's `CU_TENSOR_MAP_SWIZZLE_*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub dim: u32,
    pub gmem_shape: [u64; 5],
    pub gmem_stride: [u64; 4],
    pub smem_shape: [u32; 5],
    pub smem_stride: [u32; 5],
    pub swizzle_bytes: u32,
}

/// A view of global memory, `[batch, depth, rows, cols]` elements (TK's `gl` extents).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub batch: u64,
    pub depth: u64,
    pub rows: u64,
    pub cols: u64,
}

/// A shared tile's box, as a tensor map moves it: `rows × cols` elements of `elem_bytes` each,
/// swizzled over `swizzle_bytes`-wide spans (0: an unswizzled tile).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileBox {
    pub elem_bytes: u32,
    pub rows: u32,
    pub cols: u32,
    pub swizzle_bytes: u32,
}

impl TileBox {
    /// The box's bytes: what one load of it lands.
    pub const fn bytes(&self) -> u32 {
        self.elem_bytes * self.rows * self.cols
    }

    /// `create_tensor_map<ST, axis>`'s geometry of this box along `axis` (0, 1 or 2; an
    /// unswizzled tile only along 2) over `v`.
    pub const fn geometry(&self, axis: i32, v: View) -> Geometry {
        assert!(
            axis == 0 || axis == 1 || axis == 2,
            "axis must be 0, 1, or 2"
        );
        let sw = self.swizzle_bytes > 0;
        assert!(
            sw || axis == 2,
            "For non-swizzled tiles, only axis 2 is supported."
        );
        let size = self.elem_bytes as u64;
        let View {
            batch,
            depth,
            rows,
            cols,
        } = v;
        let mut gmem_shape = [0u64; 5];
        let mut gmem_stride = [0u64; 4];
        let mut smem_shape = [0u32; 5];
        if sw {
            let swizzle_elements = (self.swizzle_bytes / self.elem_bytes) as u64;
            gmem_shape[0] = swizzle_elements;
            gmem_shape[2] = cols.div_ceil(swizzle_elements);
            gmem_stride[1] = self.swizzle_bytes as u64;
            match axis {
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
            let swizzle_elements = self.swizzle_bytes / self.elem_bytes;
            smem_shape[0] = swizzle_elements;
            smem_shape[1] = self.rows;
            smem_shape[2] = self.cols / swizzle_elements;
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
            smem_shape[0] = self.cols;
            smem_shape[1] = self.rows;
            smem_shape[2] = 1;
            smem_shape[3] = 1;
        }
        Geometry {
            dim: if sw { 5 } else { 4 },
            gmem_shape,
            gmem_stride,
            smem_shape,
            smem_stride: [1; 5],
            swizzle_bytes: self.swizzle_bytes,
        }
    }
}

/// A shared vector's box: `TMA_DIM1` elements of `elem_bytes` each (`sv`'s `TMA_DIM1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VecBox {
    pub elem_bytes: u32,
    pub dim1: u32,
}

impl VecBox {
    /// `create_tensor_map<SV, -1>`'s geometry of this box over `v`.
    pub const fn geometry(&self, v: View) -> Geometry {
        let size = self.elem_bytes as u64;
        let View {
            batch,
            depth,
            rows,
            cols,
        } = v;
        Geometry {
            dim: 4,
            gmem_shape: [cols, rows, depth, batch, 0],
            gmem_stride: [
                cols * size,
                cols * rows * size,
                cols * rows * depth * size,
                0,
            ],
            smem_shape: [self.dim1, 1, 1, 1, 0],
            smem_stride: [1, 1, 1, 1, 1],
            swizzle_bytes: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// B8's weight box (`StFp8e4m3<64, 256>`, 128-byte swizzle) over a `[1, 1, 17408, 5120]`
    /// e4m3 weight, along axis 2: TK's geometry, as `tiles`' fixtures hold it to TK's own build.
    #[test]
    fn b8s_weight_box_along_axis_2() {
        let b = TileBox {
            elem_bytes: 1,
            rows: 64,
            cols: 256,
            swizzle_bytes: 128,
        };
        let g = b.geometry(
            2,
            View {
                batch: 1,
                depth: 1,
                rows: 17_408,
                cols: 5120,
            },
        );
        assert_eq!(g.dim, 5);
        assert_eq!(g.gmem_shape, [128, 17_408, 40, 1, 1]);
        assert_eq!(g.gmem_stride, [5120, 128, 17_408 * 5120, 17_408 * 5120]);
        assert_eq!(g.smem_shape, [128, 64, 2, 1, 1]);
        assert_eq!(g.swizzle_bytes, 128);
    }
}
