//! The element types a TK tile holds (TK/common/base_types.cuh), and the tile dimensions they set
//! (TK/common/util.cuh): `bf16`, `float` and `fp8e4m3`, each its storage bits in Rust, and `int`,
//! which a `gl` of indices holds.
//!
//! TK's `packing<T>` (unpacked and packed forms) is carried by the converters
//! ([`crate::convert`]); a tile's element is always the unpacked type.

use cuda_core::sys::{
    CUtensorMapDataType, CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
    CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
    CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_INT32,
    CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_UINT8,
};

/// An element a shared or global TK type holds: its size, as `sizeof(T)`, and the tensor-map
/// element format `create_tensor_map` encodes it as (TK/types/global/tma.cuh's `tma_format`).
pub trait Dtype: Copy {
    const BYTES: u32;
    const TMA_FORMAT: CUtensorMapDataType;
}

/// `bf16` (`__nv_bfloat16`): its 16 bits.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct Bf16(pub u16);

/// `fp8e4m3` (`__nv_fp8_e4m3`): its 8 bits.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct Fp8e4m3(pub u8);

/// `fp8e4m3_2` (`__nv_fp8x2_e4m3`): two e4m3, element 0 in the low byte.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct Fp8e4m3x2(pub u16);

/// `fp8e4m3_4` (`__nv_fp8x4_e4m3`): four e4m3, element 0 in the low byte.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct Fp8e4m3x4(pub u32);

/// `bf16_2` (`__nv_bfloat162`): two bf16, `.x` in the low half.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct Bf16x2(pub u32);

impl Dtype for Bf16 {
    const BYTES: u32 = 2;
    const TMA_FORMAT: CUtensorMapDataType =
        CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
}
impl Dtype for f32 {
    const BYTES: u32 = 4;
    const TMA_FORMAT: CUtensorMapDataType =
        CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
}
impl Dtype for Fp8e4m3 {
    const BYTES: u32 = 1;
    const TMA_FORMAT: CUtensorMapDataType = CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_UINT8;
}
impl Dtype for i32 {
    const BYTES: u32 = 4;
    const TMA_FORMAT: CUtensorMapDataType = CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_INT32;
}

/// `BASE_TILE_DIM`.
pub const BASE_TILE_DIM: u32 = 16;

/// `TILE_COL_DIM<T>`: 32 for a one-byte element, else 16.
pub const fn tile_col_dim<T: Dtype>() -> u32 {
    if T::BYTES == 1 {
        BASE_TILE_DIM * 2
    } else {
        BASE_TILE_DIM
    }
}

/// `TILE_ROW_DIM<T>`: 16.
pub const fn tile_row_dim<T: Dtype>() -> u32 {
    BASE_TILE_DIM
}

/// `KITTENS_DEFAULT_ALIGN` on sm_90: every `st` and `sv` is 128-byte aligned, so `sizeof` (an
/// array's stride, an allocation's size) rounds up to 128.
pub const DEFAULT_ALIGN: u32 = 128;

/// `x` rounded up to a multiple of `DEFAULT_ALIGN`.
pub const fn aligned_size(x: u32) -> u32 {
    x.div_ceil(DEFAULT_ALIGN) * DEFAULT_ALIGN
}

/// `float2`: two f32, `.x` first, 8-byte aligned (so a global or shared access of one is a
/// `.v2.f32`, as nvcc emits for TK's `*(float2 *)` and `move<float2>`).
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[repr(C, align(8))]
pub struct F32x2(pub [f32; 2]);
