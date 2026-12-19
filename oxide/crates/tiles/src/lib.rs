//! ThunderKittens' tile types and Hopper intrinsics as cuda-oxide device code (#15, phase 1).
//!
//! A vertical slice: only what the tapes' opcodes lower to: the types core (#28: `gl` and
//! `coord`, `st` and `sv`, the allocators, the e4m3 element type), and what `gemv_fp8_tc.cu`'s B8
//! (the spike) uses. Each item ports the vendored header it names (`kernels/thunderkittens/include/`,
//! `TK/` below) statement for statement; every PTX string is TK's, so the port issues the same
//! instructions in the same order (the spike's bit-identity rule), except that a WGMMA wider than
//! `ptx_asm!`'s 64 outputs is issued as N-split parts (`mma_bf16`), each output element's K order
//! kept. The nvcc build compiles TK with `--use_fast_math` (`crates/cuda/build.rs`), so f32
//! arithmetic here is `.ftz`, spelled out (`fmath`), never Rust's `+` or `*`.
#![no_std]

pub mod alloc;
pub mod conversions;
pub mod convert;
pub mod dtype;
pub mod fmath;
pub mod gl;
pub mod group;
pub mod memory;
pub mod mma;
pub mod mma_bf16;
pub mod ring;
pub mod rt;
pub mod rv;
pub mod st;
pub mod sv;
pub mod sync;
pub mod tma;
pub mod unroll;
