//! ThunderKittens' tile types and Hopper intrinsics as cuda-oxide device code (#15, phase 1).
//!
//! A vertical slice: only what the tapes' opcodes lower to, today `gemv_fp8_tc.cu`'s B8 (the
//! spike). Each item ports the vendored header it names (`kernels/thunderkittens/include/`,
//! `TK/` below) statement for statement; every PTX string is TK's, so the port issues the same
//! instructions in the same order (the spike's bit-identity rule). The nvcc build compiles TK with
//! `--use_fast_math` (`crates/cuda/build.rs`), so f32 arithmetic here is `.ftz`, spelled out
//! (`fmath`), never Rust's `+` or `*`.
#![no_std]

pub mod fmath;
pub mod mma;
pub mod ring;
pub mod rt;
pub mod rv;
pub mod st;
pub mod sync;
pub mod tma;
