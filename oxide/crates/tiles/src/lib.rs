//! ThunderKittens' tile types and Hopper intrinsics as cuda-oxide device code (#15, phase 1).
//!
//! A vertical slice: only what the tapes' opcodes lower to: the types core (#28: `gl` and
//! `coord`, `st` and `sv`, the allocators, the e4m3 element type), what `gemv_fp8_tc.cu`'s B8
//! (the spike) uses, the register vectors with their moves (#30), the register tiles with their
//! dtype copy and moves (#32), the elementwise maps and reductions on both (#31), the row and
//! column broadcasts (#33), the attention masks (#37), clusters (#38), the shared vectors'
//! descriptor-free moves to and from global memory (#49) and their `zero` (#53), and
//! `setmaxnreg` with `prototype::lcf`'s producer/consumer ring, phase bits and shared-memory
//! layout (#36); `scratchy_ops` holds scratchy's own exclusive scan the MoE sort calls, and
//! `grid_sync` the cross-SM grid counter and proxy fence the megakernel needs (#65); neither is
//! TK's. Each TK item ports the vendored header it names (`kernels/thunderkittens/include/`,
//! `TK/` below) statement for statement; every PTX string of it is TK's, so the port issues
//! the same instructions in the same order (the spike's bit-identity rule), except that a WGMMA
//! wider than `ptx_asm!`'s 64 outputs is issued as N-split parts (`mma_bf16`), each output
//! element's K order kept. The nvcc build compiles TK with `--use_fast_math`
//! (`crates/cuda/build.rs`), so f32 arithmetic here is `.ftz`, spelled out (`fmath`), never
//! Rust's `+` or `*`.
#![no_std]

pub mod alloc;
pub mod base_ops;
pub mod broadcasts;
pub mod cluster;
pub mod conversions;
pub mod convert;
pub mod dtype;
pub mod fmath;
pub mod gl;
pub mod grid_sync;
pub mod group;
pub mod lcf;
pub mod maps;
pub mod masks;
pub mod memory;
pub mod mma;
pub mod mma_bf16;
pub mod reductions;
pub mod ring;
pub mod rt;
pub mod rv;
pub mod scratchy_ops;
pub mod st;
pub mod sv;
pub mod sync;
pub mod tma;
pub mod unroll;
pub mod util;
