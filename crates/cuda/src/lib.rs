// SPDX-License-Identifier: Apache-2.0
//! NVIDIA CUDA backend for scratchy.
//!
//! The runtime side of the target. It holds the facts the shared passes take as input — how each
//! op's kernel treats its buffers, which steps it fuses, which result rows it samples — and the
//! step type a lowered tape is made of. Under the `nvcc` feature it also compiles and links the
//! H100 kernels (`build.rs`), exposes their launchers (`kernels`), and adds the runtime that plays
//! a tape on the GPU (`runtime`); without that feature this crate needs no CUDA toolchain to
//! build.
//!
//! A tape (`tape`) is plain static data built at expansion time by
//! `scratchy-target-cuda-compiler`: the arena's layout and the steps, each operand already a byte
//! offset or a weight index. The runtime allocates the arena once per worker and launches the
//! steps in order on one stream; it decides nothing.
//!
//! Each model's tapes and weight table are also registered (`registry`), so the serving worker
//! finds them without naming the crate that compiled them.

/// The `inventory` crate the emitted registrations submit through, re-exported so the model crate
/// needs no dependency of its own on it.
pub use inventory;

/// What the shared emission names its types through (`crate::__gpu`): the shared layers, with
/// `GpuWeights` defaulted to [`weights::HostStaging`] and the host's `LoadStream`. The emitted
/// fingerprint check reads a checkpoint through it; nothing loads through it.
pub mod facade {
    pub use scratchy_layers::*;
    pub use scratchy_tensors::LoadStream;
    pub mod weights {
        pub use scratchy_layers::weights::*;
        /// `GpuWeights<A = HostStaging>`.
        pub type GpuWeights<A = crate::weights::HostStaging> =
            scratchy_layers::weights::GpuWeights<A>;
    }
}
/// One forward's sequences laid out in the rows of their bucket, built at one door.
pub mod batch;
/// The constants the kernels share with Rust, one source for both: `build.rs` writes them into the
/// header every kernel includes.
pub mod kernel_consts;
/// The kernels' `extern "C"` launchers, linked from `libscratchy_cuda_kernels.a`.
#[cfg(feature = "nvcc")]
pub mod kernels;
/// The grid counter's target and its wrap law, declared in the facts crate the device reads too.
pub use scratchy_target_cuda_facts::counter;
/// The executor's device ABI (its ops, lanes and operands), declared in the facts crate the
/// executor reads too.
pub use scratchy_target_cuda_facts::executor;
/// The device facts the megakernel's passes take as input, and the boot check against them,
/// declared in `scratchy-target-cuda-facts`, which the kernel tier reads too.
pub use scratchy_target_cuda_facts::machine;
/// Each template's tile shape, from the same crate.
pub use scratchy_target_cuda_facts::template;
/// A TMA tensor map's geometry, from the same crate: the executor's maps are encoded by it.
pub use scratchy_target_cuda_facts::tma;
/// CUDA's per-opcode ABI as declared data: the colour rule, fusions and sampled rows.
pub mod op_abi;
/// One bucket's megakernel program: its segments and each SM's run-length stream (E2).
pub mod program;
/// Every model compiled for CUDA in this binary: its stem, tapes and weight table.
pub mod registry;
/// The rotary table's rows, built on the host from the forward's token positions.
pub mod rotary;
/// The device, its buffers, and the worker that plays a tape. Links `cudart`, so `nvcc` only.
#[cfg(feature = "nvcc")]
pub mod runtime;
/// The step a lowered tape is made of.
pub mod step;
/// One bucket's tape as static data: the arena layout and the steps.
pub mod tape;
/// One model's weight table, and the host half of its loader: the checks and the staging.
pub mod weights;
