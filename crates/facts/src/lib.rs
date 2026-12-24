// SPDX-License-Identifier: Apache-2.0
//! THE CUDA TARGET'S DECLARED FACTS, ONE SOURCE FOR THE HOST AND THE DEVICE (#15, #62).
//!
//! The passes that build a megakernel's per-SM streams (`crates/compiler`, at expansion), the
//! runtime that launches it (`crates/cuda`) and the device code that plays it (`oxide/`) all read
//! the same facts: the machine, how a CTA splits into warp roles, which barrier crosses which
//! scope, and each template's tile shape. Each is declared here once, as a const of a type, and
//! every consumer reads the type; none restates a number. `no_std` with no dependency, so the
//! kernel tier's device build takes it as it is.
#![no_std]

/// The grid counter's target and its wrap law.
pub mod counter;
/// The executor's device ABI: its ops, lanes, operands, shared memory and counters' targets.
pub mod executor;
/// The device, its warp roles and barrier classes, and the boot check against them.
pub mod machine;
/// Each template's tile shape: what the partition pass counts tiles by and the template's const
/// generics are written from.
pub mod template;
/// A TMA tensor map's geometry: what the kernel tier's maps and the runtime's maps are encoded by.
pub mod tma;
