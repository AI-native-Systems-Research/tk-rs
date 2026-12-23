// SPDX-License-Identifier: Apache-2.0
//! ONE BUCKET'S MEGAKERNEL PROGRAM, AS STATIC DATA (#62 §2, §6; #15 stage 4, E2).
//!
//! A tape's steps split into segments (#15 T1, the segment rule): each maximal run of steps whose
//! opcode has a megakernel template is one [`Segment::Mega`], one persistent cooperative launch of
//! one CTA per SM; each other step stays a [`Segment::Legacy`] launch of today's chain. A
//! segment's boundary is a kernel boundary, so it brings the visibility rules for free.
//!
//! Inside a megakernel segment, the program is E2's encoding: one stream per SM of run-length
//! [`Entry`]s, `(step, tile range)`, in the order that SM plays them, and one [`Counter`] per
//! cross-SM dependency, which the step that produces its value arrives on and the steps that read
//! it wait for. Every field is a constant the compiler emits; the executor reads it and decides
//! nothing.

use serde::Serialize;

use crate::machine::H100_SXM;

/// The SMs a program is written for: one stream each, one CTA on each at launch.
pub const PROGRAM_SMS: usize = H100_SXM.sms as usize;

/// What a megakernel template computes: one variant per opcode the executor dispatches. The
/// executor's dispatch and the partition pass's tile count both read it; neither reads `CudaStep`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub enum Template {
    /// B8 (`template::B8`): a tile is 64 output rows of one member over the whole K.
    GemvTc,
}

/// One run of a step's tiles on one SM: tiles `first .. first + count` of step `step`, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Entry {
    /// The step's index in its tape.
    pub step: u32,
    pub first: u32,
    pub count: u32,
}

/// A cross-SM dependency's counter: every tile of `producer` arrives on it once, so a reader of
/// the value waits for `arrivals` past its forward's base.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Counter {
    /// The step whose tiles arrive.
    pub producer: u32,
    /// Its arrivals a forward: the producer's tile count, so a reader sees every tile's writes.
    pub arrivals: u32,
}

/// One step's place in a megakernel segment: the template that computes it, its tiles, the
/// counter it arrives on and the counters it waits for before its first tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct MegaStep {
    /// The step's index in its tape.
    pub step: u32,
    pub template: Template,
    pub tiles: u32,
    /// The index of the counter this step's tiles arrive on (in [`MegaSegment::counters`]).
    pub arrives: u32,
    /// The counters it waits for, by index; at most [`MAX_WAITS`].
    pub waits: &'static [u32],
}

/// The most cross-SM dependencies one step waits for: a step reads at most four arena operands
/// (`step::StepExtents::reads`).
pub const MAX_WAITS: usize = 4;

/// One persistent launch: its steps, its counters, and each SM's stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct MegaSegment {
    pub steps: &'static [MegaStep],
    pub counters: &'static [Counter],
    /// One stream per SM, [`PROGRAM_SMS`] of them, each its SM's entries in play order.
    pub streams: &'static [&'static [Entry]],
}

/// One segment of a forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Segment {
    /// Steps `first .. first + count`, each its own launch of today's chain.
    Legacy { first: u32, count: u32 },
    /// A run of megakernel steps, one launch.
    Mega(MegaSegment),
}

/// A tape's program: its segments in order, covering every step once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Program {
    pub segments: &'static [Segment],
}

impl Program {
    /// The run-length entries over every SM's stream of every megakernel segment.
    pub fn entries(&self) -> usize {
        (self.segments.iter())
            .map(|s| match s {
                Segment::Legacy { .. } => 0,
                Segment::Mega(m) => m.streams.iter().map(|s| s.len()).sum(),
            })
            .sum()
    }
}
