// SPDX-License-Identifier: Apache-2.0
//! STAGE 4: TILE PARTITION AND SM ASSIGNMENT (#62 §2, #15 B1), AT EXPANSION.
//!
//! A tape's steps become a [`Program`]: the segment rule (#15 T1) splits the steps into maximal
//! runs of steps whose opcode has a megakernel template ([`template_of`], the one place that
//! decides it) and the legacy steps between them. In a megakernel segment:
//!
//! - **Partition.** Each step is split into the tiles its template computes, counted by the
//!   template's shape (`template::B8`), the same consts the device template is written from.
//! - **Assignment.** A step's tiles go to the 132 SMs as contiguous runs, the first `tiles % 132`
//!   SMs one tile more, so every SM's weight bytes for the step differ by at most one tile's: a
//!   decode GEMV's tiles are equal in bytes. Each SM's run is one run-length [`Entry`].
//! - **Counters.** A step waits on an earlier step of its segment's counter, for all of its tiles,
//!   when it reads what that step wrote, or writes what that step read or wrote: a decode GEMV's
//!   every tile reads the whole input row (#15 B1), so a consumer tile depends on every producer
//!   tile, and an SM must not overwrite a buffer another SM still reads. The target is the earlier
//!   step's tile count.
//! - **Storage.** Every edge between two steps crosses SMs (a producer's tiles span SMs a
//!   consumer's tiles read in full), so every value stays in the global arena scratchy's colourer
//!   laid out; no value is placed in shared memory between steps. Shared memory is paged inside a
//!   template only.
//!
//! The pass matches ops, never a model or a shape: a step is a megakernel step by its opcode alone
//! ([`template_of`]), and every rule above is a function of the step's extents.

use scratchy_target_cuda::program::{
    Counter, Entry, MAX_WAITS, MegaSegment, MegaStep, PROGRAM_SMS, Program, Segment, Template,
};
use scratchy_target_cuda::step::CudaStep;
use scratchy_target_cuda::tape::{ArenaSpan, overlap};
use scratchy_target_cuda::template::B8;

/// The template a step plays in the megakernel, and its tile count; `None` for a step whose
/// opcode is not ported (a legacy step). The one place an opcode joins the megakernel: one
/// lowering per opcode (#15), so a step is ported or legacy by its opcode, never by its shape.
pub fn template_of(step: &CudaStep) -> Option<(Template, u32)> {
    match *step {
        CudaStep::GemvTcFp8(g) => Some((Template::GemvTc, B8.tiles(g.n))),
        CudaStep::GemvGroupTcFp8(g) => {
            let tiles = (g.members().iter().flatten()).map(|m| B8.tiles(m.n)).sum();
            Some((Template::GemvTc, tiles))
        }
        _ => None,
    }
}

/// The arena spans a step reads and writes (`CudaStep::extents`, every part's through
/// `CudaStep::parts`), for the dependency edges between a segment's steps.
fn spans(step: &CudaStep) -> (Vec<ArenaSpan>, Vec<ArenaSpan>) {
    let (mut reads, mut writes) = (Vec::new(), Vec::new());
    for part in step.parts().into_iter().flatten() {
        let Some(e) = part.extents() else { continue };
        reads.extend(e.reads.into_iter().flatten());
        writes.push(e.writes);
        writes.extend(e.second_write);
    }
    (reads, writes)
}

/// Why a program could not be built: each a fact known at expansion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProgramError {
    /// A megakernel step's template counts no tiles.
    NoTiles { step: u32 },
    /// A step depends on more earlier steps of its segment than a step can wait for.
    TooManyWaits { step: u32, waits: usize },
}

impl std::fmt::Display for ProgramError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoTiles { step } => write!(f, "megakernel step {step} has no tiles"),
            Self::TooManyWaits { step, waits } => write!(
                f,
                "step {step} waits on {waits} producers of its segment, more than {MAX_WAITS}"
            ),
        }
    }
}

/// SM `sm`'s run of `tiles` tiles split over [`PROGRAM_SMS`]: `(first, count)`, the first
/// `tiles % 132` SMs one tile more. `count` 0 when the step has fewer tiles than SMs.
pub const fn sm_run(tiles: u32, sm: u32) -> (u32, u32) {
    let sms = PROGRAM_SMS as u32;
    let (base, extra) = (tiles / sms, tiles % sms);
    let count = base + if sm < extra { 1 } else { 0 };
    let first = sm * base + if sm < extra { sm } else { extra };
    (first, count)
}

/// One step of a built segment, owned: [`MegaStep`]'s fields with its waits a `Vec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuiltStep {
    pub step: u32,
    pub template: Template,
    pub tiles: u32,
    pub arrives: u32,
    pub waits: Vec<u32>,
}

/// One megakernel segment, built: its steps, counters and per-SM streams, owned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuiltMega {
    pub steps: Vec<BuiltStep>,
    pub counters: Vec<Counter>,
    pub streams: Vec<Vec<Entry>>,
}

/// One segment, built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BuiltSegment {
    Legacy { first: u32, count: u32 },
    Mega(BuiltMega),
}

/// The megakernel segment over steps `run` of `steps` (each a ported step).
fn mega(steps: &[CudaStep], run: std::ops::Range<usize>) -> Result<BuiltMega, ProgramError> {
    let mut mega = BuiltMega {
        steps: Vec::new(),
        counters: Vec::new(),
        streams: vec![Vec::new(); PROGRAM_SMS],
    };
    let mut touched: Vec<(Vec<ArenaSpan>, Vec<ArenaSpan>)> = Vec::new();
    for i in run {
        let step = i as u32;
        let (template, tiles) =
            template_of(&steps[i]).expect("a megakernel run's steps are ported");
        if tiles == 0 {
            return Err(ProgramError::NoTiles { step });
        }
        let (reads, writes) = spans(&steps[i]);
        // Every earlier step of the segment this one must follow on every SM: one whose write it
        // reads (read after write), or whose reads or writes its own write overlaps (write after
        // read, write after write: an SM must not overwrite a value another SM still reads).
        let hits =
            |a: &[ArenaSpan], b: &[ArenaSpan]| a.iter().any(|x| b.iter().any(|y| overlap(*x, *y)));
        let producers: Vec<u32> = (touched.iter().enumerate())
            .filter(|(_, (r, w))| hits(w, &reads) || hits(r, &writes) || hits(w, &writes))
            .map(|(c, _)| c as u32)
            .collect();
        if producers.len() > MAX_WAITS {
            return Err(ProgramError::TooManyWaits {
                step,
                waits: producers.len(),
            });
        }
        let arrives = mega.counters.len() as u32;
        mega.counters.push(Counter {
            producer: step,
            arrivals: tiles,
        });
        touched.push((reads, writes));
        mega.steps.push(BuiltStep {
            step,
            template,
            tiles,
            arrives,
            waits: producers,
        });
        for (sm, stream) in mega.streams.iter_mut().enumerate() {
            let (first, count) = sm_run(tiles, sm as u32);
            if count > 0 {
                stream.push(Entry { step, first, count });
            }
        }
    }
    Ok(mega)
}

/// A tape's steps as segments: each maximal run of ported steps one megakernel segment, each
/// other step its own legacy segment, merged into runs.
pub fn program(steps: &[CudaStep]) -> Result<Vec<BuiltSegment>, ProgramError> {
    let mut segments = Vec::new();
    let mut i = 0;
    while i < steps.len() {
        let ported = template_of(&steps[i]).is_some();
        let start = i;
        while i < steps.len() && template_of(&steps[i]).is_some() == ported {
            i += 1;
        }
        segments.push(match ported {
            true => BuiltSegment::Mega(mega(steps, start..i)?),
            false => BuiltSegment::Legacy {
                first: start as u32,
                count: (i - start) as u32,
            },
        });
    }
    Ok(segments)
}

/// The built segments as the static [`Program`] they emit: every slice leaked, as `static_tape`'s
/// are, so the emitted tokens and a test's value are the same type.
pub fn static_program(segments: &[BuiltSegment]) -> Program {
    fn baked<T: Clone>(v: &[T]) -> &'static [T] {
        Box::leak(v.to_vec().into_boxed_slice())
    }
    let segments: Vec<Segment> = (segments.iter())
        .map(|s| match s {
            BuiltSegment::Legacy { first, count } => Segment::Legacy {
                first: *first,
                count: *count,
            },
            BuiltSegment::Mega(m) => {
                let streams: Vec<&'static [Entry]> = m.streams.iter().map(|s| baked(s)).collect();
                Segment::Mega(MegaSegment {
                    steps: baked(
                        &(m.steps.iter())
                            .map(|s| MegaStep {
                                step: s.step,
                                template: s.template,
                                tiles: s.tiles,
                                arrives: s.arrives,
                                waits: baked(&s.waits),
                            })
                            .collect::<Vec<_>>(),
                    ),
                    counters: baked(&m.counters),
                    streams: baked(&streams),
                })
            }
        })
        .collect();
    Program {
        segments: baked(&segments),
    }
}
