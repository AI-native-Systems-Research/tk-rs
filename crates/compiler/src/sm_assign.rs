// SPDX-License-Identifier: Apache-2.0
//! STAGE 4: TILE PARTITION AND SM ASSIGNMENT (#62 §2, #15 B1), AT EXPANSION.
//!
//! A tape's steps become its segments: the segment rule (#15 T1) splits the steps into maximal
//! runs of steps whose opcode has a megakernel template ([`template_of`], the one place that
//! decides it) and the legacy steps between them. In a megakernel segment:
//!
//! - **Partition.** Each step is split into the tiles its template computes, counted by the
//!   template's shape (`template::B8`), the same consts the device template is written from.
//! - **Assignment.** A step's tiles go to the 132 SMs as contiguous runs, SM `s` tiles
//!   `⌈s · tiles / 132⌉ ..` ([`sm_run`]), so every SM's weight bytes for the step differ by at
//!   most one tile's (a decode GEMV's tiles are equal in bytes) and the SMs with one tile more,
//!   or the only SMs with any when a step has fewer tiles than SMs (every decode GEMV), spread
//!   evenly over the grid: packed onto its first CTAs they would share TPCs and leave others
//!   idle. Each SM's run is one run-length [`Entry`].
//! - **Counters.** A step waits on an earlier step of its segment's counter, for all of its tiles,
//!   when it reads what that step wrote, or writes what that step read or wrote: a decode GEMV's
//!   every tile reads the whole input row (#15 B1), so a consumer tile depends on every producer
//!   tile, and an SM must not overwrite a buffer another SM still reads. The target is the earlier
//!   step's tile count. A step no later step of its segment waits on takes no counter: the
//!   segment's end, a kernel boundary, orders it before every later reader.
//! - **Colouring.** Stage 5 ([`crate::warp_colour`]) then colours each SM's runs onto its lanes
//!   in play order: the segment's streams.
//! - **Sync.** Stage 6 ([`crate::sync_insert`]) derives each lane's arrives and waits from the
//!   counters and the streams.
//! - **Deadlock.** Stage 7 ([`crate::deadlock`]) proves the synced segment cannot hang; a
//!   segment that could is a [`ProgramError`], so the model does not compile.
//! - **Storage.** Every edge between two steps crosses SMs (a producer's tiles span SMs a
//!   consumer's tiles read in full), so every value stays in the global arena scratchy's colourer
//!   laid out; no value is placed in shared memory between steps. Shared memory is paged inside a
//!   template only.
//!
//! The pass matches ops, never a model or a shape: a step is a megakernel step by its opcode alone
//! ([`template_of`]), and every rule above is a function of the step's extents.

use scratchy_target_cuda::executor::plays;
use scratchy_target_cuda::machine::BarrierClass;
use scratchy_target_cuda::program::{
    Counter, Entry, MAX_WAITS, MegaSegment, MegaStep, PROGRAM_SMS, SyncOp, Template,
    expert_tiles_whole,
};
pub use scratchy_target_cuda::program::{Ported, template_of};
use scratchy_target_cuda::step::{
    CudaStep, PairRows, QuantRowsFp8, act_quant_fold_takes, expert_act_quant_fold_takes,
};
use scratchy_target_cuda::tape::{ArenaSpan, overlap};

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
    /// The levels are not one per step.
    Levels { steps: usize, levels: usize },
    /// Stage 5 refused the segment's colouring.
    Colour(crate::warp_colour::ColourError),
    /// Stage 6 refused the segment's synced programs.
    Sync(crate::sync_insert::SyncError),
    /// Stage 7: the segment would deadlock.
    Deadlock(crate::deadlock::Deadlock),
    /// A sync op of the segment takes a barrier class the executor does not play
    /// (`executor::plays`).
    Unplayable { counter: u32, class: BarrierClass },
    /// An act quantization, or a GEMV that quantizes its input, with no gate/up pair of its act
    /// earlier in its segment: its amax is the pair's partial row maxima (`executor::amax_parts`),
    /// which only its segment's pair writes.
    Unpaired { step: u32 },
    /// A GEMV that quantizes its input at a shape the fold does not take
    /// (`step::act_quant_fold_takes`, `step::expert_act_quant_fold_takes` over the picks' rows):
    /// its play's first stage could not land the pair's row maxima.
    Unfoldable { step: u32 },
    /// An expert form whose projection's rows are not whole tiles (`program::expert_tiles_whole`):
    /// its last tile of an expert would read the next expert's rows.
    ExpertTiles { step: u32 },
    /// An expert form whose picks (`CudaStep::routing`) an earlier step of its segment writes: its
    /// preload (`TileOps::preloads`) reads them before its waits.
    PreloadRouted { step: u32 },
}

impl std::fmt::Display for ProgramError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoTiles { step } => write!(f, "megakernel step {step} has no tiles"),
            Self::TooManyWaits { step, waits } => write!(
                f,
                "step {step} waits on {waits} producers of its segment, more than {MAX_WAITS}"
            ),
            Self::Levels { steps, levels } => {
                write!(f, "{levels} wave levels for {steps} steps")
            }
            Self::Colour(e) => write!(f, "the warp colouring refused: {e}"),
            Self::Sync(e) => write!(f, "the sync insertion refused: {e}"),
            Self::Deadlock(e) => write!(f, "the deadlock check refused: {e}"),
            Self::Unplayable { counter, class } => write!(
                f,
                "counter {counter}'s sync ops are a {class:?} barrier, which the executor does not \
                 play"
            ),
            Self::Unpaired { step } => write!(
                f,
                "step {step} quantizes a gate/up act with no pair of it earlier in its segment"
            ),
            Self::Unfoldable { step } => write!(
                f,
                "step {step} quantizes its input at a shape the fold does not take"
            ),
            Self::ExpertTiles { step } => write!(
                f,
                "expert step {step}'s rows are not whole tiles of its template"
            ),
            Self::PreloadRouted { step } => write!(
                f,
                "expert step {step}'s picks are written in its segment, which its preload reads \
                 before its waits"
            ),
        }
    }
}

/// SM `sm`'s run of `tiles` tiles split over [`PROGRAM_SMS`]: `(first, count)`, tiles
/// `⌈sm · tiles / 132⌉ .. ⌈(sm + 1) · tiles / 132⌉`, so tile `j` is SM `⌊j · 132 / tiles⌋`'s.
/// `count` 0 on the SMs between a step's tiles when it has fewer tiles than SMs.
pub const fn sm_run(tiles: u32, sm: u32) -> (u32, u32) {
    let (first, end) = (run_start(tiles, sm), run_start(tiles, sm + 1));
    (first, end - first)
}

/// The first tile of SM `sm`'s run ([`sm_run`]).
const fn run_start(tiles: u32, sm: u32) -> u32 {
    (sm as u64 * tiles as u64).div_ceil(PROGRAM_SMS as u64) as u32
}

/// One step of a built segment, owned: [`MegaStep`]'s fields with its waits a `Vec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuiltStep {
    pub step: u32,
    pub template: Template,
    pub tiles: u32,
    pub stages: u32,
    pub level: u32,
    pub arrives: Option<u32>,
    pub waits: Vec<u32>,
}

/// One SM's run of one step's tiles, as stage 4 assigns it: tiles `first .. first + count` of
/// the segment's step `at` (its index in [`BuiltMega::steps`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub at: u32,
    pub first: u32,
    pub count: u32,
}

/// One megakernel segment, built: its steps, counters, each SM's runs (stage 4, in tape order)
/// and each SM's stream (stage 5, the runs coloured onto lanes in play order), owned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuiltMega {
    pub steps: Vec<BuiltStep>,
    pub counters: Vec<Counter>,
    pub runs: Vec<Vec<Run>>,
    pub streams: Vec<Vec<Entry>>,
    /// Stage 6: per SM, per lane, its synced program.
    pub lanes: Vec<Vec<Vec<SyncOp>>>,
}

/// One segment, built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BuiltSegment {
    Legacy { first: u32, count: u32 },
    Mega(BuiltMega),
}

/// The megakernel segment over steps `run` of `steps` (each a ported step).
fn mega(
    steps: &[CudaStep],
    levels: &[u32],
    run: std::ops::Range<usize>,
) -> Result<BuiltMega, ProgramError> {
    let mut mega = BuiltMega {
        steps: Vec::new(),
        counters: Vec::new(),
        runs: vec![Vec::new(); PROGRAM_SMS],
        streams: Vec::new(),
        lanes: Vec::new(),
    };
    let mut touched: Vec<(Vec<ArenaSpan>, Vec<ArenaSpan>)> = Vec::new();
    for i in run.clone() {
        let step = i as u32;
        let Ported {
            template,
            tiles,
            stages,
        } = template_of(&steps[i]).expect("a megakernel run's steps are ported");
        if tiles == 0 {
            return Err(ProgramError::NoTiles { step });
        }
        if let Some(q) = amax_reader(&steps[i])
            && !paired(&steps[run.start..i], q)
        {
            return Err(ProgramError::Unpaired { step });
        }
        let foldable = match steps[i] {
            CudaStep::GemvQuantTcFp8(g) => act_quant_fold_takes(g.m, g.k),
            CudaStep::ExpertGemvQuantTcFp8(g) => {
                g.rows == PairRows::Pair && expert_act_quant_fold_takes(g.n_k().1)
            }
            _ => true,
        };
        if !foldable {
            return Err(ProgramError::Unfoldable { step });
        }
        if !expert_tiles_whole(&steps[i]) {
            return Err(ProgramError::ExpertTiles { step });
        }
        let (reads, writes) = spans(&steps[i]);
        if let Some(picks) = steps[i].routing()
            && (touched.iter()).any(|(_, w)| w.iter().any(|w| overlap(*w, picks)))
        {
            return Err(ProgramError::PreloadRouted { step });
        }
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
        touched.push((reads, writes));
        let at = mega.steps.len() as u32;
        mega.steps.push(BuiltStep {
            step,
            template,
            tiles,
            stages,
            level: levels[i],
            arrives: None,
            waits: producers,
        });
        for (sm, runs) in mega.runs.iter_mut().enumerate() {
            let (first, count) = sm_run(tiles, sm as u32);
            if count > 0 {
                runs.push(Run { at, first, count });
            }
        }
    }
    // A counter for each step a later step waits on, in step order; a step no step waits on
    // releases nothing.
    for at in 0..mega.steps.len() {
        if mega.steps.iter().any(|s| s.waits.contains(&(at as u32))) {
            let s = &mut mega.steps[at];
            s.arrives = Some(mega.counters.len() as u32);
            mega.counters.push(Counter {
                producer: s.step,
                arrivals: s.tiles,
            });
        }
    }
    mega.streams = crate::warp_colour::colour(&mega).map_err(ProgramError::Colour)?;
    mega.lanes = crate::sync_insert::insert(&mega).map_err(ProgramError::Sync)?;
    crate::deadlock::check(&mega).map_err(ProgramError::Deadlock)?;
    playable(&mega)?;
    Ok(mega)
}

/// The act a step quantizes at its gate/up pair's row maxima, as the quantization of it: an act
/// quantization's own, a folded GEMV's input (`CudaStep::GemvQuantTcFp8`, the experts'
/// `ExpertGemvQuantTcFp8`); `None` for every other step.
fn amax_reader(step: &CudaStep) -> Option<QuantRowsFp8> {
    match *step {
        CudaStep::ActQuantFp8(q) => Some(q),
        CudaStep::GemvQuantTcFp8(g) => Some(QuantRowsFp8 {
            x: g.a,
            q: g.a,
            rows: g.m,
            cols: g.k,
        }),
        CudaStep::ExpertGemvQuantTcFp8(g) => Some(QuantRowsFp8 {
            x: g.a,
            q: g.a,
            rows: g.pairs(),
            cols: g.n_k().1,
        }),
        _ => None,
    }
}

/// Whether `before` (the earlier steps of a segment) holds the gate/up pair whose act `q`
/// quantizes: the last write of `q.x` a pair's act (a dense pair's, or the experts' over their
/// picks) of `q`'s rows and columns.
fn paired(before: &[CudaStep], q: QuantRowsFp8) -> bool {
    let writes_x = |s: &CudaStep| spans(s).1.iter().any(|w| w.offset == q.x);
    let act = match before.iter().rev().find(|s| writes_x(s)) {
        Some(CudaStep::GateUpTcFp8(t)) => t.act_quant(q.q),
        Some(CudaStep::ExpertGateUpTcFp8(t)) => t.act_quant(q.q),
        _ => return false,
    };
    (act.x, act.rows, act.cols) == (q.x, q.rows, q.cols)
}

/// Every sync op's class one the executor plays (`executor::plays`): a segment the executor could
/// not play does not compile.
pub fn playable(mega: &BuiltMega) -> Result<(), ProgramError> {
    for op in mega.lanes.iter().flatten().flatten() {
        let (counter, class) = match *op {
            SyncOp::Wait { counter, class, .. } | SyncOp::Arrive { counter, class, .. } => {
                (counter, class)
            }
            SyncOp::FenceProxyAsync { .. }
            | SyncOp::Preload { .. }
            | SyncOp::Play { .. }
            | SyncOp::DrainStores { .. } => continue,
        };
        if !plays(class) {
            return Err(ProgramError::Unplayable { counter, class });
        }
    }
    Ok(())
}

/// A tape's steps as segments: each maximal run of ported steps one megakernel segment, each
/// other step its own legacy segment, merged into runs. `levels` is each step's wave level
/// (`CudaCanonical::levels`), the warp colouring's priority.
pub fn program(steps: &[CudaStep], levels: &[u32]) -> Result<Vec<BuiltSegment>, ProgramError> {
    if steps.len() != levels.len() {
        return Err(ProgramError::Levels {
            steps: steps.len(),
            levels: levels.len(),
        });
    }
    let mut segments = Vec::new();
    let mut i = 0;
    while i < steps.len() {
        let ported = template_of(&steps[i]).is_some();
        let start = i;
        while i < steps.len() && template_of(&steps[i]).is_some() == ported {
            i += 1;
        }
        segments.push(match ported {
            true => BuiltSegment::Mega(mega(steps, levels, start..i)?),
            false => BuiltSegment::Legacy {
                first: start as u32,
                count: (i - start) as u32,
            },
        });
    }
    Ok(segments)
}

/// The built segments' megakernel segments as the static [`CudaTape::mega`] they emit, in order
/// (a legacy segment is the steps between them): every slice leaked, as `static_tape`'s are, so
/// the emitted tokens and a test's value are the same type.
///
/// [`CudaTape::mega`]: scratchy_target_cuda::tape::CudaTape::mega
pub fn static_program(segments: &[BuiltSegment]) -> &'static [MegaSegment] {
    fn baked<T: Clone>(v: &[T]) -> &'static [T] {
        Box::leak(v.to_vec().into_boxed_slice())
    }
    let segments: Vec<MegaSegment> = (segments.iter())
        .filter_map(|s| match s {
            BuiltSegment::Legacy { .. } => None,
            BuiltSegment::Mega(m) => {
                let streams: Vec<&'static [Entry]> = m.streams.iter().map(|s| baked(s)).collect();
                let lanes: Vec<&'static [&'static [SyncOp]]> = (m.lanes.iter())
                    .map(|sm| baked(&sm.iter().map(|l| baked(l)).collect::<Vec<_>>()))
                    .collect();
                Some(MegaSegment {
                    steps: baked(
                        &(m.steps.iter())
                            .map(|s| MegaStep {
                                step: s.step,
                                template: s.template,
                                tiles: s.tiles,
                                stages: s.stages,
                                level: s.level,
                                arrives: s.arrives,
                                waits: baked(&s.waits),
                            })
                            .collect::<Vec<_>>(),
                    ),
                    counters: baked(&m.counters),
                    streams: baked(&streams),
                    lanes: baked(&lanes),
                })
            }
        })
        .collect();
    baked(&segments)
}
