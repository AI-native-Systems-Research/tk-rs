// SPDX-License-Identifier: Apache-2.0
//! STAGE 5: PER-SM WARP COLOURING (#62 §3, #15 stage 5), AT EXPANSION.
//!
//! A megakernel segment's tiles, as stage 4 put them on the SMs, become each SM's stream: every
//! run of a step's tiles goes to the SM's lanes, each lane one producer share and one consumer
//! share of the executor's warps (`template::Lanes`, under `machine::H100_WARP_SPEC`), so an SM
//! plays as many tiles at once as it has lanes. A tile's device ops are coloured by the role that
//! runs them (`program::DeviceOp::role`); a lane is the pair of colours one tile's ops take.
//!
//! - **Order.** List scheduling over scratchy's wave levels (`wave_schedule::wave_levels`, read
//!   through `CudaCanonical::levels`, never re-derived): of the steps whose waits are all placed,
//!   the lowest level goes next, ties in tape order. A wait is a hazard the levels need not carry
//!   (write after read), so readiness, not the level alone, keeps the order a topological one.
//!   Every lane of every SM plays its entries in this one order.
//! - **Lanes.** A segment's lanes are the fewest of its templates' ([`Template::lanes`]): each
//!   template's lanes fit the warp roles and the shared memory, so the fewest fit every template at
//!   once. Each SM's run of a step splits into contiguous parts, one a lane, each lane's within
//!   one tile of the others', the extra tiles to the lanes that finish soonest: a tile costs its
//!   ops on its busiest role (`TileOps::per_role`), a unit an op.
//!
//! [`check`] then holds the streams to the capacities and the order, and is what the emitter
//! refuses a program by; its near-miss fixtures are `tests/warp_colour.rs`'.

use scratchy_target_cuda::program::{Entry, PROGRAM_SMS, Template};

use crate::sm_assign::{BuiltMega, BuiltStep, Run};

/// Why a segment's streams break the colouring's law: each a fact known at expansion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColourError {
    /// A segment with no step.
    Empty,
    /// The streams are not one per SM.
    Streams { streams: usize },
    /// An entry names a lane past its segment's: more tiles at once than the warps or the shared
    /// memory hold.
    OverCapacity {
        sm: u32,
        step: u32,
        lane: u32,
        lanes: u32,
    },
    /// An entry names a step outside the segment.
    Step { sm: u32, step: u32 },
    /// A tile runs on no lane of any SM, or on more than one.
    Coverage { step: u32, tile: u32 },
    /// A lane plays a step before one it waits on.
    Order { sm: u32, lane: u32, step: u32 },
}

impl std::fmt::Display for ColourError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "a megakernel segment has no step"),
            Self::Streams { streams } => write!(f, "{streams} streams, not one per SM"),
            Self::OverCapacity {
                sm,
                step,
                lane,
                lanes,
            } => write!(
                f,
                "SM {sm} plays step {step} on lane {lane}, past the segment's {lanes} lanes"
            ),
            Self::Step { sm, step } => write!(f, "SM {sm} names step {step}, not in its segment"),
            Self::Coverage { step, tile } => {
                write!(f, "tile {tile} of step {step} runs on no lane or on two")
            }
            Self::Order { sm, lane, step } => write!(
                f,
                "lane {lane} of SM {sm} plays step {step} before a step it waits on"
            ),
        }
    }
}

/// The lanes a segment's SMs run: the fewest of its templates'.
pub fn segment_lanes(steps: &[BuiltStep]) -> Result<u32, ColourError> {
    (steps.iter())
        .map(|s| s.template.lanes().get())
        .min()
        .ok_or(ColourError::Empty)
}

/// One tile's cost: its ops on its busiest role.
fn tile_cost(template: Template, stages: u32) -> u64 {
    let per_role = template.tile_ops().per_role(stages);
    u64::from(per_role.into_iter().max().unwrap_or(0))
}

/// The segment's steps (by index in `steps`) in play order: list scheduling, lowest level first
/// among the steps whose waits are placed, ties in tape order.
pub fn play_order(steps: &[BuiltStep]) -> Vec<usize> {
    let mut placed = vec![false; steps.len()];
    let mut order = Vec::with_capacity(steps.len());
    while order.len() < steps.len() {
        let next = (0..steps.len())
            .filter(|&i| !placed[i] && steps[i].waits.iter().all(|&w| placed[w as usize]))
            .min_by_key(|&i| (steps[i].level, i))
            .expect("a step waits only on earlier steps, so one is always ready");
        placed[next] = true;
        order.push(next);
    }
    order
}

/// Each lane's tiles of a run of `count`, given each lane's busy time: `count / lanes` each, and
/// the rest one each to the lanes that finish soonest (the lowest such lanes), then laid out
/// contiguously in lane order. Every lane's share of a step is within one tile of the others': a
/// lane that ran a costlier step before is no reason to take another's share of this one, whose
/// waits hold every lane until its producers end.
fn split(busy: &mut [u64], count: u32, cost: u64) -> Vec<u32> {
    let lanes = busy.len() as u32;
    let mut parts = vec![count / lanes; busy.len()];
    let mut order: Vec<usize> = (0..busy.len()).collect();
    order.sort_by_key(|&l| (busy[l], l));
    for &lane in order.iter().take((count % lanes) as usize) {
        parts[lane] += 1;
    }
    for (b, &n) in busy.iter_mut().zip(&parts) {
        *b += u64::from(n) * cost;
    }
    parts
}

/// Each SM's stream of the segment `mega`: its runs (stage 4's) coloured onto its lanes, in play
/// order, then held to [`check`].
pub fn colour(mega: &BuiltMega) -> Result<Vec<Vec<Entry>>, ColourError> {
    let lanes = segment_lanes(&mega.steps)?;
    let order = play_order(&mega.steps);
    let mut rank = vec![0; mega.steps.len()];
    for (r, &i) in order.iter().enumerate() {
        rank[i] = r;
    }
    let streams: Vec<Vec<Entry>> = (mega.runs.iter())
        .map(|runs| {
            let mut runs: Vec<Run> = runs.clone();
            runs.sort_by_key(|r| rank[r.at as usize]);
            let mut busy = vec![0u64; lanes as usize];
            let mut stream = Vec::new();
            for r in runs {
                let s = &mega.steps[r.at as usize];
                let parts = split(&mut busy, r.count, tile_cost(s.template, s.stages));
                let mut first = r.first;
                for (lane, count) in parts.into_iter().enumerate() {
                    if count > 0 {
                        stream.push(Entry {
                            step: s.step,
                            first,
                            count,
                            lane: lane as u32,
                        });
                        first += count;
                    }
                }
            }
            stream
        })
        .collect();
    check(&mega.steps, &streams)?;
    Ok(streams)
}

/// The colouring's law over a segment's streams: one stream per SM; every entry on a lane below
/// the segment's lanes and naming a step of the segment; every tile of every step on exactly one
/// lane of one SM; and no lane playing a tile of a step after a step that waits on it. Order across
/// lanes and SMs is the deadlock check's (#66).
pub fn check(steps: &[BuiltStep], streams: &[Vec<Entry>]) -> Result<(), ColourError> {
    if streams.len() != PROGRAM_SMS {
        return Err(ColourError::Streams {
            streams: streams.len(),
        });
    }
    let lanes = segment_lanes(steps)?;
    let at = |step: u32| steps.iter().position(|s| s.step == step);
    let mut seen: Vec<Vec<bool>> = (steps.iter())
        .map(|s| vec![false; s.tiles as usize])
        .collect();
    for (sm, stream) in streams.iter().enumerate() {
        let sm = sm as u32;
        for (n, e) in stream.iter().enumerate() {
            if e.lane >= lanes {
                return Err(ColourError::OverCapacity {
                    sm,
                    step: e.step,
                    lane: e.lane,
                    lanes,
                });
            }
            let i = at(e.step).ok_or(ColourError::Step { sm, step: e.step })?;
            // A step's lane must not play a tile of a step it waits on after it: the wait could
            // then only be met by the lane's own later work.
            let waited = |x: &Entry| {
                steps[i]
                    .waits
                    .iter()
                    .any(|&w| steps[w as usize].step == x.step)
            };
            if (stream[n + 1..].iter()).any(|x| x.lane == e.lane && waited(x)) {
                return Err(ColourError::Order {
                    sm,
                    lane: e.lane,
                    step: e.step,
                });
            }
            for tile in e.first..e.first.saturating_add(e.count) {
                let slot = (seen[i].get_mut(tile as usize))
                    .ok_or(ColourError::Coverage { step: e.step, tile })?;
                if *slot {
                    return Err(ColourError::Coverage { step: e.step, tile });
                }
                *slot = true;
            }
        }
    }
    for (s, seen) in steps.iter().zip(&seen) {
        if let Some(tile) = seen.iter().position(|&t| !t) {
            return Err(ColourError::Coverage {
                step: s.step,
                tile: tile as u32,
            });
        }
    }
    Ok(())
}
