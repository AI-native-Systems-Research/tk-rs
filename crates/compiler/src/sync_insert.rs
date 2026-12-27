// SPDX-License-Identifier: Apache-2.0
//! STAGE 6: TAPE-SIDE SYNC INSERTION (#62 §4, #15 stage 6, B2, B3, C2), AT EXPANSION.
//!
//! A coloured megakernel segment (stage 5's streams) becomes each lane's synced program: its
//! [`SyncOp`]s in order. The ops are one-sided; their pairing is derived here from the segment's
//! edges, never stated in an op:
//!
//! - **Edges.** A step waits on each earlier step its reads or writes hit (`sm_assign`'s hazards,
//!   `MegaStep::waits`). Each edge crosses what [`crossing`] says: another SM when any tile of the
//!   waited step runs off the waiting tile's SM, another role of the same lane when the waited
//!   step's storer is another role, else the same role. [`BarrierClass::crossing`] then picks the
//!   barrier, the widest crossing of the counter's edges deciding.
//! - **Waits.** Before a lane plays an entry, each role of the template that reads the waited
//!   value takes a [`SyncOp::Wait`] on the waited step's counter, unless an earlier wait of the
//!   lane already covers it (the counter's target is per forward: one acquire sees every arrival).
//!   A role whose TMA load reads another SM's stores takes a [`SyncOp::FenceProxyAsync`] after its
//!   acquire (rule 2).
//! - **Arrives.** After a lane plays an entry of a step a later step waits on, the storer role
//!   releases one arrival a tile on the step's counter, whatever the data; a TMA store drains
//!   first (rule 3). A step no step waits on releases nothing: a release nothing acquires is a
//!   gpu-scope fence on the critical path for nothing.
//! - **Preloads.** Before a play whose loading role takes a wait, that role issues the weight boxes
//!   of the play's first loads ([`SyncOp::Preload`], `TileOps::preloads`): the weight is no step's
//!   output, so its bytes stream while the role waits for the activation. As many loads as the
//!   tile's first stages and the ring hold: a load past the ring would wait on the play's own
//!   release.
//! - **Ring parity.** Each [`SyncOp::Play`] carries its ring's first load index, derived once here
//!   from the lane's earlier entries' stages, so the stage and phase parity are consts.
//!
//! [`check`] holds a segment's synced programs to the law: the deadlock check (#66) reads the same
//! programs and proves what this does not (progress across SMs).

use scratchy_target_cuda::executor::RING_STAGES;
use scratchy_target_cuda::machine::{BarrierClass, Crossing, WarpRole};
use scratchy_target_cuda::program::{DeviceOp, Entry, SyncOp, Template, TileOps};

use crate::sm_assign::{BuiltMega, BuiltStep};

/// Why a segment's synced programs break the law: each a fact known at expansion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncError {
    /// A lane plays an entry whose step waits on a counter the lane has not acquired before it:
    /// a cross-SM read without its acquire (rule 1).
    NoAcquire {
        sm: u32,
        lane: u32,
        step: u32,
        counter: u32,
    },
    /// A TMA load reads another SM's stores with no proxy fence after its acquire (rule 2).
    NoProxyFence { sm: u32, lane: u32, step: u32 },
    /// A TMA store reaches its release undrained (rule 3).
    Undrained { sm: u32, lane: u32, step: u32 },
    /// A lane's tiles of a step are not released, or released by a count other than its tiles.
    Unreleased { sm: u32, lane: u32, step: u32 },
    /// A lane releases its tiles of a step no step waits on: a release nothing acquires.
    DeadRelease { sm: u32, lane: u32, step: u32 },
    /// A step waits on a step that has no counter.
    NoCounter { step: u32 },
    /// A counter's arrivals over every lane are not its target.
    Arrivals {
        counter: u32,
        arrivals: u32,
        target: u32,
    },
    /// A sync op's barrier class is not its counter's (the widest crossing of its edges).
    Class { counter: u32 },
    /// A lane's ring load indices are not its entries' stages, summed in order.
    Ring { sm: u32, lane: u32, entry: u32 },
    /// A lane's program is not one play of each of its entries, in stream order.
    Plays { sm: u32, lane: u32 },
    /// A preload is not of the next play's first loads, its ring index and a load count the
    /// tile and the ring hold, before the play's waits only, of a template whose weight preloads.
    Preload { sm: u32, lane: u32, entry: u32 },
}

impl std::fmt::Display for SyncError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoAcquire {
                sm,
                lane,
                step,
                counter,
            } => write!(
                f,
                "SM {sm} lane {lane} plays step {step} with no acquire of counter {counter} before \
                 it (rule 1)"
            ),
            Self::NoProxyFence { sm, lane, step } => write!(
                f,
                "SM {sm} lane {lane}'s TMA loads of step {step} read another SM's stores with no \
                 proxy fence after the acquire (rule 2)"
            ),
            Self::Undrained { sm, lane, step } => write!(
                f,
                "SM {sm} lane {lane} releases step {step} before its TMA stores drain (rule 3)"
            ),
            Self::Unreleased { sm, lane, step } => write!(
                f,
                "SM {sm} lane {lane} does not release its tiles of step {step}, once each"
            ),
            Self::DeadRelease { sm, lane, step } => write!(
                f,
                "SM {sm} lane {lane} releases its tiles of step {step}, which no step waits on"
            ),
            Self::NoCounter { step } => {
                write!(f, "step {step} waits on a step with no counter")
            }
            Self::Arrivals {
                counter,
                arrivals,
                target,
            } => write!(
                f,
                "counter {counter} takes {arrivals} arrivals a forward, its waiters {target}"
            ),
            Self::Class { counter } => write!(
                f,
                "counter {counter}'s sync ops do not take its crossing's barrier class"
            ),
            Self::Ring { sm, lane, entry } => write!(
                f,
                "SM {sm} lane {lane}'s ring index at entry {entry} is not its earlier stages'"
            ),
            Self::Plays { sm, lane } => write!(
                f,
                "SM {sm} lane {lane} does not play each of its entries once, in stream order"
            ),
            Self::Preload { sm, lane, entry } => write!(
                f,
                "SM {sm} lane {lane}'s preload of entry {entry} is not its play's first loads"
            ),
        }
    }
}

/// Where a step's tiles run: per SM, per lane, its tile count there.
fn placement(mega: &BuiltMega, step: u32, lanes: usize) -> Vec<Vec<u32>> {
    (mega.streams.iter())
        .map(|s| {
            let mut on = vec![0; lanes];
            for e in s.iter().filter(|e| e.step == step) {
                on[e.lane as usize] += e.count;
            }
            on
        })
        .collect()
}

/// What the edge from `waited`'s tiles to a tile of `reader` on lane `lane` of SM `sm` crosses.
fn crossing(
    ops: TileOpsOf,
    placed: &[Vec<u32>],
    waited: &BuiltStep,
    reader: &BuiltStep,
    sm: usize,
    lane: usize,
) -> Crossing {
    let off_sm = (placed.iter().enumerate()).any(|(s, on)| s != sm && on.iter().any(|&n| n > 0));
    let off_lane = (placed[sm].iter().enumerate()).any(|(l, &n)| l != lane && n > 0);
    if off_sm || off_lane {
        // Another lane's warps are another warpgroup's: only a counter orders them, and a counter
        // shared with another SM's is a grid counter.
        return Crossing::CrossSm;
    }
    let storer = ops(waited.template).storer();
    let readers = ops(reader.template);
    match storer {
        Some(r) if WarpRole::ALL.iter().all(|&o| o == r || !readers.on(o)) => Crossing::SameRole,
        _ => Crossing::CrossRole,
    }
}

/// Each counter's barrier class: the widest crossing of its edges, `BarrierClass::crossing` of
/// it. A counter no step waits on takes its tiles' scope: a grid counter.
pub fn counter_classes(mega: &BuiltMega, ops: TileOpsOf) -> Vec<BarrierClass> {
    let lanes = lanes_of(mega);
    let mut widest = vec![Crossing::SameRole; mega.counters.len()];
    let mut waited = vec![false; mega.counters.len()];
    for (sm, stream) in mega.streams.iter().enumerate() {
        for e in stream {
            let reader = step_of(mega, e.step);
            for &w in &reader.waits {
                let w = &mega.steps[w as usize];
                let placed = placement(mega, w.step, lanes);
                let c = crossing(ops, &placed, w, reader, sm, e.lane as usize);
                let at = w.arrives.expect("a waited step has a counter") as usize;
                widest[at] = widest[at].max(c);
                waited[at] = true;
            }
        }
    }
    (widest.into_iter().zip(waited))
        .map(|(c, waited)| match waited {
            true => BarrierClass::crossing(c),
            false => BarrierClass::crossing(Crossing::CrossSm),
        })
        .collect()
}

fn lanes_of(mega: &BuiltMega) -> usize {
    (mega.steps.iter())
        .map(|s| s.template.lanes().get())
        .min()
        .unwrap_or(1) as usize
}

fn step_of(mega: &BuiltMega, step: u32) -> &BuiltStep {
    (mega.steps.iter())
        .find(|s| s.step == step)
        .expect("a stream names only its segment's steps")
}

/// The device ops a template's tile runs: `Template::tile_ops`, the inserter's and the check's
/// one source of them. A parameter so a fixture can state a template no port has written yet (a
/// TMA store's, rule 3's).
pub type TileOpsOf = fn(Template) -> TileOps;

/// Each SM's lanes' synced programs: the inserter, under the templates' own ops.
pub fn insert(mega: &BuiltMega) -> Result<Vec<Vec<Vec<SyncOp>>>, SyncError> {
    insert_with(mega, Template::tile_ops)
}

/// [`insert`] under the tile ops `ops`.
pub fn insert_with(mega: &BuiltMega, ops: TileOpsOf) -> Result<Vec<Vec<Vec<SyncOp>>>, SyncError> {
    let lanes = lanes_of(mega);
    let classes = counter_classes(mega, ops);
    let programs: Vec<Vec<Vec<SyncOp>>> = (mega.streams.iter())
        .map(|stream| {
            (0..lanes as u32)
                .map(|lane| lane_program(mega, ops, &classes, stream, lane))
                .collect()
        })
        .collect();
    check_with(mega, &programs, ops)?;
    Ok(programs)
}

/// One lane's synced program over its SM's `stream`.
fn lane_program(
    mega: &BuiltMega,
    ops_of: TileOpsOf,
    classes: &[BarrierClass],
    stream: &[Entry],
    lane: u32,
) -> Vec<SyncOp> {
    let mut ops = Vec::new();
    let mut acquired: Vec<(WarpRole, u32)> = Vec::new();
    let mut ring = 0u32;
    for (n, e) in stream.iter().enumerate().filter(|(_, e)| e.lane == lane) {
        let s = step_of(mega, e.step);
        let tile = ops_of(s.template);
        let waits_from = ops.len();
        for &w in &s.waits {
            let counter = (mega.steps[w as usize].arrives).expect("a waited step has a counter");
            let class = classes[counter as usize];
            // A wait on a lane's own role's store is program order: no op.
            if class == BarrierClass::Named {
                continue;
            }
            for role in WarpRole::ALL.into_iter().filter(|&r| tile.on(r)) {
                if acquired.contains(&(role, counter)) {
                    continue;
                }
                acquired.push((role, counter));
                ops.push(SyncOp::Wait {
                    role,
                    counter,
                    class,
                });
                let loads = (tile.ops()).any(|o| o == DeviceOp::TmaLoad && o.role() == role);
                if class == BarrierClass::GridCounter && loads {
                    ops.push(SyncOp::FenceProxyAsync { role });
                }
            }
        }
        let loader = DeviceOp::TmaLoad.role();
        let loader_waits = (ops[waits_from..].iter())
            .any(|op| matches!(*op, SyncOp::Wait { role, .. } if role == loader));
        if tile.preloads && loader_waits {
            ops.insert(
                waits_from,
                SyncOp::Preload {
                    entry: n as u32,
                    ring_base: ring,
                    loads: preload_loads(s.stages),
                },
            );
        }
        ops.push(SyncOp::Play {
            entry: n as u32,
            ring_base: ring,
        });
        ring += e.count * s.stages;
        let Some(counter) = s.arrives else { continue };
        let role = tile.storer().expect("a template stores its tile");
        if tile.runs(DeviceOp::TmaStore) {
            ops.push(SyncOp::DrainStores { role });
        }
        ops.push(SyncOp::Arrive {
            role,
            counter,
            count: e.count,
            class: classes[counter as usize],
        });
    }
    ops
}

/// The loads a preload of a tile of `stages` stages issues: its first stages the ring holds.
pub const fn preload_loads(stages: u32) -> u32 {
    if stages < RING_STAGES {
        stages
    } else {
        RING_STAGES
    }
}

/// The law over a segment's synced programs (`programs[sm][lane]`): each lane plays each of its
/// entries once in stream order, at the ring index its earlier entries' stages sum to; every wait
/// of a step it plays is acquired on every reading role before the play (unless program order on
/// one role carries it), fenced before a cross-SM TMA load; a preload is of the next play's first
/// loads ([`preload_loads`]), only waits and fences between them; every play is released by its storer
/// with its tile count, drained first after a TMA store; every counter takes its target's
/// arrivals; and every op on a counter takes the counter's class.
pub fn check(mega: &BuiltMega, programs: &[Vec<Vec<SyncOp>>]) -> Result<(), SyncError> {
    check_with(mega, programs, Template::tile_ops)
}

/// [`check`] under the tile ops `ops`.
pub fn check_with(
    mega: &BuiltMega,
    programs: &[Vec<Vec<SyncOp>>],
    ops_of: TileOpsOf,
) -> Result<(), SyncError> {
    for s in &mega.steps {
        if s.waits
            .iter()
            .any(|&w| mega.steps[w as usize].arrives.is_none())
        {
            return Err(SyncError::NoCounter { step: s.step });
        }
    }
    let classes = counter_classes(mega, ops_of);
    let mut arrivals = vec![0u32; mega.counters.len()];
    for (sm, (stream, lanes)) in mega.streams.iter().zip(programs).enumerate() {
        let sm = sm as u32;
        for (lane, ops) in lanes.iter().enumerate() {
            let lane = lane as u32;
            let entries: Vec<(usize, &Entry)> = (stream.iter().enumerate())
                .filter(|(_, e)| e.lane == lane)
                .collect();
            let plays: Vec<(usize, u32, u32)> = (ops.iter().enumerate())
                .filter_map(|(i, op)| match *op {
                    SyncOp::Play { entry, ring_base } => Some((i, entry, ring_base)),
                    _ => None,
                })
                .collect();
            for (i, op) in ops.iter().enumerate() {
                let SyncOp::Preload {
                    entry,
                    ring_base,
                    loads,
                } = *op
                else {
                    continue;
                };
                let bad = SyncError::Preload { sm, lane, entry };
                let next = (ops[i + 1..].iter())
                    .find(|op| !matches!(op, SyncOp::Wait { .. } | SyncOp::FenceProxyAsync { .. }));
                if next != Some(&SyncOp::Play { entry, ring_base }) {
                    return Err(bad);
                }
                let s = (stream.get(entry as usize)).map(|e| step_of(mega, e.step));
                match s {
                    Some(s) if ops_of(s.template).preloads && loads == preload_loads(s.stages) => {}
                    _ => return Err(bad),
                }
            }
            let order: Vec<u32> = plays.iter().map(|&(_, e, _)| e).collect();
            let want: Vec<u32> = entries.iter().map(|&(n, _)| n as u32).collect();
            if order != want {
                return Err(SyncError::Plays { sm, lane });
            }
            let mut ring = 0;
            for (p, &(at, entry, ring_base)) in plays.iter().enumerate() {
                let e = &stream[entry as usize];
                let s = step_of(mega, e.step);
                let tile = ops_of(s.template);
                if ring_base != ring {
                    return Err(SyncError::Ring { sm, lane, entry });
                }
                ring += e.count * s.stages;
                let before = &ops[..at];
                for &w in &s.waits {
                    let counter = (mega.steps[w as usize].arrives).expect("checked above");
                    let class = classes[counter as usize];
                    if class == BarrierClass::Named {
                        continue;
                    }
                    for role in WarpRole::ALL.into_iter().filter(|&r| tile.on(r)) {
                        let acquire = (before.iter()).rposition(|op| {
                            matches!(*op, SyncOp::Wait { role: r, counter: c, .. }
                                if r == role && c == counter)
                        });
                        let Some(acquire) = acquire else {
                            return Err(SyncError::NoAcquire {
                                sm,
                                lane,
                                step: e.step,
                                counter,
                            });
                        };
                        let loads =
                            (tile.ops()).any(|o| o == DeviceOp::TmaLoad && o.role() == role);
                        let fenced = before[acquire..].contains(&SyncOp::FenceProxyAsync { role });
                        if class == BarrierClass::GridCounter && loads && !fenced {
                            return Err(SyncError::NoProxyFence {
                                sm,
                                lane,
                                step: e.step,
                            });
                        }
                    }
                }
                // The release: the next arrive before the next play, on the step's counter; none
                // for a step no step waits on.
                let end = plays.get(p + 1).map_or(ops.len(), |&(i, _, _)| i);
                let after = &ops[at + 1..end];
                let Some(arrives) = s.arrives else {
                    if after.iter().any(|op| matches!(op, SyncOp::Arrive { .. })) {
                        return Err(SyncError::DeadRelease {
                            sm,
                            lane,
                            step: e.step,
                        });
                    }
                    continue;
                };
                let role = tile.storer().expect("a template stores its tile");
                let release = (after.iter()).position(|op| {
                    matches!(*op, SyncOp::Arrive { role: r, counter, count, .. }
                        if r == role && counter == arrives && count == e.count)
                });
                let Some(release) = release else {
                    return Err(SyncError::Unreleased {
                        sm,
                        lane,
                        step: e.step,
                    });
                };
                if tile.runs(DeviceOp::TmaStore)
                    && !after[..release].contains(&SyncOp::DrainStores { role })
                {
                    return Err(SyncError::Undrained {
                        sm,
                        lane,
                        step: e.step,
                    });
                }
            }
            for op in ops {
                match *op {
                    SyncOp::Arrive {
                        counter,
                        count,
                        class,
                        ..
                    } => {
                        if class != classes[counter as usize] {
                            return Err(SyncError::Class { counter });
                        }
                        arrivals[counter as usize] += count;
                    }
                    SyncOp::Wait { counter, class, .. } if class != classes[counter as usize] => {
                        return Err(SyncError::Class { counter });
                    }
                    _ => {}
                }
            }
        }
    }
    for (c, (counter, &got)) in mega.counters.iter().zip(&arrivals).enumerate() {
        if got != counter.arrivals {
            return Err(SyncError::Arrivals {
                counter: c as u32,
                arrivals: got,
                target: counter.arrivals,
            });
        }
    }
    Ok(())
}
