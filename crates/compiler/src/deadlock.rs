// SPDX-License-Identifier: Apache-2.0
//! STAGE 7: THE DEADLOCK CHECK (#66, #62 §5, #15 stage 7, B4), AT EXPANSION. A HARD GATE.
//!
//! A megakernel segment's synced programs (stage 6) deadlock or they do not, and every fact that
//! decides which is known at expansion: so a program that would hang does not compile. The check
//! proves five properties of the segment, each with a near-miss fixture it refuses
//! (`tests/deadlock.rs`), and names the property it refused by:
//!
//! 1. **Program order.** Each executor — each role of each lane of each SM, its own warps — runs
//!    its ops in order and blocks only at a wait. [`check`] plays every executor at once, each
//!    as far as its next wait allows, to a fixed point; an executor left blocked is a deadlock,
//!    named with what it waits on. Cycle-freedom alone is not enough: a wait can be acyclic and
//!    still never reach its count.
//! 2. **Ring capacity.** A lane's producer writes load `j` into stage `j % STAGES` only after its
//!    consumer released load `j - STAGES` (`Ring::refill_phase`'s edge), a preload's weight box
//!    ([`SyncOp::Preload`]) as its load. The play models each
//!    load: the producer runs at most `STAGES` loads ahead of the consumer, and a consumer op that
//!    reads a whole tile's loads at once (a per-tile ring read) holds them all before it releases
//!    any. A lane whose producer and consumer both stop on their own ring is refused by this
//!    property: its tile needs more stages than the ring holds.
//! 3. **Co-residency.** Every SM's CTA runs at once: the program has one stream and one lane
//!    program per SM ([`PROGRAM_SMS`]), the launch is cooperative (it errors instead of hanging
//!    when the grid does not fit, the boot check's backstop), and a lane's template fits the SM
//!    (`template::Lanes`, a compile-time fact). The play assumes nothing more.
//! 4. **Phase aliasing.** An mbarrier tells a waiter only its phase's parity: a waiter two phases
//!    behind its barrier's arrivals reads the parity it waits for and passes early. The play holds
//!    every ring stage's waits within one phase of its arrivals: a producer at most one phase ahead
//!    of its consumer's release, and a consumer never waiting on a load its producer is a phase
//!    past. A [`SyncOp::Play`]'s ring index is what the parities are derived from.
//! 5. **Counter wrap.** A counter is never reset ([`Target`]'s modular compare): every counter's
//!    arrivals in one launch stay within [`Target::MAX_LEAD`], so no waiter is ever half the
//!    circle behind.

use scratchy_target_cuda::counter::Target;
use scratchy_target_cuda::machine::WarpRole;
use scratchy_target_cuda::program::{DeviceOp, PROGRAM_SMS, SyncOp, Template, TileOps};

use crate::sm_assign::BuiltMega;

/// Which of the five properties a segment broke, and where.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Deadlock {
    /// Property 1: executors left blocked once none can move. Each is `(sm, lane, role, why)`.
    ProgramOrder {
        blocked: Vec<(u32, u32, WarpRole, Blocked)>,
    },
    /// Property 2: a lane's producer would overwrite a stage its consumer has not released.
    RingCapacity { sm: u32, lane: u32, load: u32 },
    /// Property 3: the program is not one CTA's work per SM, or its lanes do not fit one.
    CoResidency { sms: usize },
    /// Property 4: a ring wait would read a barrier two phases past it.
    PhaseAliasing { sm: u32, lane: u32, load: u32 },
    /// Property 5: a counter runs further in one launch than its compare can tell apart.
    CounterWrap { counter: u32, arrivals: u64 },
}

/// What a blocked executor waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blocked {
    /// A counter's arrivals: it has `have` of `need`.
    Counter { counter: u32, have: u32, need: u32 },
    /// Its lane's ring: the other role's load `load`.
    Ring { load: u32 },
}

impl std::fmt::Display for Deadlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ProgramOrder { blocked } => {
                write!(
                    f,
                    "property 1 (program order): {} executors never finish",
                    blocked.len()
                )?;
                for (sm, lane, role, why) in blocked.iter().take(4) {
                    write!(f, "; SM {sm} lane {lane} {role:?} waits on {why:?}")?;
                }
                Ok(())
            }
            Self::RingCapacity { sm, lane, load } => write!(
                f,
                "property 2 (ring capacity): SM {sm} lane {lane}'s load {load} overwrites a stage \
                 not yet released"
            ),
            Self::CoResidency { sms } => write!(
                f,
                "property 3 (co-residency): {sms} SMs' programs, not one CTA on each of \
                 {PROGRAM_SMS}"
            ),
            Self::PhaseAliasing { sm, lane, load } => write!(
                f,
                "property 4 (phase aliasing): SM {sm} lane {lane}'s wait on load {load} is two \
                 phases behind its barrier"
            ),
            Self::CounterWrap { counter, arrivals } => write!(
                f,
                "property 5 (counter wrap): counter {counter} takes {arrivals} arrivals a launch, \
                 past the {} its compare holds",
                Target::MAX_LEAD
            ),
        }
    }
}

/// One step of an executor's program, as the play runs it.
#[derive(Clone, Copy, Debug)]
enum Act {
    /// Wait for counter `counter` to reach `need` arrivals.
    Wait { counter: u32, need: u32 },
    /// Add `count` arrivals to counter `counter`.
    Arrive { counter: u32, count: u32 },
    /// The producer's load `load` into its ring stage.
    Load { load: u32 },
    /// The producer's preload of load `load`'s weight box into its ring stage: the stage's
    /// refill, its load still to come (its arrival the play's).
    Reserve { load: u32 },
    /// The consumer's use and release of load `load`.
    Use { load: u32 },
    /// A use of loads `first .. end` at once, released together.
    UseAll { first: u32, end: u32 },
}

/// The ring a lane's template plays through: its stages.
pub type StagesOf = fn(Template) -> u32;

/// A template's ring stages, as its type declares them; a template with no ring plays none of
/// its loads, so its lane's ring is the lane's (`executor::RING_STAGES`) whatever it says.
pub fn template_stages(t: Template) -> u32 {
    t.shape()
        .map_or(scratchy_target_cuda::executor::RING_STAGES, |s| s.stages)
}

/// The deadlock check over a segment, under the templates' declared ops and rings.
pub fn check(mega: &BuiltMega) -> Result<(), Deadlock> {
    check_with(mega, &mega.lanes, Template::tile_ops, template_stages)
}

/// [`check`] over `programs` (`programs[sm][lane]`), under the tile ops `ops` and the ring stages
/// `stages`: parameters so a fixture can state a near-miss no template has.
pub fn check_with(
    mega: &BuiltMega,
    programs: &[Vec<Vec<SyncOp>>],
    ops: fn(Template) -> TileOps,
    stages: StagesOf,
) -> Result<(), Deadlock> {
    // Property 3.
    if programs.len() != PROGRAM_SMS || mega.streams.len() != PROGRAM_SMS {
        return Err(Deadlock::CoResidency {
            sms: programs.len().min(mega.streams.len()),
        });
    }
    // Property 5: one launch's arrivals on each counter, against the compare's lead.
    let mut launch = vec![0u64; mega.counters.len()];
    for op in programs.iter().flatten().flatten() {
        if let SyncOp::Arrive { counter, count, .. } = *op {
            launch[counter as usize] += u64::from(count);
        }
    }
    for (c, &arrivals) in launch.iter().enumerate() {
        if arrivals > u64::from(Target::MAX_LEAD) {
            return Err(Deadlock::CounterWrap {
                counter: c as u32,
                arrivals,
            });
        }
    }
    // Each executor's acts: per SM, per lane, per role.
    let roles = WarpRole::ALL.len();
    let mut execs: Vec<Exec> = Vec::new();
    let mut rings: Vec<RingState> = Vec::new();
    for (sm, (stream, lanes)) in mega.streams.iter().zip(programs).enumerate() {
        for (lane, prog) in lanes.iter().enumerate() {
            let ring = rings.len();
            let mut depth = None;
            let mut acts: Vec<Vec<Act>> = vec![Vec::new(); roles];
            for op in prog {
                match *op {
                    SyncOp::Wait { role, counter, .. } => acts[role.index()].push(Act::Wait {
                        counter,
                        need: mega.counters[counter as usize].arrivals,
                    }),
                    SyncOp::Arrive {
                        role,
                        counter,
                        count,
                        ..
                    } => acts[role.index()].push(Act::Arrive { counter, count }),
                    SyncOp::Play { entry, ring_base } => {
                        let e = stream[entry as usize];
                        let s = (mega.steps.iter())
                            .find(|s| s.step == e.step)
                            .expect("a stream names its segment's steps");
                        let tile = ops(s.template);
                        depth.get_or_insert(stages(s.template));
                        for t in 0..e.count {
                            let base = ring_base + t * s.stages;
                            for role in WarpRole::ALL {
                                let acts = &mut acts[role.index()];
                                for j in base..base + s.stages {
                                    for op in tile.per_stage.iter().filter(|o| o.role() == role) {
                                        match op {
                                            DeviceOp::TmaLoad => acts.push(Act::Load { load: j }),
                                            DeviceOp::Wgmma => acts.push(Act::Use { load: j }),
                                            _ => {}
                                        }
                                    }
                                }
                                for op in tile.per_tile.iter().filter(|o| o.role() == role) {
                                    if *op == DeviceOp::Wgmma {
                                        acts.push(Act::UseAll {
                                            first: base,
                                            end: base + s.stages,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    SyncOp::Preload {
                        ring_base, loads, ..
                    } => {
                        let acts = &mut acts[DeviceOp::TmaLoad.role().index()];
                        acts.extend(
                            (ring_base..ring_base + loads).map(|load| Act::Reserve { load }),
                        );
                    }
                    SyncOp::FenceProxyAsync { .. } | SyncOp::DrainStores { .. } => {}
                }
            }
            rings.push(RingState {
                stages: depth.unwrap_or(1),
                loaded: 0,
                used: 0,
            });
            for (r, acts) in acts.into_iter().enumerate() {
                execs.push(Exec {
                    sm: sm as u32,
                    lane: lane as u32,
                    role: WarpRole::ALL[r],
                    ring,
                    acts,
                    at: 0,
                });
            }
        }
    }
    play(&mut execs, &mut rings, mega.counters.len())
}

/// One executor: a role of a lane of an SM, at its next act.
struct Exec {
    sm: u32,
    lane: u32,
    role: WarpRole,
    ring: usize,
    acts: Vec<Act>,
    at: usize,
}

/// One lane's ring: its stages, the loads its producer issued and the loads its consumer released.
struct RingState {
    stages: u32,
    loaded: u32,
    used: u32,
}

/// Every executor run as far as it can, round after round, to a fixed point.
fn play(execs: &mut [Exec], rings: &mut [RingState], counters: usize) -> Result<(), Deadlock> {
    let mut count = vec![0u32; counters];
    loop {
        let mut moved = false;
        for x in execs.iter_mut() {
            while let Some(&act) = x.acts.get(x.at) {
                let ring = &mut rings[x.ring];
                match act {
                    Act::Wait { counter, need } => {
                        if count[counter as usize] < need {
                            break;
                        }
                    }
                    Act::Arrive { counter, count: n } => count[counter as usize] += n,
                    Act::Load { load } => {
                        if load != ring.loaded {
                            return Err(Deadlock::PhaseAliasing {
                                sm: x.sm,
                                lane: x.lane,
                                load,
                            });
                        }
                        // Property 2: stage `load % STAGES` is free once load `load - STAGES`
                        // is released; property 4: the producer is then at most one phase
                        // ahead of the release it waits on.
                        if load >= ring.stages && ring.used < load - ring.stages + 1 {
                            break;
                        }
                        ring.loaded += 1;
                    }
                    Act::Reserve { load } => {
                        // A stage two phases past its barrier, or a load already issued.
                        if load < ring.loaded || load >= ring.loaded + ring.stages {
                            return Err(Deadlock::PhaseAliasing {
                                sm: x.sm,
                                lane: x.lane,
                                load,
                            });
                        }
                        if load >= ring.stages && ring.used < load - ring.stages + 1 {
                            break;
                        }
                    }
                    Act::Use { load } => {
                        if load != ring.used {
                            return Err(Deadlock::PhaseAliasing {
                                sm: x.sm,
                                lane: x.lane,
                                load,
                            });
                        }
                        if ring.loaded <= load {
                            break;
                        }
                        ring.used += 1;
                    }
                    Act::UseAll { first, end } => {
                        if first != ring.used {
                            return Err(Deadlock::PhaseAliasing {
                                sm: x.sm,
                                lane: x.lane,
                                load: first,
                            });
                        }
                        if ring.loaded < end {
                            break;
                        }
                        ring.used = end;
                    }
                }
                x.at += 1;
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    let blocked: Vec<(u32, u32, WarpRole, Blocked)> = (execs.iter())
        .filter_map(|x| {
            let act = x.acts.get(x.at)?;
            let why = match *act {
                Act::Wait { counter, need } => Blocked::Counter {
                    counter,
                    have: count[counter as usize],
                    need,
                },
                Act::Load { load }
                | Act::Reserve { load }
                | Act::Use { load }
                | Act::UseAll { first: load, .. } => Blocked::Ring { load },
                Act::Arrive { .. } => unreachable!("an arrive never blocks"),
            };
            Some((x.sm, x.lane, x.role, why))
        })
        .collect();
    if blocked.is_empty() {
        return Ok(());
    }
    // A lane whose every executor left stopped on its own ring: the ring is too small for its
    // tile (property 2). Any other stop is a wait no arrival can meet (property 1).
    let on_ring = |sm: u32, lane: u32| {
        let mine: Vec<_> = (blocked.iter())
            .filter(|b| (b.0, b.1) == (sm, lane))
            .collect();
        let roles = execs
            .iter()
            .filter(|x| (x.sm, x.lane) == (sm, lane))
            .count();
        mine.len() == roles && mine.iter().all(|b| matches!(b.3, Blocked::Ring { .. }))
    };
    if let Some(&(sm, lane, _, _)) = blocked.iter().find(|b| on_ring(b.0, b.1)) {
        let load = (blocked.iter())
            .filter(|b| (b.0, b.1, b.2) == (sm, lane, WarpRole::Producer))
            .find_map(|b| match b.3 {
                Blocked::Ring { load } => Some(load),
                Blocked::Counter { .. } => None,
            })
            .unwrap_or(0);
        return Err(Deadlock::RingCapacity { sm, lane, load });
    }
    Err(Deadlock::ProgramOrder { blocked })
}
