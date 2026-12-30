// SPDX-License-Identifier: Apache-2.0
//! THE TARGET'S DEVICE FACTS, DECLARED (#15 B4, #62 §1).
//!
//! The megakernel's passes (#62) take the device as input: its SM count, its shared memory per
//! block, its register file, how its warps split into roles, and which barrier crosses which
//! scope. These are declared here once, as consts, each a type its consumers read and never
//! re-derive. [`H100_SXM`] is the one device the tapes are built for.
//!
//! The device is not known at expansion, so it is the one fact checked at run time:
//! [`MachineFacts::admits`] compares a device's attributes with the declared facts once, when
//! the runtime opens it, before any launch. Without that check a 132-CTA cooperative kernel
//! deadlocks on a 114-SM card instead of failing.
//!
//! Every other relation between the facts is a compile-time check, at the `const` that builds
//! them: a role split that overflows the register file does not compile.

use core::fmt;

/// One device's resources, as the passes and the boot check read them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MachineFacts {
    /// The compute capability the kernels are built for (`sm_90a`: 9.0).
    pub compute_capability: (u32, u32),
    /// Streaming multiprocessors: the megakernel's grid, one CTA on each.
    pub sms: u32,
    /// Threads in a warp.
    pub warp_threads: u32,
    /// The most threads one CTA can have.
    pub max_threads_per_block: u32,
    /// The most threads resident on one SM.
    pub max_threads_per_sm: u32,
    /// 32-bit registers on one SM: the budget the warp roles split.
    pub regs_per_sm: u32,
    /// The most dynamic shared memory one CTA can opt into, in bytes (TK's `MAX_SHARED_MEMORY`).
    pub smem_per_block: u32,
    /// Hardware named barriers per CTA (`bar.sync` ids 0..16; id 0 is `__syncthreads`').
    pub named_barriers: u32,
}

/// The H100 SXM: what every tape is built for and the boot check admits.
pub const H100_SXM: MachineFacts = MachineFacts {
    compute_capability: (9, 0),
    sms: 132,
    warp_threads: 32,
    max_threads_per_block: 1024,
    max_threads_per_sm: 2048,
    regs_per_sm: 65_536,
    smem_per_block: 227 * 1024,
    named_barriers: 16,
};

/// A warp speciality: the colour a warp-colouring pass (#62 §3) gives an instruction, and the
/// executor's dispatch on `warpid`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WarpRole {
    /// Issues the TMA loads into a template's input ring.
    Producer,
    /// Runs the WGMMAs and the epilogue, and stores the outputs.
    Consumer,
}

impl WarpRole {
    /// Every role, in executor order: warps `0..` go to the first role, then the next.
    pub const ALL: [Self; 2] = [Self::Producer, Self::Consumer];

    /// This role's index in [`Self::ALL`] and in [`WarpSpecFacts`]' table.
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// One role's share of a CTA: its warps and the registers each of its threads holds after
/// `setmaxnreg`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoleFacts {
    /// Warps in the role: a whole number of warpgroups, since `setmaxnreg` acts on a warpgroup.
    pub warps: u32,
    /// Registers per thread after the role's `setmaxnreg`: 24 to 256, a multiple of 8.
    pub regs: u32,
}

/// How the executor's CTA splits into warp roles (#15 stage 5): the colour capacities the
/// warp-colouring pass schedules under and the `setmaxnreg` split the executor issues.
///
/// Built only by [`WarpSpecFacts::new`], which checks the split against a [`MachineFacts`] in
/// `const` evaluation, so an inconsistent split is a compile error at the `const` that names it.
///
/// Two consumer warpgroups at 256 registers and a producer at 40 overflow the register file:
///
/// ```compile_fail
/// use scratchy_target_cuda_facts::machine::{H100_SXM, RoleFacts, WarpSpecFacts};
/// const OVER: WarpSpecFacts = WarpSpecFacts::new(
///     [RoleFacts { warps: 4, regs: 40 }, RoleFacts { warps: 8, regs: 256 }],
///     &H100_SXM,
/// );
/// ```
///
/// A role of 6 warps is not a whole number of warpgroups:
///
/// ```compile_fail
/// use scratchy_target_cuda_facts::machine::{H100_SXM, RoleFacts, WarpSpecFacts};
/// const HALF: WarpSpecFacts = WarpSpecFacts::new(
///     [RoleFacts { warps: 4, regs: 40 }, RoleFacts { warps: 6, regs: 232 }],
///     &H100_SXM,
/// );
/// ```
///
/// A producer at 48 beside two consumer warpgroups at 232 fits the SM's file (65,536) but not the
/// CTA's launch allocation (384 threads at 168, 64,512), so the consumers' increase would wait
/// forever:
///
/// ```compile_fail
/// use scratchy_target_cuda_facts::machine::{H100_SXM, RoleFacts, WarpSpecFacts};
/// const HANG: WarpSpecFacts = WarpSpecFacts::new(
///     [RoleFacts { warps: 4, regs: 48 }, RoleFacts { warps: 8, regs: 232 }],
///     &H100_SXM,
/// );
/// ```
///
/// The H100's split compiles:
///
/// ```
/// use scratchy_target_cuda_facts::machine::{H100_SXM, RoleFacts, WarpSpecFacts};
/// const SPLIT: WarpSpecFacts = WarpSpecFacts::new(
///     [RoleFacts { warps: 4, regs: 40 }, RoleFacts { warps: 8, regs: 232 }],
///     &H100_SXM,
/// );
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WarpSpecFacts {
    roles: [RoleFacts; WarpRole::ALL.len()],
}

/// Threads per warpgroup, the unit `setmaxnreg` acts on.
const WARPGROUP_WARPS: u32 = 4;

impl WarpSpecFacts {
    /// The split `roles` (indexed by [`WarpRole::index`]) on `machine`.
    ///
    /// # Panics
    ///
    /// In `const` evaluation, so at compile time, when the split does not fit `machine`:
    /// a role that is not a whole number of warpgroups or has no warps, a register count
    /// `setmaxnreg` cannot set, more threads than a CTA holds, a launch register count the
    /// producers cannot decrease from or the consumers increase from, or more registers than the
    /// SM has or the CTA launches with (`setmaxnreg` only moves registers within the CTA).
    pub const fn new(roles: [RoleFacts; WarpRole::ALL.len()], machine: &MachineFacts) -> Self {
        let mut warps = 0;
        let mut regs = 0;
        let mut i = 0;
        while i < roles.len() {
            let r = roles[i];
            assert!(r.warps > 0, "a warp role has no warps");
            assert!(
                r.warps.is_multiple_of(WARPGROUP_WARPS),
                "a warp role is not a whole number of warpgroups (setmaxnreg acts on a warpgroup)"
            );
            assert!(
                r.regs >= 24 && r.regs <= 256 && r.regs.is_multiple_of(8),
                "setmaxnreg sets 24 to 256 registers, a multiple of 8"
            );
            warps += r.warps;
            regs += r.warps * machine.warp_threads * r.regs;
            i += 1;
        }
        let threads = warps * machine.warp_threads;
        assert!(
            threads <= machine.max_threads_per_block,
            "the warp roles exceed a CTA's threads"
        );
        assert!(
            regs <= machine.regs_per_sm,
            "the warp roles' registers exceed the SM's register file"
        );
        let launch = Self::launch_regs_of(threads, machine);
        // `setmaxnreg.inc` takes only what the CTA's `setmaxnreg.dec`s gave back to its pool: the
        // roles fit the CTA's launch allocation, not the SM's file (past it the increase never
        // returns, and the launch hangs).
        assert!(
            regs <= threads * launch,
            "the warp roles' registers exceed the CTA's launch allocation, which `setmaxnreg` \
             redistributes"
        );
        assert!(
            roles[WarpRole::Producer.index()].regs <= launch,
            "the producers cannot setmaxnreg.dec below the launch register count"
        );
        assert!(
            roles[WarpRole::Consumer.index()].regs >= launch,
            "the consumers cannot setmaxnreg.inc above the launch register count"
        );
        Self { roles }
    }

    /// The registers per thread a `__launch_bounds__(threads, 1)` kernel starts with: the
    /// register file over the CTA's threads, rounded down to the allocation unit of 8.
    const fn launch_regs_of(threads: u32, machine: &MachineFacts) -> u32 {
        let even = machine.regs_per_sm / threads;
        let even = even - even % 8;
        if even > 255 { 255 - 255 % 8 } else { even }
    }

    /// One role's share.
    pub const fn role(&self, role: WarpRole) -> RoleFacts {
        self.roles[role.index()]
    }

    /// The executor CTA's warps.
    pub const fn warps(&self) -> u32 {
        let mut warps = 0;
        let mut i = 0;
        while i < self.roles.len() {
            warps += self.roles[i].warps;
            i += 1;
        }
        warps
    }

    /// The executor CTA's threads on `machine`.
    pub const fn threads(&self, machine: &MachineFacts) -> u32 {
        self.warps() * machine.warp_threads
    }

    /// The registers per thread the executor launches with, before any role's `setmaxnreg`.
    pub const fn launch_regs(&self, machine: &MachineFacts) -> u32 {
        Self::launch_regs_of(self.threads(machine), machine)
    }

    /// The first warp of `role`: roles take consecutive warps in [`WarpRole::ALL`] order.
    pub const fn first_warp(&self, role: WarpRole) -> u32 {
        let mut warp = 0;
        let mut i = 0;
        while i < role.index() {
            warp += self.roles[i].warps;
            i += 1;
        }
        warp
    }
}

/// The executor's split on the H100: TK's interpreter shape (`prototype/interpreter/`), one
/// producer warpgroup and two consumer warpgroups, inside the CTA's launch allocation
/// (`4 · 32 · 48 + 8 · 32 · 224 ≤ 384 · 168`). The producers take 48, past the lcf GEMMs' 40: the
/// folded expert down's issue (a pick's expert and its act row's offsets beside the ring's) spills
/// at 40. The consumers take 224, which their epilogues fit unspilled (`build.rs`'s gate).
pub const H100_WARP_SPEC: WarpSpecFacts = WarpSpecFacts::new(
    [
        RoleFacts { warps: 4, regs: 48 },
        RoleFacts {
            warps: 8,
            regs: 224,
        },
    ],
    &H100_SXM,
);

/// What a dependency between two instructions crosses: the input of [`BarrierClass::crossing`],
/// the one law that picks a barrier (#15 stage 6). Ordered narrowest first, so a barrier shared by
/// several dependencies takes the widest of their crossings (`max`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Crossing {
    /// The same warp role on the same SM.
    SameRole,
    /// Two warp roles on the same SM.
    CrossRole,
    /// Two SMs of one GPU.
    CrossSm,
    /// Two GPUs (phase 5).
    CrossGpu,
}

/// The memory scope a barrier class orders at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Scope {
    /// One CTA.
    Cta,
    /// One GPU (`.gpu`).
    Gpu,
    /// The system (`.sys`): peers over NVLink.
    Sys,
}

/// The four barrier classes, one per scope crossed (#15 stage 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BarrierClass {
    /// `bar.arrive`/`bar.sync` on a hardware named barrier: one warp role, one CTA.
    Named,
    /// An mbarrier in shared memory: two warp roles of one CTA, phase-tracked; TMA completes on it.
    Mbarrier,
    /// A counter in global memory, a release-ordered add, then a relaxed poll and an acquire fence,
    /// at gpu scope: two SMs. Not in vendored TK.
    GridCounter,
    /// TK's `signal`/`wait` over a `barrier_t` at sys scope: two GPUs (phase 5).
    PeerFlag,
}

impl BarrierClass {
    /// The barrier a dependency that crosses `crossing` takes: the one place that law lives.
    pub const fn crossing(crossing: Crossing) -> Self {
        match crossing {
            Crossing::SameRole => Self::Named,
            Crossing::CrossRole => Self::Mbarrier,
            Crossing::CrossSm => Self::GridCounter,
            Crossing::CrossGpu => Self::PeerFlag,
        }
    }

    /// The scope this class orders memory at.
    pub const fn scope(self) -> Scope {
        match self {
            Self::Named | Self::Mbarrier => Scope::Cta,
            Self::GridCounter => Scope::Gpu,
            Self::PeerFlag => Scope::Sys,
        }
    }
}

/// A device's attributes as the driver reports them: what [`MachineFacts::admits`] reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceAttrs {
    pub compute_capability: (u32, u32),
    pub sms: u32,
    pub max_threads_per_sm: u32,
    pub regs_per_sm: u32,
    pub smem_per_block: u32,
    pub cooperative_launch: bool,
}

/// The first declared fact a device does not meet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMismatch {
    /// The device is not the compute capability the kernels are built for.
    ComputeCapability {
        declared: (u32, u32),
        device: (u32, u32),
    },
    /// A count that must match exactly, or a capacity the device falls short of.
    Fact {
        fact: &'static str,
        declared: u32,
        device: u32,
    },
    /// The device cannot launch cooperatively, the megakernel's launch.
    NoCooperativeLaunch,
}

impl fmt::Display for DeviceMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ComputeCapability { declared, device } => write!(
                f,
                "the device is compute capability {}.{}, the kernels are built for {}.{}",
                device.0, device.1, declared.0, declared.1
            ),
            Self::Fact {
                fact,
                declared,
                device,
            } => write!(
                f,
                "the device has {device} {fact}, the target declares {declared}"
            ),
            Self::NoCooperativeLaunch => write!(f, "the device cannot launch cooperatively"),
        }
    }
}

impl core::error::Error for DeviceMismatch {}

impl MachineFacts {
    /// Whether `device` is this machine. The SM count and the compute capability must match
    /// exactly: the per-SM streams are built for one CTA on each of [`Self::sms`] SMs, so a card
    /// with fewer deadlocks and one with more runs a schedule built for another machine. The
    /// capacities (threads, registers, shared memory) must be at least the declared ones, and the
    /// device must launch cooperatively.
    pub fn admits(&self, device: &DeviceAttrs) -> Result<(), DeviceMismatch> {
        if device.compute_capability != self.compute_capability {
            return Err(DeviceMismatch::ComputeCapability {
                declared: self.compute_capability,
                device: device.compute_capability,
            });
        }
        if device.sms != self.sms {
            return Err(DeviceMismatch::Fact {
                fact: "SMs",
                declared: self.sms,
                device: device.sms,
            });
        }
        let capacities = [
            (
                "threads per SM",
                self.max_threads_per_sm,
                device.max_threads_per_sm,
            ),
            ("registers per SM", self.regs_per_sm, device.regs_per_sm),
            (
                "bytes of opt-in shared memory per block",
                self.smem_per_block,
                device.smem_per_block,
            ),
        ];
        for (fact, declared, device) in capacities {
            if device < declared {
                return Err(DeviceMismatch::Fact {
                    fact,
                    declared,
                    device,
                });
            }
        }
        match device.cooperative_launch {
            true => Ok(()),
            false => Err(DeviceMismatch::NoCooperativeLaunch),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the driver reports for an H100 SXM.
    const H100_ATTRS: DeviceAttrs = DeviceAttrs {
        compute_capability: (9, 0),
        sms: 132,
        max_threads_per_sm: 2048,
        regs_per_sm: 65_536,
        smem_per_block: 232_448,
        cooperative_launch: true,
    };

    #[test]
    fn the_h100_is_admitted() {
        assert_eq!(H100_SXM.admits(&H100_ATTRS), Ok(()));
    }

    #[test]
    fn a_114_sm_card_is_refused_by_its_sm_count() {
        let pcie = DeviceAttrs {
            sms: 114,
            ..H100_ATTRS
        };
        assert_eq!(
            H100_SXM.admits(&pcie),
            Err(DeviceMismatch::Fact {
                fact: "SMs",
                declared: 132,
                device: 114
            })
        );
        let more = DeviceAttrs {
            sms: 144,
            ..H100_ATTRS
        };
        assert!(H100_SXM.admits(&more).is_err());
    }

    #[test]
    fn another_architecture_is_refused_by_its_compute_capability() {
        let a100 = DeviceAttrs {
            compute_capability: (8, 0),
            sms: 108,
            ..H100_ATTRS
        };
        assert_eq!(
            H100_SXM.admits(&a100),
            Err(DeviceMismatch::ComputeCapability {
                declared: (9, 0),
                device: (8, 0)
            })
        );
    }

    #[test]
    fn a_short_capacity_is_refused_and_a_larger_one_admitted() {
        let short = DeviceAttrs {
            smem_per_block: 228 * 1024 - 4096,
            ..H100_ATTRS
        };
        assert!(matches!(
            H100_SXM.admits(&short),
            Err(DeviceMismatch::Fact { fact, .. }) if fact.contains("shared memory")
        ));
        let fewer_regs = DeviceAttrs {
            regs_per_sm: 32_768,
            ..H100_ATTRS
        };
        assert!(matches!(
            H100_SXM.admits(&fewer_regs),
            Err(DeviceMismatch::Fact {
                fact: "registers per SM",
                ..
            })
        ));
        let larger = DeviceAttrs {
            smem_per_block: 256 * 1024,
            ..H100_ATTRS
        };
        assert_eq!(H100_SXM.admits(&larger), Ok(()));
    }

    #[test]
    fn a_device_without_cooperative_launch_is_refused() {
        let no_coop = DeviceAttrs {
            cooperative_launch: false,
            ..H100_ATTRS
        };
        assert_eq!(
            H100_SXM.admits(&no_coop),
            Err(DeviceMismatch::NoCooperativeLaunch)
        );
    }

    #[test]
    fn the_h100_split_is_tks_interpreter_shape() {
        let spec = H100_WARP_SPEC;
        assert_eq!(spec.warps(), 12);
        assert_eq!(spec.threads(&H100_SXM), 384);
        assert_eq!(spec.launch_regs(&H100_SXM), 168);
        assert_eq!(spec.first_warp(WarpRole::Producer), 0);
        assert_eq!(spec.first_warp(WarpRole::Consumer), 4);
        assert_eq!(spec.role(WarpRole::Producer).regs, 48);
        assert_eq!(spec.role(WarpRole::Consumer).regs, 224);
    }

    #[test]
    fn each_crossing_takes_its_scopes_barrier() {
        let cases = [
            (Crossing::SameRole, BarrierClass::Named, Scope::Cta),
            (Crossing::CrossRole, BarrierClass::Mbarrier, Scope::Cta),
            (Crossing::CrossSm, BarrierClass::GridCounter, Scope::Gpu),
            (Crossing::CrossGpu, BarrierClass::PeerFlag, Scope::Sys),
        ];
        for (crossing, class, scope) in cases {
            assert_eq!(BarrierClass::crossing(crossing), class);
            assert_eq!(class.scope(), scope);
        }
    }
}
