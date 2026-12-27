// SPDX-License-Identifier: Apache-2.0
//! A megakernel segment as the executor reads it (#67, `executor`'s ABI): every lane's synced
//! program encoded op for op, the lanes table, and the compile-time refusal of a barrier class
//! the executor does not play. No toolchain and no GPU.

use scratchy_target_cuda::executor::{LANES, OpCode, lane_slot};
use scratchy_target_cuda::machine::{BarrierClass, WarpRole};
use scratchy_target_cuda::program::{PROGRAM_SMS, SyncOp};
use scratchy_target_cuda::step::{CudaStep, GemmBf16};
use scratchy_target_cuda::tape::{ArenaOffset, WeightIx};
use scratchy_target_cuda_compiler::sm_assign::{
    BuiltSegment, ProgramError, playable, program, static_program,
};

const SLOT: u64 = 1 << 16;

fn gemv(a: u64, c: u64, n: u32, k: u32) -> CudaStep {
    CudaStep::GemvTcFp8(GemmBf16 {
        a: ArenaOffset(a * SLOT),
        b: WeightIx(0),
        c: ArenaOffset(c * SLOT),
        m: 1,
        n,
        k,
        residual: None,
    })
}

/// gate → down: a grid counter between them.
fn chain() -> Vec<BuiltSegment> {
    let steps = [gemv(0, 1, 17_408, 5120), gemv(1, 2, 5120, 17_408)];
    program(&steps, &[0, 1]).unwrap()
}

#[test]
fn every_lanes_program_is_encoded_op_for_op() {
    let [m] = static_program(&chain()) else {
        panic!("one segment")
    };
    let (ops, lanes) = m.device_program();
    assert_eq!(lanes.len(), 2 * PROGRAM_SMS * LANES as usize);
    let mut next = 0;
    for (sm, programs) in m.lanes.iter().enumerate() {
        for (lane, program) in programs.iter().enumerate() {
            let slot = lane_slot(sm as u32, lane as u32);
            assert_eq!(lanes[2 * slot], next, "SM {sm} lane {lane}'s first op");
            assert_eq!(lanes[2 * slot + 1] as usize, program.len());
            for (i, op) in program.iter().enumerate() {
                let o = ops[next as usize + i];
                match *op {
                    SyncOp::Wait { role, counter, .. } => {
                        assert_eq!(o.code(), OpCode::Wait as u32);
                        assert_eq!((o.role(), o.a()), (role.index() as u32, counter));
                        assert_eq!(o.b(), m.counters[counter as usize].arrivals);
                    }
                    SyncOp::FenceProxyAsync { role } => {
                        assert_eq!(o.code(), OpCode::FenceProxyAsync as u32);
                        assert_eq!(o.role(), role.index() as u32);
                    }
                    SyncOp::Preload {
                        entry,
                        ring_base,
                        loads,
                    } => {
                        let e = m.streams[sm][entry as usize];
                        assert_eq!(o.code(), OpCode::Preload as u32);
                        assert_eq!(o.role(), WarpRole::Producer.index() as u32);
                        assert_eq!(m.steps[o.a() as usize].step, e.step);
                        assert_eq!((o.b(), o.c(), o.d()), (e.first, loads, ring_base));
                    }
                    SyncOp::Play { entry, ring_base } => {
                        let e = m.streams[sm][entry as usize];
                        assert_eq!(o.code(), OpCode::Play as u32);
                        let preloaded = (program.iter()).find_map(|op| match *op {
                            SyncOp::Preload {
                                entry: p, loads, ..
                            } if p == entry => Some(loads),
                            _ => None,
                        });
                        assert_eq!(o.e(), preloaded.unwrap_or(0));
                        assert_eq!(m.steps[o.a() as usize].step, e.step);
                        assert_eq!((o.b(), o.c(), o.d()), (e.first, e.count, ring_base));
                    }
                    SyncOp::DrainStores { role } => {
                        assert_eq!(o.code(), OpCode::DrainStores as u32);
                        assert_eq!(o.role(), role.index() as u32);
                    }
                    SyncOp::Arrive {
                        role,
                        counter,
                        count,
                        ..
                    } => {
                        assert_eq!(o.code(), OpCode::Arrive as u32);
                        assert_eq!(
                            (o.role(), o.a(), o.b()),
                            (role.index() as u32, counter, count)
                        );
                    }
                }
            }
            next += program.len() as u32;
        }
    }
    assert_eq!(ops.len(), next as usize);
}

#[test]
fn a_counter_of_a_class_the_executor_does_not_play_is_refused() {
    let segments = chain();
    let BuiltSegment::Mega(m) = &segments[0] else {
        panic!("a megakernel segment")
    };
    assert_eq!(
        playable(m),
        Ok(()),
        "grid counters only: the executor plays it"
    );
    for class in [
        BarrierClass::Mbarrier,
        BarrierClass::Named,
        BarrierClass::PeerFlag,
    ] {
        let mut near = m.clone();
        let op = (near.lanes.iter_mut().flatten().flatten())
            .find(|op| matches!(op, SyncOp::Arrive { .. }))
            .unwrap();
        let SyncOp::Arrive {
            counter, class: c, ..
        } = op
        else {
            unreachable!()
        };
        *c = class;
        let counter = *counter;
        assert_eq!(
            playable(&near),
            Err(ProgramError::Unplayable { counter, class })
        );
    }
}
