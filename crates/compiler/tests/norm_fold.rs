// SPDX-License-Identifier: Apache-2.0
//! The one-row norm folded into the tensor-core GEMV that reads its quantization (#85,
//! `canonical::fold_norms`, `CudaStep::NormTcFp8`): the match for each consumer, the bf16 `y` it
//! stores exactly when a later step reads it, and every near-miss, left as it was. Then the folded
//! step as a megakernel step: its template, its tiles, its waits, and the program it does not
//! compile into. No toolchain and no GPU.

use scratchy_target_cuda::program::{Ported, Template};
use scratchy_target_cuda::step::{
    CudaStep, GainConvention, GateUpActBf16, GateUpKernel, GateUpTcFp8, GatedOp, GemmBf16,
    GemmGroupBf16, GemvSplit, GroupMember, NormConsumer, NormKernel, NormTcFp8, QuantRowsFp8,
    RmsNormBf16, RmsNormQuantFp8, norm_fold_takes,
};
use scratchy_target_cuda::tape::{ArenaOffset, ArenaSpan, WeightIx};
use scratchy_target_cuda::template::B8;
use scratchy_target_cuda_compiler::canonical::fold_norms;
use scratchy_target_cuda_compiler::sm_assign::{BuiltSegment, ProgramError, program, template_of};

/// A fixture's arena slots, by number: 64 KiB apart, wider than any operand here.
const SLOT: u64 = 1 << 16;
const X: u64 = 0;
const Y: u64 = 1;
const Q: u64 = 2;
const OUT: u64 = 3;
const RESULT: u64 = 9;

fn at(slot: u64) -> ArenaOffset {
    ArenaOffset(slot * SLOT)
}

/// The tape's result, a slot no fixture step touches.
fn result() -> ArenaSpan {
    ArenaSpan {
        offset: at(RESULT),
        bytes: 2 * 5120,
    }
}

/// The norm of `cols` over `rows` rows of slot `X` into `Y`, its quantization into `Q`.
fn norm_q(rows: u32, cols: u32) -> RmsNormQuantFp8 {
    RmsNormQuantFp8 {
        norm: RmsNormBf16 {
            x: at(X),
            gain: WeightIx(1),
            y: at(Y),
            rows,
            cols,
            eps_bits: 1e-6f32.to_bits(),
            convention: GainConvention::OnePlusScale,
            kernel: NormKernel::Row,
        },
        q: at(Q),
    }
}

/// A tensor-core GEMV of `m` rows over `k` reading `a`, writing `c`.
fn gemv(a: u64, c: u64, m: u32, k: u32) -> GemmBf16 {
    GemmBf16 {
        a: at(a),
        b: WeightIx(2),
        c: at(c),
        m,
        n: 5120,
        k,
        residual: None,
    }
}

fn group(a: u64, k: u32) -> GemmGroupBf16 {
    GemmGroupBf16 {
        a: at(a),
        m: 1,
        k,
        first: GroupMember {
            b: WeightIx(3),
            c: at(OUT),
            n: 6144,
        },
        second: GroupMember {
            b: WeightIx(4),
            c: at(OUT + 1),
            n: 1024,
        },
        third: None,
    }
}

fn gate_up(a: u64, k: u32) -> GateUpTcFp8 {
    let proj = |b, c| GemmBf16 {
        a: at(a),
        b: WeightIx(b),
        c: at(c),
        m: 1,
        n: 17_408,
        k,
        residual: None,
    };
    GateUpTcFp8 {
        fold: GateUpActBf16 {
            gate: proj(5, OUT),
            up: proj(6, OUT + 1),
            out: at(OUT),
            kernel: GateUpKernel::GemvFp8(GemvSplit { splits: 1 }),
            act: GatedOp::Silu,
        },
    }
}

fn fold(steps: &[CudaStep]) -> Vec<CudaStep> {
    let levels = (0..steps.len() as u32).collect();
    fold_norms(steps.to_vec(), levels, result()).0
}

fn flat(steps: &[CudaStep]) -> Vec<u32> {
    (0..steps.len() as u32).collect()
}

/// A legacy step reading `x` into `out`.
fn reader(x: u64, out: u64) -> CudaStep {
    CudaStep::RmsNorm(RmsNormBf16 {
        x: at(x),
        y: at(out),
        ..norm_q(1, 5120).norm
    })
}

#[test]
fn a_one_row_norm_folds_into_each_tensor_core_gemv_that_reads_its_quantization() {
    let n = norm_q(1, 5120);
    let norm = CudaStep::RmsNormQuantFp8(n);
    for (what, consumer, want) in [
        (
            "GEMV",
            CudaStep::GemvTcFp8(gemv(Q, OUT, 1, 5120)),
            NormConsumer::Gemv(gemv(X, OUT, 1, 5120)),
        ),
        (
            "group",
            CudaStep::GemvGroupTcFp8(group(Q, 5120)),
            NormConsumer::Group(group(X, 5120)),
        ),
        (
            "gate/up",
            CudaStep::GateUpTcFp8(gate_up(Q, 5120)),
            NormConsumer::GateUp(gate_up(X, 5120)),
        ),
    ] {
        let (folded, levels) = fold_norms(vec![norm, consumer], vec![3, 4], result());
        let want = CudaStep::NormTcFp8(NormTcFp8 {
            norm: n.norm,
            writes_y: false,
            consumer: want,
        });
        assert_eq!(folded, [want], "{what}");
        assert_eq!(levels, [3], "{what}: at the norm's level");
        let CudaStep::NormTcFp8(t) = folded[0] else {
            unreachable!()
        };
        assert!(t.folds(), "{what}");
        // Every other step is as it was, before and after.
        let around = [reader(5, 6), norm, consumer, reader(6, 7)];
        assert_eq!(fold(&around), [around[0], want, around[3]], "{what}");
    }
}

#[test]
fn a_folded_norm_stores_its_bf16_row_exactly_when_a_later_step_reads_it() {
    let n = norm_q(1, 5120);
    let steps = |later: &[CudaStep]| {
        let mut s = vec![
            CudaStep::RmsNormQuantFp8(n),
            CudaStep::GemvTcFp8(gemv(Q, OUT, 1, 5120)),
        ];
        s.extend_from_slice(later);
        s
    };
    let writes_y = |later: &[CudaStep]| match fold(&steps(later))[0] {
        CudaStep::NormTcFp8(t) => t.writes_y,
        s => panic!("folds: {s:?}"),
    };
    // A later reader of `y` (the 27B's legacy GDN a+b projection reads the norm's bf16 row).
    assert!(writes_y(&[reader(Y, 7)]), "a later reader");
    assert!(
        writes_y(&[reader(5, 6), reader(Y, 7)]),
        "a reader past a step"
    );
    // No reader, or a reader past a step that writes all of `y`: the row is dead.
    assert!(!writes_y(&[]), "no reader");
    assert!(
        !writes_y(&[reader(5, Y), reader(Y, 7)]),
        "overwritten first"
    );
    // The tape's result is read after the tape.
    let into_result = RmsNormQuantFp8 {
        norm: RmsNormBf16 {
            y: at(RESULT),
            ..n.norm
        },
        ..n
    };
    let s = [
        CudaStep::RmsNormQuantFp8(into_result),
        CudaStep::GemvTcFp8(gemv(Q, OUT, 1, 5120)),
    ];
    let CudaStep::NormTcFp8(t) = fold(&s)[0] else {
        panic!("folds")
    };
    assert!(t.writes_y, "the tape's result");
}

#[test]
fn a_norm_is_not_folded_into_a_gemv_it_does_not_match() {
    // Near-misses, each left as it was: another reader of the quantization before the slot's next
    // write; a GEMV of other columns, rows or input; more than one row; a legacy consumer; a step
    // between the norm and its reader; a norm of columns the fold does not take.
    let unchanged = |steps: &[CudaStep], what: &str| assert_eq!(fold(steps), steps, "{what}");
    let norm = CudaStep::RmsNormQuantFp8(norm_q(1, 5120));
    let down = CudaStep::GemvTcFp8(gemv(Q, OUT, 1, 5120));
    let again = CudaStep::GemvTcFp8(gemv(Q, OUT + 1, 1, 5120));
    unchanged(&[norm, down, again], "another reader of the quantization");
    unchanged(
        &[norm, CudaStep::GemvTcFp8(gemv(Q, OUT, 1, 4096))],
        "other columns",
    );
    unchanged(
        &[norm, CudaStep::GemvTcFp8(gemv(5, OUT, 1, 5120))],
        "another input",
    );
    for m in [2, 8] {
        let n = CudaStep::RmsNormQuantFp8(norm_q(m, 5120));
        unchanged(
            &[n, CudaStep::GemvTcFp8(gemv(Q, OUT, m, 5120))],
            &format!("m={m}"),
        );
    }
    let cuda_core = CudaStep::GemvFp8(scratchy_target_cuda::step::GemvBf16::of(gemv(
        Q, OUT, 1, 5120,
    )));
    unchanged(&[norm, cuda_core], "a CUDA-core GEMV");
    unchanged(&[norm, reader(5, 6), down], "a step between");
    // Columns the one-row norm does not take: not whole chunks, and past its widest row.
    for cols in [5120 + 128, 8192 + 256] {
        assert!(!norm_fold_takes(1, cols), "{cols}");
        let n = CudaStep::RmsNormQuantFp8(norm_q(1, cols));
        unchanged(
            &[n, CudaStep::GemvTcFp8(gemv(Q, OUT, 1, cols))],
            &format!("{cols} columns"),
        );
    }
    assert!(norm_fold_takes(1, 768) && norm_fold_takes(1, 8192));
    // A reader past the slot's next write reads that write's rows: the fold still fires.
    let next = CudaStep::QuantRowsFp8(QuantRowsFp8 {
        x: at(5),
        q: at(Q),
        rows: 1,
        cols: 5120,
    });
    let folded = fold(&[norm, down, next, again]);
    assert!(matches!(folded[0], CudaStep::NormTcFp8(_)), "{folded:?}");
    assert_eq!(folded.len(), 3);
}

#[test]
fn a_folded_norm_plays_its_gemvs_tiles_and_waits_on_its_inputs_producer() {
    let n = norm_q(1, 5120);
    for (consumer, template) in [
        (
            CudaStep::GemvTcFp8(gemv(Q, OUT, 1, 5120)),
            Template::NormGemvTc,
        ),
        (
            CudaStep::GemvGroupTcFp8(group(Q, 5120)),
            Template::NormGemvTc,
        ),
        (
            CudaStep::GateUpTcFp8(gate_up(Q, 5120)),
            Template::NormGateUpTc,
        ),
    ] {
        let [folded] = fold(&[CudaStep::RmsNormQuantFp8(n), consumer])[..] else {
            panic!("folds")
        };
        let inner = template_of(&consumer).unwrap();
        assert_eq!(
            template_of(&folded),
            Some(Ported { template, ..inner }),
            "{template:?}"
        );
        assert_eq!(inner.stages, B8.k_steps(5120));
        // Its input's producer (a GEMV writing slot `X`) before it: one segment, one wait.
        let producer = CudaStep::GemvTcFp8(gemv(7, X, 1, 5120));
        let steps = [producer, folded];
        let segments = program(&steps, &flat(&steps)).unwrap();
        let [BuiltSegment::Mega(mega)] = segments.as_slice() else {
            panic!("one segment, got {segments:?}")
        };
        let waits: Vec<&[u32]> = mega.steps.iter().map(|s| s.waits.as_slice()).collect();
        assert_eq!(waits, [&[][..], &[0]], "{template:?}");
    }
}

#[test]
fn a_folded_gate_up_pair_feeds_its_folded_down() {
    // The 27B's MLP: the norm folded into the pair, the pair's act quantization folded into the
    // down, which takes the folded pair's row maxima.
    let pair = CudaStep::NormTcFp8(NormTcFp8 {
        norm: norm_q(1, 5120).norm,
        writes_y: false,
        consumer: NormConsumer::GateUp(gate_up(X, 5120)),
    });
    let down = CudaStep::GemvQuantTcFp8(GemmBf16 {
        a: at(OUT),
        n: 5120,
        k: 17_408,
        ..gemv(OUT, 5, 1, 17_408)
    });
    assert!(program(&[pair, down], &flat(&[pair, down])).is_ok());
}

#[test]
fn a_folded_norm_whose_gemv_does_not_read_its_row_does_not_compile() {
    let norm = norm_q(1, 5120).norm;
    let off = |consumer| {
        [CudaStep::NormTcFp8(NormTcFp8 {
            norm,
            writes_y: false,
            consumer,
        })]
    };
    for (what, steps) in [
        (
            "another input",
            off(NormConsumer::Gemv(gemv(5, OUT, 1, 5120))),
        ),
        (
            "other columns",
            off(NormConsumer::Gemv(gemv(X, OUT, 1, 4096))),
        ),
    ] {
        assert_eq!(
            program(&steps, &flat(&steps)),
            Err(ProgramError::Unfoldable { step: 0 }),
            "{what}"
        );
    }
    let wide = [CudaStep::NormTcFp8(NormTcFp8 {
        norm: RmsNormBf16 { rows: 2, ..norm },
        writes_y: false,
        consumer: NormConsumer::Gemv(gemv(X, OUT, 2, 5120)),
    })];
    assert_eq!(
        program(&wide, &flat(&wide)),
        Err(ProgramError::Unfoldable { step: 0 }),
        "two rows"
    );
}
