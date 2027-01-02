// SPDX-License-Identifier: Apache-2.0
//! THE MEGAKERNEL'S EXECUTOR ON THE HOST (#67, #62 §6): its cubin, loaded once at boot, a
//! segment's program uploaded once, and its cooperative launch on the worker's stream.
//!
//! The executor (`oxide/crates/executor`) is built by the `nvcc` feature's build script into
//! `executor.cubin` (`build.rs`), embedded here and loaded through cuda-core when the device opens
//! ([`Executor::load`], beside the boot check): no PTX is compiled at run time. A
//! [`MegaSegment`]'s program reaches the device as the executor's ABI
//! (`scratchy_target_cuda_facts::executor`), written once ([`DeviceSegment::upload`], the door
//! T5's tensor maps take too): every lane's ops, the lanes table, each step's operands with its
//! tensor maps, the segment's grid counters and each SM's epoch. A launch then reads no host data.

use cuda_core::{CudaFunction, DriverError, IntoResult, sys};
use std::ffi::c_void;
use std::mem::MaybeUninit;

use super::buffer::DeviceBuffer;
use super::device::{Bound, CudaDevice};
use super::{CudaError, check};
use crate::executor::{
    ENTRY, GATE_UP_WEIGHT, GEMV_BF16_ACT, GEMV_BF16_WEIGHT, GEMV_BF16_WIDE_ACT,
    GEMV_BF16_WIDE_WEIGHT, GEMV_TC_ACT, GEMV_TC_MEMBERS, GEMV_TC_WEIGHT, GEMV_TC_WIDE_ACT,
    GEMV_TC_WIDE_WEIGHT, GdnDecodeArgs, GemvTcArgs, MAP_BYTES, NEAR_MISS_ENTRY, Op, PREFETCH_LINE,
    QuantActArgs, SMEM, STEP_BYTES, THREADS, TemplateId, amax_parts,
};
use crate::program::{MegaSegment, PROGRAM_SMS, Template};
use crate::step::{CudaStep, GatedDeltaNetBf16, GemmBf16, QuantRowsFp8, fp8_weight};
use crate::tape::{ArenaOffset, WeightIx};
use crate::template::{ACT_QUANT, GemvElem, GemvTcShape};
use crate::tma::{TileBox, View};

/// The executor's cubin, built by `build.rs`.
static CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/executor.cubin"));

/// The executor's module and its two entry points, loaded once. A clone shares the module.
#[derive(Clone)]
pub struct Executor {
    executor: CudaFunction,
    near_miss: CudaFunction,
}

/// Which of the executor's entry points a launch runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry {
    /// The executor.
    Executor,
    /// Its template-ABI near-miss (E5): B8 skips its internal release for a tile whose first
    /// weight scale is 0, and every wait is bounded (`stalls`).
    NearMiss,
}

impl Executor {
    /// The embedded cubin, loaded into the bound context, each entry point allowed
    /// [`SMEM`] bytes of dynamic shared memory. Run once, when the device opens.
    pub(super) fn load(bound: &Bound<'_>) -> Result<Self, CudaError> {
        // SAFETY: `CUBIN` is the whole cubin `build.rs` assembled with ptxas.
        let module = check(
            unsafe { bound.context().load_module_from_bytes(CUBIN) },
            "cuModuleLoadData(executor)",
        )?;
        let function = |name: &str| -> Result<CudaFunction, CudaError> {
            let f = check(module.load_function(name), "cuModuleGetFunction(executor)")?;
            check(
                f.set_max_dynamic_shared_memory_bytes(SMEM),
                "cuFuncSetAttribute(executor)",
            )?;
            Ok(f)
        };
        Ok(Self {
            executor: function(ENTRY)?,
            near_miss: function(NEAR_MISS_ENTRY)?,
        })
    }

    /// Enqueue one launch of `entry` playing `segment` on `stream`: one CTA on each SM, launched
    /// cooperatively, so a grid that cannot be co-resident errors instead of hanging.
    ///
    /// # Safety
    ///
    /// `stream` is the bound context's; every arena and weight buffer `segment` was uploaded
    /// against is live until the stream has drained.
    pub unsafe fn launch(
        &self,
        _: &Bound<'_>,
        entry: Entry,
        segment: &DeviceSegment,
        stream: sys::CUstream,
    ) -> Result<(), CudaError> {
        let function = match entry {
            Entry::Executor => &self.executor,
            Entry::NearMiss => &self.near_miss,
        };
        // SAFETY: the handle is the function's, whose module it holds loaded.
        let function = unsafe { function.cu_function() };
        let mut args = segment.params();
        let mut params = args
            .each_mut()
            .map(|a| std::ptr::from_mut(a).cast::<c_void>());
        // SAFETY: `params` points at `args`, live for the call: the executor's seven pointers, each
        // into the segment's live buffer; the function is the loaded module's; the caller's for
        // the rest.
        check(
            unsafe {
                cuda_core::launch_kernel_cooperative(
                    function,
                    (PROGRAM_SMS as u32, 1, 1),
                    (THREADS, 1, 1),
                    SMEM,
                    stream,
                    &mut params,
                )
            },
            "cuLaunchKernelEx(executor)",
        )
    }
}

/// Where a segment's steps read and write: the arena's base, the weights' buffers, and each GDN
/// layer's conv ring and state buffers (by `tape::GdnTape::layers` index, a GDN step's `layer`),
/// every slot's at the pool's strides (`GdnStateLayout`'s: `conv_dim · (K − 1)` and
/// `nv · head_v · head_k` f32 a slot).
#[derive(Clone, Copy)]
pub struct Operands<'w> {
    pub arena: *mut c_void,
    pub weights: &'w [DeviceBuffer],
    pub gdn: &'w [(*mut c_void, *mut c_void)],
}

impl Operands<'_> {
    fn slot(&self, at: ArenaOffset) -> u64 {
        self.arena as u64 + at.0
    }

    /// Weight `b`'s `[n, k]` bytes, and where its rows' scales are: an e4m3 weight's `[n]` f32
    /// after them (`step::fp8_weight`); a bf16 weight has none, and the second address is the
    /// weight's own (only the near-miss reads it, `executor::GemvTcArgs`).
    fn weight(&self, elem: GemvElem, b: WeightIx, n: u32, k: u32) -> (u64, u64) {
        let w = self.weights[b.0 as usize].ptr() as u64;
        match elem {
            GemvElem::E4m3 => {
                let at = fp8_weight(n, k).expect("`validate` checked the weight's extent");
                (w, w + at.scale)
            }
            GemvElem::Bf16 => (w, w),
        }
    }
}

/// Why a segment could not be uploaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UploadError {
    Cuda(CudaError),
    /// The driver refused a tensor map (`cuTensorMapEncodeTiled`'s `CUresult`): an address or
    /// stride the TMA cannot take.
    TensorMap {
        step: u32,
        code: u32,
    },
}

impl std::fmt::Display for UploadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cuda(e) => write!(f, "{e}"),
            Self::TensorMap { step, code } => {
                write!(f, "step {step}'s tensor map was refused: CUresult {code}")
            }
        }
    }
}

impl std::error::Error for UploadError {}

/// One segment's program and operands in device memory, one allocation written once: what a
/// launch reads. In it, at [`Layout`]'s offsets: every step's tensor maps, its operands (a
/// [`GemvTcArgs`], which points at its maps, a [`QuantActArgs`] or a [`GdnDecodeArgs`]), the ops,
/// the lanes table, the grid counters, each SM's epoch and each SM's stall flag.
pub struct DeviceSegment {
    buffer: DeviceBuffer,
    at: Layout,
}

/// Where each part of a [`DeviceSegment`] sits in its buffer, in bytes.
#[derive(Clone, Copy)]
struct Layout {
    args: u64,
    ops: u64,
    lanes: u64,
    counters: u64,
    epochs: u64,
    stalls: u64,
    amax: u64,
    bytes: u64,
}

impl Layout {
    /// `maps` tensor maps first (each 64-aligned), then `steps` operands, `ops` ops and `lanes`
    /// lane words, the read-only head the executor prefetches (`executor::PREFETCH_LINE`), then
    /// `counters` counters, the epochs and the stall flags, a u32 a SM each, then `amax` words of
    /// the gate/up pairs' row maxima.
    fn new(
        maps: usize,
        steps: usize,
        ops: usize,
        lanes: usize,
        (counters, amax): (usize, usize),
    ) -> Self {
        let mut end = 0u64;
        let mut part = |bytes: usize, align: u64| {
            let at = end.next_multiple_of(align);
            end = at + bytes as u64;
            at
        };
        let _maps = part(maps * MAP_BYTES, 128);
        let args = part(steps * STEP_BYTES, 16);
        let ops = part(ops * size_of::<Op>(), 32);
        let lanes = part(lanes * 4, 16);
        let counters = part(counters * 4, 16);
        let epochs = part(PROGRAM_SMS * 4, 16);
        let stalls = part(PROGRAM_SMS * 4, 16);
        let amax = part(amax * 4, 16);
        Self {
            args,
            ops,
            lanes,
            counters,
            epochs,
            stalls,
            amax,
            bytes: end,
        }
    }
}

/// A tensor map's bytes (`executor::MAP_BYTES`).
type MapBytes = [u8; MAP_BYTES];

impl DeviceSegment {
    /// `segment`'s program over `tape_steps` (its tape's steps, which its steps index), its
    /// operands in `at`: each step's tensor maps and operands, the ops and the lanes table, the
    /// grid counters and the epochs (zeroed, so the first launch's targets are its own
    /// arrivals), in one allocation, uploaded once.
    pub fn upload(
        device: &CudaDevice,
        segment: &MegaSegment,
        tape_steps: &[CudaStep],
        at: Operands<'_>,
    ) -> Result<Self, UploadError> {
        let (ops, lanes) = segment.device_program();
        let steps: Vec<StepArgs> = (segment.steps.iter())
            .map(|s| {
                StepArgs::of(&tape_steps[s.step as usize], s.template)
                    .expect("`validate`: a megakernel step is its template's opcode")
            })
            .collect();
        let maps = steps.iter().map(StepArgs::maps).sum();
        // Each pair's partial row maxima, its first word in the region: `amax_parts` a row, each
        // pair's 16-aligned (a folded down's first stage lands them by bulk copy).
        let mut amax_words = 0usize;
        let amax_at: Vec<Option<u64>> = (steps.iter())
            .map(|s| match s {
                StepArgs::Gemv(g) if g.pair() => {
                    let at = amax_words.next_multiple_of(4) as u64;
                    amax_words = at as usize + (g.m * amax_parts(g.out_rows())) as usize;
                    Some(at)
                }
                _ => None,
            })
            .collect();
        let layout = Layout::new(
            maps,
            steps.len(),
            ops.len(),
            lanes.len(),
            (segment.counters.len(), amax_words),
        );
        let bound = device.bind().map_err(UploadError::Cuda)?;
        let buffer =
            DeviceBuffer::alloc(device, &bound, layout.bytes).map_err(UploadError::Cuda)?;
        let base = buffer.ptr() as u64;
        let mut host = vec![0u8; layout.bytes as usize];
        let mut put = |offset: u64, bytes: &[u8]| {
            host[offset as usize..][..bytes.len()].copy_from_slice(bytes);
        };
        let amax = |i: usize| base + layout.amax + 4 * amax_at[i].expect("a pair's row maxima");
        let mut map_at = 0u64;
        for (i, (s, step)) in segment.steps.iter().zip(&steps).enumerate() {
            let map = |b: TileBox, ptr: u64, rows: u32, cols: u32| {
                encode(b, ptr, rows, cols).map_err(|e| UploadError::TensorMap {
                    step: s.step,
                    code: e.0,
                })
            };
            let record = layout.args + (i * STEP_BYTES) as u64;
            // A step reading a pair's row maxima: the segment's gate/up writing its act
            // (`sm_assign` holds it there).
            let pair = |x: ArenaOffset| {
                (steps[..i].iter())
                    .rposition(|p| matches!(p, StepArgs::Gemv(g) if g.pair() && g.out() == x))
                    .expect("`sm_assign`: a quantization's pair is in its segment")
            };
            let g = match step {
                StepArgs::Quant(q) => {
                    put(record, bytes_of(&[quant_args(q, at, amax(pair(q.x)))]));
                    continue;
                }
                StepArgs::Gdn(g) => {
                    put(record, bytes_of(&[gdn_args(g, at)]));
                    continue;
                }
                StepArgs::Gemv(g) => g,
            };
            let first = map_at;
            let mut push = |m: MapBytes| {
                put(map_at, &m);
                map_at += size_of::<MapBytes>() as u64;
            };
            let (x_box, w_box) = g.boxes();
            if !g.folds() {
                push(map(x_box, at.slot(g.a), g.m, g.k)?);
            }
            for m in &g.members {
                let (w, _) = at.weight(g.shape().elem, m.b, m.n, g.k);
                push(map(w_box, w, m.n, g.k)?);
            }
            let amax = match g.folds() {
                true => amax(pair(g.a)),
                false => amax_at[i].map_or(0, |_| amax(i)),
            };
            let args = GemvTcArgs {
                amax,
                ..g.args(at, |j| base + first + (j * size_of::<MapBytes>()) as u64)
            };
            put(record, bytes_of(&[args]));
        }
        put(layout.ops, bytes_of(&ops));
        put(layout.lanes, bytes_of(&lanes));
        buffer.write(&bound, &host).map_err(UploadError::Cuda)?;
        Ok(Self { buffer, at: layout })
    }

    /// The executor's seven parameters: its head, ops, lanes table, steps' operands, counters,
    /// epochs and stall flags.
    fn params(&self) -> [*mut c_void; 7] {
        let at = |offset: u64| self.buffer.ptr().wrapping_byte_add(offset as usize);
        [
            at(0),
            at(self.at.ops),
            at(self.at.lanes),
            at(self.at.args),
            at(self.at.counters),
            at(self.at.epochs),
            at(self.at.stalls),
        ]
    }

    /// Each SM's stall flag from the last [`Entry::NearMiss`] launch: 1 where a wait ran past its
    /// bound. Synchronous: it waits for the legacy default stream.
    pub fn stalls(&self) -> Result<Vec<u32>, CudaError> {
        let host = self.buffer.download()?;
        let at = (self.at.stalls / 2) as usize;
        Ok((host[at..at + 2 * PROGRAM_SMS].chunks(2))
            .map(|w| u32::from(w[0]) | (u32::from(w[1]) << 16))
            .collect())
    }
}

/// One megakernel step's operands, by its template: a ring template's GEMV or gate/up pair, the
/// act's quantization, or the GDN decode.
#[derive(Clone, Copy)]
enum StepArgs {
    Gemv(Gemv),
    Quant(QuantRowsFp8),
    Gdn(GatedDeltaNetBf16),
}

impl StepArgs {
    /// `step` as a step of `template`: the opcodes `program::template_of` ports to it.
    fn of(step: &CudaStep, template: Template) -> Option<Self> {
        let member = |b, c, n| Some(Member { b, c, n });
        let gemv = |template, a, (m, k), members, residual| {
            Some(Self::Gemv(Gemv {
                template,
                a,
                m,
                k,
                members: MemberList(members),
                residual,
                act: 0,
            }))
        };
        match (template, *step) {
            (
                Template::GemvTc | Template::GemvTcNarrow | Template::GemvTcWide,
                CudaStep::GemvTcFp8(GemmBf16 {
                    a,
                    b,
                    c,
                    m,
                    n,
                    k,
                    residual,
                }),
            ) => gemv(template, a, (m, k), [member(b, c, n), None, None], residual),
            (
                Template::GemvTc | Template::GemvTcNarrow | Template::GemvTcWide,
                CudaStep::GemvGroupTcFp8(g),
            ) => {
                let members = g.members().map(|m| m.and_then(|m| member(m.b, m.c, m.n)));
                gemv(template, g.a, (g.m, g.k), members, None)
            }
            (
                Template::GateUpTc | Template::GateUpTcNarrow | Template::GateUpTcWide,
                CudaStep::GateUpTcFp8(t),
            ) => {
                let (gate, up) = (t.fold.gate, t.fold.up);
                let members = [
                    member(gate.b, t.fold.out, gate.n),
                    member(up.b, t.fold.out, up.n),
                    None,
                ];
                let Some(Self::Gemv(g)) = gemv(template, gate.a, (gate.m, gate.k), members, None)
                else {
                    return None;
                };
                Some(Self::Gemv(Gemv {
                    act: t.fold.act.code(),
                    ..g
                }))
            }
            (
                Template::GemvBf16 | Template::GemvBf16Narrow | Template::GemvBf16Wide,
                CudaStep::Gemv(GemmBf16 {
                    a,
                    b,
                    c,
                    m,
                    n,
                    k,
                    residual,
                }),
            ) => gemv(template, a, (m, k), [member(b, c, n), None, None], residual),
            (
                Template::GemvBf16 | Template::GemvBf16Narrow | Template::GemvBf16Wide,
                CudaStep::GemvGroup(g),
            ) => {
                let members = g.members().map(|m| m.and_then(|m| member(m.b, m.c, m.n)));
                gemv(template, g.a, (g.m, g.k), members, None)
            }
            (Template::QuantAct, CudaStep::ActQuantFp8(q)) => Some(Self::Quant(q)),
            (Template::GdnDecode, CudaStep::GdnDecode(g)) => Some(Self::Gdn(g)),
            (
                Template::GemvQuantTc,
                CudaStep::GemvQuantTcFp8(GemmBf16 {
                    a,
                    b,
                    c,
                    m,
                    n,
                    k,
                    residual,
                }),
            ) => gemv(template, a, (m, k), [member(b, c, n), None, None], residual),
            _ => None,
        }
    }

    /// The tensor maps its operands point at: a ring step's activation map (none for a step that
    /// quantizes its own input) and a map a member.
    fn maps(&self) -> usize {
        match self {
            Self::Gemv(g) => usize::from(!g.folds()) + g.members.into_iter().count(),
            Self::Quant(_) | Self::Gdn(_) => 0,
        }
    }
}

/// One ring step, as the executor's operands take it: dense, bf16 store, `m` activation rows, its
/// boxes its template's element (e4m3 or bf16).
#[derive(Clone, Copy)]
struct Gemv {
    template: Template,
    a: ArenaOffset,
    m: u32,
    k: u32,
    members: MemberList,
    residual: Option<ArenaOffset>,
    /// A gate/up pair's act code (`step::GatedOp::code`); 0 for a GEMV.
    act: u32,
}

#[derive(Clone, Copy)]
struct Member {
    b: WeightIx,
    c: ArenaOffset,
    n: u32,
}

/// Up to [`GEMV_TC_MEMBERS`] members, in order.
#[derive(Clone, Copy)]
struct MemberList([Option<Member>; GEMV_TC_MEMBERS]);

impl<'a> IntoIterator for &'a MemberList {
    type Item = &'a Member;
    type IntoIter = std::iter::Flatten<std::slice::Iter<'a, Option<Member>>>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter().flatten()
    }
}

/// The scales' address of `rows` quantized rows of `cols` at `a` (`QuantRowsFp8::scale_at`).
fn scales(at: Operands<'_>, a: ArenaOffset, rows: u32, cols: u32) -> u64 {
    let scale = QuantRowsFp8 {
        x: a,
        q: a,
        rows,
        cols,
    }
    .scale_at()
    .expect("`validate` checked the quant scratch's extent");
    at.slot(a) + scale
}

/// The act quantization's operands, its pair's row maxima at `amax`.
fn quant_args(q: &QuantRowsFp8, at: Operands<'_>, amax: u64) -> QuantActArgs {
    QuantActArgs {
        template: TemplateId::QuantAct as u32,
        m: q.rows,
        n: q.cols,
        chunks: ACT_QUANT.chunks(q.cols),
        x: at.slot(q.x),
        q: at.slot(q.q),
        scale: scales(at, q.q, q.rows, q.cols),
        parts: amax_parts(q.cols),
        _pad0: 0,
        amax,
        _pad: [0; 17],
    }
}

/// The GDN decode's operands: the step's arena operands and sequence region, its bundle's parts
/// (`step::gdn_bundle`) and its layer's state buffers.
fn gdn_args(g: &GatedDeltaNetBf16, at: Operands<'_>) -> GdnDecodeArgs {
    let bundle = (g.bundle_layout()).expect("`validate` sized the bundle");
    let conv_dim = g.conv_dim().expect("`validate` sized the conv");
    let w = at.weights[g.bundle.0 as usize].ptr() as u64;
    let (conv, ssm) = at.gdn[g.layer as usize];
    GdnDecodeArgs {
        template: TemplateId::GdnDecode as u32,
        nk: g.num_k_heads,
        nv: g.num_v_heads,
        heads: g.num_v_heads / g.num_k_heads,
        conv_dim,
        scale: g.scale(),
        eps: g.eps(),
        _pad0: 0,
        sequence: at.slot(g.sequence),
        qkv: at.slot(g.qkv),
        z: at.slot(g.z),
        a: at.slot(g.a),
        b: at.slot(g.b),
        out: at.slot(g.out),
        conv1d: w + bundle.conv1d,
        a_log: w + bundle.a_log,
        dt_bias: w + bundle.dt_bias,
        norm: w + bundle.norm,
        conv_state: conv as u64,
        ssm_state: ssm as u64,
        _pad: [0; 8],
    }
}

impl Gemv {
    fn pair(&self) -> bool {
        matches!(
            self.template,
            Template::GateUpTc | Template::GateUpTcNarrow | Template::GateUpTcWide
        )
    }

    /// Whether it quantizes its input, its pair's bf16 act, itself: no activation map.
    fn folds(&self) -> bool {
        self.template == Template::GemvQuantTc
    }

    /// Its first member's output: a pair's act.
    fn out(&self) -> ArenaOffset {
        self.members.0[0].expect("a ring step has a first member").c
    }

    /// Its first member's rows: a pair's act's columns.
    fn out_rows(&self) -> u32 {
        self.members.0[0].expect("a ring step has a first member").n
    }

    fn shape(&self) -> &'static GemvTcShape {
        self.template
            .shape()
            .expect("a ring template has a GEMV shape")
    }

    /// The activation box its map is encoded by, and a member's weight box.
    fn boxes(&self) -> (TileBox, TileBox) {
        match self.template {
            Template::GemvTc | Template::GemvTcNarrow | Template::GemvQuantTc => {
                (GEMV_TC_ACT, GEMV_TC_WEIGHT)
            }
            Template::GemvTcWide => (GEMV_TC_WIDE_ACT, GEMV_TC_WIDE_WEIGHT),
            Template::GateUpTc | Template::GateUpTcNarrow => (GEMV_TC_ACT, GATE_UP_WEIGHT),
            Template::GateUpTcWide => (GEMV_TC_WIDE_ACT, GATE_UP_WEIGHT),
            Template::GemvBf16 | Template::GemvBf16Narrow => (GEMV_BF16_ACT, GEMV_BF16_WEIGHT),
            Template::GemvBf16Wide => (GEMV_BF16_WIDE_ACT, GEMV_BF16_WIDE_WEIGHT),
            Template::QuantAct | Template::GdnDecode => unreachable!("not a GEMV template"),
        }
    }

    fn id(&self) -> TemplateId {
        match self.template {
            Template::GemvTc => TemplateId::GemvTc,
            Template::GemvTcNarrow => TemplateId::GemvTcNarrow,
            Template::GemvTcWide => TemplateId::GemvTcWide,
            Template::GateUpTc => TemplateId::GateUpTc,
            Template::GateUpTcNarrow => TemplateId::GateUpTcNarrow,
            Template::GemvQuantTc => TemplateId::GemvQuantTc,
            Template::GateUpTcWide => TemplateId::GateUpTcWide,
            Template::GemvBf16 => TemplateId::GemvBf16,
            Template::GemvBf16Narrow => TemplateId::GemvBf16Narrow,
            Template::GemvBf16Wide => TemplateId::GemvBf16Wide,
            Template::QuantAct => TemplateId::QuantAct,
            Template::GdnDecode => TemplateId::GdnDecode,
        }
    }

    /// The step's operands, its maps at `map(0)` (the activation's) then `map(1 + i)` (member
    /// `i`'s weight), or member `i`'s at `map(i)` for a step that quantizes its input (whose input
    /// is its pair's bf16 act, its scale the pair's row maxima: `amax`, which the caller sets).
    /// Absent members repeat the last (never read: their tiles are none).
    fn args(&self, at: Operands<'_>, map: impl Fn(usize) -> u64) -> GemvTcArgs {
        let x_maps = usize::from(!self.folds());
        let shape = self.shape();
        let (k_steps, tail_from, tail_to) = GemvTcArgs::k_shape(shape, self.k);
        let present: Vec<&Member> = self.members.into_iter().collect();
        let last = present.len() - 1;
        let pick = |i: usize| present[i.min(last)];
        let tiles = |i: usize| match present.get(i) {
            Some(m) => shape.tiles(m.n),
            None => 0,
        };
        let (start1, start2, block_tiles) = match self.pair() {
            true => {
                let t = shape.pair_tiles(present[0].n);
                (t, t, t)
            }
            false => {
                let all = tiles(0) + tiles(1) + tiles(2);
                let start2 = match present.len() > 2 {
                    true => tiles(0) + tiles(1),
                    false => all,
                };
                (if present.len() > 1 { tiles(0) } else { all }, start2, all)
            }
        };
        GemvTcArgs {
            template: self.id() as u32,
            start1,
            start2,
            k_steps,
            tail_from,
            tail_to,
            add: u32::from(self.residual.is_some()),
            m: self.m,
            block_tiles,
            act: self.act,
            amax: 0,
            x_map: if self.folds() { 0 } else { map(0) },
            a_scale: if self.folds() || !shape.elem.scaled() {
                0
            } else {
                scales(at, self.a, self.m, self.k)
            },
            w_map: [0, 1, 2].map(|i| map(x_maps + i.min(last))),
            w_scale: [0, 1, 2].map(|i| at.weight(shape.elem, pick(i).b, pick(i).n, self.k).1),
            out: [0, 1, 2].map(|i| at.slot(pick(i).c)),
            residual: [0, 1, 2].map(|i| match self.residual {
                Some(r) => at.slot(r),
                None => at.slot(pick(i).c),
            }),
            n: [0, 1, 2].map(|i| pick(i).n),
            parts: if self.folds() { amax_parts(self.k) } else { 0 },
            x_bf16: if self.folds() { at.slot(self.a) } else { 0 },
            k: self.k,
            _pad: 0,
        }
    }
}

/// `b`'s map over the `[1, 1, rows, cols]` view at `ptr` of the box's element (e4m3 as UINT8,
/// bf16 as BFLOAT16: TK's `tma_format`), along axis 2 (TK's default for a tile):
/// `create_tensor_map`'s geometry (`tma::TileBox::geometry`), encoded by the driver.
fn encode(b: TileBox, ptr: u64, rows: u32, cols: u32) -> Result<MapBytes, DriverError> {
    let g = b.geometry(
        2,
        View {
            batch: 1,
            depth: 1,
            rows: u64::from(rows),
            cols: u64::from(cols),
        },
    );
    let swizzle = match g.swizzle_bytes {
        32 => sys::CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_32B,
        64 => sys::CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_64B,
        128 => sys::CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_128B,
        _ => sys::CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_NONE,
    };
    let format = match b.elem_bytes {
        1 => sys::CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2 => sys::CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        e => unreachable!("no GEMV box holds {e}-byte elements"),
    };
    let mut map = MaybeUninit::<sys::CUtensorMap>::uninit();
    // SAFETY: every array outlives the call and holds `g.dim` entries (or `g.dim - 1` strides).
    unsafe {
        sys::cuTensorMapEncodeTiled(
            map.as_mut_ptr(),
            format,
            g.dim,
            ptr as *mut c_void,
            g.gmem_shape.as_ptr(),
            g.gmem_stride.as_ptr(),
            g.smem_shape.as_ptr(),
            g.smem_stride.as_ptr(),
            sys::CUtensorMapInterleave_enum_CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle,
            sys::CUtensorMapL2promotion_enum_CU_TENSOR_MAP_L2_PROMOTION_NONE,
            sys::CUtensorMapFloatOOBfill_enum_CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    }
    .result()?;
    // SAFETY: the driver wrote the map's 128 bytes.
    Ok(unsafe { map.as_ptr().cast::<MapBytes>().read() })
}

/// `v`'s bytes. Every `T` here is plain words with no padding of its own (`Op`, `GemvTcArgs`,
/// `QuantActArgs`, `GdnDecodeArgs`, `u32`).
fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: `v` is `size_of_val(v)` initialized bytes, borrowed for the result's life.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

const _: () = assert!(
    size_of::<Op>() == 32
        && MAP_BYTES == size_of::<sys::CUtensorMap>()
        && MAP_BYTES.is_multiple_of(PREFETCH_LINE)
);
