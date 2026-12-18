//! #15's spike: `gemv_fp8_tc.cu`'s B8 over `scratchy-target-cuda-tiles`, checked against the TK
//! build in one process. The kernel is B8's statement for statement (the spec of what TK executes:
//! the tiles crate's items). The harness builds the same inputs, runs this port and TK's
//! `scratchy_cuda_gemv_fp8_b8` (from `--tk <lib>`, `gemv_fp8_tc.cu` built as a shared library by
//! nvcc with the nvcc tier's flags) on the same buffers and stream, and compares the outputs byte
//! for byte, then times both.
//!
//! Pass (#15, T3): every case bit-identical, and the port no slower than TK on the timed shape.
//! `ptxas -v` (no spills, no stack) is the build's half of the gate, read from its log.

use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::time::Instant;

use cuda_core::sys::{
    self as cuda_sys, CUtensorMap, CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_UINT8,
    CUtensorMapFloatOOBfill_enum_CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    CUtensorMapInterleave_enum_CU_TENSOR_MAP_INTERLEAVE_NONE,
    CUtensorMapL2promotion_enum_CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_128B, cuTensorMapEncodeTiled,
};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig2D};
use cuda_device::shared::{DynamicSharedArray, SharedArray, cvta_generic_to_shared_u32};
use cuda_device::tma::TmaDescriptor;
use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread};

use scratchy_target_cuda_tiles::ring::Ring;
use scratchy_target_cuda_tiles::st::StFp8e4m3;
use scratchy_target_cuda_tiles::sync::WARPGROUP;

/// B8's instance (`tc_b8`), every constant a parameter of its types: a CTA's 64 weight rows by one
/// 256-wide K step (`W`), the 32 activation rows WGMMA's n32 reads (`X`), a ring of 4 stages with
/// TK's 1,024 bytes of slack, and two warpgroups (consumer, producer).
type W = StFp8e4m3<64, 256>;
type X = StFp8e4m3<32, 256>;
type B8Ring = Ring<4, 1024, W, X>;
const THREADS: u32 = 2 * WARPGROUP;

// `#[launch_bounds]` and `#[launch_contract]` take literals: the types above must agree with them.
const _: () = assert!(
    B8Ring::SMEM == 99328,
    "launch_contract's dynamic_shared is B8Ring::SMEM"
);
const _: () = assert!(
    THREADS == 256,
    "launch_bounds' and launch_contract's block is THREADS"
);

#[cuda_module]
mod kernels {
    use super::*;
    use scratchy_target_cuda_tiles::mma::{mma_abt, mma_async_wait, mma_fence};
    use scratchy_target_cuda_tiles::rt::RtFl16x32;
    use scratchy_target_cuda_tiles::rv::ColVec;
    use scratchy_target_cuda_tiles::sync::WARP;
    use scratchy_target_cuda_tiles::{fmath, sync, tma};

    /// B8 (`gemv_fp8_b8_ker<EXPERT, F32>`). Members by `start1`/`start2`; member `i`'s weight map
    /// `b_i` (`[1, depth, rows_i, k]` e4m3), scales `s_i` (`[depth, rows_i]`), output `c_i` and
    /// residual `r_i` (`[pairs, n_i]`).
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, block = (256, 1, 1), dynamic_shared = 99328, dynamic_shared_alignment = 1024, min_compute_capability = (9, 0))]
    pub unsafe fn gemv_fp8_b8<const EXPERT: bool, const F32: bool>(
        #[grid_constant] x: &TmaDescriptor,
        #[grid_constant] b0: &TmaDescriptor,
        #[grid_constant] b1: &TmaDescriptor,
        #[grid_constant] b2: &TmaDescriptor,
        a_scale: *const f32,
        s: [*const f32; 3],
        c: [*mut u8; 3],
        r: [*const u16; 3],
        rows: [u32; 3],
        n: [u32; 3],
        topk_idx: *const i32,
        start1: u32,
        start2: u32,
        k_steps: u32,
        row_div: u32,
        add: u32,
        tail_from: u32,
        tail_to: u32,
    ) {
        static mut BARS: SharedArray<u64, { B8Ring::SEMAPHORES }, 8> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x();
        let (t, p) = (thread::blockIdx_x(), thread::blockIdx_y());
        let m = if t >= start2 {
            2
        } else if t >= start1 {
            1
        } else {
            0
        };
        let local = t - if m == 2 {
            start2
        } else if m == 1 {
            start1
        } else {
            0
        };
        let xrow = p / row_div;
        let depth = if EXPERT {
            unsafe { *topk_idx.add(p as usize) as u32 }
        } else {
            0
        };
        let bars = unsafe { cvta_generic_to_shared_u32(&raw const BARS as *const u8) };
        let (arrived, done) = (
            |s: u32| B8Ring::arrived(bars, s),
            |s: u32| B8Ring::done(bars, s),
        );
        // The ring from a 1024-aligned base (`tma_swizzle_allocator`).
        let smem = DynamicSharedArray::<u8, 1024>::get_raw();
        let base = unsafe { cvta_generic_to_shared_u32(smem) };
        let (w_s, x_s) = (|s: u32| B8Ring::a(base, s), |s: u32| B8Ring::b(base, s));
        unsafe {
            if tid == 0 {
                for s in 0..B8Ring::STAGES {
                    sync::init_semaphore::<0, 1>(arrived(s));
                    sync::init_semaphore::<1, 0>(done(s));
                }
            }
            thread::sync_threads();
            if tid / WARPGROUP == 1 {
                // The producer: warp 0 of the second warpgroup, its lane 0 issuing.
                if tid % WARPGROUP < WARP {
                    let b = if m == 2 {
                        b2
                    } else if m == 1 {
                        b1
                    } else {
                        b0
                    };
                    for j in 0..k_steps {
                        let st = B8Ring::stage(j);
                        if j >= B8Ring::STAGES {
                            sync::wait(done(st), B8Ring::refill_phase(j));
                        }
                        if tid % WARP == 0 {
                            sync::expect_bytes::<{ B8Ring::STAGE_BYTES }>(arrived(st));
                            tma::load_async(x_s(st), x, arrived(st), 0, xrow, 0, j);
                            tma::load_async(w_s(st), b, arrived(st), 0, depth, local, j);
                        }
                    }
                }
            } else {
                let mut acc = RtFl16x32::zero();
                for j in 0..k_steps {
                    let st = B8Ring::stage(j);
                    sync::wait(arrived(st), B8Ring::phase(j));
                    if j == k_steps - 1 && tail_from < tail_to {
                        // `b8_zero_tail`: the K tail read past `k`, zeroed before the WGMMAs read it,
                        // across the stage's weight rows then its activation rows.
                        let width = tail_to - tail_from;
                        let mut i = tid;
                        while i < (W::ROWS + X::ROWS) * width {
                            let (row, col) = (i / width, tail_from + i % width);
                            let at = if row < W::ROWS {
                                w_s(st).idx(row, col)
                            } else {
                                x_s(st).idx(row - W::ROWS, col)
                            };
                            *smem.add((at - base) as usize) = 0;
                            i += WARPGROUP;
                        }
                        mma_fence(&mut acc);
                        sync::warpgroup_sync::<1>();
                    }
                    mma_abt(&mut acc, w_s(st), x_s(st));
                    mma_async_wait();
                    if tid == 0 {
                        sync::arrive::<1>(done(st));
                    }
                }
                // Warp `w` holds weight rows `16w .. 16w + 16` of the tile; column 0 is theirs.
                let row = local * W::ROWS + RtFl16x32::ROWS * (tid / WARP);
                // The member's operands by `m == 2 ? … : m == 1 ? … : …`, as TK: constant indices
                // only (a runtime index into a parameter array puts it on the stack).
                macro_rules! member {
                    ($a:expr) => {
                        if m == 2 {
                            $a[2]
                        } else if m == 1 {
                            $a[1]
                        } else {
                            $a[0]
                        }
                    };
                }
                let mut v = acc.row_sum();
                v = v.mul(ColVec::load_f32(
                    member!(s).add((depth * member!(rows) + row) as usize),
                ));
                v = v.mul_scalar(*a_scale.add(xrow as usize));
                let out = (p * member!(n) + row) as usize;
                if add != 0 {
                    v = ColVec {
                        x: fmath::round_bf16(v.x),
                        y: fmath::round_bf16(v.y),
                    };
                    let side = ColVec::load_bf16(member!(r).add(out));
                    v = ColVec {
                        x: fmath::add(v.x, side.x),
                        y: fmath::add(v.y, side.y),
                    };
                }
                if F32 {
                    v.store_f32((member!(c) as *mut f32).add(out));
                } else {
                    v.store_bf16((member!(c) as *mut u16).add(out));
                }
            }
        }
    }
}

/// TK's 5-D map of an e4m3 `[1, depth, rows, k]` view whose box is one `st_fp8e4m3<R, C>`
/// (`TK/types/global/tma.cuh`, swizzled, axis 2): dims `{128, rows, ⌈k/128⌉, depth, 1}`, box
/// `{128, R, C / 128, 1, 1}`, 128B swizzle (one 128-byte atom per box column).
fn tensor_map<const R: u32, const C: u32>(
    ptr: u64,
    depth: u64,
    rows: u64,
    k: u64,
) -> TmaDescriptor {
    let atom = StFp8e4m3::<R, C>::SWIZZLE_ELEMENTS;
    let mut map = MaybeUninit::<CUtensorMap>::uninit();
    let dims: [u64; 5] = [u64::from(atom), rows, k.div_ceil(u64::from(atom)), depth, 1];
    let strides: [u64; 4] = [k, u64::from(atom), rows * k, depth * rows * k];
    let boxes: [u32; 5] = [
        atom,
        StFp8e4m3::<R, C>::ROWS,
        StFp8e4m3::<R, C>::ATOMS,
        1,
        1,
    ];
    let elem: [u32; 5] = [1; 5];
    let r = unsafe {
        cuTensorMapEncodeTiled(
            map.as_mut_ptr(),
            CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_UINT8,
            5,
            ptr as *mut c_void,
            dims.as_ptr(),
            strides.as_ptr(),
            boxes.as_ptr(),
            elem.as_ptr(),
            CUtensorMapInterleave_enum_CU_TENSOR_MAP_INTERLEAVE_NONE,
            CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_128B,
            CUtensorMapL2promotion_enum_CU_TENSOR_MAP_L2_PROMOTION_NONE,
            CUtensorMapFloatOOBfill_enum_CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    assert_eq!(
        r,
        cuda_sys::cudaError_enum_CUDA_SUCCESS,
        "cuTensorMapEncodeTiled"
    );
    unsafe { map.as_ptr().cast::<TmaDescriptor>().read() }
}

/// One B8 launch's shape, as `scratchy_cuda_gemv_fp8_b8` takes it.
#[derive(Clone, Copy, Debug)]
struct Case {
    name: &'static str,
    n: [u32; 3],
    count: u32,
    k: u32,
    /// 0: dense.
    experts: u32,
    expert_rows: u32,
    pairs: u32,
    row_div: u32,
    residual: bool,
    f32_out: bool,
}

/// The cases: the dense and expert forms, 1–3 members, the K tail (`k % 128 = 64`), the residual
/// epilogue and the f32 store — every branch of B8.
const CASES: &[Case] = &[
    Case {
        name: "dense",
        n: [1024, 0, 0],
        count: 1,
        k: 5120,
        experts: 0,
        expert_rows: 0,
        pairs: 1,
        row_div: 1,
        residual: false,
        f32_out: false,
    },
    Case {
        name: "dense-tail",
        n: [512, 0, 0],
        count: 1,
        k: 2112,
        experts: 0,
        expert_rows: 0,
        pairs: 1,
        row_div: 1,
        residual: false,
        f32_out: false,
    },
    Case {
        name: "dense-3-members",
        n: [1024, 512, 256],
        count: 3,
        k: 4096,
        experts: 0,
        expert_rows: 0,
        pairs: 1,
        row_div: 1,
        residual: false,
        f32_out: false,
    },
    Case {
        name: "dense-residual",
        n: [2048, 0, 0],
        count: 1,
        k: 5120,
        experts: 0,
        expert_rows: 0,
        pairs: 1,
        row_div: 1,
        residual: true,
        f32_out: false,
    },
    Case {
        name: "dense-f32",
        n: [1024, 1024, 0],
        count: 2,
        k: 2048,
        experts: 0,
        expert_rows: 0,
        pairs: 1,
        row_div: 1,
        residual: false,
        f32_out: true,
    },
    Case {
        name: "expert-gate-up",
        n: [512, 512, 0],
        count: 2,
        k: 2048,
        experts: 16,
        expert_rows: 512,
        pairs: 8,
        row_div: 8,
        residual: false,
        f32_out: true,
    },
    Case {
        name: "expert-down-tail",
        n: [2048, 0, 0],
        count: 1,
        k: 704,
        experts: 16,
        expert_rows: 2048,
        pairs: 8,
        row_div: 1,
        residual: false,
        f32_out: false,
    },
];

/// The timed shape: the 27B's gate+up (B8's heaviest dense launch at m1).
const TIMED: Case = Case {
    name: "timed-27b-gate-up",
    n: [17408, 17408, 0],
    count: 2,
    k: 5120,
    experts: 0,
    expert_rows: 0,
    pairs: 1,
    row_div: 1,
    residual: false,
    f32_out: true,
};

/// xorshift64: the inputs are a function of the case alone.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// An e4m3 byte that is not NaN (`0x7F`, `0xFF`): a NaN weight poisons its row sum in both builds.
    fn e4m3(&mut self) -> u8 {
        let b = (self.next() >> 24) as u8;
        if b & 0x7F == 0x7F { b ^ 1 } else { b }
    }
    fn unit(&mut self) -> f32 {
        0.5 + ((self.next() >> 40) as f32) / (1u64 << 24) as f32 * 1.5
    }
}

type TkB8 = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    u32,
    *const *const c_void,
    *const *const c_void,
    *const *mut c_void,
    *const *const c_void,
    *const u32,
    u32,
    u32,
    u32,
    u32,
    *const c_void,
    u32,
    u32,
    u32,
    *mut c_void,
) -> i32;

struct Tk {
    _lib: libloading::Library,
    b8: TkB8,
}

/// Device buffers of one case, and both builds' outputs.
struct Run {
    q: DeviceBuffer<u8>,
    a_scale: DeviceBuffer<f32>,
    a_rows: u32,
    b: Vec<DeviceBuffer<u8>>,
    s: Vec<DeviceBuffer<f32>>,
    r: Vec<DeviceBuffer<u16>>,
    idx: DeviceBuffer<i32>,
    ours: Vec<DeviceBuffer<u8>>,
    theirs: Vec<DeviceBuffer<u8>>,
}

fn setup(stream: &CudaStream, c: &Case, seed: u64) -> Result<Run, Box<dyn std::error::Error>> {
    let mut g = Rng(seed);
    let expert = c.experts > 0;
    let depth = if expert { c.experts } else { 1 };
    let a_rows = (c.pairs - 1) / c.row_div + 1;
    let k = c.k as usize;
    let q: Vec<u8> = (0..a_rows as usize * k).map(|_| g.e4m3()).collect();
    let a_scale: Vec<f32> = (0..a_rows).map(|_| g.unit() / 256.0).collect();
    let out_bytes = if c.f32_out { 4 } else { 2 };
    let (mut b, mut s, mut r, mut ours, mut theirs) = (vec![], vec![], vec![], vec![], vec![]);
    for i in 0..c.count as usize {
        let rows = if expert { c.expert_rows } else { c.n[i] } as usize;
        let w: Vec<u8> = (0..depth as usize * rows * k).map(|_| g.e4m3()).collect();
        let sc: Vec<f32> = (0..depth as usize * rows)
            .map(|_| g.unit() / 64.0)
            .collect();
        let out = c.pairs as usize * c.n[i] as usize;
        let res: Vec<u16> = (0..out)
            .map(|_| ((g.unit().to_bits()) >> 16) as u16)
            .collect();
        b.push(DeviceBuffer::from_host(stream, &w)?);
        s.push(DeviceBuffer::from_host(stream, &sc)?);
        r.push(DeviceBuffer::from_host(stream, &res)?);
        ours.push(DeviceBuffer::from_host(
            stream,
            &vec![0xA5u8; out * out_bytes],
        )?);
        theirs.push(DeviceBuffer::from_host(
            stream,
            &vec![0x5Au8; out * out_bytes],
        )?);
    }
    let idx: Vec<i32> = (0..c.pairs)
        .map(|_| {
            if expert {
                (g.next() % u64::from(c.experts)) as i32
            } else {
                0
            }
        })
        .collect();
    Ok(Run {
        q: DeviceBuffer::from_host(stream, &q)?,
        a_scale: DeviceBuffer::from_host(stream, &a_scale)?,
        a_rows,
        b,
        s,
        r,
        idx: DeviceBuffer::from_host(stream, &idx)?,
        ours,
        theirs,
    })
}

/// TK's launcher's tile counts and K tail (`launch_b8`, `b8_tail`).
fn geometry(c: &Case) -> (u32, u32, u32, u32, u32, u32) {
    let (rows, step, atom) = (W::ROWS, W::COLS, W::SWIZZLE_ELEMENTS);
    let tiles: Vec<u32> = (0..3)
        .map(|i| {
            if i < c.count as usize {
                c.n[i].div_ceil(rows)
            } else {
                0
            }
        })
        .collect();
    let all = tiles.iter().sum::<u32>();
    let start1 = if c.count > 1 { tiles[0] } else { all };
    let start2 = if c.count > 2 {
        tiles[0] + tiles[1]
    } else {
        all
    };
    let rem = c.k - (c.k - 1) / step * step;
    (
        all,
        start1,
        start2,
        c.k.div_ceil(step),
        rem,
        rem.div_ceil(atom) * atom,
    )
}

fn launch_ours(
    module: &kernels::LoadedModule,
    stream: &CudaStream,
    c: &Case,
    run: &Run,
) -> Result<(), Box<dyn std::error::Error>> {
    let expert = c.experts > 0;
    let depth = u64::from(if expert { c.experts } else { 1 });
    let at = |i: usize| i.min(c.count as usize - 1);
    let rows = |i: usize| if expert { c.expert_rows } else { c.n[at(i)] };
    let x = tensor_map::<{ X::ROWS }, { X::COLS }>(
        run.q.cu_deviceptr(),
        u64::from(run.a_rows),
        1,
        u64::from(c.k),
    );
    let b: Vec<TmaDescriptor> = (0..3)
        .map(|i| {
            tensor_map::<{ W::ROWS }, { W::COLS }>(
                run.b[at(i)].cu_deviceptr(),
                depth,
                u64::from(rows(i)),
                u64::from(c.k),
            )
        })
        .collect();
    let (all, start1, start2, k_steps, tail_from, tail_to) = geometry(c);
    let s = [0, 1, 2].map(|i| run.s[at(i)].cu_deviceptr() as *const f32);
    let o = [0, 1, 2].map(|i| run.ours[at(i)].cu_deviceptr() as *mut u8);
    let r = [0, 1, 2].map(|i| run.r[at(i)].cu_deviceptr() as *const u16);
    let rows3 = [0, 1, 2].map(rows);
    let n3 = [0, 1, 2].map(|i| c.n[at(i)]);
    let cfg = LaunchConfig2D::new((all, c.pairs), (THREADS, 1), B8Ring::SMEM);
    let a = run.a_scale.cu_deviceptr() as *const f32;
    let idx = run.idx.cu_deviceptr() as *const i32;
    let add = u32::from(c.residual);
    macro_rules! go {
        ($e:literal, $f:literal) => {{
            let prep = module.prepare_gemv_fp8_b8::<$e, $f>(cfg)?;
            // SAFETY: every pointer is a live device buffer of `run`, sized by `setup` for this case.
            unsafe { module.gemv_fp8_b8::<$e, $f>(stream, &prep, x, b[0], b[1], b[2], a, s, o, r, rows3, n3, idx, start1, start2, k_steps, c.row_div, add, tail_from, tail_to)? };
        }};
    }
    match (expert, c.f32_out) {
        (false, false) => go!(false, false),
        (false, true) => go!(false, true),
        (true, false) => go!(true, false),
        (true, true) => go!(true, true),
    }
    Ok(())
}

fn launch_theirs(tk: &Tk, stream: &CudaStream, c: &Case, run: &Run) -> i32 {
    let expert = c.experts > 0;
    let b: Vec<*const c_void> = run
        .b
        .iter()
        .map(|d| d.cu_deviceptr() as *const c_void)
        .collect();
    let s: Vec<*const c_void> = run
        .s
        .iter()
        .map(|d| d.cu_deviceptr() as *const c_void)
        .collect();
    let o: Vec<*mut c_void> = run
        .theirs
        .iter()
        .map(|d| d.cu_deviceptr() as *mut c_void)
        .collect();
    let r: Vec<*const c_void> = run
        .r
        .iter()
        .map(|d| d.cu_deviceptr() as *const c_void)
        .collect();
    unsafe {
        (tk.b8)(
            run.q.cu_deviceptr() as *const c_void,
            run.a_scale.cu_deviceptr() as *const c_void,
            run.a_rows,
            b.as_ptr(),
            s.as_ptr(),
            o.as_ptr(),
            if c.residual {
                r.as_ptr()
            } else {
                std::ptr::null()
            },
            c.n.as_ptr(),
            c.count,
            c.k,
            if expert { c.experts } else { 1 },
            c.expert_rows,
            if expert {
                run.idx.cu_deviceptr() as *const c_void
            } else {
                std::ptr::null()
            },
            c.pairs,
            c.row_div,
            u32::from(c.f32_out),
            stream.cu_stream() as *mut c_void,
        )
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let lib = match args.iter().position(|a| a == "--tk") {
        Some(i) => args.get(i + 1).ok_or("--tk needs a path")?.clone(),
        None => return Err("usage: spike-b8 --tk <libtkb8.so>".into()),
    };
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = unsafe { kernels::load(&ctx) }?;
    let tk = unsafe {
        let l = libloading::Library::new(&lib)?;
        let prepare: libloading::Symbol<unsafe extern "C" fn() -> i32> =
            l.get(b"scratchy_cuda_gemv_fp8_tc_prepare")?;
        assert_eq!(prepare(), 0, "TK's prepare");
        let b8: TkB8 = *l.get::<TkB8>(b"scratchy_cuda_gemv_fp8_b8")?;
        Tk { _lib: l, b8 }
    };
    let mut failed = 0;
    for (i, c) in CASES.iter().enumerate() {
        println!("START {}", c.name);
        let run = setup(&stream, c, 0x9E37_79B9_7F4A_7C15 ^ i as u64)?;
        launch_ours(&module, &stream, c, &run)?;
        let e = launch_theirs(&tk, &stream, c, &run);
        assert_eq!(e, 0, "{}: TK's launch returned {e}", c.name);
        stream.synchronize()?;
        let mut diff = 0usize;
        let mut total = 0usize;
        for m in 0..c.count as usize {
            let (a, b) = (
                run.ours[m].to_host_vec(&stream)?,
                run.theirs[m].to_host_vec(&stream)?,
            );
            total += a.len();
            diff += a.iter().zip(&b).filter(|(x, y)| x != y).count();
        }
        let verdict = if diff == 0 {
            "IDENTICAL"
        } else {
            failed += 1;
            "DIFFERS"
        };
        println!(
            "CASE {} {verdict} {diff}/{total} bytes differ ({c:?})",
            c.name
        );
    }
    // Timing: the same launch, back to back, both builds (graph-free: one launch per call).
    let c = TIMED;
    let run = setup(&stream, &c, 7)?;
    let time = |f: &mut dyn FnMut() -> Result<(), Box<dyn std::error::Error>>| -> Result<f64, Box<dyn std::error::Error>> {
        for _ in 0..20 { f()?; }
        stream.synchronize()?;
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            for _ in 0..200 { f()?; }
            stream.synchronize()?;
            best = best.min(t.elapsed().as_secs_f64() * 1e6 / 200.0);
        }
        Ok(best)
    };
    let ours = time(&mut || launch_ours(&module, &stream, &c, &run))?;
    let theirs = time(&mut || match launch_theirs(&tk, &stream, &c, &run) {
        0 => Ok(()),
        e => Err(format!("TK {e}").into()),
    })?;
    println!(
        "TIME {} ours_us {ours:.2} tk_us {theirs:.2} ratio {:.3}",
        c.name,
        ours / theirs
    );
    println!(
        "{}",
        if failed == 0 && ours <= theirs * 1.02 {
            "SPIKE_PASS"
        } else {
            "SPIKE_FAIL"
        }
    );
    Ok(())
}
