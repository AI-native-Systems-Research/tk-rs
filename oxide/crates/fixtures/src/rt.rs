//! #32's fixture: register tiles (`rt`, `rv`'s tile layouts, `group`, `memory`, `conversions`)
//! against `tk/rt.cu`, which runs the same cases through ThunderKittens. Each case dumps every
//! register word of the tiles it builds (per thread) and the bytes of the shared tiles it stores,
//! and its global stores land in the output's tail; the harness compares the two outputs byte for
//! byte. The input is an f32 tensor with the edge values every conversion reaches (±0, ±inf, NaNs,
//! subnormals, bf16 rounding ties, values past e4m3's 448). The case list (order and names) is
//! `rt.cu`'s `CASES_`.

use std::ffi::{CStr, c_char, c_void};

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::shared::{DynamicSharedArray, cvta_generic_to_shared_u32};
use cuda_device::{cuda_module, kernel, launch_contract, thread};

use scratchy_target_cuda_tiles::dtype::{Bf16x2, F32x2, Fp8e4m3x4};
use scratchy_target_cuda_tiles::gl::Gl;

/// Dynamic shared memory per case (`rt.cu`'s `SMEM`).
const SMEM: u32 = 128 * 1024;
/// The output's dump words, then its f32 tensor (`rt.cu`'s `DUMP_WORDS`).
const DUMP_WORDS: u32 = 64 * 1024;
/// Where a case's shared-tile dump starts, in words (`rt.cu`'s `SMEM_AT`).
const SMEM_AT: u32 = 32 * 1024;
/// The input tensor `[B, D, R, 256]`, and the output's.
const IN_DIMS: [u32; 3] = [2, 3, 128];
const OUT_DIMS: [u32; 3] = [1, 2, 128];
const COLS: u32 = 256;
/// Threads per block (the queries case: two warpgroups).
const BLOCK: u32 = 128;
const QUERY_BLOCK: u32 = 256;

// `#[launch_contract]` takes literals: the constants above must agree with them.
const _: () = assert!(SMEM == 131072, "launch_contract's dynamic_shared is SMEM");
const _: () = assert!(
    BLOCK == 128 && QUERY_BLOCK == 256,
    "launch_contract's blocks"
);

/// The input's and output's tensors.
type GlT = Gl<f32, -1, -1, -1, 256>;

/// A packed register's u32 words (one or two), in memory order (`rt.cu`'s `dump` reads the tile as words).
pub trait Words: Copy {
    const N: usize;
    fn word(self, e: usize) -> u32;
}
impl Words for F32x2 {
    const N: usize = 2;
    #[inline(always)]
    fn word(self, e: usize) -> u32 {
        self.0[e].to_bits()
    }
}
impl Words for Bf16x2 {
    const N: usize = 1;
    #[inline(always)]
    fn word(self, _: usize) -> u32 {
        self.0
    }
}
impl Words for Fp8e4m3x4 {
    const N: usize = 1;
    #[inline(always)]
    fn word(self, _: usize) -> u32 {
        self.0
    }
}

#[cuda_module]
pub mod kernels {
    use super::*;
    use scratchy_target_cuda_tiles::alloc::TmaSwizzleAllocator;
    use scratchy_target_cuda_tiles::dtype::Bf16;
    use scratchy_target_cuda_tiles::gl::Coord;
    use scratchy_target_cuda_tiles::group::{self, Warp, Warpgroup};
    use scratchy_target_cuda_tiles::rt::{ColVecOf, RowVec, Rt, RtBf, RtDtype, RtFl, RtFp8e4m3};
    use scratchy_target_cuda_tiles::st::{Shared, StBf, StFl, StFp8e4m3};
    use scratchy_target_cuda_tiles::unroll;

    /// The dynamic window and its shared offset.
    #[inline(always)]
    unsafe fn window() -> (*mut u8, u32) {
        let smem = DynamicSharedArray::<u8, 16>::get_raw();
        (smem, unsafe { cvta_generic_to_shared_u32(smem) })
    }

    /// `rt.cu`'s `dump`: thread `t`'s words of `x` at `out[t·N ..]`.
    #[inline(always)]
    unsafe fn dump<T: RtDtype, const H: usize, const W: usize>(x: &Rt<T, H, W>, out: *mut u32)
    where
        T::Packed: Words,
    {
        let n = <T::Packed as Words>::N;
        let base = thread::threadIdx_x() as usize * H * W * 4 * n;
        unroll!(H, |i| {
            unroll!(W, |j| {
                unroll!(4, |k| {
                    let p = x.tiles[i][j].data[k];
                    unroll!(2, |e| {
                        if e < n {
                            let w = ((i * W + j) * 4 + k) * n + e;
                            unsafe { *out.add(base + w) = p.word(e) };
                        }
                    });
                });
            });
        });
    }

    /// `dump` of a register vector, `data[outer][inner]`.
    #[inline(always)]
    unsafe fn dump_rv<P: Words, const O: usize, const I: usize>(d: &[[P; I]; O], out: *mut u32) {
        let base = thread::threadIdx_x() as usize * O * I * P::N;
        unroll!(O, |o| {
            unroll!(I, |i| {
                unroll!(2, |e| {
                    if e < P::N {
                        let w = (o * I + i) * P::N + e;
                        unsafe { *out.add(base + w) = d[o][i].word(e) };
                    }
                });
            });
        });
    }

    /// `rt.cu`'s `dump_smem`: `bytes` of shared memory from the tile at shared offset `at`.
    #[inline(always)]
    unsafe fn dump_smem(at: u32, bytes: u32, out: *mut u32) {
        thread::sync_threads();
        let (smem, start) = unsafe { window() };
        let src = unsafe { smem.add((at - start) as usize) } as *const u32;
        let mut i = thread::threadIdx_x();
        while i < bytes / 4 {
            unsafe { *out.add((SMEM_AT + i) as usize) = *src.add(i as usize) };
            i += thread::blockDim_x();
        }
    }

    /// `rt.cu`'s `fill_smem`: `bytes` at the tile at shared offset `at`, from `in`'s first bytes.
    #[inline(always)]
    unsafe fn fill_smem(at: u32, bytes: u32, input: GlT) {
        let (smem, start) = unsafe { window() };
        let dst = unsafe { smem.add((at - start) as usize) } as *mut u32;
        let src = input.raw_ptr as *const u32;
        let mut i = thread::threadIdx_x();
        while i < bytes / 4 {
            unsafe { *dst.add(i as usize) = *src.add(i as usize) };
            i += thread::blockDim_x();
        }
        thread::sync_threads();
    }

    /// `rt.cu`'s `gl_fl<R, C>`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 131072, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn gl_fl<const H: usize, const W: usize>(input: GlT, gout: GlT, out: *mut u32) {
        let w = group::warpid() as i32;
        let mut x = RtFl::<H, W>::new();
        unsafe {
            Warp::load_gl(&mut x, input, Coord::new(1, 2, w, 1));
            dump(&x, out);
            Warp::store_gl(gout, &x, Coord::new(0, 1, w, 0));
        }
    }

    /// `rt.cu`'s `chain_bf_plain<R, C>`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 131072, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn chain_bf_plain<const H: usize, const W: usize, const R: u32, const C: u32>(
        input: GlT,
        _gout: GlT,
        out: *mut u32,
    ) {
        let (_, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        let s: [StBf<R, C, false>; 4] = al.allocate();
        // Warp w's tile (`s[w]`), by offset: an index into the array would put it in local memory.
        let sw = StBf::<R, C, false>::at(s[0].base + StBf::<R, C, false>::BYTES * group::warpid());
        let w = group::warpid();
        let (mut x, mut y) = (RtFl::<H, W>::new(), RtFl::<H, W>::new());
        unsafe {
            Warp::load_gl(&mut x, input, Coord::new(1, 2, w as i32, 0));
            Warp::store(sw, &x);
            cuda_device::warp::sync_mask(0xffff_ffff);
            Warp::load(&mut y, sw);
            dump(&y, out);
            dump_smem(s[0].base, 4 * StBf::<R, C, false>::BYTES, out);
        }
    }

    /// `rt.cu`'s `chain_fp8_plain`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 131072, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn chain_fp8_plain(input: GlT, _gout: GlT, out: *mut u32) {
        type S = StFp8e4m3<16, 256, false>;
        let (_, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        let s: [S; 4] = al.allocate();
        let sw = S::at(s[0].base + S::BYTES * group::warpid());
        let w = group::warpid();
        let mut x = RtFl::<1, 16>::new();
        let mut q = RtFp8e4m3::<1, 8>::new();
        unsafe {
            Warp::load_gl(&mut x, input, Coord::new(1, 2, w as i32, 0));
            Warp::copy(&mut q, &x);
            dump(&q, out);
            Warp::store(sw, &q);
            dump_smem(s[0].base, 4 * S::BYTES, out);
        }
    }

    /// `rt.cu`'s `widen`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 131072, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn widen(input: GlT, _gout: GlT, out: *mut u32) {
        let (_, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        let src: StFp8e4m3<64, 256> = al.allocate();
        let dst: StBf<64, 256> = al.allocate();
        unsafe {
            fill_smem(src.base, StFp8e4m3::<64, 256>::BYTES, input);
            for c in 0..4u32 {
                let mut q = RtFp8e4m3::<1, 2>::new();
                let mut x = RtBf::<1, 4>::new();
                let at = out.add((c * BLOCK * 24) as usize);
                Warpgroup::load(&mut q, src.subtile::<64, 64>(0, c));
                dump(&q, at);
                Warp::copy(&mut x, &q);
                dump(&x, at.add((BLOCK * 8) as usize));
                let d = dst.subtile::<64, 64>(0, c);
                Warpgroup::store(d, &x);
            }
            dump_smem(dst.base, StBf::<64, 256>::BYTES, out);
        }
    }

    /// `rt.cu`'s `wg_bf<C>`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 131072, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn wg_bf<const W: usize, const C: u32>(input: GlT, _gout: GlT, out: *mut u32) {
        let (_, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        let s: StBf<64, C> = al.allocate();
        let w = group::warpid() as i32;
        let (mut x, mut y) = (RtFl::<1, W>::new(), RtFl::<1, W>::new());
        unsafe {
            Warp::load_gl(&mut x, input, Coord::new(1, 2, w, 0));
            Warpgroup::store(s, &x);
            thread::sync_threads();
            Warpgroup::load(&mut y, s);
            dump(&y, out);
            dump_smem(s.base, StBf::<64, C>::BYTES, out);
        }
    }

    /// `rt.cu`'s `fl_fl`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 131072, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn fl_fl(input: GlT, _gout: GlT, out: *mut u32) {
        type Sg = StFl<64, 32>;
        type Sw = StFl<16, 256>;
        let (_, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        let g: Sg = al.allocate();
        let s: [Sw; 4] = al.allocate();
        let sw = Sw::at(s[0].base + Sw::BYTES * group::warpid());
        let w = group::warpid();
        let (mut a, mut b) = (RtFl::<1, 2>::new(), RtFl::<1, 2>::new());
        let (mut x, mut y) = (RtFl::<1, 16>::new(), RtFl::<1, 16>::new());
        unsafe {
            Warp::load_gl(&mut a, input, Coord::new(1, 2, w as i32, 3));
            Warp::load_gl(&mut x, input, Coord::new(0, 1, w as i32, 0));
            Warpgroup::store(g, &a);
            Warp::store(sw, &x);
            thread::sync_threads();
            Warpgroup::load(&mut b, g);
            Warp::load(&mut y, sw);
            dump(&b, out);
            dump(&y, out.add((BLOCK * 32) as usize));
            dump_smem(g.base, Sg::BYTES + 4 * Sw::BYTES, out);
        }
    }

    /// `rt.cu`'s `copy_fl_bf`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 131072, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn copy_fl_bf(input: GlT, _gout: GlT, out: *mut u32) {
        type S = StBf<16, 128, false>;
        let (_, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        let s: [S; 4] = al.allocate();
        let sw = S::at(s[0].base + S::BYTES * group::warpid());
        let w = group::warpid();
        let (mut x, mut y) = (RtFl::<1, 8>::new(), RtFl::<1, 8>::new());
        let mut r = RtBf::<1, 8>::new();
        unsafe {
            Warp::load_gl(&mut x, input, Coord::new(1, 2, w as i32, 1));
            Warp::copy(&mut r, &x);
            Warp::copy(&mut y, &r);
            dump(&r, out);
            dump(&y, out.add((BLOCK * 32) as usize));
            Warp::store(sw, &r);
            dump_smem(s[0].base, 4 * S::BYTES, out);
        }
    }

    /// `rt.cu`'s `fills`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 131072, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn fills(_input: GlT, _gout: GlT, out: *mut u32) {
        let mut a = RtFl::<1, 4>::new();
        let mut b = RtBf::<2, 2>::new();
        let mut c = ColVecOf::<RtFl<2, 4>>::new();
        let mut d = RowVec::<RtBf<1, 4>>::new();
        let mut e = RowVec::<RtFl<1, 3>>::new();
        a.fill(-2.5);
        b.fill(Bf16(0xC1B4));
        c.fill(3.0e-39);
        d.fill(Bf16(0x7FC1));
        e.fill(-0.0);
        unsafe {
            dump(&a, out);
            dump(&b, out.add((BLOCK * 32) as usize));
            dump_rv(&c.data, out.add((BLOCK * 48) as usize));
            dump_rv(&d.data, out.add((BLOCK * 52) as usize));
            dump_rv(&e.data, out.add((BLOCK * 60) as usize));
        }
    }

    /// `rt.cu`'s `queries`.
    #[kernel]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 131072, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn queries(_input: GlT, _gout: GlT, out: *mut u32) {
        let o = unsafe { out.add(thread::threadIdx_x() as usize * 9) };
        unsafe {
            *o = group::laneid();
            *o.add(1) = group::warpid();
            *o.add(2) = group::warpgroupid();
            *o.add(3) = Warp::laneid();
            *o.add(4) = Warp::warpid();
            *o.add(5) = Warp::groupid();
            *o.add(6) = Warpgroup::laneid();
            *o.add(7) = Warpgroup::warpid();
            *o.add(8) = Warpgroup::groupid();
        }
    }

    // Each kernel's shared tiles fit its window.
    const _: () = assert!(4 * StBf::<16, 256, false>::BYTES <= SMEM);
    const _: () = assert!(StFp8e4m3::<64, 256>::BYTES + StBf::<64, 256>::BYTES + 1024 <= SMEM);
    const _: () = assert!(StFl::<64, 32>::BYTES + 4 * StFl::<16, 256>::BYTES + 1024 <= SMEM);
    const _: () = assert!(<[StBf<16, 256, false>; 4] as Shared>::BYTES <= SMEM);
}

type TkCases = unsafe extern "C" fn() -> i32;
type TkName = unsafe extern "C" fn(i32) -> *const c_char;
type TkRun = unsafe extern "C" fn(i32, *const c_void, *mut c_void, *mut c_void) -> i32;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// One case: its name and the port's launch, over the input and the output.
struct Case {
    name: &'static str,
    ours: fn(&kernels::LoadedModule, &CudaStream, u64, u64) -> Res<()>,
}

/// The input's and output's tensors at `input` and past `out`'s dump words.
fn views(input: u64, out: u64) -> (GlT, GlT) {
    let [b, d, r] = IN_DIMS;
    let [ob, od, or] = OUT_DIMS;
    (
        Gl::new(input as *mut f32, b, d, r, COLS),
        Gl::new(
            (out + 4 * u64::from(DUMP_WORDS)) as *mut f32,
            ob,
            od,
            or,
            COLS,
        ),
    )
}

const ONE: LaunchConfig1D = LaunchConfig1D::new(1, BLOCK, SMEM);

macro_rules! case {
    ($name:literal, $k:ident, $prep:ident $(, $g:literal)*) => {
        Case {
            name: $name,
            ours: |m, s, input, out| {
                let (i, o) = views(input, out);
                let prep = m.$prep::<$($g),*>(ONE)?;
                // SAFETY: `input` and `out` hold the tensors `views` describes and the dump words.
                unsafe { m.$k::<$($g),*>(s, &prep, i, o, out as *mut u32)? };
                Ok(())
            },
        }
    };
}

/// `rt.cu`'s `CASES_`, in order.
const CASES: &[Case] = &[
    case!("gl_fl_16x64", gl_fl, prepare_gl_fl, 1, 4),
    case!("gl_fl_32x128", gl_fl, prepare_gl_fl, 2, 8),
    case!(
        "chain_bf_plain_16x256",
        chain_bf_plain,
        prepare_chain_bf_plain,
        1,
        16,
        16,
        256
    ),
    case!(
        "chain_bf_plain_32x64",
        chain_bf_plain,
        prepare_chain_bf_plain,
        2,
        4,
        32,
        64
    ),
    case!(
        "chain_fp8_plain_16x256",
        chain_fp8_plain,
        prepare_chain_fp8_plain
    ),
    case!("widen_fp8_bf_64x256", widen, prepare_widen),
    case!("wg_bf_64x64", wg_bf, prepare_wg_bf, 4, 64),
    case!("wg_bf_64x128", wg_bf, prepare_wg_bf, 8, 128),
    case!("wg_bf_64x256", wg_bf, prepare_wg_bf, 16, 256),
    case!("fl_fl_64x32_16x256", fl_fl, prepare_fl_fl),
    case!("copy_fl_bf_16x128", copy_fl_bf, prepare_copy_fl_bf),
    case!("fills", fills, prepare_fills),
    Case {
        name: "queries",
        ours: |m, s, input, out| {
            let (i, o) = views(input, out);
            let prep = m.prepare_queries(LaunchConfig1D::new(1, QUERY_BLOCK, SMEM))?;
            // SAFETY: `out` holds 9 words for each of the block's threads.
            unsafe { m.queries(s, &prep, i, o, out as *mut u32)? };
            Ok(())
        },
    },
];

/// The input tensor's f32 bits: a sweep across the exponents (both signs) with the edges every
/// conversion reaches at fixed strides, so each tile and every lane's registers see some.
fn input() -> Vec<u8> {
    let edges: [u32; 24] = [
        0x0000_0000, // +0
        0x8000_0000, // -0
        0x7F80_0000, // +inf
        0xFF80_0000, // -inf
        0x7FC0_0000, // NaN
        0xFFC0_0001, // -NaN with a payload
        0x7F80_0001, // signalling NaN
        0x0000_0001, // the least subnormal
        0x807F_FFFF, // -the greatest subnormal
        0x3F80_8000, // 1 + 2^-8: a bf16 tie to even (down)
        0x3F81_8000, // a bf16 tie to even (up)
        0x3F80_7FFF, // just below a tie
        0x43E0_0000, // 448, e4m3's max
        0x43E8_0000, // 464: e4m3's tie at the top
        0x43F0_0000, // 480: past it, saturates
        0x4E6E_6B28, // 1e9
        0xC2F0_0000, // -120
        0x3B80_0000, // 2^-8, an e4m3 subnormal
        0x3A80_0000, // 2^-10
        0x3B40_0000, // 0.0029296875
        0xBF00_0000, // -0.5
        0x3EAA_AAAB, // 1/3
        0x7F7F_FFFF, // f32's max: bf16 rounds to inf
        0x0080_0000, // f32's least normal
    ];
    let n = (IN_DIMS[0] * IN_DIMS[1] * IN_DIMS[2] * COLS) as usize;
    let mut state: u32 = 0x9E37_79B9;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    (0..n)
        .flat_map(|i| {
            let r = next();
            let bits = if i % 7 == 3 {
                edges[(i / 7) % edges.len()]
            } else {
                // 2^-20 .. 2^12: through e4m3's subnormals to past its max, both signs.
                (r & 0x8000_0000) | ((107 + (r >> 24) % 33) << 23) | (r & 0x007F_FFFF)
            };
            bits.to_le_bytes()
        })
        .collect()
}

/// Runs every case through both builds; returns how many differ.
pub fn run(
    ctx: &std::sync::Arc<CudaContext>,
    stream: &CudaStream,
    tk: &libloading::Library,
) -> Res<u32> {
    let module = unsafe { kernels::load(ctx) }?;
    let (cases, name, run): (TkCases, TkName, TkRun) = unsafe {
        (
            *tk.get(b"tkfix_rt_cases")?,
            *tk.get(b"tkfix_rt_name")?,
            *tk.get(b"tkfix_rt_run")?,
        )
    };
    let n = unsafe { cases() };
    assert_eq!(
        n as usize,
        CASES.len(),
        "rt.cu has {n} cases, rt.rs {}",
        CASES.len()
    );
    let input = DeviceBuffer::from_host(stream, &input())?;
    let out_bytes = 4 * (DUMP_WORDS + OUT_DIMS[0] * OUT_DIMS[1] * OUT_DIMS[2] * COLS) as usize;
    let mut failed = 0;
    for (i, c) in CASES.iter().enumerate() {
        let theirs_name = unsafe { CStr::from_ptr(name(i as i32)) }.to_str()?;
        assert_eq!(
            theirs_name, c.name,
            "case {i}: rt.cu names it {theirs_name}"
        );
        let ours: DeviceBuffer<u8> = DeviceBuffer::from_host(stream, &vec![0xA5; out_bytes])?;
        let theirs: DeviceBuffer<u8> = DeviceBuffer::from_host(stream, &vec![0xA5; out_bytes])?;
        (c.ours)(&module, stream, input.cu_deviceptr(), ours.cu_deviceptr())?;
        let e = unsafe {
            run(
                i as i32,
                input.cu_deviceptr() as *const c_void,
                theirs.cu_deviceptr() as *mut c_void,
                stream.cu_stream() as *mut c_void,
            )
        };
        assert_eq!(e, 0, "{}: TK's launch returned {e}", c.name);
        stream.synchronize()?;
        let (a, b) = (ours.to_host_vec(stream)?, theirs.to_host_vec(stream)?);
        let at: Vec<usize> = (0..a.len() / 4)
            .filter(|&j| a[4 * j..4 * j + 4] != b[4 * j..4 * j + 4])
            .collect();
        if at.is_empty() {
            println!("FIXTURE rt/{} IDENTICAL ({} bytes)", c.name, a.len());
        } else {
            println!(
                "FIXTURE rt/{} DIFFER {}/{} words",
                c.name,
                at.len(),
                a.len() / 4
            );
            let word = |v: &[u8], j: usize| {
                u32::from_le_bytes([v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]])
            };
            let show: Vec<String> = at
                .iter()
                .take(16)
                .map(|&j| format!("{j}:{:08x}/{:08x}", word(&a, j), word(&b, j)))
                .collect();
            println!(
                "  first differing words (index:ours/TK): {}",
                show.join(" ")
            );
            failed += 1;
        }
    }
    Ok(failed)
}
