//! #30's fixture: register vectors and their moves (`rv`, `sv::warp::copy`) against `tk/rv.cu`,
//! which runs the same cases through ThunderKittens. Every case is one block of 4 warps, each on
//! row `w` of a `[ROWS, COLS]` view of the input: a register vector starts as a per-thread
//! sentinel, is loaded, and every thread writes all its slots to the output's head as whole
//! words; it is then stored to a view of the output past `HEAD`, or to a shared vector of 0xA5
//! bytes whose every byte is written there. The harness compares the outputs byte for byte. The
//! case list (order and names) is `rv.cu`'s `NAMES`.

use std::ffi::{CStr, c_char, c_void};

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::shared::DynamicSharedArray;
use cuda_device::{cuda_module, kernel, launch_contract, thread, warp};

use scratchy_target_cuda_tiles::alloc::TmaSwizzleAllocator;
use scratchy_target_cuda_tiles::convert::Convertor;
use scratchy_target_cuda_tiles::dtype::{Bf16, Dtype, F32x2, Fp8e4m3};
use scratchy_target_cuda_tiles::gl::{Coord, Gl};
use scratchy_target_cuda_tiles::rv::{Rv, RvOrtho};
use scratchy_target_cuda_tiles::st::Shared;
use scratchy_target_cuda_tiles::sv::{self, Sv};
use scratchy_target_cuda_tiles::sync::WARP;
use scratchy_target_cuda_tiles::util::Move;

/// Dynamic shared memory per case (`rv.cu`'s `SMEM`).
const SMEM: u32 = 32 * 1024;
/// Threads per block: 4 warps, one warpgroup.
const BLOCK: u32 = 128;
/// The output's head, where the register dumps go (`rv.cu`'s `HEAD`).
const HEAD: u32 = 16 * 1024;
/// The view every case reads and writes: `[ROWS, COLS]` elements of its dtype.
const ROWS: u32 = 4;
const COLS: u32 = 2048;

// `#[launch_contract]` takes literals: the constants above must agree with them.
const _: () = assert!(SMEM == 32768, "launch_contract's dynamic_shared is SMEM");
const _: () = assert!(BLOCK == 128, "launch_contract's block is BLOCK");
const _: () = assert!(ROWS * WARP == BLOCK, "a row per warp");

#[cuda_module]
pub mod kernels {
    use super::*;

    /// A register element's bits as one word (a bf16 zero-extended), and back (`rv.cu`'s
    /// `bits_of`, `put_bits`).
    pub trait Bits: Dtype {
        fn of(bits: u32) -> Self;
        fn bits(self) -> u32;
    }
    impl Bits for f32 {
        #[inline(always)]
        fn of(bits: u32) -> f32 {
            f32::from_bits(bits)
        }
        #[inline(always)]
        fn bits(self) -> u32 {
            self.to_bits()
        }
    }
    impl Bits for Bf16 {
        #[inline(always)]
        fn of(bits: u32) -> Bf16 {
            Bf16(bits as u16)
        }
        #[inline(always)]
        fn bits(self) -> u32 {
            u32::from(self.0)
        }
    }
    impl Bits for i32 {
        #[inline(always)]
        fn of(bits: u32) -> i32 {
            bits as i32
        }
        #[inline(always)]
        fn bits(self) -> u32 {
            self as u32
        }
    }

    /// `rv.cu`'s `sentinel<T>(tid, i)`.
    #[inline(always)]
    fn sentinel<T: Dtype>(tid: u32, i: u32) -> u32 {
        if T::BYTES == 4 {
            0xFFA5_0000 | (tid << 8) | i
        } else {
            (0xA5A5 ^ (tid * 16 + i)) & 0xFFFF
        }
    }

    #[inline(always)]
    fn prefill<T: Bits, const L: u32, const OUTER: usize>(r: &mut Rv<T, L, OUTER>) {
        let tid = thread::threadIdx_x();
        for i in 0..OUTER {
            r.data[i] = T::of(sentinel::<T>(tid, i as u32));
        }
    }

    #[inline(always)]
    unsafe fn dump<T: Bits, const L: u32, const OUTER: usize>(r: &Rv<T, L, OUTER>, out: *mut u8) {
        let o = out as *mut u32;
        let tid = thread::threadIdx_x() as usize;
        for i in 0..OUTER {
            unsafe { *o.add(tid * OUTER + i) = r.data[i].bits() };
        }
    }

    /// The `[ROWS, COLS]` view of `p` as `U`.
    #[inline(always)]
    fn view<U: Dtype>(p: *mut u8) -> Gl<U, 1, 1, -1, -1> {
        Gl::new(p as *mut U, 1, 1, ROWS, COLS)
    }

    #[inline(always)]
    fn warpid() -> u32 {
        thread::threadIdx_x() / WARP
    }

    /// Element `w` of an array of four, by constant indices only.
    #[inline(always)]
    fn pick<S: Shared>(a: [S; 4], w: u32) -> S {
        match w {
            0 => a[0],
            1 => a[1],
            2 => a[2],
            _ => a[3],
        }
    }

    /// The dynamic window's allocator (`tma_swizzle_allocator al(__shm)`).
    #[inline(always)]
    fn allocator() -> TmaSwizzleAllocator {
        let smem = DynamicSharedArray::<u8, 16>::get_raw();
        TmaSwizzleAllocator::new(unsafe { cuda_device::shared::cvta_generic_to_shared_u32(smem) })
    }

    /// `rv.cu`'s `gl_rt<T, L, Uin, Uout>`.
    #[inline(always)]
    unsafe fn gl_rt<
        T: Bits + Convertor<Uin>,
        Uin: Dtype,
        Uout: Dtype + Convertor<T>,
        const L: u32,
        const OUTER: usize,
    >(
        inp: *const u8,
        out: *mut u8,
    ) {
        let src = view::<Uin>(inp as *mut u8);
        let dst = view::<Uout>(out.wrapping_add(HEAD as usize));
        let w = warpid() as i32;
        let mut r = Rv::<T, L, OUTER>::splat(T::of(0));
        prefill(&mut r);
        unsafe {
            r.load(src, Coord::new(0, 0, w, 1));
            dump(&r, out);
            r.store(dst, Coord::new(0, 0, w, 2));
        }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn gl_rt_fl_bf<const L: u32, const OUTER: usize>(inp: *const u8, out: *mut u8) {
        unsafe { gl_rt::<f32, Bf16, Bf16, L, OUTER>(inp, out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn gl_rt_fl_fl<const L: u32, const OUTER: usize>(inp: *const u8, out: *mut u8) {
        unsafe { gl_rt::<f32, f32, f32, L, OUTER>(inp, out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn gl_rt_fl_fp8<const L: u32, const OUTER: usize>(inp: *const u8, out: *mut u8) {
        unsafe { gl_rt::<f32, f32, Fp8e4m3, L, OUTER>(inp, out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn gl_rt_bf_bf<const L: u32, const OUTER: usize>(inp: *const u8, out: *mut u8) {
        unsafe { gl_rt::<Bf16, Bf16, Bf16, L, OUTER>(inp, out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn gl_rt_int<const L: u32, const OUTER: usize>(inp: *const u8, out: *mut u8) {
        unsafe { gl_rt::<i32, i32, i32, L, OUTER>(inp, out) }
    }

    /// `rv.cu`'s `fill`: elements `0 .. L` of row `w` of the input into `a`, lane-strided.
    #[inline(always)]
    unsafe fn fill<U: Dtype, const L: u32>(a: Sv<U, L>, inp: *const u8, w: u32) {
        let src = (inp as *const U).wrapping_add((w * COLS) as usize);
        let mut i = thread::threadIdx_x() % WARP;
        while i < Sv::<U, L>::LENGTH {
            unsafe { *a.ptr(i) = *src.add(i as usize) };
            i += WARP;
        }
    }

    /// `rv.cu`'s `poison`: every word of `b`, 0xA5 bytes.
    #[inline(always)]
    unsafe fn poison<U: Dtype, const L: u32>(b: Sv<U, L>) {
        let raw = b.ptr(0) as *mut u32;
        let mut j = thread::threadIdx_x() % WARP;
        while j < Sv::<U, L>::BYTES / 4 {
            unsafe { *raw.add(j as usize) = 0xA5A5_A5A5 };
            j += WARP;
        }
    }

    /// `rv.cu`'s `dump_sv`: `b`'s words past `HEAD`, warp `w`'s at `w * sizeof(SV)`.
    #[inline(always)]
    unsafe fn dump_sv<U: Dtype, const L: u32>(b: Sv<U, L>, out: *mut u8, w: u32) {
        let raw = b.ptr(0) as *const u32;
        let words = Sv::<U, L>::BYTES / 4;
        let o = (out.wrapping_add(HEAD as usize) as *mut u32).wrapping_add((w * words) as usize);
        let mut j = thread::threadIdx_x() % WARP;
        while j < words {
            unsafe { *o.add(j as usize) = *raw.add(j as usize) };
            j += WARP;
        }
    }

    /// `rv.cu`'s `sv_rt<T, L, U>`.
    #[inline(always)]
    unsafe fn sv_rt<
        T: Bits + Convertor<U>,
        U: Move + Convertor<T>,
        const L: u32,
        const OUTER: usize,
    >(
        inp: *const u8,
        out: *mut u8,
    ) {
        let mut al = allocator();
        let a: [Sv<U, L>; 4] = al.allocate();
        let b: [Sv<U, L>; 4] = al.allocate();
        let w = warpid();
        let (a, b) = (pick(a, w), pick(b, w));
        unsafe {
            fill(a, inp, w);
            poison(b);
            warp::sync_mask(0xffff_ffff);
            let mut r = Rv::<T, L, OUTER>::splat(T::of(0));
            prefill(&mut r);
            r.load_sv(a);
            dump(&r, out);
            r.store_sv(b);
            warp::sync_mask(0xffff_ffff);
            dump_sv(b, out, w);
        }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn sv_rt_fl_bf<const L: u32, const OUTER: usize>(inp: *const u8, out: *mut u8) {
        unsafe { sv_rt::<f32, Bf16, L, OUTER>(inp, out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn sv_rt_fl_fl<const L: u32, const OUTER: usize>(inp: *const u8, out: *mut u8) {
        unsafe { sv_rt::<f32, f32, L, OUTER>(inp, out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn sv_rt_int<const L: u32, const OUTER: usize>(inp: *const u8, out: *mut u8) {
        unsafe { sv_rt::<i32, i32, L, OUTER>(inp, out) }
    }

    /// `rv.cu`'s `sv_copy<L>`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn sv_copy<const L: u32>(inp: *const u8, out: *mut u8) {
        let mut al = allocator();
        let a: [Sv<Bf16, L>; 4] = al.allocate();
        let b: [Sv<Fp8e4m3, L>; 4] = al.allocate();
        let w = warpid();
        let (a, b) = (pick(a, w), pick(b, w));
        unsafe {
            fill(a, inp, w);
            poison(b);
            warp::sync_mask(0xffff_ffff);
            sv::warp::copy(b, a);
            warp::sync_mask(0xffff_ffff);
            dump_sv(b, out, w);
        }
    }

    #[inline(always)]
    fn prefill_cv() -> RvOrtho<f32, 1> {
        let tid = thread::threadIdx_x();
        let mut v = RvOrtho::<f32, 1>::new();
        v.data[0][0] = F32x2([
            f32::of(sentinel::<f32>(tid, 0)),
            f32::of(sentinel::<f32>(tid, 1)),
        ]);
        v
    }

    #[inline(always)]
    unsafe fn dump_cv(v: RvOrtho<f32, 1>, out: *mut u8) {
        let o = out as *mut u32;
        let tid = thread::threadIdx_x() as usize;
        let [x, y] = v.data[0][0].0;
        unsafe {
            *o.add(tid * 2) = x.to_bits();
            *o.add(tid * 2 + 1) = y.to_bits();
        }
    }

    /// `rv.cu`'s `cv_gl<Uin, Uout, WG>`.
    #[inline(always)]
    unsafe fn cv_gl<Uin: Dtype, Uout: Dtype + Convertor<f32>, const WG: bool>(
        inp: *const u8,
        out: *mut u8,
    ) where
        f32: Convertor<Uin>,
    {
        let src = view::<Uin>(inp as *mut u8);
        let dst = view::<Uout>(out.wrapping_add(HEAD as usize));
        let w = warpid() as i32;
        let mut v = prefill_cv();
        unsafe {
            if WG {
                v.warpgroup_load(src, Coord::new(0, 0, 1, 3));
            } else {
                v.load(src, Coord::new(0, 0, w, 5));
            }
            dump_cv(v, out);
            v.store(dst, Coord::new(0, 0, w, 7));
        }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn cv_gl_fl_fl<const WG: bool>(inp: *const u8, out: *mut u8) {
        unsafe { cv_gl::<f32, f32, WG>(inp, out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn cv_gl_fl_bf<const WG: bool>(inp: *const u8, out: *mut u8) {
        unsafe { cv_gl::<f32, Bf16, WG>(inp, out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn cv_gl_bf_fl<const WG: bool>(inp: *const u8, out: *mut u8) {
        unsafe { cv_gl::<Bf16, f32, WG>(inp, out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn cv_gl_bf_bf<const WG: bool>(inp: *const u8, out: *mut u8) {
        unsafe { cv_gl::<Bf16, Bf16, WG>(inp, out) }
    }

    /// `rv.cu`'s `cv_sv<WG>`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn cv_sv<const WG: bool>(inp: *const u8, out: *mut u8) {
        let mut al = allocator();
        let tid = thread::threadIdx_x();
        let w = warpid();
        let mut v = prefill_cv();
        unsafe {
            if WG {
                let a: Sv<f32, 64> = al.allocate();
                if tid < 64 {
                    *a.ptr(tid) = *(inp as *const f32).add(tid as usize);
                }
                thread::sync_threads();
                v.warpgroup_load_sv(a);
            } else {
                let a: [Sv<f32, 16>; 4] = al.allocate();
                let a = pick(a, w);
                fill(a, inp, w);
                warp::sync_mask(0xffff_ffff);
                v.load_sv(a);
            }
            dump_cv(v, out);
        }
    }
}

type TkCases = unsafe extern "C" fn() -> i32;
type TkName = unsafe extern "C" fn(i32) -> *const c_char;
type TkRun = unsafe extern "C" fn(i32, *const c_void, *mut c_void, *mut c_void) -> i32;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// One case: its name and the port's launch over `(input, out)`.
struct Case {
    name: &'static str,
    ours: fn(&kernels::LoadedModule, &CudaStream, u64, u64) -> Res<()>,
}

const ONE: LaunchConfig1D = LaunchConfig1D::new(1, BLOCK, SMEM);

macro_rules! case {
    ($name:literal, $k:ident, $prep:ident, $($g:literal),+) => {
        Case {
            name: $name,
            ours: |m, s, i, o| {
                let prep = m.$prep::<$($g),+>(ONE)?;
                // SAFETY: `i` holds the input view and `o` the head and the output view.
                unsafe { m.$k::<$($g),+>(s, &prep, i as *const u8, o as *mut u8)? };
                Ok(())
            },
        }
    };
}

/// `rv.cu`'s `NAMES`, in order: a naive `L` takes `OUTER = (L / 16 + 1) / 2`.
const CASES: &[Case] = &[
    case!("gl_fl_bf_256", gl_rt_fl_bf, prepare_gl_rt_fl_bf, 256, 8),
    case!("gl_fl_bf_48", gl_rt_fl_bf, prepare_gl_rt_fl_bf, 48, 2),
    case!("gl_fl_fl_16", gl_rt_fl_fl, prepare_gl_rt_fl_fl, 16, 1),
    case!("gl_fl_fl_512", gl_rt_fl_fl, prepare_gl_rt_fl_fl, 512, 16),
    case!("gl_fl_fp8_256", gl_rt_fl_fp8, prepare_gl_rt_fl_fp8, 256, 8),
    case!("gl_fl_fp8_48", gl_rt_fl_fp8, prepare_gl_rt_fl_fp8, 48, 2),
    case!("gl_bf_bf_32", gl_rt_bf_bf, prepare_gl_rt_bf_bf, 32, 1),
    case!("gl_int_128", gl_rt_int, prepare_gl_rt_int, 128, 4),
    case!("gl_int_80", gl_rt_int, prepare_gl_rt_int, 80, 3),
    case!("sv_fl_bf_256", sv_rt_fl_bf, prepare_sv_rt_fl_bf, 256, 8),
    case!("sv_fl_bf_48", sv_rt_fl_bf, prepare_sv_rt_fl_bf, 48, 2),
    case!("sv_fl_fl_16", sv_rt_fl_fl, prepare_sv_rt_fl_fl, 16, 1),
    case!("sv_fl_fl_128", sv_rt_fl_fl, prepare_sv_rt_fl_fl, 128, 4),
    case!("sv_int_48", sv_rt_int, prepare_sv_rt_int, 48, 2),
    case!("copy_fp8_bf_256", sv_copy, prepare_sv_copy, 256),
    case!("copy_fp8_bf_512", sv_copy, prepare_sv_copy, 512),
    case!("copy_fp8_bf_48", sv_copy, prepare_sv_copy, 48),
    case!("cv_gl_fl_fl", cv_gl_fl_fl, prepare_cv_gl_fl_fl, false),
    case!("cv_gl_fl_bf", cv_gl_fl_bf, prepare_cv_gl_fl_bf, false),
    case!("cv_gl_bf_fl", cv_gl_bf_fl, prepare_cv_gl_bf_fl, false),
    case!("cv_gl_bf_bf", cv_gl_bf_bf, prepare_cv_gl_bf_bf, false),
    case!("cv_wg_gl_fl", cv_gl_fl_fl, prepare_cv_gl_fl_fl, true),
    case!("cv_sv_fl", cv_sv, prepare_cv_sv, false),
    case!("cv_wg_sv_fl", cv_sv, prepare_cv_sv, true),
];

/// The input view as f32: every 7th value (on average) a special the conversions treat apart
/// (signed zeros, infinities, NaN, e4m3's saturation edge ±448/±464, f32 subnormals, e4m3's
/// smallest subnormal), the rest of either sign with a random mantissa over 2^-12 .. 2^9, so
/// bf16 rounds and e4m3 rounds and saturates. As bf16 the high halves are those values and the
/// low halves arbitrary bits; as i32, every bit pattern.
fn input() -> Vec<u8> {
    const SPECIAL: [f32; 16] = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        448.0,
        -448.0,
        464.0,
        -465.0,
        1e-9,
        1e-40,
        -1e-40,
        f32::MAX,
        f32::MIN_POSITIVE,
        0.001_953_125,
        -0.003,
    ];
    (0..ROWS * COLS)
        .flat_map(|i| {
            let h = i.wrapping_mul(2_654_435_761).rotate_left(13) ^ i;
            let v = if h % 7 == 0 {
                SPECIAL[(h >> 8) as usize % SPECIAL.len()]
            } else {
                let mant = h.wrapping_mul(0x9E37_79B9) >> 9;
                f32::from_bits((h & 0x8000_0000) | ((115 + (h >> 3) % 22) << 23) | mant)
            };
            v.to_le_bytes()
        })
        .collect()
}

/// The output: the head, then the view as f32.
const OUT: usize = (HEAD + ROWS * COLS * 4) as usize;

/// Prints a case's verdict over two byte strings; returns whether they are identical.
fn verdict(name: &str, a: &[u8], b: &[u8]) -> bool {
    let differ = a.iter().zip(b).filter(|(x, y)| x != y).count();
    if differ == 0 {
        println!("FIXTURE rv/{name} IDENTICAL ({} bytes)", a.len());
        return true;
    }
    println!("FIXTURE rv/{name} DIFFER {differ}/{} bytes", a.len());
    let show: Vec<String> = (0..a.len())
        .filter(|&j| a[j] != b[j])
        .take(16)
        .map(|j| format!("{j}:{:02x}/{:02x}", a[j], b[j]))
        .collect();
    println!(
        "  first differing bytes (offset:ours/TK): {}",
        show.join(" ")
    );
    false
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
            *tk.get(b"tkfix_rv_cases")?,
            *tk.get(b"tkfix_rv_name")?,
            *tk.get(b"tkfix_rv_run")?,
        )
    };
    let n = unsafe { cases() };
    assert_eq!(
        n as usize,
        CASES.len(),
        "rv.cu has {n} cases, rv.rs {}",
        CASES.len()
    );
    let input = DeviceBuffer::from_host(stream, &input())?;
    let mut failed = 0;
    for (i, c) in CASES.iter().enumerate() {
        let theirs_name = unsafe { CStr::from_ptr(name(i as i32)) }.to_str()?;
        assert_eq!(
            theirs_name, c.name,
            "case {i}: rv.cu names it {theirs_name}"
        );
        let ours = DeviceBuffer::from_host(stream, &vec![0xA5u8; OUT])?;
        let theirs = DeviceBuffer::from_host(stream, &vec![0xA5u8; OUT])?;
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
        if !verdict(c.name, &a, &b) {
            failed += 1;
        }
    }
    Ok(failed)
}
