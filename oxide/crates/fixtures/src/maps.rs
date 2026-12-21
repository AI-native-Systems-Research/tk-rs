//! #31's fixture: elementwise maps and reductions on register vectors and on `rt_fl<16, 32>` (the
//! spike's), `rt_fl<16, 64>` (attention's scores) and `rt_fl<32, 32>` (two base-tile rows),
//! against `tk/maps.cu`, which runs the same cases through ThunderKittens. Every case is one
//! block of 4 warps; each thread fills its registers straight from the input's `X` and `Y` words
//! (a naive vector's unheld half slot too), warp `w` takes scalar `S[w]`, and every op's
//! registers (a reduction's one value) are written to that op's region of the output as whole
//! words. The harness compares the outputs byte for byte, and names the ops whose regions differ.
//! The case list (order and names) is `maps.cu`'s `NAMES`.

use std::ffi::{CStr, c_char, c_void};

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{cuda_module, kernel, launch_contract, thread};

use scratchy_target_cuda_tiles::base_ops::{FmaAxCtB, Mul, Sub};
use scratchy_target_cuda_tiles::dtype::{Bf16, Dtype, F32x2};
use scratchy_target_cuda_tiles::fmath;
use scratchy_target_cuda_tiles::group::Warp;
use scratchy_target_cuda_tiles::maps::Map;
use scratchy_target_cuda_tiles::reductions::Reduce;
use scratchy_target_cuda_tiles::rt::{ColVecOf, RtFl};
use scratchy_target_cuda_tiles::rv::{Rv, RvOrtho};
use scratchy_target_cuda_tiles::sync::WARP;
use scratchy_target_cuda_tiles::unroll;

/// Threads per block: 4 warps.
const THREADS: u32 = 128;
/// The input's regions, in f32 words (`maps.cu`'s `X`, `Y`, `S`).
const X: u32 = 0;
const Y: u32 = 4096;
const S: u32 = 8192;
/// An op's region in words: 32 per thread (an `rt_fl<16, 64>` or `rt_fl<32, 32>`).
const REGION: u32 = THREADS * 32;

// `#[launch_contract]` takes literals: the constants above must agree with them.
const _: () = assert!(THREADS == 128, "launch_contract's block is THREADS");
const _: () = assert!(THREADS == 4 * WARP, "4 warps, one scalar each");

/// The op ids, in `maps.cu`'s order; a region's index is its op's.
const OPS: [&str; 36] = [
    "zero",
    "one",
    "pos_infty",
    "neg_infty",
    "exp",
    "exp2",
    "abs",
    "add",
    "sub",
    "mul",
    "div",
    "max",
    "min",
    "add_s",
    "sub_s",
    "mul_s",
    "div_s",
    "max_s",
    "min_s",
    "apply",
    "copy_bf",
    "copy_fl",
    "mul_add",
    "sum",
    "max_val",
    "min_val",
    "sum_onto",
    "max_onto",
    "min_onto",
    "row_map_sub",
    "row_map_mul",
    "row_map_fma",
    "row_sum",
    "row_max",
    "row_sum_onto",
    "row_max_onto",
];

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `maps.cu`'s op ids.
    pub mod op {
        pub const ZERO: u32 = 0;
        pub const ONE: u32 = 1;
        pub const POS_INFTY: u32 = 2;
        pub const NEG_INFTY: u32 = 3;
        pub const EXP: u32 = 4;
        pub const EXP2: u32 = 5;
        pub const ABS: u32 = 6;
        pub const ADD: u32 = 7;
        pub const SUB: u32 = 8;
        pub const MUL: u32 = 9;
        pub const DIV: u32 = 10;
        pub const MAX: u32 = 11;
        pub const MIN: u32 = 12;
        pub const ADD_S: u32 = 13;
        pub const SUB_S: u32 = 14;
        pub const MUL_S: u32 = 15;
        pub const DIV_S: u32 = 16;
        pub const MAX_S: u32 = 17;
        pub const MIN_S: u32 = 18;
        pub const APPLY: u32 = 19;
        pub const COPY_BF: u32 = 20;
        pub const COPY_FL: u32 = 21;
        pub const MUL_ADD: u32 = 22;
        pub const SUM: u32 = 23;
        pub const MAX_VAL: u32 = 24;
        pub const MIN_VAL: u32 = 25;
        pub const SUM_ONTO: u32 = 26;
        pub const MAX_ONTO: u32 = 27;
        pub const MIN_ONTO: u32 = 28;
        pub const ROW_MAP_SUB: u32 = 29;
        pub const ROW_MAP_MUL: u32 = 30;
        pub const ROW_MAP_FMA: u32 = 31;
        pub const ROW_SUM: u32 = 32;
        pub const ROW_MAX: u32 = 33;
        pub const ROW_SUM_ONTO: u32 = 34;
        pub const ROW_MAX_ONTO: u32 = 35;
    }
    use op::*;

    /// A register element's bits as one word (a bf16 zero-extended), and back.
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

    #[inline(always)]
    fn tid() -> u32 {
        thread::threadIdx_x()
    }

    /// `maps.cu`'s `region(out, op)`.
    #[inline(always)]
    fn region(out: *mut u8, op: u32) -> *mut u32 {
        (out as *mut u32).wrapping_add((op * REGION) as usize)
    }

    /// `maps.cu`'s `put1`.
    #[inline(always)]
    unsafe fn put1(out: *mut u8, op: u32, v: f32) {
        unsafe { *region(out, op).add(tid() as usize) = v.to_bits() };
    }

    /// Word `at + i` of the input.
    #[inline(always)]
    unsafe fn word(inp: *const u8, i: u32) -> u32 {
        unsafe { *(inp as *const u32).add(i as usize) }
    }

    /// Warp `w`'s scalar.
    #[inline(always)]
    unsafe fn scalar<T: Bits>(inp: *const u8) -> T {
        unsafe { T::of(word(inp, S + tid() / WARP)) }
    }

    /// `maps.cu`'s `fill_rv`.
    #[inline(always)]
    unsafe fn fill_rv<T: Bits, const L: u32, const OUTER: usize>(
        inp: *const u8,
        at: u32,
    ) -> Rv<T, L, OUTER> {
        let mut r = Rv::<T, L, OUTER>::splat(T::of(0));
        for i in 0..OUTER {
            r.data[i] = T::of(unsafe { word(inp, at + tid() * OUTER as u32 + i as u32) });
        }
        r
    }

    /// `maps.cu`'s `put_rv`.
    #[inline(always)]
    unsafe fn put_rv<T: Bits, const L: u32, const OUTER: usize>(
        out: *mut u8,
        op: u32,
        r: Rv<T, L, OUTER>,
    ) {
        let o = region(out, op);
        for i in 0..OUTER {
            unsafe { *o.add(tid() as usize * OUTER + i) = r.data[i].bits() };
        }
    }

    /// `maps.cu`'s f32 maps every case runs, `ZERO` through `MIN_S`, then `MUL_ADD`; `put`
    /// writes an op's result. `apply` is each case's own (its lambda's index differs).
    #[inline(always)]
    fn fl_maps<M: Map<T = f32>, P: Fn(u32, M)>(x: M, y: M, s: f32, put: P) {
        let mut r = x;
        Warp::zero(&mut r);
        put(ZERO, r);
        Warp::one(&mut r);
        put(ONE, r);
        Warp::pos_infty(&mut r);
        put(POS_INFTY, r);
        Warp::neg_infty(&mut r);
        put(NEG_INFTY, r);
        Warp::exp(&mut r, x);
        put(EXP, r);
        Warp::exp2(&mut r, x);
        put(EXP2, r);
        Warp::abs(&mut r, x);
        put(ABS, r);
        Warp::add(&mut r, x, y);
        put(ADD, r);
        Warp::sub(&mut r, x, y);
        put(SUB, r);
        Warp::mul(&mut r, x, y);
        put(MUL, r);
        Warp::div(&mut r, x, y);
        put(DIV, r);
        Warp::max(&mut r, x, y);
        put(MAX, r);
        Warp::min(&mut r, x, y);
        put(MIN, r);
        Warp::add(&mut r, x, s);
        put(ADD_S, r);
        Warp::sub(&mut r, x, s);
        put(SUB_S, r);
        Warp::mul(&mut r, x, s);
        put(MUL_S, r);
        Warp::div(&mut r, x, s);
        put(DIV_S, r);
        Warp::max(&mut r, x, s);
        put(MAX_S, r);
        Warp::min(&mut r, x, s);
        put(MIN_S, r);
        Warp::mul(&mut r, y, y);
        let t = r;
        Warp::add(&mut r, t, x);
        put(MUL_ADD, r);
    }

    /// `maps.cu`'s vector reductions, `SUM` through `MIN_ONTO`.
    #[inline(always)]
    unsafe fn fl_reductions<V: Reduce>(out: *mut u8, x: V, s: f32) {
        let mut m = 0.0;
        unsafe {
            Warp::sum_val(&mut m, x);
            put1(out, SUM, m);
            Warp::max_val(&mut m, x);
            put1(out, MAX_VAL, m);
            Warp::min_val(&mut m, x);
            put1(out, MIN_VAL, m);
            Warp::sum_val_onto(&mut m, x, s);
            put1(out, SUM_ONTO, m);
            Warp::max_val_onto(&mut m, x, s);
            put1(out, MAX_ONTO, m);
            Warp::min_val_onto(&mut m, x, s);
            put1(out, MIN_ONTO, m);
        }
    }

    /// `maps.cu`'s `apply` lambda on a vector element.
    #[inline(always)]
    fn rv_lambda(i: i32, v: f32) -> f32 {
        if i % 3 == 0 {
            v
        } else {
            fmath::sub(i as f32, v)
        }
    }

    /// `maps.cu`'s `rv_fl_case<L>`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn rv_fl_case<const L: u32, const OUTER: usize>(inp: *const u8, out: *mut u8) {
        unsafe {
            let x = fill_rv::<f32, L, OUTER>(inp, X);
            let y = fill_rv::<f32, L, OUTER>(inp, Y);
            let s: f32 = scalar(inp);
            fl_maps(x, y, s, |op, r| put_rv(out, op, r));
            let mut r = x;
            let t = r;
            Warp::apply(&mut r, t, rv_lambda);
            put_rv(out, APPLY, r);
            let mut b = Rv::<Bf16, L, OUTER>::splat(Bf16(0));
            Warp::copy(&mut b, &x);
            put_rv(out, COPY_BF, b);
            Warp::copy(&mut r, &b);
            put_rv(out, COPY_FL, r);
            fl_reductions(out, x, s);
        }
    }

    /// `maps.cu`'s `rv_int_case<L>`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn rv_int_case<const L: u32, const OUTER: usize>(inp: *const u8, out: *mut u8) {
        unsafe {
            let x = fill_rv::<i32, L, OUTER>(inp, X);
            let y = fill_rv::<i32, L, OUTER>(inp, Y);
            let s: i32 = scalar(inp);
            let mut r = x;
            Warp::zero(&mut r);
            put_rv(out, ZERO, r);
            Warp::one(&mut r);
            put_rv(out, ONE, r);
            Warp::add(&mut r, x, y);
            put_rv(out, ADD, r);
            Warp::add(&mut r, x, s);
            put_rv(out, ADD_S, r);
        }
    }

    /// `maps.cu`'s `fill_cv`: `data[i][0]` at the thread's `2 i`.
    #[inline(always)]
    unsafe fn fill_cv<const TILES: usize>(inp: *const u8, at: u32) -> RvOrtho<f32, TILES> {
        let mut v = RvOrtho::<f32, TILES>::new();
        let base = at + tid() * 2 * TILES as u32;
        unroll!(TILES, |i| {
            let w = |e: u32| f32::of(unsafe { word(inp, base + 2 * i as u32 + e) });
            v.data[i][0] = F32x2([w(0), w(1)]);
        });
        v
    }

    /// `maps.cu`'s `put_cv`.
    #[inline(always)]
    unsafe fn put_cv<const TILES: usize>(out: *mut u8, op: u32, v: RvOrtho<f32, TILES>) {
        let o = region(out, op).wrapping_add(tid() as usize * 2 * TILES);
        unroll!(TILES, |i| {
            let [x, y] = v.data[i][0].0;
            unsafe {
                *o.add(2 * i) = x.to_bits();
                *o.add(2 * i + 1) = y.to_bits();
            }
        });
    }

    /// `maps.cu`'s `cv_case<TILES>`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn cv_case<const TILES: usize>(inp: *const u8, out: *mut u8) {
        unsafe {
            let x = fill_cv::<TILES>(inp, X);
            let y = fill_cv::<TILES>(inp, Y);
            let s: f32 = scalar(inp);
            fl_maps(x, y, s, |op, r| put_cv(out, op, r));
            let mut r = x;
            let t = r;
            Warp::apply(&mut r, t, rv_lambda);
            put_cv(out, APPLY, r);
            fl_reductions(out, x, s);
        }
    }

    /// `maps.cu`'s `fill_rt`: base tile `(i, j)`'s `data[k]` at the thread's
    /// `((i * W + j) * 4 + k) * 2`, `.y` next.
    #[inline(always)]
    unsafe fn fill_rt<const H: usize, const W: usize>(inp: *const u8, at: u32) -> RtFl<H, W> {
        let base = at + tid() * (H * W * 8) as u32;
        let mut t = RtFl::<H, W>::new();
        unroll!(H, |i| {
            unroll!(W, |j| {
                unroll!(4, |k| {
                    let n = (((i * W + j) * 4 + k) * 2) as u32;
                    let w = |e: u32| f32::of(unsafe { word(inp, base + n + e) });
                    t.tiles[i][j].data[k] = F32x2([w(0), w(1)]);
                });
            });
        });
        t
    }

    /// `maps.cu`'s `put_rt`.
    #[inline(always)]
    unsafe fn put_rt<const H: usize, const W: usize>(out: *mut u8, op: u32, t: RtFl<H, W>) {
        let o = region(out, op).wrapping_add(tid() as usize * H * W * 8);
        unroll!(H, |i| {
            unroll!(W, |j| {
                unroll!(4, |k| {
                    let n = ((i * W + j) * 4 + k) * 2;
                    let [x, y] = t.tiles[i][j].data[k].0;
                    unsafe {
                        *o.add(n) = x.to_bits();
                        *o.add(n + 1) = y.to_bits();
                    }
                });
            });
        });
    }

    /// `maps.cu`'s `rt_case<ROWS, COLS>`: `RtFl<H, W>` is `rt_fl<16 H, 16 W>`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn rt_case<const H: usize, const W: usize>(inp: *const u8, out: *mut u8) {
        unsafe {
            let x = fill_rt::<H, W>(inp, X);
            let y = fill_rt::<H, W>(inp, Y);
            let v: ColVecOf<RtFl<H, W>> = fill_cv(inp, Y + 2048);
            let s: f32 = scalar(inp);
            fl_maps(x, y, s, |op, r| put_rt(out, op, r));
            let cols = RtFl::<H, W>::COLS as i32;
            let mut r = x;
            let t = r;
            Warp::apply(&mut r, t, |(row, col), e| {
                if (row + col) % 3 == 0 {
                    e
                } else {
                    fmath::sub((row * cols + col) as f32, e)
                }
            });
            put_rt(out, APPLY, r);
            Warp::row_map::<Sub, H, W>(&mut r, x, v);
            put_rt(out, ROW_MAP_SUB, r);
            Warp::row_map::<Mul, H, W>(&mut r, x, v);
            put_rt(out, ROW_MAP_MUL, r);
            Warp::row_map3::<FmaAxCtB, H, W>(&mut r, y, x, v);
            put_rt(out, ROW_MAP_FMA, r);
            let mut a = ColVecOf::<RtFl<H, W>>::new();
            Warp::row_sum(&mut a, x);
            put_cv(out, ROW_SUM, a);
            Warp::row_max(&mut a, x);
            put_cv(out, ROW_MAX, a);
            Warp::row_sum_onto(&mut a, x, v);
            put_cv(out, ROW_SUM_ONTO, a);
            Warp::row_max_onto(&mut a, x, v);
            put_cv(out, ROW_MAX_ONTO, a);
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

const BLOCK1: LaunchConfig1D = LaunchConfig1D::new(1, THREADS, 0);

macro_rules! case {
    ($name:literal, $k:ident, $prep:ident $(, $g:literal)*) => {
        Case {
            name: $name,
            ours: |m, s, i, o| {
                let prep = m.$prep::<$($g),*>(BLOCK1)?;
                // SAFETY: `i` holds the input's words and `o` every op's region.
                unsafe { m.$k::<$($g),*>(s, &prep, i as *const u8, o as *mut u8)? };
                Ok(())
            },
        }
    };
}

/// `maps.cu`'s `NAMES`, in order: a naive `L` takes `OUTER = (L / 16 + 1) / 2`.
const CASES: &[Case] = &[
    case!("rv_fl_16", rv_fl_case, prepare_rv_fl_case, 16, 1),
    case!("rv_fl_48", rv_fl_case, prepare_rv_fl_case, 48, 2),
    case!("rv_fl_256", rv_fl_case, prepare_rv_fl_case, 256, 8),
    case!("rv_int_48", rv_int_case, prepare_rv_int_case, 48, 2),
    case!("rv_int_128", rv_int_case, prepare_rv_int_case, 128, 4),
    case!("cv_fl", cv_case, prepare_cv_case, 1),
    case!("cv_fl_32", cv_case, prepare_cv_case, 2),
    case!("rt_fl_16x32", rt_case, prepare_rt_case, 1, 2),
    case!("rt_fl_16x64", rt_case, prepare_rt_case, 1, 4),
    case!("rt_fl_32x32", rt_case, prepare_rt_case, 2, 2),
];

/// The input's f32 words: every 5th (on average) a special the ops treat apart (signed zeros,
/// infinities, NaN, f32 subnormals that `.ftz` flushes, `exp`'s overflow and underflow edges,
/// the f32 extremes), the rest of either sign with a random mantissa over 2^-12 .. 2^9; the
/// scalars `S[w]` are 1.5, -0, +inf and NaN. As i32, every bit pattern.
fn input() -> Vec<u8> {
    const SPECIAL: [f32; 16] = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1e-40,
        -1e-40,
        88.8,
        -104.0,
        128.0,
        -150.0,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        1.0,
        -2.5,
    ];
    let mut words: Vec<f32> = (0..S)
        .map(|i| {
            let h = i.wrapping_mul(2_654_435_761).rotate_left(11) ^ i;
            if h % 5 == 0 {
                SPECIAL[(h >> 8) as usize % SPECIAL.len()]
            } else {
                let mant = h.wrapping_mul(0x9E37_79B9) >> 9;
                f32::from_bits((h & 0x8000_0000) | ((115 + (h >> 3) % 22) << 23) | mant)
            }
        })
        .collect();
    words.extend([1.5, -0.0, f32::INFINITY, f32::NAN]);
    words.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The output: `OPS` regions.
const OUT: usize = OPS.len() * REGION as usize * 4;

/// Prints a case's verdict over two byte strings, with the ops whose regions differ; returns
/// whether they are identical.
fn verdict(name: &str, a: &[u8], b: &[u8]) -> bool {
    let differ = a.iter().zip(b).filter(|(x, y)| x != y).count();
    if differ == 0 {
        println!("FIXTURE maps/{name} IDENTICAL ({} bytes)", a.len());
        return true;
    }
    println!("FIXTURE maps/{name} DIFFER {differ}/{} bytes", a.len());
    let bytes = REGION as usize * 4;
    for (o, op) in OPS.iter().enumerate() {
        let (ra, rb) = (&a[o * bytes..][..bytes], &b[o * bytes..][..bytes]);
        let words: Vec<String> = (0..bytes / 4)
            .filter(|&w| ra[w * 4..][..4] != rb[w * 4..][..4])
            .take(6)
            .map(|w| {
                let word = |r: &[u8]| u32::from_le_bytes(r[w * 4..][..4].try_into().unwrap());
                format!("{w}:{:08x}/{:08x}", word(ra), word(rb))
            })
            .collect();
        if !words.is_empty() {
            println!("  {op} (word:ours/TK): {}", words.join(" "));
        }
    }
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
            *tk.get(b"tkfix_maps_cases")?,
            *tk.get(b"tkfix_maps_name")?,
            *tk.get(b"tkfix_maps_run")?,
        )
    };
    let n = unsafe { cases() };
    assert_eq!(
        n as usize,
        CASES.len(),
        "maps.cu has {n} cases, maps.rs {}",
        CASES.len()
    );
    let input = DeviceBuffer::from_host(stream, &input())?;
    let mut failed = 0;
    for (i, c) in CASES.iter().enumerate() {
        let theirs_name = unsafe { CStr::from_ptr(name(i as i32)) }.to_str()?;
        assert_eq!(
            theirs_name, c.name,
            "case {i}: maps.cu names it {theirs_name}"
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
