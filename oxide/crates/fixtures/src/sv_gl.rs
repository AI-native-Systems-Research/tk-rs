//! #49's fixture: the shared vectors' descriptor-free moves to and from global memory
//! (`Group::load_sv`, `Group::store_sv`) against `tk/sv_gl.cu`, which runs the same cases through
//! ThunderKittens. Every case is one block of 4 warps: a shared vector of 0xA5 bytes is loaded from
//! a `[ROWS, COLS]` view of the input, its every byte written to the output's head, then stored to
//! a view of the output past `HEAD`; a warp case per warp (row `w`), a warpgroup case with one
//! vector; a zero case (#53) zeroes the warp's vector between the load and the dump
//! (`Group::zero_sv`). The harness compares the outputs byte for byte. The case list (order and
//! names) is `sv_gl.cu`'s `NAMES`.

use std::ffi::{CStr, c_char, c_void};

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::shared::DynamicSharedArray;
use cuda_device::{cuda_module, kernel, launch_contract, thread, warp};

use scratchy_target_cuda_tiles::alloc::TmaSwizzleAllocator;
use scratchy_target_cuda_tiles::base_ops::{ConstOp, Zero};
use scratchy_target_cuda_tiles::dtype::{Bf16, Dtype, Fp8e4m3};
use scratchy_target_cuda_tiles::gl::{Coord, Gl};
use scratchy_target_cuda_tiles::group::{Warp, Warpgroup};
use scratchy_target_cuda_tiles::st::Shared;
use scratchy_target_cuda_tiles::sv::Sv;
use scratchy_target_cuda_tiles::sync::WARP;

/// Dynamic shared memory per case (`sv_gl.cu`'s `SMEM`).
const SMEM: u32 = 32 * 1024;
/// Threads per block: 4 warps, one warpgroup.
const BLOCK: u32 = 128;
/// The output's head, where the vectors' bytes go (`sv_gl.cu`'s `HEAD`).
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

    /// The `[ROWS, COLS]` view of `p` as `U`.
    #[inline(always)]
    fn view<U: Dtype>(p: *mut u8) -> Gl<U, 1, 1, -1, -1> {
        Gl::new(p as *mut U, 1, 1, ROWS, COLS)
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

    /// `sv_gl.cu`'s `poison`: `a`'s words, 0xA5 bytes, by `n` threads from thread `t`.
    #[inline(always)]
    unsafe fn poison<U: Dtype, const L: u32>(a: Sv<U, L>, t: u32, n: u32) {
        let raw = a.ptr(0) as *mut u32;
        let mut j = t;
        while j < Sv::<U, L>::BYTES / 4 {
            unsafe { *raw.add(j as usize) = 0xA5A5_A5A5 };
            j += n;
        }
    }

    /// `sv_gl.cu`'s `dump`: `a`'s words to the output's head at `w * sizeof(SV)`.
    #[inline(always)]
    unsafe fn dump<U: Dtype, const L: u32>(a: Sv<U, L>, out: *mut u8, w: u32, t: u32, n: u32) {
        let raw = a.ptr(0) as *const u32;
        let words = Sv::<U, L>::BYTES / 4;
        let o = (out as *mut u32).wrapping_add((w * words) as usize);
        let mut j = t;
        while j < words {
            unsafe { *o.add(j as usize) = *raw.add(j as usize) };
            j += n;
        }
    }

    /// `sv_gl.cu`'s `sv_gl<U, L, WG>`.
    #[inline(always)]
    unsafe fn sv_gl<U: Dtype, const L: u32, const WG: bool, const Z: bool>(
        inp: *const u8,
        out: *mut u8,
    ) where
        Zero: ConstOp<U>,
    {
        let src = view::<U>(inp as *mut u8);
        let dst = view::<U>(out.wrapping_add(HEAD as usize));
        let smem = DynamicSharedArray::<u8, 16>::get_raw();
        let mut al = TmaSwizzleAllocator::new(unsafe {
            cuda_device::shared::cvta_generic_to_shared_u32(smem)
        });
        let a: [Sv<U, L>; 4] = al.allocate();
        let tid = thread::threadIdx_x();
        unsafe {
            if WG {
                let a = a[0];
                poison(a, tid, BLOCK);
                thread::sync_threads();
                Warpgroup::load_sv(a, src, Coord::new(0, 0, 1, 1));
                thread::sync_threads();
                dump(a, out, 0, tid, BLOCK);
                Warpgroup::store_sv(dst, a, Coord::new(0, 0, 2, 1));
            } else {
                let w = tid / WARP;
                let a = pick(a, w);
                poison(a, tid % WARP, WARP);
                warp::sync_mask(0xffff_ffff);
                Warp::load_sv(a, src, Coord::new(0, 0, w as i32, 1));
                warp::sync_mask(0xffff_ffff);
                if Z {
                    Warp::zero_sv(a);
                    warp::sync_mask(0xffff_ffff);
                }
                dump(a, out, w, tid % WARP, WARP);
                Warp::store_sv(dst, a, Coord::new(0, 0, w as i32, 2));
            }
        }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn sv_gl_int<const L: u32, const WG: bool, const Z: bool>(
        inp: *const u8,
        out: *mut u8,
    ) {
        unsafe { sv_gl::<i32, L, WG, Z>(inp, out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn sv_gl_fl<const L: u32, const WG: bool, const Z: bool>(
        inp: *const u8,
        out: *mut u8,
    ) {
        unsafe { sv_gl::<f32, L, WG, Z>(inp, out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn sv_gl_bf<const L: u32, const WG: bool, const Z: bool>(
        inp: *const u8,
        out: *mut u8,
    ) {
        unsafe { sv_gl::<Bf16, L, WG, Z>(inp, out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 32768, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn sv_gl_fp8<const L: u32, const WG: bool, const Z: bool>(
        inp: *const u8,
        out: *mut u8,
    ) {
        unsafe { sv_gl::<Fp8e4m3, L, WG, Z>(inp, out) }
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

/// `sv_gl.cu`'s `NAMES`, in order: `moe_sort`'s `sv_int<256>` and `sv_int<128>`, then lanes left
/// idle (20, 4, 6 and 3 transfers), two transfers a lane (`bf_512`), four (`fl_512`), and the
/// warpgroup with every thread busy and with three warps idle; then `Warp::zero_sv` (#53) on
/// `moe_sort`'s counters (`int_256`), lanes left idle with untouched padding (`int_80`, `fl_16`), and
/// the scatter's 4 KiB buffers (`bf_2048`, `fp8_4096`).
const CASES: &[Case] = &[
    case!("int_256", sv_gl_int, prepare_sv_gl_int, 256, false, false),
    case!("int_128", sv_gl_int, prepare_sv_gl_int, 128, false, false),
    case!("int_80", sv_gl_int, prepare_sv_gl_int, 80, false, false),
    case!("fl_16", sv_gl_fl, prepare_sv_gl_fl, 16, false, false),
    case!("fl_512", sv_gl_fl, prepare_sv_gl_fl, 512, false, false),
    case!("bf_48", sv_gl_bf, prepare_sv_gl_bf, 48, false, false),
    case!("bf_512", sv_gl_bf, prepare_sv_gl_bf, 512, false, false),
    case!("fp8_512", sv_gl_fp8, prepare_sv_gl_fp8, 512, false, false),
    case!("fp8_48", sv_gl_fp8, prepare_sv_gl_fp8, 48, false, false),
    case!("wg_fl_512", sv_gl_fl, prepare_sv_gl_fl, 512, true, false),
    case!("wg_int_128", sv_gl_int, prepare_sv_gl_int, 128, true, false),
    case!(
        "zero_int_256",
        sv_gl_int,
        prepare_sv_gl_int,
        256,
        false,
        true
    ),
    case!("zero_int_80", sv_gl_int, prepare_sv_gl_int, 80, false, true),
    case!("zero_fl_16", sv_gl_fl, prepare_sv_gl_fl, 16, false, true),
    case!(
        "zero_bf_2048",
        sv_gl_bf,
        prepare_sv_gl_bf,
        2048,
        false,
        true
    ),
    case!(
        "zero_fp8_4096",
        sv_gl_fp8,
        prepare_sv_gl_fp8,
        4096,
        false,
        true
    ),
];

/// The input view: each word a hash of its index, so a misplaced transfer shows.
fn input() -> Vec<u8> {
    (0..ROWS * COLS)
        .flat_map(|i| (i.wrapping_mul(2_654_435_761).rotate_left(13) ^ i).to_le_bytes())
        .collect()
}

/// The output: the head, then the view as f32.
const OUT: usize = (HEAD + ROWS * COLS * 4) as usize;

/// Prints a case's verdict over two byte strings; returns whether they are identical.
fn verdict(name: &str, a: &[u8], b: &[u8]) -> bool {
    let differ = a.iter().zip(b).filter(|(x, y)| x != y).count();
    if differ == 0 {
        println!("FIXTURE sv_gl/{name} IDENTICAL ({} bytes)", a.len());
        return true;
    }
    println!("FIXTURE sv_gl/{name} DIFFER {differ}/{} bytes", a.len());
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
            *tk.get(b"tkfix_sv_gl_cases")?,
            *tk.get(b"tkfix_sv_gl_name")?,
            *tk.get(b"tkfix_sv_gl_run")?,
        )
    };
    let n = unsafe { cases() };
    assert_eq!(
        n as usize,
        CASES.len(),
        "sv_gl.cu has {n} cases, sv_gl.rs {}",
        CASES.len()
    );
    let input = DeviceBuffer::from_host(stream, &input())?;
    let mut failed = 0;
    for (i, c) in CASES.iter().enumerate() {
        let theirs_name = unsafe { CStr::from_ptr(name(i as i32)) }.to_str()?;
        assert_eq!(
            theirs_name, c.name,
            "case {i}: sv_gl.cu names it {theirs_name}"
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
