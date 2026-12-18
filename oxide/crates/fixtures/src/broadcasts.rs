//! #33's fixture: row and column broadcasts (`tiles::broadcasts`) against `tk/broadcasts.cu`,
//! which runs the same cases through ThunderKittens. Every case is one block of 4 warps over one
//! op and one `rt_fl<16·H, 16·W>`: each thread fills its tile's and its vector's registers
//! straight from the input's words, runs the op in place, and writes the tile's every register
//! word. The harness compares the outputs byte for byte. The case list (order and names) is
//! `broadcasts.cu`'s `CASES_`.

use std::ffi::{CStr, c_char, c_void};

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{cuda_module, kernel, launch_contract, thread};

/// Threads per block: 4 warps.
const THREADS: u32 = 128;
/// The input's regions, in words (`broadcasts.cu`'s `T_AT`, `V_AT`).
const T_AT: u32 = 0;
const V_AT: u32 = 16384;
/// The input's words: the largest tile's (`rt_fl<16, 256>`, 128 a thread), then the largest
/// vector's (its `row_vec`, 64 a thread).
const IN_WORDS: u32 = V_AT + THREADS * 64;
/// The output's words: the largest tile's.
const OUT_WORDS: u32 = THREADS * 128;

// `#[launch_contract]` takes literals: the constants above must agree with them.
const _: () = assert!(THREADS == 128, "launch_contract's block is THREADS");
const _: () = assert!(
    V_AT == T_AT + THREADS * 128,
    "the vectors follow the largest tile"
);

/// The op ids, `broadcasts.cu`'s.
const SUB_ROW: u32 = 0;
const MUL_ROW: u32 = 1;
const DIV_ROW: u32 = 2;
const MUL_COL: u32 = 3;
const BROADCAST_COL: u32 = 4;

#[cuda_module]
pub mod kernels {
    use super::*;
    use scratchy_target_cuda_tiles::dtype::F32x2;
    use scratchy_target_cuda_tiles::group::Warp;
    use scratchy_target_cuda_tiles::rt::{ColVecOf, RowVec, RtFl};
    use scratchy_target_cuda_tiles::unroll;

    /// `broadcasts.cu`'s `fill` and `dump` over a register type's packed `float2`s, `n` a thread:
    /// thread t's words at `t·2n ..`, `.x` then `.y`.
    #[inline(always)]
    unsafe fn get(w: *const u32, n: usize, p: usize) -> F32x2 {
        let at = (thread::threadIdx_x() as usize * n + p) * 2;
        unsafe { F32x2([f32::from_bits(*w.add(at)), f32::from_bits(*w.add(at + 1))]) }
    }
    #[inline(always)]
    unsafe fn put(w: *mut u32, n: usize, p: usize, v: F32x2) {
        let at = (thread::threadIdx_x() as usize * n + p) * 2;
        unsafe {
            *w.add(at) = v.0[0].to_bits();
            *w.add(at + 1) = v.0[1].to_bits();
        }
    }

    /// `fill` of a tile: `tiles[i][j].data[k]` is packed register `(i·W + j)·4 + k`.
    #[inline(always)]
    unsafe fn fill_rt<const H: usize, const W: usize, const P: usize>(w: *const u32) -> RtFl<H, W> {
        const { assert!(P == H * W * 4, "P is the tile's packed registers") };
        let mut x = RtFl::<H, W>::new();
        unroll!(H, |i| {
            unroll!(W, |j| {
                unroll!(4, |k| {
                    x.tiles[i][j].data[k] = unsafe { get(w, P, (i * W + j) * 4 + k) };
                });
            });
        });
        x
    }

    /// `dump` of a tile.
    #[inline(always)]
    unsafe fn dump_rt<const H: usize, const W: usize, const P: usize>(x: &RtFl<H, W>, w: *mut u32) {
        unroll!(H, |i| {
            unroll!(W, |j| {
                unroll!(4, |k| {
                    unsafe { put(w, P, (i * W + j) * 4 + k, x.tiles[i][j].data[k]) };
                });
            });
        });
    }

    /// `broadcasts.cu`'s `bcast<OP, 16·H, 16·W>`; `P` is the tile's packed registers
    /// (`H·W·4`).
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn bcast<const OP: u32, const H: usize, const W: usize, const P: usize>(
        input: *const u32,
        out: *mut u32,
    ) {
        let mut x = unsafe { fill_rt::<H, W, P>(input.wrapping_add(T_AT as usize)) };
        let vw = input.wrapping_add(V_AT as usize);
        // `op(x, x, v)`: `src` is `x`'s value before the op.
        let src = x;
        if OP == SUB_ROW || OP == MUL_ROW || OP == DIV_ROW {
            // `col_vec`: `data[i][0]` is packed register `i`.
            let mut v = ColVecOf::<RtFl<H, W>>::new();
            unroll!(H, |i| {
                v.data[i][0] = unsafe { get(vw, H, i) };
            });
            if OP == SUB_ROW {
                Warp::sub_row(&mut x, src, v);
            } else if OP == MUL_ROW {
                Warp::mul_row(&mut x, src, v);
            } else {
                Warp::div_row(&mut x, src, v);
            }
        } else {
            // `row_vec`: `data[j][e]` is packed register `2j + e`.
            let mut v = RowVec::<RtFl<H, W>>::new();
            unroll!(W, |j| {
                unroll!(2, |e| {
                    v.data[j][e] = unsafe { get(vw, 2 * W, 2 * j + e) };
                });
            });
            if OP == MUL_COL {
                Warp::mul_col(&mut x, src, v);
            } else {
                Warp::broadcast_col(&mut x, v);
            }
        }
        unsafe { dump_rt::<H, W, P>(&x, out) };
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
    ($name:literal, $op:expr, $h:literal, $w:literal) => {
        Case {
            name: $name,
            ours: |m, s, i, o| {
                let prep = m.prepare_bcast::<{ $op }, $h, $w, { $h * $w * 4 }>(BLOCK1)?;
                // SAFETY: `i` holds `IN_WORDS` words and `o` `OUT_WORDS`.
                unsafe {
                    m.bcast::<{ $op }, $h, $w, { $h * $w * 4 }>(
                        s,
                        &prep,
                        i as *const u32,
                        o as *mut u32,
                    )?
                };
                Ok(())
            },
        }
    };
}

/// `broadcasts.cu`'s `CASES_`, in order: each op at `rt_fl<16, 32>` (the spike's and GDN's),
/// `<16, 64>` (a narrow GEMM's), `<32, 64>` (two heights) and `<16, 256>` (the wide epilogues').
const CASES: &[Case] = &[
    case!("sub_row_16x32", SUB_ROW, 1, 2),
    case!("sub_row_16x64", SUB_ROW, 1, 4),
    case!("sub_row_32x64", SUB_ROW, 2, 4),
    case!("sub_row_16x256", SUB_ROW, 1, 16),
    case!("mul_row_16x32", MUL_ROW, 1, 2),
    case!("mul_row_16x64", MUL_ROW, 1, 4),
    case!("mul_row_32x64", MUL_ROW, 2, 4),
    case!("mul_row_16x256", MUL_ROW, 1, 16),
    case!("div_row_16x32", DIV_ROW, 1, 2),
    case!("div_row_16x64", DIV_ROW, 1, 4),
    case!("div_row_32x64", DIV_ROW, 2, 4),
    case!("div_row_16x256", DIV_ROW, 1, 16),
    case!("mul_col_16x32", MUL_COL, 1, 2),
    case!("mul_col_16x64", MUL_COL, 1, 4),
    case!("mul_col_32x64", MUL_COL, 2, 4),
    case!("mul_col_16x256", MUL_COL, 1, 16),
    case!("broadcast_col_16x32", BROADCAST_COL, 1, 2),
    case!("broadcast_col_16x64", BROADCAST_COL, 1, 4),
    case!("broadcast_col_32x64", BROADCAST_COL, 2, 4),
    case!("broadcast_col_16x256", BROADCAST_COL, 1, 16),
];

/// The input's words: every 5th (on average) a special the ops treat apart (signed zeros,
/// infinities, NaN, f32 subnormals that `.ftz` flushes, the f32 extremes, so `div` meets 0/0,
/// x/0, inf/inf and overflow), the rest of either sign with a random mantissa over 2^-12 .. 2^9.
fn input() -> Vec<u8> {
    const SPECIAL: [f32; 14] = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1e-40,
        -1e-40,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        1.0,
        -1.0,
        -2.5,
        3.0e-39,
    ];
    (0..IN_WORDS)
        .flat_map(|i| {
            let h = i.wrapping_mul(2_654_435_761).rotate_left(13) ^ i;
            let v = if h % 5 == 0 {
                SPECIAL[(h >> 8) as usize % SPECIAL.len()]
            } else {
                let mant = h.wrapping_mul(0x9E37_79B9) >> 9;
                f32::from_bits((h & 0x8000_0000) | ((115 + (h >> 3) % 22) << 23) | mant)
            };
            v.to_bits().to_le_bytes()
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
            *tk.get(b"tkfix_broadcasts_cases")?,
            *tk.get(b"tkfix_broadcasts_name")?,
            *tk.get(b"tkfix_broadcasts_run")?,
        )
    };
    let n = unsafe { cases() };
    assert_eq!(
        n as usize,
        CASES.len(),
        "broadcasts.cu has {n} cases, broadcasts.rs {}",
        CASES.len()
    );
    let input = DeviceBuffer::from_host(stream, &input())?;
    let out_bytes = 4 * OUT_WORDS as usize;
    let mut failed = 0;
    for (i, c) in CASES.iter().enumerate() {
        let theirs_name = unsafe { CStr::from_ptr(name(i as i32)) }.to_str()?;
        assert_eq!(
            theirs_name, c.name,
            "case {i}: broadcasts.cu names it {theirs_name}"
        );
        let ours = DeviceBuffer::from_host(stream, &vec![0xA5u8; out_bytes])?;
        let theirs = DeviceBuffer::from_host(stream, &vec![0xA5u8; out_bytes])?;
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
        let word = |v: &[u8], j: usize| u32::from_le_bytes(v[4 * j..][..4].try_into().unwrap());
        let at: Vec<usize> = (0..a.len() / 4)
            .filter(|&j| word(&a, j) != word(&b, j))
            .collect();
        if at.is_empty() {
            println!(
                "FIXTURE broadcasts/{} IDENTICAL ({} bytes)",
                c.name,
                a.len()
            );
        } else {
            println!(
                "FIXTURE broadcasts/{} DIFFER {}/{} words",
                c.name,
                at.len(),
                a.len() / 4
            );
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
