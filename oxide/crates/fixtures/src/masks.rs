//! #37's fixture: the attention masks ([`masks`](scratchy_target_cuda_tiles::masks)) against
//! `tk/masks.cu`, which runs the same cases through ThunderKittens. Each case masks one tile type
//! with one mask for every index of a sweep (both signs, every base-tile and row/column edge, and
//! past the tile, where `right_fill`, `left_fill` and `lower_fill` return at once) and two fill
//! values, and dumps every register word; the harness compares the outputs byte for byte. The
//! case list (order and names) is `masks.cu`'s `CASES_`.

use std::ffi::{CStr, c_char, c_void};

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{cuda_module, kernel, launch_contract, thread};

use scratchy_target_cuda_tiles::dtype::{Bf16x2, F32x2};

/// Threads per block: 4 warps (`masks.cu`'s `THREADS`).
const THREADS: u32 = 128;
/// The index sweep's length (`masks.cu`'s `PARAMS`).
const PARAMS: u32 = 24;
/// Where the indices start in the input, in words, and one (index, value) region of the output:
/// the largest tile's 32 words a thread (`masks.cu`'s `PARAM_AT`, `REGION`).
const PARAM_AT: u32 = THREADS * 32;
const REGION: u32 = THREADS * 32;

// `#[launch_contract]` takes literals: the constants above must agree with them.
const _: () = assert!(THREADS == 128, "launch_contract's block is THREADS");

/// The mask ids, `masks.cu`'s enum.
const TRIL: u32 = 0;
const TRIU: u32 = 1;
const RIGHT_FILL: u32 = 2;
const LEFT_FILL: u32 = 3;
const LOWER_FILL: u32 = 4;

/// The index sweep: below and past every edge of a 16×64 and a 32×32 tile, and both extremes a
/// kernel's `prefix_len + row0 − k0` could not reach but the masks take.
const SWEEP: [i32; PARAMS as usize] = [
    i32::MIN,
    -1000,
    -65,
    -64,
    -33,
    -17,
    -16,
    -9,
    -8,
    -1,
    0,
    1,
    7,
    8,
    9,
    15,
    16,
    17,
    31,
    32,
    33,
    63,
    64,
    1000,
];

/// A packed register built from, and dumped as, its u32 words in memory order (`masks.cu` reads
/// and writes the tile as words).
pub trait Words: Copy {
    const N: usize;
    fn word(self, e: usize) -> u32;
    fn of_words(w0: u32, w1: u32) -> Self;
}
impl Words for F32x2 {
    const N: usize = 2;
    #[inline(always)]
    fn word(self, e: usize) -> u32 {
        self.0[e].to_bits()
    }
    #[inline(always)]
    fn of_words(w0: u32, w1: u32) -> Self {
        F32x2([f32::from_bits(w0), f32::from_bits(w1)])
    }
}
impl Words for Bf16x2 {
    const N: usize = 1;
    #[inline(always)]
    fn word(self, _: usize) -> u32 {
        self.0
    }
    #[inline(always)]
    fn of_words(w0: u32, _: u32) -> Self {
        Bf16x2(w0)
    }
}

#[cuda_module]
pub mod kernels {
    use super::*;
    use scratchy_target_cuda_tiles::dtype::Bf16;
    use scratchy_target_cuda_tiles::group::Warp;
    use scratchy_target_cuda_tiles::masks::PackedXy;
    use scratchy_target_cuda_tiles::rt::Rt;
    use scratchy_target_cuda_tiles::unroll;

    /// `masks.cu`'s `mask<OP>`: `d` masked from `x` (a copy of it, so TK's in-place call).
    #[inline(always)]
    fn mask<const OP: u32, T: PackedXy, const H: usize, const W: usize>(
        d: &mut Rt<T, H, W>,
        x: &Rt<T, H, W>,
        p: i32,
        v: T,
    ) {
        match OP {
            TRIL => Warp::tril(d, x, p, v),
            TRIU => Warp::triu(d, x, p, v),
            RIGHT_FILL => Warp::right_fill(d, x, p, v),
            LEFT_FILL => Warp::left_fill(d, x, p, v),
            _ => Warp::lower_fill(d, x, p, v),
        }
    }

    /// `masks.cu`'s `mask_case<OP, RT>` body, the fill values `v0` and `v1` its `fill_value`.
    #[inline(always)]
    unsafe fn case<const OP: u32, T: PackedXy, const H: usize, const W: usize>(
        input: *const u32,
        out: *mut u32,
        v0: T,
        v1: T,
    ) where
        T::Packed: Words,
    {
        let n = <T::Packed as Words>::N;
        let words = H * W * 4 * n;
        let tid = thread::threadIdx_x() as usize;
        let mut x = Rt::<T, H, W>::new();
        unroll!(H, |i| {
            unroll!(W, |j| {
                unroll!(4, |k| {
                    let at = tid * words + ((i * W + j) * 4 + k) * n;
                    let w0 = unsafe { *input.add(at) };
                    let w1 = if n == 2 {
                        unsafe { *input.add(at + 1) }
                    } else {
                        0
                    };
                    x.tiles[i][j].data[k] = Words::of_words(w0, w1);
                });
            });
        });
        for p in 0..PARAMS as usize {
            let param = unsafe { *input.add(PARAM_AT as usize + p) } as i32;
            unroll!(2, |v| {
                let mut d = x;
                mask::<OP, T, H, W>(&mut d, &x, param, if v == 0 { v0 } else { v1 });
                let o = unsafe { out.add((p * 2 + v) * REGION as usize + tid * words) };
                unroll!(H, |i| {
                    unroll!(W, |j| {
                        unroll!(4, |k| {
                            let q = d.tiles[i][j].data[k];
                            unroll!(2, |e| {
                                if e < n {
                                    let w = ((i * W + j) * 4 + k) * n + e;
                                    unsafe { *o.add(w) = q.word(e) };
                                }
                            });
                        });
                    });
                });
            });
        }
    }

    /// `mask_case<OP, rt_fl<16·H, 16·W>>`: fill values `-inf` and `-0`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn mask_fl<const OP: u32, const H: usize, const W: usize>(
        input: *const u32,
        out: *mut u32,
    ) {
        unsafe { case::<OP, f32, H, W>(input, out, f32::NEG_INFINITY, -0.0) };
    }

    /// `mask_case<OP, rt_bf<16·H, 16·W>>`: fill values `+0` and `-inf` (`0xFF80`).
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn mask_bf<const OP: u32, const H: usize, const W: usize>(
        input: *const u32,
        out: *mut u32,
    ) {
        unsafe { case::<OP, Bf16, H, W>(input, out, Bf16(0x0000), Bf16(0xFF80)) };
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
    ($name:expr, $k:ident, $prep:ident, $op:expr, $h:literal, $w:literal) => {
        Case {
            name: $name,
            ours: |m, s, i, o| {
                let prep = m.$prep::<{ $op }, $h, $w>(BLOCK1)?;
                // SAFETY: `i` holds the tile words and the indices, `o` every region.
                unsafe { m.$k::<{ $op }, $h, $w>(s, &prep, i as *const u32, o as *mut u32)? };
                Ok(())
            },
        }
    };
}

/// `masks.cu`'s `CASES_OF(OP, op)`: the four tile types.
macro_rules! cases_of {
    ($op:expr, $n:literal) => {
        [
            case!(
                concat!("fl_16x64_", $n),
                mask_fl,
                prepare_mask_fl,
                $op,
                1,
                4
            ),
            case!(
                concat!("fl_32x32_", $n),
                mask_fl,
                prepare_mask_fl,
                $op,
                2,
                2
            ),
            case!(
                concat!("bf_16x64_", $n),
                mask_bf,
                prepare_mask_bf,
                $op,
                1,
                4
            ),
            case!(
                concat!("bf_32x32_", $n),
                mask_bf,
                prepare_mask_bf,
                $op,
                2,
                2
            ),
        ]
    };
}

/// `masks.cu`'s `CASES_`, in order.
const CASES: [[Case; 4]; 5] = [
    cases_of!(TRIL, "tril"),
    cases_of!(TRIU, "triu"),
    cases_of!(RIGHT_FILL, "right_fill"),
    cases_of!(LEFT_FILL, "left_fill"),
    cases_of!(LOWER_FILL, "lower_fill"),
];

/// The input: `PARAM_AT` tile words (xorshift bits, every 7th an f32 special: ±0, ±inf, NaN, a
/// subnormal), then [`SWEEP`].
fn input() -> Vec<u8> {
    const SPECIAL: [u32; 6] = [
        0x0000_0000,
        0x8000_0000,
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_0001,
        0x0000_0001,
    ];
    let mut state: u32 = 0x2545_F491;
    let mut words: Vec<u32> = (0..PARAM_AT)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            if i % 7 == 3 {
                SPECIAL[(i / 7) as usize % SPECIAL.len()]
            } else {
                state
            }
        })
        .collect();
    words.extend(SWEEP.map(|p| p as u32));
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The output: two regions per index.
const OUT: usize = (2 * PARAMS * REGION) as usize * 4;

/// Runs every case through both builds; returns how many differ.
pub fn run(
    ctx: &std::sync::Arc<CudaContext>,
    stream: &CudaStream,
    tk: &libloading::Library,
) -> Res<u32> {
    let module = unsafe { kernels::load(ctx) }?;
    let (cases, name, run): (TkCases, TkName, TkRun) = unsafe {
        (
            *tk.get(b"tkfix_masks_cases")?,
            *tk.get(b"tkfix_masks_name")?,
            *tk.get(b"tkfix_masks_run")?,
        )
    };
    let all: Vec<&Case> = CASES.iter().flatten().collect();
    let n = unsafe { cases() };
    assert_eq!(
        n as usize,
        all.len(),
        "masks.cu has {n} cases, masks.rs {}",
        all.len()
    );
    let input = DeviceBuffer::from_host(stream, &input())?;
    let mut failed = 0;
    for (i, c) in all.iter().enumerate() {
        let theirs_name = unsafe { CStr::from_ptr(name(i as i32)) }.to_str()?;
        assert_eq!(
            theirs_name, c.name,
            "case {i}: masks.cu names it {theirs_name}"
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
        let at: Vec<usize> = (0..a.len() / 4)
            .filter(|&j| a[4 * j..4 * j + 4] != b[4 * j..4 * j + 4])
            .collect();
        if at.is_empty() {
            println!("FIXTURE masks/{} IDENTICAL ({} bytes)", c.name, a.len());
        } else {
            println!(
                "FIXTURE masks/{} DIFFER {}/{} words",
                c.name,
                at.len(),
                a.len() / 4
            );
            let word = |v: &[u8], j: usize| u32::from_le_bytes(v[4 * j..][..4].try_into().unwrap());
            let show: Vec<String> = at
                .iter()
                .take(12)
                .map(|&j| {
                    let (r, t) = (j / REGION as usize, j % REGION as usize);
                    format!(
                        "p{}v{} word {t}: {:08x}/{:08x}",
                        r / 2,
                        r % 2,
                        word(&a, j),
                        word(&b, j)
                    )
                })
                .collect();
            println!("  first differing (ours/TK): {}", show.join(" "));
            failed += 1;
        }
    }
    Ok(failed)
}
