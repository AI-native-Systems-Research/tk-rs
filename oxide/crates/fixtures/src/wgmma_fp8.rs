//! #34's fixture: FP8 e4m3 WGMMA (`mma`: `mma_abt`, `mm_abt`, the fence, commit and wait) against
//! `tk/wgmma_fp8.cu`, which runs the same cases through ThunderKittens. Each case is one
//! warpgroup: two K steps of `st_fp8e4m3<64, C>` × `st_fp8e4m3<N, C>`ᵀ into an `rt_fl<16, N>`
//! that starts from the input's words, then every accumulator word, per thread. n192 and n256 are
//! the split's: two WGMMAs per K chunk here, one in TK. The case list (order and names) is
//! `wgmma_fp8.cu`'s `CASES_`.
//!
//! The operand bytes are random e4m3 with the format's edges (±0, ±448, the least subnormal and
//! normal, NaN at a sparse stride) and a 1024-byte zero block in B (whole rows: those columns are
//! the accumulator's start plus zero products); the accumulator's start has f32's edges (±0, ±inf,
//! NaN, its max, subnormals), which the reset cases must discard.

use std::ffi::{CStr, c_char, c_void};

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::shared::{DynamicSharedArray, cvta_generic_to_shared_u32};
use cuda_device::{cuda_module, kernel, launch_contract, thread};

/// Dynamic shared memory per case (`wgmma_fp8.cu`'s `SMEM`).
const SMEM: u32 = 128 * 1024;
/// K steps per case, and where the input's A tiles, B tiles and accumulator words start.
const STEPS: usize = 2;
const A_AT: u32 = 0;
const B_AT: u32 = 32 * 1024;
const ACC_AT: u32 = 96 * 1024;
/// The input's bytes: the widest accumulator's start (n256: 128 words a thread) past `ACC_AT`.
const IN_BYTES: u32 = ACC_AT + 4 * BLOCK * 128;
/// The output's words: the widest accumulator's.
const OUT_WORDS: u32 = BLOCK * 128;
/// Threads per block: one warpgroup.
const BLOCK: u32 = 128;

// `#[launch_contract]` takes literals: the constants above must agree with them.
const _: () = assert!(SMEM == 131072, "launch_contract's dynamic_shared is SMEM");
const _: () = assert!(BLOCK == 128, "launch_contract's block");

#[cuda_module]
pub mod kernels {
    use super::*;
    use scratchy_target_cuda_tiles::alloc::TmaSwizzleAllocator;
    use scratchy_target_cuda_tiles::mma::{mm_abt, mma_abt, mma_async_wait};
    use scratchy_target_cuda_tiles::rt::RtFl;
    use scratchy_target_cuda_tiles::st::{Shared, StFp8e4m3};
    use scratchy_target_cuda_tiles::unroll;

    /// `wgmma_fp8.cu`'s `fill_smem`: `bytes` at shared offset `at`, from `src`.
    #[inline(always)]
    unsafe fn fill_smem(at: u32, bytes: u32, src: *const u8) {
        let smem = DynamicSharedArray::<u8, 16>::get_raw();
        let start = unsafe { cvta_generic_to_shared_u32(smem) };
        let dst = unsafe { smem.add((at - start) as usize) } as *mut u32;
        let src = src as *const u32;
        let mut i = thread::threadIdx_x();
        while i < bytes / 4 {
            unsafe { *dst.add(i as usize) = *src.add(i as usize) };
            i += thread::blockDim_x();
        }
        thread::sync_threads();
    }

    /// `wgmma_fp8.cu`'s `abt<N, C, RESET>`; `W` is N's base tiles (`rt_fl<16, N>`).
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 131072, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn abt<const N: u32, const C: u32, const W: usize, const RESET: u32>(
        input: *const u8,
        out: *mut u32,
    ) {
        type A<const C: u32> = StFp8e4m3<64, C>;
        let smem = DynamicSharedArray::<u8, 16>::get_raw();
        let mut al = TmaSwizzleAllocator::new(unsafe { cvta_generic_to_shared_u32(smem) });
        let a: [A<C>; STEPS] = al.allocate();
        let b: [StFp8e4m3<N, C>; STEPS] = al.allocate();
        let mut acc = RtFl::<1, W>::new();
        let words = W * 8;
        let t = thread::threadIdx_x() as usize;
        unsafe {
            fill_smem(
                a[0].base,
                <[A<C>; STEPS] as Shared>::BYTES,
                input.add(A_AT as usize),
            );
            fill_smem(
                b[0].base,
                <[StFp8e4m3<N, C>; STEPS] as Shared>::BYTES,
                input.add(B_AT as usize),
            );
            let init = (input.add(ACC_AT as usize) as *const u32).add(t * words);
            unroll!(W, |j| {
                unroll!(4, |k| {
                    unroll!(2, |e| {
                        acc.tiles[0][j].data[k].0[e] =
                            f32::from_bits(*init.add((j * 4 + k) * 2 + e));
                    });
                });
            });
            unroll!(STEPS, |s| {
                if RESET == 1 && s == 0 {
                    mm_abt(&mut acc, a[s], b[s]);
                } else {
                    mma_abt(&mut acc, a[s], b[s]);
                }
                mma_async_wait::<0>();
            });
            let o = out.add(t * words);
            unroll!(W, |j| {
                unroll!(4, |k| {
                    unroll!(2, |e| {
                        *o.add((j * 4 + k) * 2 + e) = acc.tiles[0][j].data[k].0[e].to_bits();
                    });
                });
            });
        }
    }

    // Each case's tiles fit the window past the allocator's alignment slack, and the input's
    // regions hold them.
    const _: () = assert!(
        <[StFp8e4m3<64, 128>; STEPS] as Shared>::BYTES
            + <[StFp8e4m3<256, 128>; STEPS] as Shared>::BYTES
            + 1024
            <= SMEM
    );
    const _: () = assert!(<[StFp8e4m3<64, 256>; STEPS] as Shared>::BYTES <= B_AT - A_AT);
    const _: () = assert!(<[StFp8e4m3<256, 128>; STEPS] as Shared>::BYTES <= ACC_AT - B_AT);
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

const ONE: LaunchConfig1D = LaunchConfig1D::new(1, BLOCK, SMEM);

macro_rules! case {
    ($name:literal, $n:literal, $c:literal, $w:literal, $reset:literal) => {
        Case {
            name: $name,
            ours: |m, s, input, out| {
                let prep = m.prepare_abt::<$n, $c, $w, $reset>(ONE)?;
                // SAFETY: `input` holds `IN_BYTES`, `out` `OUT_WORDS` words.
                unsafe {
                    m.abt::<$n, $c, $w, $reset>(s, &prep, input as *const u8, out as *mut u32)?
                };
                Ok(())
            },
        }
    };
}

/// `wgmma_fp8.cu`'s `CASES_`, in order.
const CASES: &[Case] = &[
    case!("mma_abt_n32_k256", 32, 256, 2, 0),
    case!("mma_abt_n64_k64", 64, 64, 4, 0),
    case!("mma_abt_n64_k128", 64, 128, 4, 0),
    case!("mma_abt_n128_k64", 128, 64, 8, 0),
    case!("mma_abt_n128_k128", 128, 128, 8, 0),
    case!("mma_abt_n192_k64", 192, 64, 12, 0),
    case!("mma_abt_n192_k128", 192, 128, 12, 0),
    case!("mma_abt_n256_k64", 256, 64, 16, 0),
    case!("mma_abt_n256_k128", 256, 128, 16, 0),
    case!("mm_abt_n64_k64", 64, 64, 4, 1),
    case!("mm_abt_n128_k128", 128, 128, 8, 1),
    case!("mm_abt_n192_k64", 192, 64, 12, 1),
    case!("mm_abt_n256_k128", 256, 128, 16, 1),
];

/// The input's bytes: e4m3 operands with their edges, then the accumulator's f32 starts.
fn input() -> Vec<u8> {
    let e4m3_edges: [u8; 8] = [0x00, 0x80, 0x7E, 0xFE, 0x01, 0x81, 0x08, 0x88];
    let f32_edges: [u32; 10] = [
        0x0000_0000, // +0
        0x8000_0000, // -0
        0x7F80_0000, // +inf
        0xFF80_0000, // -inf
        0x7FC0_0000, // NaN
        0x7F7F_FFFF, // f32's max
        0xFF7F_FFFF, // -f32's max
        0x0000_0001, // the least subnormal
        0x807F_FFFF, // -the greatest subnormal
        0x4B80_0001, // 2^24 + 2: a sum's low bits round
    ];
    let mut state: u32 = 0x2545_F491;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let zero_block = (B_AT + 3 * 1024)..(B_AT + 4 * 1024);
    (0..IN_BYTES)
        .map(|i| (i, next()))
        .collect::<Vec<_>>()
        .chunks(4)
        .flat_map(|w| {
            let (i, r) = w[0];
            if i >= ACC_AT {
                let bits = if (i / 4) % 13 == 5 {
                    f32_edges[((i / 4 / 13) as usize) % f32_edges.len()]
                } else {
                    // ±2^-10 .. 2^20: some the products swamp, some that swamp them.
                    (r & 0x8000_0000) | ((117 + (r >> 24) % 31) << 23) | (r & 0x007F_FFFF)
                };
                return bits.to_le_bytes().to_vec();
            }
            w.iter()
                .map(|&(i, r)| {
                    if zero_block.contains(&i) {
                        0
                    } else if i % 4099 == 17 {
                        0x7F // NaN, sparse: its row or column only
                    } else if i % 11 == 3 {
                        e4m3_edges[((i / 11) as usize) % e4m3_edges.len()]
                    } else {
                        // Any e4m3 but NaN (S.1111.111).
                        let b = (r >> 8) as u8;
                        if b & 0x7F == 0x7F { b ^ 0x01 } else { b }
                    }
                })
                .collect()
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
            *tk.get(b"tkfix_wgmma_fp8_cases")?,
            *tk.get(b"tkfix_wgmma_fp8_name")?,
            *tk.get(b"tkfix_wgmma_fp8_run")?,
        )
    };
    let n = unsafe { cases() };
    assert_eq!(
        n as usize,
        CASES.len(),
        "wgmma_fp8.cu has {n} cases, wgmma_fp8.rs {}",
        CASES.len()
    );
    let input = DeviceBuffer::from_host(stream, &input())?;
    let out_bytes = 4 * OUT_WORDS as usize;
    let mut failed = 0;
    for (i, c) in CASES.iter().enumerate() {
        let theirs_name = unsafe { CStr::from_ptr(name(i as i32)) }.to_str()?;
        assert_eq!(
            theirs_name, c.name,
            "case {i}: wgmma_fp8.cu names it {theirs_name}"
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
            println!("FIXTURE wgmma_fp8/{} IDENTICAL ({} bytes)", c.name, a.len());
        } else {
            println!(
                "FIXTURE wgmma_fp8/{} DIFFER {}/{} words",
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
