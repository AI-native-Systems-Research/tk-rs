//! #35's fixture: bf16 warpgroup MMA (`mma_bf16`, and `mma`'s fences) against `tk/wgmma_bf16.cu`,
//! which runs the same cases through ThunderKittens. Each case fills its shared operands from the
//! input's raw bf16 words and its accumulator (and register A) from the thread's words, runs the
//! live form, and dumps every accumulator word per thread; the harness compares the two outputs
//! byte for byte. The operands carry the edges a bf16 product reaches (±0, subnormals, ±inf, NaNs,
//! values whose products overflow f32), the accumulators f32's (±0, ±inf, NaNs, subnormals). The
//! n256 cases check the module's N-split (two m64n128k16 per K chunk) against TK's one m64n256k16;
//! the n32 `abt` cases are the bf16 B8's normal box (`executor`'s `Template::GemvBf16`).
//! The case list (order and names) is `wgmma_bf16.cu`'s `CASES_`.

use std::ffi::{CStr, c_char, c_void};

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::shared::{DynamicSharedArray, cvta_generic_to_shared_u32};
use cuda_device::{cuda_module, kernel, launch_contract, thread};

/// Dynamic shared memory per case (`wgmma_bf16.cu`'s `SMEM`).
const SMEM: u32 = 160 * 1024;
/// The input's accumulator words, then its register-A words (`ACC_AT`, `REG_AT`).
const ACC_AT: u32 = 40 * 1024;
const REG_AT: u32 = ACC_AT + BLOCK * 128;
/// The input's words: operands, 128 accumulator words and 32 register-A words a thread.
const IN_WORDS: u32 = REG_AT + BLOCK * 32;
/// The second accumulator's dump (`E_AT`), and the output's words.
const E_AT: u32 = BLOCK * 128;
const DUMP_WORDS: u32 = 2 * E_AT;
/// Threads per block: one warpgroup.
const BLOCK: u32 = 128;

// `#[launch_contract]` takes literals: the constants above must agree with them.
const _: () = assert!(SMEM == 163840, "launch_contract's dynamic_shared is SMEM");
const _: () = assert!(BLOCK == 128, "launch_contract's block");
// The operand words fill at most the window's tiles.
const _: () = assert!(ACC_AT * 4 <= SMEM);

#[cuda_module]
pub mod kernels {
    use super::*;
    use scratchy_target_cuda_tiles::alloc::TmaSwizzleAllocator;
    use scratchy_target_cuda_tiles::dtype::{Bf16x2, F32x2};
    use scratchy_target_cuda_tiles::mma::{mma_async_wait, mma_fence_no_tile};
    use scratchy_target_cuda_tiles::mma_bf16::{
        mm_ab, mm_abt, mm_atb, mma_ab, mma_ab_reg, mma_abt,
    };
    use scratchy_target_cuda_tiles::rt::{RtBf, RtFl};
    use scratchy_target_cuda_tiles::st::{Shared, StBf};
    use scratchy_target_cuda_tiles::unroll;

    /// The dynamic window and its shared offset.
    #[inline(always)]
    unsafe fn window() -> (*mut u8, u32) {
        let smem = DynamicSharedArray::<u8, 16>::get_raw();
        (smem, unsafe { cvta_generic_to_shared_u32(smem) })
    }

    /// `wgmma_bf16.cu`'s `dump` of an f32 tile: thread `t`'s words at `out[t·N ..]`.
    #[inline(always)]
    unsafe fn dump<const W: usize>(x: &RtFl<1, W>, out: *mut u32) {
        let base = thread::threadIdx_x() as usize * W * 8;
        unroll!(W, |j| {
            unroll!(4, |k| {
                unroll!(2, |e| {
                    let w = (j * 4 + k) * 2 + e;
                    unsafe { *out.add(base + w) = x.tiles[0][j].data[k].0[e].to_bits() };
                });
            });
        });
    }

    /// `undump` of an f32 tile: thread `t`'s words from `input[t·N ..]`.
    #[inline(always)]
    unsafe fn undump<const W: usize>(x: &mut RtFl<1, W>, input: *const u32) {
        let base = thread::threadIdx_x() as usize * W * 8;
        unroll!(W, |j| {
            unroll!(4, |k| {
                let w = base + (j * 4 + k) * 2;
                let v = unsafe { [*input.add(w), *input.add(w + 1)] };
                x.tiles[0][j].data[k] = F32x2([f32::from_bits(v[0]), f32::from_bits(v[1])]);
            });
        });
    }

    /// `undump` of a bf16 tile.
    #[inline(always)]
    unsafe fn undump_bf<const W: usize>(x: &mut RtBf<1, W>, input: *const u32) {
        let base = thread::threadIdx_x() as usize * W * 4;
        unroll!(W, |j| {
            unroll!(4, |k| {
                x.tiles[0][j].data[k] = Bf16x2(unsafe { *input.add(base + j * 4 + k) });
            });
        });
    }

    /// `wgmma_bf16.cu`'s `fill_smem`: `bytes` at the tile at shared offset `at`, from `input`.
    #[inline(always)]
    unsafe fn fill_smem(at: u32, bytes: u32, input: *const u32) {
        let (smem, start) = unsafe { window() };
        let dst = unsafe { smem.add((at - start) as usize) } as *mut u32;
        let mut i = thread::threadIdx_x();
        while i < bytes / 4 {
            unsafe { *dst.add(i as usize) = *input.add(i as usize) };
            i += thread::blockDim_x();
        }
        thread::sync_threads();
    }

    /// `wgmma_bf16.cu`'s `abt<N, K, ACC>`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 163840, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn abt<const N: u32, const K: u32, const W: usize, const ACC: bool>(
        input: *const u32,
        out: *mut u32,
    ) {
        let (_, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        let a: [StBf<64, K>; 2] = al.allocate();
        let b: [StBf<N, K>; 2] = al.allocate();
        let mut d = RtFl::<1, W>::new();
        unsafe {
            fill_smem(
                a[0].base,
                <[StBf<64, K>; 2]>::BYTES + <[StBf<N, K>; 2]>::BYTES,
                input,
            );
            undump(&mut d, input.add(ACC_AT as usize));
            if ACC {
                mma_abt(&mut d, a[0], b[0]);
            } else {
                mm_abt(&mut d, a[0], b[0]);
            }
            mma_abt(&mut d, a[1], b[1]);
            mma_async_wait::<0>();
            dump(&d, out);
        }
    }

    /// `wgmma_bf16.cu`'s `ab<N, K, ACC>`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 163840, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn ab<const N: u32, const K: u32, const W: usize, const ACC: bool>(
        input: *const u32,
        out: *mut u32,
    ) {
        let (_, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        let a: [StBf<64, K>; 2] = al.allocate();
        let b: [StBf<K, N>; 2] = al.allocate();
        let mut d = RtFl::<1, W>::new();
        unsafe {
            fill_smem(
                a[0].base,
                <[StBf<64, K>; 2]>::BYTES + <[StBf<K, N>; 2]>::BYTES,
                input,
            );
            undump(&mut d, input.add(ACC_AT as usize));
            if ACC {
                mma_ab(&mut d, a[0], b[0]);
            } else {
                mm_ab(&mut d, a[0], b[0]);
            }
            mma_ab(&mut d, a[1], b[1]);
            mma_async_wait::<0>();
            dump(&d, out);
        }
    }

    /// `wgmma_bf16.cu`'s `atb<N, K>`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 163840, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn atb<const N: u32, const K: u32, const W: usize>(
        input: *const u32,
        out: *mut u32,
    ) {
        let (_, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        let a: [StBf<K, 64>; 2] = al.allocate();
        let b: StBf<K, N> = al.allocate();
        let (mut d, mut e) = (RtFl::<1, W>::new(), RtFl::<1, W>::new());
        unsafe {
            fill_smem(
                a[0].base,
                <[StBf<K, 64>; 2]>::BYTES + StBf::<K, N>::BYTES,
                input,
            );
            undump(&mut d, input.add(ACC_AT as usize));
            undump(&mut e, input.add(ACC_AT as usize));
            mm_atb(&mut d, a[0], b);
            mm_atb(&mut e, a[1], b);
            mma_async_wait::<0>();
            dump(&d, out);
            dump(&e, out.add(E_AT as usize));
        }
    }

    /// `wgmma_bf16.cu`'s `ab_reg<N, K>`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 163840, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn ab_reg<const N: u32, const K: u32, const KT: usize, const W: usize>(
        input: *const u32,
        out: *mut u32,
    ) {
        let (_, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        let v: [StBf<K, N>; 2] = al.allocate();
        let mut o = RtFl::<1, W>::new();
        let (mut a0, mut a1) = (RtBf::<1, KT>::new(), RtBf::<1, KT>::new());
        unsafe {
            fill_smem(v[0].base, <[StBf<K, N>; 2]>::BYTES, input);
            undump(&mut o, input.add(ACC_AT as usize));
            undump_bf(&mut a0, input.add(REG_AT as usize));
            undump_bf(
                &mut a1,
                input.add((REG_AT + BLOCK * KT as u32 * 4) as usize),
            );
            mma_fence_no_tile();
            mma_ab_reg(&mut o, &a0, v[0]);
            mma_ab_reg(&mut o, &a1, v[1]);
            mma_async_wait::<0>();
            dump(&o, out);
        }
    }

    // Each kernel's shared tiles fit its window past the allocator's alignment, and its operand
    // words.
    const _: () = assert!(4 * StBf::<64, 256>::BYTES + 1024 <= SMEM);
    const _: () = assert!(4 * StBf::<64, 256>::BYTES <= 4 * ACC_AT);
    const _: () = assert!(2 * StBf::<64, 64>::BYTES + 2 * StBf::<256, 64>::BYTES <= 4 * ACC_AT);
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
    ($name:literal, $k:ident, $prep:ident $(, $g:tt)*) => {
        Case {
            name: $name,
            ours: |m, s, input, out| {
                let prep = m.$prep::<$($g),*>(ONE)?;
                // SAFETY: `input` holds `IN_WORDS` words and `out` `DUMP_WORDS`.
                unsafe { m.$k::<$($g),*>(s, &prep, input as *const u32, out as *mut u32)? };
                Ok(())
            },
        }
    };
}

/// `wgmma_bf16.cu`'s `CASES_`, in order.
const CASES: &[Case] = &[
    case!("abt_mm_n64_k64", abt, prepare_abt, 64, 64, 4, false),
    case!("abt_acc_n64_k64", abt, prepare_abt, 64, 64, 4, true),
    case!("abt_mm_n64_k256", abt, prepare_abt, 64, 256, 4, false),
    case!("abt_mm_n256_k64", abt, prepare_abt, 256, 64, 16, false),
    case!("abt_acc_n256_k64", abt, prepare_abt, 256, 64, 16, true),
    // The bf16 B8's box (#83 3.3): m64n32k16, its 128-column K step accumulated.
    case!("abt_mm_n32_k64", abt, prepare_abt, 32, 64, 2, false),
    case!("abt_acc_n32_k128", abt, prepare_abt, 32, 128, 2, true),
    case!("ab_mm_n64_k64", ab, prepare_ab, 64, 64, 4, false),
    case!("ab_acc_n64_k64", ab, prepare_ab, 64, 64, 4, true),
    case!("ab_mm_n32_k64", ab, prepare_ab, 32, 64, 2, false),
    case!("ab_acc_n32_k64", ab, prepare_ab, 32, 64, 2, true),
    case!("atb_mm_n32_k64", atb, prepare_atb, 32, 64, 2),
    case!(
        "ab_reg_acc_n256_k64",
        ab_reg,
        prepare_ab_reg,
        256,
        64,
        4,
        16
    ),
];

/// A xorshift stream.
fn stream(seed: u32) -> impl FnMut() -> u32 {
    let mut state = seed;
    move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    }
}

/// The input words: bf16 pairs for the operands and register A, f32 bits for the accumulators.
fn input() -> Vec<u8> {
    // bf16: the zeros and subnormals often (they meet every product), the products that
    // overflow f32 and the infinities and NaNs rarely (one poisons a whole dot product).
    let common: [u16; 6] = [
        0x0000, // +0
        0x8000, // -0
        0x0001, // the least subnormal
        0x807F, // -the greatest subnormal
        0x0080, // the least normal
        0x3F80, // 1
    ];
    let rare: [u16; 6] = [
        0x7F80, // +inf
        0xFF80, // -inf
        0x7FC0, // NaN
        0xFFC1, // -NaN with a payload
        0x7F7F, // bf16's max: its square overflows f32
        0x5F00, // 2^63: a product past f32's max
    ];
    let mut next = stream(0x9E37_79B9);
    let mut bf = |i: usize| -> u16 {
        let r = next();
        if i % 997 == 501 {
            rare[(i / 997) % rare.len()]
        } else if i % 11 == 4 {
            common[(i / 11) % common.len()]
        } else {
            // 2^-12 .. 2^11, both signs, all 7 mantissa bits.
            ((r & 0x8000) | ((115 + (r >> 20) % 24) << 7) | (r & 0x7F)) as u16
        }
    };
    let f32_edges: [u32; 10] = [
        0x0000_0000, // +0
        0x8000_0000, // -0
        0x7F80_0000, // +inf
        0xFF80_0000, // -inf
        0x7FC0_0000, // NaN
        0xFFC0_0001, // -NaN with a payload
        0x0000_0001, // the least subnormal
        0x807F_FFFF, // -the greatest subnormal
        0x7F7F_FFFF, // f32's max
        0x3F80_0000, // 1
    ];
    let mut next_acc = stream(0x85EB_CA6B);
    (0..IN_WORDS as usize)
        .map(|w| {
            let at = w as u32;
            if (ACC_AT..REG_AT).contains(&at) {
                let r = next_acc();
                if w % 37 == 5 {
                    f32_edges[(w / 37) % f32_edges.len()]
                } else {
                    // 2^-8 .. 2^15, both signs.
                    (r & 0x8000_0000) | ((119 + (r >> 24) % 24) << 23) | (r & 0x007F_FFFF)
                }
            } else {
                u32::from(bf(2 * w)) | (u32::from(bf(2 * w + 1)) << 16)
            }
        })
        .flat_map(u32::to_le_bytes)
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
            *tk.get(b"tkfix_wgmma_bf16_cases")?,
            *tk.get(b"tkfix_wgmma_bf16_name")?,
            *tk.get(b"tkfix_wgmma_bf16_run")?,
        )
    };
    let n = unsafe { cases() };
    assert_eq!(
        n as usize,
        CASES.len(),
        "wgmma_bf16.cu has {n} cases, wgmma_bf16.rs {}",
        CASES.len()
    );
    let input = DeviceBuffer::from_host(stream, &input())?;
    let out_bytes = 4 * DUMP_WORDS as usize;
    let mut failed = 0;
    for (i, c) in CASES.iter().enumerate() {
        let theirs_name = unsafe { CStr::from_ptr(name(i as i32)) }.to_str()?;
        assert_eq!(
            theirs_name, c.name,
            "case {i}: wgmma_bf16.cu names it {theirs_name}"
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
        let word = |v: &[u8], j: usize| {
            u32::from_le_bytes([v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]])
        };
        let at: Vec<usize> = (0..a.len() / 4)
            .filter(|&j| word(&a, j) != word(&b, j))
            .collect();
        // A case that wrote nothing would compare sentinel to sentinel.
        let written = (0..a.len() / 4).any(|j| word(&b, j) != 0xA5A5_A5A5);
        if at.is_empty() && written {
            println!(
                "FIXTURE wgmma_bf16/{} IDENTICAL ({} bytes)",
                c.name,
                a.len()
            );
        } else {
            println!(
                "FIXTURE wgmma_bf16/{} DIFFER {}/{} words{}",
                c.name,
                at.len(),
                a.len() / 4,
                if written { "" } else { " (TK wrote nothing)" }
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
