//! #28's fixture: the types core (`dtype`, `st`, `sv`, `gl`, `alloc`, `convert`) against
//! `tk/types.cu`, which runs the same cases through ThunderKittens. Each case writes a layout's
//! every element (or allocation, offset, conversion) from the same inputs, and the harness compares
//! the two outputs byte for byte. The case list (order and names) is `types.cu`'s `NAMES`.

use std::ffi::{CStr, c_char, c_void};

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::shared::{DynamicSharedArray, cvta_generic_to_shared_u32};
use cuda_device::{cuda_module, kernel, launch_contract, thread};

/// Dynamic shared memory per case (`types.cu`'s `SMEM`).
const SMEM: u32 = 40 * 1024;
/// Threads per block (`types.cu`'s launches).
const BLOCK: u32 = 128;
/// Descriptor chunks recorded per major (`types.cu`'s `CHUNKS`).
const CHUNKS: u32 = 8;
/// The u64s after a tile's bytes: K-major base and chunks, MN-major base and chunks, the offset.
const DESC_WORDS: u32 = 2 * (1 + CHUNKS) + 1;
/// Bytes of the e4m3 converters' output per thread.
const CVT_STRIDE: u32 = 64;
/// Threads of the converters' case.
const CVT_N: u32 = 512;

// `#[launch_contract]` takes literals: the constants above must agree with them.
const _: () = assert!(SMEM == 40960, "launch_contract's dynamic_shared is SMEM");
const _: () = assert!(BLOCK == 128, "launch_contract's block is BLOCK");

#[cuda_module]
pub mod kernels {
    use super::*;
    use scratchy_target_cuda_tiles::alloc::TmaSwizzleAllocator;
    use scratchy_target_cuda_tiles::convert;
    use scratchy_target_cuda_tiles::dtype::{Bf16, Bf16x2, Dtype, Fp8e4m3, Fp8e4m3x2, Fp8e4m3x4};
    use scratchy_target_cuda_tiles::gl::{Coord, Gl, Unit};
    use scratchy_target_cuda_tiles::st::{Shared, St, StBf, StDescriptor, StFl, StFp8e4m3};
    use scratchy_target_cuda_tiles::sv::{Sv, SvBf, SvFl, SvFp8e4m3};

    /// The dynamic window and its shared offset.
    #[inline(always)]
    unsafe fn window() -> (*mut u8, u32) {
        let smem = DynamicSharedArray::<u8, 16>::get_raw();
        (smem, unsafe { cvta_generic_to_shared_u32(smem) })
    }

    /// The byte at shared offset `at` of the window starting at `start`.
    #[inline(always)]
    unsafe fn byte(smem: *mut u8, start: u32, at: u32) -> *mut u8 {
        unsafe { smem.add((at - start) as usize) }
    }

    #[inline(always)]
    unsafe fn st_layout<T: Dtype, const R: u32, const C: u32, const SW: bool, const SB: u32>(
        input: *const u8,
        out: *mut u8,
    ) {
        let (smem, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        let t: St<T, R, C, SW, SB> = al.allocate();
        if thread::threadIdx_x() != 0 {
            return;
        }
        let bytes = St::<T, R, C, SW, SB>::BYTES;
        unsafe {
            for i in 0..bytes {
                *byte(smem, start, t.base + i) = 0;
            }
            for r in 0..R {
                for c in 0..C {
                    let e = t.idx(r, c);
                    for b in 0..T::BYTES {
                        *byte(smem, start, e + b) =
                            *input.add(((r * C + c) * T::BYTES + b) as usize);
                    }
                }
            }
            for i in 0..bytes {
                *out.add(i as usize) = *byte(smem, start, t.base + i);
            }
            let d = out.add(bytes as usize) as *mut u64;
            if SW {
                let k = StDescriptor::<T, R, C, SB, false>::new(St::at(t.base));
                let mn = StDescriptor::<T, R, C, SB, true>::new(St::at(t.base));
                *d = k.base_desc;
                for i in 0..CHUNKS {
                    *d.add(1 + i as usize) = k.chunk_descriptor(i);
                }
                *d.add(1 + CHUNKS as usize) = mn.base_desc;
                for i in 0..CHUNKS {
                    *d.add(2 + (CHUNKS + i) as usize) = mn.chunk_descriptor(i);
                }
            }
            *d.add(2 + 2 * CHUNKS as usize) = u64::from(t.base);
        }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 40960, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn st_layout_bf<const R: u32, const C: u32, const SW: bool, const SB: u32>(
        input: *const u8,
        out: *mut u8,
    ) {
        unsafe { st_layout::<Bf16, R, C, SW, SB>(input, out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 40960, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn st_layout_fp8<const R: u32, const C: u32, const SW: bool, const SB: u32>(
        input: *const u8,
        out: *mut u8,
    ) {
        unsafe { st_layout::<Fp8e4m3, R, C, SW, SB>(input, out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 40960, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn st_layout_fl<const R: u32, const C: u32, const SW: bool, const SB: u32>(
        input: *const u8,
        out: *mut u8,
    ) {
        unsafe { st_layout::<f32, R, C, SW, SB>(input, out) }
    }

    #[inline(always)]
    unsafe fn st_subtiles<T: Dtype, const R: u32, const C: u32, const SR: u32, const SC: u32>(
        out: *mut u8,
    ) {
        let (smem, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        let t: St<T, R, C> = al.allocate();
        if thread::threadIdx_x() != 0 {
            return;
        }
        let bytes = St::<T, R, C>::BYTES;
        unsafe {
            for i in 0..bytes {
                *byte(smem, start, t.base + i) = 0;
            }
            let mut blk: u32 = 0;
            for rr in 0..R / SR {
                for cc in 0..C / SC {
                    let s = t.subtile::<SR, SC>(rr, cc);
                    for r in 0..SR {
                        for c in 0..SC {
                            let v = blk.wrapping_mul(0x0100_0193)
                                ^ r.wrapping_mul(0x9E37)
                                ^ c.wrapping_mul(0x85EB);
                            let e = s.idx(r, c);
                            for b in 0..T::BYTES {
                                *byte(smem, start, e + b) = (v >> (8 * b)) as u8;
                            }
                        }
                    }
                    blk += 1;
                }
            }
            for i in 0..bytes {
                *out.add(i as usize) = *byte(smem, start, t.base + i);
            }
        }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 40960, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn st_subtiles_bf<const R: u32, const C: u32, const SR: u32, const SC: u32>(
        out: *mut u8,
    ) {
        unsafe { st_subtiles::<Bf16, R, C, SR, SC>(out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 40960, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn st_subtiles_fp8<const R: u32, const C: u32, const SR: u32, const SC: u32>(
        out: *mut u8,
    ) {
        unsafe { st_subtiles::<Fp8e4m3, R, C, SR, SC>(out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 40960, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn st_subtiles_fl<const R: u32, const C: u32, const SR: u32, const SC: u32>(
        out: *mut u8,
    ) {
        unsafe { st_subtiles::<f32, R, C, SR, SC>(out) }
    }

    #[inline(always)]
    unsafe fn sv_layout<T: Dtype, const L: u32, const SL: u32>(out: *mut u8) {
        let (smem, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        let v: Sv<T, L> = al.allocate();
        if thread::threadIdx_x() != 0 {
            return;
        }
        let bytes = Sv::<T, L>::BYTES;
        unsafe {
            for i in 0..bytes {
                *byte(smem, start, v.base + i) = 0;
            }
            for i in 0..L {
                for b in 0..T::BYTES {
                    *byte(smem, start, v.idx(i) + b) = (i * 3 + b + 1) as u8;
                }
            }
            for j in 0..L / SL {
                let s = v.subvec::<SL>(j);
                for b in 0..T::BYTES {
                    *byte(smem, start, s.idx(0) + b) = (0xF0 + j) as u8;
                }
            }
            for i in 0..bytes {
                *out.add(i as usize) = *byte(smem, start, v.base + i);
            }
        }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 40960, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn sv_layout_bf<const L: u32, const SL: u32>(out: *mut u8) {
        unsafe { sv_layout::<Bf16, L, SL>(out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 40960, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn sv_layout_fp8<const L: u32, const SL: u32>(out: *mut u8) {
        unsafe { sv_layout::<Fp8e4m3, L, SL>(out) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 40960, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn sv_layout_fl<const L: u32, const SL: u32>(out: *mut u8) {
        unsafe { sv_layout::<f32, L, SL>(out) }
    }

    /// `types.cu`'s `alloc_seq`: each allocation's offset from the window, then the window's.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 40960, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn alloc_seq(out: *mut u32) {
        let (_, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        if thread::threadIdx_x() != 0 {
            return;
        }
        let mut n = 0;
        let mut rec = |at: u32| {
            unsafe { *out.add(n) = at - start };
            n += 1;
        };
        let a: StBf<16, 64, false> = al.allocate();
        rec(a.base);
        let b: SvFl<16> = al.allocate();
        rec(b.base);
        let c: [[SvBf<32>; 2]; 3] = al.allocate();
        rec(c[0][0].base);
        rec(c[0][1].base);
        rec(c[1][0].base);
        rec(c[1][1].base);
        rec(c[2][0].base);
        rec(c[2][1].base);
        let d: [StFp8e4m3<64, 256>; 2] = al.allocate();
        rec(d[0].base);
        rec(d[1].base);
        let e: SvFl<16> = al.allocate_aligned::<16, _>();
        rec(e.base);
        let f: [SvFp8e4m3<48>; 2] = al.allocate();
        rec(f[0].base);
        rec(f[1].base);
        let g: StFl<16, 16> = al.allocate();
        rec(g.base);
        unsafe { *out.add(n) = start };
    }

    /// `types.cu`'s `gl_coord`: element offsets, shapes, strides and unit coordinates, as i64s.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn gl_coord(
        kv: Gl<Fp8e4m3, -1, -1, 16, 128>,
        fx: Gl<Bf16, 1, 4, -1, 256>,
        out: *mut i64,
    ) {
        if thread::threadIdx_x() != 0 {
            return;
        }
        let mut n = 0;
        let mut put = |v: i64| {
            unsafe { *out.add(n) = v };
            n += 1;
        };
        let kv_at = |b, d, r, c| {
            (kv.ptr(Coord::new(b, d, r, c)) as u64 - kv.raw_ptr as u64) / u64::from(Fp8e4m3::BYTES)
        };
        let fx_at = |b, d, r, c| {
            (fx.ptr(Coord::new(b, d, r, c)) as u64 - fx.raw_ptr as u64) / u64::from(Bf16::BYTES)
        };
        put(kv_at(0, 0, 0, 0) as i64);
        put(kv_at(1, 2, 3, 4) as i64);
        put(kv_at(6, 1, 15, 127) as i64);
        put(kv_at(2, 3, 0, 64) as i64);
        put(fx_at(0, 0, 0, 0) as i64);
        put(fx_at(0, 2, 3, 4) as i64);
        put(fx_at(0, 1, 15, 127) as i64);
        put(fx_at(0, 3, 0, 64) as i64);
        put(i64::from(kv.batch()));
        put(i64::from(kv.depth()));
        put(i64::from(kv.rows()));
        put(i64::from(kv.cols()));
        put(kv.numel() as i64);
        put(kv.shape::<0>() as i64);
        put(kv.shape::<1>() as i64);
        put(kv.shape::<2>() as i64);
        put(kv.shape::<3>() as i64);
        put(kv.stride::<0>() as i64);
        put(kv.stride::<1>() as i64);
        put(kv.stride::<2>() as i64);
        put(kv.stride::<3>() as i64);
        put(i64::from(fx.batch()));
        put(i64::from(fx.depth()));
        put(i64::from(fx.rows()));
        put(i64::from(fx.cols()));
        put(fx.stride::<0>() as i64);
        put(fx.stride::<1>() as i64);
        put(fx.stride::<2>() as i64);
        let mut unit = |u: Coord| {
            put(i64::from(u.b));
            put(i64::from(u.d));
            put(i64::from(u.r));
            put(i64::from(u.c));
        };
        unit(Coord::<StBf<64, 64>>::new(1, 2, 3, 4).unit_coord::<2, 3>());
        unit(Coord::<StBf<64, 64>>::new(1, 2, 3, 4).unit_coord::<1, 3>());
        unit(Coord::<StFp8e4m3<32, 256>>::new(0, 5, 7, 2).unit_coord::<0, 3>());
        unit(Coord::<SvBf<64>>::new(1, 2, 3, 4).unit_coord::<-1, 3>());
        unit(Coord::<Unit>::new(1, 2, 3, 4).unit_coord::<2, 3>());
        let q = Coord::<Unit>::new(9, 8, 7, 6);
        put(i64::from(q.dim::<0>()));
        put(i64::from(q.dim::<1>()));
        put(i64::from(q.dim::<2>()));
        put(i64::from(q.dim::<3>()));
    }

    /// `types.cu`'s `convert`: thread `i`'s eight conversions, as 16 u32 words (`types.cu` says
    /// why whole words).
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), min_compute_capability = (9, 0))]
    pub unsafe fn convert(
        f4: *const [f32; 4],
        b4: *const u32,
        h2: *const u32,
        out: *mut u32,
        n: u32,
    ) {
        let i = thread::blockIdx_x() * BLOCK + thread::threadIdx_x();
        if i >= n {
            return;
        }
        unsafe {
            let o = out.add((i * CVT_STRIDE / 4) as usize);
            let f = *f4.add(i as usize);
            let b = *b4.add(i as usize);
            let h = *h2.add(i as usize);
            *o = convert::e4m3x4_from_f32x4(f).0;
            let q = convert::f32x4_from_e4m3x4(Fp8e4m3x4(b));
            *o.add(1) = q[0].to_bits();
            *o.add(2) = q[1].to_bits();
            *o.add(3) = q[2].to_bits();
            *o.add(4) = q[3].to_bits();
            *o.add(5) = u32::from(convert::e4m3x2_from_f32x2([f[0], f[1]]).0);
            let d = convert::f32x2_from_e4m3x2(Fp8e4m3x2(b as u16));
            *o.add(6) = d[0].to_bits();
            *o.add(7) = d[1].to_bits();
            *o.add(8) = u32::from(convert::e4m3_from_f32(f[0]).0);
            *o.add(9) = convert::f32_from_e4m3(Fp8e4m3(b as u8)).to_bits();
            *o.add(10) = convert::bf16x2_from_e4m3x4(Fp8e4m3x4(b)).0;
            *o.add(11) = convert::e4m3x4_from_bf16x2(Bf16x2(h)).0;
            for k in 12..CVT_STRIDE / 4 {
                *o.add(k as usize) = 0;
            }
        }
    }
}

type TkCases = unsafe extern "C" fn() -> i32;
type TkName = unsafe extern "C" fn(i32) -> *const c_char;
type TkRun =
    unsafe extern "C" fn(i32, *const c_void, *mut c_void, *const c_void, i32, *mut c_void) -> i32;

/// One case: its name, output bytes, and the port's launch.
struct Case {
    name: &'static str,
    out: usize,
    ours: fn(&kernels::LoadedModule, &CudaStream, &Bufs) -> Result<(), Box<dyn std::error::Error>>,
}

/// The device buffers every case reads: the st cases' element bytes, the converters' inputs.
struct Bufs {
    input: DeviceBuffer<u8>,
    cvt: DeviceBuffer<u8>,
    out: DeviceBuffer<u8>,
}

/// The bytes of a tile case's output: the tile, then `DESC_WORDS` u64s.
const fn st_out(bytes: u32) -> usize {
    (bytes + 8 * DESC_WORDS) as usize
}

const ONE: LaunchConfig1D = LaunchConfig1D::new(1, BLOCK, SMEM);

macro_rules! st_case {
    ($name:literal, $k:ident, $prep:ident, $ty:ty, $r:literal, $c:literal, $sw:literal, $sb:literal) => {
        Case {
            name: $name,
            out: st_out(<$ty>::BYTES),
            ours: |m, s, b| {
                let prep = m.$prep::<$r, $c, $sw, $sb>(ONE)?;
                // SAFETY: `input` holds `R * C` elements' bytes and `out` this case's `out` bytes.
                unsafe {
                    m.$k::<$r, $c, $sw, $sb>(
                        s,
                        &prep,
                        b.input.cu_deviceptr() as *const u8,
                        b.out.cu_deviceptr() as *mut u8,
                    )?
                };
                Ok(())
            },
        }
    };
}

macro_rules! sub_case {
    ($name:literal, $k:ident, $prep:ident, $ty:ty, $r:literal, $c:literal, $sr:literal, $sc:literal) => {
        Case {
            name: $name,
            out: <$ty>::BYTES as usize,
            ours: |m, s, b| {
                let prep = m.$prep::<$r, $c, $sr, $sc>(ONE)?;
                // SAFETY: `out` holds the parent tile's bytes.
                unsafe { m.$k::<$r, $c, $sr, $sc>(s, &prep, b.out.cu_deviceptr() as *mut u8)? };
                Ok(())
            },
        }
    };
}

macro_rules! sv_case {
    ($name:literal, $k:ident, $prep:ident, $ty:ty, $l:literal, $sl:literal) => {
        Case {
            name: $name,
            out: <$ty>::BYTES as usize,
            ours: |m, s, b| {
                let prep = m.$prep::<$l, $sl>(ONE)?;
                // SAFETY: `out` holds the vector's bytes.
                unsafe { m.$k::<$l, $sl>(s, &prep, b.out.cu_deviceptr() as *mut u8)? };
                Ok(())
            },
        }
    };
}

use scratchy_target_cuda_tiles::st::{StBf, StFl, StFp8e4m3};
use scratchy_target_cuda_tiles::sv::{SvBf, SvFl, SvFp8e4m3};

/// `types.cu`'s `NAMES`, in order.
const CASES: &[Case] = &[
    st_case!("st_bf_64x64", st_layout_bf, prepare_st_layout_bf, StBf<64, 64>, 64, 64, true, 0),
    st_case!("st_bf_16x32", st_layout_bf, prepare_st_layout_bf, StBf<16, 32>, 16, 32, true, 0),
    st_case!("st_bf_16x16", st_layout_bf, prepare_st_layout_bf, StBf<16, 16>, 16, 16, true, 0),
    st_case!("st_bf_64x64_sb64", st_layout_bf, prepare_st_layout_bf, StBf<64, 64, true, 64>, 64, 64, true, 64),
    st_case!("st_bf_64x256", st_layout_bf, prepare_st_layout_bf, StBf<64, 256>, 64, 256, true, 0),
    st_case!("st_bf_16x256_plain", st_layout_bf, prepare_st_layout_bf, StBf<16, 256, false>, 16, 256, false, 0),
    st_case!("st_bf_16x64_plain", st_layout_bf, prepare_st_layout_bf, StBf<16, 64, false>, 16, 64, false, 0),
    st_case!("st_fp8_64x256", st_layout_fp8, prepare_st_layout_fp8, StFp8e4m3<64, 256>, 64, 256, true, 0),
    st_case!("st_fp8_32x64", st_layout_fp8, prepare_st_layout_fp8, StFp8e4m3<32, 64>, 32, 64, true, 0),
    st_case!("st_fp8_16x32", st_layout_fp8, prepare_st_layout_fp8, StFp8e4m3<16, 32>, 16, 32, true, 0),
    st_case!("st_fp8_16x256_plain", st_layout_fp8, prepare_st_layout_fp8, StFp8e4m3<16, 256, false>, 16, 256, false, 0),
    st_case!("st_fl_16x256", st_layout_fl, prepare_st_layout_fl, StFl<16, 256>, 16, 256, true, 0),
    st_case!("st_fl_16x16", st_layout_fl, prepare_st_layout_fl, StFl<16, 16>, 16, 16, true, 0),
    sub_case!("sub_bf_64x256_64x64", st_subtiles_bf, prepare_st_subtiles_bf, StBf<64, 256>, 64, 256, 64, 64),
    sub_case!("sub_fp8_64x256_32x128", st_subtiles_fp8, prepare_st_subtiles_fp8, StFp8e4m3<64, 256>, 64, 256, 32, 128),
    sub_case!("sub_fl_16x256_16x64", st_subtiles_fl, prepare_st_subtiles_fl, StFl<16, 256>, 16, 256, 16, 64),
    sv_case!(
        "sv_bf_64",
        sv_layout_bf,
        prepare_sv_layout_bf,
        SvBf<64>,
        64,
        16
    ),
    sv_case!(
        "sv_fl_16",
        sv_layout_fl,
        prepare_sv_layout_fl,
        SvFl<16>,
        16,
        16
    ),
    sv_case!(
        "sv_fp8_48",
        sv_layout_fp8,
        prepare_sv_layout_fp8,
        SvFp8e4m3<48>,
        48,
        16
    ),
    Case {
        name: "alloc_seq",
        out: 15 * 4,
        ours: |m, s, b| {
            let prep = m.prepare_alloc_seq(ONE)?;
            // SAFETY: `out` holds 15 u32s.
            unsafe { m.alloc_seq(s, &prep, b.out.cu_deviceptr() as *mut u32)? };
            Ok(())
        },
    },
    Case {
        name: "gl_coord",
        out: 52 * 8,
        ours: |m, s, b| {
            use scratchy_target_cuda_tiles::dtype::{Bf16, Fp8e4m3};
            use scratchy_target_cuda_tiles::gl::Gl;
            let p = b.input.cu_deviceptr();
            let kv = Gl::<Fp8e4m3, -1, -1, 16, 128>::new(p as *mut Fp8e4m3, 7, 5, 0, 0);
            let fx = Gl::<Bf16, 1, 4, -1, 256>::new(p as *mut Bf16, 0, 0, 9, 0);
            let prep = m.prepare_gl_coord(LaunchConfig1D::new(1, BLOCK, 0))?;
            // SAFETY: `out` holds 52 i64s; neither view is dereferenced.
            unsafe { m.gl_coord(s, &prep, kv, fx, b.out.cu_deviceptr() as *mut i64)? };
            Ok(())
        },
    },
    Case {
        name: "convert",
        out: (CVT_N * CVT_STRIDE) as usize,
        ours: |m, s, b| {
            let f4 = b.cvt.cu_deviceptr();
            let b4 = f4 + u64::from(CVT_N) * 16;
            let h2 = b4 + u64::from(CVT_N) * 4;
            let prep = m.prepare_convert(LaunchConfig1D::new(CVT_N.div_ceil(BLOCK), BLOCK, 0))?;
            // SAFETY: `cvt` holds `CVT_N` float4s, then `CVT_N` u32s twice; `out` `CVT_N` × 64 bytes.
            unsafe {
                m.convert(
                    s,
                    &prep,
                    f4 as *const [f32; 4],
                    b4 as *const u32,
                    h2 as *const u32,
                    b.out.cu_deviceptr() as *mut u32,
                    CVT_N,
                )?
            };
            Ok(())
        },
    },
];

/// The st cases' element bytes: every byte value, with no period in a tile's row.
fn tile_input() -> Vec<u8> {
    (0..64 * 256 * 4u32)
        .map(|i| (i.wrapping_mul(131) ^ (i >> 8) ^ 7) as u8)
        .collect()
}

/// The converters' inputs: `CVT_N` float4s (the e4m3 grid's edges, then a sweep across its
/// exponents), `CVT_N` e4m3 quadruples (every byte value in the low lane), `CVT_N` bf16 pairs.
fn cvt_input() -> Vec<u8> {
    let edges: [f32; 32] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        448.0,
        -448.0,
        449.0,
        464.0,
        479.0,
        480.0,
        1e9,
        -1e9,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        0.015625,
        0.001953125,
        0.0009765625,
        0.0029296875,
        0.00146484375,
        1e-40,
        -1e-40,
        1.0625,
        1.1875,
        240.0,
        256.0,
        -0.0009765625,
        0.0009765626,
        3.0e-3,
        -7.5,
        f32::MIN_POSITIVE,
    ];
    let mut state: u32 = 0x2545_F491;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut f = Vec::with_capacity(CVT_N as usize * 4);
    f.extend_from_slice(&edges);
    while f.len() < CVT_N as usize * 4 {
        let r = next();
        let exp = 112 + (r >> 24) % 30; // 2^-15 .. 2^14: below e4m3's subnormals to past its max
        f.push(f32::from_bits(
            (r & 0x8000_0000) | (exp << 23) | (r & 0x007F_FFFF),
        ));
    }
    let mut out: Vec<u8> = f.iter().flat_map(|x| x.to_le_bytes()).collect();
    for i in 0..CVT_N {
        out.extend_from_slice(&[
            i as u8,
            (i * 7 + 1) as u8,
            (i * 13 + 3) as u8,
            (i * 29 + 5) as u8,
        ]);
    }
    let bf_edges: [u16; 8] = [
        0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x43E0, 0x43F0, 0x0001,
    ];
    for i in 0..CVT_N {
        let lo = if (i as usize) < bf_edges.len() {
            bf_edges[i as usize]
        } else {
            next() as u16
        };
        let hi = next() as u16 & 0xC7FF; // exponents around e4m3's range
        out.extend_from_slice(&(u32::from(lo) | (u32::from(hi) << 16)).to_le_bytes());
    }
    out
}

/// Runs every case through both builds; returns how many differ.
pub fn run(
    ctx: &std::sync::Arc<CudaContext>,
    stream: &CudaStream,
    tk: &libloading::Library,
) -> Result<u32, Box<dyn std::error::Error>> {
    let module = unsafe { kernels::load(ctx) }?;
    let (cases, name, run): (TkCases, TkName, TkRun) = unsafe {
        (
            *tk.get(b"tkfix_types_cases")?,
            *tk.get(b"tkfix_types_name")?,
            *tk.get(b"tkfix_types_run")?,
        )
    };
    let n = unsafe { cases() };
    assert_eq!(
        n as usize,
        CASES.len(),
        "types.cu has {n} cases, types.rs {}",
        CASES.len()
    );
    let input = tile_input();
    let cvt = cvt_input();
    let mut failed = 0;
    for (i, c) in CASES.iter().enumerate() {
        let theirs_name = unsafe { CStr::from_ptr(name(i as i32)) }.to_str()?;
        assert_eq!(
            theirs_name, c.name,
            "case {i}: types.cu names it {theirs_name}"
        );
        let ours = Bufs {
            input: DeviceBuffer::from_host(stream, &input)?,
            cvt: DeviceBuffer::from_host(stream, &cvt)?,
            out: DeviceBuffer::zeroed(stream, c.out)?,
        };
        let theirs: DeviceBuffer<u8> = DeviceBuffer::zeroed(stream, c.out)?;
        (c.ours)(&module, stream, &ours)?;
        let e = unsafe {
            run(
                i as i32,
                ours.input.cu_deviceptr() as *const c_void,
                theirs.cu_deviceptr() as *mut c_void,
                ours.cvt.cu_deviceptr() as *const c_void,
                CVT_N as i32,
                stream.cu_stream() as *mut c_void,
            )
        };
        assert_eq!(e, 0, "{}: TK's launch returned {e}", c.name);
        stream.synchronize()?;
        let (a, b) = (ours.out.to_host_vec(stream)?, theirs.to_host_vec(stream)?);
        let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
        if differ == 0 {
            println!("FIXTURE types/{} IDENTICAL ({} bytes)", c.name, a.len());
        } else {
            let at: Vec<usize> = (0..a.len()).filter(|&j| a[j] != b[j]).collect();
            println!("FIXTURE types/{} DIFFER {differ}/{} bytes", c.name, a.len());
            let show: Vec<String> = at
                .iter()
                .take(16)
                .map(|&j| format!("{j}:{:02x}/{:02x}", a[j], b[j]))
                .collect();
            println!(
                "  first differing bytes (offset:ours/TK): {}",
                show.join(" ")
            );
            let row = at[0] / 64 * 64;
            let hex = |v: &[u8]| v.iter().map(|x| format!("{x:02x}")).collect::<String>();
            let end = (row + 64).min(a.len());
            println!("  row at {row}, ours: {}", hex(&a[row..end]));
            println!("  row at {row}, TK:   {}", hex(&b[row..end]));
            failed += 1;
        }
    }
    Ok(failed)
}
