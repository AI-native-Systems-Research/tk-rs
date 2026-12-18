//! #29's fixture: TMA (`tma`) against `tk/tma.cu`, which runs the same cases through
//! ThunderKittens. A tile or vector case loads one box through its map, writes the loaded bytes to
//! the output's head, and stores the box back through a map of the output past `HEAD`; a bytes
//! case does the same with the descriptor-free copies. The harness compares the two outputs byte
//! for byte, and each case's encoded map against `create_tensor_map`'s. The case list (order and
//! names) is `tma.cu`'s `NAMES`.

use std::ffi::{CStr, c_char, c_void};

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::shared::{DynamicSharedArray, SharedArray, cvta_generic_to_shared_u32};
use cuda_device::{cuda_module, kernel, launch_contract, thread};

use scratchy_target_cuda_tiles::dtype::{Bf16, Dtype, Fp8e4m3};
use scratchy_target_cuda_tiles::gl::Gl;
use scratchy_target_cuda_tiles::st::St;
use scratchy_target_cuda_tiles::sv::Sv;
use scratchy_target_cuda_tiles::tma::{TensorMap, TmaBox};

/// Dynamic shared memory per case (`tma.cu`'s `SMEM`).
const SMEM: u32 = 64 * 1024;
/// Threads per block.
const BLOCK: u32 = 128;
/// The output's head, where a case writes the bytes its load wrote (`tma.cu`'s `HEAD`).
const HEAD: u32 = 64 * 1024;
/// The view every map covers: `[B, D, R, C]` (`tma.cu`'s), `R` past a tile's rows.
const VIEW: [u32; 4] = [2, 3, 80, 512];
/// The bytes cases' copy: its length, source offset and destination offset past `HEAD`.
const BYTES_N: u32 = 4096;
const BYTES_SRC: u32 = 3 * 1024;
const BYTES_DST: u32 = 8 * 1024;

// `#[launch_contract]` takes literals: the constants above must agree with them.
const _: () = assert!(SMEM == 65536, "launch_contract's dynamic_shared is SMEM");
const _: () = assert!(BLOCK == 128, "launch_contract's block is BLOCK");
const _: () = assert!(BYTES_N == 4096, "bytes_rt's buffer is an SvBf<2048>");

/// The view's elements.
const fn view_elements() -> u32 {
    VIEW[0] * VIEW[1] * VIEW[2] * VIEW[3]
}

#[cuda_module]
pub mod kernels {
    use super::*;
    use scratchy_target_cuda_tiles::alloc::TmaSwizzleAllocator;
    use scratchy_target_cuda_tiles::gl::Coord;
    use scratchy_target_cuda_tiles::st::{StBf, StFl, StFp8e4m3};
    use scratchy_target_cuda_tiles::sv::{SvBf, SvFl, SvFp8e4m3};
    use scratchy_target_cuda_tiles::sync::{self, WARP};
    use scratchy_target_cuda_tiles::tma;

    /// The dynamic window and its shared offset.
    #[inline(always)]
    unsafe fn window() -> (*mut u8, u32) {
        let smem = DynamicSharedArray::<u8, 16>::get_raw();
        (smem, unsafe { cvta_generic_to_shared_u32(smem) })
    }

    /// `n` bytes from shared offset `at` of the window starting at `start` to `out`.
    #[inline(always)]
    unsafe fn copy_out(smem: *mut u8, start: u32, at: u32, n: u32, out: *mut u8) {
        for i in 0..n {
            unsafe { *out.add(i as usize) = *smem.add((at - start + i) as usize) };
        }
    }

    /// `tma.cu`'s `tile_rt<ST, AXIS, W>`.
    #[inline(always)]
    unsafe fn tile_rt<
        T: Dtype,
        const R: u32,
        const C: u32,
        const SW: bool,
        const SB: u32,
        const AXIS: i32,
        const W: bool,
    >(
        src: &TensorMap<St<T, R, C, SW, SB>, AXIS>,
        dst: &TensorMap<St<T, R, C, SW, SB>, AXIS>,
        out: *mut u8,
        idx: [i32; 4],
    ) {
        static mut BAR: SharedArray<u64, 1, 8> = SharedArray::UNINIT;
        let (smem, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        let t: St<T, R, C, SW, SB> = al.allocate();
        let bar = unsafe { cvta_generic_to_shared_u32(&raw const BAR as *const u8) };
        let at = Coord::<St<T, R, C, SW, SB>>::new(idx[0], idx[1], idx[2], idx[3]);
        let tid = thread::threadIdx_x();
        unsafe {
            if tid == 0 {
                sync::init_semaphore::<0, 1>(bar);
            }
            thread::sync_threads();
            if W {
                if tid < WARP {
                    tma::warp::expect::<St<T, R, C, SW, SB>>(bar);
                    tma::warp::load_async(t, src, at, bar);
                }
            } else if tid == 0 {
                tma::expect::<St<T, R, C, SW, SB>>(bar);
                tma::load_async(t, src, at, bar);
            }
            sync::wait(bar, 0);
            if tid == 0 {
                copy_out(smem, start, t.base, St::<T, R, C, SW, SB>::TX_BYTES, out);
            }
            thread::sync_threads();
            if W {
                if tid < WARP {
                    tma::warp::store_async(dst, t, at);
                    tma::warp::store_async_read_wait::<0>();
                    tma::warp::store_async_wait::<0>();
                }
            } else if tid == 0 {
                tma::store_async(dst, t, at);
                tma::store_async_read_wait::<0>();
                tma::store_async_wait::<0>();
            }
        }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 65536, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn tile_rt_bf<
        const R: u32,
        const C: u32,
        const SW: bool,
        const SB: u32,
        const AXIS: i32,
        const W: bool,
    >(
        #[grid_constant] src: &TensorMap<StBf<R, C, SW, SB>, AXIS>,
        #[grid_constant] dst: &TensorMap<StBf<R, C, SW, SB>, AXIS>,
        out: *mut u8,
        idx: [i32; 4],
    ) {
        unsafe { tile_rt::<Bf16, R, C, SW, SB, AXIS, W>(src, dst, out, idx) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 65536, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn tile_rt_fp8<
        const R: u32,
        const C: u32,
        const SW: bool,
        const SB: u32,
        const AXIS: i32,
        const W: bool,
    >(
        #[grid_constant] src: &TensorMap<StFp8e4m3<R, C, SW, SB>, AXIS>,
        #[grid_constant] dst: &TensorMap<StFp8e4m3<R, C, SW, SB>, AXIS>,
        out: *mut u8,
        idx: [i32; 4],
    ) {
        unsafe { tile_rt::<Fp8e4m3, R, C, SW, SB, AXIS, W>(src, dst, out, idx) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 65536, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn tile_rt_fl<
        const R: u32,
        const C: u32,
        const SW: bool,
        const SB: u32,
        const AXIS: i32,
        const W: bool,
    >(
        #[grid_constant] src: &TensorMap<StFl<R, C, SW, SB>, AXIS>,
        #[grid_constant] dst: &TensorMap<StFl<R, C, SW, SB>, AXIS>,
        out: *mut u8,
        idx: [i32; 4],
    ) {
        unsafe { tile_rt::<f32, R, C, SW, SB, AXIS, W>(src, dst, out, idx) }
    }

    /// `tma.cu`'s `vec_rt<SV>`: by warp 0.
    #[inline(always)]
    unsafe fn vec_rt<T: Dtype, const L: u32>(
        src: &TensorMap<Sv<T, L>, -1>,
        dst: &TensorMap<Sv<T, L>, -1>,
        out: *mut u8,
        idx: [i32; 4],
    ) {
        static mut BAR: SharedArray<u64, 1, 8> = SharedArray::UNINIT;
        let (smem, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        let v: Sv<T, L> = al.allocate();
        let bar = unsafe { cvta_generic_to_shared_u32(&raw const BAR as *const u8) };
        let at = Coord::<Sv<T, L>>::new(idx[0], idx[1], idx[2], idx[3]);
        let tid = thread::threadIdx_x();
        unsafe {
            if tid == 0 {
                sync::init_semaphore::<0, 1>(bar);
            }
            thread::sync_threads();
            if tid < WARP {
                tma::warp::expect::<Sv<T, L>>(bar);
                tma::warp::load_async(v, src, at, bar);
            }
            sync::wait(bar, 0);
            if tid == 0 {
                copy_out(smem, start, v.base, Sv::<T, L>::TX_BYTES, out);
            }
            thread::sync_threads();
            if tid < WARP {
                tma::warp::store_async(dst, v, at);
                tma::warp::store_async_read_wait::<0>();
                tma::warp::store_async_wait::<0>();
            }
        }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 65536, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn vec_rt_bf<const L: u32>(
        #[grid_constant] src: &TensorMap<SvBf<L>, -1>,
        #[grid_constant] dst: &TensorMap<SvBf<L>, -1>,
        out: *mut u8,
        idx: [i32; 4],
    ) {
        unsafe { vec_rt::<Bf16, L>(src, dst, out, idx) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 65536, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn vec_rt_fp8<const L: u32>(
        #[grid_constant] src: &TensorMap<SvFp8e4m3<L>, -1>,
        #[grid_constant] dst: &TensorMap<SvFp8e4m3<L>, -1>,
        out: *mut u8,
        idx: [i32; 4],
    ) {
        unsafe { vec_rt::<Fp8e4m3, L>(src, dst, out, idx) }
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 65536, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn vec_rt_fl<const L: u32>(
        #[grid_constant] src: &TensorMap<SvFl<L>, -1>,
        #[grid_constant] dst: &TensorMap<SvFl<L>, -1>,
        out: *mut u8,
        idx: [i32; 4],
    ) {
        unsafe { vec_rt::<f32, L>(src, dst, out, idx) }
    }

    /// `tma.cu`'s `bytes_rt<W>`.
    #[kernel]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 65536, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn bytes_rt<const W: bool>(src: *const u8, out: *mut u8) {
        static mut BAR: SharedArray<u64, 1, 8> = SharedArray::UNINIT;
        let (smem, start) = unsafe { window() };
        let mut al = TmaSwizzleAllocator::new(start);
        let v: SvBf<2048> = al.allocate();
        let bar = unsafe { cvta_generic_to_shared_u32(&raw const BAR as *const u8) };
        let tid = thread::threadIdx_x();
        unsafe {
            let s = src.add(BYTES_SRC as usize);
            let d = out.add((HEAD + BYTES_DST) as usize);
            if tid == 0 {
                sync::init_semaphore::<0, 1>(bar);
            }
            thread::sync_threads();
            if W {
                if tid < WARP {
                    tma::warp::expect_bytes(bar, BYTES_N);
                    tma::warp::load_async_bytes(v.base, s, BYTES_N, bar);
                }
            } else if tid == 0 {
                tma::expect_bytes(bar, BYTES_N);
                tma::load_async_bytes(v.base, s, BYTES_N, bar);
            }
            sync::wait(bar, 0);
            if tid == 0 {
                copy_out(smem, start, v.base, BYTES_N, out);
            }
            thread::sync_threads();
            if W {
                if tid < WARP {
                    tma::warp::store_async_bytes(d, v.base, BYTES_N);
                    tma::warp::store_async_wait::<0>();
                }
            } else if tid == 0 {
                tma::store_async_bytes(d, v.base, BYTES_N);
                tma::store_async_wait::<0>();
            }
        }
    }
}

type TkCases = unsafe extern "C" fn() -> i32;
type TkName = unsafe extern "C" fn(i32) -> *const c_char;
type TkRun = unsafe extern "C" fn(i32, *const c_void, *mut c_void, *mut c_void) -> i32;
type TkMap = unsafe extern "C" fn(i32, *const c_void, *mut u8) -> i32;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// One case: its name, the port's launch, and its map's bytes over a view (none for a bytes case).
struct Case {
    name: &'static str,
    ours: fn(&kernels::LoadedModule, &CudaStream, &Bufs) -> Res<()>,
    map: Option<fn(u64) -> Res<[u8; 128]>>,
}

/// The device buffers a case reads and writes.
struct Bufs {
    input: DeviceBuffer<u8>,
    out: DeviceBuffer<u8>,
}

/// The view `[B, D, R, C]` of `ptr` as `T`.
fn view<T: Dtype>(ptr: u64) -> Gl<T, -1, -1, -1, -1> {
    Gl::new(ptr as *mut T, VIEW[0], VIEW[1], VIEW[2], VIEW[3])
}

/// `S`'s map along `AXIS` over the view of `ptr`.
fn map_of<S: TmaBox, const AXIS: i32>(ptr: u64) -> Res<TensorMap<S, AXIS>> {
    TensorMap::<S, AXIS>::new(view::<S::T>(ptr))
        .map_err(|e| format!("cuTensorMapEncodeTiled: {e}").into())
}

const ONE: LaunchConfig1D = LaunchConfig1D::new(1, BLOCK, SMEM);

macro_rules! tile_case {
    ($name:literal, $k:ident, $prep:ident, $t:ty, $r:literal, $c:literal, $sw:literal, $sb:literal, $axis:literal, $w:literal, $idx:expr) => {
        Case {
            name: $name,
            ours: |m, s, b| {
                type S = St<$t, $r, $c, $sw, $sb>;
                let src = map_of::<S, $axis>(b.input.cu_deviceptr())?;
                let dst = map_of::<S, $axis>(b.out.cu_deviceptr() + u64::from(HEAD))?;
                let prep = m.$prep::<$r, $c, $sw, $sb, $axis, $w>(ONE)?;
                // SAFETY: both maps cover live buffers sized for the view; `out`'s head holds the tile.
                unsafe {
                    m.$k::<$r, $c, $sw, $sb, $axis, $w>(s, &prep, src, dst, b.out.cu_deviceptr() as *mut u8, $idx)?
                };
                Ok(())
            },
            map: Some(|p| Ok(map_of::<St<$t, $r, $c, $sw, $sb>, $axis>(p)?.bytes())),
        }
    };
}

macro_rules! vec_case {
    ($name:literal, $k:ident, $prep:ident, $t:ty, $l:literal, $idx:expr) => {
        Case {
            name: $name,
            ours: |m, s, b| {
                type S = Sv<$t, $l>;
                let src = map_of::<S, -1>(b.input.cu_deviceptr())?;
                let dst = map_of::<S, -1>(b.out.cu_deviceptr() + u64::from(HEAD))?;
                let prep = m.$prep::<$l>(ONE)?;
                // SAFETY: both maps cover live buffers sized for the view; `out`'s head holds the vector.
                unsafe { m.$k::<$l>(s, &prep, src, dst, b.out.cu_deviceptr() as *mut u8, $idx)? };
                Ok(())
            },
            map: Some(|p| Ok(map_of::<Sv<$t, $l>, -1>(p)?.bytes())),
        }
    };
}

macro_rules! bytes_case {
    ($name:literal, $w:literal) => {
        Case {
            name: $name,
            ours: |m, s, b| {
                let prep = m.prepare_bytes_rt::<$w>(ONE)?;
                // SAFETY: `input` and `out` hold the copy's source and destination ranges.
                unsafe {
                    m.bytes_rt::<$w>(
                        s,
                        &prep,
                        b.input.cu_deviceptr() as *const u8,
                        b.out.cu_deviceptr() as *mut u8,
                    )?
                };
                Ok(())
            },
            map: None,
        }
    };
}

/// `tma.cu`'s `NAMES`, in order, with its `IDX`.
const CASES: &[Case] = &[
    tile_case!(
        "ld_bf_64x64_ax2",
        tile_rt_bf,
        prepare_tile_rt_bf,
        Bf16,
        64,
        64,
        true,
        0,
        2,
        false,
        [1, 2, 1, 3]
    ),
    tile_case!(
        "ld_bf_64x64_ax1",
        tile_rt_bf,
        prepare_tile_rt_bf,
        Bf16,
        64,
        64,
        true,
        0,
        1,
        false,
        [1, 0, 5, 2]
    ),
    tile_case!(
        "ld_bf_64x64_ax0",
        tile_rt_bf,
        prepare_tile_rt_bf,
        Bf16,
        64,
        64,
        true,
        0,
        0,
        false,
        [0, 2, 7, 1]
    ),
    tile_case!(
        "ld_bf_64x64_sb64",
        tile_rt_bf,
        prepare_tile_rt_bf,
        Bf16,
        64,
        64,
        true,
        64,
        2,
        false,
        [0, 1, 0, 5]
    ),
    tile_case!(
        "ld_bf_16x16",
        tile_rt_bf,
        prepare_tile_rt_bf,
        Bf16,
        16,
        16,
        true,
        0,
        2,
        false,
        [1, 1, 4, 31]
    ),
    tile_case!(
        "ld_bf_16x256_plain",
        tile_rt_bf,
        prepare_tile_rt_bf,
        Bf16,
        16,
        256,
        false,
        0,
        2,
        false,
        [1, 2, 3, 1]
    ),
    tile_case!(
        "ld_fp8_64x256",
        tile_rt_fp8,
        prepare_tile_rt_fp8,
        Fp8e4m3,
        64,
        256,
        true,
        0,
        2,
        false,
        [1, 1, 1, 1]
    ),
    tile_case!(
        "ld_fp8_32x256",
        tile_rt_fp8,
        prepare_tile_rt_fp8,
        Fp8e4m3,
        32,
        256,
        true,
        0,
        2,
        false,
        [0, 2, 2, 0]
    ),
    tile_case!(
        "ld_fl_16x64",
        tile_rt_fl,
        prepare_tile_rt_fl,
        f32,
        16,
        64,
        true,
        0,
        2,
        false,
        [1, 0, 2, 7]
    ),
    tile_case!(
        "wld_bf_64x64_ax2",
        tile_rt_bf,
        prepare_tile_rt_bf,
        Bf16,
        64,
        64,
        true,
        0,
        2,
        true,
        [0, 1, 0, 2]
    ),
    tile_case!(
        "wld_fp8_16x256_plain",
        tile_rt_fp8,
        prepare_tile_rt_fp8,
        Fp8e4m3,
        16,
        256,
        false,
        0,
        2,
        true,
        [1, 2, 4, 1]
    ),
    vec_case!(
        "wv_bf_256",
        vec_rt_bf,
        prepare_vec_rt_bf,
        Bf16,
        256,
        [1, 2, 79, 1]
    ),
    vec_case!(
        "wv_bf_512",
        vec_rt_bf,
        prepare_vec_rt_bf,
        Bf16,
        512,
        [0, 1, 3, 0]
    ),
    vec_case!(
        "wv_fl_64",
        vec_rt_fl,
        prepare_vec_rt_fl,
        f32,
        64,
        [1, 0, 10, 3]
    ),
    vec_case!(
        "wv_fp8_48",
        vec_rt_fp8,
        prepare_vec_rt_fp8,
        Fp8e4m3,
        48,
        [0, 2, 5, 4]
    ),
    bytes_case!("bytes", false),
    bytes_case!("wbytes", true),
];

/// The view's bytes as f32 (the widest dtype): every byte value, no period along a row.
fn input() -> Vec<u8> {
    (0..view_elements() * 4)
        .map(|i| (i.wrapping_mul(131) ^ (i >> 9) ^ 0x5A) as u8)
        .collect()
}

/// The output: the head, then the view as f32.
const OUT: usize = (HEAD + view_elements() * 4) as usize;

/// Prints a case's verdict over two byte strings; returns whether they are identical.
fn verdict(name: &str, a: &[u8], b: &[u8]) -> bool {
    let differ = a.iter().zip(b).filter(|(x, y)| x != y).count();
    if differ == 0 {
        println!("FIXTURE tma/{name} IDENTICAL ({} bytes)", a.len());
        return true;
    }
    println!("FIXTURE tma/{name} DIFFER {differ}/{} bytes", a.len());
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
    let (cases, name, run, map): (TkCases, TkName, TkRun, TkMap) = unsafe {
        (
            *tk.get(b"tkfix_tma_cases")?,
            *tk.get(b"tkfix_tma_name")?,
            *tk.get(b"tkfix_tma_run")?,
            *tk.get(b"tkfix_tma_map")?,
        )
    };
    let n = unsafe { cases() };
    assert_eq!(
        n as usize,
        CASES.len(),
        "tma.cu has {n} cases, tma.rs {}",
        CASES.len()
    );
    let input = input();
    let mut failed = 0;
    for (i, c) in CASES.iter().enumerate() {
        let theirs_name = unsafe { CStr::from_ptr(name(i as i32)) }.to_str()?;
        assert_eq!(
            theirs_name, c.name,
            "case {i}: tma.cu names it {theirs_name}"
        );
        let ours = Bufs {
            input: DeviceBuffer::from_host(stream, &input)?,
            out: DeviceBuffer::zeroed(stream, OUT)?,
        };
        let theirs: DeviceBuffer<u8> = DeviceBuffer::zeroed(stream, OUT)?;
        if let Some(f) = c.map {
            let mut tk_map = [0u8; 128];
            let e = unsafe {
                map(
                    i as i32,
                    ours.input.cu_deviceptr() as *const c_void,
                    tk_map.as_mut_ptr(),
                )
            };
            assert_eq!(e, 0, "{}: TK has no map", c.name);
            if !verdict(
                &format!("{}.map", c.name),
                &f(ours.input.cu_deviceptr())?,
                &tk_map,
            ) {
                failed += 1;
            }
        }
        (c.ours)(&module, stream, &ours)?;
        let e = unsafe {
            run(
                i as i32,
                ours.input.cu_deviceptr() as *const c_void,
                theirs.cu_deviceptr() as *mut c_void,
                stream.cu_stream() as *mut c_void,
            )
        };
        assert_eq!(e, 0, "{}: TK's launch returned {e}", c.name);
        stream.synchronize()?;
        let (a, b) = (ours.out.to_host_vec(stream)?, theirs.to_host_vec(stream)?);
        if !verdict(c.name, &a, &b) {
            failed += 1;
        }
    }
    Ok(failed)
}
