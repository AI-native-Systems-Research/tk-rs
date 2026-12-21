//! #30's live kernel: `kv_append_fp8` (`kernels/kv_append_fp8.cu`), whose primitives are #29's TMA
//! and this issue's converting shared-vector copy, statement for statement over the tiles crate,
//! against the tier's own build of it (`--tier`) on the same buffers. Every cache starts as a
//! sentinel, so a write the kernel must skip (a padding row's slot, a block past `num_blocks`)
//! differs too.
//!
//! TK's buffers are static `__shared__` arrays sized by `HEAD_DIM`; a Rust `static` cannot depend
//! on a generic, so the port takes the same four arrays from dynamic shared memory, in TK's
//! order, at their own 128-byte alignment. The semaphores stay static.

use std::ffi::c_void;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::shared::{DynamicSharedArray, SharedArray, cvta_generic_to_shared_u32};
use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread, warp};

use scratchy_target_cuda_tiles::dtype::{Bf16, Dtype, Fp8e4m3};
use scratchy_target_cuda_tiles::gl::Gl;
use scratchy_target_cuda_tiles::st::Shared;
use scratchy_target_cuda_tiles::sv::{SvBf, SvFp8e4m3};
use scratchy_target_cuda_tiles::sync::WARP;
use scratchy_target_cuda_tiles::tma::TensorMap;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// `step::CUDA_KV_BLOCK_SIZE`: token slots per cache block.
const BLOCK_SIZE: u32 = 64;
/// `step::NO_SLOT`: a padding row's slot.
const NO_SLOT: u32 = u32::MAX;
/// `MAX_SLOT_BLOCKS`: the most blocks a u32 slot addresses.
const MAX_SLOT_BLOCKS: u32 = NO_SLOT / BLOCK_SIZE + 1;
/// Warps per CTA, one `(row, head)` pair each.
const WARPS: u32 = 4;
/// `step::KV_APPEND_BF16_HEAD_DIMS`.
const HEAD_DIMS: [u32; 2] = [256, 512];

/// A cache: `[num_blocks, kv_heads, BLOCK_SIZE, head_dim]` e4m3, its rows a vector's box.
type CacheGl = Gl<Fp8e4m3, -1, -1, 64, -1>;

/// The dynamic shared memory of the `HEAD_DIM` instantiation: TK's `k_buf`, `v_buf`, `k_q`,
/// `v_q`, `WARPS` vectors each.
struct KvSmem<const HEAD_DIM: u32>;
impl<const HEAD_DIM: u32> KvSmem<HEAD_DIM> {
    const BYTES: u32 = 2 * <[SvBf<HEAD_DIM>; WARPS as usize] as Shared>::BYTES
        + 2 * <[SvFp8e4m3<HEAD_DIM>; WARPS as usize] as Shared>::BYTES;
}

// `#[launch_bounds]` and `#[launch_contract]` take literals: the constants above must agree.
const _: () = assert!(WARPS * WARP == 128, "the block is WARPS warps");
const _: () = assert!(BLOCK_SIZE == 64, "CacheGl's rows are BLOCK_SIZE");
const _: () = assert!(
    KvSmem::<{ HEAD_DIMS[0] }>::BYTES == 6144 && KvSmem::<{ HEAD_DIMS[1] }>::BYTES == 12288,
    "dynamic_shared_range is the head dims' KvSmem"
);

#[cuda_module]
pub mod kernels {
    use super::*;
    use scratchy_target_cuda_tiles::alloc::SharedAllocator;
    use scratchy_target_cuda_tiles::gl::Coord;
    use scratchy_target_cuda_tiles::{sv, sync, tma};

    /// Element `w` of an array of `WARPS`, by constant indices only.
    #[inline(always)]
    fn pick<S: Shared>(a: [S; WARPS as usize], w: u32) -> S {
        match w {
            0 => a[0],
            1 => a[1],
            2 => a[2],
            _ => a[3],
        }
    }

    /// `kv_append_fp8_ker<HEAD_DIM>`.
    #[kernel]
    #[launch_bounds(128, 1)]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared_range = (6144, 12288), dynamic_shared_alignment = 128, min_compute_capability = (9, 0))]
    pub unsafe fn kv_append_fp8<const HEAD_DIM: u32>(
        k: Gl<Bf16, 1, 1, -1, -1>,
        v: Gl<Bf16, 1, 1, -1, -1>,
        slot_mapping: Gl<i32, 1, 1, 1, -1>,
        #[grid_constant] k_cache: &TensorMap<SvFp8e4m3<HEAD_DIM>, -1>,
        #[grid_constant] v_cache: &TensorMap<SvFp8e4m3<HEAD_DIM>, -1>,
        pairs: i32,
        kv_heads: i32,
        num_blocks: u32,
    ) {
        const {
            assert!(
                HEAD_DIM == HEAD_DIMS[0] || HEAD_DIM == HEAD_DIMS[1],
                "the head dims the kernel is instantiated for"
            )
        };
        static mut ARRIVED: SharedArray<u64, { WARPS as usize }, 8> = SharedArray::UNINIT;
        let smem = DynamicSharedArray::<u8, 128>::get_raw();
        let mut al = SharedAllocator::<128>::new(unsafe { cvta_generic_to_shared_u32(smem) });
        let k_buf: [SvBf<HEAD_DIM>; WARPS as usize] = al.allocate();
        let v_buf: [SvBf<HEAD_DIM>; WARPS as usize] = al.allocate();
        let k_q: [SvFp8e4m3<HEAD_DIM>; WARPS as usize] = al.allocate();
        let v_q: [SvFp8e4m3<HEAD_DIM>; WARPS as usize] = al.allocate();
        let bars = unsafe { cvta_generic_to_shared_u32(&raw const ARRIVED as *const u8) };

        let w = thread::threadIdx_x() / WARP;
        let pair = (thread::blockIdx_x() * WARPS + w) as i32;
        if pair >= pairs {
            return;
        }
        let (t, h) = (pair / kv_heads, pair % kv_heads);
        let slot = unsafe { *slot_mapping.ptr(Coord::new(0, 0, 0, t)) } as u32;
        if slot == NO_SLOT {
            return;
        }
        let (block, off) = (slot / BLOCK_SIZE, slot % BLOCK_SIZE);
        if block >= num_blocks {
            return;
        }
        let arrived = bars + 8 * w;
        let (k_buf, v_buf, k_q, v_q) = (pick(k_buf, w), pick(v_buf, w), pick(k_q, w), pick(v_q, w));
        unsafe {
            if thread::threadIdx_x() % WARP == 0 {
                sync::init_semaphore::<0, 1>(arrived);
            }
            warp::sync_mask(0xffff_ffff);
            let bytes = SvBf::<HEAD_DIM>::LENGTH * Bf16::BYTES;
            let col = h * HEAD_DIM as i32;
            tma::warp::expect_bytes(arrived, 2 * bytes);
            tma::warp::load_async_bytes(
                k_buf.idx(0),
                k.ptr(Coord::new(0, 0, t, col)),
                bytes,
                arrived,
            );
            tma::warp::load_async_bytes(
                v_buf.idx(0),
                v.ptr(Coord::new(0, 0, t, col)),
                bytes,
                arrived,
            );
            sync::wait(arrived, 0);
            // Each element to e4m3, satfinite; then every lane's writes before lane 0's stores.
            sv::warp::copy(k_q, k_buf);
            sv::warp::copy(v_q, v_buf);
            warp::sync_mask(0xffff_ffff);
            let at = Coord::new(block as i32, h, off as i32, 0);
            tma::warp::store_async(k_cache, k_q, at);
            tma::warp::store_async(v_cache, v_q, at);
            tma::warp::store_async_wait::<0>();
        }
    }
}

type TkKv = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
) -> i32;

/// The device buffers one case's launch reads and writes.
struct KvBufs {
    k: u64,
    v: u64,
    slots: u64,
    k_cache: u64,
    v_cache: u64,
}

/// `launch_kv_append<HEAD_DIM>`'s launch of the port.
fn kv_ours<const HEAD_DIM: u32>(
    m: &kernels::LoadedModule,
    s: &CudaStream,
    b: &KvBufs,
    rows: u32,
    kv_heads: u32,
    num_blocks: u32,
) -> Res<()> {
    let cols = kv_heads * HEAD_DIM;
    let blocks = num_blocks.min(MAX_SLOT_BLOCKS);
    let kg = Gl::<Bf16, 1, 1, -1, -1>::new(b.k as *mut Bf16, 1, 1, rows, cols);
    let vg = Gl::<Bf16, 1, 1, -1, -1>::new(b.v as *mut Bf16, 1, 1, rows, cols);
    let sg = Gl::<i32, 1, 1, 1, -1>::new(b.slots as *mut i32, 1, 1, 1, rows);
    let map = |p: u64| {
        TensorMap::<SvFp8e4m3<HEAD_DIM>, -1>::new(CacheGl::new(
            p as *mut Fp8e4m3,
            blocks,
            kv_heads,
            BLOCK_SIZE,
            HEAD_DIM,
        ))
        .map_err(|e| format!("cuTensorMapEncodeTiled: {e}"))
    };
    let (kc, vc) = (map(b.k_cache)?, map(b.v_cache)?);
    let pairs = rows * kv_heads;
    let cfg = LaunchConfig1D::new(
        pairs.div_ceil(WARPS),
        WARPS * WARP,
        KvSmem::<HEAD_DIM>::BYTES,
    );
    let prep = m.prepare_kv_append_fp8::<HEAD_DIM>(cfg)?;
    // SAFETY: every buffer is live and sized for the launch's shape.
    unsafe {
        m.kv_append_fp8::<HEAD_DIM>(
            s,
            &prep,
            kg,
            vg,
            sg,
            kc,
            vc,
            pairs as i32,
            kv_heads as i32,
            num_blocks,
        )?
    };
    Ok(())
}

/// A deterministic bf16 fill of `n` elements: every byte value (NaN and infinities included).
fn fill(n: usize, salt: u32) -> Vec<u8> {
    (0..n as u32 * 2)
        .map(|i| (i.wrapping_mul(2_654_435_761u32.wrapping_add(salt)) >> 13) as u8)
        .collect()
}

/// Prints a case's verdict; returns whether ours and TK's are identical.
fn verdict(name: &str, a: &[u8], b: &[u8]) -> bool {
    let differ = a.iter().zip(b).filter(|(x, y)| x != y).count();
    if differ == 0 {
        println!("FIXTURE live/{name} IDENTICAL ({} bytes)", a.len());
        return true;
    }
    let first = (0..a.len()).find(|&j| a[j] != b[j]).unwrap_or(0);
    println!(
        "FIXTURE live/{name} DIFFER {differ}/{} bytes, first at {first}",
        a.len()
    );
    false
}

/// Runs every case through both builds; returns how many differ.
pub fn run(
    ctx: &std::sync::Arc<CudaContext>,
    stream: &CudaStream,
    tier: &libloading::Library,
) -> Res<u32> {
    let module = unsafe { kernels::load(ctx) }?;
    let tk: TkKv = unsafe { *tier.get(b"scratchy_cuda_kv_append_fp8")? };
    let mut failed = 0;
    // (rows, kv_heads, head_dim, num_blocks, slot of row t): a partial last CTA, padding rows,
    // a slot past `num_blocks`, both head dims; slots distinct, so no two rows race.
    let cases: [(u32, u32, u32, u32, fn(u32) -> u32); 4] = [
        (5, 2, 256, 3, |t| [0, 70, NO_SLOT, 200, 130][t as usize]),
        (3, 1, 512, 2, |t| [127, NO_SLOT, 64][t as usize]),
        (16, 4, 256, 4, |t| match t {
            5 => NO_SLOT,
            9 => 300,
            _ => (t * 37) % 256,
        }),
        (
            7,
            2,
            512,
            2,
            |t| if t == 3 { NO_SLOT } else { (t * 17) % 128 },
        ),
    ];
    for (rows, kv_heads, head_dim, num_blocks, slot) in cases {
        let n = (rows * kv_heads * head_dim) as usize;
        let cache = (num_blocks * kv_heads * BLOCK_SIZE * head_dim) as usize;
        let slots: Vec<u8> = (0..rows).flat_map(|t| slot(t).to_le_bytes()).collect();
        let k = DeviceBuffer::from_host(stream, &fill(n, rows ^ head_dim))?;
        let v = DeviceBuffer::from_host(stream, &fill(n, kv_heads + head_dim))?;
        let sl = DeviceBuffer::from_host(stream, &slots)?;
        let caches = [0; 4].map(|_| DeviceBuffer::from_host(stream, &vec![0xA5u8; cache]));
        let [kca, vca, kcb, vcb] = caches;
        let (kca, vca, kcb, vcb) = (kca?, vca?, kcb?, vcb?);
        let ours = KvBufs {
            k: k.cu_deviceptr(),
            v: v.cu_deviceptr(),
            slots: sl.cu_deviceptr(),
            k_cache: kca.cu_deviceptr(),
            v_cache: vca.cu_deviceptr(),
        };
        if head_dim == HEAD_DIMS[1] {
            kv_ours::<{ HEAD_DIMS[1] }>(&module, stream, &ours, rows, kv_heads, num_blocks)?;
        } else {
            kv_ours::<{ HEAD_DIMS[0] }>(&module, stream, &ours, rows, kv_heads, num_blocks)?;
        }
        let e = unsafe {
            tk(
                k.cu_deviceptr() as *const c_void,
                v.cu_deviceptr() as *const c_void,
                sl.cu_deviceptr() as *const c_void,
                kcb.cu_deviceptr() as *mut c_void,
                vcb.cu_deviceptr() as *mut c_void,
                rows,
                kv_heads,
                head_dim,
                BLOCK_SIZE,
                num_blocks,
                stream.cu_stream() as *mut c_void,
            )
        };
        assert_eq!(e, 0, "TK's kv_append_fp8 returned {e}");
        stream.synchronize()?;
        let mut a = kca.to_host_vec(stream)?;
        a.extend(vca.to_host_vec(stream)?);
        let mut b = kcb.to_host_vec(stream)?;
        b.extend(vcb.to_host_vec(stream)?);
        let name = format!("kv_append_fp8_{rows}x{kv_heads}_d{head_dim}_b{num_blocks}");
        if !verdict(&name, &a, &b) {
            failed += 1;
        }
    }
    Ok(failed)
}
