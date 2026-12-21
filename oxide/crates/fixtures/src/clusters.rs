//! #38's fixture: clusters (`cluster::cluster_ctarank`, `cluster::sync`, `#[cluster_launch]`)
//! against `tk/clusters.cu`, which runs the same cases through ThunderKittens in `gdn_decode.cu`'s
//! shape: a `[N, NK]` grid of `THREADS`-thread CTAs, a key head's `N` CTAs one cluster. Each thread
//! writes its rank, reads its key head's ring and publishes the word, passes the cluster's barrier,
//! then writes its rank successor's published word and what it read, and rank 0 rewrites the ring.
//! The harness compares the buffers word for word. The case list (order and names) is
//! `clusters.cu`'s `NAMES`.
//!
//! `#[cluster_launch]` takes literals, so each cluster size is its own kernel over the one body
//! `cluster_case::<N>`, each spelling `N` in both places.

use std::ffi::{CStr, c_char, c_void};

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig2D};
use cuda_device::{cluster_launch, cuda_module, kernel, launch_bounds, launch_contract, thread};

use scratchy_target_cuda_tiles::cluster;
use scratchy_target_cuda_tiles::sync::WARP;

/// Threads per CTA: `gdn_decode.cu`'s `NUM_THREADS`, 8 warps.
const THREADS: u32 = 8 * WARP;
/// Key heads: the grid's y.
const NK: u32 = 2;
/// The widest cluster (`step::GDN_DECODE_MAX_HEADS`), and the most CTAs.
const MAXN: u32 = 8;
const MAXB: u32 = MAXN * NK;

/// `clusters.cu`'s word offsets: one region per output, each sized for the widest cluster.
const RANK: u32 = 0;
const PEER: u32 = MAXB * THREADS;
const SEEN: u32 = 2 * MAXB * THREADS;
const RING: u32 = 3 * MAXB * THREADS;
const PUB: u32 = RING + NK * THREADS;
const WORDS: u32 = PUB + MAXB * THREADS;

// `#[launch_bounds]` and `#[launch_contract]` take literals: the constants above must agree.
const _: () = assert!(
    THREADS == 256,
    "launch_bounds' and launch_contract's block is THREADS"
);

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `clusters.cu`'s `cluster_ker<N>`.
    #[inline(always)]
    unsafe fn cluster_case<const N: u32>(out: *mut u32) {
        const { assert!(N >= 1 && N <= MAXN, "a cluster is at most MAXN CTAs") };
        let hg = cluster::cluster_ctarank();
        let kh = thread::blockIdx_y();
        let h = kh * N + hg;
        let t = thread::threadIdx_x();
        let at = |i: u32| out.wrapping_add(i as usize);
        unsafe {
            *at(RANK + (thread::blockIdx_y() * N + thread::blockIdx_x()) * THREADS + t) = hg;
            let v = *at(RING + kh * THREADS + t);
            *at(PUB + h * THREADS + t) = v ^ h;
            cluster::sync();
            *at(PEER + h * THREADS + t) = *at(PUB + (kh * N + (hg + 1) % N) * THREADS + t);
            *at(SEEN + h * THREADS + t) = v;
            if hg == 0 {
                *at(RING + kh * THREADS + t) = v.wrapping_add(1);
            }
        }
    }

    #[kernel]
    #[cluster_launch(1)]
    #[launch_bounds(256, 1)]
    #[launch_contract(domain = 2, block = (256, 1, 1), dynamic_shared = 0, min_compute_capability = (9, 0))]
    pub unsafe fn cluster_1(out: *mut u32) {
        unsafe { cluster_case::<1>(out) }
    }

    #[kernel]
    #[cluster_launch(2)]
    #[launch_bounds(256, 1)]
    #[launch_contract(domain = 2, block = (256, 1, 1), dynamic_shared = 0, min_compute_capability = (9, 0))]
    pub unsafe fn cluster_2(out: *mut u32) {
        unsafe { cluster_case::<2>(out) }
    }

    #[kernel]
    #[cluster_launch(3)]
    #[launch_bounds(256, 1)]
    #[launch_contract(domain = 2, block = (256, 1, 1), dynamic_shared = 0, min_compute_capability = (9, 0))]
    pub unsafe fn cluster_3(out: *mut u32) {
        unsafe { cluster_case::<3>(out) }
    }

    #[kernel]
    #[cluster_launch(8)]
    #[launch_bounds(256, 1)]
    #[launch_contract(domain = 2, block = (256, 1, 1), dynamic_shared = 0, min_compute_capability = (9, 0))]
    pub unsafe fn cluster_8(out: *mut u32) {
        unsafe { cluster_case::<8>(out) }
    }
}

type TkCases = unsafe extern "C" fn() -> i32;
type TkName = unsafe extern "C" fn(i32) -> *const c_char;
type TkRun = unsafe extern "C" fn(i32, *mut c_void, *mut c_void) -> i32;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// One case: its name, its cluster size and the port's launch over the buffer.
struct Case {
    name: &'static str,
    ours: fn(&kernels::LoadedModule, &CudaStream, u64) -> Res<()>,
}

macro_rules! case {
    ($name:literal, $k:ident, $prep:ident, $n:literal) => {
        Case {
            name: $name,
            ours: |m, s, o| {
                let prep = m.$prep(LaunchConfig2D::new(($n, NK), (THREADS, 1), 0))?;
                // SAFETY: `o` holds `WORDS` words.
                unsafe { m.$k(s, &prep, o as *mut u32)? };
                Ok(())
            },
        }
    };
}

/// `clusters.cu`'s `NAMES`, in order: the live cluster sizes' edges (one CTA, the smallest pair,
/// one not a power of two, the widest).
const CASES: &[Case] = &[
    case!("cluster_1", cluster_1, prepare_cluster_1, 1),
    case!("cluster_2", cluster_2, prepare_cluster_2, 2),
    case!("cluster_3", cluster_3, prepare_cluster_3, 3),
    case!("cluster_8", cluster_8, prepare_cluster_8, 8),
];

/// The buffer before a case: the ring hashed words (every bit pattern, `u32::MAX` among them so
/// rank 0's `+ 1` wraps), the rest a sentinel no case writes.
fn buffer() -> Vec<u8> {
    (0..WORDS)
        .flat_map(|i| {
            let w = if (RING..PUB).contains(&i) {
                if i == RING + 7 {
                    u32::MAX
                } else {
                    i.wrapping_mul(2_654_435_761).rotate_left(13) ^ i
                }
            } else {
                0xA5A5_A5A5
            };
            w.to_le_bytes()
        })
        .collect()
}

/// Prints a case's verdict over two byte strings; returns whether they are identical.
fn verdict(name: &str, a: &[u8], b: &[u8]) -> bool {
    let differ = a.iter().zip(b).filter(|(x, y)| x != y).count();
    if differ == 0 {
        println!("FIXTURE clusters/{name} IDENTICAL ({} bytes)", a.len());
        return true;
    }
    println!("FIXTURE clusters/{name} DIFFER {differ}/{} bytes", a.len());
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
            *tk.get(b"tkfix_clusters_cases")?,
            *tk.get(b"tkfix_clusters_name")?,
            *tk.get(b"tkfix_clusters_run")?,
        )
    };
    let n = unsafe { cases() };
    assert_eq!(
        n as usize,
        CASES.len(),
        "clusters.cu has {n} cases, clusters.rs {}",
        CASES.len()
    );
    let mut failed = 0;
    for (i, c) in CASES.iter().enumerate() {
        let theirs_name = unsafe { CStr::from_ptr(name(i as i32)) }.to_str()?;
        assert_eq!(
            theirs_name, c.name,
            "case {i}: clusters.cu names it {theirs_name}"
        );
        let ours = DeviceBuffer::from_host(stream, &buffer())?;
        let theirs = DeviceBuffer::from_host(stream, &buffer())?;
        (c.ours)(&module, stream, ours.cu_deviceptr())?;
        let e = unsafe {
            run(
                i as i32,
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
