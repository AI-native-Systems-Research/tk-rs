//! #65's litmus fixtures: the grid counter and the proxy fence (`grid_sync`), which vendored TK
//! lacks, so there is no TK reference: each case checks every value a consumer reads against the
//! value its producer wrote. Every kernel is a cooperative launch of one CTA per SM (`SMS`), its
//! dynamic shared memory past half an SM's so no two CTAs share one; the harness checks the CTAs'
//! `%smid`s are distinct and every counter's final value. Counters start `rounds / 2` below
//! `u32::MAX`, so every case's waits cross the wrap ([`Target::reached`]'s modular compare).
//!
//! - `mp`: message passing across SMs. Each round every CTA writes its slot's `WORDS` words with
//!   ordinary stores, `bar.sync`, then arrives on its `ready` counter; it waits on another SM's
//!   `ready` (the pairing rotates every round) and reads that slot, counting stale words, then
//!   arrives on that slot's `ack`, which the slot's producer waits on before its next write.
//! - `chain`: CTA `i` waits on counter `i - 1` (CTA 0 on the last, a round behind), checks the
//!   value CTA `i - 1` stored, stores the next and arrives on counter `i`: an ordered ring through
//!   every SM, `rounds` times.
//! - `proxy`: `mp` with the consumer's read a TMA bulk load (`tma::load_async_bytes`) after the
//!   wait and `fence_proxy_async_global`, checked in shared memory.
//! - `mp_near_miss`: `mp` with Hazy's counter (`red.global.add.u32`, a relaxed add, and a
//!   `ld.volatile` spin): no release, no acquire. Its stale count is reported, not gated.

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::shared::{DynamicSharedArray, SharedArray, cvta_generic_to_shared_u32};
use cuda_device::{
    cooperative_launch, cuda_module, kernel, launch_bounds, launch_contract, ptx_asm, thread,
};

use scratchy_target_cuda_facts::machine::H100_SXM;
use scratchy_target_cuda_tiles::grid_sync::{GridCounter, Target};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// The H100 SXM's SMs (`machine::H100_SXM`'s): one CTA each.
const SMS: u32 = H100_SXM.sms;
/// Threads per CTA.
const BLOCK: u32 = 128;
/// A slot's payload: 16 KiB of `u32`, `PER` words a thread.
const WORDS: u32 = 4096;
const PER: u32 = WORDS / BLOCK;
/// Dynamic shared memory per CTA: past half an SM's 228 KiB, so the occupancy is one CTA per SM.
const SMEM: u32 = 120 * 1024;
/// Rounds per case.
const MP_ROUNDS: u32 = 10_000;
const CHAIN_ROUNDS: u32 = 2_000;
const PROXY_ROUNDS: u32 = 2_000;

// `#[launch_contract]` takes literals: the constants above must agree with them.
const _: () = assert!(BLOCK == 128, "launch_contract's block is BLOCK");
const _: () = assert!(SMEM == 122880, "launch_contract's dynamic_shared is SMEM");
const _: () = assert!(2 * SMEM > 228 * 1024 && WORDS * 4 <= SMEM);
const _: () = assert!(WORDS % BLOCK == 0);

/// The word round `r` writes at index `i` of slot `slot`: distinct across rounds, so a word left
/// from an earlier round reads stale.
#[inline(always)]
const fn word(r: u32, slot: u32, i: u32) -> u32 {
    r.wrapping_mul(0x9E37_79B1) ^ (slot << 16) ^ i
}

/// The slot CTA `me` consumes in round `r`: another SM's, at a distance rotating through all.
#[inline(always)]
const fn source(me: u32, r: u32) -> u32 {
    (me + SMS - 1 - r % (SMS - 1)) % SMS
}

#[cuda_module]
pub mod kernels {
    use super::*;
    use scratchy_target_cuda_tiles::grid_sync::fence_proxy_async_global;
    use scratchy_target_cuda_tiles::{sync, tma};

    /// The near-miss's arrive: Hazy's `atomicAdd`, relaxed.
    #[inline(always)]
    unsafe fn arrive_relaxed(c: *mut u32) {
        unsafe { ptx_asm!("red.global.add.u32 [%0], 1;", in("l") c, clobber("memory")) };
    }

    /// The near-miss's wait: Hazy's spin on a `volatile` read, no acquire.
    #[inline(always)]
    unsafe fn wait_volatile(c: *mut u32, target: Target) {
        loop {
            let v: u32;
            unsafe {
                ptx_asm!(
                    "ld.volatile.global.u32 %0, [%1];",
                    out("=r") v,
                    in("l") c,
                    clobber("memory"),
                )
            };
            if target.reached(v) {
                break;
            }
        }
    }

    /// Writes this CTA's slot for round `r` once its consumer of round `r - 1` acked, then
    /// arrives on its `ready`.
    #[inline(always)]
    unsafe fn produce<const ORDERED: bool>(
        ready: *mut u32,
        ack: *mut u32,
        payload: *mut u32,
        start: Target,
        r: u32,
    ) {
        let (me, tid) = (thread::blockIdx_x(), thread::threadIdx_x());
        unsafe {
            if tid == 0 {
                GridCounter::new(ack.add(me as usize)).wait(start.after(r));
            }
            thread::sync_threads();
            let mine = payload.add((me * WORDS) as usize);
            for k in 0..PER {
                let i = k * BLOCK + tid;
                *mine.add(i as usize) = word(r, me, i);
            }
            thread::sync_threads();
            if tid == 0 {
                let c = ready.add(me as usize);
                if ORDERED {
                    GridCounter::new(c).arrive::<1>();
                } else {
                    arrive_relaxed(c);
                }
            }
        }
    }

    /// `mp` (`ORDERED`) and `mp_near_miss`.
    #[kernel]
    #[cooperative_launch]
    #[launch_bounds(128, 1)]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 122880, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn message_passing<const ORDERED: bool>(
        ready: *mut u32,
        ack: *mut u32,
        payload: *mut u32,
        stale: *mut u32,
        sm: *mut u32,
        base: u32,
        rounds: u32,
    ) {
        let (me, tid) = (thread::blockIdx_x(), thread::threadIdx_x());
        let start = Target(base);
        let mut bad = 0u32;
        unsafe {
            if tid == 0 {
                *sm.add(me as usize) = thread::smid();
            }
            for r in 0..rounds {
                produce::<ORDERED>(ready, ack, payload, start, r);
                let from = source(me, r);
                if tid == 0 {
                    let c = ready.add(from as usize);
                    if ORDERED {
                        GridCounter::new(c).wait(start.after(r + 1));
                    } else {
                        wait_volatile(c, start.after(r + 1));
                    }
                }
                thread::sync_threads();
                let theirs = payload.add((from * WORDS) as usize);
                // Read back to front: the producer's last stores first.
                for k in 0..PER {
                    let i = (PER - 1 - k) * BLOCK + tid;
                    if *theirs.add(i as usize) != word(r, from, i) {
                        bad += 1;
                    }
                }
                thread::sync_threads();
                if tid == 0 {
                    GridCounter::new(ack.add(from as usize)).arrive::<1>();
                }
            }
            *stale.add((me * BLOCK + tid) as usize) = bad;
        }
    }

    /// `chain`: thread 0 of each CTA.
    #[kernel]
    #[cooperative_launch]
    #[launch_bounds(128, 1)]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 122880, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn counter_chain(
        counters: *mut u32,
        values: *mut u32,
        stale: *mut u32,
        sm: *mut u32,
        base: u32,
        rounds: u32,
    ) {
        let (me, tid) = (thread::blockIdx_x(), thread::threadIdx_x());
        let start = Target(base);
        let prev = (me + SMS - 1) % SMS;
        let mut bad = 0u32;
        unsafe {
            if tid == 0 {
                *sm.add(me as usize) = thread::smid();
                for r in 0..rounds {
                    let target = if me == 0 {
                        start.after(r)
                    } else {
                        start.after(r + 1)
                    };
                    GridCounter::new(counters.add(prev as usize)).wait(target);
                    let expect = r * SMS + me;
                    if *values.add(prev as usize) != expect {
                        bad += 1;
                    }
                    *values.add(me as usize) = expect + 1;
                    GridCounter::new(counters.add(me as usize)).arrive::<1>();
                }
            }
            *stale.add((me * BLOCK + tid) as usize) = bad;
        }
    }

    /// `proxy`.
    #[kernel]
    #[cooperative_launch]
    #[launch_bounds(128, 1)]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 122880, dynamic_shared_alignment = 16, min_compute_capability = (9, 0))]
    pub unsafe fn proxy(
        ready: *mut u32,
        ack: *mut u32,
        payload: *mut u32,
        stale: *mut u32,
        sm: *mut u32,
        base: u32,
        rounds: u32,
    ) {
        static mut BAR: SharedArray<u64, 1, 8> = SharedArray::UNINIT;
        let (me, tid) = (thread::blockIdx_x(), thread::threadIdx_x());
        let start = Target(base);
        let smem = DynamicSharedArray::<u8, 16>::get_raw();
        let (buf, bar) = unsafe {
            (
                cvta_generic_to_shared_u32(smem),
                cvta_generic_to_shared_u32(&raw const BAR as *const u8),
            )
        };
        let mut bad = 0u32;
        unsafe {
            if tid == 0 {
                *sm.add(me as usize) = thread::smid();
                sync::init_semaphore::<0, 1>(bar);
            }
            thread::sync_threads();
            for r in 0..rounds {
                produce::<true>(ready, ack, payload, start, r);
                let from = source(me, r);
                if tid == 0 {
                    GridCounter::new(ready.add(from as usize)).wait(start.after(r + 1));
                    fence_proxy_async_global();
                    tma::expect_bytes(bar, WORDS * 4);
                    tma::load_async_bytes(
                        buf,
                        payload.add((from * WORDS) as usize),
                        WORDS * 4,
                        bar,
                    );
                }
                sync::wait(bar, r % 2);
                let got = smem as *const u32;
                for k in 0..PER {
                    let i = k * BLOCK + tid;
                    if *got.add(i as usize) != word(r, from, i) {
                        bad += 1;
                    }
                }
                thread::sync_threads();
                if tid == 0 {
                    GridCounter::new(ack.add(from as usize)).arrive::<1>();
                }
            }
            *stale.add((me * BLOCK + tid) as usize) = bad;
        }
    }
}

/// The buffers of one launch: its counters, payload, per-thread stale counts and `%smid`s.
struct Bufs {
    ready: DeviceBuffer<u32>,
    ack: DeviceBuffer<u32>,
    payload: DeviceBuffer<u32>,
    stale: DeviceBuffer<u32>,
    sm: DeviceBuffer<u32>,
}

impl Bufs {
    fn new(stream: &CudaStream, base: u32) -> Res<Self> {
        let counters = vec![base; SMS as usize];
        Ok(Self {
            ready: DeviceBuffer::from_host(stream, &counters)?,
            ack: DeviceBuffer::from_host(stream, &counters)?,
            payload: DeviceBuffer::zeroed(stream, (SMS * WORDS) as usize)?,
            stale: DeviceBuffer::zeroed(stream, (SMS * BLOCK) as usize)?,
            sm: DeviceBuffer::zeroed(stream, SMS as usize)?,
        })
    }

    fn ptrs(&self) -> [*mut u32; 5] {
        [&self.ready, &self.ack, &self.payload, &self.stale, &self.sm]
            .map(|b| b.cu_deviceptr() as *mut u32)
    }
}

/// The counters' start for `rounds` rounds: half of them before the wrap.
fn base(rounds: u32) -> u32 {
    0u32.wrapping_sub(rounds / 2)
}

/// One case's verdict: the premise (distinct SMs, every counter at its final value) and the stale
/// words of `reads`. A `gated` case passes on 0 stale; the near-miss reports its count. Returns
/// whether the case passes.
fn verdict(
    stream: &CudaStream,
    name: &str,
    b: &Bufs,
    counters: &[(&DeviceBuffer<u32>, u32)],
    reads: u64,
    rounds: u32,
    gated: bool,
) -> Res<bool> {
    let mut sm = b.sm.to_host_vec(stream)?;
    sm.sort_unstable();
    sm.dedup();
    let mut premise = sm.len() == SMS as usize;
    if !premise {
        println!("  {name}: {} distinct SMs, not {SMS}", sm.len());
    }
    for (c, want) in counters {
        let got = c.to_host_vec(stream)?;
        if let Some(i) = got.iter().position(|v| v != want) {
            println!("  {name}: counter {i} ends at {:#x}, not {want:#x}", got[i]);
            premise = false;
        }
    }
    let stale: u64 = b
        .stale
        .to_host_vec(stream)?
        .iter()
        .map(|&v| u64::from(v))
        .sum();
    let what = format!("{stale} stale of {reads} reads, {rounds} rounds on {SMS} SMs");
    let pass = premise && (!gated || stale == 0);
    let verdict = match (gated, pass, stale) {
        (true, true, _) => "PASS",
        (_, false, _) => "FAIL",
        (false, true, 0) => "UNOBSERVED",
        (false, true, _) => "OBSERVED",
    };
    println!("FIXTURE grid_sync/{name} {verdict} ({what})");
    Ok(pass)
}

/// Runs every case; returns how many fail.
pub fn run(ctx: &std::sync::Arc<CudaContext>, stream: &CudaStream) -> Res<u32> {
    let m = unsafe { kernels::load(ctx) }?;
    let cfg = LaunchConfig1D::new(SMS, BLOCK, SMEM);
    let mut failed = 0;

    let mp_reads = u64::from(MP_ROUNDS) * u64::from(SMS * WORDS);
    for (name, ordered) in [("mp", true), ("mp_near_miss", false)] {
        let at = base(MP_ROUNDS);
        let b = Bufs::new(stream, at)?;
        let [ready, ack, payload, stale, sm] = b.ptrs();
        // SAFETY: every buffer is live and sized for SMS CTAs of BLOCK threads.
        unsafe {
            if ordered {
                let prep = m.prepare_message_passing::<true>(cfg)?;
                m.message_passing::<true>(
                    stream, &prep, ready, ack, payload, stale, sm, at, MP_ROUNDS,
                )?;
            } else {
                let prep = m.prepare_message_passing::<false>(cfg)?;
                m.message_passing::<false>(
                    stream, &prep, ready, ack, payload, stale, sm, at, MP_ROUNDS,
                )?;
            }
        }
        stream.synchronize()?;
        let end = at.wrapping_add(MP_ROUNDS);
        if !verdict(
            stream,
            name,
            &b,
            &[(&b.ready, end), (&b.ack, end)],
            mp_reads,
            MP_ROUNDS,
            ordered,
        )? {
            failed += 1;
        }
    }

    {
        let at = base(CHAIN_ROUNDS);
        let b = Bufs::new(stream, at)?;
        let [counters, _, values, stale, sm] = b.ptrs();
        let prep = m.prepare_counter_chain(cfg)?;
        // SAFETY: as above; `values` (the payload) holds SMS words, zeroed.
        unsafe { m.counter_chain(stream, &prep, counters, values, stale, sm, at, CHAIN_ROUNDS)? };
        stream.synchronize()?;
        let last = b.payload.to_host_vec(stream)?[(SMS - 1) as usize];
        let ok = last == CHAIN_ROUNDS * SMS;
        if !ok {
            println!(
                "  chain: the last value is {last}, not {}",
                CHAIN_ROUNDS * SMS
            );
        }
        let end = at.wrapping_add(CHAIN_ROUNDS);
        let reads = u64::from(CHAIN_ROUNDS) * u64::from(SMS);
        if !(verdict(
            stream,
            "chain",
            &b,
            &[(&b.ready, end)],
            reads,
            CHAIN_ROUNDS,
            true,
        )? && ok)
        {
            failed += 1;
        }
    }

    {
        let at = base(PROXY_ROUNDS);
        let b = Bufs::new(stream, at)?;
        let [ready, ack, payload, stale, sm] = b.ptrs();
        let prep = m.prepare_proxy(cfg)?;
        // SAFETY: as above.
        unsafe {
            m.proxy(
                stream,
                &prep,
                ready,
                ack,
                payload,
                stale,
                sm,
                at,
                PROXY_ROUNDS,
            )?
        };
        stream.synchronize()?;
        let end = at.wrapping_add(PROXY_ROUNDS);
        let reads = u64::from(PROXY_ROUNDS) * u64::from(SMS * WORDS);
        if !verdict(
            stream,
            "proxy",
            &b,
            &[(&b.ready, end), (&b.ack, end)],
            reads,
            PROXY_ROUNDS,
            true,
        )? {
            failed += 1;
        }
    }
    Ok(failed)
}
