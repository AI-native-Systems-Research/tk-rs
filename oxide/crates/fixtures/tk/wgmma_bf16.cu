// #35's TK reference: bf16 warpgroup MMA through ThunderKittens itself, one case per live form and
// shape: `mm_ABt`/`mma_ABt` (both operands K-major) at n64 (K 64 and 256) and n256,
// `mm_AB`/`mma_AB` (B MN-major) at n64 and n32, `mm_AtB` (both MN-major) at n32, and the
// register-A `mma_AB` (B MN-major) at n256 after the tile-less `mma_fence()`. The Rust side
// (`oxide/crates/fixtures/src/wgmma_bf16.rs`) runs the same cases through the tiles crate, and the
// harness compares every output byte. Test-only: deleted with the vendored TK tree at the cutover
// (#15).
//
// Every case is one warpgroup over `SMEM` bytes of dynamic shared memory. `in` is `IN_WORDS` u32
// words: the shared operands' raw bf16 bytes (from word 0), then each thread's accumulator words
// (from `ACC_AT`), then each thread's register-A words (from `REG_AT`). A case's shared tiles are
// filled from the operand words, its accumulator (and register A) from the thread's words, so a
// `mma_*` starts from the input's f32 bits and a `mm_*` must ignore them. `out` is `DUMP_WORDS`
// words: each accumulator's words, per thread (from 0, then `E_AT`). Every dump is whole u32 words
// (`types.cu` says why).

#include "kittens.cuh"

using namespace kittens;

constexpr int SMEM = 160 * 1024;
constexpr int ACC_AT = 40 * 1024;
constexpr int REG_AT = ACC_AT + 128 * 128;
constexpr int E_AT = 128 * 128;

// A register tile's words, thread by thread: thread t's at `out[t·N ..]`.
template<typename R> __device__ inline void dump(const R &t, uint32_t *out) {
    constexpr int N = sizeof(R) / 4;
    const uint32_t *w = reinterpret_cast<const uint32_t *>(&t);
#pragma unroll
    for (int k = 0; k < N; k++) out[threadIdx.x * N + k] = w[k];
}

// `dump`'s inverse: thread t's words of `t` from `in[t·N ..]`.
template<typename R> __device__ inline void undump(R &t, const uint32_t *in) {
    constexpr int N = sizeof(R) / 4;
    uint32_t *w = reinterpret_cast<uint32_t *>(&t);
#pragma unroll
    for (int k = 0; k < N; k++) w[k] = in[threadIdx.x * N + k];
}

// `bytes` of shared memory from the tile `at`, from `in`'s first words.
__device__ inline void fill_smem(void *at, int bytes, const uint32_t *in) {
    for (int i = threadIdx.x; i < bytes / 4; i += blockDim.x) ((uint32_t *)at)[i] = in[i];
    __syncthreads();
}

// `d` from the input, then `d = a0·b0ᵀ` (`mm_ABt`) or `d += a0·b0ᵀ` (`ACC`), then `d += a1·b1ᵀ`:
// A `st_bf<64, K>`, B `st_bf<N, K>`.
template<int N, int K, bool ACC> __global__ void abt(const uint32_t *in, uint32_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    using A = st_bf<64, K>;
    using B = st_bf<N, K>;
    A(&a)[2] = al.allocate<A, 2>();
    B(&b)[2] = al.allocate<B, 2>();
    fill_smem(&a[0], 2 * sizeof(A) + 2 * sizeof(B), in);
    rt_fl<16, N> d;
    undump(d, in + ACC_AT);
    if constexpr (ACC) warpgroup::mma_ABt(d, a[0], b[0]);
    else warpgroup::mm_ABt(d, a[0], b[0]);
    warpgroup::mma_ABt(d, a[1], b[1]);
    warpgroup::mma_async_wait();
    dump(d, out);
}

// `abt` for `mm_AB`/`mma_AB`: A `st_bf<64, K>` K-major, B `st_bf<K, N>` MN-major.
template<int N, int K, bool ACC> __global__ void ab(const uint32_t *in, uint32_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    using A = st_bf<64, K>;
    using B = st_bf<K, N>;
    A(&a)[2] = al.allocate<A, 2>();
    B(&b)[2] = al.allocate<B, 2>();
    fill_smem(&a[0], 2 * sizeof(A) + 2 * sizeof(B), in);
    rt_fl<16, N> d;
    undump(d, in + ACC_AT);
    if constexpr (ACC) warpgroup::mma_AB(d, a[0], b[0]);
    else warpgroup::mm_AB(d, a[0], b[0]);
    warpgroup::mma_AB(d, a[1], b[1]);
    warpgroup::mma_async_wait();
    dump(d, out);
}

// GDN's pair: `d = a0ᵀ·b` and `e = a1ᵀ·b` (`mm_AtB`, both groups in flight), A `st_bf<K, 64>`
// and B `st_bf<K, N>`, both MN-major.
template<int N, int K> __global__ void atb(const uint32_t *in, uint32_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    using A = st_bf<K, 64>;
    using B = st_bf<K, N>;
    A(&a)[2] = al.allocate<A, 2>();
    B &b = al.allocate<B>();
    fill_smem(&a[0], 2 * sizeof(A) + sizeof(B), in);
    rt_fl<16, N> d, e;
    undump(d, in + ACC_AT);
    undump(e, in + ACC_AT);
    warpgroup::mm_AtB(d, a[0], b);
    warpgroup::mm_AtB(e, a[1], b);
    warpgroup::mma_async_wait();
    dump(d, out);
    dump(e, out + E_AT);
}

// Attention's P·V: `o` and the register A tiles from the input, the tile-less `mma_fence()`, then
// `o += a0·v0` and `o += a1·v1` (`mma_AB`, A `rt_bf<16, K>`, B `st_bf<K, N>` MN-major).
template<int N, int K> __global__ void ab_reg(const uint32_t *in, uint32_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    using V = st_bf<K, N>;
    V(&v)[2] = al.allocate<V, 2>();
    fill_smem(&v[0], 2 * sizeof(V), in);
    rt_fl<16, N> o;
    rt_bf<16, K> a0, a1;
    undump(o, in + ACC_AT);
    undump(a0, in + REG_AT);
    undump(a1, in + REG_AT + 128 * (sizeof(a0) / 4));
    warpgroup::mma_fence();
    warpgroup::mma_AB(o, a0, v[0]);
    warpgroup::mma_AB(o, a1, v[1]);
    warpgroup::mma_async_wait();
    dump(o, out);
}

// ── the case table, and the C ABI the harness loads ────────────────────────────────────────────

using kernel_t = void (*)(const uint32_t *, uint32_t *);

struct case_t {
    const char *name;
    kernel_t k;
};

static const case_t CASES_[] = {
    {"abt_mm_n64_k64", abt<64, 64, false>},
    {"abt_acc_n64_k64", abt<64, 64, true>},
    {"abt_mm_n64_k256", abt<64, 256, false>},
    {"abt_mm_n256_k64", abt<256, 64, false>},
    {"abt_acc_n256_k64", abt<256, 64, true>},
    {"abt_mm_n32_k64", abt<32, 64, false>},
    {"abt_acc_n32_k128", abt<32, 128, true>},
    {"ab_mm_n64_k64", ab<64, 64, false>},
    {"ab_acc_n64_k64", ab<64, 64, true>},
    {"ab_mm_n32_k64", ab<32, 64, false>},
    {"ab_acc_n32_k64", ab<32, 64, true>},
    {"atb_mm_n32_k64", atb<32, 64>},
    {"ab_reg_acc_n256_k64", ab_reg<256, 64>},
};
constexpr int CASES = sizeof(CASES_) / sizeof(CASES_[0]);

extern "C" int tkfix_wgmma_bf16_cases() { return CASES; }
extern "C" const char *tkfix_wgmma_bf16_name(int i) {
    return i >= 0 && i < CASES ? CASES_[i].name : nullptr;
}

// Case `i`: `in` the input words, `out` the dump words.
extern "C" int tkfix_wgmma_bf16_run(int i, const void *in, void *out, cudaStream_t s) {
    if (i < 0 || i >= CASES) return -1;
    cudaFuncSetAttribute(CASES_[i].k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    CASES_[i].k<<<1, 128, SMEM, s>>>((const uint32_t *)in, (uint32_t *)out);
    return cudaGetLastError();
}
