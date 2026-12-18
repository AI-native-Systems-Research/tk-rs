// #34's TK reference: FP8 e4m3 WGMMA through ThunderKittens itself, both operands in shared
// memory, K-major: `warpgroup::mma_ABt` (accumulate) and `warpgroup::mm_ABt` (reset) at every live
// width (n32, n64, n128, n192, n256) and K step (64, 128; 256 for B8's n32), each with
// `mma_async_wait` after the step. The Rust side (`oxide/crates/fixtures/src/wgmma_fp8.rs`) runs
// the same cases through the tiles crate, which splits n192 and n256 into two WGMMAs per K chunk;
// the harness compares every output byte. Test-only: deleted with the vendored TK tree at the
// cutover (#15).
//
// Every case is one warpgroup over `SMEM` bytes of dynamic shared memory. `in` is bytes: `STEPS`
// A tiles `st_fp8e4m3<64, C>` filled from `in + A_AT`, `STEPS` B tiles `st_fp8e4m3<N, C>` from
// `in + B_AT` (raw bytes into the swizzled tiles, the same on both sides), and the accumulator's
// starting words at `in + ACC_AT` (thread t's `N/2` at word `t·N/2`). `out` is each thread's
// accumulator words after the last step, thread t's at word `t·N/2`. Every dump is whole u32
// words (`types.cu` says why).

#include "kittens.cuh"

using namespace kittens;

constexpr int SMEM = 128 * 1024;
constexpr int STEPS = 2;
constexpr int A_AT = 0;
constexpr int B_AT = 32 * 1024;
constexpr int ACC_AT = 96 * 1024;

// `bytes` of shared memory at `at`, from `src`.
__device__ inline void fill_smem(void *at, int bytes, const uint8_t *src) {
    for (int i = threadIdx.x; i < bytes / 4; i += blockDim.x) ((uint32_t *)at)[i] = ((const uint32_t *)src)[i];
    __syncthreads();
}

// `STEPS` K steps of `acc (+)= a[s] · b[s]ᵀ`, step 0 by `mm_ABt` when `RESET`; then `acc`.
template<int N, int C, bool RESET> __global__ void abt(const uint8_t *in, uint32_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    using A = st_fp8e4m3<64, C>;
    using B = st_fp8e4m3<N, C>;
    A(&a)[STEPS] = al.allocate<A, STEPS>();
    B(&b)[STEPS] = al.allocate<B, STEPS>();
    fill_smem(&a[0], STEPS * sizeof(A), in + A_AT);
    fill_smem(&b[0], STEPS * sizeof(B), in + B_AT);
    rt_fl<16, N> acc;
    constexpr int WORDS = sizeof(acc) / 4;
    uint32_t *w = reinterpret_cast<uint32_t *>(&acc);
    const uint32_t *init = reinterpret_cast<const uint32_t *>(in + ACC_AT) + threadIdx.x * WORDS;
#pragma unroll
    for (int k = 0; k < WORDS; k++) w[k] = init[k];
#pragma unroll
    for (int s = 0; s < STEPS; s++) {
        if (RESET && s == 0) warpgroup::mm_ABt(acc, a[s], b[s]);
        else warpgroup::mma_ABt(acc, a[s], b[s]);
        warpgroup::mma_async_wait();
    }
#pragma unroll
    for (int k = 0; k < WORDS; k++) out[threadIdx.x * WORDS + k] = w[k];
}

// ── the case table, and the C ABI the harness loads ────────────────────────────────────────────

using kernel_t = void (*)(const uint8_t *, uint32_t *);

struct case_t {
    const char *name;
    kernel_t k;
};

static const case_t CASES_[] = {
    {"mma_abt_n32_k256", abt<32, 256, false>},
    {"mma_abt_n64_k64", abt<64, 64, false>},
    {"mma_abt_n64_k128", abt<64, 128, false>},
    {"mma_abt_n128_k64", abt<128, 64, false>},
    {"mma_abt_n128_k128", abt<128, 128, false>},
    {"mma_abt_n192_k64", abt<192, 64, false>},
    {"mma_abt_n192_k128", abt<192, 128, false>},
    {"mma_abt_n256_k64", abt<256, 64, false>},
    {"mma_abt_n256_k128", abt<256, 128, false>},
    {"mm_abt_n64_k64", abt<64, 64, true>},
    {"mm_abt_n128_k128", abt<128, 128, true>},
    {"mm_abt_n192_k64", abt<192, 64, true>},
    {"mm_abt_n256_k128", abt<256, 128, true>},
};
constexpr int CASES = sizeof(CASES_) / sizeof(CASES_[0]);

extern "C" int tkfix_wgmma_fp8_cases() { return CASES; }
extern "C" const char *tkfix_wgmma_fp8_name(int i) { return i >= 0 && i < CASES ? CASES_[i].name : nullptr; }

// Case `i` over the input bytes `in`, into `out`'s accumulator words.
extern "C" int tkfix_wgmma_fp8_run(int i, const void *in, void *out, cudaStream_t s) {
    if (i < 0 || i >= CASES) return -1;
    cudaFuncSetAttribute(CASES_[i].k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    CASES_[i].k<<<1, 128, SMEM, s>>>((const uint8_t *)in, (uint32_t *)out);
    return cudaGetLastError();
}
