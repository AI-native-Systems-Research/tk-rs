// #32's TK reference: register tiles through ThunderKittens itself, one case per live form, shape
// and scope: the global ↔ register moves, the shared ↔ register moves (bf16 plain and swizzled,
// e4m3 plain and through a subtile, f32 swizzled), the dtype copies (f32 ↔ bf16, f32 → e4m3,
// e4m3 → bf16), fills of tiles and their row and column vectors, and the lane, warp and group
// queries. The Rust side (`oxide/crates/fixtures/src/rt.rs`) runs the same cases through the
// tiles crate, and the harness compares every output byte. Test-only: deleted with the vendored TK
// tree at the cutover (#15).
//
// Every case is one block over `SMEM` bytes of dynamic shared memory. `in` is a
// `[2, 3, 128, 256]` f32 tensor (the global loads' source, and the raw bytes shared tiles are
// filled from); `out` is `DUMP_WORDS` u32 words of dumps (a register tile's every word, per
// thread; a shared tile's bytes), then the `[1, 2, 128, 256]` f32 tensor the global stores write.
// Every dump is whole u32 words (`types.cu` says why).

#include "kittens.cuh"

using namespace kittens;

constexpr int SMEM = 128 * 1024;
constexpr int DUMP_WORDS = 64 * 1024;
// Where a case's shared-tile dump starts, in words.
constexpr int SMEM_AT = 32 * 1024;

using gl_in = gl<float, -1, -1, -1, 256>;
using gl_out = gl<float, -1, -1, -1, 256>;

// A register tile's (or vector's) words, thread by thread: thread t's at `out[t·N ..]`.
template<typename R> __device__ inline void dump(const R &t, uint32_t *out) {
    constexpr int N = sizeof(R) / 4;
    const uint32_t *w = reinterpret_cast<const uint32_t *>(&t);
#pragma unroll
    for (int k = 0; k < N; k++) out[threadIdx.x * N + k] = w[k];
}

// `bytes` of shared memory from the case's first tile `at`, as words at `out + SMEM_AT`.
__device__ inline void dump_smem(const void *at, int bytes, uint32_t *out) {
    __syncthreads();
    for (int i = threadIdx.x; i < bytes / 4; i += blockDim.x) out[SMEM_AT + i] = ((const uint32_t *)at)[i];
}

// `bytes` of shared memory from the tile `at`, from `in`'s first bytes.
__device__ inline void fill_smem(void *at, int bytes, const float *in) {
    for (int i = threadIdx.x; i < bytes / 4; i += blockDim.x) ((uint32_t *)at)[i] = ((const uint32_t *)in)[i];
    __syncthreads();
}

// Warp w's `rt_fl<R, C>` from `in` at tile {1, 2, w, 1}; then to `gout` at tile {0, 1, w, 0}.
template<int R, int C> __global__ void gl_fl(gl_in in, gl_out gout, uint32_t *out) {
    const int w = warpid();
    rt_fl<R, C> x;
    warp::load(x, in, {1, 2, w, 1});
    dump(x, out);
    warp::store(gout, x, {0, 1, w, 0});
}

// Warp w: `rt_fl<R, C>` from `in` at {1, 2, w, 0}, to its plain `st_bf<R, C>` (rounded), back to
// an `rt_fl`; that tile, then every warp's shared tile.
template<int R, int C> __global__ void chain_bf_plain(gl_in in, gl_out, uint32_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    using S = st_bf<R, C, false>;
    S(&s)[4] = al.allocate<S, 4>();
    const int w = warpid();
    rt_fl<R, C> x, y;
    warp::load(x, in, {1, 2, w, 0});
    warp::store(s[w], x);
    __syncwarp();
    warp::load(y, s[w]);
    dump(y, out);
    dump_smem(&s[0], 4 * sizeof(S), out);
}

// Warp w: `rt_fl<16, 256>` from `in`, `copy` to `rt_fp8e4m3<16, 256>`, stored to its plain
// `st_fp8e4m3<16, 256>`; the e4m3 tile, then every warp's shared tile.
__global__ void chain_fp8_plain(gl_in in, gl_out, uint32_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    using S = st_fp8e4m3<16, 256, false>;
    S(&s)[4] = al.allocate<S, 4>();
    const int w = warpid();
    rt_fl<16, 256> x;
    rt_fp8e4m3<16, 256> q;
    warp::load(x, in, {1, 2, w, 0});
    warp::copy(q, x);
    dump(q, out);
    warp::store(s[w], q);
    dump_smem(&s[0], 4 * sizeof(S), out);
}

// One warpgroup: an `st_fp8e4m3<64, 256>` filled from `in`'s bytes, widened 64 columns at a time
// into an `st_bf<64, 256>` (attention's `widen_kv`, without its fill): each chunk's e4m3 and bf16
// tiles, then the bf16 tile.
__global__ void widen(gl_in in, gl_out, uint32_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    using S8 = st_fp8e4m3<64, 256>;
    using S16 = st_bf<64, 256>;
    S8 &src = al.allocate<S8>();
    S16 &dst = al.allocate<S16>();
    fill_smem(&src, sizeof(S8), &in.raw_ptr[0]);
#pragma unroll
    for (int c = 0; c < 4; c++) {
        rt_fp8e4m3<16, 64> q;
        rt_bf<16, 64> x;
        warpgroup::load(q, src.subtile<64, 64>({0, c}));
        dump(q, out + c * 128 * 24);
        warp::copy(x, q);
        dump(x, out + c * 128 * 24 + 128 * 8);
        auto d = dst.subtile<64, 64>({0, c});
        warpgroup::store(d, x);
    }
    dump_smem(&dst, sizeof(S16), out);
}

// One warpgroup: warp w's `rt_fl<16, C>` from `in`, a warpgroup store to `st_bf<64, C>` (the GEMM
// epilogue's), a warpgroup load back; the reloaded tile, then the shared tile.
template<int C> __global__ void wg_bf(gl_in in, gl_out, uint32_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    using S = st_bf<64, C>;
    S &s = al.allocate<S>();
    const int w = warpid();
    rt_fl<16, C> x, y;
    warp::load(x, in, {1, 2, w, 0});
    warpgroup::store(s, x);
    __syncthreads();
    warpgroup::load(y, s);
    dump(y, out);
    dump_smem(&s, sizeof(S), out);
}

// The 32-bit path, both scopes: warp w's `rt_fl<16, 32>` through a warpgroup store to
// `st_fl<64, 32>` and back (GDN's), and its `rt_fl<16, 256>` through its own `st_fl<16, 256>`
// (attention's merge tile) and back; both reloaded tiles, then the shared tiles.
__global__ void fl_fl(gl_in in, gl_out, uint32_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    using SG = st_fl<64, 32>;
    using SW = st_fl<16, 256>;
    SG &g = al.allocate<SG>();
    SW(&s)[4] = al.allocate<SW, 4>();
    const int w = warpid();
    rt_fl<16, 32> a, b;
    rt_fl<16, 256> x, y;
    warp::load(a, in, {1, 2, w, 3});
    warp::load(x, in, {0, 1, w, 0});
    warpgroup::store(g, a);
    warp::store(s[w], x);
    __syncthreads();
    warpgroup::load(b, g);
    warp::load(y, s[w]);
    dump(b, out);
    dump(y, out + 128 * 32);
    dump_smem(&g, sizeof(SG) + 4 * sizeof(SW), out);
}

// Warp w: `rt_fl<16, 128>` from `in`, `copy` to `rt_bf`, `copy` back, and the bf16 tile stored to
// its plain `st_bf<16, 128>` (the GEMM's bf16 round and the merge's output); both copies, then the
// shared tiles.
__global__ void copy_fl_bf(gl_in in, gl_out, uint32_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    using S = st_bf<16, 128, false>;
    S(&s)[4] = al.allocate<S, 4>();
    const int w = warpid();
    rt_fl<16, 128> x, y;
    rt_bf<16, 128> r;
    warp::load(x, in, {1, 2, w, 1});
    warp::copy(r, x);
    warp::copy(y, r);
    dump(r, out);
    dump(y, out + 128 * 32);
    warp::store(s[w], r);
    dump_smem(&s[0], 4 * sizeof(S), out);
}

// `operator=(value)` on tiles and on their row and column vectors.
__global__ void fills(gl_in, gl_out, uint32_t *out) {
    rt_fl<16, 64> a;
    rt_bf<32, 32> b;
    col_vec<rt_fl<32, 64>> c;
    row_vec<rt_bf<16, 64>> d;
    row_vec<rt_fl<16, 48>> e;
    a = -2.5f;
    b = __ushort_as_bfloat16((unsigned short)0xC1B4);
    c = 3.0e-39f;
    d = __ushort_as_bfloat16((unsigned short)0x7FC1);
    e = -0.0f;
    dump(a, out);
    dump(b, out + 128 * 32);
    dump(c, out + 128 * 48);
    dump(d, out + 128 * 52);
    dump(e, out + 128 * 60);
}

// Each thread's lane, warp and group under `kittens::`, `warp::` and `warpgroup::`.
__global__ void queries(gl_in, gl_out, uint32_t *out) {
    uint32_t *o = out + threadIdx.x * 9;
    o[0] = kittens::laneid();
    o[1] = kittens::warpid();
    o[2] = kittens::warpgroupid();
    o[3] = warp::laneid();
    o[4] = warp::warpid();
    o[5] = warp::groupid();
    o[6] = warpgroup::laneid();
    o[7] = warpgroup::warpid();
    o[8] = warpgroup::groupid();
}

// ── the case table, and the C ABI the harness loads ────────────────────────────────────────────

using kernel_t = void (*)(gl_in, gl_out, uint32_t *);

struct case_t {
    const char *name;
    kernel_t k;
    int threads;
};

static const case_t CASES_[] = {
    {"gl_fl_16x64", gl_fl<16, 64>, 128},
    {"gl_fl_32x128", gl_fl<32, 128>, 128},
    {"chain_bf_plain_16x256", chain_bf_plain<16, 256>, 128},
    {"chain_bf_plain_32x64", chain_bf_plain<32, 64>, 128},
    {"chain_fp8_plain_16x256", chain_fp8_plain, 128},
    {"widen_fp8_bf_64x256", widen, 128},
    {"wg_bf_64x64", wg_bf<64>, 128},
    {"wg_bf_64x128", wg_bf<128>, 128},
    {"wg_bf_64x256", wg_bf<256>, 128},
    {"fl_fl_64x32_16x256", fl_fl, 128},
    {"copy_fl_bf_16x128", copy_fl_bf, 128},
    {"fills", fills, 128},
    {"queries", queries, 256},
};
constexpr int CASES = sizeof(CASES_) / sizeof(CASES_[0]);

extern "C" int tkfix_rt_cases() { return CASES; }
extern "C" const char *tkfix_rt_name(int i) { return i >= 0 && i < CASES ? CASES_[i].name : nullptr; }

// Case `i`: `in` the `[2, 3, 128, 256]` f32 input, `out` `DUMP_WORDS` words then the
// `[1, 2, 128, 256]` f32 output tensor.
extern "C" int tkfix_rt_run(int i, const void *in, void *out, cudaStream_t s) {
    if (i < 0 || i >= CASES) return -1;
    gl_in gin((float *)in, 2, 3, 128, nullptr);
    gl_out gout((float *)((uint32_t *)out + DUMP_WORDS), 1, 2, 128, nullptr);
    cudaFuncSetAttribute(CASES_[i].k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    CASES_[i].k<<<1, CASES_[i].threads, SMEM, s>>>(gin, gout, (uint32_t *)out);
    return cudaGetLastError();
}
