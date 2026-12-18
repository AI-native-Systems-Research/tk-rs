// #29's TK reference: TMA through ThunderKittens itself. The Rust side
// (`oxide/crates/fixtures/src/tma.rs`) runs the same cases through the tiles crate, and the harness
// compares every output byte, and every case's encoded tensor map. Test-only: deleted with the
// vendored TK tree at the cutover (#15).
//
// Every device case is one block of 128 threads over 64 KiB of dynamic shared memory, on one
// `[B, D, R, C]` view of the input (`R` not a multiple of the tiles' rows, so a box past it is
// filled with zeros on the load and clipped on the store). The case loads one tile or vector
// through its map, writes the bytes the load wrote (not a vector's padding) to `out`'s head, then stores the tile or vector back
// through a map of `out + HEAD`, the same view's shape: the head shows the load (layout, swizzle,
// fill) and the rest the store. A bytes case does the same with the descriptor-free copies.
// The case list (its order and names) is mirrored by `tma.rs`'s, and the harness checks the names
// match.

#include "kittens.cuh"

using namespace kittens;

constexpr int SMEM = 64 * 1024;
constexpr int HEAD = 64 * 1024;
constexpr int B = 2, D = 3, R = 80, C = 512;
constexpr int BYTES_N = 4096, BYTES_SRC = 3 * 1024, BYTES_DST = 8 * 1024;

// A tile through its map: `W` names the scope (warp 0 for `warp::tma::`, else thread 0).
template<typename ST, int AXIS, bool W, typename G>
__global__ void tile_rt(const __grid_constant__ G src, const __grid_constant__ G dst, uint8_t *out,
                        int b, int d, int r, int c) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    ST &t = al.allocate<ST>();
    __shared__ semaphore bar;
    coord<ST> idx{b, d, r, c};
    if (threadIdx.x == 0) init_semaphore(bar, 0, 1);
    __syncthreads();
    if constexpr (W) {
        if (threadIdx.x < 32) {
            warp::tma::expect(bar, t);
            warp::tma::load_async<AXIS, cache_policy::NORMAL>(t, src, idx, bar);
        }
    } else if (threadIdx.x == 0) {
        tma::expect(bar, t);
        tma::load_async<AXIS, cache_policy::NORMAL>(t, src, idx, bar);
    }
    wait(bar, 0);
    if (threadIdx.x == 0) {
        const uint8_t *raw = reinterpret_cast<const uint8_t *>(&t.data[0]);
        for (int i = 0; i < ST::num_elements * (int)sizeof(typename ST::dtype); i++) out[i] = raw[i];
    }
    __syncthreads();
    if constexpr (W) {
        if (threadIdx.x < 32) {
            warp::tma::store_async<AXIS, cache_policy::NORMAL>(dst, t, idx);
            warp::tma::store_async_read_wait<0>();
            warp::tma::store_async_wait<0>();
        }
    } else if (threadIdx.x == 0) {
        tma::store_async<AXIS, cache_policy::NORMAL>(dst, t, idx);
        tma::store_async_read_wait<0>();
        tma::store_async_wait<0>();
    }
}

// A vector through its map, by warp 0 (the only live vector scope).
template<typename SV, typename G>
__global__ void vec_rt(const __grid_constant__ G src, const __grid_constant__ G dst, uint8_t *out,
                       int b, int d, int r, int c) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    SV &v = al.allocate<SV>();
    __shared__ semaphore bar;
    coord<SV> idx{b, d, r, c};
    if (threadIdx.x == 0) init_semaphore(bar, 0, 1);
    __syncthreads();
    if (threadIdx.x < 32) {
        warp::tma::expect(bar, v);
        warp::tma::load_async(v, src, idx, bar);
    }
    wait(bar, 0);
    if (threadIdx.x == 0) {
        const uint8_t *raw = reinterpret_cast<const uint8_t *>(&v.data[0]);
        for (int i = 0; i < SV::length * (int)sizeof(typename SV::dtype); i++) out[i] = raw[i];
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        warp::tma::store_async(dst, v, idx);
        warp::tma::store_async_read_wait<0>();
        warp::tma::store_async_wait<0>();
    }
}

// `BYTES_N` bytes from `src + BYTES_SRC` into shared memory and back out to
// `out + HEAD + BYTES_DST`, without a descriptor.
template<bool W>
__global__ void bytes_rt(const uint8_t *src, uint8_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    using SV = sv_bf<BYTES_N / 2>;
    SV &v = al.allocate<SV>();
    __shared__ semaphore bar;
    if (threadIdx.x == 0) init_semaphore(bar, 0, 1);
    __syncthreads();
    void *s = (void *)(src + BYTES_SRC);
    void *d = (void *)(out + HEAD + BYTES_DST);
    if constexpr (W) {
        if (threadIdx.x < 32) {
            warp::tma::expect_bytes(bar, BYTES_N);
            warp::tma::load_async((void *)&v.data[0], s, BYTES_N, bar);
        }
    } else if (threadIdx.x == 0) {
        tma::expect_bytes(bar, BYTES_N);
        tma::load_async((void *)&v.data[0], s, BYTES_N, bar);
    }
    wait(bar, 0);
    if (threadIdx.x == 0) {
        const uint8_t *raw = reinterpret_cast<const uint8_t *>(&v.data[0]);
        for (int i = 0; i < BYTES_N; i++) out[i] = raw[i];
    }
    __syncthreads();
    if constexpr (W) {
        if (threadIdx.x < 32) {
            warp::tma::store_async(d, (void *)&v.data[0], BYTES_N);
            warp::tma::store_async_wait<0>();
        }
    } else if (threadIdx.x == 0) {
        tma::store_async(d, (void *)&v.data[0], BYTES_N);
        tma::store_async_wait<0>();
    }
}

// ── the case table, and the C ABI the harness loads ────────────────────────────────────────────

struct Idx { int b, d, r, c; };

template<typename ST, int AXIS, bool W> static int run_tile(const void *in, void *out, Idx i, cudaStream_t s) {
    using T = typename ST::dtype;
    using G = gl<T, -1, -1, -1, -1, tma::descriptor<ST, AXIS>>;
    G src((T *)in, B, D, R, C);
    G dst((T *)((uint8_t *)out + HEAD), B, D, R, C);
    auto k = tile_rt<ST, AXIS, W, G>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    k<<<1, 128, SMEM, s>>>(src, dst, (uint8_t *)out, i.b, i.d, i.r, i.c);
    return cudaGetLastError();
}
template<typename SV> static int run_vec(const void *in, void *out, Idx i, cudaStream_t s) {
    using T = typename SV::dtype;
    using G = gl<T, -1, -1, -1, -1, SV>;
    G src((T *)in, B, D, R, C);
    G dst((T *)((uint8_t *)out + HEAD), B, D, R, C);
    auto k = vec_rt<SV, G>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    k<<<1, 128, SMEM, s>>>(src, dst, (uint8_t *)out, i.b, i.d, i.r, i.c);
    return cudaGetLastError();
}
template<bool W> static int run_bytes(const void *in, void *out, cudaStream_t s) {
    cudaFuncSetAttribute(bytes_rt<W>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    bytes_rt<W><<<1, 128, SMEM, s>>>((const uint8_t *)in, (uint8_t *)out);
    return cudaGetLastError();
}
template<typename S, int AXIS> static int map(const void *in, uint8_t *out) {
    CUtensorMap m;
    detail::tma::create_tensor_map<S, AXIS>(&m, (const typename S::dtype *)in, B, D, R, C);
    memcpy(out, &m, sizeof(m));
    return 0;
}

static const char *NAMES[] = {
    "ld_bf_64x64_ax2", "ld_bf_64x64_ax1", "ld_bf_64x64_ax0", "ld_bf_64x64_sb64", "ld_bf_16x16",
    "ld_bf_16x256_plain", "ld_fp8_64x256", "ld_fp8_32x256", "ld_fl_16x64",
    "wld_bf_64x64_ax2", "wld_fp8_16x256_plain",
    "wv_bf_256", "wv_bf_512", "wv_fl_64", "wv_fp8_48",
    "bytes", "wbytes",
};
constexpr int CASES = sizeof(NAMES) / sizeof(NAMES[0]);
// The cases with a map: the tile and vector cases.
constexpr int MAPS = 15;

// Each case's coordinate, in its own type's units (`tma.rs`'s `Case::idx`).
static const Idx IDX[MAPS] = {
    {1, 2, 1, 3}, {1, 0, 5, 2}, {0, 2, 7, 1}, {0, 1, 0, 5}, {1, 1, 4, 31},
    {1, 2, 3, 1}, {1, 1, 1, 1}, {0, 2, 2, 0}, {1, 0, 2, 7},
    {0, 1, 0, 2}, {1, 2, 4, 1},
    {1, 2, 79, 1}, {0, 1, 3, 0}, {1, 0, 10, 3}, {0, 2, 5, 4},
};

extern "C" int tkfix_tma_cases() { return CASES; }
extern "C" const char *tkfix_tma_name(int i) { return i >= 0 && i < CASES ? NAMES[i] : nullptr; }

// Case `i` into `out` (`HEAD` plus the view's bytes; the harness sizes it).
extern "C" int tkfix_tma_run(int i, const void *in, void *out, cudaStream_t s) {
    switch (i) {
    case 0: return run_tile<st_bf<64, 64>, 2, false>(in, out, IDX[i], s);
    case 1: return run_tile<st_bf<64, 64>, 1, false>(in, out, IDX[i], s);
    case 2: return run_tile<st_bf<64, 64>, 0, false>(in, out, IDX[i], s);
    case 3: return run_tile<st<bf16, 64, 64, true, 64>, 2, false>(in, out, IDX[i], s);
    case 4: return run_tile<st_bf<16, 16>, 2, false>(in, out, IDX[i], s);
    case 5: return run_tile<st_bf<16, 256, false>, 2, false>(in, out, IDX[i], s);
    case 6: return run_tile<st_fp8e4m3<64, 256>, 2, false>(in, out, IDX[i], s);
    case 7: return run_tile<st_fp8e4m3<32, 256>, 2, false>(in, out, IDX[i], s);
    case 8: return run_tile<st_fl<16, 64>, 2, false>(in, out, IDX[i], s);
    case 9: return run_tile<st_bf<64, 64>, 2, true>(in, out, IDX[i], s);
    case 10: return run_tile<st_fp8e4m3<16, 256, false>, 2, true>(in, out, IDX[i], s);
    case 11: return run_vec<sv_bf<256>>(in, out, IDX[i], s);
    case 12: return run_vec<sv_bf<512>>(in, out, IDX[i], s);
    case 13: return run_vec<sv_fl<64>>(in, out, IDX[i], s);
    case 14: return run_vec<sv_fp8e4m3<48>>(in, out, IDX[i], s);
    case 15: return run_bytes<false>(in, out, s);
    case 16: return run_bytes<true>(in, out, s);
    default: return -1;
    }
}

// Case `i`'s map over `in` (host): `create_tensor_map`'s 128 bytes, or -1 for a case without one.
extern "C" int tkfix_tma_map(int i, const void *in, uint8_t *out) {
    switch (i) {
    case 0: case 9: return map<st_bf<64, 64>, 2>(in, out);
    case 1: return map<st_bf<64, 64>, 1>(in, out);
    case 2: return map<st_bf<64, 64>, 0>(in, out);
    case 3: return map<st<bf16, 64, 64, true, 64>, 2>(in, out);
    case 4: return map<st_bf<16, 16>, 2>(in, out);
    case 5: return map<st_bf<16, 256, false>, 2>(in, out);
    case 6: return map<st_fp8e4m3<64, 256>, 2>(in, out);
    case 7: return map<st_fp8e4m3<32, 256>, 2>(in, out);
    case 8: return map<st_fl<16, 64>, 2>(in, out);
    case 10: return map<st_fp8e4m3<16, 256, false>, 2>(in, out);
    case 11: return map<sv_bf<256>, -1>(in, out);
    case 12: return map<sv_bf<512>, -1>(in, out);
    case 13: return map<sv_fl<64>, -1>(in, out);
    case 14: return map<sv_fp8e4m3<48>, -1>(in, out);
    default: return -1;
    }
}
