// #49's TK reference: the shared vectors' descriptor-free moves to and from global memory
// (`ops/group/memory/vec/global_to_shared.cuh`) through ThunderKittens itself. The Rust side
// (`oxide/crates/fixtures/src/sv_gl.rs`) runs the same cases through the tiles crate, and the harness
// compares every output byte. Test-only: deleted with the vendored TK tree at the cutover (#15).
//
// Every case is one block of 4 warps over 32 KiB of dynamic shared memory. A warp case: warp `w`'s
// shared vector, 0xA5 bytes, is loaded from row `w`, vector column 1, of a `[ROWS, COLS]` view of
// the input; its every byte (padding included) is written to `out`'s head at `w * sizeof(SV)`;
// it is stored to row `w`, vector column 2, of a view of `out + HEAD` (prefilled by the harness).
// A warpgroup case does the same with one vector and the four warps: row 1, column 1 in, row 2,
// column 1 out. A zero case (`Z`, #53) zeroes the warp's vector (`ops/group/shared/vec/maps.cuh`'s
// `zero`) between the load and the dump, so the dump shows the zeroed length and the untouched
// padding. The case list (its order and names) is mirrored by `sv_gl.rs`'s, and the harness checks
// the names match.

#include "kittens.cuh"

using namespace kittens;

namespace {

constexpr int SMEM = 32 * 1024;
constexpr int HEAD = 16 * 1024;
constexpr int ROWS = 4, COLS = 2048;

template<typename U> using view = gl<U, 1, 1, -1, -1>;

// `a`'s words, 0xA5 bytes, by `n` threads from thread `t`.
template<typename SV> __device__ inline void poison(SV &a, int t, int n) {
    uint32_t *raw = reinterpret_cast<uint32_t *>(&a.data[0]);
    for (int j = t; j < int(sizeof(SV) / 4); j += n) raw[j] = 0xA5A5A5A5u;
}
// `a`'s words to `out`'s head at `w * sizeof(SV)`, by `n` threads from thread `t`.
template<typename SV> __device__ inline void dump(const SV &a, uint8_t *out, int w, int t, int n) {
    const uint32_t *raw = reinterpret_cast<const uint32_t *>(&a.data[0]);
    uint32_t *o = reinterpret_cast<uint32_t *>(out) + w * int(sizeof(SV) / 4);
    for (int j = t; j < int(sizeof(SV) / 4); j += n) o[j] = raw[j];
}

template<typename U, int L, bool WG, bool Z = false>
__global__ void sv_gl(const __grid_constant__ view<U> src, const __grid_constant__ view<U> dst,
                      uint8_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    using SV = sv<U, L>;
    SV(&a)[4] = al.allocate<SV, 4>();
    if constexpr (WG) {
        poison(a[0], threadIdx.x, 128);
        __syncthreads();
        warpgroup::load(a[0], src, {0, 0, 1, 1});
        __syncthreads();
        dump(a[0], out, 0, threadIdx.x, 128);
        warpgroup::store(dst, a[0], {0, 0, 2, 1});
    } else {
        const int w = warpid();
        poison(a[w], laneid(), 32);
        __syncwarp();
        warp::load(a[w], src, {0, 0, w, 1});
        __syncwarp();
        if constexpr (Z) {
            warp::zero(a[w]);
            __syncwarp();
        }
        dump(a[w], out, w, laneid(), 32);
        warp::store(dst, a[w], {0, 0, w, 2});
    }
}

constexpr int CASES = 16;
const char *NAMES[CASES] = {
    "int_256", "int_128", "int_80", "fl_16", "fl_512", "bf_48", "bf_512", "fp8_512", "fp8_48",
    "wg_fl_512", "wg_int_128", "zero_int_256", "zero_int_80", "zero_fl_16", "zero_bf_2048",
    "zero_fp8_4096",
};

}  // namespace

extern "C" int tkfix_sv_gl_cases() { return CASES; }
extern "C" const char *tkfix_sv_gl_name(int i) { return i >= 0 && i < CASES ? NAMES[i] : nullptr; }

// A case's views, built on the host (a `gl` is constructed there), of `in` and `out + HEAD`.
template<typename U, typename K> int launch(K k, const void *in, void *out, cudaStream_t s) {
    view<U> src{(U *)in, nullptr, nullptr, ROWS, COLS};
    view<U> dst{(U *)((uint8_t *)out + HEAD), nullptr, nullptr, ROWS, COLS};
    if (cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); e != cudaSuccess) return int(e);
    k<<<1, 128, SMEM, s>>>(src, dst, (uint8_t *)out);
    return int(cudaGetLastError());
}

// Case `i` into `out` (`HEAD` plus a `[ROWS, COLS]` f32 view; the harness sizes and prefills it).
extern "C" int tkfix_sv_gl_run(int i, const void *in, void *out, cudaStream_t s) {
    switch (i) {
    case 0: return launch<int>(sv_gl<int, 256, false>, in, out, s);
    case 1: return launch<int>(sv_gl<int, 128, false>, in, out, s);
    case 2: return launch<int>(sv_gl<int, 80, false>, in, out, s);
    case 3: return launch<float>(sv_gl<float, 16, false>, in, out, s);
    case 4: return launch<float>(sv_gl<float, 512, false>, in, out, s);
    case 5: return launch<bf16>(sv_gl<bf16, 48, false>, in, out, s);
    case 6: return launch<bf16>(sv_gl<bf16, 512, false>, in, out, s);
    case 7: return launch<fp8e4m3>(sv_gl<fp8e4m3, 512, false>, in, out, s);
    case 8: return launch<fp8e4m3>(sv_gl<fp8e4m3, 48, false>, in, out, s);
    case 9: return launch<float>(sv_gl<float, 512, true>, in, out, s);
    case 10: return launch<int>(sv_gl<int, 128, true>, in, out, s);
    case 11: return launch<int>(sv_gl<int, 256, false, true>, in, out, s);
    case 12: return launch<int>(sv_gl<int, 80, false, true>, in, out, s);
    case 13: return launch<float>(sv_gl<float, 16, false, true>, in, out, s);
    case 14: return launch<bf16>(sv_gl<bf16, 2048, false, true>, in, out, s);
    case 15: return launch<fp8e4m3>(sv_gl<fp8e4m3, 4096, false, true>, in, out, s);
    default: return -1;
    }
}
