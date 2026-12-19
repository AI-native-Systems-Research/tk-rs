// #30's TK reference: register vectors and their moves through ThunderKittens itself. The Rust side
// (`oxide/crates/fixtures/src/rv.rs`) runs the same cases through the tiles crate, and the harness
// compares every output byte. Test-only: deleted with the vendored TK tree at the cutover (#15).
//
// Every case is one block of 4 warps over 32 KiB of dynamic shared memory, each warp on its own
// coordinates (row `w` of a `[ROWS, COLS]` view of the input). A register vector starts as a
// sentinel per thread and slot, is moved in, and every thread writes all its slots to `out`'s head
// as whole 32-bit words (a slot no lane loads shows its sentinel); the vector is then moved out,
// to a view of `out + HEAD` (prefilled by the harness) or to a shared vector prefilled with
// 0xA5 bytes, whose every byte (padding included) is written past `HEAD`. The case list (its
// order and names) is mirrored by `rv.rs`'s, and the harness checks the names match.

#include "kittens.cuh"

using namespace kittens;

constexpr int SMEM = 32 * 1024;
constexpr int HEAD = 16 * 1024;
constexpr int ROWS = 4, COLS = 2048;

// A register element's bits as one word (a bf16 zero-extended), and back.
template<typename T> __device__ inline uint32_t bits_of(const T &x) {
    if constexpr (sizeof(T) == 4) return *reinterpret_cast<const uint32_t *>(&x);
    else return *reinterpret_cast<const uint16_t *>(&x);
}
template<typename T> __device__ inline void put_bits(T &x, uint32_t b) {
    if constexpr (sizeof(T) == 4) *reinterpret_cast<uint32_t *>(&x) = b;
    else *reinterpret_cast<uint16_t *>(&x) = uint16_t(b);
}
// Thread `tid`'s slot `i` before a load.
template<typename T> __device__ inline uint32_t sentinel(int tid, int i) {
    if constexpr (sizeof(T) == 4) return 0xFFA50000u | (uint32_t(tid) << 8) | uint32_t(i);
    else return (0xA5A5u ^ uint32_t(tid * 16 + i)) & 0xFFFFu;
}

template<typename RV> __device__ inline void prefill(RV &r) {
    for (int i = 0; i < RV::outer_dim; i++) put_bits(r.data[i][0], sentinel<typename RV::T>(threadIdx.x, i));
}
template<typename RV> __device__ inline void dump(const RV &r, uint8_t *out) {
    uint32_t *o = reinterpret_cast<uint32_t *>(out);
    for (int i = 0; i < RV::outer_dim; i++) o[threadIdx.x * RV::outer_dim + i] = bits_of(r.data[i][0]);
}

template<typename U> using view = gl<U, 1, 1, -1, -1>;

// A naive vector from row `w` of a `Uin` view (vector column 1), then to row `w` of a `Uout` view
// of `out + HEAD` (vector column 2).
template<typename T, int L, typename Uin, typename Uout>
__global__ void gl_rt(const __grid_constant__ view<Uin> src, const __grid_constant__ view<Uout> dst,
                      uint8_t *out) {
    const int w = warpid();
    rv<T, L> r;
    prefill(r);
    warp::load(r, src, {0, 0, w, 1});
    dump(r, out);
    warp::store(dst, r, {0, 0, w, 2});
}

// Warp `w`'s shared vector `a` from row `w` of the input, its `b` 0xA5 bytes; `a` into a naive
// vector, that into `b`, then `b`'s bytes past `HEAD`.
template<typename SV> __device__ inline void fill(SV &a, const uint8_t *in, int w) {
    using U = typename SV::dtype;
    const U *src = reinterpret_cast<const U *>(in) + w * COLS;
    for (int i = laneid(); i < SV::length; i += 32) a.data[i] = src[i];
}
template<typename SV> __device__ inline void poison(SV &b) {
    uint32_t *raw = reinterpret_cast<uint32_t *>(&b.data[0]);
    for (int j = laneid(); j < int(sizeof(SV) / 4); j += 32) raw[j] = 0xA5A5A5A5u;
}
template<typename SV> __device__ inline void dump_sv(const SV &b, uint8_t *out, int w) {
    const uint32_t *raw = reinterpret_cast<const uint32_t *>(&b.data[0]);
    uint32_t *o = reinterpret_cast<uint32_t *>(out + HEAD) + w * int(sizeof(SV) / 4);
    for (int j = laneid(); j < int(sizeof(SV) / 4); j += 32) o[j] = raw[j];
}

template<typename T, int L, typename U>
__global__ void sv_rt(const uint8_t *in, uint8_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    using SV = sv<U, L>;
    SV(&a)[4] = al.allocate<SV, 4>();
    SV(&b)[4] = al.allocate<SV, 4>();
    const int w = warpid();
    fill(a[w], in, w);
    poison(b[w]);
    __syncwarp();
    rv<T, L> r;
    prefill(r);
    warp::load(r, a[w]);
    dump(r, out);
    warp::store(b[w], r);
    __syncwarp();
    dump_sv(b[w], out, w);
}

// `warp::copy` of warp `w`'s `sv_bf<L>` into its `sv_fp8e4m3<L>`.
template<int L>
__global__ void sv_copy(const uint8_t *in, uint8_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    sv_bf<L>(&a)[4] = al.allocate<sv_bf<L>, 4>();
    sv_fp8e4m3<L>(&b)[4] = al.allocate<sv_fp8e4m3<L>, 4>();
    const int w = warpid();
    fill(a[w], in, w);
    poison(b[w]);
    __syncwarp();
    warp::copy(b[w], a[w]);
    __syncwarp();
    dump_sv(b[w], out, w);
}

using cv = col_vec<rt_fl<16, 32>>;

__device__ inline void prefill_cv(cv &v) {
    put_bits(v.data[0][0].x, sentinel<float>(threadIdx.x, 0));
    put_bits(v.data[0][0].y, sentinel<float>(threadIdx.x, 1));
}
__device__ inline void dump_cv(const cv &v, uint8_t *out) {
    uint32_t *o = reinterpret_cast<uint32_t *>(out);
    o[threadIdx.x * 2] = bits_of(v.data[0][0].x);
    o[threadIdx.x * 2 + 1] = bits_of(v.data[0][0].y);
}

// A col_vec from a `Uin` view (warp `w`: row `w`, vector column 5; the warpgroup: row 1, group
// column 3), then by each warp to row `w`, vector column 7, of a `Uout` view of `out + HEAD`.
template<typename Uin, typename Uout, bool WG>
__global__ void cv_gl(const __grid_constant__ view<Uin> src, const __grid_constant__ view<Uout> dst,
                      uint8_t *out) {
    const int w = warpid();
    cv v;
    prefill_cv(v);
    if constexpr (WG) warpgroup::load(v, src, {0, 0, 1, 3});
    else warp::load(v, src, {0, 0, w, 5});
    dump_cv(v, out);
    warp::store(dst, v, {0, 0, w, 7});
}

// A col_vec from warp `w`'s `sv_fl<16>`, or the warpgroup's `sv_fl<64>` (row 0 of the input).
template<bool WG>
__global__ void cv_sv(const uint8_t *in, uint8_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    const int w = warpid();
    cv v;
    prefill_cv(v);
    if constexpr (WG) {
        sv_fl<64> &a = al.allocate<sv_fl<64>>();
        const float *src = reinterpret_cast<const float *>(in);
        if (threadIdx.x < 64) a.data[threadIdx.x] = src[threadIdx.x];
        __syncthreads();
        warpgroup::load(v, a);
    } else {
        sv_fl<16>(&a)[4] = al.allocate<sv_fl<16>, 4>();
        fill(a[w], in, w);
        __syncwarp();
        warp::load(v, a[w]);
    }
    dump_cv(v, out);
}

constexpr int CASES = 24;
const char *NAMES[CASES] = {
    "gl_fl_bf_256", "gl_fl_bf_48", "gl_fl_fl_16", "gl_fl_fl_512", "gl_fl_fp8_256", "gl_fl_fp8_48",
    "gl_bf_bf_32", "gl_int_128", "gl_int_80",
    "sv_fl_bf_256", "sv_fl_bf_48", "sv_fl_fl_16", "sv_fl_fl_128", "sv_int_48",
    "copy_fp8_bf_256", "copy_fp8_bf_512", "copy_fp8_bf_48",
    "cv_gl_fl_fl", "cv_gl_fl_bf", "cv_gl_bf_fl", "cv_gl_bf_bf", "cv_wg_gl_fl",
    "cv_sv_fl", "cv_wg_sv_fl",
};

extern "C" int tkfix_rv_cases() { return CASES; }
extern "C" const char *tkfix_rv_name(int i) { return i >= 0 && i < CASES ? NAMES[i] : nullptr; }

template<typename K> int launch(K k, const void *in, void *out, cudaStream_t s) {
    if (cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); e != cudaSuccess) return int(e);
    k<<<1, 128, SMEM, s>>>((const uint8_t *)in, (uint8_t *)out);
    return int(cudaGetLastError());
}

// A `gl` case: its views built on the host (a `gl` is constructed there), of `in` and `out + HEAD`.
template<typename Uin, typename Uout, typename K> int launch_gl(K k, const void *in, void *out, cudaStream_t s) {
    view<Uin> src{(Uin *)in, nullptr, nullptr, ROWS, COLS};
    view<Uout> dst{(Uout *)((uint8_t *)out + HEAD), nullptr, nullptr, ROWS, COLS};
    if (cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); e != cudaSuccess) return int(e);
    k<<<1, 128, SMEM, s>>>(src, dst, (uint8_t *)out);
    return int(cudaGetLastError());
}

// Case `i` into `out` (`HEAD` plus a `[ROWS, COLS]` f32 view; the harness sizes and prefills it).
extern "C" int tkfix_rv_run(int i, const void *in, void *out, cudaStream_t s) {
    switch (i) {
    case 0: return launch_gl<bf16, bf16>(gl_rt<float, 256, bf16, bf16>, in, out, s);
    case 1: return launch_gl<bf16, bf16>(gl_rt<float, 48, bf16, bf16>, in, out, s);
    case 2: return launch_gl<float, float>(gl_rt<float, 16, float, float>, in, out, s);
    case 3: return launch_gl<float, float>(gl_rt<float, 512, float, float>, in, out, s);
    case 4: return launch_gl<float, fp8e4m3>(gl_rt<float, 256, float, fp8e4m3>, in, out, s);
    case 5: return launch_gl<float, fp8e4m3>(gl_rt<float, 48, float, fp8e4m3>, in, out, s);
    case 6: return launch_gl<bf16, bf16>(gl_rt<bf16, 32, bf16, bf16>, in, out, s);
    case 7: return launch_gl<int, int>(gl_rt<int, 128, int, int>, in, out, s);
    case 8: return launch_gl<int, int>(gl_rt<int, 80, int, int>, in, out, s);
    case 9: return launch(sv_rt<float, 256, bf16>, in, out, s);
    case 10: return launch(sv_rt<float, 48, bf16>, in, out, s);
    case 11: return launch(sv_rt<float, 16, float>, in, out, s);
    case 12: return launch(sv_rt<float, 128, float>, in, out, s);
    case 13: return launch(sv_rt<int, 48, int>, in, out, s);
    case 14: return launch(sv_copy<256>, in, out, s);
    case 15: return launch(sv_copy<512>, in, out, s);
    case 16: return launch(sv_copy<48>, in, out, s);
    case 17: return launch_gl<float, float>(cv_gl<float, float, false>, in, out, s);
    case 18: return launch_gl<float, bf16>(cv_gl<float, bf16, false>, in, out, s);
    case 19: return launch_gl<bf16, float>(cv_gl<bf16, float, false>, in, out, s);
    case 20: return launch_gl<bf16, bf16>(cv_gl<bf16, bf16, false>, in, out, s);
    case 21: return launch_gl<float, float>(cv_gl<float, float, true>, in, out, s);
    case 22: return launch(cv_sv<false>, in, out, s);
    case 23: return launch(cv_sv<true>, in, out, s);
    default: return -1;
    }
}
