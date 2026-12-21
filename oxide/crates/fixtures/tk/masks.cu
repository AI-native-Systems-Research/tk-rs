// #37's TK reference: the attention masks (`warp::tril`, `triu`, `right_fill`, `left_fill`,
// `lower_fill`) through ThunderKittens itself, on the live tiles (`rt_fl<16, 64>`, the scores;
// `rt_bf<16, 64>`, the widen's chunk) and on `rt_fl<32, 32>` / `rt_bf<32, 32>` (two rows of base
// tiles). The Rust side (`oxide/crates/fixtures/src/masks.rs`) runs the same cases through the
// tiles crate, and the harness compares every output byte. Test-only: deleted with the vendored TK
// tree at the cutover (#15).
//
// Every case is one block of 4 warps. Each thread fills its tile's words straight from `in` (its
// own `N` words at `threadIdx.x · N`), then for each of the `PARAMS` indices at `in + PARAM_AT`
// (read at run time, so no mask is folded) and each of two fill values, masks a copy in place
// (`mask(d, d, p, v)`, as the kernels call it) and dumps its words to that (index, value)'s region
// of `out`, whole 32-bit words.

#include "kittens.cuh"

using namespace kittens;

namespace {

constexpr int THREADS = 128;
constexpr int PARAMS = 24;
// Where the indices start in `in`, in words (past the largest tile's words for every thread).
constexpr int PARAM_AT = THREADS * 32;
// One (index, value) region: the largest tile's words for every thread.
constexpr int REGION = THREADS * 32;

enum { TRIL, TRIU, RIGHT_FILL, LEFT_FILL, LOWER_FILL };

// The two fill values: the kernels' (`-inf` on the scores, `+0` on the widen) and the other dtype's.
template<typename T> __device__ inline T fill_value(int v);
template<> __device__ inline float fill_value<float>(int v) {
    return v == 0 ? base_types::constants<float>::neg_infty() : -0.0f;
}
template<> __device__ inline bf16 fill_value<bf16>(int v) {
    return v == 0 ? base_types::constants<bf16>::zero() : base_types::constants<bf16>::neg_infty();
}

template<int OP, typename RT, typename T> __device__ inline void mask(RT &d, int p, const T &v) {
    if constexpr (OP == TRIL) warp::tril(d, d, p, v);
    else if constexpr (OP == TRIU) warp::triu(d, d, p, v);
    else if constexpr (OP == RIGHT_FILL) warp::right_fill(d, d, p, v);
    else if constexpr (OP == LEFT_FILL) warp::left_fill(d, d, p, v);
    else warp::lower_fill(d, d, p, v);
}

template<int OP, typename RT> __global__ void mask_case(const uint32_t *in, uint32_t *out) {
    using T = typename base_types::packing<typename RT::dtype>::unpacked_type;
    constexpr int N = sizeof(RT) / 4;
    RT x;
    uint32_t *xw = reinterpret_cast<uint32_t *>(&x);
#pragma unroll
    for (int k = 0; k < N; k++) xw[k] = in[threadIdx.x * N + k];
    const int *params = reinterpret_cast<const int *>(in + PARAM_AT);
    for (int p = 0; p < PARAMS; p++) {
#pragma unroll
        for (int v = 0; v < 2; v++) {
            RT d = x;
            mask<OP>(d, params[p], fill_value<T>(v));
            const uint32_t *dw = reinterpret_cast<const uint32_t *>(&d);
            uint32_t *o = out + (p * 2 + v) * REGION + threadIdx.x * N;
#pragma unroll
            for (int k = 0; k < N; k++) o[k] = dw[k];
        }
    }
}

using kernel_t = void (*)(const uint32_t *, uint32_t *);

struct case_t {
    const char *name;
    kernel_t k;
};

#define CASES_OF(OP, op)                                                    \
    {"fl_16x64_" op, mask_case<OP, rt_fl<16, 64>>},                         \
    {"fl_32x32_" op, mask_case<OP, rt_fl<32, 32>>},                         \
    {"bf_16x64_" op, mask_case<OP, rt_bf<16, 64>>},                         \
    {"bf_32x32_" op, mask_case<OP, rt_bf<32, 32>>}

const case_t CASES_[] = {
    CASES_OF(TRIL, "tril"),
    CASES_OF(TRIU, "triu"),
    CASES_OF(RIGHT_FILL, "right_fill"),
    CASES_OF(LEFT_FILL, "left_fill"),
    CASES_OF(LOWER_FILL, "lower_fill"),
};
constexpr int CASES = sizeof(CASES_) / sizeof(CASES_[0]);

} // namespace

extern "C" int tkfix_masks_cases() { return CASES; }
extern "C" const char *tkfix_masks_name(int i) { return i >= 0 && i < CASES ? CASES_[i].name : nullptr; }

// Case `i`: `in` the tile words and the indices, `out` `2 · PARAMS` regions.
extern "C" int tkfix_masks_run(int i, const void *in, void *out, cudaStream_t s) {
    if (i < 0 || i >= CASES) return -1;
    CASES_[i].k<<<1, THREADS, 0, s>>>((const uint32_t *)in, (uint32_t *)out);
    return cudaGetLastError();
}
