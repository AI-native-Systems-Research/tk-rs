// #33's TK reference: row and column broadcasts on register tiles (`sub_row`, `mul_row`,
// `div_row` over a tile's `col_vec`; `mul_col`, `broadcast_col` over its `row_vec`), through
// ThunderKittens itself, at every live shape class. The Rust side
// (`oxide/crates/fixtures/src/broadcasts.rs`) runs the same cases through the tiles crate, and the
// harness compares every output byte. Test-only: deleted with the vendored TK tree at the cutover
// (#15).
//
// Every case is one block of 4 warps over one op and one `rt_fl<R, C>`. Each thread fills its
// tile's registers and its vector's straight from the input (the u32 words at `T_AT` and `V_AT`,
// thread t's at `t·N`), runs the op in place (`op(x, x, v)`, the live kernels' form), and writes
// the tile's every register word at `out[t·N ..]`. Every dump is whole u32 words (`types.cu` says
// why). The case list (its order and names) is mirrored by `broadcasts.rs`'s, and the harness
// checks the names match.

#include "kittens.cuh"

using namespace kittens;

namespace {

constexpr int THREADS = 128;
// The input's regions, in words.
constexpr int T_AT = 0, V_AT = 16384;

// The op ids, `broadcasts.rs`'s.
enum { SUB_ROW, MUL_ROW, DIV_ROW, MUL_COL, BROADCAST_COL };

// A register type's words, thread by thread: thread t's at `w[t·N ..]`.
template<typename R> __device__ inline void fill(R &r, const uint32_t *w) {
    constexpr int N = sizeof(R) / 4;
    uint32_t *p = reinterpret_cast<uint32_t *>(&r);
#pragma unroll
    for (int k = 0; k < N; k++) p[k] = w[threadIdx.x * N + k];
}
template<typename R> __device__ inline void dump(const R &r, uint32_t *out) {
    constexpr int N = sizeof(R) / 4;
    const uint32_t *p = reinterpret_cast<const uint32_t *>(&r);
#pragma unroll
    for (int k = 0; k < N; k++) out[threadIdx.x * N + k] = p[k];
}

template<int OP, int R, int C> __global__ void bcast(const uint32_t *in, uint32_t *out) {
    using RT = rt_fl<R, C>;
    RT x;
    fill(x, in + T_AT);
    if constexpr (OP == SUB_ROW || OP == MUL_ROW || OP == DIV_ROW) {
        typename RT::col_vec v;
        fill(v, in + V_AT);
        if constexpr (OP == SUB_ROW) warp::sub_row(x, x, v);
        else if constexpr (OP == MUL_ROW) warp::mul_row(x, x, v);
        else warp::div_row(x, x, v);
    } else {
        typename RT::row_vec v;
        fill(v, in + V_AT);
        if constexpr (OP == MUL_COL) warp::mul_col(x, x, v);
        else warp::broadcast_col(x, v);
    }
    dump(x, out);
}

using kernel_t = void (*)(const uint32_t *, uint32_t *);

struct case_t {
    const char *name;
    kernel_t k;
};

#define SHAPES(OP, op)                                                                       \
    {#op "_16x32", bcast<OP, 16, 32>}, {#op "_16x64", bcast<OP, 16, 64>},                    \
    {#op "_32x64", bcast<OP, 32, 64>}, {#op "_16x256", bcast<OP, 16, 256>}

const case_t CASES_[] = {
    SHAPES(SUB_ROW, sub_row), SHAPES(MUL_ROW, mul_row), SHAPES(DIV_ROW, div_row),
    SHAPES(MUL_COL, mul_col), SHAPES(BROADCAST_COL, broadcast_col),
};
constexpr int CASES = sizeof(CASES_) / sizeof(CASES_[0]);

}  // namespace

extern "C" int tkfix_broadcasts_cases() { return CASES; }
extern "C" const char *tkfix_broadcasts_name(int i) { return i >= 0 && i < CASES ? CASES_[i].name : nullptr; }

// Case `i` from `in`'s words into `out` (the harness sizes and prefills it).
extern "C" int tkfix_broadcasts_run(int i, const void *in, void *out, cudaStream_t s) {
    if (i < 0 || i >= CASES) return -1;
    CASES_[i].k<<<1, THREADS, 0, s>>>((const uint32_t *)in, (uint32_t *)out);
    return int(cudaGetLastError());
}
