// #31's TK reference: elementwise maps and reductions on register vectors and tiles (`rt_fl<16, 32>`,
// the spike's; `rt_fl<16, 64>`, attention's scores; `rt_fl<32, 32>`, two base-tile rows), through
// ThunderKittens itself. The Rust side (`oxide/crates/fixtures/src/maps.rs`) runs the same cases
// through the tiles crate, and the harness compares every output byte. Test-only: deleted with
// the vendored TK tree at the cutover (#15).
//
// Every case is one block of 4 warps. Each thread fills its registers straight from the input
// (the f32 words `X` and `Y` at its own offsets, warp `w`'s scalar `S[w]`), so a naive vector's
// unheld half slot holds data too, then runs every op of its case, each op's registers written
// to that op's region of `out` as whole 32-bit words (a reduction: its one value). A region an op
// does not run in stays the harness's 0xA5 bytes. The case list (its order and names) is mirrored
// by `maps.rs`'s, and the harness checks the names match.

#include "kittens.cuh"

using namespace kittens;

namespace {

constexpr int THREADS = 128;
// The input's regions, in f32 words.
constexpr int X = 0, Y = 4096, S = 8192;
// An op's region: room for 32 words per thread (an `rt_fl<16, 64>` or `rt_fl<32, 32>`).
constexpr int REGION = THREADS * 32;

// The op ids, `maps.rs`'s `op`.
enum {
    ZERO, ONE, POS_INFTY, NEG_INFTY, EXP, EXP2, ABS,
    ADD, SUB, MUL, DIV, MAX, MIN,
    ADD_S, SUB_S, MUL_S, DIV_S, MAX_S, MIN_S,
    APPLY, COPY_BF, COPY_FL, MUL_ADD,
    SUM, MAX_VAL, MIN_VAL, SUM_ONTO, MAX_ONTO, MIN_ONTO,
    ROW_MAP_SUB, ROW_MAP_MUL, ROW_MAP_FMA, ROW_SUM, ROW_MAX, ROW_SUM_ONTO, ROW_MAX_ONTO,
    OPS
};

template<typename T> __device__ inline uint32_t bits_of(const T &x) {
    if constexpr (sizeof(T) == 4) return *reinterpret_cast<const uint32_t *>(&x);
    else return *reinterpret_cast<const uint16_t *>(&x);
}
template<typename T> __device__ inline T of_bits(uint32_t b) {
    if constexpr (sizeof(T) == 4) return *reinterpret_cast<const T *>(&b);
    else { uint16_t h = uint16_t(b); return *reinterpret_cast<const T *>(&h); }
}

__device__ inline uint32_t *region(uint8_t *out, int op) {
    return reinterpret_cast<uint32_t *>(out) + op * REGION;
}
__device__ inline void put1(uint8_t *out, int op, float v) {
    region(out, op)[threadIdx.x] = bits_of(v);
}

// ---- naive vectors ----

template<typename RV> __device__ inline RV fill_rv(const uint8_t *in, int at) {
    const uint32_t *w = reinterpret_cast<const uint32_t *>(in) + at;
    RV r;
    for (int i = 0; i < RV::outer_dim; i++) r.data[i][0] = of_bits<typename RV::T>(w[threadIdx.x * RV::outer_dim + i]);
    return r;
}
template<typename RV> __device__ inline void put_rv(uint8_t *out, int op, const RV &r) {
    uint32_t *o = region(out, op);
    for (int i = 0; i < RV::outer_dim; i++) o[threadIdx.x * RV::outer_dim + i] = bits_of(r.data[i][0]);
}

template<int L>
__global__ void rv_fl_case(const uint8_t *in, uint8_t *out) {
    using RV = rv_fl<L>;
    const RV x = fill_rv<RV>(in, X), y = fill_rv<RV>(in, Y);
    const float s = reinterpret_cast<const float *>(in)[S + warpid()];
    RV r;
    warp::zero(r); put_rv(out, ZERO, r);
    warp::one(r); put_rv(out, ONE, r);
    warp::pos_infty(r); put_rv(out, POS_INFTY, r);
    warp::neg_infty(r); put_rv(out, NEG_INFTY, r);
    warp::exp(r, x); put_rv(out, EXP, r);
    warp::exp2(r, x); put_rv(out, EXP2, r);
    warp::abs(r, x); put_rv(out, ABS, r);
    warp::add(r, x, y); put_rv(out, ADD, r);
    warp::sub(r, x, y); put_rv(out, SUB, r);
    warp::mul(r, x, y); put_rv(out, MUL, r);
    warp::div(r, x, y); put_rv(out, DIV, r);
    warp::max(r, x, y); put_rv(out, MAX, r);
    warp::min(r, x, y); put_rv(out, MIN, r);
    warp::add(r, x, s); put_rv(out, ADD_S, r);
    warp::sub(r, x, s); put_rv(out, SUB_S, r);
    warp::mul(r, x, s); put_rv(out, MUL_S, r);
    warp::div(r, x, s); put_rv(out, DIV_S, r);
    warp::max(r, x, s); put_rv(out, MAX_S, r);
    warp::min(r, x, s); put_rv(out, MIN_S, r);
    r = x;
    warp::apply(r, r, [&](int i, float v) { return i % 3 == 0 ? v : float(i) - v; });
    put_rv(out, APPLY, r);
    rv_bf<L> b;
    warp::copy(b, x); put_rv(out, COPY_BF, b);
    warp::copy(r, b); put_rv(out, COPY_FL, r);
    // `y * y` is no other op's product, so nvcc's CSE never shares it (a shared product is
    // not contracted into an fma, a single-use one is).
    warp::mul(r, y, y);
    warp::add(r, r, x); put_rv(out, MUL_ADD, r);
    put1(out, SUM, warp::sum(x));
    put1(out, MAX_VAL, warp::max(x));
    put1(out, MIN_VAL, warp::min(x));
    // The out-parameter form: a returning `max(x, s)` is ambiguous with the elementwise map.
    float m;
    warp::sum(m, x, s); put1(out, SUM_ONTO, m);
    warp::max(m, x, s); put1(out, MAX_ONTO, m);
    warp::min(m, x, s); put1(out, MIN_ONTO, m);
}

template<int L>
__global__ void rv_int_case(const uint8_t *in, uint8_t *out) {
    using RV = rv<int, L>;
    const RV x = fill_rv<RV>(in, X), y = fill_rv<RV>(in, Y);
    const int s = reinterpret_cast<const int *>(in)[S + warpid()];
    RV r;
    warp::zero(r); put_rv(out, ZERO, r);
    warp::one(r); put_rv(out, ONE, r);
    warp::add(r, x, y); put_rv(out, ADD, r);
    warp::add(r, x, s); put_rv(out, ADD_S, r);
}

// ---- row-layout rt_fl tiles and their col_vecs ----

template<typename CV> __device__ inline CV fill_cv(const uint8_t *in, int at) {
    const float *w = reinterpret_cast<const float *>(in) + at + threadIdx.x * 2 * CV::outer_dim;
    CV v;
    for (int i = 0; i < CV::outer_dim; i++) {
        v.data[i][0].x = w[2 * i];
        v.data[i][0].y = w[2 * i + 1];
    }
    return v;
}
template<typename CV> __device__ inline void put_cv(uint8_t *out, int op, const CV &v) {
    uint32_t *o = region(out, op) + threadIdx.x * 2 * CV::outer_dim;
    for (int i = 0; i < CV::outer_dim; i++) {
        o[2 * i] = bits_of(v.data[i][0].x);
        o[2 * i + 1] = bits_of(v.data[i][0].y);
    }
}

// `cv` is `rv_fl<16 * TILES, ortho>`, a `rt_fl<16 * TILES, N>`'s col_vec.
template<int TILES>
__global__ void cv_case(const uint8_t *in, uint8_t *out) {
    using cv = col_vec<rt_fl<16 * TILES, 16>>;
    const cv x = fill_cv<cv>(in, X), y = fill_cv<cv>(in, Y);
    const float s = reinterpret_cast<const float *>(in)[S + warpid()];
    cv r;
    warp::zero(r); put_cv(out, ZERO, r);
    warp::one(r); put_cv(out, ONE, r);
    warp::pos_infty(r); put_cv(out, POS_INFTY, r);
    warp::neg_infty(r); put_cv(out, NEG_INFTY, r);
    warp::exp(r, x); put_cv(out, EXP, r);
    warp::exp2(r, x); put_cv(out, EXP2, r);
    warp::abs(r, x); put_cv(out, ABS, r);
    warp::add(r, x, y); put_cv(out, ADD, r);
    warp::sub(r, x, y); put_cv(out, SUB, r);
    warp::mul(r, x, y); put_cv(out, MUL, r);
    warp::div(r, x, y); put_cv(out, DIV, r);
    warp::max(r, x, y); put_cv(out, MAX, r);
    warp::min(r, x, y); put_cv(out, MIN, r);
    warp::add(r, x, s); put_cv(out, ADD_S, r);
    warp::sub(r, x, s); put_cv(out, SUB_S, r);
    warp::mul(r, x, s); put_cv(out, MUL_S, r);
    warp::div(r, x, s); put_cv(out, DIV_S, r);
    warp::max(r, x, s); put_cv(out, MAX_S, r);
    warp::min(r, x, s); put_cv(out, MIN_S, r);
    r = x;
    warp::apply(r, r, [&](int i, float v) { return i % 3 == 0 ? v : float(i) - v; });
    put_cv(out, APPLY, r);
    // `y * y` is no other op's product, so nvcc's CSE never shares it (a shared product is
    // not contracted into an fma, a single-use one is).
    warp::mul(r, y, y);
    warp::add(r, r, x); put_cv(out, MUL_ADD, r);
    put1(out, SUM, warp::sum(x));
    put1(out, MAX_VAL, warp::max(x));
    put1(out, MIN_VAL, warp::min(x));
    // The out-parameter form: a returning `max(x, s)` is ambiguous with the elementwise map.
    float m;
    warp::sum(m, x, s); put1(out, SUM_ONTO, m);
    warp::max(m, x, s); put1(out, MAX_ONTO, m);
    warp::min(m, x, s); put1(out, MIN_ONTO, m);
}

// A tile's words: base tile `(i, j)`'s `data[k]` at `((i * width + j) * 4 + k) * 2`, `.y` next.
template<typename RT> __device__ inline RT fill_rt(const uint8_t *in, int at) {
    const float *w = reinterpret_cast<const float *>(in) + at + threadIdx.x * RT::height * RT::width * 8;
    RT t;
    for (int i = 0; i < RT::height; i++)
        for (int j = 0; j < RT::width; j++)
            for (int k = 0; k < 4; k++) {
                t.tiles[i][j].data[k].x = w[((i * RT::width + j) * 4 + k) * 2];
                t.tiles[i][j].data[k].y = w[((i * RT::width + j) * 4 + k) * 2 + 1];
            }
    return t;
}
template<typename RT> __device__ inline void put_rt(uint8_t *out, int op, const RT &t) {
    uint32_t *o = region(out, op) + threadIdx.x * RT::height * RT::width * 8;
    for (int i = 0; i < RT::height; i++)
        for (int j = 0; j < RT::width; j++)
            for (int k = 0; k < 4; k++) {
                o[((i * RT::width + j) * 4 + k) * 2] = bits_of(t.tiles[i][j].data[k].x);
                o[((i * RT::width + j) * 4 + k) * 2 + 1] = bits_of(t.tiles[i][j].data[k].y);
            }
}

template<int ROWS, int COLS>
__global__ void rt_case(const uint8_t *in, uint8_t *out) {
    using tile = rt_fl<ROWS, COLS>;
    using cv = col_vec<tile>;
    const tile x = fill_rt<tile>(in, X), y = fill_rt<tile>(in, Y);
    const cv v = fill_cv<cv>(in, Y + 2048);
    const float s = reinterpret_cast<const float *>(in)[S + warpid()];
    tile r;
    warp::zero(r); put_rt(out, ZERO, r);
    warp::one(r); put_rt(out, ONE, r);
    warp::pos_infty(r); put_rt(out, POS_INFTY, r);
    warp::neg_infty(r); put_rt(out, NEG_INFTY, r);
    warp::exp(r, x); put_rt(out, EXP, r);
    warp::exp2(r, x); put_rt(out, EXP2, r);
    warp::abs(r, x); put_rt(out, ABS, r);
    warp::add(r, x, y); put_rt(out, ADD, r);
    warp::sub(r, x, y); put_rt(out, SUB, r);
    warp::mul(r, x, y); put_rt(out, MUL, r);
    warp::div(r, x, y); put_rt(out, DIV, r);
    warp::max(r, x, y); put_rt(out, MAX, r);
    warp::min(r, x, y); put_rt(out, MIN, r);
    warp::add(r, x, s); put_rt(out, ADD_S, r);
    warp::sub(r, x, s); put_rt(out, SUB_S, r);
    warp::mul(r, x, s); put_rt(out, MUL_S, r);
    warp::div(r, x, s); put_rt(out, DIV_S, r);
    warp::max(r, x, s); put_rt(out, MAX_S, r);
    warp::min(r, x, s); put_rt(out, MIN_S, r);
    r = x;
    warp::apply(r, r, [&](int row, int col, float e) {
        return (row + col) % 3 == 0 ? e : float(row * COLS + col) - e;
    });
    put_rt(out, APPLY, r);
    // `y * y` is no other op's product, so nvcc's CSE never shares it (a shared product is
    // not contracted into an fma, a single-use one is).
    warp::mul(r, y, y);
    warp::add(r, r, x); put_rt(out, MUL_ADD, r);
    warp::row_map<base_ops::sub>(r, x, v); put_rt(out, ROW_MAP_SUB, r);
    warp::row_map<base_ops::mul>(r, x, v); put_rt(out, ROW_MAP_MUL, r);
    warp::row_map<base_ops::fma_AxCtB>(r, y, x, v); put_rt(out, ROW_MAP_FMA, r);
    cv a;
    warp::row_sum(a, x); put_cv(out, ROW_SUM, a);
    warp::row_max(a, x); put_cv(out, ROW_MAX, a);
    warp::row_sum(a, x, v); put_cv(out, ROW_SUM_ONTO, a);
    warp::row_max(a, x, v); put_cv(out, ROW_MAX_ONTO, a);
}

constexpr int CASES = 10;
const char *NAMES[CASES] = {
    "rv_fl_16", "rv_fl_48", "rv_fl_256", "rv_int_48", "rv_int_128", "cv_fl", "cv_fl_32",
    "rt_fl_16x32", "rt_fl_16x64", "rt_fl_32x32",
};

}  // namespace

extern "C" int tkfix_maps_cases() { return CASES; }
extern "C" const char *tkfix_maps_name(int i) { return i >= 0 && i < CASES ? NAMES[i] : nullptr; }

template<typename K> int launch(K k, const void *in, void *out, cudaStream_t s) {
    k<<<1, THREADS, 0, s>>>((const uint8_t *)in, (uint8_t *)out);
    return int(cudaGetLastError());
}

// Case `i` into `out` (`OPS` regions of `REGION` words; the harness sizes and prefills it).
extern "C" int tkfix_maps_run(int i, const void *in, void *out, cudaStream_t s) {
    switch (i) {
    case 0: return launch(rv_fl_case<16>, in, out, s);
    case 1: return launch(rv_fl_case<48>, in, out, s);
    case 2: return launch(rv_fl_case<256>, in, out, s);
    case 3: return launch(rv_int_case<48>, in, out, s);
    case 4: return launch(rv_int_case<128>, in, out, s);
    case 5: return launch(cv_case<1>, in, out, s);
    case 6: return launch(cv_case<2>, in, out, s);
    case 7: return launch(rt_case<16, 32>, in, out, s);
    case 8: return launch(rt_case<16, 64>, in, out, s);
    case 9: return launch(rt_case<32, 32>, in, out, s);
    default: return -1;
    }
}
