// #28's TK reference: the types core through ThunderKittens itself, one case per shape and mode.
// The Rust side (`oxide/crates/fixtures/src/types.rs`) runs the same cases through the tiles crate,
// and the harness compares every output byte. Test-only: deleted with the vendored TK tree at the
// cutover (#15).
//
// Every case is one block of 128 threads over 40 KiB of dynamic shared memory; thread 0 does the
// writes, in order, so the result is the layout's alone. The case list (its order and names) is
// mirrored by `types.rs`'s, and the harness checks the names match.

#include "kittens.cuh"

using namespace kittens;

constexpr int SMEM = 40 * 1024;
constexpr int CHUNKS = 8; // descriptor chunks recorded per major

__device__ inline uint32_t shared_of(const void *p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// The tile written element by element from `in` (row-major, `sizeof(T)` bytes each), then its raw
// bytes; for a swizzled tile, then the K-major and MN-major descriptors (base, chunks 0..8) and
// the tile's shared offset, so the harness compares descriptors relative to it.
template<typename ST>
__global__ void st_layout(const uint8_t *in, uint8_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    ST &t = al.allocate<ST>();
    if (threadIdx.x != 0) return;
    using T = typename ST::dtype;
    uint8_t *raw = reinterpret_cast<uint8_t *>(&t.data[0]);
    for (int i = 0; i < (int)sizeof(ST); i++) raw[i] = 0;
    for (int r = 0; r < ST::rows; r++)
        for (int c = 0; c < ST::cols; c++) {
            uint8_t *e = reinterpret_cast<uint8_t *>(&t[int2{r, c}]);
            for (int b = 0; b < (int)sizeof(T); b++) e[b] = in[(r * ST::cols + c) * sizeof(T) + b];
        }
    for (int i = 0; i < (int)sizeof(ST); i++) out[i] = raw[i];
    uint64_t *d = reinterpret_cast<uint64_t *>(out + sizeof(ST));
    if constexpr (ST::swizzle) {
        st_descriptor<ST, 0> k(t);
        st_descriptor<ST, 1> mn(t);
        d[0] = k.base_desc;
        for (int i = 0; i < CHUNKS; i++) d[1 + i] = k.chunk_descriptor(i);
        d[1 + CHUNKS] = mn.base_desc;
        for (int i = 0; i < CHUNKS; i++) d[2 + CHUNKS + i] = mn.chunk_descriptor(i);
    }
    d[2 + 2 * CHUNKS] = shared_of(&t.data[0]);
}

// Each `SR × SC` block of the parent, row-major, written through its subtile view with a pattern
// of (block, r, c), last writer wins; then the parent's raw bytes.
template<typename ST, int SR, int SC>
__global__ void st_subtiles(uint8_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    ST &t = al.allocate<ST>();
    if (threadIdx.x != 0) return;
    using T = typename ST::dtype;
    uint8_t *raw = reinterpret_cast<uint8_t *>(&t.data[0]);
    for (int i = 0; i < (int)sizeof(ST); i++) raw[i] = 0;
    int blk = 0;
    for (int rr = 0; rr < ST::rows / SR; rr++)
        for (int cc = 0; cc < ST::cols / SC; cc++, blk++) {
            auto s = t.template subtile<SR, SC>(int2{rr, cc});
            for (int r = 0; r < SR; r++)
                for (int c = 0; c < SC; c++) {
                    uint32_t v = (uint32_t)blk * 0x01000193u ^ (uint32_t)r * 0x9E37u ^ (uint32_t)c * 0x85EBu;
                    uint8_t *e = reinterpret_cast<uint8_t *>(&s[int2{r, c}]);
                    for (int b = 0; b < (int)sizeof(T); b++) e[b] = (uint8_t)(v >> (8 * b));
                }
        }
    for (int i = 0; i < (int)sizeof(ST); i++) out[i] = raw[i];
}

// Element i written with a pattern, then element 0 of each `SL`-element subvec overwritten; then
// the vector's raw bytes (its 128-byte-rounded storage).
template<typename SV, int SL>
__global__ void sv_layout(uint8_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    SV &v = al.allocate<SV>();
    if (threadIdx.x != 0) return;
    using T = typename SV::dtype;
    uint8_t *raw = reinterpret_cast<uint8_t *>(&v.data[0]);
    for (int i = 0; i < (int)sizeof(SV); i++) raw[i] = 0;
    for (int i = 0; i < SV::length; i++) {
        uint8_t *e = reinterpret_cast<uint8_t *>(&v[i]);
        for (int b = 0; b < (int)sizeof(T); b++) e[b] = (uint8_t)(i * 3 + b + 1);
    }
    for (int j = 0; j < SV::length / SL; j++) {
        auto &s = v.template subvec<SL>(j);
        uint8_t *e = reinterpret_cast<uint8_t *>(&s[0]);
        for (int b = 0; b < (int)sizeof(T); b++) e[b] = (uint8_t)(0xF0 + j);
    }
    for (int i = 0; i < (int)sizeof(SV); i++) out[i] = raw[i];
}

// A sequence of allocations, each one's offset from the dynamic shared memory's start (u32), and
// that start's shared offset last.
__global__ void alloc_seq(uint32_t *out) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    if (threadIdx.x != 0) return;
    const uint32_t start = shared_of(&__shm[0]);
    int n = 0;
    auto rec = [&](const void *p) { out[n++] = shared_of(p) - start; };
    auto &a = al.allocate<st_bf<16, 64, false>>();
    rec(&a);
    auto &b = al.allocate<sv_fl<16>>();
    rec(&b);
    auto &c = al.allocate<sv_bf<32>, 3, 2>();
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 2; j++) rec(&c[i][j]);
    auto &d = al.allocate<st_fp8e4m3<64, 256>, 2>();
    rec(&d[0]);
    rec(&d[1]);
    auto &e = al.allocate<16, sv_fl<16>>();
    rec(&e);
    auto &f = al.allocate<sv_fp8e4m3<48>, 2>();
    rec(&f[0]);
    rec(&f[1]);
    auto &g = al.allocate<st_fl<16, 16>>();
    rec(&g);
    out[n++] = start;
}

// The paged-KV view and a fixed 3-D one: element offsets of a set of coordinates, the shapes and
// strides, and tile and vector coordinates in elements. Every value as an i64.
using gl_kv = gl<fp8e4m3, -1, -1, 16, 128>;
using gl_fixed = gl<bf16, 1, 4, -1, 256>;
__global__ void gl_coord(gl_kv kv, gl_fixed fx, long long *out) {
    if (threadIdx.x != 0) return;
    int n = 0;
    const int pts[4][4] = {{0, 0, 0, 0}, {1, 2, 3, 4}, {6, 1, 15, 127}, {2, 3, 0, 64}};
    for (auto &p : pts) out[n++] = &kv[coord<>{p[0], p[1], p[2], p[3]}] - kv.raw_ptr;
    for (auto &p : pts) out[n++] = &fx[coord<>{p[0] % 1, p[1], p[2], p[3]}] - fx.raw_ptr;
    out[n++] = kv.batch(); out[n++] = kv.depth(); out[n++] = kv.rows(); out[n++] = kv.cols();
    out[n++] = (long long)kv.numel();
    out[n++] = kv.shape<0>(); out[n++] = kv.shape<1>(); out[n++] = kv.shape<2>(); out[n++] = kv.shape<3>();
    out[n++] = kv.stride<0>(); out[n++] = kv.stride<1>(); out[n++] = kv.stride<2>(); out[n++] = kv.stride<3>();
    out[n++] = fx.batch(); out[n++] = fx.depth(); out[n++] = fx.rows(); out[n++] = fx.cols();
    out[n++] = fx.stride<0>(); out[n++] = fx.stride<1>(); out[n++] = fx.stride<2>();
    auto put = [&](coord<> u) { out[n++] = u.b; out[n++] = u.d; out[n++] = u.r; out[n++] = u.c; };
    put(coord<st_bf<64, 64>>{1, 2, 3, 4}.unit_coord<2, 3>());
    put(coord<st_bf<64, 64>>{1, 2, 3, 4}.unit_coord<1, 3>());
    put(coord<st_fp8e4m3<32, 256>>{0, 5, 7, 2}.unit_coord<0, 3>());
    put(coord<sv_bf<64>>{1, 2, 3, 4}.unit_coord<-1, 3>());
    put(coord<>{1, 2, 3, 4}.unit_coord<2, 3>());
    coord<> q{9, 8, 7, 6};
    out[n++] = q.dim<0>(); out[n++] = q.dim<1>(); out[n++] = q.dim<2>(); out[n++] = q.dim<3>();
}

// The e4m3 converters over thread i's inputs: f32 quadruples (`f4`), e4m3 bytes (`b4`, all 256
// values across the threads) and bf16 pairs (`h2`). Per thread, 16 u32 words: fp8x4(f4),
// float4(b4), fp8x2(f4.xy), float2(b4.xy), fp8(f4.x), float(b4.x), bf16_2(b4), fp8x4(h2), then
// zeros; a narrower result is zero-extended to its word. Whole words only: the port's stores are
// 32-bit (LLVM 21 keeps an f32 in a `.b32` register and stores a byte of it as `st.b8`, which
// ptxas assembles as a float-to-u8 conversion, so a byte store of a float's bits is not one).
__global__ void convert(const float4 *f4, const uint32_t *b4, const uint32_t *h2, uint8_t *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    using namespace base_types;
    uint32_t *o = reinterpret_cast<uint32_t *>(out + i * 64);
    fp8e4m3_4 a = convertor<fp8e4m3_4, float4>::convert(f4[i]);
    fp8e4m3_4 bq = *reinterpret_cast<const fp8e4m3_4 *>(&b4[i]);
    float4 b = convertor<float4, fp8e4m3_4>::convert(bq);
    fp8e4m3_2 c = convertor<fp8e4m3_2, float2>::convert(make_float2(f4[i].x, f4[i].y));
    fp8e4m3_2 bq2 = *reinterpret_cast<const fp8e4m3_2 *>(&b4[i]);
    float2 d = convertor<float2, fp8e4m3_2>::convert(bq2);
    fp8e4m3 e = convertor<fp8e4m3, float>::convert(f4[i].x);
    fp8e4m3 bq1 = *reinterpret_cast<const fp8e4m3 *>(&b4[i]);
    float f = convertor<float, fp8e4m3>::convert(bq1);
    bf16_2 g = convertor<bf16_2, fp8e4m3_4>::convert(bq);
    fp8e4m3_4 h = convertor<fp8e4m3_4, bf16_2>::convert(*reinterpret_cast<const bf16_2 *>(&h2[i]));
    uint16_t c16;
    uint8_t e8;
    memcpy(o + 0, &a, 4);
    memcpy(o + 1, &b, 16);
    memcpy(&c16, &c, 2);
    o[5] = c16;
    memcpy(o + 6, &d, 8);
    memcpy(&e8, &e, 1);
    o[8] = e8;
    memcpy(o + 9, &f, 4);
    memcpy(o + 10, &g, 4);
    memcpy(o + 11, &h, 4);
    for (int k = 12; k < 16; k++) o[k] = 0;
}

// ── the case table, and the C ABI the harness loads ────────────────────────────────────────────

template<typename ST> static int launch_st(const void *in, void *out, cudaStream_t s) {
    cudaFuncSetAttribute(st_layout<ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    st_layout<ST><<<1, 128, SMEM, s>>>((const uint8_t *)in, (uint8_t *)out);
    return cudaGetLastError();
}
template<typename ST, int SR, int SC> static int launch_sub(void *out, cudaStream_t s) {
    cudaFuncSetAttribute(st_subtiles<ST, SR, SC>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    st_subtiles<ST, SR, SC><<<1, 128, SMEM, s>>>((uint8_t *)out);
    return cudaGetLastError();
}
template<typename SV, int SL> static int launch_sv(void *out, cudaStream_t s) {
    cudaFuncSetAttribute(sv_layout<SV, SL>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    sv_layout<SV, SL><<<1, 128, SMEM, s>>>((uint8_t *)out);
    return cudaGetLastError();
}

static const char *NAMES[] = {
    "st_bf_64x64", "st_bf_16x32", "st_bf_16x16", "st_bf_64x64_sb64", "st_bf_64x256",
    "st_bf_16x256_plain", "st_bf_16x64_plain", "st_fp8_64x256", "st_fp8_32x64", "st_fp8_16x32",
    "st_fp8_16x256_plain", "st_fl_16x256", "st_fl_16x16",
    "sub_bf_64x256_64x64", "sub_fp8_64x256_32x128", "sub_fl_16x256_16x64",
    "sv_bf_64", "sv_fl_16", "sv_fp8_48",
    "alloc_seq", "gl_coord", "convert",
};
constexpr int CASES = sizeof(NAMES) / sizeof(NAMES[0]);

extern "C" int tkfix_types_cases() { return CASES; }
extern "C" const char *tkfix_types_name(int i) { return i >= 0 && i < CASES ? NAMES[i] : nullptr; }

// Case `i` into `out` (the harness sizes it). `in` is the st cases' element bytes; the gl case's
// two buffers are `in` (the kv view's, never read) and `out`'s own; the convert case reads
// `cvt_in` (f4, b4, h2 back to back, `n` each).
extern "C" int tkfix_types_run(int i, const void *in, void *out, const void *cvt_in, int n, cudaStream_t s) {
    switch (i) {
    case 0: return launch_st<st_bf<64, 64>>(in, out, s);
    case 1: return launch_st<st_bf<16, 32>>(in, out, s);
    case 2: return launch_st<st_bf<16, 16>>(in, out, s);
    case 3: return launch_st<st<bf16, 64, 64, true, 64>>(in, out, s);
    case 4: return launch_st<st_bf<64, 256>>(in, out, s);
    case 5: return launch_st<st_bf<16, 256, false>>(in, out, s);
    case 6: return launch_st<st_bf<16, 64, false>>(in, out, s);
    case 7: return launch_st<st_fp8e4m3<64, 256>>(in, out, s);
    case 8: return launch_st<st_fp8e4m3<32, 64>>(in, out, s);
    case 9: return launch_st<st_fp8e4m3<16, 32>>(in, out, s);
    case 10: return launch_st<st_fp8e4m3<16, 256, false>>(in, out, s);
    case 11: return launch_st<st_fl<16, 256>>(in, out, s);
    case 12: return launch_st<st_fl<16, 16>>(in, out, s);
    case 13: return launch_sub<st_bf<64, 256>, 64, 64>(out, s);
    case 14: return launch_sub<st_fp8e4m3<64, 256>, 32, 128>(out, s);
    case 15: return launch_sub<st_fl<16, 256>, 16, 64>(out, s);
    case 16: return launch_sv<sv_bf<64>, 16>(out, s);
    case 17: return launch_sv<sv_fl<16>, 16>(out, s);
    case 18: return launch_sv<sv_fp8e4m3<48>, 16>(out, s);
    case 19:
        cudaFuncSetAttribute(alloc_seq, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        alloc_seq<<<1, 128, SMEM, s>>>((uint32_t *)out);
        return cudaGetLastError();
    case 20: {
        gl_kv kv((fp8e4m3 *)in, 7, 5, nullptr, nullptr);
        gl_fixed fx((bf16 *)in, nullptr, nullptr, 9, nullptr);
        gl_coord<<<1, 128, 0, s>>>(kv, fx, (long long *)out);
        return cudaGetLastError();
    }
    case 21: {
        const float4 *f4 = (const float4 *)cvt_in;
        const uint32_t *b4 = (const uint32_t *)(f4 + n);
        const uint32_t *h2 = b4 + n;
        convert<<<(n + 127) / 128, 128, 0, s>>>(f4, b4, h2, (uint8_t *)out, n);
        return cudaGetLastError();
    }
    default: return -1;
    }
}
