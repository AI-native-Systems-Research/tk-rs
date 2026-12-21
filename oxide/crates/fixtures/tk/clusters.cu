// #38's TK reference: clusters (`kittens::cluster_ctarank`, `everyone::tma::cluster::sync`, the
// `clusterDim` launch attribute) through ThunderKittens itself, in `gdn_decode.cu`'s shape: a
// `[heads, NK]` grid of `THREADS`-thread CTAs, a key head's `heads` CTAs one cluster. The Rust side
// (`oxide/crates/fixtures/src/clusters.rs`) runs the same cases through the tiles crate, and the
// harness compares every output word. Test-only: deleted with the vendored TK tree at the cutover
// (#15).
//
// Every case is one cluster size `N`. Each thread writes its CTA's rank at the CTA's grid slot
// (`RANK`); reads word `t` of its key head's `RING` and publishes it, xor its value head, at `PUB`;
// passes the cluster's barrier; then writes its rank successor's published word (`PEER`) and what
// it read (`SEEN`), and rank 0 alone rewrites the ring (gdn_decode's ring after the barrier). Every
// word is whole; the harness prefills the buffer (the ring with data, the rest with a sentinel).
// The case list (its order and names) is mirrored by `clusters.rs`'s, and the harness checks the
// names match.

#include "kittens.cuh"

using namespace kittens;

constexpr int THREADS = 256, NK = 2, MAXN = 8, MAXB = MAXN * NK;
// Word offsets: one region per output, each sized for the widest cluster.
constexpr int RANK = 0, PEER = MAXB * THREADS, SEEN = 2 * MAXB * THREADS,
              RING = 3 * MAXB * THREADS, PUB = RING + NK * THREADS;

template<int N>
__global__ __launch_bounds__(THREADS, 1) void cluster_ker(uint32_t *out) {
    const int hg = kittens::cluster_ctarank();
    const int kh = blockIdx.y;
    const int h = kh * N + hg;
    const int t = threadIdx.x;
    out[RANK + (blockIdx.y * N + blockIdx.x) * THREADS + t] = uint32_t(hg);
    const uint32_t v = out[RING + kh * THREADS + t];
    out[PUB + h * THREADS + t] = v ^ uint32_t(h);
    everyone::tma::cluster::sync();
    out[PEER + h * THREADS + t] = out[PUB + (kh * N + (hg + 1) % N) * THREADS + t];
    out[SEEN + h * THREADS + t] = v;
    if (hg == 0) {
        out[RING + kh * THREADS + t] = v + 1;
    }
}

static const char *NAMES[] = {"cluster_1", "cluster_2", "cluster_3", "cluster_8"};
constexpr int CASES = sizeof(NAMES) / sizeof(NAMES[0]);

extern "C" int tkfix_clusters_cases() { return CASES; }
extern "C" const char *tkfix_clusters_name(int i) { return i >= 0 && i < CASES ? NAMES[i] : nullptr; }

// `gdn_decode.cu`'s `launch_decode`: `heads × NK` CTAs, `heads` one cluster.
template<int N> int launch(void *out, cudaStream_t s) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = N;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(N, NK);
    cfg.blockDim = dim3(THREADS);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = s;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return static_cast<int>(cudaLaunchKernelEx(&cfg, cluster_ker<N>, (uint32_t *)out));
}

// Case `i` over `out` (`PUB + MAXB · THREADS` words; the harness sizes and prefills it).
extern "C" int tkfix_clusters_run(int i, void *out, cudaStream_t s) {
    switch (i) {
    case 0: return launch<1>(out, s);
    case 1: return launch<2>(out, s);
    case 2: return launch<3>(out, s);
    case 3: return launch<8>(out, s);
    default: return -1;
    }
}
