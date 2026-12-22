// #36's TK reference: lcf's phase bits (`get_phasebit`, `update_phasebit`, `ring_advance`) and a
// small `prototype::lcf::kernel` through ThunderKittens itself. The Rust side
// (`oxide/crates/fixtures/src/lcf.rs`) runs the same cases through the tiles crate (`ring`'s
// `PhaseBits`, `lcf`'s `Roles` and `Lcf`, the task loop inline), and the harness compares every
// output word. Test-only: deleted with the vendored TK tree at the cutover (#15).
//
// - `phasebits_s<N>`: one thread plays lcf's two halves over an `N`-stage ring for each task of
//   `iters` (the ring restarting at stage 0 a task, the bitfield kept), and writes each wait's
//   `half << 16 | ring << 8 | phase`.
// - `pipeline_s<N>`: lcf's kernel over an `N`-stage ring of `st_fl<16, 16>` input blocks, 2 CTAs,
//   `TASKS` tasks of `iters[task]` K steps (0 included). Each producer warp's lane 0 writes its tag
//   (`task << 16 | iter << 4 | warp`) into its word of the stage and arrives (4 arrivals a stage);
//   each consumer warp's lane 0 copies the stage's 4 words to `out` and arrives. The finish writes
//   one word a consumer warp into the finish block, syncs its warpgroup, and lane 0 of each
//   warpgroup copies its 4 to `out + PIPE`. Producers run at 40 registers, consumers at 232.

#include "kittens.cuh"
#include "prototype.cuh"

using namespace kittens;
using namespace kittens::prototype;
using namespace kittens::prototype::lcf;

namespace {

constexpr int TASKS = 10, MAXIT = 33, CWARPS = 8;
// `out`: the consumers' records, then the finish words.
constexpr int PIPE = TASKS * MAXIT * CWARPS * 4;

template<int N> __global__ void phasebits_ker(const int *iters, uint32_t *out) {
    uint32_t bits = 0xFFFF0000;
    int o = 0;
    for (int t = 0; t < TASKS; t++) {
        int ring = 0;
        for (int i = 0; i < iters[t]; i++) {
            out[o++] = (1u << 16) | (uint32_t(ring) << 8) | uint32_t(get_phasebit<1>(bits, ring));
            update_phasebit<1>(bits, ring);
            ring = ring_advance<N>(ring);
        }
        ring = 0;
        for (int i = 0; i < iters[t]; i++) {
            out[o++] = (uint32_t(ring) << 8) | uint32_t(get_phasebit<0>(bits, ring));
            update_phasebit<0>(bits, ring);
            ring = ring_advance<N>(ring);
        }
    }
}

struct toy_layout {
    struct globals { uint32_t *out; const int *iters; };
    struct input_block { st_fl<16, 16> t; };
    struct finish_block { st_fl<16, 16> t; };
    struct common_state { int task; };
};
template<int N> struct toy {
    using layout = toy_layout;
    static constexpr int NUM_CONSUMER_WARPS = CWARPS, INPUT_PIPE_STAGES = N;
    __device__ static inline void common_setup(common_setup_args<layout> args) {
        int task = args.task_iter * gridDim.x + blockIdx.x;
        if (task >= TASKS) {
            args.num_iters = -1;
            return;
        }
        args.common.task = task;
        args.num_iters = args.globals.iters[task];
    }
    struct producer {
        __device__ static void setup(producer_setup_args<layout> args) {
            warpgroup::decrease_registers<40>();
        }
        __device__ static void load(producer_load_args<layout> args) {
            if (warp::laneid() == 0) {
                uint32_t *w = reinterpret_cast<uint32_t *>(&args.input.t.data[0]);
                w[warpgroup::warpid()] =
                    (uint32_t(args.common.task) << 16) | (uint32_t(args.iter) << 4) | uint32_t(warpgroup::warpid());
                arrive(args.inputs_arrived);
            }
        }
    };
    struct consumer {
        __device__ static void setup(consumer_setup_args<layout> args) {
            warpgroup::increase_registers<232>();
        }
        __device__ static void compute(consumer_compute_args<layout> args) {
            if (warp::laneid() == 0) {
                const uint32_t *w = reinterpret_cast<const uint32_t *>(&args.input.t.data[0]);
                uint32_t *o = args.globals.out + ((args.common.task * MAXIT + args.iter) * CWARPS + warpid()) * 4;
                for (int k = 0; k < 4; k++) o[k] = w[k];
                arrive(args.inputs_finished);
            }
        }
        __device__ static void finish(consumer_finish_args<layout> args) {
            uint32_t *w = reinterpret_cast<uint32_t *>(&args.finish.t.data[0]);
            if (warp::laneid() == 0) w[warpid()] = uint32_t(args.common.task * CWARPS + warpid() + 1);
            warpgroup::sync(warpgroup::groupid() + 4);
            if (warpgroup::laneid() == 0) {
                for (int k = 0; k < 4; k++)
                    args.globals.out[PIPE + args.common.task * CWARPS + warpgroup::groupid() * 4 + k] =
                        w[warpgroup::groupid() * 4 + k];
            }
            if (warp::laneid() == 0) arrive(args.finish_finished);
        }
    };
};

constexpr int SMEM = kittens::MAX_SHARED_MEMORY - 1024;

template<int N> int pipeline(const int *iters, uint32_t *out, cudaStream_t s) {
    cudaError_t e = cudaFuncSetAttribute(lcf::kernel<toy<N>>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (e != cudaSuccess) return static_cast<int>(e);
    typename toy_layout::globals g{out, iters};
    lcf::kernel<toy<N>><<<2, kittens::prototype::detail::NUM_THREADS_v<toy<N>>, SMEM, s>>>(g);
    return static_cast<int>(cudaGetLastError());
}

template<int N> int phasebits(const int *iters, uint32_t *out, cudaStream_t s) {
    phasebits_ker<N><<<1, 1, 0, s>>>(iters, out);
    return static_cast<int>(cudaGetLastError());
}

const char *NAMES[] = {"phasebits_s1", "phasebits_s3", "phasebits_s4", "phasebits_s16", "pipeline_s3",
                       "pipeline_s4"};
constexpr int CASES = sizeof(NAMES) / sizeof(NAMES[0]);

} // namespace

extern "C" int tkfix_lcf_cases() { return CASES; }
extern "C" const char *tkfix_lcf_name(int i) { return i >= 0 && i < CASES ? NAMES[i] : nullptr; }

// Case `i` over `iters` (`TASKS` ints) and `out` (`PIPE + TASKS * CWARPS` words; the harness sizes
// and prefills it).
extern "C" int tkfix_lcf_run(int i, const void *iters, void *out, cudaStream_t s) {
    const int *it = static_cast<const int *>(iters);
    uint32_t *o = static_cast<uint32_t *>(out);
    switch (i) {
    case 0: return phasebits<1>(it, o, s);
    case 1: return phasebits<3>(it, o, s);
    case 2: return phasebits<4>(it, o, s);
    case 3: return phasebits<16>(it, o, s);
    case 4: return pipeline<3>(it, o, s);
    case 5: return pipeline<4>(it, o, s);
    default: return -1;
    }
}
