// SPDX-License-Identifier: Apache-2.0
//
// The player's step ranges (#16): `play` opens one NVTX range around each tape step's launches, so
// a profiler attributes each node a graph capture creates to its step (`scripts/join.sh`). Each is
// named `step` with the step's index as its payload, so opening one builds no string. NVTX3 is
// header-only, so Rust reaches it through these two. With no tool attached (Nsight Systems injects
// one), each call returns at once. Host code only, so it lives outside `kernels/`, which holds
// ThunderKittens kernels only (`kernels_use_thunderkittens`); `build.rs` compiles it beside them.

#include <cstddef>
#include <nvtx3/nvToolsExt.h>

extern "C" int scratchy_cuda_nvtx_push_step(size_t step) {
    nvtxEventAttributes_t a = {};
    a.version = NVTX_VERSION;
    a.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    a.messageType = NVTX_MESSAGE_TYPE_ASCII;
    a.message.ascii = "step";
    a.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
    a.payload.ullValue = step;
    return nvtxRangePushEx(&a);
}

extern "C" int scratchy_cuda_nvtx_pop(void) { return nvtxRangePop(); }
