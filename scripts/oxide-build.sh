#!/bin/bash
# The kernel tier over cuda-oxide (`oxide/`, #15 phase 1), compiled for sm_90a and gated on ptxas:
# every kernel 0 bytes of stack and spills. No GPU: CI's `oxide` job runs it in a CUDA devel
# container, and oxide.sh on the H100 before it plays the spike. Runs as root on Ubuntu 24.04
# (apt), from anywhere in the checkout:
#   scripts/oxide-build.sh
# 1. the toolchain (scripts/oxide-setup.sh: LLVM 21, `oxide/rust-toolchain.toml`'s toolchain,
#    cargo-oxide at the pinned rev);
# 2. `cargo fmt --check`, `cargo oxide build --arch sm_90a` for each crate, then `ptxas -v` over
#    their PTX;
# 3. the fixtures' TK references (`crates/fixtures/tk/*.cu`) into `target/libtkfix.so`, with the nvcc
#    tier's flags (`crates/cuda/build.rs`'s `compile_kernel`, minus its `-include` of the shared
#    constants, which no fixture reads).
set -euo pipefail
O="$(cd "$(dirname "$0")/.." && pwd)/oxide"

"$(dirname "$0")/oxide-setup.sh"
eval "$("$(dirname "$0")/oxide-setup.sh" --env)"
cd "$O"
cargo fmt --all -- --check

for c in spike-b8 fixtures executor; do (cd "crates/$c" && cargo oxide build --arch sm_90a); done
for ptx in "$O"/*.ptx; do
  out=$(ptxas -arch=sm_90a -O3 -v "$ptx" -o /dev/null 2>&1)
  echo "$out"
  if echo "$out" | grep -qE '[1-9][0-9]* bytes (stack frame|spill)'; then
    echo "$(basename "$ptx"): a kernel uses stack or spills (want 0 bytes of each)" >&2
    exit 1
  fi
done

TK="$O/../kernels/thunderkittens"
mkdir -p target
nvcc -std=c++20 -O3 --use_fast_math --expt-extended-lambda --expt-relaxed-constexpr \
  -forward-unknown-to-host-compiler -Xcompiler=-Wno-psabi -Xcompiler=-fno-strict-aliasing -Xcompiler=-fPIC \
  -DNDEBUG -lineinfo -ftemplate-backtrace-limit=0 -DKITTENS_SM90 -gencode arch=compute_90a,code=sm_90a \
  -I "$TK/include" -I "$TK/prototype" -shared -o target/libtkfix.so crates/fixtures/tk/*.cu -lcuda
