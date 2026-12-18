#!/bin/bash
# The kernel tier over cuda-oxide (`oxide/`, #15 phase 1), compiled for sm_90a and gated on ptxas:
# every kernel 0 bytes of stack and spills. No GPU: CI's `oxide` job runs it in a CUDA devel
# container, and oxide.sh on the H100 before it plays the spike. Runs as root on Ubuntu 24.04
# (apt), from anywhere in the checkout:
#   scripts/oxide-build.sh
# 1. LLVM 21 from apt.llvm.org (cuda-oxide's codegen backend links it), unless llc-21 is installed;
# 2. rustup, unless cargo is installed, and `oxide/rust-toolchain.toml`'s toolchain;
# 3. cargo-oxide at the one cuda-rust rev `oxide/Cargo.toml` pins;
# 4. `cargo fmt --check`, `cargo oxide build --arch sm_90a` for each crate, then `ptxas -v` over
#    their PTX;
# 5. the fixtures' TK references (`crates/fixtures/tk/*.cu`) into `target/libtkfix.so`, with the nvcc
#    tier's flags (`crates/cuda/build.rs`'s `compile_kernel`, minus its `-include` of the shared
#    constants, which no fixture reads).
set -euo pipefail
O="$(cd "$(dirname "$0")/.." && pwd)/oxide"

if ! command -v llc-21 >/dev/null; then
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends ca-certificates curl gnupg build-essential pkg-config libssl-dev git
  curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key | gpg --dearmor -o /usr/share/keyrings/apt.llvm.org.gpg
  echo "deb [signed-by=/usr/share/keyrings/apt.llvm.org.gpg] https://apt.llvm.org/noble/ llvm-toolchain-noble-21 main" \
    > /etc/apt/sources.list.d/llvm21.list
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends clang-21 libclang-common-21-dev llvm-21 llvm-21-dev lld-21 libffi-dev
fi
export LIBCLANG_PATH=/usr/lib/llvm-21/lib LLVM_CONFIG_PATH=/usr/bin/llvm-config-21 CUDA_OXIDE_LLC=/usr/bin/llc-21
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export CUDA_PATH=$CUDA_HOME CUDA_TOOLKIT_PATH=$CUDA_HOME PATH=$CUDA_HOME/bin:$PATH

if ! command -v cargo >/dev/null; then
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
  . "$HOME/.cargo/env"
fi
cd "$O"
# rustup installs the toolchain the directory's rust-toolchain.toml names (components included).
rustup toolchain install
cargo fmt --all -- --check

revs=$(grep -o 'cuda-rust", rev = "[0-9a-f]*"' Cargo.toml | sed 's/.*rev = "\(.*\)"/\1/' | sort -u)
[ "$(echo "$revs" | wc -l)" -eq 1 ] && [ -n "$revs" ] || { echo "oxide/Cargo.toml must pin cuda-rust at one rev, got: $revs" >&2; exit 1; }
cargo install --locked --git https://github.com/NVIDIA/cuda-rust --rev "$revs" cargo-oxide

for c in spike-b8 fixtures; do (cd "crates/$c" && cargo oxide build --arch sm_90a); done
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
