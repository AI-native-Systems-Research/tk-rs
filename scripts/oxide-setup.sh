#!/bin/bash
# The toolchain of the kernel tier over cuda-oxide (`oxide/`, #15), which the root workspace's
# `nvcc` build needs too (`crates/cuda/build.rs` builds the megakernel's executor with it). Runs as
# root on Ubuntu 24.04 (apt), from anywhere in the checkout:
#   scripts/oxide-setup.sh          # install
#   eval "$(scripts/oxide-setup.sh --env)"   # its variables, for the builds after it
# 1. LLVM 21 from apt.llvm.org (cuda-oxide's codegen backend links it), unless llc-21 is installed;
# 2. rustup, unless cargo is installed, and `oxide/rust-toolchain.toml`'s toolchain;
# 3. cargo-oxide at the one cuda-rust rev `oxide/Cargo.toml` pins.
set -euo pipefail
O="$(cd "$(dirname "$0")/.." && pwd)/oxide"
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
env_lines() {
  cat <<V
export LIBCLANG_PATH=/usr/lib/llvm-21/lib LLVM_CONFIG_PATH=/usr/bin/llvm-config-21 CUDA_OXIDE_LLC=/usr/bin/llc-21
export CUDA_HOME=$CUDA_HOME CUDA_PATH=$CUDA_HOME CUDA_TOOLKIT_PATH=$CUDA_HOME PATH=$CUDA_HOME/bin:\$HOME/.cargo/bin:\$PATH
V
}
if [ "${1:-}" = --env ]; then env_lines; exit 0; fi

if ! command -v llc-21 >/dev/null; then
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends ca-certificates curl gnupg build-essential pkg-config libssl-dev git
  curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key | gpg --dearmor -o /usr/share/keyrings/apt.llvm.org.gpg
  echo "deb [signed-by=/usr/share/keyrings/apt.llvm.org.gpg] https://apt.llvm.org/noble/ llvm-toolchain-noble-21 main" \
    > /etc/apt/sources.list.d/llvm21.list
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends clang-21 libclang-common-21-dev llvm-21 llvm-21-dev lld-21 libffi-dev
fi
eval "$(env_lines)"

if ! command -v cargo >/dev/null; then
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
  . "$HOME/.cargo/env"
fi
cd "$O"
# rustup installs the toolchain the directory's rust-toolchain.toml names (components included).
rustup toolchain install

revs=$(grep -o 'cuda-rust", rev = "[0-9a-f]*"' Cargo.toml | sed 's/.*rev = "\(.*\)"/\1/' | sort -u)
[ "$(echo "$revs" | wc -l)" -eq 1 ] && [ -n "$revs" ] || { echo "oxide/Cargo.toml must pin cuda-rust at one rev, got: $revs" >&2; exit 1; }
command -v cargo-oxide >/dev/null || cargo install --locked --git https://github.com/NVIDIA/cuda-rust --rev "$revs" cargo-oxide
