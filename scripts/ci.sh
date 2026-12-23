#!/bin/bash
# The checks CI runs (.github/workflows/ci.yml), with no CUDA toolchain and no GPU: the workspace
# clippy, the host tests (the ThunderKittens source check among them), the worker and CLI tests,
# and the three FP8 models expanded to their static tapes, each held to its pinned hash
# (crates/models/tape_dump_hashes.txt). Extra cargo flags in "$@" reach every command: CI passes
# --locked, the canary --config with scripts/scratchy-patch.sh's file, to run them against scratchy's main.
set -euxo pipefail
cd "$(dirname "$0")/.."
fp8=scratchy-quantizations/fp8-dynamic-per-channel
# One model, the 27B under the one preset CUDA builds; the other two expand in the tape tests.
cargo clippy "$@" --workspace --all-targets --features scratchy-models/qwen3.8-27b-text-only,$fp8 -- -D warnings
cargo test "$@" -p scratchy-target-cuda-facts -p scratchy-target-cuda -p scratchy-target-cuda-compiler
# The worker links the models crate, so its tests name a model, through the CLI's aliases.
cargo test "$@" -p scratchy-target-cuda-worker -p scratchy-target-cuda-cli \
  --features model/qwen3.8-27b-text-only,quant/fp8-dynamic-per-channel
for t in qwen3.8-27b-text-only:27b qwen3.6-35b-a3b:35b gemma-4-26b-a4b-it:gemma4; do
  cargo test "$@" -p scratchy-target-cuda-models --features "scratchy-models/${t%:*},$fp8" \
    --test "cuda_tapes_${t#*:}_fp8" --test kernel_choices --test tape_dump --test bytes_floor
done
