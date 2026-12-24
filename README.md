# tk-rs: scratchy's CUDA backend

[scratchy](https://github.com/AI-native-Systems-Research/scratchy) on an NVIDIA H100: the `cuda`
CLI, the same commands as `scr` and `spyre`, served through the CUDA worker, with kernels written
on ThunderKittens. It was scratchy's `backends/cuda` until 2026-12 (`PROVENANCE.md`). It reaches
scratchy's shared crates (the compiler, the models, the serving engine, the CLI core) as git
dependencies at one pinned scratchy commit, the `rev` on every scratchy row of `Cargo.toml`;
scratchy depends on nothing here.

Open CUDA work is tracked in this repository's
[issues](https://github.com/AI-native-Systems-Research/tk-rs/issues); shared-crate work that
reaches CUDA stays in scratchy's, under the
[`target/cuda`](https://github.com/AI-native-Systems-Research/scratchy/issues?q=is%3Aopen+label%3Atarget%2Fcuda)
label.

```
kernels/           every kernel (`*.cu`), the op header (`scratchy_ops.cuh`), and ThunderKittens
                   vendored at kernels/thunderkittens/ (its LICENSE and PROVENANCE.md: the pinned
                   commit)
crates/facts/      scratchy-target-cuda-facts: the declared target facts (the machine, the warp roles,
                   the barrier classes, each template's tile shape), `no_std`, read by the host
                   crates and by `oxide/` alike
crates/cuda/       scratchy-target-cuda: the ABI tables the shared passes take as input, the step
                   and tape types, the weight table, and under `nvcc` the kernels, their launchers
                   and the runtime that plays a tape
crates/compiler/   scratchy-target-cuda-compiler: CUDA's emitter (`Cuda`, the shared pipeline's
                   `TargetEmitter`) and its opcode lowering, run at build time
crates/worker/     scratchy-target-cuda-worker: the `WorkerFactory` the engine serves through
crates/models/     scratchy-target-cuda-models: the selected models, compiled with CUDA's emitter
crates/cli/        scratchy-target-cuda-cli: the `cuda` binary
oxide/            the kernel tier over cuda-oxide (#15, phase 1): its own workspace on cuda-oxide's
                   toolchain, built by `cargo oxide` (scripts/oxide-build.sh): `tiles`, the
                   ThunderKittens primitives in Rust; `fixtures`, each primitive's cases against
                   TK's own (`fixtures/tk/*.cu`) and each ported live kernel against the tier's
                   own build of it, byte for byte; and `spike-b8`, B8 over them checked against
                   TK's B8 bit for bit
scripts/           the H100 drivers (scripts/README.md)
```

## Build

CUDA builds FP8 models only: name `quant/fp8-dynamic-per-channel` with one of these models, each an
FP8 dynamic per-channel checkpoint. Any other scope panics at build time, naming why.

| feature | checkpoint |
|---|---|
| `model/qwen3.8-27b-text-only` | `axteam/Qwen3.8-27B-FP8-dynamic` |
| `model/qwen3.6-35b-a3b` | `RedHatAI/Qwen3.6-35B-A3B-FP8-dynamic` |
| `model/gemma-4-26b-a4b-it` | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` |

```bash
cargo build --release --features nvcc,serve,model/qwen3.8-27b-text-only,quant/fp8-dynamic-per-channel
target/release/cuda serve /path/to/Qwen3.8-27B-FP8-dynamic --kv-cache-dtype fp8
```

The `nvcc` feature compiles `kernels/*.cu` for `sm_90a` (WGMMA and TMA) with `-std=c++20` and
links them. It needs CUDA 13+ `nvcc` on `PATH` and libclang (the runtime's `cuda-core` bindings),
and the binary an H100. It also builds the megakernel's executor (`oxide/crates/executor`) with
`cargo oxide build` and `ptxas` into a cubin the binary embeds, so it needs the oxide toolchain:
`scripts/oxide-setup.sh` installs it (LLVM 21, `oxide/rust-toolchain.toml`'s toolchain,
`cargo-oxide`), and `eval "$(scripts/oxide-setup.sh --env)"` sets its variables. Without it the workspace builds on any host with no CUDA toolchain, and
`cuda` refuses to start a worker, naming the feature. The worker samples greedily only, and refuses
any other sampling request when it is submitted.

## Check

What CI runs (`.github/workflows/ci.yml`), with no toolchain and no GPU:

```bash
cargo fmt --all --check
scripts/ci.sh    # clippy, the host, worker and CLI tests, and the three FP8 models' tape tests
```

The kernels' own tests (`--features nvcc`) need an H100, so CI never builds them: the H100 run
(`scripts/kernels.sh`, `scripts/chain.sh`) is their only gate. The `oxide` job compiles `oxide/` for
`sm_90a` in a CUDA devel container, gates ptxas on 0 bytes of stack and spills and compiles the
fixtures' TK references (`scripts/oxide-build.sh`); `scripts/oxide.sh` runs the fixtures and the
spike on an H100.

## Following scratchy

Every scratchy row in `Cargo.toml` names the same `rev`. To move to a newer scratchy, replace that
commit on every row, run `cargo update -p scratchy-core-common` (one crate updates every crate from
the same repository), and fix what breaks. The `canary` job (`ci.yml`, daily) runs `scripts/ci.sh`
against scratchy's `main` and fails when a scratchy commit breaks this repository: that is the
signal to move.

To build against a local scratchy checkout without editing a file, override the git source with
path patches: `scripts/scratchy-patch.sh <scratchy checkout>` prints them as a cargo config, and
`--config` with that file runs any check against it:

```bash
scripts/scratchy-patch.sh ../scratchy > /tmp/scratchy-patch.toml
scripts/ci.sh --config /tmp/scratchy-patch.toml    # or any cargo command
git checkout Cargo.lock                            # a patched run rewrites it to the local paths
```

Cargo fetches scratchy over `https`. A git config that rewrites `https://github.com/` to SSH breaks
cargo's built-in git; set `net.git-fetch-with-cli = true` in `~/.cargo/config.toml` then.
