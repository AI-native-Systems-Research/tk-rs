# Building & verifying tk-rs

tk-rs is scratchy's CUDA backend (`README.md`): the `cuda` CLI on an H100, with ThunderKittens
kernels. It consumes scratchy's shared crates as git dependencies at one pinned rev, and keeps
scratchy's architecture law, which scratchy's `CLAUDE.md` states in full:

- `forward_fn()` plays the tape, injecting the loaded weights. Everything is a compile-time
  constant: `#[forward]` (scratchy's) runs the whole pipeline at expansion and emits static tapes
  of CUDA's own types.
- Target-ABI facts are const tables the shared passes take as input. This repository's surface is
  opcode lowering, the kernels and the runtime that plays a tape; a target-neutral pass belongs in
  scratchy, as a scratchy PR followed by a rev bump here.
- No new env-var behavior toggles; no `#[allow]`; no weakening tests.

## tk-rs's own law

#15 is the plan of record for moving the kernels to cuda-oxide and the lowering to one megakernel
per bucket; read it (`gh issue view 15`) before work on either, on a kernel port or on batching. It
adds this law to scratchy's:

- Every fact known at expansion is a compile-time check: a program that would fail at load, boot or
  serve does not compile. A runtime refusal over such a fact is a defect, fixed by the missing type
  constraint, never by another check. The device is the one fact checked at boot: SM count, SMEM per
  SM and the register file are declared target facts, and the cooperative launch errors instead of
  hanging (a 132-CTA kernel deadlocks on a 114-SM card).
- One law lives in one place, a type. A second consumer consumes the type and never re-derives its
  arithmetic.
- Lowering works on ops, never on a kernel or a model: no shape-keyed special cases, no model, arch
  or layer arms. A fold matches ops and values only, under one shape predicate, with fixtures for
  the match and every near-miss.
- Megakernel-first: the lowering target is one persistent kernel per bucket that plays the tape on
  the device; the passes that build that tape are CUDA-only and live here. Today's per-op launch
  chain is the legacy shape: it gets no m > 1 buckets and no new capabilities, and the cutover
  deletes it whole.
- One lowering per opcode, nvcc or megakernel, never both and no fallback between them; the mix
  during the port is transitional state, not a toggle. cuda-rust, once added, is pinned by rev like
  scratchy, and upstream breakage is fixed by re-pinning, never by a local escape hatch.
- Static means a static schedule and static barrier counts; data predicates work and sets extents
  only within const bounds.
- A port PR states its correctness rule against `main` at matched sampling: bit-identical (same
  tiles, same reduction order; `e2e.sh`'s token gate PASSes), or a named change to the reduction
  order with the fixture and tolerance that replace bit-identity.

## Build

FP8 models only: name `quant/fp8-dynamic-per-channel` with one of `model/qwen3.8-27b-text-only`,
`model/qwen3.6-35b-a3b` or `model/gemma-4-26b-a4b-it`; any other scope panics at build time. The
`nvcc` feature compiles the kernels for `sm_90a` and needs CUDA 13+ `nvcc` and libclang, and builds
the megakernel's executor (`oxide/crates/executor`) with the oxide toolchain
(`scripts/oxide-setup.sh`: LLVM 21, `oxide/`'s nightly, `cargo-oxide`); its tests need an H100,
and the H100 run (`scripts/README.md`) is their only gate. Without `nvcc` this builds anywhere.

Cargo fetches scratchy over `https`; if git rewrites `https://github.com/` to SSH, set
`net.git-fetch-with-cli = true` in `~/.cargo/config.toml`.

## Verify like CI

`cargo fmt --all -- --check` and `scripts/ci.sh` (`.github/workflows/ci.yml`). To check against a
local scratchy instead of the pinned rev: `scripts/scratchy-patch.sh ../scratchy > /tmp/p.toml`,
`scripts/ci.sh --config /tmp/p.toml`, then `git checkout Cargo.lock`.

## Moving the pinned scratchy rev

Replace the commit on every scratchy row of `Cargo.toml`, run `cargo update -p scratchy-core-common`,
then `scripts/ci.sh`. A moved tape hash (`crates/models/tape_dump_hashes.txt`) is a scratchy change
reaching CUDA's tapes: say which scratchy commit moved it in the PR.

## Commit ids

tk-rs is a SHA-256 repository: its commit ids are 64 hex characters (`scripts/models.sh`'s
`full_sha`). scratchy's are 40.

## Commits, PRs and issues

[Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) for both, scoped to the
crate or area (`fix(worker): ...`). CUDA issues live in this repository's tracker. Shared-crate
work that reaches CUDA stays in scratchy's, under `target/cuda`; reference it as
`AI-native-Systems-Research/scratchy#<n>` (`gh -R AI-native-Systems-Research/scratchy`).
