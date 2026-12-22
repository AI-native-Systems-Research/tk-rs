# Where this code comes from

This crate ports ThunderKittens (HazyResearch, MIT; `LICENSE-ThunderKittens`) from the copy vendored
at `kernels/thunderkittens/`, statement for statement: each item names the header it ports. The
vendored tree's own `PROVENANCE.md` names the upstream commit. The notice stays with this crate
when the nvcc tier and its vendored tree are deleted at the cutover (#15, R4).

`src/scratchy_ops.rs` is the exception: it ports scratchy's own helpers (`kernels/scratchy_ops.cuh`,
Apache-2.0), not ThunderKittens, so this notice does not cover it.

`src/grid_sync.rs` is not a port: vendored ThunderKittens has no grid counter or proxy fence
(#65), so it is this repository's own code, under Apache-2.0.
