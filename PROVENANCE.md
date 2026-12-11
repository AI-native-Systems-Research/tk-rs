# Where this code comes from

Until 2026-12, this repository was `backends/cuda` in
[scratchy](https://github.com/AI-native-Systems-Research/scratchy). Its first commit is a verbatim
copy of that directory at scratchy commit `4c78c690b9c4bc83e7184012d0ccfa5e469dac84`, with nothing
else: every file and mode is identical to `git -C scratchy ls-tree -r 4c78c690 backends/cuda`. The
history before it is scratchy's: `git log 4c78c690 -- backends/cuda` there.

One later scratchy commit changed `backends/cuda` before scratchy dropped it: `8cc8bce1`
(AI-native-Systems-Research/scratchy#1673) adapted `crates/worker/src/serving.rs` to a shared
serving change. That change was applied here as it was, in the commit that moved the pin to `8cc8bce1`.

The import carries no history because this repository uses SHA-256 object ids and scratchy SHA-1,
so the two histories cannot share commits. Commit ids and issue numbers in comments and in
`scripts/` written before the move (`#978`, `c8d80fda`, …) are scratchy's:
`AI-native-Systems-Research/scratchy#978`.

`scripts/testdata/prompts.txt` is a copy of scratchy's `backends/metal/crates/e2e/testdata/prompts.txt`
at the same commit: the e2e coherence prompts, which the pod read from scratchy's tree before.

ThunderKittens, vendored at `kernels/thunderkittens/`, has its own `PROVENANCE.md`.
