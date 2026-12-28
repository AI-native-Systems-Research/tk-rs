#!/bin/bash
# The kernel tier over cuda-oxide against ThunderKittens at one SHA, in an H100 pod (pod-side; run
# through drive.sh, README.md):
#   REPO_URL=… SHA=… ./drive.sh scratchy-cuda-oxide oxide.sh -
# 1. oxide-build.sh: `oxide/` built for sm_90a, every kernel 0 bytes of stack and spills;
# 2. the reference: the tier's own objects of every kernel a fixture or the spike ports
#    (`TIER_OBJS`; build.rs's flags and header, under `nvcc`), linked as one shared library;
# 3. the fixtures (`oxide/crates/fixtures`): each primitive's cases against TK's own
#    (`target/libtkfix.so`, from oxide-build.sh) and each ported live kernel against the tier's,
#    byte for byte, and the grid-sync litmus cases (#65).
#    FIXTURES_PASS when every gated case passes;
# 4. the spike (`oxide/crates/spike-b8`): every case's output against TK's, bit for bit, and one
#    timed case. SPIKE_PASS when every case is IDENTICAL.
set -o pipefail
mkdir -p /logs /results /work
[ -f /work/env.sh ] && . /work/env.sh
# run, stop, the clone and the setup steps: pod.sh, which drive.sh copies in.
DONE=K_DONE
. /work/pod.sh || { printf 'STOP: no /work/pod.sh (drive.sh copies it in)\n%s\n' $DONE >> /logs/exits.txt; exit 1; }
[ -n "$REPO_URL" ] && [ -n "$SHA" ] || stop "REPO_URL and SHA must be set"
export DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC

apt_setup gnupg
rustup_setup
run env sh -c 'nvidia-smi --query-gpu=name,driver_version --format=csv; nvcc --version'
gpu_clean "pod start" || stop "GPU busy at pod start"
clone_at "$SHA"
cd /root/pr || stop "no checkout"
oxide_setup /root/pr
run oxide-build timeout 3600 scripts/oxide-build.sh || stop "oxide build"
grep -E 'registers|spill' /logs/oxide-build.log | sort | uniq -c > /results/ptxas.txt
cp oxide/*.ptx /results/

run tier timeout 5400 cargo build --release --locked -p scratchy-target-cuda --features nvcc || stop "tier build"
# cargo writes build-script output under build/<crate>-<hash>/out (older) or build/<crate>/<hash>/out (newer).
TIER_OBJS="gemv_fp8_tc gemm_bf16 gather_last_row_bf16 gate_split_bf16 kv_append_fp8 moe_combine_bf16 moe_route_bf16 moe_sort rms_norm_quant_row"
objs=()
for k in $TIER_OBJS; do
  o=$(find target/release/build -path "*scratchy-target-cuda*" -name "$k.o" -print | xargs -r ls -t | head -1)
  [ -n "$o" ] || stop "no $k.o in the tier build"
  objs+=("$o")
done
run tklib nvcc -shared -o /work/libtktier.so "${objs[@]}" -lcuda || stop "libtktier"

run fixtures timeout 600 oxide/target/release/scratchy-target-cuda-fixtures --tk oxide/target/libtkfix.so --tier /work/libtktier.so
grep -E "^(FIXTURE|FIXTURES_)" /logs/fixtures.log | tee /results/fixtures.txt >> /logs/exits.txt
grep -q '^FIXTURES_PASS' /logs/fixtures.log || stop "fixtures: a case differs from TK"

run spike timeout 900 oxide/target/release/scratchy-target-cuda-spike-b8 --tk /work/libtktier.so
grep -E "^(CASE|TIME|SPIKE_)" /logs/spike.log | tee /results/spike.txt >> /logs/exits.txt
grep -q '^SPIKE_PASS' /logs/spike.log || stop "spike: a case differs from TK"
echo $DONE >> /logs/exits.txt; exit 0
