#!/bin/bash
# A cargo config, on stdout, that builds this repository against a local scratchy checkout instead
# of the pinned rev: one path patch for every scratchy crate Cargo.lock names, each found by package
# name in the checkout's root workspace. The canary (ci.yml) runs the checks with it against
# scratchy's main. By hand:
#   scripts/scratchy-patch.sh ../scratchy > /tmp/scratchy-patch.toml
#   scripts/ci.sh --config /tmp/scratchy-patch.toml
# A patched run rewrites Cargo.lock to the local paths: git checkout Cargo.lock afterwards.
set -euo pipefail
root=$(cd "${1:?usage: scratchy-patch.sh <scratchy checkout>}" && pwd)
cd "$(dirname "$0")/.."
src=https://github.com/AI-native-Systems-Research/scratchy
names=$(awk -v s="\"git+$src?" '/^name = /{n=$3} /^source = /{if (index($3, s) == 1) {gsub(/"/, "", n); print n}}' Cargo.lock)
[ -n "$names" ] || { echo "scratchy-patch.sh: Cargo.lock names no crate from $src" >&2; exit 1; }
meta=$(cargo metadata --no-deps --format-version 1 --manifest-path "$root/Cargo.toml")
echo "[patch.\"$src\"]"
for n in $names; do
  jq -er --arg n "$n" 'first(.packages[] | select(.name == $n) | .manifest_path | rtrimstr("/Cargo.toml"))
    | "\($n) = { path = \(tojson) }"' <<<"$meta" ||
    { echo "scratchy-patch.sh: no package $n in $root's workspace" >&2; exit 1; }
done
