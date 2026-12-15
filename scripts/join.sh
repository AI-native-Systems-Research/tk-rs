#!/usr/bin/env bash
# The nsys join (#16): each bucket's replayed forwards beside its bytes floor.
#
#   join.sh REPORT.sqlite FLOOR_DIR [NODE_STEPS]
#
# REPORT is `nsys.sh`'s SQLite export; FLOOR_DIR holds the model's `m<bucket>.csv`, each step's
# floor (`bytes_floor`, under `target/tmp/bytes-floor/<stem>/`). The worker captures one graph per
# tape, in its tapes' order, so the k-th captured graph is the k-th bucket. A replayed kernel's node
# clones the captured node of the same index, and a captured graph's nodes are `play`'s launches in
# order. Per bucket it prints the forwards' wall time, their busy time, the floor and the gap.
#
# Given each captured node's step it also prints the table per opcode. A step's time runs from its
# first kernel's start to the next step's, so the steps' times sum to the wall time; the launches
# after the last step (the greedy argmax) are `(after the tape)`. The steps come from NODE_STEPS
# (`<bucket> <node> <step>` lines), else from NVTX ranges named `step`, the index their payload,
# open on the capturing thread as each node was created; with neither, the totals only.
set -euo pipefail
[ $# -ge 2 ] || { echo "usage: join.sh REPORT.sqlite FLOOR_DIR [NODE_STEPS]" >&2; exit 2; }
db=$1 floors=$2 node_steps=${3:-}
q() { sqlite3 -batch -noheader -separator ' ' "$db" "$@"; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

for f in "$floors"/m*.csv; do b=${f##*/m}; echo "${b%.csv}"; done | sort -n > "$tmp/buckets"
# The captured graphs, in capture order: those none of whose nodes is a clone.
q "select g from (select graphNodeId>>32 g, count(originalGraphNodeId) c, min(start) t
   from CUDA_GRAPH_NODE_EVENTS group by g) where c = 0 order by t" > "$tmp/captured"
[ "$(wc -l < "$tmp/captured")" -eq "$(wc -l < "$tmp/buckets")" ] || {
  echo "join.sh: $(wc -l < "$tmp/captured") captured graphs, $(wc -l < "$tmp/buckets") floor files" >&2
  exit 1
}
paste -d' ' "$tmp/captured" "$tmp/buckets" > "$tmp/graphs"

text="coalesce(n.text, (select value from StringIds where id = n.textId))"
if [ -n "$node_steps" ]; then
  cp "$node_steps" "$tmp/steps"
elif [ -n "$(q "select name from sqlite_master where name = 'NVTX_EVENTS'")" ]; then
  q "select o.graphNodeId>>32, o.graphNodeId & 4294967295, n.uint64Value
     from CUDA_GRAPH_NODE_EVENTS o join NVTX_EVENTS n
       on n.globalTid = o.globalTid and o.start between n.start and n.end
     where o.originalGraphNodeId is null and $text = 'step'" |
    awk 'NR == FNR { b[$1] = $2; next } ($1 in b) { print b[$1], $2, $3 }' "$tmp/graphs" - > "$tmp/steps"
else
  : > "$tmp/steps"
fi

while read -r g bucket; do
  # Each replayed kernel of this graph's exec, in time order: start, end, its captured node.
  q "select k.start, k.end, x.originalGraphNodeId & 4294967295
     from CUPTI_ACTIVITY_KIND_KERNEL k join CUDA_GRAPH_NODE_EVENTS x
       on x.graphNodeId = k.graphNodeId and x.originalGraphNodeId is not null
     where x.originalGraphNodeId>>32 = $g order by k.start" > "$tmp/kernels"
  [ -s "$tmp/kernels" ] || { printf 'JOIN %s m%s: no forward replayed\n\n' "$(basename "$db")" "$bucket"; continue; }
  # Line 1 the totals; then per opcode: gap, opcode, steps, time, floor (ns, per forward).
  awk -v bucket="$bucket" -v report="$(basename "$db")" '
    # `cur` a string from the start: unset, it would equal step 0.
    BEGIN { cur = "" }
    FILENAME == ARGV[1] { if ($1 == bucket) { step[$2] = $3; attributed = 1; if (!($3 in has)) { has[$3]; named++ } } next }
    FILENAME == ARGV[2] { if (FNR > 1) { split($0, f, ","); op[f[1]] = f[2]; fl[f[1]] = f[7]; nsteps++ } next }
    function mark(s, t) { if (cur != "") t_of[cur] += t - since; since = t; cur = s }
    function close_fwd() { if (!fw) return; mark("", last); W += last - first; B += busy
      if (K && n != K) bad = 1; K = n }
    # A forward starts at node 0; kernels before the first one are a forward cut by the capture.
    $3 == 0 { close_fwd(); fw++; first = $1; busy = 0; n = 0 }
    fw { busy += $2 - $1; last = $2; n++
         s = ($3 in step) ? step[$3] : "after"; if (s != cur) mark(s, $1) }
    END { close_fwd()
      if (bad) { print "join.sh: m" bucket "'"'"'s forwards differ in kernel count" > "/dev/stderr"; exit 1 }
      # Every step names its nodes, or the attribution is partial (collection started after the capture).
      if (attributed && named != nsteps) {
        print "join.sh: m" bucket ": " named " of " nsteps " steps name a node" > "/dev/stderr"; exit 1 }
      for (i = 0; i < nsteps; i++) F += fl[i]
      w = W / fw
      printf "JOIN %s m%d: %d forwards of %d kernels, wall %.3f ms (busy %.3f), floor %.3f ms, gap %.3f ms, floor/wall %.1f%%\n",
        report, bucket, fw, K, w / 1e6, B / fw / 1e6, F / 1e6, (w - F) / 1e6, 100 * F / w
      if (!attributed) exit
      for (s in t_of) { o = (s == "after") ? "(after the tape)" : op[s]; T[o] += t_of[s] / fw
        if (s != "after") { FL[o] += fl[s]; N[o]++ }; TT += t_of[s] }
      # The steps tile each forward: their times sum to its wall time.
      if (TT - W > fw || W - TT > fw) {
        print "join.sh: m" bucket ": steps sum to " TT " ns of " W > "/dev/stderr"; exit 1 }
      for (o in T) printf "%.1f|%s|%d|%.1f|%.1f\n", T[o] - FL[o], o, N[o], T[o], FL[o]
    }' "$tmp/steps" "$floors/m$bucket.csv" "$tmp/kernels" > "$tmp/out"
  head -1 "$tmp/out"
  if [ "$(wc -l < "$tmp/out")" -gt 1 ]; then
    echo "| opcode | steps | time µs | floor µs | gap µs | gap share | floor/time |"
    echo "|---|---:|---:|---:|---:|---:|---:|"
    tail -n +2 "$tmp/out" | sort -t"|" -k1,1nr | awk -F"|" '
      { r[NR] = $0; G += $1; S += $3; T += $4; F += $5 }
      function row(o, s, t, f) { printf "| %s | %d | %.1f | %.1f | %.1f | %.1f%% | %.1f%% |\n",
        o, s, t / 1e3, f / 1e3, (t - f) / 1e3, 100 * (t - f) / G, 100 * f / t }
      END { for (i = 1; i <= NR; i++) { split(r[i], x, "|"); row(x[2], x[3], x[4], x[5]) }
            row("all", S, T, F) }'
  fi
  echo
done < "$tmp/graphs"
