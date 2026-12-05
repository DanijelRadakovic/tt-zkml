#!/usr/bin/env bash
# One process per card, really at the same time: every process sees one chip only (TT_VISIBLE_DEVICES and the mesh descriptor of a single
# chip; without them a process locks every chip of the machine and the processes run one after another), all start their measurement at
# the same moment and count the passes they finish in a window. Run from tt-zkml-core. Results in results/processes.txt.
set -u
B=${B:-.build/default/zkml_cards_bench}
G=${TT_METAL_HOME}/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto
OUT=benchmarks/multi_card/results/processes.txt
TMP=$(mktemp -d)
export TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
SECS=${SECS:-8}
mkdir -p benchmarks/multi_card/results
echo "# $(date -u +%Y-%m-%dT%H:%MZ), window ${SECS} s" > "$OUT"
while read -r M W L K; do
    [ -z "$M" ] && continue
    for n in 1 2 3 4; do
        start=$(python3 -c "import time; print(time.time() + 25)")
        pids=""
        for d in $(seq 0 $((n - 1))); do
            CARDS_WINDOW="$start,$SECS" TT_VISIBLE_DEVICES=$d TT_MESH_GRAPH_DESC_PATH=$G "$B" "$M" "$W" "$L" relu "$K" 1 0 > "$TMP/p$d.out" 2>&1 &
            pids="$pids $!"
        done
        wait $pids
        tot=0
        bad=0
        for d in $(seq 0 $((n - 1))); do
            v=$(grep -a "^cards window" "$TMP/p$d.out" | sed -n 's/.*passes=\([0-9]*\).*/\1/p')
            grep -aq "check.*: 0 traces differ" "$TMP/p$d.out" || bad=1
            [ -z "$v" ] && bad=1
            tot=$((tot + ${v:-0}))
        done
        echo "processes n=$n M=$M widths=$W L=$L: passes_per_s=$(python3 -c "print(round($tot / $SECS, 1))") wrong=$bad" >> "$OUT"
    done
done <<CFG
128 512 32 8
128 512 200 4
512 512 32 4
128 128 8 16
64 64 4 32
64 64 32 16
CFG
rm -rf "$TMP"
cat "$OUT"
