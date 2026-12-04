#!/usr/bin/env bash
# The sweep: for each network, grids the operation can place and grids it refuses, each with every placement. Run from tt-zkml-core.
# Results in benchmarks/nn_network_placement/results/place.txt.
set -u
B=${B:-.build/default/zkml_nn_placement_bench}
REPS=${REPS:-30}
OUT=benchmarks/nn_network_placement/results/place.txt
export TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
echo "# $(date -u +%Y-%m-%dT%H:%MZ), REPS=$REPS, bf16" > "$OUT"
# M widths L grids...
while read -r M W L grids; do
    [ -z "$M" ] && continue
    echo "net M=$M widths=$W L=$L" >> "$OUT"
    for g in $grids; do
        for p in rect linear lineart; do
            timeout 900 "$B" "$M" "$W" "$L" relu "$g" "$p" "$REPS" 2>&1 | grep -a "^place" >> "$OUT" || echo "place grid=$g M=$M widths=$W L=$L placement=$p: FAILED OR WRONG" >> "$OUT"
        done
    done
done <<CFG
512 512 32 8x8 4x16 8x4 16x1 16x2 16x4
512 256 32 8x8 8x4 16x1 16x2 16x4 16x8
512 1024 32 8x8 4x16 16x2 16x4
512 768 32 8x8 4x12 8x12 16x4 16x6
384 512 32 4x16 6x8 6x16 12x4 12x8
1024 512 32 8x8 16x2 16x4
512 512 200 8x8 16x4
128 512 32 4x16 2x16 4x8
CFG
