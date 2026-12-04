#!/usr/bin/env bash
# The sweep: one softmax layer on several grids, as built (full) and split. Run from tt-zkml-core. Results in results/split.txt.
set -u
B=${B:-.build/default/zkml_softmax_split_bench}
OUT=benchmarks/softmax_split/results/split.txt
export TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
echo "# $(date -u +%Y-%m-%dT%H:%MZ), 20 iterations" > "$OUT"
while read -r M N G D; do
    [ -z "$M" ] && continue
    for m in full split; do
        timeout 300 "$B" "$m" "$M" "$N" "$G" "$D" 4 20 2>&1 | grep -a "^split" >> "$OUT" || echo "FAILED OR WRONG: $m $M $N $G $D" >> "$OUT"
    done
done <<CFG
128 512 4x16 gauss
128 512 4x8 gauss
128 512 4x4 gauss
128 512 4x2 gauss
128 512 4x1 gauss
128 512 2x16 gauss
128 512 1x16 gauss
128 512 4x16 relu
128 512 4x16 uniform
128 1024 4x16 gauss
128 256 4x8 gauss
128 128 4x4 gauss
128 64 4x2 gauss
512 512 8x8 gauss
512 1024 4x16 gauss
352 320 11x10 gauss
CFG
