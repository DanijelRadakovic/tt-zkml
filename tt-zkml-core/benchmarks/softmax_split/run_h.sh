#!/usr/bin/env bash
# Option 3: the split with the counts of every row kept in L1 (splith) against the split (three passes) and the complete rows (full), by
# the width of a slice. Run from tt-zkml-core. Results in results/splith.txt.
set -u
B=${B:-.build/default/zkml_softmax_split_bench}
OUT=benchmarks/softmax_split/results/splith.txt
export TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
echo "# $(date -u +%Y-%m-%dT%H:%MZ), 20 iterations" > "$OUT"
while read -r M N G D; do
    [ -z "$M" ] && continue
    for m in full split splith; do
        timeout 300 "$B" "$m" "$M" "$N" "$G" "$D" 4 20 2>&1 | grep -a "^split" >> "$OUT" || echo "FAILED OR WRONG: $m $M $N $G $D" >> "$OUT"
    done
done <<CFG
128 1024 1x2 gauss
128 1024 4x2 gauss
128 1024 4x4 gauss
128 1024 4x8 gauss
128 1024 4x16 gauss
128 768 4x2 gauss
128 768 4x3 gauss
128 512 4x2 gauss
128 512 4x4 gauss
128 512 4x8 gauss
128 512 4x16 gauss
128 256 4x2 gauss
128 256 4x4 gauss
128 256 4x8 gauss
128 128 4x2 gauss
128 128 4x4 gauss
128 64 4x2 gauss
128 1024 4x2 relu
128 1024 4x2 uniform
128 512 4x4 uniform
512 512 8x8 gauss
352 320 11x10 gauss
CFG
