#!/usr/bin/env bash
# The sweep: widths, distributions of the values and exponents; every variant. Run from tt-zkml-core. Results in results/softmax.txt.
set -u
B=${B:-.build/default/zkml_softmax_riscv_bench}
OUT=benchmarks/softmax_riscv/results/softmax.txt
export TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
echo "# $(date -u +%Y-%m-%dT%H:%MZ), M = 128 rows, 10 repetitions" > "$OUT"
for N in 32 64 128 256 512 1024; do
    for d in gauss relu uniform flat; do
        "$B" all 128 "$N" "$d" 4 10 2>&1 | grep -a "^softmax" >> "$OUT" || echo "FAILED OR WRONG: N=$N dist=$d" >> "$OUT"
    done
done
for e in -4 0 2 6 8 12 21; do
    "$B" all 128 512 gauss "$e" 10 2>&1 | grep -a "^softmax" >> "$OUT" || echo "FAILED OR WRONG: e=$e" >> "$OUT"
done
