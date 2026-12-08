#!/usr/bin/env bash
# The sweep: widths and distributions of the values; every variant. Run from tt-zkml-core. Results in results/softmax_trisc.txt.
set -u
B=${B:-.build/default/zkml_softmax_trisc_bench}
OUT=benchmarks/softmax_trisc/results/softmax_trisc.txt
export TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
echo "# $(date -u +%Y-%m-%dT%H:%MZ), M = 128 rows, 10 repetitions" > "$OUT"
for N in 32 64 96 128 256 512 1024; do
    for d in gauss relu uniform neg flat; do
        "$B" all 128 "$N" "$d" 4 10 2>&1 | grep -a "^softmax_trisc" >> "$OUT" || echo "FAILED OR WRONG: N=$N dist=$d" >> "$OUT"
    done
done
for e in -4 0 8 21; do
    "$B" all 128 96 gauss "$e" 10 2>&1 | grep -a "^softmax_trisc" >> "$OUT" || echo "FAILED OR WRONG: e=$e" >> "$OUT"
    "$B" all 128 512 gauss "$e" 10 2>&1 | grep -a "^softmax_trisc" >> "$OUT" || echo "FAILED OR WRONG: e=$e" >> "$OUT"
done
# many handshakes of the three TRISCs, and other numbers of rows
"$B" all 32 64 gauss 4 2000 2>&1 | grep -a "^softmax_trisc" >> "$OUT" || echo "FAILED OR WRONG: 2000 repetitions" >> "$OUT"
"$B" all 1024 32 gauss 4 10 2>&1 | grep -a "^softmax_trisc" >> "$OUT" || echo "FAILED OR WRONG: M=1024" >> "$OUT"
"$B" all 512 256 gauss 4 10 2>&1 | grep -a "^softmax_trisc" >> "$OUT" || echo "FAILED OR WRONG: M=512" >> "$OUT"
