#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Danijel Radakovic
#
# SPDX-License-Identifier: MIT

# The multi-core sweep: deep networks on one core, with a column split, a batch split and both (zkml_nn_network_multicore_bench mc), against
# the AVX2 CPU network on 1 / 12 / all threads. Writes results/mc_check.txt and results/mc.txt; summarize_mc.py makes results/mc.md.
#   TT_METAL_HOME=... benchmarks/nn_network_multicore/run_mc.sh           (about an hour)
#   NETS="128:512:32 512:1024:64" GRIDS="1x1 1x16 4x16" REPS=10 ...       to choose networks (M:width:layers) and grids (RxC)
set -u
cd "$(dirname "$0")/../.."
export TT_METAL_RUNTIME_ROOT="${TT_METAL_RUNTIME_ROOT:-$TT_METAL_HOME}" TT_LOGGER_LEVEL="${TT_LOGGER_LEVEL:-error}"
BIN=.build/default/zkml_nn_network_multicore_bench
OUT=benchmarks/nn_network_multicore/results
REPS="${REPS:-10}"
NETS="${NETS:-128:256:8 128:256:32 128:256:64 128:512:8 128:512:32 128:512:64 128:1024:8 128:1024:32 128:1024:64 512:512:32 512:512:64 512:1024:32 512:1024:64}"
GRIDS="${GRIDS:-1x1 1x4 1x8 1x16 2x1 4x1 8x1 2x8 4x8 2x16 4x16 8x8}"
THREADS="${THREADS:-1 12 $(nproc)}"
mkdir -p "$OUT"

if [ -z "${NOCHECK:-}" ]; then
    : > "$OUT/mc_check.txt"
    for a in "fp32 64 128 3 1 1" "fp32 64 128 3 1 4" "fp32 64 128 3 2 1" "fp32 64 128 3 2 2" "fp32 128 256 12 1 8" "fp32 128 512 6 1 16" \
        "fp32 128 512 6 4 16" "fp32 128 1024 4 2 16" "fp32 32 64 40 1 2" "bf16 128 512 32 1 16" "bf16 128 512 32 4 1" "bf16 128 512 32 4 16" \
        "bf16 128 256 32 2 8"; do
        timeout 600 "$BIN" mccheck $a 2>&1 | grep '^mccheck' | tee -a "$OUT/mc_check.txt"
    done
fi

: > "$OUT/mc.txt"
for net in $NETS; do
    IFS=: read -r M W L <<< "$net"
    for t in $THREADS; do
        "$BIN" cpusimd "$t" "$M" "$W" "$L" "$REPS" 2>&1 | grep '^net' | tee -a "$OUT/mc.txt"
    done
    if [ "$L" -le 32 ]; then
        timeout 900 "$BIN" device bf16 "$M" "$W" "$L" "$REPS" 2>&1 | grep '^net' | tee -a "$OUT/mc.txt"
    fi
    for g in $GRIDS; do
        R="${g%x*}"; C="${g#*x}"
        # only the grids the shape allows: tile rows divisible by R, tile columns by C
        if [ $(( (M / 32) % R )) -ne 0 ] || [ $(( (W / 32) % C )) -ne 0 ]; then continue; fi
        timeout 900 "$BIN" mc bf16 "$M" "$W" "$L" "$R" "$C" "$REPS" 2>&1 | grep '^net' | tee -a "$OUT/mc.txt"
    done
done
echo "SWEEP DONE" >> "$OUT/mc.txt"
