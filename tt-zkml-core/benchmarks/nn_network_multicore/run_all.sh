#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Danijel Radakovic
#
# SPDX-License-Identifier: MIT
#
# A chained network of L square layers for several batch sizes M, widths W and depths L: the CPU with hand-written AVX2 (and the scalar
# C++ reference) on 1 .. all threads, against the device (one execute_network call, bf16).
# Run from tt-zkml-core/:   TT_METAL_HOME=... benchmarks/nn_network_multicore/run_all.sh
set -euo pipefail
: "${TT_METAL_HOME:?TT_METAL_HOME must be set}"
export TT_METAL_RUNTIME_ROOT=$TT_METAL_HOME TT_LOGGER_LEVEL=error
BIN=${BIN:-.build/default/zkml_nn_network_multicore_bench}
OUT=${OUT:-benchmarks/nn_network_multicore/results}
REPS=${REPS:-20}
BATCHES=${BATCHES:-"32 128"}
WIDTHS=${WIDTHS:-"64 128 256 512"}
DEPTHS=${DEPTHS:-"2 8 32"}
THREADS=${THREADS:-"1 6 12 $(nproc)"}
mkdir -p "$OUT"
[[ -n "${CPUONLY:-}" && -f "$OUT/check.txt" ]] || {
  echo "# machine: $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) usable CPUs"
  echo "# correctness: the AVX2 network against the scalar C++ one (no device)"
  "$BIN" simdcheck
  echo "# correctness: the AVX2 network against execute_network (fp32): output bytes, every accumulator, every scaler"
  "$BIN" check 32 64 3
  "$BIN" check 128 256 6
  "$BIN" check 64 128 4
} 2>&1 | grep -E "^#|^check|^simdcheck" > "$OUT/check.txt"
# CPUONLY=1 re-measures the CPU rows and keeps the device rows of the last run
if [[ -n "${CPUONLY:-}" && -f "$OUT/net.txt" ]]; then grep "^net device" "$OUT/net.txt" > "$OUT/net.dev" || true; fi
: > "$OUT/net.txt"
for m in $BATCHES; do
  for w in $WIDTHS; do
    for l in $DEPTHS; do
      for t in $THREADS; do
        "$BIN" cpu "$t" "$m" "$w" "$l" "$REPS" >> "$OUT/net.txt"
        "$BIN" cpusimd "$t" "$m" "$w" "$l" "$REPS" >> "$OUT/net.txt"
      done
      if [[ -n "${CPUONLY:-}" ]]; then
        grep "^net device bf16 M=$m W=$w L=$l:" "$OUT/net.dev" >> "$OUT/net.txt" || true
      else
        "$BIN" device bf16 "$m" "$w" "$l" "$REPS" 2>&1 | grep "^net " >> "$OUT/net.txt" || echo "net device bf16 M=$m W=$w L=$l: does not fit in L1" >> "$OUT/net.txt"
      fi
    done
  done
done
rm -f "$OUT/net.dev"
python3 -I benchmarks/nn_network_multicore/summarize.py "$OUT/net.txt" | tee "$OUT/net.md"
cat "$OUT/check.txt"
