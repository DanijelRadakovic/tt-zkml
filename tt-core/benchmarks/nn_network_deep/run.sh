#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Danijel Radakovic
#
# SPDX-License-Identifier: MIT
#
# The best CPU setup (AVX-512 VNNI, 1 .. all threads) against execute_network on one core and on the grid of cores it chooses.
#   results/check.txt   the CPU network against the device, bit for bit, for every network of the sweep
#   results/deep.txt    wall times (summarize.py turns it into results/deep.md)
# Part 1: the networks of benchmarks/nn_network_multicore (up to 32 layers), re-measured on this host. Part 2: 200 layers, several shapes
# and every activation.
#
# usage: TT_METAL_HOME=... ./run.sh        PARTS="1 2" REPS=10 THREADS="1 2 4 8 16" to choose
set -u
cd "$(dirname "$0")"
B=${BIN:-../../.build/default/zkml_nn_deep_bench}
OLD=${OLD_BIN:-../../.build/default/zkml_nn_network_multicore_bench}
export TT_METAL_RUNTIME_ROOT=${TT_METAL_RUNTIME_ROOT:-$TT_METAL_HOME} TT_LOGGER_LEVEL=error
REPS=${REPS:-10}
THREADS=${THREADS:-"1 2 4 8 $(nproc)"}
PARTS=${PARTS:-"1 2"}
mkdir -p results
OUT=results/deep.txt
CHK=results/check.txt
{
    echo "# machine: $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg)"
    echo "# $(date -u +%Y-%m-%dT%H:%MZ), REPS=$REPS, THREADS=$THREADS"
} | tee "$OUT" > "$CHK"

# one network: <part> <M> <widths> <L> <act> [extra grids...]
net() {
    local part=$1 M=$2 W=$3 L=$4 act=$5
    shift 5
    echo "part $part M=$M widths=$W L=$L act=$act" >> "$OUT"
    for t in $THREADS; do
        "$B" cpu "$t" "$M" "$W" "$L" "$act" "$REPS" 2>&1 | grep -a "^deep" >> "$OUT"
    done
    for g in 1x1 auto "$@"; do
        timeout 1800 "$B" dev bf16 "$M" "$W" "$L" "$act" "$g" "$REPS" 2>&1 | grep -a "^deep" >> "$OUT" || echo "deep dev bf16 grid=$g M=$M widths=$W L=$L act=$act: n/a (failed to run)" >> "$OUT"
    done
    timeout 1800 "$B" check bf16 "$M" "$W" "$L" "$act" auto 2>&1 | grep -a "^deep" >> "$CHK" || echo "deep check bf16 grid=auto M=$M widths=$W L=$L act=$act: FAILED TO RUN" >> "$CHK"
}
# the hand-written AVX2 network of benchmarks/nn_network_multicore on the same host (square ReLU networks only), for reference
avx2() {
    [ -x "$OLD" ] || return 0
    for t in 1 8 "$(nproc)"; do
        "$OLD" cpusimd "$t" "$1" "$2" "$3" "$REPS" 2>&1 | grep -a "^net" | sed 's/^net /avx2 /' >> "$OUT"
    done
}

for part in $PARTS; do
    if [ "$part" = 1 ]; then
        for n in "64 64 4" "128 128 8" "128 256 16" "128 512 32" "256 512 32" "512 512 32" "128 1024 32" "512 1024 32"; do
            set -- $n
            net 1 "$1" "$2" "$3" relu
            avx2 "$1" "$2" "$3"
        done
        for n in "352 320 32" "352 640 32"; do
            set -- $n
            net 1 "$1" "$2" "$3" relu 11x5 11x10
            avx2 "$1" "$2" "$3"
        done
        for act in sigmoid gelu leaky softmax; do net 1 128 512 16 $act; done
    fi
    if [ "$part" = 2 ]; then
        # 200 layers. Square networks from small to the largest that fits a grid, with ReLU ...
        for n in "128 128" "128 256" "128 512" "256 512" "512 512" "128 1024" "512 1024" "352 320"; do
            set -- $n
            net 2 "$1" "$2" 200 relu
        done
        # ... layers of changing widths (x is M x the first width; the widths repeat) ...
        for n in "128 512,256" "256 512,128" "128 1024,512" "128 1024,512,256,512" "512 1024,256" "256 768,256,512"; do
            set -- $n
            net 2 "$1" "$2" 200 relu
        done
        # ... and the activations
        for act in none sigmoid tanh swish gelu leaky softmax mix; do net 2 128 512 200 $act; done
        for act in gelu mix; do
            net 2 128 1024,512,256,512 200 $act
            net 2 512 512 200 $act
        done
    fi
done
echo "SWEEP DONE" >> "$OUT"
