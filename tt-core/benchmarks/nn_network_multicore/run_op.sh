#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Danijel Radakovic
#
# SPDX-License-Identifier: MIT
#
# The execute_network operation on one core, on the grid it chooses and on all 110 cores, against the CPU.
#   results/op_check.txt   bit-exactness: the operation on a grid against the operation on one core, all activations
#   results/op.txt         wall times (summarize_op.py turns it into results/op.md)
#
# usage: TT_METAL_HOME=... ./run_op.sh [path to zkml_nn_network_multicore_bench]
set -u
cd "$(dirname "$0")"
B=${1:-../../.build/default/zkml_nn_network_multicore_bench}
export TT_METAL_RUNTIME_ROOT=${TT_METAL_RUNTIME_ROOT:-$TT_METAL_HOME} TT_LOGGER_LEVEL=error
REPS=${REPS:-10}
mkdir -p results

# ---- bit-exactness ----
: > results/op_check.txt
check() { timeout 600 "$B" opcheck "$@" 2>&1 | grep -a "^opcheck" >> results/op_check.txt || echo "opcheck $*: FAILED TO RUN" >> results/op_check.txt; }
for act in relu none sigmoid tanh swish gelu leaky softmax softmaxmid mix; do
    for g in 2x1 1x2 2x2 4x4; do check bf16 128 128 9 $act $g; done
done
check fp32 128 128 9 mix 4x4
check fp32 128 256 8 relu 2x8
check bf16 128 512 32 relu auto
check bf16 128 512 16 mix 4x16
check bf16 320 256 8 mix 10x8
check bf16 352 320 8 relu 11x10
check bf16 352 320 8 mix 11x10
check fp32 352 320 4 mix 11x10
check bf16 64 64 4 mix auto

# ---- timing ----
: > results/op.txt
op() { timeout 900 "$B" op "$@" "$REPS" 2>&1 | grep -a "^net op" >> results/op.txt; }
cpu() { for t in 1 12 "$(nproc)"; do "$B" cpusimd "$t" "$@" "$REPS" 2>&1 | grep -a "^net" >> results/op.txt; done; }
# M W L: from a network one core is best for to the largest that fits
for net in "64 64 4" "128 128 8" "128 256 16" "128 512 32" "256 512 32" "512 512 32" "128 1024 32" "512 1024 32"; do
    set -- $net
    cpu "$1" "$2" "$3"
    for g in 1x1 auto; do op bf16 "$1" "$2" "$3" relu $g; done
done
# all 110 worker cores: 11 slices of the batch (M = 352) times 10 slices of the columns (width 320 or 640)
for net in "352 320 32" "352 640 32"; do
    set -- $net
    cpu "$1" "$2" "$3"
    for g in 1x1 auto 11x5 11x10; do op bf16 "$1" "$2" "$3" relu $g; done
done
# the table activations and the softmax (no CPU reference in this benchmark: one core against the grid)
for act in sigmoid gelu leaky softmax; do
    for g in 1x1 auto; do op bf16 128 512 16 $act $g; done
done
echo "SWEEP DONE" >> results/op.txt
