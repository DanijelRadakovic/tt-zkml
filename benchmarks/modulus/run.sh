#!/usr/bin/env bash
# The two suites of MLPs of Modulus Labs' "The Cost of Intelligence" (architectures.txt) with tt-zkml (activations of 7 and of 10 bits) and
# LuminAIR, with generated weights -> ../results/modulus_raw.txt; summarize.py turns it into ../results/modulus.md.
#   NETS="FC_3_layers FC_48564_params" REPS=1 ./run.sh
#   SYSTEMS=tt ./run.sh          only tt-zkml again (or SYSTEMS=luminair): the lines of the other system are kept from the last run
#
# tt-zkml proves a batch of 32 (its smallest) with the widths padded with zeros: to multiples of 32 for one core. A layer whose weights
# do not fit the memory of one core needs a grid of cores, and a grid of C columns needs every width to be a multiple of 32 C: the
# script takes the smallest padding of 32, 64, 128, 256, 512 with which the forward pass runs. LuminAIR runs the widths as they are, for
# a batch of 32 and for one input (what the paper measures). What does not run is recorded with its reason.
set -u
cd "$(dirname "$0")/.."
export PATH=$HOME/.cargo/bin:$PATH TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
REPS=${REPS:-3}
BATCH=32
SYSTEMS=${SYSTEMS:-"tt luminair"}
# LuminAIR is not tried beyond this many multiply-adds: 6.3 M needed 29 GiB and 16.8 M did not fit 31 GiB (../README.md)
. common/limits.sh   # LUMINAIR_MAX_MACS and LUMINAIR_MEM_KB, from the memory of this machine
NETS=${NETS:-$(cut -d' ' -f2 modulus/architectures.txt)}
(cd tt-zkml-bench && cargo build --release) || exit 1
(cd luminair-bench && cargo build --release) || exit 1
OUT=results/modulus_raw.txt
TMP=$(mktemp)
KEEP=$(mktemp)
case "$SYSTEMS" in
    tt) grep -a '"system":"LuminAIR' "$OUT" > "$KEEP" 2>/dev/null ;;
    luminair) grep -a '"system":"tt-zkml' "$OUT" > "$KEEP" 2>/dev/null ;;
esac
echo "# $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) threads, memory limit $(awk '{printf "%.0f", $1 / 1073741824}' /sys/fs/cgroup/memory.max 2>/dev/null) GiB, load $(cut -d' ' -f1-3 /proc/loadavg), $(date -u +%Y-%m-%dT%H:%MZ), $REPS repetitions, systems: $SYSTEMS" > "$OUT"
cat "$KEEP" >> "$OUT"
T=tt-zkml-bench/target/release/tt-zkml-bench
L=luminair-bench/target/release/luminair-bench
tag() { grep -a "^bench" | sed "s/^bench {/bench {\"model\":\"$1\",\"suite\":\"$2\",\"params\":$3,\"pad\":${4:-0},/"; }
fail() { echo "failed {\"model\":\"$1\",\"system\":\"$2\",\"batch\":$3,\"why\":\"$4\"}" >> "$OUT"; }
for name in $NETS; do
    read -r suite _ params dims <<< "$(grep " $name " modulus/architectures.txt)"
    macs=$(python3 -I -c "d=[int(x) for x in '$dims'.split(',')]; print(sum(a*b for a,b in zip(d[:-1],d[1:])))")
    for bits in 7 10; do
        case "$SYSTEMS" in *tt*) ;; *) continue ;; esac
        # the smallest padding with which the network runs on the device (the forward pass alone)
        pad=0
        for p in 32 64 128 256 512; do
            ACT_BITS=$bits NO_PROVE=1 timeout 600 $T f32 $BATCH "$dims" "bias+pad$p" > "$TMP" 2>&1
            if grep -aq "^bench" "$TMP"; then pad=$p; tag "$name" "$suite" "$params" "$p" < "$TMP" >> "$OUT"; break; fi
        done
        if [ $pad = 0 ]; then
            why=$(grep -a -o 'TT_FATAL: [^(]*' "$TMP" | head -1 | sed 's/TT_FATAL: //; s/ *$//; s/"//g')
            fail "$name" "tt-zkml $bits bits" $BATCH "device: ${why:-the forward pass failed} (with every padding up to 512)"
            continue
        fi
        for _ in $(seq "$REPS"); do
            ACT_BITS=$bits timeout 3600 $T f32 $BATCH "$dims" "bias+pad$pad" > "$TMP" 2>&1
            rc=$?
            if grep -aq "^bench" "$TMP"; then tag "$name" "$suite" "$params" "$pad" < "$TMP" >> "$OUT"; continue; fi
            if [ $rc = 137 ]; then fail "$name" "tt-zkml $bits bits" $BATCH "prover: out of memory"; else
                fail "$name" "tt-zkml $bits bits" $BATCH "prover: $(grep -a -o 'message: "[^"]*' "$TMP" | head -1 | cut -c11-200 | sed 's/"//g') (exit $rc)"; fi
            break
        done
    done
    for b in $BATCH 1; do
        case "$SYSTEMS" in *luminair*) ;; *) continue ;; esac
        if [ $((macs * b)) -gt "$LUMINAIR_MAX_MACS" ]; then
            fail "$name" "LuminAIR" $b "not tried: more multiply-adds than LuminAIR fits in this memory"
            continue
        fi
        for _ in $(seq "$REPS"); do
            line=$( (ulimit -v "$LUMINAIR_MEM_KB"; timeout 3600 $L matched $b "$dims" bias 2>/dev/null | tag "$name" "$suite" "$params") )
            if [ -n "$line" ]; then echo "$line" >> "$OUT"; else fail "$name" "LuminAIR" $b "prover: out of memory"; break; fi
        done
    done
done
rm -f "$TMP" "$KEEP"
python3 -I modulus/summarize.py "$OUT" > results/modulus.md
