#!/usr/bin/env bash
# The quantized network of tt-zkml executed on the CPU with AVX-512 VNNI against the same network executed on the card, on the
# networks of float_vs_zk/: the sweep of ../run.sh, the trained MNIST networks and the Modulus suites. No proof (it is the same work
# on the CPU for both). -> ../results/cpu_vs_zk_raw.txt; summarize.py makes ../results/cpu_vs_zk.md and .typ. See README.md.
#   SUITES="sweep mnist zkml modulus" ONLY="FC_3_layers 32:64,64,32" POWER_SECS=4 ./run.sh
set -u
cd "$(dirname "$0")/.."
export PATH=$HOME/.cargo/bin:$PATH TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
SUITES=${SUITES:-"sweep mnist zkml modulus"}
export POWER_SECS=${POWER_SECS:-4}
BATCH=32
SWEEP=${SWEEP:-"32:32,32 32:64,64,32 32:64,128,64,32 32:64,64,64,64,64,64,64,64,64 32:128,128,128,128 32:256,256,256 32:256,256,256,256 32:512,512,512 64:512,512,512,512 128:1024,1024,1024
32:64,64,32:softmax 32:64,128,64,32:softmax 32:64,64,64,64,64,64,64,64,64:softmax 32:128,128,128,128:softmax 32:256,256,256:softmax 32:256,256,256,256:softmax 32:512,512,512:softmax 64:512,512,512,512:softmax 128:1024,1024,1024:softmax"}
(cd tt-zkml-bench && cargo build --release) || exit 1
T=tt-zkml-bench/target/release/tt-zkml-bench
OUT=results/cpu_vs_zk_raw.txt
TMP=$(mktemp)
[ -n "${APPEND:-}" ] || echo "# $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) threads, load $(cut -d' ' -f1-3 /proc/loadavg), $(date -u +%Y-%m-%dT%H:%MZ), POWER_SECS=$POWER_SECS" > "$OUT"
wanted() { [ -z "${ONLY:-}" ] && return 0; case " $ONLY " in *" $1 "*) return 0 ;; esac; return 1; }
# one <suite> <name> <bits> <the arguments of tt-zkml-bench after the dtype>
one() {
    local suite=$1 name=$2 bits=$3; shift 3
    wanted "$name" || return 0
    local tag="\"model\":\"$name\",\"suite\":\"$suite\""
    ACT_BITS=$bits timeout 1800 $T vnni f32 "$@" > "$TMP" 2>&1
    local rc=$?
    grep -a "^power" "$TMP" | sed "s/^power \([a-z_]*\) \(.*\)$/power {$tag,\"system\":\"tt-zkml\",\"\1\":\"\2\"}/" >> "$OUT"
    grep -a "^bench" "$TMP" | sed "s/^bench {/bench {$tag,\"bits\":$bits,/" >> "$OUT"
    grep -a "^device_failed" "$TMP" | sed "s/^device_failed \(.*\)$/failed {$tag,\"system\":\"tt-zkml\",\"why\":\"\1\"}/" | sed 's/ (with 64 B alignment).*"}$/"}/' >> "$OUT"
    grep -aq "^bench" "$TMP" || echo "failed {$tag,\"system\":\"CPU VNNI\",\"why\":\"exit $rc\"}" >> "$OUT"
}
for s in $SUITES; do
    case $s in
    sweep)
        for net in $SWEEP; do
            batch=${net%%:*}; rest=${net#*:}; dims=${rest%%:*}; act=relu
            [ "$rest" != "$dims" ] && act=softmax
            one sweep "$net" 7 "$batch" "$dims" "$act"
        done ;;
    mnist)
        for m in mlp_128_64 mlp_256_128 deep_8 deep_32 deep_128 deep_512 deep_1000; do one mnist "$m" 7 $BATCH "@mnist/models/$m" mnist/data; done ;;
    zkml)
        for m in 196_25_10 784_56_10 196_24_14_10; do one zkml_benchmark "$m" 7 $BATCH "@zkml_benchmark/models/$m" "zkml_benchmark/data_${m%%_*}"; done ;;
    modulus)
        while read -r suite name params dims; do
            # the padding with which it ran in modulus/run.sh: with 7-bit activations, or else with 10 (or it does not run: tried with 512)
            bits=7; pad=$(grep -a "\"model\":\"$name\"" results/modulus_raw.txt | grep -a '"system":"tt-zkml f32"' | grep -a -o '"pad":[0-9]*' | head -1 | cut -d: -f2)
            [ -z "$pad" ] && { bits=10; pad=$(grep -a "\"model\":\"$name\"" results/modulus_raw.txt | grep -a '"system":"tt-zkml f32 10 bits"' | grep -a -o '"pad":[0-9]*' | head -1 | cut -d: -f2); }
            one "modulus_$suite" "$name" $bits $BATCH "$dims" "bias+pad${pad:-512}"
        done < modulus/architectures.txt ;;
    esac
done
rm -f "$TMP"
python3 -I cpu_vs_zk/summarize.py "$OUT" results/cpu_vs_zk.typ > results/cpu_vs_zk.md
