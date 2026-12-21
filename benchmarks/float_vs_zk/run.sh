#!/usr/bin/env bash
# Ordinary float execution with tt-metal (ttnn, bfloat16) against tt-zkml (quantized execution with its trace, and the proof), on the
# networks of the other suites: the sweep of ../run.sh, the trained MNIST networks (mnist/, zkml_benchmark/) and the Modulus suites.
# -> ../results/float_vs_zk_raw.txt; summarize.py makes ../results/float_vs_zk.md. See README.md.
#   SUITES="sweep mnist zkml modulus" ONLY="FC_3_layers 32:64,64,32" POWER_SECS=6 ./run.sh
# Needs what ../run.sh needs, tt-metal built with its python_env (TT_METAL_HOME), and ../results/modulus_raw.txt (the padding with
# which each Modulus network runs is taken from there).
set -u
cd "$(dirname "$0")/.."
export PATH=$HOME/.cargo/bin:$PATH TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
SUITES=${SUITES:-"sweep mnist zkml modulus"}
export POWER_SECS=${POWER_SECS:-6}
BATCH=32
TT_METAL_HOME=${TT_METAL_HOME:?the tt-metal checkout}
PY="env PYTHONPATH=$TT_METAL_HOME:$TT_METAL_HOME/ttnn TT_METAL_RUNTIME_ROOT=$TT_METAL_HOME $TT_METAL_HOME/python_env/bin/python"
SWEEP=${SWEEP:-"32:32,32 32:64,64,32 32:64,128,64,32 32:64,64,64,64,64,64,64,64,64 32:128,128,128,128 32:256,256,256 32:256,256,256,256 32:512,512,512 64:512,512,512,512 128:1024,1024,1024
32:64,64,32:softmax 32:64,128,64,32:softmax 32:64,64,64,64,64,64,64,64,64:softmax 32:128,128,128,128:softmax 32:256,256,256:softmax 32:256,256,256,256:softmax 32:512,512,512:softmax 64:512,512,512,512:softmax 128:1024,1024,1024:softmax"}
(cd tt-zkml-bench && cargo build --release) || exit 1
T=tt-zkml-bench/target/release/tt-zkml-bench
OUT=results/float_vs_zk_raw.txt
D=$(mktemp -d "${TMPDIR_NETS:-/tmp}/fvz.XXXXXX")
TMP=$(mktemp)
[ -n "${APPEND:-}" ] || echo "# $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) threads, load $(cut -d' ' -f1-3 /proc/loadavg), $(date -u +%Y-%m-%dT%H:%MZ), POWER_SECS=$POWER_SECS" > "$OUT"
wanted() { [ -z "${ONLY:-}" ] && return 0; case " $ONLY " in *" $1 "*) return 0 ;; esac; return 1; }
# one <suite> <name> <bits> <the arguments of tt-zkml-bench after the dtype>: tt-zkml (which also writes the network), then tt-metal
one() {
    local suite=$1 name=$2 bits=$3; shift 3
    wanted "$name" || return 0
    local tag="\"model\":\"$name\",\"suite\":\"$suite\""
    rm -rf "$D/net"
    ACT_BITS=$bits DUMP_NET="$D/net" timeout 3600 $T f32 "$@" > "$TMP" 2>&1
    local rc=$?
    if grep -aq "^bench" "$TMP"; then
        grep -a "^power" "$TMP" | sed "s/^power \([a-z_]*\) \(.*\)$/power {$tag,\"system\":\"tt-zkml\",\"\1\":\"\2\"}/" >> "$OUT"
        grep -a "^bench" "$TMP" | sed "s/^bench {/bench {$tag,\"bits\":$bits,/" >> "$OUT"
    else
        local why; why=$(grep -a -o 'TT_FATAL: [^(]*' "$TMP" | head -1 | sed 's/TT_FATAL: //; s/ *$//; s/"//g')
        [ $rc = 137 ] && why="prover: out of memory"
        echo "failed {$tag,\"system\":\"tt-zkml\",\"why\":\"${why:-exit $rc}\"}" >> "$OUT"
    fi
    if [ -f "$D/net/meta.txt" ]; then
        $PY float_vs_zk/ttnn_float.py "$D/net" "$POWER_SECS" > "$TMP" 2>&1
        grep -a "^traced_failed\|^traced_differs" "$TMP" | sed "s/^\([a-z_]*\) \(.*\)$/failed {$tag,\"system\":\"tt-metal traced\",\"why\":\"\2\"}/; s/\"\([^\"]*\)\"}$/\"\1\"}/" >> "$OUT"
        if grep -aq "^bench" "$TMP"; then grep -a "^bench" "$TMP" | sed "s/^bench {/bench {$tag,/" >> "$OUT"; else
            echo "failed {$tag,\"system\":\"tt-metal\",\"why\":\"$(grep -a 'Error\|TT_FATAL\|TT_THROW' "$TMP" | head -1 | cut -c1-200 | sed 's/"//g')\"}" >> "$OUT"; fi
    fi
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
rm -rf "$D" "$TMP"
python3 -I float_vs_zk/summarize.py "$OUT" results/float_vs_zk.typ > results/float_vs_zk.md   # (the .typ: the table of benchmarks.typ)
