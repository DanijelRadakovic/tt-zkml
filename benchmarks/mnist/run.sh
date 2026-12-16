#!/usr/bin/env bash
# Trained MNIST networks (train.py) with tt-zkml and LuminAIR: the accuracy on the test set, how close the outputs are to the float
# network, and the times of one batch -> ../results/mnist_raw.txt; summarize.py turns it into ../results/mnist.md.
#   MODELS="mlp_128_64 deep_8" BATCHES=312 LUMINAIR_MODELS="mlp_128_64 mlp_256_128 deep_8 deep_32" ./run.sh
set -u
cd "$(dirname "$0")/.."
export PATH=$HOME/.cargo/bin:$PATH TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
MODELS=${MODELS:-"mlp_128_64 mlp_256_128 deep_8 deep_32 deep_128 deep_512 deep_1000"}
# LuminAIR's memory grows with batch x inputs x outputs of every layer: beyond these it does not fit 31 GiB
. common/limits.sh
# (deep_128, 18.2 M multiply-adds, needs about 85 GiB)
LUMINAIR_MODELS=${LUMINAIR_MODELS:-"mlp_128_64 mlp_256_128 deep_8 deep_32$([ "$MEM_GIB" -ge 110 ] && echo " deep_128")"}
BATCH=32
BATCHES=${BATCHES:-312}
python3 mnist/train.py || exit 1
(cd tt-zkml-bench && cargo build --release) || exit 1
(cd luminair-bench && cargo build --release) || exit 1
OUT=results/mnist_raw.txt
echo "# $(lscpu | sed -n 's/^Model name: *//p'), load $(cut -d' ' -f1-3 /proc/loadavg), $(date -u +%Y-%m-%dT%H:%MZ), batch $BATCH, $BATCHES batches" > "$OUT"
T=tt-zkml-bench/target/release/tt-zkml-bench
L=luminair-bench/target/release/luminair-bench
for m in $MODELS; do
    grep -h "float32_test_accuracy\|^dims" "mnist/models/$m/meta.txt" | tr '\n' ' ' | sed "s/^/# $m: /; s/$/\n/" >> "$OUT"
    for dtype in f32 bf16; do
        timeout 1800 $T eval "$dtype" $BATCH "mnist/models/$m" mnist/data "$BATCHES" 2>&1 | grep -a "^eval" >> "$OUT" || echo "failed eval tt-zkml $dtype $m" >> "$OUT"
    done
    timeout 1800 $T f32 $BATCH "@mnist/models/$m" mnist/data 2>&1 | grep -a "^bench" | sed "s/^bench {/bench {\"model\":\"$m\",/" >> "$OUT" || echo "failed bench tt-zkml $m" >> "$OUT"
    case " $LUMINAIR_MODELS " in *" $m "*)
        (ulimit -v "$LUMINAIR_MEM_KB"; timeout 3600 $L eval $BATCH "mnist/models/$m" mnist/data "$BATCHES" 2>/dev/null | grep -a "^eval") >> "$OUT" || echo "failed eval LuminAIR $m" >> "$OUT"
        (ulimit -v "$LUMINAIR_MEM_KB"; timeout 1800 $L matched $BATCH "@mnist/models/$m" mnist/data 2>/dev/null | grep -a "^bench" | sed "s/^bench {/bench {\"model\":\"$m\",/") >> "$OUT" || echo "failed bench LuminAIR $m (out of memory)" >> "$OUT"
        ;;
    esac
done
python3 -I mnist/summarize.py "$OUT" > results/mnist.md
