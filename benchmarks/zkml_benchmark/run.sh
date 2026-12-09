#!/usr/bin/env bash
# The fully connected MNIST networks of ZKML-Benchmark (convert.py) with tt-zkml (activations of 7 and of 10 bits) and LuminAIR: the
# accuracy on the test set, how many predictions differ from the float network, and the times of one batch -> ../results/zkml_benchmark_raw.txt;
# summarize.py turns it into ../results/zkml_benchmark.md.
#   MODELS="784_56_10" BATCHES=78 REPS=1 ./run.sh
set -u
cd "$(dirname "$0")/.."
export PATH=$HOME/.cargo/bin:$PATH TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
MODELS=${MODELS:-"196_25_10 784_56_10 196_24_14_10"}
BATCH=32
BATCHES=${BATCHES:-312}
REPS=${REPS:-3}
python3 zkml_benchmark/convert.py || exit 1
(cd tt-zkml-bench && cargo build --release) || exit 1
(cd luminair-bench && cargo build --release) || exit 1
Z=zkml_benchmark
OUT=results/zkml_benchmark_raw.txt
echo "# $(lscpu | sed -n 's/^Model name: *//p'), load $(cut -d' ' -f1-3 /proc/loadavg), $(date -u +%Y-%m-%dT%H:%MZ), batch $BATCH, $BATCHES batches, $REPS repetitions" > "$OUT"
T=tt-zkml-bench/target/release/tt-zkml-bench
L=luminair-bench/target/release/luminair-bench
tag() { grep -a "^bench" | sed "s/^bench {/bench {\"model\":\"$1\",/"; }
for m in $MODELS; do
    d=$Z/data_${m%%_*}
    grep -h "float32_test_accuracy\|^dims" "$Z/models/${m}_exact/meta.txt" | tr '\n' ' ' | sed "s/^/# $m: /; s/$/\n/" >> "$OUT"
    for bits in 7 10; do
        ACT_BITS=$bits timeout 1800 $T eval f32 $BATCH "$Z/models/$m" "$d" "$BATCHES" 2>&1 | grep -a "^eval" >> "$OUT" || echo "failed eval tt-zkml $bits bits $m" >> "$OUT"
    done
    timeout 3600 $L eval $BATCH "$Z/models/${m}_exact" "${d}_exact" "$BATCHES" 2>/dev/null | grep -a "^eval" | sed 's/_exact"/"/' >> "$OUT" || echo "failed eval LuminAIR $m" >> "$OUT"
    for _ in $(seq "$REPS"); do
        for bits in 7 10; do
            ACT_BITS=$bits timeout 1800 $T f32 $BATCH "@$Z/models/$m" "$d" 2>&1 | tag "$m" >> "$OUT" || echo "failed bench tt-zkml $bits bits $m" >> "$OUT"
        done
        # LuminAIR with the widths as they are, at tt-zkml's parameters: the same batch of 32, and one image (what upstream measures)
        for b in $BATCH 1; do
            timeout 1800 $L matched $b "@$Z/models/${m}_exact" "${d}_exact" 2>/dev/null | tag "$m" >> "$OUT" || echo "failed bench LuminAIR batch $b $m" >> "$OUT"
        done
    done
done
python3 -I zkml_benchmark/summarize.py "$OUT" > results/zkml_benchmark.md
