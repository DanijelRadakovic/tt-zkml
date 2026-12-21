#!/usr/bin/env bash
# The networks of cnn/ with TRAINED weights on a labelled test set, on the card: the accuracy next to the float network's.
# -> ../results/cnn_accuracy_raw.txt; summarize.py puts it into ../results/cnn.md and cnn.typ. See README.md.
# The weights and the test sets: cnn/trained.py <model> (trains, or takes torchvision's weights), into cnn/trained/<model>/.
#   MODELS="lenet5 resnet20" IMAGES=1000 ./accuracy.sh
set -u
cd "$(dirname "$0")/.."
export PATH=$HOME/.cargo/bin:$PATH TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
MODELS=${MODELS:-"lenet5 resnet20 vgg16-cifar vgg11-imagenet vgg13-imagenet vgg16-imagenet vgg19-imagenet resnet18-imagenet resnet34-imagenet resnet50 resnet101-imagenet resnet152-imagenet"}
(cd tt-zkml-bench && cargo build --release) || exit 1
T=tt-zkml-bench/target/release/tt-zkml-bench
OUT=results/cnn_accuracy_raw.txt
TMP=$(mktemp)
[ -n "${APPEND:-}" ] || echo "# cpu=$(lscpu | sed -n 's/^Model name: *//p'); card=$(tt-smi -ls 2>/dev/null | grep -o -m1 -E 'p[0-9]+[a-z]' || echo Blackhole); date=$(date -u +%Y-%m-%dT%H:%MZ)" > "$OUT"
for m in $MODELS; do
    [ -f "cnn/trained/$m/meta.txt" ] || { echo "== $m: no cnn/trained/$m (python3 cnn/trained.py $m)" >&2; continue; }
    echo "== $m" >&2
    timeout ${TIMEOUT:-7200} $T cnn-accuracy "$m" "cnn/trained/$m" ${IMAGES:-} > "$TMP" 2> "$TMP.err"
    rc=$?
    grep -a "^accuracy" "$TMP" >> "$OUT"
    grep -aq "^accuracy" "$TMP" || echo "failed {\"model\":\"$m\",\"why\":\"exit $rc: $(grep -a -v '| info\|| warning' "$TMP.err" | tail -1 | tr -d '"' | cut -c1-200)\"}" >> "$OUT"
    grep -a -v '| info\|| warning' "$TMP.err" | tail -4 >&2
done
rm -f "$TMP" "$TMP.err"
python3 -I cnn/summarize.py results/cnn_raw.txt results/cnn.typ cnn > results/cnn.md
