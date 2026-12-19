#!/usr/bin/env bash
# Networks of convolutions, all the way: the quantized network on the CPU (AVX-512 VNNI) against the card, then the proof of the
# card's execution and its verification. -> ../results/cnn_raw.txt; summarize.py makes ../results/cnn.md and cnn.typ (the tables of ../benchmarks.typ). See README.md.
#   MODELS="lenet5 resnet20" IMAGES=1 POWER_SECS=4 COMMITMENT=certified ./run.sh
#   NAME=cnn_cifar MODELS="vgg11-cifar vgg13-cifar vgg16-cifar vgg19-cifar resnet18" ./run.sh     -> ../results/cnn_cifar_raw.txt, .md, .typ
set -u
cd "$(dirname "$0")/.."
export PATH=$HOME/.cargo/bin:$PATH TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
MODELS=${MODELS:-"lenet5 resnet20 vgg16-cifar vgg16-imagenet vgg19-imagenet resnet50"}
IMAGES=${IMAGES:-1}
export POWER_SECS=${POWER_SECS:-4}
(cd tt-zkml-bench && cargo build --release) || exit 1
T=tt-zkml-bench/target/release/tt-zkml-bench
NAME=${NAME:-cnn}
OUT=results/${NAME}_raw.txt
TMP=$(mktemp)
mem_gib=$(( $(cat /sys/fs/cgroup/memory.max 2>/dev/null | grep -E '^[0-9]+$' || awk '/MemTotal/{print $2*1024}' /proc/meminfo) / 1073741824 ))
card=$(tt-smi -ls 2>/dev/null | grep -o -m1 -E 'p[0-9]+[a-z]' || echo "Blackhole")
if [ -z "${APPEND:-}" ]; then
    echo "# cpu=$(lscpu | sed -n 's/^Model name: *//p'); cores=$(lscpu | awk -F: '/^Core\(s\) per socket/{c=$2} /^Socket\(s\)/{s=$2} END{print c*s}'); threads=$(nproc); memory_gib=$mem_gib; card=$card; load=$(cut -d' ' -f1-3 /proc/loadavg); date=$(date -u +%Y-%m-%dT%H:%MZ); power_secs=$POWER_SECS; images=$IMAGES; commitment=${COMMITMENT:-certified}" > "$OUT"
fi
for m in $MODELS; do
    echo "== $m" >&2
    timeout ${TIMEOUT:-7200} $T cnn "$m" "$IMAGES" > "$TMP" 2> "$TMP.err"
    rc=$?
    grep -a "^power" "$TMP" | sed "s/^power \([a-z_]*\) \(.*\)$/power {\"model\":\"$m\",\"\1\":\"\2\"}/" >> "$OUT"
    grep -a "^bench" "$TMP" >> "$OUT"
    grep -aq "^bench" "$TMP" || echo "failed {\"model\":\"$m\",\"why\":\"exit $rc: $(grep -a -v '| info\|| warning' "$TMP.err" | tail -1 | tr -d '"' | cut -c1-200)\"}" >> "$OUT"
    grep -a -v '| info\|| warning' "$TMP.err" | tail -12 >&2
done
rm -f "$TMP" "$TMP.err"
python3 -I cnn/summarize.py "$OUT" results/$NAME.typ $NAME > results/$NAME.md
