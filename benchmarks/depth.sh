#!/usr/bin/env bash
# How the error of the output grows with the depth of a network: layers of one width, 1 to 1000 of them, with and without a softmax at the
# end, tt-zkml and (as deep as its memory allows) LuminAIR at tt-zkml's parameters. One run each -> results/depth_raw.txt.
#   WIDTHS="32 64" DEPTHS="1 2 4 ... 1000" LUMINAIR_MACS=6500000 ./depth.sh
set -u
cd "$(dirname "$0")"
export PATH=$HOME/.cargo/bin:$PATH TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
BATCH=${BATCH:-32}
WIDTHS=${WIDTHS:-"32 64"}
DEPTHS=${DEPTHS:-"1 2 4 8 16 32 64 128 256 512 1000"}
. common/limits.sh
LUMINAIR_MACS=${LUMINAIR_MACS:-$((LUMINAIR_MAX_MACS * 13 / 16))}   # LuminAIR is tried up to this many multiply-adds (6.5 M with 31 GiB of memory)
(cd tt-zkml-bench && cargo build --release) || exit 1
(cd luminair-bench && cargo build --release) || exit 1
OUT=results/depth_raw.txt
echo "# $(lscpu | sed -n 's/^Model name: *//p'), load $(cut -d' ' -f1-3 /proc/loadavg), $(date -u +%Y-%m-%dT%H:%MZ)" > "$OUT"
for w in $WIDTHS; do
    for d in $DEPTHS; do
        dims=$(python3 -c "print(','.join(['$w'] * ($d + 1)))")
        for act in relu softmax; do
            timeout 1800 tt-zkml-bench/target/release/tt-zkml-bench f32 "$BATCH" "$dims" "$act" 2>&1 | grep -a "^bench" >> "$OUT" || echo "failed tt-zkml $w x $d $act" >> "$OUT"
            if [ $((BATCH * w * w * d)) -le "$LUMINAIR_MACS" ]; then
                (ulimit -v "$LUMINAIR_MEM_KB"; timeout 1800 luminair-bench/target/release/luminair-bench matched "$BATCH" "$dims" "$act" 2>/dev/null | grep -a "^bench") >> "$OUT" || echo "failed LuminAIR $w x $d $act" >> "$OUT"
            fi
        done
    done
done
