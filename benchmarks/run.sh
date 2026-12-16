#!/usr/bin/env bash
# tt-zkml against LuminAIR on the same networks (README.md). Builds both programs and writes results/raw.txt; summarize.py makes results.md.
#   REPS=3 NETS="32:64,128,64,32 32:64,128,64,32:softmax ..." ./run.sh     a network is <batch>:<layer widths>[:softmax]
#   APPEND=1 adds to results/raw.txt instead of starting it again
# Needs: the C ABI library built (tt-abi/.build/default), a Blackhole card, rustup with the two pinned nightly toolchains (each crate has its
# rust-toolchain.toml; LuminAIR pins an older stwo and an older nightly than tt-zkml).
set -u
cd "$(dirname "$0")"
export PATH=$HOME/.cargo/bin:$PATH TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
REPS=${REPS:-3}
NETS=${NETS:-"32:32,32 32:64,64,32 32:64,128,64,32 32:64,64,64,64,64,64,64,64,64 32:128,128,128,128 32:256,256,256 32:256,256,256,256 32:512,512,512 64:512,512,512,512 128:1024,1024,1024
32:64,64,32:softmax 32:64,128,64,32:softmax 32:64,64,64,64,64,64,64,64,64:softmax 32:128,128,128,128:softmax 32:256,256,256:softmax 32:256,256,256,256:softmax 32:512,512,512:softmax 64:512,512,512,512:softmax 128:1024,1024,1024:softmax"}
# LuminAIR's memory grows with batch x inputs x outputs of every layer: an address-space limit turns "the machine swaps" into "out of memory"
. common/limits.sh   # LUMINAIR_MEM_KB, from the memory of this machine
# (a container may have a smaller limit of its own, which kills the process: exit status 137)
LUMINAIR_TIMEOUT=${LUMINAIR_TIMEOUT:-1800}
(cd tt-zkml-bench && cargo build --release) || exit 1
(cd luminair-bench && cargo build --release) || exit 1
mkdir -p results
OUT=results/raw.txt
[ -n "${APPEND:-}" ] || {
    echo "# $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) threads, $(free -g | awk '/^Mem:/{print $2}') GB, load $(cut -d' ' -f1-3 /proc/loadavg)"
    echo "# $(date -u +%Y-%m-%dT%H:%MZ), REPS=$REPS"
} > "$OUT"
for net in $NETS; do
    batch=${net%%:*}; rest=${net#*:}; dims=${rest%%:*}; last=none
    [ "$rest" != "$dims" ] && last=${rest#*:}
    act=relu; [ "$last" = softmax ] && act=softmax
    for rep in $(seq "$REPS"); do
        for dtype in f32 bf16; do
            timeout 1800 tt-zkml-bench/target/release/tt-zkml-bench "$dtype" "$batch" "$dims" "$act" 2>&1 | grep -a "^bench" >> "$OUT" ||
                echo "failed {\"system\":\"tt-zkml $dtype\",\"batch\":$batch,\"dims\":\"$dims\",\"last\":\"$last\"}" >> "$OUT"
        done
        for pcs in default matched; do
            # a network that failed once is not tried again
            grep -q "^failed {\"system\":\"LuminAIR $pcs\",\"batch\":$batch,\"dims\":\"$dims\",\"last\":\"$last\"" "$OUT" && continue
            line=$(ulimit -v "$LUMINAIR_MEM_KB"; timeout "$LUMINAIR_TIMEOUT" luminair-bench/target/release/luminair-bench "$pcs" "$batch" "$dims" "$act" 2>/dev/null | grep -a "^bench"; exit "${PIPESTATUS[0]}")
            rc=$?
            if [ -n "$line" ]; then
                echo "$line" >> "$OUT"
            else
                case $rc in 137 | 134) why="out of memory (killed, exit status $rc)" ;; 124) why="not finished after $LUMINAIR_TIMEOUT s" ;; 101) why="its table is larger than stwo can commit (an assertion of stwo, exit status 101)" ;; *) why="exit status $rc" ;; esac
                echo "failed {\"system\":\"LuminAIR $pcs\",\"batch\":$batch,\"dims\":\"$dims\",\"last\":\"$last\",\"why\":\"$why\"}" >> "$OUT"
            fi
        done
    done
done
python3 -I summarize.py results/raw.txt > results/results.md || true
