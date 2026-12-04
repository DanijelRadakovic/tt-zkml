#!/usr/bin/env bash
# Runs the stress test over a set of configurations: for each, the control (no wait, 2000 iterations) and the question (wait =
# flushed, about SECS seconds). Results in results/stress.txt. Run from tt-zkml-core.
set -u
B=${B:-.build/default/zkml_noc_flush_stress}
SECS=${SECS:-20}
OUT=benchmarks/noc_flush_stress/results/stress.txt
export TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
echo "# $(date -u +%Y-%m-%dT%H:%MZ), about ${SECS} s per configuration" > "$OUT"
# group senders bytes K dram risc
while read -r g s b k d r; do
    [ -z "$g" ] && continue
    us=$("$B" 1 "$g" "$s" "$b" "$k" "$d" 200 "$r" 2>&1 | grep -a "^total" | sed 's/.*us_per_iteration=//')
    n=$(python3 -c "print(max(1000, min(4000000, int($SECS * 1e6 / max(1.0, ${us:-1000})))))")
    "$B" 0 "$g" "$s" "$b" "$k" "$d" 2000 "$r" 2>&1 | grep -a "^total" >> "$OUT"
    timeout 1800 "$B" 1 "$g" "$s" "$b" "$k" "$d" "$n" "$r" 2>&1 | grep -aE "^total|^sender" >> "$OUT" || echo "FAILED OR WRONG: $g $s $b $k $d $r" >> "$OUT"
done <<CFG
far 1 64 1 0 1
far 1 1024 1 0 1
far 1 4096 1 0 1
far 1 16384 1 0 1
far 1 1024 4 0 1
far 1 4096 4 0 1
far 1 4096 1 0 0
2 1 4096 1 0 1
16 1 4096 1 0 1
16 16 4096 1 0 1
16 16 1024 4 0 1
16 16 4096 4 0 1
16 16 4096 1 0 0
64 64 4096 1 0 1
far 1 4096 16 1 1
16 16 4096 16 1 1
64 64 4096 16 1 1
64 64 4096 16 1 0
CFG
cat "$OUT"
