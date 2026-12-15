#!/usr/bin/env bash
# The cost of the parameters of the proof system: builds the prover with several settings (the blow-up and the number of queries in
# lib/tt-zkml/src/proof.rs) and runs examples/security_cost.rs for a few networks -> docs/security_cost.txt
#   ./docs/security_cost.sh            from tt-zkml/; about 15 minutes; no device
# proof.rs is restored at the end (also when the script is stopped).
set -u
cd "$(dirname "$0")/.."
export PATH=$HOME/.cargo/bin:$PATH
P=lib/tt-zkml/src/proof.rs
cp "$P" "$P.security_cost.orig"
trap 'mv "$P.security_cost.orig" "$P"' EXIT
OUT=docs/security_cost.txt
: > "$OUT"
# (log2 of the blow-up, queries): the setting before 2026-12-10 first, the present one (2:118) third
SETTINGS=${SETTINGS:-"2:64 2:90 2:118 3:97"}
NETS=${NETS:-"32:64,128,64,32 32:256,256,256 32:64,64,64,64,64,64,64,64,64,64,64,64,64,64,64,64,64 64:512,512,512,512"}
for s in $SETTINGS; do
    blow=${s%%:*}; q=${s##*:}
    sed -i "s/^const LOG_BLOWUP_FACTOR: u32 = [0-9]*;/const LOG_BLOWUP_FACTOR: u32 = $blow;/; s/^const N_QUERIES: usize = [0-9]*;/const N_QUERIES: usize = $q;/" "$P"
    (cd lib/tt-zkml && cargo build --release --features forgery --example security_cost 2>&1 | grep -E "^error" ) && exit 1
    for n in $NETS; do
        line=$(cd lib/tt-zkml && ../../target/release/examples/security_cost "${n%%:*}" "${n##*:}" 3 2>&1 | grep "^cost")
        echo "setting {\"log_blowup\":$blow,\"queries\":$q} ${line:-failed $n}" | tee -a "$OUT"
    done
done
