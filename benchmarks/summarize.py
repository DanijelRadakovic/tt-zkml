#!/usr/bin/env python3
"""results/raw.txt of run.sh -> the tables of results/results.md (medians over the repetitions)."""
import json
import statistics
import sys

SYSTEMS = ["tt-zkml f32", "tt-zkml bf16", "LuminAIR default", "LuminAIR matched"]
rows, failed, order, head = {}, {}, [], []
for line in open(sys.argv[1]):
    if line.startswith("#"):
        head.append(line[1:].strip())
        continue
    kind, _, body = line.partition(" ")
    if kind not in ("bench", "failed"):
        continue
    d = json.loads(body)
    key = (d["batch"], d["dims"], d.get("last", "none"))
    if key not in order:
        order.append(key)
    if kind == "failed":
        failed[(key, d["system"])] = d.get("why", "") or "failed"
    else:
        rows.setdefault((key, d["system"]), []).append(d)


def med(key, system, field):
    r = rows.get((key, system))
    return statistics.median(x[field] for x in r) if r else None


def t(v):
    if v is None:
        return "-"
    return f"{v / 1000:.2f} s" if v >= 1000 else f"{v:.1f} ms" if v >= 10 else f"{v:.2f} ms"


def size(v):
    return "-" if v is None else f"{v / 1024:.1f} MiB" if v >= 1024 else f"{v:.0f} KiB"


def name(key):
    return f"{key[0]} x {key[1].replace(',', '-')}" + (", softmax" if key[2] == "softmax" else "")


print("# tt-zkml against LuminAIR: results\n")
for h in head:
    print(f"- {h}")
print("\nMedians over the repetitions. `-`: did not run (see the end).\n")

for title, field, fmt in [
    ("Proving time", "prove_ms", t),
    ("Execution (tt-zkml: the forward pass on the device; LuminAIR: execution and trace on the CPU)", "execute_ms", t),
    ("Verification time", "verify_ms", t),
    ("Proof size", "proof_kib", size),
    ("Peak memory of the process", "peak_rss_mib", lambda v: "-" if v is None else f"{v / 1024:.1f} GiB" if v >= 1024 else f"{v:.0f} MiB"),
]:
    print(f"## {title}\n")
    print("| Network (batch x widths) | MACs | " + " | ".join(SYSTEMS) + " |")
    print("|---|---|" + "---|" * len(SYSTEMS))
    for key in order:
        macs = next((rows[(key, s)][0]["macs"] for s in SYSTEMS if (key, s) in rows), 0)
        print(f"| {name(key)} | {macs / 1e6:.2f} M | " + " | ".join(fmt(med(key, s, field)) for s in SYSTEMS) + " |")
    print()

print("## Proving: tt-zkml against LuminAIR\n")
print("| Network | tt-zkml f32 | LuminAIR at tt-zkml's parameters | LuminAIR / tt-zkml | LuminAIR as shipped | LuminAIR / tt-zkml |")
print("|---|---|---|---|---|---|")
for key in order:
    a, m, d = med(key, "tt-zkml f32", "prove_ms"), med(key, "LuminAIR matched", "prove_ms"), med(key, "LuminAIR default", "prove_ms")
    r = lambda x: "-" if not (a and x) else f"{x / a:.1f}x"
    print(f"| {name(key)} | {t(a)} | {t(m)} | {r(m)} | {t(d)} | {r(d)} |")
print()

print("## Precision against the network in 64-bit floats\n")
print("Relative RMS error of the output (sqrt(sum err^2 / sum ref^2)), the largest absolute error, and the share of rows whose largest output is")
print("at the same position as in the reference. LuminAIR's output does not depend on the commitment parameters.\n")
print("| Network | RMS of the reference | tt-zkml f32 | tt-zkml bf16 | LuminAIR | tt-zkml f32: max abs / argmax | LuminAIR: max abs / argmax |")
print("|---|---|---|---|---|---|---|")
for key in order:
    def p(s, f):
        return med(key, s, f)
    lum = "LuminAIR default" if (key, "LuminAIR default") in rows else "LuminAIR matched"
    pc = lambda v: "-" if v is None else f"{100 * v:.3f} %"
    mx = lambda s: "-" if p(s, "max_abs_err") is None else f"{p(s, 'max_abs_err'):.4f} / {100 * p(s, 'argmax_agree'):.0f} %"
    ref = p("tt-zkml f32", "ref_rms")
    print(f"| {name(key)} | {'-' if ref is None else f'{ref:.3f}'} | {pc(p('tt-zkml f32', 'rel_rms_err'))} | {pc(p('tt-zkml bf16', 'rel_rms_err'))} | {pc(p(lum, 'rel_rms_err'))} | {mx('tt-zkml f32')} | {mx(lum)} |")
print()

if failed:
    print("## Did not run\n")
    for (key, system), why in failed.items():
        print(f"- {system}, {name(key)}: {why}")
