#!/usr/bin/env python3
"""../results/mnist_raw.txt of run.sh -> ../results/mnist.md"""
import json
import sys

ev, be, order, head, failed = {}, {}, [], [], []
for line in open(sys.argv[1]):
    if line.startswith("#"):
        head.append(line[1:].strip())
        continue
    kind, _, body = line.partition(" ")
    if kind == "failed":
        failed.append(body.strip())
        continue
    if kind not in ("eval", "bench"):
        continue
    d = json.loads(body)
    if d["model"] not in order:
        order.append(d["model"])
    sysname = "LuminAIR" if d["system"].startswith("LuminAIR") else d["system"]
    (ev if kind == "eval" else be)[(d["model"], sysname)] = d


def pc(d, f, digits=2):
    return "-" if d is None else f"{100 * d[f]:.{digits}f} %"


def t(v):
    return "-" if v is None else f"{v / 1000:.2f} s" if v >= 1000 else f"{v:.0f} ms" if v >= 10 else f"{v:.2f} ms"


print("# Trained MNIST networks: tt-zkml against LuminAIR\n")
for h in head:
    if " dims " in h:  # a network: its name, its number of layers and its accuracy in floats (a deep one has a thousand widths)
        name, rest = h.split(": dims ", 1)
        widths, acc = rest.split(" float32_test_accuracy ")
        w = widths.split(",")
        shape = "-".join(w) if len(w) <= 6 else f"{w[0]}, {len(w) - 2} x {w[1]}, {w[-1]}"
        h = f"{name}: {shape} ({len(w) - 1} layers), {100 * float(acc):.2f} % in 32-bit floats"
    print(f"- {h}")
print("\n## Accuracy on the test set\n")
print("| Network | Layers | Float | tt-zkml f32 | tt-zkml bf16 | LuminAIR | Same class as float: tt-zkml f32 | tt-zkml bf16 | LuminAIR |")
print("|---|---|---|---|---|---|---|---|---|")
for m in order:
    a, b, l = ev.get((m, "tt-zkml f32")), ev.get((m, "tt-zkml bf16")), ev.get((m, "LuminAIR"))
    print(f"| {m} | {a['layers']} | {pc(a, 'accuracy_float')} | {pc(a, 'accuracy')} | {pc(b, 'accuracy')} | {pc(l, 'accuracy')} | {pc(a, 'same_class')} | {pc(b, 'same_class')} | {pc(l, 'same_class')} |")
print("\n## Error of the output probabilities against the float network (relative RMS; largest absolute)\n")
print("| Network | tt-zkml f32 | tt-zkml bf16 | LuminAIR | tt-zkml f32: largest | LuminAIR: largest |")
print("|---|---|---|---|---|---|")
for m in order:
    a, b, l = ev.get((m, "tt-zkml f32")), ev.get((m, "tt-zkml bf16")), ev.get((m, "LuminAIR"))
    mx = lambda d: "-" if d is None else f"{d['prob_max_abs_err']:.3f}"
    print(f"| {m} | {pc(a, 'prob_rel_rms_err')} | {pc(b, 'prob_rel_rms_err')} | {pc(l, 'prob_rel_rms_err', 3)} | {mx(a)} | {mx(l)} |")
print("\n## One batch of 32: forward pass, proving, verification (LuminAIR at tt-zkml's parameters)\n")
print("| Network | Multiply-adds | tt-zkml: forward | LuminAIR: forward | tt-zkml: prove | LuminAIR: prove | LuminAIR / tt-zkml | tt-zkml: verify | tt-zkml: proof | tt-zkml: memory | LuminAIR: memory |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for m in order:
    a, l = be.get((m, "tt-zkml f32")), be.get((m, "LuminAIR"))
    g = lambda d, f: None if d is None else d[f]
    ratio = "-" if not (a and l) else f"{l['prove_ms'] / a['prove_ms']:.1f}x"
    mem = lambda d: "-" if d is None else f"{d['peak_rss_mib'] / 1024:.1f} GiB"
    size = "-" if a is None else f"{a['proof_kib'] / 1024:.1f} MiB"
    macs = "-" if a is None else f"{a['macs'] / 1e6:.2f} M"
    print(f"| {m} | {macs} | {t(g(a, 'execute_ms'))} | {t(g(l, 'execute_ms'))} | {t(g(a, 'prove_ms'))} | {t(g(l, 'prove_ms'))} | {ratio} | {t(g(a, 'verify_ms'))} | {size} | {mem(a)} | {mem(l)} |")
if failed:
    print("\n## Did not run\n")
    for f in failed:
        print(f"- {f}")
