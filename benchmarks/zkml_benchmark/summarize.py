#!/usr/bin/env python3
"""../results/zkml_benchmark_raw.txt of run.sh -> ../results/zkml_benchmark.md"""
import json
import statistics
import sys

# benchmarks/benchmark_results.csv of ZKML-Benchmark at the revision of convert.py, the rows with a testing size of 2500: accuracy loss
# (%), memory (MB) and proving time (s) of ONE image, as measured by its author on his machine.
UPSTREAM = {
    "196_25_10": [
        ("circomlib-ml (Groth16)", 0.0, 999, 1.17),
        ("zkml (Halo2)", 0.08, 2332, 21.0),
        ("EZKL, mode accuracy (Halo2)", 0.08, 2617, 19.1),
        ("EZKL, mode resources (Halo2)", 4.52, 91, 0.65),
        ("opML (fraud proof, not a ZK proof)", 0.0, 71, 0.86),
    ],
    "784_56_10": [
        ("circomlib-ml (Groth16)", 0.04, 2328, 2.35),
        ("zkml (Halo2)", 0.0, 2355, 21.7),
        ("EZKL, mode accuracy (Halo2)", 0.0, 4807, 38.0),
        ("EZKL, mode resources (Halo2)", 6.4, 221, 2.66),
        ("opML (fraud proof, not a ZK proof)", 0.0, 87, 3.60),
    ],
    "196_24_14_10": [
        ("circomlib-ml (Groth16)", 0.88, 315, 0.45),
        ("zkml (Halo2)", 0.0, 2338, 22.2),
        ("EZKL, mode resources (Halo2)", 17.68, 91, 0.69),
        ("opML (fraud proof, not a ZK proof)", 0.04, 70, 0.85),
    ],
}
SYSTEMS = [("tt-zkml f32", "tt-zkml, 7 bits"), ("tt-zkml f32 10 bits", "tt-zkml, 10 bits"), ("LuminAIR", "LuminAIR")]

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
    name = "LuminAIR" if d["system"].startswith("LuminAIR") else d["system"]
    if kind == "eval":
        ev[(d["model"], name)] = d
    else:
        be.setdefault((d["model"], name, d["batch"]), []).append(d)


def med(model, name, batch, field):
    runs = be.get((model, name, batch))
    return None if not runs else statistics.median(r[field] for r in runs)


def t(v):
    return "-" if v is None else f"{v / 1000:.2f} s" if v >= 1000 else f"{v:.0f} ms" if v >= 10 else f"{v:.2f} ms"


def mem(v):
    return "-" if v is None else f"{v / 1024:.1f} GiB" if v >= 1024 else f"{v:.0f} MiB"


def pc(d, f, digits=2):
    return "-" if d is None else f"{100 * d[f]:.{digits}f} %"


print("# The fully connected MNIST networks of ZKML-Benchmark: tt-zkml and LuminAIR\n")
for h in head:
    if " dims " in h:
        name, rest = h.split(": dims ", 1)
        widths, acc = rest.split(" float32_test_accuracy ")
        w = widths.split(",")
        h = f"{name}: {'-'.join(w)} ({len(w) - 1} layers with bias), {100 * float(acc):.2f} % in 32-bit floats"
    print(f"- {h}")
print("\n## Accuracy on the test set\n")
print("\"Changed\" is the share of images whose class is not the class of the float network: upstream's \"accuracy loss\".\n")
print("| Network | System | Images | Float | Accuracy | Changed | Error of the outputs (relative RMS) |")
print("|---|---|---|---|---|---|---|")
for m in order:
    for key, label in SYSTEMS:
        d = ev.get((m, key))
        if d is None:
            continue
        print(f"| {m} | {label} | {d['samples']:.0f} | {pc(d, 'accuracy_float')} | {pc(d, 'accuracy')} | {100 * (1 - d['same_class']):.2f} % | {pc(d, 'prob_rel_rms_err', 3 if key == 'LuminAIR' else 2)} |")
print("\n## Forward pass, proving, verification (LuminAIR at tt-zkml's parameters)\n")
print("tt-zkml runs the network padded to multiples of 32 (its multiply-adds are of the padded widths); LuminAIR the widths as they are.\n")
print("| Network | System | Batch | Multiply-adds | Forward | Prove | Prove per image | Verify | Proof | Memory |")
print("|---|---|---|---|---|---|---|---|---|---|")
for m in order:
    for key, label, batch in [(SYSTEMS[0][0], SYSTEMS[0][1], 32), (SYSTEMS[1][0], SYSTEMS[1][1], 32), ("LuminAIR", "LuminAIR", 32), ("LuminAIR", "LuminAIR", 1)]:
        g = lambda f: med(m, key, batch, f)
        if g("prove_ms") is None:
            continue
        kib = g("proof_kib")
        size = f"{kib / 1024:.2f} MiB" if kib >= 1024 else f"{kib:.0f} KiB"
        print(f"| {m} | {label} | {batch} | {g('macs') / 1e6:.3f} M | {t(g('execute_ms'))} | {t(g('prove_ms'))} | {t(g('prove_ms') / batch)} | {t(g('verify_ms'))} | {size} | {mem(g('peak_rss_mib'))} |")
print("\n## Next to the numbers ZKML-Benchmark published\n")
print("Upstream's numbers are its author's, on his machine, for one image per proof; they are copied from its")
print("`benchmarks/benchmark_results.csv` (testing size 2500) and were not run here. tt-zkml's row is a batch of 32 images in one proof.\n")
print("| Network | System | Images per proof | Changed | Prove | Prove per image | Memory |")
print("|---|---|---|---|---|---|---|")
for m in order:
    for key, label in SYSTEMS[:2]:
        d, p = ev.get((m, key)), med(m, key, 32, "prove_ms")
        if d is None or p is None:
            continue
        print(f"| {m} | {label} (here) | 32 | {100 * (1 - d['same_class']):.2f} % | {t(p)} | {t(p / 32)} | {mem(med(m, key, 32, 'peak_rss_mib'))} |")
    d, p = ev.get((m, "LuminAIR")), med(m, "LuminAIR", 1, "prove_ms")
    if d is not None and p is not None:
        print(f"| {m} | LuminAIR (here) | 1 | {100 * (1 - d['same_class']):.2f} % | {t(p)} | {t(p)} | {mem(med(m, 'LuminAIR', 1, 'peak_rss_mib'))} |")
    for label, loss, mb, sec in UPSTREAM.get(m, []):
        print(f"| {m} | {label} (published) | 1 | {loss:.2f} % | {t(sec * 1000)} | {t(sec * 1000)} | {mb} MB |")
if failed:
    print("\n## Did not run\n")
    for f in failed:
        print(f"- {f}")
