#!/usr/bin/env python3
"""../results/cpu_vs_zk_raw.txt of run.sh -> ../results/cpu_vs_zk.md (standard output), and the tables of ../benchmarks.typ

    python3 -I cpu_vs_zk/summarize.py results/cpu_vs_zk_raw.txt [results/cpu_vs_zk.typ] > results/cpu_vs_zk.md

The numbers of parameters and the proving times are read from results/float_vs_zk_raw.txt (float_vs_zk/run.sh), if it is there.
"""
import json
import os
import statistics
import sys

CPU_W_MAX = 88.0  # the package power limit of a Ryzen 7 9700X: the estimate is capped there
CPU_W_PER_CORE = 11.0  # an ESTIMATE: that limit over its 8 cores; nothing measures it here

rows, order, failed, head = {}, [], {}, ""
for line in open(sys.argv[1], errors="replace"):
    if line.startswith("#"):
        head = line[1:].strip()
        continue
    kind, _, js = line.partition(" ")
    if kind not in ("bench", "power", "failed"):
        continue
    j = json.loads(js)
    key = (j["suite"], j["model"])
    if key not in rows:
        rows[key] = {}
        order.append(key)
    system = f"cpu{j['threads']:.0f}" if j["system"].startswith("CPU") and "threads" in j else "cpu" if j["system"].startswith("CPU") else "zk"
    if kind == "failed":
        failed[(key, system)] = j["why"]
    else:
        rows[key].setdefault(system, {}).update(j)
params, prove = {}, {}
other = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "float_vs_zk_raw.txt")
if os.path.exists(other):
    for line in open(other, errors="replace"):
        if line.startswith("bench "):
            j = json.loads(line[6:])
            if "params" in j:
                params[(j["suite"], j["model"])] = j["params"]
            if "prove_ms" in j:
                prove[(j["suite"], j["model"])] = j["prove_ms"]


def watts(s):
    v = [float(x) for x in s.split("/")]
    return sum(v) / len(v)


def t(ms):
    return f"{ms * 1e3:.0f} us" if ms < 1 else f"{ms:.2f} ms" if ms < 10 else f"{ms:.0f} ms" if ms < 1e3 else f"{ms / 1e3:.2f} s"


def x(r):
    return f"{r:.2f}x" if r < 10 else f"{r:.1f}x"


def cpu_w(s):
    """The CPU's power while the loop runs: an estimate, its busy cores at CPU_W_PER_CORE each."""
    return min(CPU_W_MAX, CPU_W_PER_CORE * s["loop_cpu_ms"] / s["loop_execute_ms"])


def line(key):
    """The cells of a network, and (tt-zkml time over the best CPU time, power ratio, the same with the proof) if both ran."""
    r = rows[key]
    cpus = sorted((k for k in r if k.startswith("cpu")), key=lambda k: int(k[3:]))
    z = r.get("zk")
    c = [key[1] + (" (10 bits)" if z and z.get("bits") == 10 or not z and r[cpus[0]].get("bits") == 10 else ""), f"{params[key]:,}" if key in params else "-"]
    best = min((r[k] for k in cpus), key=lambda s: s["loop_execute_ms"])
    c += [t(r[k]["loop_execute_ms"]) for k in cpus] + [f"{best['rel_rms_err'] * 100:.2f} %", f"{cpu_w(best):.0f} W"]
    if not z or "loop_execute_ms" not in z:
        return c + ["does not run"], None
    zw = watts(z["execute_w"]) + cpu_w(z)
    ratio = z["loop_execute_ms"] / best["loop_execute_ms"]
    c += [t(z["loop_execute_ms"]), f"{z['rel_rms_err'] * 100:.2f} %", f"{zw:.0f} W", x(ratio), "the same" if z.get("same_integers") == 1 else "DIFFERENT", x(zw / cpu_w(best))]
    p = prove.get(key)
    return c, (ratio, zw / cpu_w(best), (z["loop_execute_ms"] + p) / (best["loop_execute_ms"] + p) if p else None, z.get("same_integers") == 1)


threads = sorted({int(k[3:]) for r in rows.values() for k in r if k.startswith("cpu")})
HEADS = ["Model", "Parameters"] + [f"CPU: {n} thread{'s' if n > 1 else ''}" for n in threads] + ["error", "power", "tt-zkml: time", "error", "power", "tt-zkml / CPU: time", "integers", "power"]
names = {"sweep": "The sweep of run.sh (batch:widths)", "mnist": "MNIST, trained (mnist/)", "zkml_benchmark": "MNIST of ZKML-Benchmark, with bias",
         "modulus_params": "Modulus, parameter count suite", "modulus_depth": "Modulus, depth suite"}
print("# The quantized network on the CPU (AVX-512 VNNI) against tt-zkml on the card\n")
print(f"- {head}")
print("- Both execute the SAME quantized network: the CPU side (tt-zkml-bench/src/cpu.rs) computes the integers the device computes (the")
print("  quantized input, the int32 accumulators of every layer, the scalers, the output), and every run compares them (\"integers\").")
print("  So the error against the float network is the same, and either execution can be proven: the proof is the same work on the CPU.")
print("- CPU: the matrix products with VPDPBUSD (VPDPWSSD with 10-bit activations), weights quantized once; 1 thread and all threads.")
print("- Time: one forward pass from the floats to the result with the accumulators of every layer (the mean of a loop of some seconds).")
print("  The ratio is tt-zkml over the faster of the two CPU runs: below 1, the card is faster.")
print("- Power, in watts. CPU: an ESTIMATE, its busy cores at 11 W each, at most 88 W (this machine exposes no energy counter). tt-zkml:")
print("  the chip, read from the sensors of the cards, plus the host's CPU at the same estimate.\n")
stats = []
for suite in dict.fromkeys(k[0] for k in order):
    print(f"## {names.get(suite, suite)}\n")
    print("| " + " | ".join(HEADS) + " |")
    print("|" + "---|" * len(HEADS))
    for key in [k for k in order if k[0] == suite]:
        c, st = line(key)
        if st:
            stats.append(st + (key[1],))
        print("| " + " | ".join(c + ["-"] * (len(HEADS) - len(c))) + " |")
    print()
if stats:
    v = sorted(s[0] for s in stats)
    print(f"- tt-zkml over the best CPU run, time: {x(v[0])} to {x(v[-1])}, median {x(statistics.median(v))} ({len(v)} networks); the card is faster on {sum(1 for r in v if r < 1)} of them")
    w = sorted(s[2] for s in stats if s[2])
    if w:
        print(f"- the same with the proof added to both (the proving times of float_vs_zk): {w[0]:.3f}x to {w[-1]:.3f}x")
    print(f"- the integers of the CPU and of the card are the same on {sum(1 for s in stats if s[3])} of {len(stats)} networks")
if failed:
    print("\n## What did not run\n")
    for (key, system), why in failed.items():
        print(f"- {key[1]}, {'tt-zkml' if system == 'zk' else 'CPU'}: {why}")

# ---- the tables of benchmarks.typ ----
if len(sys.argv) > 2:
    def ty(v):
        return v.replace(" us", "~µs").replace(" ms", "~ms").replace(" s", "~s").replace(" %", "~%").replace(" W", "~W").replace("x", "~x")

    def name(key):
        n = key[1].replace("FC_", "").replace("_params", "").replace("_layers", " layers").replace(":softmax", "")
        if key[0] == "sweep":
            batch, dims = n.split(":")
            d = dims.split(",")
            n = f"{batch} x " + (f"{d[0]}, {len(d) - 1} layers" if len(d) > 6 else "-".join(d))
        if key[0] == "modulus_params":
            n = f"{int(n) / 1e6:.2f} M"
        return n

    groups = {}
    for key in order:
        groups.setdefault(key[0] + ("_softmax" if key[1].endswith(":softmax") else ""), []).append(key)
    nt = len(threads)
    L = ["// generated by cpu_vs_zk/summarize.py from results/cpu_vs_zk_raw.txt: do not edit", ""]
    HEAD = ["  show table: set text(size: 8pt, hyphenate: false)",
            f"  table(columns: (2.7cm, auto, {'1fr, ' * nt}1fr, 0.9fr, 1fr, 1fr, 0.9fr, 1fr, 1fr, 0.9fr), inset: 3.5pt, stroke: 0.4pt + luma(170), align: (x, y) => if x == 0 {{ left }} else {{ right }},",
            f"  table.header(table.cell(colspan: 2)[], table.cell(colspan: {nt + 2}, align: center, fill: luma(235))[*CPU, AVX-512 VNNI*], table.cell(colspan: 3, align: center, fill: luma(235))[*tt-zkml on the card*], table.cell(colspan: 3, align: center, fill: luma(235))[*tt-zkml over CPU*],",
            "  " + ", ".join(f"[*{h}*]" for h in ["Model", "Parameters"] + [f"{n} thread{'s' if n > 1 else ''}" for n in threads] + ["Error", "Power", "Time", "Error", "Power", "Time", "Integers", "Power"]) + "),"]
    for g, keys in groups.items():
        L.append(f"#let table_cvz_{g} = {{")
        L += HEAD
        for key in keys:
            c, st = line(key)
            c[0] = name(key) + (" (10 bits)" if c[0].endswith("(10 bits)") else "")
            if st:
                c[-3] = "*" + c[-3] + "*"
                L.append(f"  [{c[0]}], " + ", ".join(f"[{ty(v)}]" for v in c[1:]) + ",")
            else:
                L.append(f"  [{c[0]}], " + ", ".join(f"[{ty(v)}]" for v in c[1:-1]) + ", table.cell(colspan: 6, align: center)[does not run],")
        L.append("  )\n}\n")
    v = sorted(s[0] for s in stats)
    L.append(f"#let cvz_time = (min: [{ty(x(v[0]))}], max: [{ty(x(v[-1]))}], median: [{ty(x(statistics.median(v)))}])")
    L.append(f"#let cvz_networks = {len(v)}")
    L.append(f"#let cvz_card_faster = {sum(1 for r in v if r < 1)}")
    L.append(f"#let cvz_same = {sum(1 for s in stats if s[3])}")
    w = sorted(s[2] for s in stats if s[2]) or [1.0, 1.0]
    L.append(f"#let cvz_with_proof = [{w[0]:.3f} to {w[-1]:.3f}]")
    open(sys.argv[2], "w").write("\n".join(L) + "\n")
