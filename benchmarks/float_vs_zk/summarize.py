#!/usr/bin/env python3
"""../results/float_vs_zk_raw.txt of run.sh -> ../results/float_vs_zk.md (standard output), and the table of ../benchmarks.typ

    python3 -I float_vs_zk/summarize.py results/float_vs_zk_raw.txt [results/float_vs_zk.typ] > results/float_vs_zk.md
"""
import json
import sys

# The power of the CPU is an ESTIMATE (nothing measures it here): its busy cores at the package power limit over its cores, at
# most what the cores this run has can draw. Per processor: (package limit in watts, cores).
CPU_PACKAGE = {"AMD Ryzen 7 9700X 8-Core Processor": (88.0, 8), "AMD EPYC 8124P 16-Core Processor": (125.0, 16), "AMD EPYC 9124 16-Core Processor": (200.0, 16)}
CPU_W_MAX, CPU_W_PER_CORE = 88.0, 11.0  # (set from the first line of the raw file below)

rows, order, failed, head = {}, [], {}, ""
for line in open(sys.argv[1], errors="replace"):
    if line.startswith("#"):
        head = line[1:].strip()
        package, cores = CPU_PACKAGE.get(head.split(",")[0].strip(), (88.0, 8))
        threads = int(head.split(",")[1].split()[0]) if "threads" in head else cores
        CPU_W_PER_CORE = package / cores
        CPU_W_MAX = CPU_W_PER_CORE * min(cores, threads)
        continue
    kind, _, js = line.partition(" ")
    if kind not in ("bench", "power", "failed"):
        continue
    j = json.loads(js)
    key = (j["suite"], j["model"])
    if key not in rows:
        rows[key] = {}
        order.append(key)
    # tt-metal twice: an operation per layer started from the host ("ops"), and the same operations replayed as a trace by one
    # command ("metal": the fair one, which the ratios are against; a network without a traced run falls back to the other)
    system = ("metal" if "traced" in j["system"] else "ops") if j["system"].startswith("tt-metal") else "zk"
    if kind == "failed":
        failed[(key, system)] = j["why"]
    else:
        rows[key].setdefault(system, {}).update(j)


def watts(s):
    v = [float(x) for x in s.split("/")]
    return sum(v) / len(v)


def t(ms):
    return f"{ms * 1e3:.0f} us" if ms < 1 else f"{ms:.2f} ms" if ms < 10 else f"{ms:.0f} ms" if ms < 1e3 else f"{ms / 1e3:.2f} s" if ms < 1e4 else f"{ms / 1e3:.1f} s"


def e(w):
    return f"{w:.0f} W"


def x(r):
    return f"{r:.2f}x" if r < 10 else f"{r:,.0f}x" if r < 1e4 else f"{r / 1e3:.0f},000x"


def exec_energy(s):
    """The power while the forward pass runs in a loop: the chip (measured) and the host's CPU (its busy cores at the estimate)."""
    return watts(s["execute_w"]) + min(CPU_W_MAX, CPU_W_PER_CORE * s["loop_cpu_ms"] / s["loop_execute_ms"])


def zk_power(z):
    """The mean power over one forward pass and its proof: the energy of both over the time of both. While the CPU proves, the
    chip is counted at what its sensors read then (it is open and draws its power whether it works or not)."""
    te, tp = z["loop_execute_ms"] / 1e3, z["prove_ms"] / 1e3
    joules = exec_energy(z) * te + (watts(z["prove_w"]) + min(CPU_W_MAX, CPU_W_PER_CORE * z["prove_cpu_ms"] / z["prove_ms"])) * tp
    return joules / (te + tp)


names = {"sweep": "The sweep of run.sh (batch:widths)", "mnist": "MNIST, trained (mnist/)", "zkml_benchmark": "MNIST of ZKML-Benchmark, with bias",
         "modulus_params": "Modulus, parameter count suite", "modulus_depth": "Modulus, depth suite"}
print("# Ordinary float execution with tt-metal against tt-zkml\n")
print(f"- {head}")
for r in rows.values():
    if "metal" not in r and "ops" in r:
        r["metal"] = dict(r["ops"], untraced=True)
print("- tt-metal: ttnn.linear in bfloat16 (ReLU, a softmax at the end where the network has one), run two ways. \"Layer by layer\": an")
print("  operation per layer, each started from Python, so the host and the device talk for every layer. \"One command\": the same")
print("  operations recorded once as a trace of tt-metal and replayed by one command, the device running the layers one after the")
print("  other without the host, as tt-zkml runs its network as one program. The ratios are against the second (the fair one).")
print("- tt-zkml: f32 input, 7-bit activations (10 where marked), the forward pass with its trace, then the proof on the CPU.")
print("  Batch 32 unless the name says otherwise.")
print("- Time: one forward pass from the floats on the host to the result on the host (the mean of a loop of some seconds), and for")
print("  tt-zkml also that plus the proof (one run). Verification is the verifier's work and is not counted.")
print("- Error: relative RMS error of the outputs against the network in 64-bit floats, on the batch.")
print("- Power, in watts: what the chip and the CPU draw together while the work is done. The chip: read from the sensors of the cards")
print("  (the mean of the sensors) during the loop of forward passes, and during the proof. The CPU: an ESTIMATE, its busy cores at")
print(f"  {CPU_W_PER_CORE:.0f} W each, at most {CPU_W_MAX:.0f} W (CPU time over elapsed time; this machine exposes no energy counter). For tt-zkml: the mean over the forward")
print("  pass and the proof. The energy of a batch is this power times the time.")
print("- Ratios are tt-zkml over tt-metal; the error difference is in percentage points (negative: tt-zkml is closer).\n")
ratios, speedups = [], []
for suite in dict.fromkeys(k[0] for k in order):
    print(f"## {names.get(suite, suite)}\n")
    print("| Model | Parameters | tt-metal, layer by layer: time | tt-metal, one command: time | error | power | tt-zkml: execute | execute + prove | error | power | Diff: execute | with proof | error | power |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key in [k for k in order if k[0] == suite]:
        m, z, o = rows[key].get("metal"), rows[key].get("zk"), rows[key].get("ops")
        c = [key[1] + (" (10 bits)" if z and z.get("bits") == 10 else ""), f"{m['params']:,}" if m else "-"]
        if m:
            em = exec_energy(m)
            c += [t(o["loop_execute_ms"]) if o else "-", "no trace" if m.get("untraced") else t(m["loop_execute_ms"]), f"{m['rel_rms_err'] * 100:.2f} %", e(em)]
            if o and not m.get("untraced"):
                speedups.append((o["loop_execute_ms"] / m["loop_execute_ms"], o["layers"], key[1]))
        else:
            c += ["does not run"] * 4
        if z and "prove_ms" in z:
            ez = zk_power(z)
            total = z["loop_execute_ms"] + z["prove_ms"]
            c += [t(z["loop_execute_ms"]), t(total), f"{z['rel_rms_err'] * 100:.2f} %", e(ez)]
        else:
            c += ["does not run"] * 4
        if m and z and "prove_ms" in z:
            c += [x(z["loop_execute_ms"] / m["loop_execute_ms"]), x(total / m["loop_execute_ms"]), f"{(z['rel_rms_err'] - m['rel_rms_err']) * 100:+.2f}", x(ez / em)]
            ratios.append((z["loop_execute_ms"] / m["loop_execute_ms"], total / m["loop_execute_ms"], ez / em, key[1]))
        else:
            c += ["-"] * 4
        print("| " + " | ".join(c) + " |")
    print()
if ratios:
    import statistics
    for i, what in enumerate(["execution alone", "execution and proof", "power"]):
        v = sorted(r[i] for r in ratios)
        print(f"- tt-zkml over tt-metal (one command), {what}: {x(v[0])} to {x(v[-1])}, median {x(statistics.median(v))} ({len(v)} networks)")
    if speedups:
        v = sorted(r[0] for r in speedups)
        deep = max(speedups, key=lambda r: r[1])
        print(f"- tt-metal layer by layer over tt-metal as one command: {x(v[0])} to {x(v[-1])}, median {x(statistics.median(v))} ({len(v)} networks); {x(deep[0])} for the deepest ({deep[2]}, {deep[1]} layers)")
    pw = [watts(s[k]) for r in rows.values() for s in r.values() for k in ("idle_w", "execute_w") if k in s]
    idle = [watts(s["idle_w"]) for r in rows.values() for s in r.values() if "idle_w" in s]
    busy = [watts(s["execute_w"]) for r in rows.values() for s in r.values() if "execute_w" in s]
    print(f"- The power of a chip (the mean of the sensors of the cards): {min(idle):.1f} to {max(idle):.1f} W at rest with the device open, {min(busy):.1f} to {max(busy):.1f} W while a network runs.")
if failed:
    print("\n## What did not run\n")
    for (key, system), why in failed.items():
        print(f"- {key[1]}, {'tt-metal as one command' if system == 'metal' else 'tt-metal' if system == 'ops' else 'tt-zkml'}: {why}")

# ---- the table of benchmarks.typ: one table, the suites as rows across it ----
if len(sys.argv) > 2:
    import statistics

    def ty(v):
        return v.replace(" us", "~µs").replace(" ms", "~ms").replace(" W", "~W").replace(" s", "~s").replace(" %", "~%").replace("x", "~x")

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
        g = key[0] + ("_softmax" if key[1].endswith(":softmax") else "")
        groups.setdefault(g, []).append(key)
    titles = {"sweep": "The sweep (batch x widths)", "sweep_softmax": "The sweep with a softmax at the end", "mnist": "MNIST, trained", "zkml_benchmark": "MNIST of ZKML-Benchmark",
              "modulus_params": "Modulus, parameter count suite", "modulus_depth": "Modulus, depth suite"}
    L = ["// generated by float_vs_zk/summarize.py from results/float_vs_zk_raw.txt: do not edit", ""]
    HEAD = ["  show table: set text(size: 8pt, hyphenate: false)",
            "  show table: set par(justify: false)",
            "  table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto), inset: 3.2pt, stroke: 0.4pt + luma(170), align: (x, y) => if x == 0 { left } else { right },",
            "  table.header(table.cell(colspan: 2)[], table.cell(colspan: 4, align: center, fill: luma(235))[*tt-metal (bfloat16)*], table.cell(colspan: 4, align: center, fill: luma(235))[*tt-zkml*], table.cell(colspan: 4, align: center, fill: luma(235))[*tt-zkml over tt-metal*],",
            "  " + ", ".join(f"[*{h}*]" for h in ["Model", "Parameters", "Layer #linebreak() by layer", "One com- #linebreak() mand", "Error", "Power", "Execute", "Execute #linebreak() and prove", "Error", "Power", "Execute", "With #linebreak() proof", "Error", "Power"]) + "),"]
    for g, keys in groups.items():
        L.append(f"// {titles.get(g, g)}\n#let table_fvz_{g} = {{")
        L += HEAD
        for key in keys:
            m, z, o = rows[key].get("metal"), rows[key].get("zk"), rows[key].get("ops")
            c = [name(key) + (" (10 bits)" if z and z.get("bits") == 10 else ""), f"{m['params']:,}" if m else "-"]
            em = exec_energy(m) if m else None
            c += [t(o["loop_execute_ms"]) if o else "-", "no trace" if m.get("untraced") else t(m["loop_execute_ms"]), f"{m['rel_rms_err'] * 100:.2f} %", e(em)] if m else ["-"] * 4
            if z and "prove_ms" in z:
                ez = zk_power(z)
                total = z["loop_execute_ms"] + z["prove_ms"]
                c += [t(z["loop_execute_ms"]), t(total), f"{z['rel_rms_err'] * 100:.2f} %", e(ez)]
                c += [x(z["loop_execute_ms"] / m["loop_execute_ms"]), "*" + x(total / m["loop_execute_ms"]) + "*", f"{(z['rel_rms_err'] - m['rel_rms_err']) * 100:+.2f}", x(ez / em)] if m else ["-"] * 4
                L.append(f"  [{c[0]}], " + ", ".join(f"[{ty(v)}]" for v in c[1:]) + ",")
            else:
                L.append(f"  [{c[0]}], " + ", ".join(f"[{ty(v)}]" for v in c[1:]) + ", table.cell(colspan: 8, align: center)[does not run],")
        L.append("  )\n}\n")
    # The trained networks, step by step: the time, the error and the power of the float execution, of tt-zkml's execution and
    # of the proof (the power of tt-zkml in the tables above is the mean over the last two).
    def step_w(sensors, cpu_ms, wall_ms):
        return watts(sensors) + min(CPU_W_MAX, CPU_W_PER_CORE * cpu_ms / wall_ms)

    L.append("#let table_fvz_trained_steps = {")
    L += ["  show table: set text(size: 8pt, hyphenate: false)", "  show table: set par(justify: false)",
          "  table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto, auto, auto), inset: 3.5pt, stroke: 0.4pt + luma(170), align: (x, y) => if x == 0 { left } else { right },",
          "  table.header(table.cell(colspan: 2)[], table.cell(colspan: 3, align: center, fill: luma(235))[*tt-metal (bfloat16), one command*], table.cell(colspan: 3, align: center, fill: luma(235))[*tt-zkml: forward pass*], table.cell(colspan: 2, align: center, fill: luma(235))[*tt-zkml: proof*],",
          "  " + ", ".join(f"[*{h}*]" for h in ["Model", "Parameters", "Time", "Error", "Power", "Time", "Error", "Power", "Time", "Power"]) + "),"]
    steps = []
    for key in order:
        if key[0] not in ("mnist", "zkml_benchmark"):
            continue
        m, z = rows[key].get("metal"), rows[key].get("zk")
        if not m or not z or "prove_ms" not in z:
            continue
        pm, pz, pp = exec_energy(m), exec_energy(z), step_w(z["prove_w"], z["prove_cpu_ms"], z["prove_ms"])
        steps.append((pm, pz, pp))
        c = [name(key) + (" (ZKML-Benchmark)" if key[0] == "zkml_benchmark" else ""), f"{m['params']:,}", t(m["loop_execute_ms"]), f"{m['rel_rms_err'] * 100:.2f} %", e(pm),
             t(z["loop_execute_ms"]), f"{z['rel_rms_err'] * 100:.2f} %", e(pz), t(z["prove_ms"]), "*" + e(pp) + "*"]
        L.append(f"  [{c[0]}], " + ", ".join(f"[{ty(v)}]" for v in c[1:]) + ",")
    L.append("  )\n}\n")
    if steps:
        rng = lambda i: f"[{min(v[i] for v in steps):.0f} to {max(v[i] for v in steps):.0f}~W]"
        L.append(f"#let fvz_steps_w = (float: {rng(0)}, zk: {rng(1)}, proof: {rng(2)})")
    for i, what in enumerate(["execute", "total", "power"]):
        v = sorted(r[i] for r in ratios)
        L.append(f"#let fvz_{what} = (min: [{ty(x(v[0]))}], max: [{ty(x(v[-1]))}], median: [{ty(x(statistics.median(v)))}])")
    L.append(f"#let fvz_networks = {len(ratios)}")
    if speedups:
        v = sorted(r[0] for r in speedups)
        deep = max(speedups, key=lambda r: r[1])
        L.append(f"#let fvz_trace = (min: [{ty(x(v[0]))}], max: [{ty(x(v[-1]))}], median: [{ty(x(statistics.median(v)))}], deepest: [{ty(x(deep[0]))}], deepest_layers: [{deep[1]}])")
    faster = sum(1 for r in ratios if r[0] < 1)
    L.append(f"#let fvz_zk_faster = {faster}")
    L.append(f"#let fvz_cpu_watt = [{CPU_W_PER_CORE:.1f} W each, at most {CPU_W_MAX:.0f} W]")
    L.append(f"#let fvz_chip_w = [{min(idle + busy):.0f} to {max(idle + busy):.0f}~W]")
    L.append(f"#let fvz_machine = [{head.split(', POWER')[0]}]")
    open(sys.argv[2], "w").write("\n".join(L) + "\n")
