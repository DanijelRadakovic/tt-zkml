#!/usr/bin/env python3
# ../results/cnn_raw.txt -> ../results/cnn.md (standard output) and, with a second argument, the tables of ../benchmarks.typ:
#     python3 -I cnn/summarize.py results/cnn_raw.txt [results/cnn.typ [prefix of its names: cnn]] > results/cnn.md
# run.sh calls it. Standard library only.
import json
import sys

# The CPU's power is not measured (the container has no energy counter): its busy cores at the package limit over its cores.
# AMD EPYC 8124P: 125 W, 16 cores. Another processor: its numbers here.
CPU_PACKAGE_W = {"AMD EPYC 8124P 16-Core Processor": 125.0, "AMD Ryzen 7 9700X 8-Core Processor": 88.0}


# The peak rates the forward passes are set against, in multiply-adds per second.
# A Tensix core: a product of two 32 x 32 tiles of int8 (32768 multiply-adds) in 50.2 ns, measured (tt-core/benchmarks/conv_view,
# results/view.md). The CPU: all its cores with VPDPBUSD on data in the first-level cache, a vector of activations shared by eight
# outputs, measured with cnn/vnni_peak.c ("shared", a thread per core); another processor: its number here.
TENSIX_CORE_MACS = 32768 / 50.2e-9
CPU_PEAK_MACS = {"AMD EPYC 8124P 16-Core Processor": 2.0e12}


def rate(macs_per_s):
    g = macs_per_s / 1e9
    return f"{g:.0f} G/s" if g < 1000 else f"{g / 1000:.2f} T/s"


def t(ms):
    if ms is None:
        return "-"
    if ms < 1:
        return f"{ms * 1000:.0f} us"
    if ms < 10:
        return f"{ms:.2f} ms"
    if ms < 1000:
        return f"{ms:.1f} ms" if ms < 100 else f"{ms:.0f} ms"
    return f"{ms / 1000:.2f} s" if ms < 10000 else f"{ms / 1000:.1f} s"


def size(kib):
    return f"{kib:.0f} KiB" if kib < 1024 else f"{kib / 1024:.1f} MiB"


def mem(mib):
    return f"{mib:.0f} MiB" if mib < 1024 else f"{mib / 1024:.1f} GiB"


def energy(j):
    if j < 1e-3:
        return f"{j * 1e6:.0f} uJ"
    if j < 1:
        return f"{j * 1e3:.1f} mJ" if j < 0.1 else f"{j * 1e3:.0f} mJ"
    return f"{j:.2f} J" if j < 100 else (f"{j:.0f} J" if j < 10000 else f"{j / 1000:.1f} kJ")


def count(n):
    return f"{int(n):,}"


def main():
    head, rows, power, failed = {}, {}, {}, {}
    order = []
    for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
        line = line.strip()
        if line.startswith("# "):
            head = dict(p.split("=", 1) for p in line[2:].split("; "))
        elif line.startswith("bench "):
            r = json.loads(line[6:])
            rows[r["model"]] = r
            order.append(r["model"])
        elif line.startswith("power "):
            r = json.loads(line[6:])
            m = r.pop("model")
            for k, v in r.items():
                vals = [float(x) for x in v.split("/") if x]
                power.setdefault(m, {})[k] = sum(vals) / len(vals) if vals else 0.0
        elif line.startswith("failed "):
            r = json.loads(line[7:])
            failed[r["model"]] = r["why"]
            order.append(r["model"])
    # the accuracy with trained weights (cnn/accuracy.sh), if it was measured: next to the raw file, for the default set only
    import os
    acc = []
    acc_path = os.path.join(os.path.dirname(sys.argv[1]), "cnn_accuracy_raw.txt")
    if os.path.basename(sys.argv[1]) == "cnn_raw.txt" and os.path.exists(acc_path):
        acc = [json.loads(l[9:]) for l in open(acc_path, encoding="utf-8") if l.startswith("accuracy ")]
        # (the small networks, then the networks of ImageNet on its validation set, then the same on ImageNetV2)
        acc.sort(key=lambda a: 0 if a["classes"] != 1000 else 1 if "validation" in a["dataset"] else 2)
    cores = int(head.get("cores", "16"))
    package = CPU_PACKAGE_W.get(head.get("cpu", ""), 125.0)
    per_core = package / cores

    def cpu_w(cpu_ms, wall_ms):
        return min(package, per_core * cpu_ms / wall_ms) if wall_ms else 0.0

    out = []
    w = out.append
    w("# Networks of convolutions: the CPU (AVX-512 VNNI) against the card, and the proof")
    w("")
    w(f"- **Machine**: {head.get('cpu', '?')} ({cores} cores, {head.get('threads', '?')} threads), {head.get('memory_gib', '?')} GiB of memory; "
      f"Blackhole {head.get('card', '?')} (one card is used); load {head.get('load', '?')}, {head.get('date', '?')}. "
      f"{head.get('images', '1')} image(s) per pass, loops of {head.get('power_secs', '?')} s.")
    w("- **The networks** have random weights (uniform, the scale of a layer from its inputs) and a bias in every layer with weights. LeNet-5 with")
    w("  max pooling; ResNet-20 with its 1 x 1 shortcuts; VGG16 and VGG19; ResNet-50 with the bottleneck blocks 3-4-6-3 (the pooling behind its first")
    w("  convolution is the library's 2 x 2 max pooling, not 3 x 3 with the stride 2). An average over a map is a depthwise convolution.")
    w("- **CPU**: the SAME quantized network the card runs (7-bit weights and activations, int32 accumulators), its products with")
    w("  `VPDPBUSD` (AVX-512 VNNI), with 1 thread and with a thread per core; the mean of a loop. Straightforward code, not a tuned library.")
    w("- **The card**: `Model::forward`, from the floats of the input to the trace on the host (the scalers and the accumulators of")
    w("  every layer, which the proof needs), the mean of a loop. \"integers\": the CPU's and the card's are compared, all of them.")
    w(f"- **Power and energy.** The CPU: an ESTIMATE, its busy cores (CPU time over elapsed time) at {per_core:.1f} W each, at most {package:.0f} W")
    w("  (the package limit over the cores; this container exposes no energy counter). The card: read from its sensors during the loop")
    w("  (the mean of the cards' sensors, a resolution of 1 W), plus the host's CPU at the same estimate. Energy: power times the time of a pass.")
    w("- **Error**: relative RMS error of the card's output against the same network in 64-bit floats.")
    w("")
    w("## Execution: the CPU against the card")
    w("")
    w("| Model | Parameters | Multiply-adds | CPU: 1 thread | CPU: " + str(cores) + " threads | power | energy | Card: forward pass | of which: trace to the host | power | energy | Card / CPU: time | energy | error | integers |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in order:
        if m in failed and m not in rows:
            w(f"| {m} | did not run: {failed[m]} | | | | | | | | | | | | | |")
            continue
        r = rows[m]
        p = power.get(m, {})
        best = min(("cpu1", "cpucores"), key=lambda k: r[k + "_ms"])
        cw = cpu_w(r[best + "_cpu_ms"], r[best + "_ms"])
        ce = cw * r[best + "_ms"] / 1e3
        dw = p.get("execute_w", 0.0) + cpu_w(r["device_cpu_ms"], r["device_ms"])
        de = dw * r["device_ms"] / 1e3
        err = f"{r['rel_rms_err'] * 100:.2f} %" if "rel_rms_err" in r else "-"
        w(f"| {r['title']} | {count(r['parameters'])} | {r['macs'] / 1e6:,.1f} M | {t(r['cpu1_ms'])} | {t(r['cpucores_ms'])} | {cw:.0f} W | {energy(ce)} | "
          f"{t(r['device_ms'])} | {t(r['device_read_ms'] + r['device_copy_ms']) if 'device_read_ms' in r else '-'} | {dw:.0f} W | {energy(de)} | {r['device_ms'] / r[best + '_ms']:.2f}x | {de / ce:.2f}x | {err} | {'the same' if r['same_integers'] else 'DIFFER'} |")
    w("")
    w("The power and the energy of the CPU are those of its faster run (1 thread or a thread per core). Card / CPU below 1: the card is faster, or needs less energy.")
    parts = [m for m in order if m in rows and "device_read_ms" in rows[m]]
    if parts:
        w("")
        w("## What a forward pass on the card is made of: is the transfer worth it?")
        w("")
        w("The CPU has its result in the memory of the host when it has computed it; the card has to be given the input and asked for")
        w("the trace. The pass of the card above is all of this:")
        w("")
        w("- **input to the card**: the input quantized, laid out as the card reads it, and sent;")
        w("- **program on the card**: started and waited for (the computation itself);")
        w("- **trace to the host**: the accumulators of every layer read from the card's memory, and copied out of the card's tiles into")
        w("  the trace (the two together: what the card pays and the CPU does not);")
        w("- **host**: what the host computes of the pass itself (the max poolings and the output of the network, from the accumulators).")
        w("")
        w("The last columns: the pass of the card without its two transfers against the CPU, and with them (the column of the table above).")
        w("")
        w("| Model | CPU: best | Card: whole pass | input to the card | program on the card | trace to the host | (read + copy) | host | trace | transfers / pass | Card / CPU: without the transfers | with |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for m in parts:
            r = rows[m]
            best = min(r["cpu1_ms"], r["cpucores_ms"])
            back = r["device_read_ms"] + r["device_copy_ms"]
            moved = back + r["device_input_ms"]
            w(f"| {r['title']} | {t(best)} | {t(r['device_ms'])} | {t(r['device_input_ms'])} | {t(r['device_program_ms'])} | **{t(back)}** | {t(r['device_read_ms'])} + {t(r['device_copy_ms'])} | "
              f"{t(r['device_host_ms'])} | {size(r['trace_mib'] * 1024)} | {moved / r['device_ms'] * 100:.0f} % | {(r['device_ms'] - moved) / best:.2f}x | {r['device_ms'] / best:.2f}x |")
        w("")
        w("(The parts are measured inside the library and summed over the loop; a pass has a little more than their sum, the call itself.)")
    if acc:
        w("")
        w("## Accuracy with trained weights, next to the error with generated ones")
        w("")
        w("The tables above are of networks with generated weights: their \"error\" says how far the outputs of the card are from the float")
        w("network's on one image, not whether a class changes. Here the same networks have TRAINED weights and run on a labelled test set")
        w("(`cnn/trained.py`, `cnn/accuracy.sh`): how many images get the class of their label, on the card and in the float network (the")
        w("same weights and the same images in PyTorch), on how many images the two give the same class, and how far the outputs are apart.")
        w("")
        w("| Model | Weights | Test set | Images | Float, as trained: top-1 | Float: top-1 | Card: top-1 | Difference | Float: top-5 | Card: top-5 | The same class | Outputs: error, trained | error, generated weights |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for a in acc:
            gen = rows.get(a["model"], {}).get("rel_rms_err")
            five = a["classes"] > 10
            f5 = f"{a['float_top5'] * 100:.2f} %" if five else "-"
            c5 = f"{a['card_top5'] * 100:.2f} %" if five else "-"
            g = f"{gen * 100:.2f} %" if gen is not None else "-"
            o = f"{a['float_top1_original'] * 100:.2f} %" if a.get("float_top1_original") is not None else "the same"
            w(f"| {a['title']} | {a['trained']} | {a['dataset']} | {count(a['images'])} | {o} | {a['float_top1'] * 100:.2f} % | {a['card_top1'] * 100:.2f} % | "
              f"{(a['card_top1'] - a['float_top1']) * 100:+.2f} | {f5} | {c5} | {a['same_class'] * 100:.2f} % | {a['rel_rms_err'] * 100:.2f} % | {g} |")
        w("")
        w("Float, as trained: a ResNet of torchvision has a 3 x 3 max pooling with the stride 2 behind its first convolution, the network here")
        w("a 2 x 2 max pooling; that column is the float network with its own pooling, \"Float\" the float network with the pooling of the card.")
        w("Difference: in percentage points, the card less the float network. The last two columns are the relative RMS error of the outputs")
        w("against the float network: over the test set with the trained weights, and on one image with the generated ones (the tables above).")
    used = [m for m in order if m in rows and rows[m].get("device_cores")]
    cpu_peak = CPU_PEAK_MACS.get(head.get("cpu", ""))
    if used and cpu_peak:
        w("")
        w("## How much of the machines a forward pass uses")
        w("")
        w("Multiply-adds per second (one multiply-add is two operations), achieved against what the hardware can do. The peak of the card:")
        w(f"{TENSIX_CORE_MACS / 1e9:.0f} G/s per Tensix core (a product of two 32 x 32 tiles of int8 in 50.2 ns, measured), times the cores the program ran on.")
        w(f"The peak of the CPU: {rate(cpu_peak)} on its {cores} cores (VPDPBUSD on data in the first-level cache, `cnn/vnni_peak.c`).")
        w("")
        w("| Model | Multiply-adds | Card: cores | peak of them | program on the card | of its peak | whole pass | CPU: best run | of its peak |")
        w("|---|---|---|---|---|---|---|---|---|")
        for m in used:
            r = rows[m]
            best = min(r["cpu1_ms"], r["cpucores_ms"])
            peak = r["device_cores"] * TENSIX_CORE_MACS
            prog, whole, cpu = r["macs"] / r["device_program_ms"] * 1e3, r["macs"] / r["device_ms"] * 1e3, r["macs"] / best * 1e3
            w(f"| {r['title']} | {r['macs'] / 1e6:,.1f} M | {int(r['device_cores'])} | {rate(peak)} | {rate(prog)} | {prog / peak * 100:.1f} % | {rate(whole)} | {rate(cpu)} | {cpu / cpu_peak * 100:.1f} % |")
    proven = [m for m in order if m in rows and "prove_total_ms" in rows[m]]
    if proven:
        certified = all(rows[m].get("certified") for m in proven)
        w("")
        w("## The proof of the card's execution")
        w("")
        w("From the trace of the card to the proof, on the CPU: the **post-processing** on the host is everything between the forward pass and")
        w("the prover proper, as one number: the witness out of the trace (the quantized input and weights, the requantized values of every")
        w("layer, the checks that the trace is an execution of the model) and the columns of every component of the proof (the values as")
        w("elements of the field M31). The **proof** is the rest: the commitments to the columns, the lookups, the constraints, FRI.")
        w("Peak memory: the largest resident memory of the process during the post-processing and the proof.")
        w("")
        w("| Model | Card: forward pass | Host: post-processing | Proof | Together | Peak memory | Proof size | Proving: energy (CPU, estimate) |")
        w("|---|---|---|---|---|---|---|---|")
        for m in proven:
            r = rows[m]
            pw = cpu_w(r["prove_cpu_ms"], r["prove_total_ms"])
            w(f"| {r['title']} | {t(r['device_ms'])} | {t(r['post_ms'])} | {t(r['prove_rest_ms'])} | {t(r['device_ms'] + r['prove_total_ms'])} | {mem(r['prove_peak_mib'])} | "
              f"{size(r['proof_kib'])} | {energy(pw * r['prove_total_ms'] / 1e3)} ({pw:.0f} W) |")
        w("")
        w("## Once per model, and the verifier")
        w("")
        if certified:
            w("The **commitment** is made once per model and kept by the prover: the committed quantized weights with the certificate that they are")
            w("the quantization of the committed floats (`ProverModel::new_certified`). The **first verification** has the proof, the input and")
            w("the commitment as it is published, and checks the certificate too. A verifier that verifies again keeps a **key** for the model")
            w("and the number of images (`VerifyingKey::new`: the certificate checked, the constant columns committed); with it a verification")
            w("is the last column.")
        else:
            w("The **commitment** (of the quantized weights, `ProverModel::new_quantized`) is made once per model and kept by the prover. A")
            w("verifier that verifies again keeps a **key** for the model and the number of images (`VerifyingKey::new`).")
        w("")
        w("| Model | Commitment: time | peak memory | certificate | Verification: the first time | Making the key (once) | Verification with the key |")
        w("|---|---|---|---|---|---|---|")
        for m in proven:
            r = rows[m]
            cert = size(r["certificate_kib"]) if r.get("certificate_kib") else "-"
            w(f"| {r['title']} | {t(r['commit_ms'])} | {mem(r['commit_peak_mib'])} | {cert} | {t(r['verify_first_ms'])} | {t(r['key_ms'])} | {t(r['verify_key_ms'])} |")
    if failed:
        w("")
        w("## What did not run")
        w("")
        for m, why in failed.items():
            w(f"- {m}: {why}")
    print("\n".join(out))
    if len(sys.argv) > 2:
        typst(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "cnn", sys.argv[1], head, [rows[m] for m in order if m in rows], power, cores, package, cpu_w, acc)


def typst(path, prefix, raw, head, rs, power, cores, package, cpu_w, acc=()):
    """The tables and the numbers of the section of benchmarks.typ."""
    def ty(v):
        return v.replace(" us", "~µs").replace(" ms", "~ms").replace(" s", "~s").replace(" %", "~%").replace(" W", "~W").replace(" MiB", "~MiB").replace(" GiB", "~GiB").replace(" KiB", "~KiB").replace(" mJ", "~mJ").replace(" kJ", "~kJ").replace(" J", "~J")

    def short(r):
        return r["title"].replace(", 28 x 28", "").replace(", 32 x 32", "").replace(", 224 x 224", "")

    def table(name, widths, groups, heads, lines):
        L = [f"#let {name} = {{", "  show table: set text(size: 7.6pt, hyphenate: false)", "  show table: set par(justify: false)",
             f"  table(columns: ({widths}), inset: 3.2pt, stroke: 0.4pt + luma(170), align: (x, y) => if x == 0 {{ left }} else {{ right }},",
             "  table.header(" + ", ".join(f"table.cell(colspan: {n}, align: center, fill: luma(235))[{'*' + g + '*' if g else ''}]" for g, n in groups) + ",",
             "  " + ", ".join(f"[*{h}*]" for h in heads) + "),"]
        for c in lines:
            L.append("  " + ", ".join(f"[{ty(v)}]" for v in c) + ",")
        L += ["  )", "}", ""]
        return L

    best = lambda r: min(r["cpu1_ms"], r["cpucores_ms"])
    L = [f"// generated by cnn/summarize.py from {raw}: do not edit", ""]
    ex, parts, proof, ver = [], [], [], []
    for r in rs:
        p = power.get(r["model"], {})
        b = min(("cpu1", "cpucores"), key=lambda k: r[k + "_ms"])
        cw = cpu_w(r[b + "_cpu_ms"], r[b + "_ms"])
        ce = cw * r[b + "_ms"] / 1e3
        dw = p.get("execute_w", 0.0) + cpu_w(r["device_cpu_ms"], r["device_ms"])
        de = dw * r["device_ms"] / 1e3
        back = r.get("device_read_ms", 0) + r.get("device_copy_ms", 0)
        ex.append([short(r), f"{r['parameters'] / 1e6:.2f} M", f"{r['macs'] / 1e6:,.1f} M", t(r["cpu1_ms"]), t(r["cpucores_ms"]), f"{cw:.0f} W", energy(ce),
                   t(r["device_ms"]), t(back), f"{dw:.0f} W", energy(de), f"*{r['device_ms'] / best(r):.2f} x*", f"{de / ce:.2f} x", f"{r['rel_rms_err'] * 100:.2f} %" if "rel_rms_err" in r else "-"])
        if "device_read_ms" in r:
            moved = back + r["device_input_ms"]
            parts.append([short(r), t(best(r)), t(r["device_ms"]), t(r["device_input_ms"]), t(r["device_program_ms"]), f"*{t(back)}*", t(r["device_read_ms"]), t(r["device_copy_ms"]), t(r["device_host_ms"]),
                          size(r["trace_mib"] * 1024), f"{moved / r['device_ms'] * 100:.0f} %", f"{(r['device_ms'] - moved) / best(r):.2f} x", f"{r['device_ms'] / best(r):.2f} x"])
        if "prove_total_ms" in r:
            pw = cpu_w(r["prove_cpu_ms"], r["prove_total_ms"])
            proof.append([short(r), t(r["device_ms"]), t(r["post_ms"]), t(r["prove_rest_ms"]), f"*{t(r['device_ms'] + r['prove_total_ms'])}*", mem(r["prove_peak_mib"]), size(r["proof_kib"]), energy(pw * r["prove_total_ms"] / 1e3)])
            ver.append([short(r), t(r["commit_ms"]), mem(r["commit_peak_mib"]), size(r["certificate_kib"]) if r.get("certificate_kib") else "-", t(r["verify_first_ms"]), t(r["key_ms"]), t(r["verify_key_ms"])])
    L += table(f"table_{prefix}_execution", "1fr, " + ", ".join(["auto"] * 13),
               [("", 3), ("CPU, AVX-512 VNNI", 4), ("The card", 4), ("Card over CPU", 2), ("", 1)],
               ["Model", "Para- #linebreak() meters", "Multiply- #linebreak() adds", "1 #linebreak() thread", f"{cores} #linebreak() threads", "Power", "Energy", "Forward #linebreak() pass", "of it: trace #linebreak() to the host", "Power", "Energy", "Time", "Energy", "Error"], ex)
    L += table(f"table_{prefix}_parts", "1fr, " + ", ".join(["auto"] * 12),
               [("", 2), ("A forward pass of the card", 8), ("", 1), ("Card over CPU", 2)],
               ["Model", "CPU: best", "Whole pass", "Input to #linebreak() the card", "Program on #linebreak() the card", "Trace to #linebreak() the host", "= read", "+ copy", "Host", "Size of #linebreak() the trace", "Transfers #linebreak() of the pass", "without the #linebreak() transfers", "with"], parts)
    L += table(f"table_{prefix}_proof", "3.4cm, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr",
               [("", 1), ("From the input to the proof", 4), ("The proof", 3)],
               ["Model", "Card: forward pass", "Host: post-processing", "Proof", "Together", "Peak memory", "Size", "Energy (CPU, estimate)"], proof)
    L += table(f"table_{prefix}_verifier", "3.4cm, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr",
               [("", 1), ("The commitment, once per model", 3), ("The verifier", 3)],
               ["Model", "Time", "Peak memory", "Certificate", "The first time", "Making the key (once)", "With the key"], ver)
    # the networks as columns: the table of a few networks side by side
    if all("prove_total_ms" in r for r in rs):
        names = [short(r).split(" (")[0] for r in rs]
        lines = [
            ["Layers (with the poolings)"] + [f"{int(r['layers'])}" for r in rs],
            ["Parameters"] + [f"{r['parameters'] / 1e6:.2f} M" for r in rs],
            ["Multiply-adds, one image"] + [f"{r['macs'] / 1e6:.0f} M" for r in rs],
            ["CPU, AVX-512 VNNI: 1 thread"] + [t(r["cpu1_ms"]) for r in rs],
            [f"CPU, AVX-512 VNNI: {cores} threads"] + [t(r["cpucores_ms"]) for r in rs],
            ["Forward pass on the card"] + [f"*{t(r['device_ms'])}*" for r in rs],
            ["of it: the program on the card"] + [t(r["device_program_ms"]) for r in rs],
            ["of it: the trace to the host"] + [t(r["device_read_ms"] + r["device_copy_ms"]) for r in rs],
            ["Card over the CPU's best run"] + [f"{r['device_ms'] / best(r):.2f} x" for r in rs],
            ["Differences card / CPU"] + ["0" if r["same_integers"] else "DIFFER" for r in rs],
            ["Error against the floats"] + [f"{r['rel_rms_err'] * 100:.2f} %" if "rel_rms_err" in r else "-" for r in rs],
            ["Commitment with its certificate (once)"] + [t(r["commit_ms"]) for r in rs],
            ["its peak memory"] + [mem(r["commit_peak_mib"]) for r in rs],
            ["Host: post-processing"] + [t(r["post_ms"]) for r in rs],
            ["Proof"] + [f"*{t(r['prove_rest_ms'])}*" for r in rs],
            ["Peak memory of the two"] + [f"*{mem(r['prove_peak_mib'])}*" for r in rs],
            ["Proof size"] + [size(r["proof_kib"]) for r in rs],
            ["Verification: the first time"] + [t(r["verify_first_ms"]) for r in rs],
            ["Verification with the key"] + [t(r["verify_key_ms"]) for r in rs],
        ]
        L += [f"#let table_{prefix}_summary = {{", "  show table: set par(justify: false)",
              f"  table(columns: (5.4cm, {', '.join(['1fr'] * len(rs))}), inset: 4pt, stroke: 0.4pt + luma(170), align: (x, y) => if x == 0 {{ left }} else {{ right }},",
              "  [], " + ", ".join(f"[*{n}*]" for n in names) + ","]
        for c in lines:
            L.append("  " + ", ".join(f"[{ty(v)}]" for v in c) + ",")
        L += ["  )", "}", ""]
        rngt = lambda f: f"{t(min(map(f, rs)))} to {t(max(map(f, rs)))}"
        L.append(f'#let {prefix}_forward = [{ty(rngt(lambda r: r["device_ms"]))}]')
        L.append(f'#let {prefix}_program = [{ty(rngt(lambda r: r["device_program_ms"]))}]')
        L.append(f'#let {prefix}_prove = [{ty(rngt(lambda r: r["post_ms"] + r["prove_rest_ms"]))}]')
        L.append(f'#let {prefix}_memory = [{ty(mem(min(r["prove_peak_mib"] for r in rs)))} to {ty(mem(max(r["prove_peak_mib"] for r in rs)))}]')
        L.append(f'#let {prefix}_size = [{ty(size(min(r["proof_kib"] for r in rs)))} to {ty(size(max(r["proof_kib"] for r in rs)))}]')
        L.append(f'#let {prefix}_commit = [{ty(rngt(lambda r: r["commit_ms"]))}]')
        L.append(f'#let {prefix}_verify_key = [{ty(rngt(lambda r: r["verify_key_ms"]))}]')
    if acc:
        by = {r["model"]: r for r in rs}
        lines = []
        for a in acc:
            gen = by.get(a["model"], {}).get("rel_rms_err")
            name = a["title"].replace(", 28 x 28", "").replace(", 32 x 32", "").replace(", 224 x 224", "")
            lines.append([name, a["dataset"].replace(" (matched frequency)", "").replace(" test set", "").replace(" validation set (ILSVRC 2012)", " validation"), count(a["images"]), (f"{a['float_top1_original'] * 100:.2f} %" if a.get("float_top1_original") is not None else "="), f"{a['float_top1'] * 100:.2f} %", f"*{a['card_top1'] * 100:.2f} %*",
                          f"{(a['card_top1'] - a['float_top1']) * 100:+.2f}", (f"{a['float_top5'] * 100:.2f} %" if a["classes"] > 10 else "-"), (f"{a['card_top5'] * 100:.2f} %" if a["classes"] > 10 else "-"),
                          f"{a['same_class'] * 100:.2f} %", f"{a['rel_rms_err'] * 100:.2f} %", (f"{gen * 100:.2f} %" if gen is not None else "-")])
        L += table(f"table_{prefix}_accuracy", "1fr, " + ", ".join(["auto"] * 11),
                   [("", 3), ("Top-1", 4), ("Top-5", 2), ("", 1), ("Error of the outputs", 2)],
                   ["Model", "Test set", "Images", "Float, as #linebreak() trained", "Float", "Card", "Diffe- #linebreak() rence", "Float", "Card", "The same #linebreak() class", "trained #linebreak() weights", "generated #linebreak() weights"], lines)
        # (the numbers of the text: on the validation set of ImageNet if it was run, on ImageNetV2 otherwise)
        main = [a for a in acc if "validation" in a["dataset"]] or [a for a in acc if a["classes"] == 1000]
        vgg = [a for a in main if a["model"].startswith("vgg")]
        res = [a for a in main if a["model"].startswith("resnet")]
        d = lambda a: (a["card_top1"] - a["float_top1"]) * 100
        if vgg and res:
            L.append(f'#let {prefix}_accuracy_vgg = [{min(map(d, vgg)):+.2f} to {max(map(d, vgg)):+.2f}]')
            L.append(f'#let {prefix}_accuracy_resnet = [{min(map(d, res)):+.2f} to {max(map(d, res)):+.2f}]')
            L.append(f'#let {prefix}_accuracy_pool = [{min((a["float_top1_original"] - a["float_top1"]) * 100 for a in res):.1f} to {max((a["float_top1_original"] - a["float_top1"]) * 100 for a in res):.1f}]')
            L.append(f'#let {prefix}_accuracy_same_vgg = [{min(a["same_class"] for a in vgg) * 100:.0f} to {max(a["same_class"] for a in vgg) * 100:.0f} %]')
            L.append(f'#let {prefix}_accuracy_same_resnet = [{min(a["same_class"] for a in res) * 100:.0f} to {max(a["same_class"] for a in res) * 100:.0f} %]')
            L.append(f'#let {prefix}_accuracy_err_vgg = [{min(a["rel_rms_err"] for a in vgg) * 100:.0f} to {max(a["rel_rms_err"] for a in vgg) * 100:.0f} %]')
            L.append(f'#let {prefix}_accuracy_err_resnet = [{min(a["rel_rms_err"] for a in res) * 100:.0f} to {max(a["rel_rms_err"] for a in res) * 100:.0f} %]')
        diff = [(a["card_top1"] - a["float_top1"]) * 100 for a in acc]
        L.append(f'#let {prefix}_accuracy_diff = [{min(diff):+.2f} to {max(diff):+.2f}]')
        L.append(f'#let {prefix}_accuracy_same = [{min(a["same_class"] for a in acc) * 100:.2f} to {max(a["same_class"] for a in acc) * 100:.2f} %]')
        L.append(f'#let {prefix}_accuracy_models = [{len(acc)}]')
    cpu_peak = CPU_PEAK_MACS.get(head.get("cpu", ""))
    used = [r for r in rs if r.get("device_cores")]
    if used and cpu_peak:
        lines = []
        for r in used:
            peak = r["device_cores"] * TENSIX_CORE_MACS
            prog, whole, cpu = r["macs"] / r["device_program_ms"] * 1e3, r["macs"] / r["device_ms"] * 1e3, r["macs"] / best(r) * 1e3
            lines.append([short(r), f"{r['macs'] / 1e9:.2f} G", f"{int(r['device_cores'])}", rate(peak), rate(prog), f"*{prog / peak * 100:.1f} %*", rate(whole), rate(cpu), f"{cpu / cpu_peak * 100:.1f} %"])
        L += table(f"table_{prefix}_peak", "1fr, " + ", ".join(["auto"] * 8),
                   [("", 2), ("The card", 5), ("The CPU", 2)],
                   ["Model", "Multiply-adds", "Cores", "Their peak", "Program on #linebreak() the card", "of the peak", "Whole pass", "Best run", "of its peak"], lines)
        share = lambda r: r["macs"] / r["device_program_ms"] * 1e3 / (r["device_cores"] * TENSIX_CORE_MACS) * 100
        L.append(f'#let {prefix}_peak_core = [{TENSIX_CORE_MACS / 1e9:.0f} G]')
        L.append(f'#let {prefix}_peak_cpu = [{rate(cpu_peak).replace(" T/s", "")} T]')
        L.append(f'#let {prefix}_peak_share = [{min(map(share, used)):.1f} to {max(map(share, used)):.1f} %]')
        L.append(f'#let {prefix}_peak_card = [{rate(max(r["device_cores"] for r in used) * TENSIX_CORE_MACS).replace(" T/s", "")} T]')
        L.append(f'#let {prefix}_peak_best = [{rate(max(r["macs"] / r["device_program_ms"] * 1e3 for r in used)).replace(" T/s", "")} T]')
    # a network by its name, for the text of other sections: #cnn_of.at("resnet50").prove
    if all("prove_total_ms" in r for r in rs):
        L.append(f"#let {prefix}_of = (")
        for r in rs:
            L.append(f'  "{r["model"]}": (forward: [{ty(t(r["device_ms"]))}], prove: [{ty(t(r["post_ms"] + r["prove_rest_ms"]))}], memory: [{ty(mem(r["prove_peak_mib"]))}], size: [{ty(size(r["proof_kib"]))}], '
                     f'commit: [{ty(t(r["commit_ms"]))}], commit_memory: [{ty(mem(r["commit_peak_mib"]))}], verify_first: [{ty(t(r["verify_first_ms"]))}], verify_key: [{ty(t(r["verify_key_ms"]))}], error: [{r["rel_rms_err"] * 100:.1f}~%]),')
        L.append(")")
    # the numbers of the text
    big = [r for r in rs if r["macs"] >= 10e6]  # (every network but LeNet-5)
    ratio = lambda r: best(r) / r["device_ms"]
    bare = lambda r: best(r) / (r["device_ms"] - r["device_read_ms"] - r["device_copy_ms"] - r["device_input_ms"])
    share = lambda r: (r["device_read_ms"] + r["device_copy_ms"] + r["device_input_ms"]) / r["device_ms"] * 100
    back_share = lambda r: (r["device_read_ms"] + r["device_copy_ms"]) / r["device_ms"] * 100
    post = lambda r: r["post_ms"] / (r["device_ms"] + r["prove_total_ms"]) * 100
    rng = lambda f, xs, fmt: f"{min(map(f, xs)):{fmt}} to {max(map(f, xs)):{fmt}}"
    L.append(f'#let {prefix}_machine = [{head.get("cpu", "?")} ({cores} cores, {head.get("threads", "?")} threads), {head.get("memory_gib", "?")} GiB of memory, Blackhole {head.get("card", "?")}, {head.get("date", "?")[:10]}]')
    L.append(f'#let {prefix}_cpu_watt = [{package / cores:.1f} W each, at most {package:.0f} W]')
    L.append(f'#let {prefix}_faster = [{rng(ratio, big, ".1f")}]')
    L.append(f'#let {prefix}_faster_bare = [{rng(bare, big, ".0f")}]')
    L.append(f'#let {prefix}_transfers = [{rng(share, rs, ".0f")} %]')
    L.append(f'#let {prefix}_trace_back = [{rng(back_share, rs, ".0f")} %]')
    proven = [r for r in rs if "prove_total_ms" in r]
    if proven:
        L.append(f'#let {prefix}_post = [{rng(post, proven, ".0f")} %]')
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


main()
