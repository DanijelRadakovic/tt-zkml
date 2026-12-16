#!/usr/bin/env python3
"""../results/modulus_raw.txt of run.sh -> ../results/modulus.md"""
import json
import os
import statistics
import sys

TT7, TT10, LUM = "tt-zkml f32", "tt-zkml f32 10 bits", "LuminAIR"
be, order, head, failed, info = {}, [], [], {}, {}
for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "architectures.txt")):
    suite, model, params, dims = line.split()
    info[model] = {"suite": suite, "params": int(params), "layers": dims.count(",")}
for line in open(sys.argv[1]):
    if line.startswith("#"):
        head.append(line[1:].strip())
        continue
    kind, _, body = line.partition(" ")
    if kind not in ("bench", "failed"):
        continue
    d = json.loads(body)
    name = LUM if d["system"].startswith("LuminAIR") else {"tt-zkml 7 bits": TT7, "tt-zkml 10 bits": TT10}.get(d["system"], d["system"])
    if kind == "failed":
        failed[(d["model"], name, d["batch"])] = d["why"]
    else:
        be.setdefault((d["model"], name, d["batch"]), []).append(d)
    if d["model"] not in order:
        order.append(d["model"])
order.sort(key=list(info).index)


def med(model, name, batch, field):
    # (the memory is that of a run with a proof; a line without `prove_ms` is the forward pass alone)
    runs = [r[field] for r in be.get((model, name, batch), []) if field in r and (field != "peak_rss_mib" or "prove_ms" in r)]
    return statistics.median(runs) if runs else None


def t(v):
    return "-" if v is None else f"{v / 1000:.2f} s" if v >= 1000 else f"{v:.0f} ms" if v >= 10 else f"{v:.2f} ms"


def mem(v):
    return "-" if v is None else f"{v / 1024:.1f} GiB" if v >= 1024 else f"{v:.0f} MiB"


def cell(model, name, batch, field, fmt):
    v = med(model, name, batch, field)
    if v is not None:
        return fmt(v)
    why = failed.get((model, name, batch))
    return "-" if why is None else "not tried" if why.startswith("not tried") else "out of memory" if "out of memory" in why else "does not run"


def either(model, field, fmt):
    """With 7-bit activations, or, for a network that runs with 10 bits only, with those (marked)."""
    if med(model, TT7, 32, field) is None and med(model, TT10, 32, field) is not None:
        return fmt(med(model, TT10, 32, field)) + " (10 bits)"
    return cell(model, TT7, 32, field, fmt)


def size(kib):
    return f"{kib / 1024:.1f} MiB" if kib >= 1024 else f"{kib:.0f} KiB"


def pc(v):
    return f"{100 * v:.2f} %" if v < 0.1 else f"{100 * v:.1f} %"


print("# The MLP suites of Modulus Labs' \"The Cost of Intelligence\": tt-zkml and LuminAIR\n")
for h in head:
    print(f"- {h}")
print("- The architectures are the paper's (modulus/architectures.txt); the weights are generated here (the paper's are not published).")
print("- tt-zkml proves a batch of 32 inputs, the widths padded with zeros to multiples of \"Padding\": 32 on one core; a layer whose")
print("  weights do not fit one core needs a grid of cores, whose columns every width has to divide over, hence 64 to 512 (the smallest")
print("  with which the network runs). LuminAIR runs the widths as they are, at tt-zkml's proof parameters.")
print("- \"per input\" is the time of the batch divided by 32. Multiply-adds are those of what is run: padded and times 32 for tt-zkml.")
print("- \"out of memory\": the prover was killed at the memory limit above. \"does not run\": the device refuses the network (reasons at")
print("  the end). \"not tried\": more multiply-adds than LuminAIR fits here.")
for suite, title in (("params", "Parameter count suite"), ("depth", "Depth suite")):
    names = [m for m in order if info[m]["suite"] == suite]
    if not names:
        continue
    print(f"\n## {title}: proving\n")
    print("| Network | Parameters | Layers | Padding (7 / 10 bits) | tt-zkml: multiply-adds | tt-zkml: forward (32) | tt-zkml: prove (32) | per input | 10 bits: prove (32) | tt-zkml: memory | LuminAIR: prove (32) | LuminAIR: prove (1) | LuminAIR: memory (1) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in names:
        p = med(m, TT7, 32, "prove_ms")
        pads = " / ".join("-" if med(m, k, 32, "pad") is None else f"{med(m, k, 32, 'pad'):.0f}" for k in (TT7, TT10))
        macs = med(m, TT7, 32, "macs") or med(m, TT10, 32, "macs")
        fwd = med(m, TT7, 32, "execute_ms") or med(m, TT10, 32, "execute_ms")
        print(f"| {m} | {info[m]['params']:,} | {info[m]['layers']} | {pads} | {'-' if macs is None else f'{macs / 1e6:.1f} M'} | {t(fwd)} | {cell(m, TT7, 32, 'prove_ms', t)} | {t(p / 32) if p else '-'} | {cell(m, TT10, 32, 'prove_ms', t)} | {mem(med(m, TT7, 32, 'peak_rss_mib') or med(m, TT10, 32, 'peak_rss_mib'))} | {cell(m, LUM, 32, 'prove_ms', t)} | {cell(m, LUM, 1, 'prove_ms', t)} | {cell(m, LUM, 1, 'peak_rss_mib', mem)} |")
    print(f"\n## {title}: verification, proof size, and the error of the outputs against the float network (relative RMS)\n")
    print("| Network | tt-zkml: verify | tt-zkml: proof | LuminAIR (1): verify | LuminAIR (1): proof | Error: tt-zkml 7 bits | 10 bits | LuminAIR | Same largest output: 7 bits | 10 bits |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for m in names:
        lb = 32 if med(m, LUM, 32, "rel_rms_err") is not None else 1
        print(f"| {m} | {either(m, 'verify_ms', t)} | {either(m, 'proof_kib', size)} | {cell(m, LUM, 1, 'verify_ms', t)} | {cell(m, LUM, 1, 'proof_kib', size)} | {cell(m, TT7, 32, 'rel_rms_err', pc)} | {cell(m, TT10, 32, 'rel_rms_err', pc)} | {cell(m, LUM, lb, 'rel_rms_err', pc)} | {cell(m, TT7, 32, 'argmax_agree', lambda v: f'{100 * v:.0f} %')} | {cell(m, TT10, 32, 'argmax_agree', lambda v: f'{100 * v:.0f} %')} |")
why = {}
for (model, name, batch), w in failed.items():
    if not w.startswith("not tried"):
        why.setdefault((name, w), []).append(model)
if why:
    print("\n## What did not run\n")
    for (name, w), models in why.items():
        label = {TT7: "tt-zkml, 7 bits", TT10: "tt-zkml, 10 bits"}.get(name, name)
        print(f"- {label}: {', '.join(models)}: {w}")
