#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Danijel Radakovic
#
# SPDX-License-Identifier: MIT
"""Markdown tables from results/net.txt: network time (us) per batch size M and width W, rows = depth L, and the device against the best CPU.

CPU cells are `median / minimum` of the runs: on a shared host the median of a multi-threaded run includes the other tenants' load, and the
minimum is the closest to the undisturbed CPU. The device is compared with the best CPU *minimum* (the comparison least favourable to the device)."""
import re, sys
from collections import defaultdict

rows = defaultdict(dict)  # (M, W) -> {L: {label: net_us}}
mins = defaultdict(dict)  # (M, W) -> {L: {label: min_us}}
threads = set()
for line in open(sys.argv[1]):
    m = re.match(r"net (cpu-simd|cpu|device) (?:threads=(\d+)|(\w+)) M=(\d+) W=(\d+) L=(\d+): net_us=([\d.]+)(?: layer_us=[\d.]+ min_us=([\d.]+))?", line)
    if not m:
        continue
    kind, th, dt, M, W, L, us, mn = m.groups()
    if th:
        threads.add(int(th))
    label = f"C++ {th}" if kind == "cpu" else f"AVX2 {th}" if kind == "cpu-simd" else f"device {dt}"
    rows[(int(M), int(W))].setdefault(int(L), {})[label] = float(us)
    mins[(int(M), int(W))].setdefault(int(L), {})[label] = float(mn if mn else us)

ths = sorted(threads)
scalar = [f"C++ {t}" for t in ths]
simd = [f"AVX2 {t}" for t in ths]
order = scalar + simd + ["device bf16"]
for (M, W), by_l in sorted(rows.items()):
    print(f"\n### x = {M} x {W}, {W} x {W} layers (network time in us, CPU cells are median / minimum; C++ = scalar reference, AVX2 = hand-written SIMD; the number is the thread count)\n")
    print("| L | MACs | " + " | ".join(order) + " | best CPU (minimum) | device vs best CPU minimum | AVX2 1 thread vs C++ 1 thread |")
    print("|---|---|" + "---|" * (len(order) + 3))
    for L, d in sorted(by_l.items()):
        mn = mins[(M, W)][L]
        cells = [(f"{d[o]:.0f} / {mn[o]:.0f}" if o != "device bf16" else f"{d[o]:.0f}") if o in d else "n/a" for o in order]
        cpu = {o: mn[o] for o in scalar + simd if o in d}
        best = min(cpu, key=cpu.get) if cpu else None
        dev = d.get("device bf16")
        ratio = "n/a" if not (dev and best) else (f"{cpu[best] / dev:.1f}x faster" if dev <= cpu[best] else f"{dev / cpu[best]:.1f}x slower")
        s1 = f"{d[scalar[0]] / d[simd[0]]:.1f}x" if scalar[0] in d and simd[0] in d else "n/a"
        print(f"| {L} | {L * M * W * W / 1e6:.1f} M | " + " | ".join(cells) + f" | {best} ({cpu[best]:.0f}) | {ratio} | {s1} |")
