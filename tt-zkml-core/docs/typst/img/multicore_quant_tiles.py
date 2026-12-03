#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Danijel Radakovic
#
# SPDX-License-Identifier: MIT
"""One layer in tiles with the quantization steps, for docs/typst/multicore.typ: which tiles every core quantizes, multiplies and
requantizes, on one core, with a batch split, with a column split and with both. Writes quant_tiles_single.png, quant_tiles_batch.png,
quant_tiles_column.png and quant_tiles_both.png next to this file.

usage: python3 multicore_quant_tiles.py

The layer of the measurements, as in multicore_tiles.py: x is 4 x 16 tiles, the weights 16 x 16 tiles, the output 4 x 16 tiles. The first
layer is drawn, the one that quantizes x from floats; in the later layers the input is the 8-bit output of the layer before.
"""
import os

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["hatch.linewidth"] = 0.35
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

MT, KT, NT = 4, 16, 16
CORE = ["#8fb8de", "#9fd18f", "#f2b880", "#b9a3d9"]
SHARED = "#d5d9df"
HATCH = {"float": "/////", "int8": None, "int32": "....."}
BLUE, RED = "#1f5fbf", "#c0392b"
FIG_W = 9.9
U = 0.062
OP = 0.24
HEAD, TITLE, FOOT = 0.30, 0.18, 0.34
PH = HEAD + TITLE + KT * U + FOOT + 0.06
GUT = 0.10


def span(r):
    return f"{r[0]}" if len(r) == 1 else f"{r[0]} to {r[-1]}"


class QuantTiles:
    def __init__(self, R, C):
        self.R, self.C, self.P = R, C, R * C
        self.mt, self.nt = MT // R, NT // C
        self.H = self.P * PH + (self.P - 1) * GUT + (0.92 if self.P > 1 else 0.5)
        self.fig = plt.figure(figsize=(FIG_W, self.H), dpi=200)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, FIG_W)
        self.ax.set_ylim(self.H, 0)
        self.ax.axis("off")

    def rows(self, r):
        return list(range(r * self.mt, (r + 1) * self.mt))

    def cols(self, c):
        return list(range(c * self.nt, (c + 1) * self.nt))

    def colour(self, r, c):
        return CORE[r * self.C + c]

    def core_name(self, r, c):
        return f"core ({r}, {c})" if min(self.R, self.C) > 1 else f"core {r * self.C + c}"

    def text(self, x, y, s, size=7, **kw):
        self.ax.text(x, y, s, fontsize=size, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), **kw)

    def grid(self, x, y, title, kind, nr, nc, fill, notes=(), mark=None, note_colours=()):
        top = y + TITLE + (KT - nr) * U / 2
        self.text(x + nc * U / 2, y + TITLE / 2, title, 7.5, weight="bold")
        for i in range(nr):
            for j in range(nc):
                f = fill(i, j)
                self.ax.add_patch(Rectangle((x + j * U, top + i * U), U, U, facecolor=f or "white", edgecolor="#555555" if f else "#c4c4c4",
                                            linewidth=0.3, hatch=HATCH[kind] if f else None, zorder=2 if f else 1))
        if mark:
            i0, i1, j0, j1 = mark
            self.ax.add_patch(Rectangle((x + j0 * U, top + i0 * U), (j1 - j0 + 1) * U, (i1 - i0 + 1) * U, facecolor="none", edgecolor="black",
                                        linewidth=1.3, zorder=4))
        for n, line in enumerate(notes):
            colour = note_colours[n] if n < len(note_colours) else "#444444"
            self.text(x + nc * U / 2, top + nr * U + 0.10 + n * 0.115, line, 6.0, color=colour)
        return x + nc * U

    def op(self, x, y, s):
        self.text(x + OP / 2, y + TITLE + KT * U / 2, s, 13 if s == "·" else 10)
        return x + OP

    def arrow(self, x, y, w, lines, colour="black", bold=False):
        ym = y + TITLE + KT * U / 2
        self.ax.add_patch(FancyArrowPatch((x + 0.05, ym), (x + w - 0.05, ym), arrowstyle="-|>", mutation_scale=8,
                                          linewidth=1.2 if bold else 0.8, color=colour, zorder=5))
        for n, line in enumerate(reversed(lines)):
            self.text(x + w / 2, ym - 0.1 - n * 0.105, line, 6, color=colour, weight="bold" if bold else "normal")
        return x + w

    def scaler(self, group):
        """The note and its colour for a scaler that `group` cores have to agree on."""
        return ("scaler: its own", "#444444") if group == 1 else (f"scaler: agreed by {group} cores", RED)

    def panel(self, r, c, k):
        y0 = k * (PH + GUT)
        rows, cols, own = self.rows(r), self.cols(c), self.colour(r, c)
        nr, nc = len(rows), len(cols)
        self.ax.add_patch(FancyBboxPatch((0.03, y0 + 0.03), FIG_W - 0.06, PH - 0.06, boxstyle="round,pad=0,rounding_size=0.06",
                                         facecolor="#fafafa", edgecolor=own, linewidth=1.6, zorder=0))
        if self.P == 1:
            head = "one core: all tile rows, all tile columns"
        else:
            part = []
            if self.R > 1:
                part.append(f"tile row{'s' * (nr > 1)} {span(rows)} of x (inputs {rows[0] * 32} to {rows[-1] * 32 + 31})")
            if self.C > 1:
                part.append(f"tile columns {span(cols)} of W (neurons {cols[0] * 32} to {cols[-1] * 32 + 31})")
            head = f"{self.core_name(r, c)}: " + ", ".join(part)
        self.text(0.14, y0 + HEAD / 2 + 0.03, head, 7.8, ha="left", weight="bold")
        self.text(FIG_W - 0.14, y0 + HEAD / 2 + 0.03,
                  f"quantizes {nr * KT} + {KT * nc} tiles, {nr * nc * KT} tile multiplies, requantizes {nr * nc} tiles", 7, ha="right", color="#444444")

        m, n = rows[0], cols[min(1, nc - 1)]
        y = y0 + HEAD
        fx = lambda i, j: (SHARED if self.C > 1 else own) if i in rows else None
        fw = lambda i, j: (SHARED if self.R > 1 else own) if j in cols else None
        fy = lambda i, j: own if i in rows and j in cols else None
        sx, sw, sq = self.scaler(self.R), self.scaler(self.C), self.scaler(self.P)
        x = (FIG_W - (7 * KT * U + 2 * OP + 2 * 0.46 + 0.62 + 0.5)) / 2
        x = self.grid(x, y, "x", "float", MT, KT, fx, (f"{nr} x {KT} = {nr * KT} tiles", "float"))
        x = self.arrow(x, y, 0.46, ["quantize"])
        x = self.grid(x, y, "q_x", "int8", MT, KT, fx, ("8-bit", sx[0]), (m, m, 0, KT - 1), ("#444444", sx[1]))
        x = self.op(x, y, "·")
        x = self.grid(x, y, "W", "float", KT, NT, fw, (f"{KT} x {nc} = {KT * nc} tiles", "float"))
        x = self.arrow(x, y, 0.46, ["quantize"])
        x = self.grid(x, y, "q_W", "int8", KT, NT, fw, ("8-bit", sw[0]), (0, KT - 1, n, n), ("#444444", sw[1]))
        x = self.op(x, y, "=")
        x = self.grid(x, y, "accumulator", "int32", MT, NT, fy, (f"{nr} x {nc} = {nr * nc} tiles", "32-bit, exact"), (m, m, n, n))
        x = self.arrow(x, y, 0.62, ["ReLU,", "requantize"])
        x = self.grid(x, y, "output", "int8", MT, NT, fy, ("8-bit", sq[0]), (m, m, n, n), ("#444444", sq[1]))
        if self.C > 1:
            x = self.arrow(x, y, 0.5, ["sent to", f"{self.C - 1} core{'s' * (self.C > 2)}"], BLUE, True)
            last = (f"{nr * nc} own + {nr * (NT - nc)} received", "8-bit")
        else:
            x = self.arrow(x, y, 0.5, ["stays on", "the core"], "#555555")
            last = (f"{nr} x {NT} tiles, all its own", "8-bit")
        self.grid(x, y, "input of next layer", "int8", MT, NT, lambda i, j: self.colour(r, j // self.nt) if i in rows else None, last)

    def legend(self):
        y = self.H - (0.72 if self.P > 1 else 0.3)
        x = 0.1
        for kind, label in (("float", "float"), ("int8", "8-bit integer"), ("int32", "32-bit integer accumulator")):
            self.ax.add_patch(Rectangle((x, y - 0.07), 0.2, 0.14, facecolor="#e6e6e6", edgecolor="#555555", linewidth=0.5, hatch=HATCH[kind]))
            self.text(x + 0.27, y, label, 6.8, ha="left")
            x += 0.5 + 0.058 * len(label)
        self.ax.add_patch(Rectangle((x, y - 0.06), 0.12, 0.12, facecolor="none", edgecolor="black", linewidth=1.3))
        self.text(x + 0.18, y, "one output tile, and the row of x tiles and the column of W tiles it is computed from", 6.8, ha="left")
        if self.P > 1:
            y += 0.2
            x = 0.1
            for fill, edge, label in ((SHARED, "#555555", "same tiles on several cores"), ("white", "#c4c4c4", "not on this core")):
                self.ax.add_patch(Rectangle((x, y - 0.06), 0.12, 0.12, facecolor=fill, edgecolor=edge, linewidth=0.4))
                self.text(x + 0.18, y, label, 6.8, ha="left")
                x += 0.4 + 0.058 * len(label)
            self.text(x, y, "coloured: held or computed by the core of that colour", 6.8, ha="left")
            self.text(0.1, y + 0.2, "red: a scaler the cores have to agree on (each sends the scaler of its part, all use the smallest)", 6.8, ha="left", color=RED)

    def build(self, path):
        k = 0
        for r in range(self.R):
            for c in range(self.C):
                self.panel(r, c, k)
                k += 1
        self.legend()
        self.fig.savefig(path, dpi=200, facecolor="white")
        plt.close(self.fig)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    for name, (R, C) in {"single": (1, 1), "batch": (4, 1), "column": (1, 4), "both": (2, 2)}.items():
        QuantTiles(R, C).build(os.path.join(here, f"quant_tiles_{name}.png"))
