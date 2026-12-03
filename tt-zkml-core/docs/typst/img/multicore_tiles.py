#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Danijel Radakovic
#
# SPDX-License-Identifier: MIT
"""The matmul of one layer in tiles, for docs/typst/multicore.typ: which tiles of x, of the weights and of the output every core holds, on
one core, with a batch split, with a column split and with both. Writes tiles_single.png, tiles_batch.png, tiles_column.png and
tiles_both.png next to this file.

usage: python3 multicore_tiles.py

The layer of the measurements: batch 128, 512 inputs, 512 outputs, so x is 4 x 16 tiles, the weights 16 x 16 tiles and the output 4 x 16
tiles. A grid of R x C cores: the grid row is a slice of the tile rows of x, the grid column a slice of the tile columns of the weights.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

MT, KT, NT = 4, 16, 16
CORE = ["#8fb8de", "#9fd18f", "#f2b880", "#b9a3d9"]
SHARED = "#d5d9df"
FIG_W = 7.3
U = 0.072     # inches per tile
G = 0.30      # gap between two tensors (holds the operator)
ARROW = 0.55  # gap before the input of the next layer
HEAD = 0.30
TITLE = 0.18
FOOT = 0.20
PH = HEAD + TITLE + KT * U + FOOT + 0.08
GUT = 0.10


def span(r):
    return f"{r[0]}" if len(r) == 1 else f"{r[0]} to {r[-1]}"


class Tiles:
    def __init__(self, R, C):
        self.R, self.C, self.P = R, C, R * C
        self.mt, self.nt = MT // R, NT // C
        self.H = self.P * PH + (self.P - 1) * GUT + 0.5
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
        return "the core" if self.P == 1 else f"core ({r}, {c})" if min(self.R, self.C) > 1 else f"core {r * self.C + c}"

    def text(self, x, y, s, size=7, **kw):
        self.ax.text(x, y, s, fontsize=size, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), **kw)

    def grid(self, x, y, title, foot, nr, nc, fill, mark=None):
        """fill(i, j) -> colour or None (the tile is not on this core). mark: tiles to outline, (i0, i1, j0, j1) inclusive."""
        top = y + TITLE + (KT - nr) * U / 2
        self.text(x + nc * U / 2, y + TITLE / 2, title, 7.5, weight="bold")
        for i in range(nr):
            for j in range(nc):
                f = fill(i, j)
                self.ax.add_patch(Rectangle((x + j * U, top + i * U), U, U, facecolor=f or "white", edgecolor="#555555" if f else "#c4c4c4",
                                            linewidth=0.3, zorder=2 if f else 1))
        if mark:
            i0, i1, j0, j1 = mark
            self.ax.add_patch(Rectangle((x + j0 * U, top + i0 * U), (j1 - j0 + 1) * U, (i1 - i0 + 1) * U, facecolor="none", edgecolor="black",
                                        linewidth=1.3, zorder=4))
        self.text(x + nc * U / 2, top + nr * U + 0.11, foot, 6.3, color="#444444")
        return x + nc * U

    def op(self, x, y, s):
        self.text(x + G / 2, y + TITLE + KT * U / 2, s, 13 if s == "·" else 10)
        return x + G

    def panel(self, r, c, k):
        y0 = k * (PH + GUT)
        rows, cols, own = self.rows(r), self.cols(c), self.colour(r, c)
        self.ax.add_patch(FancyBboxPatch((0.03, y0 + 0.03), FIG_W - 0.06, PH - 0.06, boxstyle="round,pad=0,rounding_size=0.06",
                                         facecolor="#fafafa", edgecolor=own, linewidth=1.6, zorder=0))
        if self.P == 1:
            head = "one core: all tile rows, all tile columns"
        else:
            part = []
            if self.R > 1:
                part.append(f"tile row{'s' * (len(rows) > 1)} {span(rows)} of x (inputs {rows[0] * 32} to {rows[-1] * 32 + 31})")
            if self.C > 1:
                part.append(f"tile columns {span(cols)} of W (neurons {cols[0] * 32} to {cols[-1] * 32 + 31})")
            head = f"{self.core_name(r, c)}: " + ", ".join(part)
        self.text(0.14, y0 + HEAD / 2 + 0.03, head, 7.6, ha="left", weight="bold")
        self.text(FIG_W - 0.14, y0 + HEAD / 2 + 0.03, f"{len(rows) * len(cols) * KT} tile multiplies", 7, ha="right", color="#444444")

        m, n = rows[0], cols[min(1, len(cols) - 1)]  # the output tile whose computation is outlined
        y = y0 + HEAD
        x = (FIG_W - (4 * KT * U + 2 * G + ARROW)) / 2
        x = self.grid(x, y, "x", f"{len(rows)} x {KT} = {len(rows) * KT} tiles", MT, KT,
                      lambda i, j: (SHARED if self.C > 1 else own) if i in rows else None, (m, m, 0, KT - 1))
        x = self.op(x, y, "·")
        x = self.grid(x, y, "W", f"{KT} x {len(cols)} = {KT * len(cols)} tiles", KT, NT,
                      lambda i, j: (SHARED if self.R > 1 else own) if j in cols else None, (0, KT - 1, n, n))
        x = self.op(x, y, "=")
        x = self.grid(x, y, "y", f"{len(rows)} x {len(cols)} = {len(rows) * len(cols)} tiles", MT, NT,
                      lambda i, j: own if i in rows and j in cols else None, (m, m, n, n))
        ym = y + TITLE + KT * U / 2
        blue = "#1f5fbf" if self.C > 1 else "#555555"
        self.ax.add_patch(FancyArrowPatch((x + 0.06, ym), (x + ARROW - 0.06, ym), arrowstyle="-|>", mutation_scale=8, linewidth=1.2 if self.C > 1 else 0.8,
                                          color=blue, zorder=5))
        if self.C > 1:
            self.text(x + ARROW / 2, ym - 0.2, "sent to", 6, color=blue, weight="bold")
            self.text(x + ARROW / 2, ym - 0.1, f"{self.C - 1} core{'s' * (self.C > 2)}", 6, color=blue, weight="bold")
            got = len(rows) * (NT - len(cols))
            foot = f"{len(rows) * len(cols)} own + {got} received"
        else:
            self.text(x + ARROW / 2, ym - 0.2, "stays on", 6, color=blue)
            self.text(x + ARROW / 2, ym - 0.1, "the core", 6, color=blue)
            foot = f"{len(rows)} x {NT} tiles, all its own"
        self.grid(x + ARROW, y, "input of the next layer", foot, MT, NT, lambda i, j: self.colour(r, j // self.nt) if i in rows else None)

    def legend(self):
        y = self.H - 0.3
        x = 0.1
        items = [(None, "#000000", 1.3, "one output tile, and the row of x tiles and the column of W tiles it is computed from")]
        if self.P > 1:
            items += [(SHARED, "#555555", 0.4, "same tiles on several cores"), ("white", "#c4c4c4", 0.4, "not on this core")]
        for k, (fill, edge, lw, label) in enumerate(items):
            if k == 1:
                x, y = 0.1, y + 0.18
            self.ax.add_patch(Rectangle((x, y - 0.06), 0.12, 0.12, facecolor=fill or "none", edgecolor=edge, linewidth=lw))
            self.text(x + 0.18, y, label, 6.8, ha="left")
            x += 0.4 + 0.058 * len(label)
        if self.P > 1:
            self.text(x, y, "coloured: held or computed by the core of that colour", 6.8, ha="left")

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
        Tiles(R, C).build(os.path.join(here, f"tiles_{name}.png"))
