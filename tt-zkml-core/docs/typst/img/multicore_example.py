#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Danijel Radakovic
#
# SPDX-License-Identifier: MIT
"""The worked example of docs/typst/multicore.typ: a two-layer network with real numbers, on one core, with a batch split, with a column
split and with both. Writes example_single.png, example_batch.png, example_column.png, example_both.png next to this file.

usage: python3 multicore_example.py

Two inputs (rows A and B) of three features, a first layer of two neurons with ReLU, a second layer of two neurons. A grid of R x C
cores: the grid row is one input (a row of x), the grid column one neuron (a column of the weights).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

X = [[1, 2, 3], [0, -1, 2]]
W1 = [[1, 0], [2, -1], [0, 3]]
W2 = [[1, 2], [-1, 1]]
M, K, N = 2, 3, 2

CORE = ["#8fb8de", "#9fd18f", "#f2b880", "#b9a3d9"]
SHARED = "#d5d9df"
BLUE = "#1f5fbf"
FIG_W = 7.3
U = 0.23      # inches per matrix cell
G = 0.27      # gap between two matrices (holds the operator)
HEAD = 0.30   # panel header
TITLE = 0.20  # matrix title
LINE = TITLE + 3 * U + 0.12
BAND = 0.62   # between the two layers of a panel: the exchange arrows
PAD = 0.12
RELU = 0.42  # width of the ReLU arrow


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]


Y1 = matmul(X, W1)
A1 = [[max(v, 0) for v in row] for row in Y1]
Y2 = matmul(A1, W2)


def num(v):
    return str(v).replace("-", "−")


class Example:
    def __init__(self, R, C):
        self.R, self.C = R, C
        self.vertical = C > 1  # the two layers of a core under each other, the exchange between them
        self.l1_w = 0.2 + (K + 3 * N) * U + 2 * G + RELU
        self.l2_w = 0.2 + 3 * N * U + 2 * G
        if self.vertical:
            self.pw = (FIG_W - 0.3) / C
            self.ph = HEAD + LINE + BAND + LINE + PAD
        else:
            self.pw = FIG_W
            self.ph = HEAD + LINE + PAD
        self.gut_x = 0.3
        self.gut_y = 0.12 if R > 1 else 0.0
        self.H = R * self.ph + (R - 1) * self.gut_y + 0.55
        self.fig = plt.figure(figsize=(FIG_W, self.H), dpi=200)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, FIG_W)
        self.ax.set_ylim(self.H, 0)
        self.ax.axis("off")

    # ---- what a core holds ----
    def rows(self, r):
        return [r] if self.R > 1 else list(range(M))

    def cols(self, c):
        return [c] if self.C > 1 else list(range(N))

    def colour(self, r, c):
        return CORE[r * self.C + c]

    def origin(self, i, j):  # colour of the core that computed element (i, j) of a layer's output
        return self.colour(i if self.R > 1 else 0, j if self.C > 1 else 0)

    def name(self, r, c):
        if self.R * self.C == 1:
            return "one core: both inputs, both neurons"
        what = []
        if self.R > 1:
            what.append(f"input {'AB'[r]}")
        if self.C > 1:
            what.append(f"neuron {c}")
        core = f"core ({'AB'[r]}, {c})" if self.R > 1 and self.C > 1 else f"core {r * self.C + c}"
        return f"{core}: " + ", ".join(what)

    # ---- drawing ----
    def text(self, x, y, s, size=7.5, **kw):
        self.ax.text(x, y, s, fontsize=size, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), **kw)

    def matrix(self, x, y, title, values, fill, row_labels=False):
        """values[i][j] is a number or None (not on this core); fill(i, j) -> colour. -> x after the matrix."""
        nr, nc = len(values), len(values[0])
        top = y + TITLE + (3 - nr) * U / 2
        self.text(x + nc * U / 2, y + TITLE / 2, title, 7.5, weight="bold")
        for i in range(nr):
            if row_labels:
                self.text(x - 0.07, top + (i + 0.5) * U, "AB"[i], 6.5, color="#555555")
            for j in range(nc):
                v = values[i][j]
                self.ax.add_patch(Rectangle((x + j * U, top + i * U), U, U, facecolor=fill(i, j) if v is not None else "white",
                                            edgecolor="#333333" if v is not None else "#bbbbbb", linewidth=0.6,
                                            linestyle="-" if v is not None else (0, (2, 2)), zorder=2 if v is not None else 1))
                if v is not None:
                    self.text(x + (j + 0.5) * U, top + (i + 0.5) * U, num(v), 8, zorder=3)
        return x + nc * U

    def op(self, x, y, s, w=G):
        self.text(x + w / 2, y + TITLE + 1.5 * U, s, 13 if s == "·" else 10)
        return x + w

    def relu(self, x, y):
        w = RELU
        yy = y + TITLE + 1.5 * U
        self.ax.add_patch(FancyArrowPatch((x + 0.05, yy), (x + w - 0.05, yy), arrowstyle="-|>", mutation_scale=7, linewidth=0.8, color="black"))
        self.text(x + w / 2, yy - 0.1, "ReLU", 6.5)
        return x + w

    def pick(self, full, rows, cols):
        return [[full[i][j] if i in rows and j in cols else None for j in range(len(full[0]))] for i in range(len(full))]

    def layer1(self, x, y, r, c):
        rows, cols, own = self.rows(r), self.cols(c), self.colour(r, c)
        x = self.matrix(x + 0.2, y, "x", self.pick(X, rows, range(K)), lambda i, j: SHARED if self.C > 1 else own, True)
        x = self.op(x, y, "·")
        x = self.matrix(x, y, "W1", self.pick(W1, range(K), cols), lambda i, j: SHARED if self.R > 1 else own)
        x = self.op(x, y, "=")
        x = self.matrix(x, y, "y1", self.pick(Y1, rows, cols), lambda i, j: own)
        x = self.relu(x, y)
        self.matrix(x, y, "a1", self.pick(A1, rows, cols), lambda i, j: own)

    def layer2(self, x, y, r, c):
        rows, cols, own = self.rows(r), self.cols(c), self.colour(r, c)
        x = self.matrix(x + 0.2, y, "a1", self.pick(A1, rows, range(N)), self.origin, True)
        x = self.op(x, y, "·")
        x = self.matrix(x, y, "W2", self.pick(W2, range(N), cols), lambda i, j: SHARED if self.R > 1 else own)
        x = self.op(x, y, "=")
        self.matrix(x, y, "y2", self.pick(Y2, rows, cols), lambda i, j: own)

    def panel(self, r, c):
        x0 = c * (self.pw + self.gut_x)
        y0 = r * (self.ph + self.gut_y)
        self.ax.add_patch(FancyBboxPatch((x0 + 0.03, y0 + 0.03), self.pw - 0.06, self.ph - 0.06, boxstyle="round,pad=0,rounding_size=0.06",
                                         facecolor="#fafafa", edgecolor=self.colour(r, c), linewidth=1.6, zorder=0))
        self.text(x0 + 0.14, y0 + HEAD / 2 + 0.03, self.name(r, c), 8, ha="left", weight="bold")
        if self.vertical:
            off = (self.pw - self.l1_w) / 2
            self.text(x0 + self.pw - 0.14, y0 + HEAD / 2 + 0.03, "layer 1", 7, ha="right", color="#555555")
            self.layer1(x0 + off, y0 + HEAD, r, c)
            self.text(x0 + self.pw - 0.14, y0 + HEAD + LINE + BAND - 0.07, "layer 2", 7, ha="right", color="#555555")
            self.layer2(x0 + off, y0 + HEAD + LINE + BAND, r, c)
        else:
            off = (self.pw - self.l1_w - 0.55 - self.l2_w) / 2
            self.layer1(x0 + off, y0 + HEAD, r, c)
            xm = x0 + off + self.l1_w + 0.05
            self.ax.add_patch(FancyArrowPatch((xm, y0 + HEAD + TITLE + 1.5 * U), (xm + 0.45, y0 + HEAD + TITLE + 1.5 * U), arrowstyle="-|>",
                                              mutation_scale=7, linewidth=0.8, color="#555555"))
            self.text(xm + 0.22, y0 + HEAD + TITLE + 1.5 * U - 0.2, "stays on", 6, color="#555555")
            self.text(xm + 0.22, y0 + HEAD + TITLE + 1.5 * U - 0.1, "the core", 6, color="#555555")
            self.layer2(x0 + off + self.l1_w + 0.55, y0 + HEAD, r, c)

    def arrow(self, p, q, colour, style="-|>", ls="-"):
        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, linewidth=1.4, color=colour, linestyle=ls, zorder=5))

    def exchange(self, r):
        """The two cores of grid row r send each other the a1 values they computed."""
        y0 = r * (self.ph + self.gut_y) + HEAD + LINE
        xa, xb = self.pw * 0.55, self.pw + self.gut_x + self.pw * 0.45
        for c, (ya, p, q) in enumerate(((y0 + 0.17, xa, xb), (y0 + 0.40, xb, xa))):
            vals = [A1[i][c] for i in self.rows(r)]
            what = num(vals[0]) if len(vals) == 1 else "(" + ", ".join(num(v) for v in vals) + ")"
            self.arrow((p, ya), (q, ya), BLUE)
            self.ax.text((xa + xb) / 2, ya - 0.035, f"{self.name(r, c).split(':')[0]} sends its a1 = {what}", fontsize=7, ha="center", va="bottom", color=BLUE, weight="bold",
                         zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9))
    def legend(self):
        y = self.H - 0.33
        items = [(SHARED, "same data on several cores")]
        if self.R * self.C > 1:
            items.append((None, "not on this core"))
        x = 0.1
        for fill, label in items:
            self.ax.add_patch(Rectangle((x, y - 0.07), 0.14, 0.14, facecolor=fill or "white", edgecolor="#333333" if fill else "#bbbbbb",
                                        linewidth=0.6, linestyle="-" if fill else (0, (2, 2))))
            self.text(x + 0.2, y, label, 7, ha="left")
            x += 0.3 + 0.062 * len(label)
        self.text(x, y, "coloured: held or computed by the core of that colour", 7, ha="left")
        if self.C > 1:
            self.arrow((0.1, y + 0.2), (0.45, y + 0.2), BLUE)
            self.text(0.52, y + 0.2, "exchange: output values sent to another core, after every layer but the last", 7, ha="left", color=BLUE)
    def build(self, path):
        for r in range(self.R):
            for c in range(self.C):
                self.panel(r, c)
            if self.C > 1:
                self.exchange(r)
        self.legend()
        self.fig.savefig(path, dpi=200, facecolor="white")
        plt.close(self.fig)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    for name, (R, C) in {"single": (1, 1), "batch": (2, 1), "column": (1, 2), "both": (2, 2)}.items():
        Example(R, C).build(os.path.join(here, f"example_{name}.png"))
    print("y1", Y1, "a1", A1, "y2", Y2)
