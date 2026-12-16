#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Danijel Radakovic
#
# SPDX-License-Identifier: MIT
"""The step diagrams of docs/typst/multicore.typ: how the tensors of one layer are held and processed on the cores, for one core, the
column split, the batch split and both. Writes multicore_single.png, multicore_column.png, multicore_batch.png, multicore_both.png next
to this file.

usage: python3 multicore_diagrams.py

The picture uses a small layer so that every tile can be drawn: batch 128, 128 inputs, 128 outputs, so every tensor is 4 x 4 tiles. All
layers have the same shape. A grid of R x C cores: the grid row is a slice of the batch (tile rows), the grid column a slice of the
output columns (tile columns).
"""
import os
import textwrap

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["hatch.linewidth"] = 0.35
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

T = 4  # tiles per side of every tensor
CORE = ["#8fb8de", "#9fd18f", "#f2b880", "#b9a3d9"]
SHARED = "#c9ced6"
HATCH = {"float": "////", "int8": None, "int32": "...."}
TEXT_W = 1.75  # inches of the step column
FIG_W = 7.3


class Diagram:
    def __init__(self, R, C, title):
        self.R, self.C, self.P = R, C, R * C
        self.mt, self.nt = T // R, T // C
        self.u = 0.13 if self.P == 1 else 0.085  # inches per tile
        self.cell_w = (FIG_W - TEXT_W) / self.P
        self.row_h = T * self.u + (0.72 if self.P > 1 else 0.62)
        self.title = title
        self.rows = []

    # ---- which tiles a core holds ----
    def rows_of(self, core):
        r = core // self.C
        return range(r * self.mt, (r + 1) * self.mt)

    def cols_of(self, core):
        c = core % self.C
        return range(c * self.nt, (c + 1) * self.nt)

    def origin(self, i, j):  # the core that produced tile (i, j) of a layer's output
        return (i // self.mt) * self.C + j // self.nt

    def name(self, core):
        return "the core" if self.P == 1 else f"core {core}" if min(self.R, self.C) == 1 else f"core ({core // self.C}, {core % self.C})"

    # ---- drawing ----
    def grid(self, x, y, fill, kind):
        u = self.u
        for i in range(T):
            for j in range(T):
                f = fill(i, j)
                self.ax.add_patch(
                    Rectangle((x + j * u, y + i * u), u, u, facecolor=f or "white", edgecolor="#6b6b6b" if f else "#c4c4c4",
                              linewidth=0.35, hatch=HATCH[kind] if f else None, zorder=2 if f else 1))
        self.ax.add_patch(Rectangle((x, y), T * u, T * u, facecolor="none", edgecolor="#333333", linewidth=0.7, zorder=3))

    def sequence(self, x0, y0, items):
        """Grids and operators side by side, centred in the cell that starts at x0."""
        u, gap = self.u, 0.03 if self.P > 1 else 0.12
        op_w = 0.09 if self.P > 1 else 0.2
        width = sum(T * u if it[0] == "g" else op_w for it in items) + gap * (len(items) - 1)
        x = x0 + (self.cell_w - width) / 2
        fs = 5.6 if self.P > 1 else 7.5
        for it in items:
            if it[0] == "g":
                _, fill, kind, label = it
                self.grid(x, y0, fill, kind)
                self.ax.text(x + T * u / 2, y0 + T * u + 0.035, label, ha="center", va="top", fontsize=fs)
                x += T * u + gap
            else:
                self.ax.text(x + op_w / 2, y0 + T * u / 2, it[1], ha="center", va="center", fontsize=fs + 2)
                x += op_w + gap

    def bracket(self, y, cores, label, color="#b03030"):
        xs = [TEXT_W + (c + 0.5) * self.cell_w for c in cores]
        self.ax.plot([xs[0], xs[-1]], [y, y], color=color, linewidth=0.9, zorder=4)
        for x in xs:
            self.ax.plot([x, x], [y - 0.06, y], color=color, linewidth=0.9, zorder=4)
            self.ax.plot([x], [y - 0.06], marker="^", markersize=2.6, color=color, zorder=4)
        self.ax.text((xs[0] + xs[-1]) / 2, y + 0.03, label, ha="center", va="top", fontsize=5.8 if self.P > 1 else 7, color=color)

    def note(self, y, text):
        self.ax.text(TEXT_W + (FIG_W - TEXT_W) / 2, y + 0.03, text, ha="center", va="top", fontsize=5.8 if self.P > 1 else 7,
                     color="#555555", style="italic")

    def step(self, number, title, text, cell, under=None):
        self.rows.append((number, title, text, cell, under))

    def render(self, path):
        legend_h, head_h = 0.8 if self.P > 1 else 0.62, 0.3
        H = legend_h + head_h + len(self.rows) * self.row_h + 0.05
        fig = plt.figure(figsize=(FIG_W, H), dpi=220)
        self.ax = ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, FIG_W)
        ax.set_ylim(H, 0)
        ax.axis("off")

        # title and legend
        ax.text(0.02, 0.05, self.title, fontsize=9.5, fontweight="bold", va="top")
        x, y, u = 0.02, 0.33, 0.11
        for kind, label in (("float", "float (bf16 / fp32)"), ("int8", "int8"), ("int32", "int32 accumulator")):
            ax.add_patch(Rectangle((x, y), u, u, facecolor=SHARED, edgecolor="#6b6b6b", linewidth=0.4, hatch=HATCH[kind]))
            ax.text(x + u + 0.04, y + u / 2, label, fontsize=6.3, va="center")
            x += 0.33 + 0.058 * len(label)
        if self.P > 1:
            ax.add_patch(Rectangle((x, y), u, u, facecolor="white", edgecolor="#c4c4c4", linewidth=0.4))
            ax.text(x + u + 0.04, y + u / 2, "not on this core", fontsize=6.3, va="center")
            x, y = 0.02, y + 0.18
            ax.add_patch(Rectangle((x, y), u, u, facecolor=SHARED, edgecolor="#6b6b6b", linewidth=0.4))
            ax.text(x + u + 0.04, y + u / 2, "the same data on several cores", fontsize=6.3, va="center")
            x += 1.75
            for c in range(self.P):
                ax.add_patch(Rectangle((x + c * u, y), u, u, facecolor=CORE[c], edgecolor="#6b6b6b", linewidth=0.4))
            ax.text(x + self.P * u + 0.04, y + u / 2, "held or produced by one core", fontsize=6.3, va="center")

        # the cores
        top = legend_h
        for c in range(self.P):
            x0 = TEXT_W + c * self.cell_w
            ax.add_patch(FancyBboxPatch((x0 + 0.03, top + 0.02), self.cell_w - 0.06, head_h - 0.07, boxstyle="round,pad=0,rounding_size=0.04",
                                        facecolor=CORE[c] if self.P > 1 else "#e8e8e8", edgecolor="#555555", linewidth=0.5))
            label = self.name(c) if self.P > 1 else "one Tensix core"
            ax.text(x0 + self.cell_w / 2, top + head_h / 2 - 0.015, label, ha="center", va="center", fontsize=7 if self.P > 1 else 8,
                    fontweight="bold")
        y = top + head_h
        for k, (number, title, text, cell, under) in enumerate(self.rows):
            if k % 2 == 0:
                ax.add_patch(Rectangle((0, y), FIG_W, self.row_h, facecolor="#f6f6f6", edgecolor="none", zorder=0))
            ax.plot([0, FIG_W], [y, y], color="#bbbbbb", linewidth=0.5, zorder=1)
            ax.text(0.04, y + 0.08, f"{number}  {title}", fontsize=8, fontweight="bold", va="top")
            ax.text(0.04, y + 0.27, "\n".join(textwrap.wrap(text, 33)), fontsize=6.6, va="top", linespacing=1.25)
            cy = y + 0.1
            if cell == "dram":
                self.dram(cy)
            else:
                for c in range(self.P):
                    self.sequence(TEXT_W + c * self.cell_w, cy, cell(c))
            if under:
                under(cy + T * self.u + 0.28)
            y += self.row_h
        for c in range(1, self.P):
            x0 = TEXT_W + c * self.cell_w
            ax.plot([x0, x0], [top + head_h, y], color="#dddddd", linewidth=0.5, zorder=1)
        ax.plot([TEXT_W, TEXT_W], [top, y], color="#bbbbbb", linewidth=0.5, zorder=1)
        fig.savefig(path, dpi=220, facecolor="white")
        plt.close(fig)

    def dram(self, y):
        """The accumulator of the layer and the output of the last layer in DRAM: every tile written by the core that produced it."""
        u = self.u
        fs = 5.6 if self.P > 1 else 7.5
        items = (("acc of the layer, in DRAM", "int32"), ("output of the last layer, in DRAM", "int8"))
        width = 2 * T * u + 1.6
        x = TEXT_W + (FIG_W - TEXT_W - width) / 2
        for label, kind in items:
            self.grid(x, y, lambda i, j: CORE[self.origin(i, j)] if self.P > 1 else SHARED, kind)
            self.ax.text(x + T * u / 2, y + T * u + 0.035, label, ha="center", va="top", fontsize=fs)
            x += T * u + 1.6


def build(R, C, title, path):
    d = Diagram(R, C, title)
    P, mt, nt = d.P, d.mt, d.nt
    col_split, batch_split = C > 1, R > 1
    one = P == 1

    def held_rows(core, color):  # a tensor [batch, features]: the core's rows, all columns
        return lambda i, j: color(i, j) if i in d.rows_of(core) else None

    def held_cols(core, color):  # the weights [in, out]: all rows, the core's columns
        return lambda i, j: color(i, j) if j in d.cols_of(core) else None

    def held_block(core, color):  # the accumulator / the requantized bytes: the core's rows and columns
        return lambda i, j: color(i, j) if i in d.rows_of(core) and j in d.cols_of(core) else None

    # x: split only by rows; the cores of a grid row hold the same rows
    x_color = lambda core: (lambda i, j: SHARED if (col_split or one) else CORE[core])
    # the weights: split only by columns; the cores of a grid column hold the same columns
    w_color = lambda core: (lambda i, j: SHARED if (batch_split or one) else CORE[core])
    own = lambda core: (lambda i, j: SHARED if one else CORE[core])
    by_origin = lambda i, j: SHARED if one else CORE[d.origin(i, j)]
    row_groups = [list(range(r * C, (r + 1) * C)) for r in range(R)]
    everyone = [list(range(P))]

    # 1. the input
    if one:
        text = "The reader brings x from DRAM. Pass 1 finds the absolute maximum and the scaler, pass 2 turns x into int8 bytes: the input of layer 0."
        under = None
    elif batch_split:
        text = (f"Each core reads its {mt * 32} rows of x. A core sees only a slice, so the scaler is local: the cores agree on the "
                "minimum, then quantize.")
        under = lambda y: d.bracket(y, everyone[0], "agreement: scaler of x = the minimum of the local scalers")
    else:
        text = "Every core reads all of x and quantizes it itself. Each sees the whole tensor, so all get the same scaler: no agreement."
        under = lambda y: d.note(y, "the same work on every core (once per network)")
    d.step(1, "Input (once)", text,
           lambda c: [("g", held_rows(c, x_color(c)), "float", "x"), ("op", "→"), ("g", held_rows(c, x_color(c)), "int8", "act")], under)

    # 2. the weights
    if one:
        text = "The reader brings the weights of the layer. Pass 1: scaler. Pass 2: int8 bytes. Then the float weights are dropped and the reader brings the next layer's."
        under = None
    elif col_split:
        text = (f"Each core reads only its {nt} tile column{'s' * (nt > 1)} of W. The scaler of a slice is local, so the cores of a row "
                "agree on the minimum, then quantize their slice.")
        under = lambda y: [d.bracket(y, g, "agreement: scaler of W = minimum") for g in row_groups]
    else:
        text = "Every core reads all of W and quantizes all of it: the same work on every core. Each sees the whole tensor: no agreement."
        under = lambda y: d.note(y, "not divided: every core repeats the whole weight quantization")
    d.step(2, "Weights of the layer", text,
           lambda c: [("g", held_cols(c, w_color(c)), "float", "W"), ("op", "→"), ("g", held_cols(c, w_color(c)), "int8", "q_w")], under)

    # 3. matmul
    if one:
        text = "act x q_w on the FPU, exact, into the int32 accumulator. The absolute maximum of the accumulator is collected on the way."
    else:
        text = (f"Each core multiplies the rows it holds by the columns it holds: {mt} x {nt} tile{'s' * (mt * nt > 1)} of the "
                "accumulator. Here act is the previous layer's output, coloured by the core that produced each tile.")
    d.step(3, "Matmul", text,
           lambda c: [("g", held_rows(c, by_origin), "int8", "act"), ("op", "×"), ("g", held_cols(c, w_color(c)), "int8", "q_w"), ("op", "="),
                      ("g", held_block(c, own(c)), "int32", "acc")])

    # 4. requantize
    if one:
        text = "The absolute maximum gives the second scaler. One sweep turns the accumulator (after the ReLU) into int8 bytes."
        under = None
    else:
        text = "Each core has the absolute maximum of its part only. All cores agree on the minimum scaler, then each requantizes its part."
        under = lambda y: d.bracket(y, everyone[0], "agreement: scaler of the requantization = minimum over all cores")
    d.step(4, "Requantize", text,
           lambda c: [("g", held_block(c, own(c)), "int32", "acc"), ("op", "→"), ("g", held_block(c, own(c)), "int8", "bytes")], under)

    # 5. the next input
    if one:
        text = "The bytes are written straight into the other activation buffer: they are the input of the next layer. Nothing leaves L1."
        under = None
    elif col_split:
        text = ("The next layer needs all columns on every core. Each core writes its bytes into the next activation buffer of every "
                "core of its row, over the NoC.")
        under = lambda y: [d.bracket(y, g, "exchange: every core writes its slice to every core of the row", "#2f6fb0") for g in row_groups]
    else:
        text = "The bytes are exactly the rows this core needs for the next layer. Nothing is sent to other cores."
        under = lambda y: d.note(y, "no exchange")
    d.step(5, "Input of the next layer", text,
           lambda c: [("g", held_block(c, own(c)), "int8", "bytes"), ("op", "→"), ("g", held_rows(c, by_origin), "int8", "next act")], under)

    # 6. DRAM
    if one:
        text = "The writer stores the accumulator and the scalers of the layer in DRAM, and the bytes of the last layer. Then the next layer starts at step 2."
    else:
        text = "Each core writes its own tiles of the accumulator (and of the last layer's output) to DRAM. The pages do not overlap. Then the next layer starts at step 2."
    d.step(6, "Write to DRAM", text, "dram")
    d.render(path)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    build(1, 1, "One core: one layer, step by step", os.path.join(here, "multicore_single.png"))
    build(1, 4, "Column split on 4 cores: each core holds one tile column of the weights", os.path.join(here, "multicore_column.png"))
    build(4, 1, "Batch split on 4 cores: each core holds one tile row of the batch", os.path.join(here, "multicore_batch.png"))
    build(2, 2, "Both splits on 2 x 2 cores: core (r, c) holds batch slice r and column slice c", os.path.join(here, "multicore_both.png"))
    print("written to", here)
