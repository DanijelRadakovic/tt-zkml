#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Danijel Radakovic
#
# SPDX-License-Identifier: MIT
"""The worked example of docs/typst/multicore.typ with the quantization: the two-layer network of multicore_example.py in 8-bit integers,
on one core, with a batch split, with a column split and with both. Writes quant_single.png, quant_batch.png, quant_column.png and
quant_both.png next to this file.

usage: python3 multicore_quant.py

The rules are the ones of the operation (src/bin/pot_reference.hpp): a tensor is multiplied by 2^k with the largest k that keeps its
largest absolute value at or below 127; the matmul is exact in integers; ReLU runs on the accumulator; the accumulator is requantized
with the same rule. On several cores every core finds the k of the part it holds and all cores of a group use the smallest one.
"""
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

X = [[1, 2, 3], [0, -1, 2]]
W = [[[1, 0], [2, -1], [0, 3]], [[1, 2], [-1, 1]]]
RELU = [True, False]
M, N = 2, 2

CORE = ["#8fb8de", "#9fd18f", "#f2b880", "#b9a3d9"]
SHARED = "#d5d9df"
FLOAT, INT8, INT32 = "#fff1b8", "#8fb8de", "#f6c7a3"
BLUE, RED = "#1f5fbf", "#c0392b"
FIG_W = 9.4
CH = 0.23               # cell height
CW, CW_ACC = 0.27, 0.43  # cell width: a float or an int8, an int32
G = 0.25                # gap that holds an operator
AR = 0.66               # gap that holds a labelled arrow
HEAD, TITLE, FOOT = 0.30, 0.19, 0.30
LINE = TITLE + 3 * CH + FOOT
BAND = 0.80


def k_of(values):
    """Largest k with absmax * 2^k <= 127."""
    a = max(abs(v) for v in values)
    return 127 if a == 0 else math.floor(math.log2(127 / a))


def scale(m, k):
    return [[round(v * 2.0**k) for v in row] for row in m]


def matmul(a, b):
    return [[sum(a[i][t] * b[t][j] for t in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]


def flat(m):
    return [v for row in m for v in row]


def p2(k):
    return f"$2^{{{k}}}$"


# The network in integers, with the scalers of the whole tensors.
KX = k_of(flat(X))
QX = scale(X, KX)
KW, QW, ACC, ACT, KQ, OUT = [], [], [], [], [], []
inp = QX
for l in range(2):
    KW.append(k_of(flat(W[l])))
    QW.append(scale(W[l], KW[l]))
    ACC.append(matmul(inp, QW[l]))
    ACT.append([[max(v, 0) if RELU[l] else v for v in row] for row in ACC[l]])
    KQ.append(k_of(flat(ACT[l])))
    OUT.append(scale(ACT[l], KQ[l]))
    inp = OUT[l]


def num(v):
    return str(v).replace("-", "−")


class Canvas:
    def __init__(self, H):
        self.H = H
        self.fig = plt.figure(figsize=(FIG_W, H), dpi=200)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, FIG_W)
        self.ax.set_ylim(H, 0)
        self.ax.axis("off")

    def text(self, x, y, s, size=7.5, **kw):
        self.ax.text(x, y, s, fontsize=size, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), **kw)

    def matrix(self, x, y, title, values, fill, cw=CW, rows=False, note=()):
        """values[i][j] is a number or None (not on this core); fill(i, j) -> colour. -> x after the matrix."""
        nr, nc = len(values), len(values[0])
        top = y + TITLE + (3 - nr) * CH / 2
        self.text(x + nc * cw / 2, y + TITLE / 2, title, 7.5, weight="bold")
        for i in range(nr):
            if rows:
                self.text(x - 0.07, top + (i + 0.5) * CH, "AB"[i], 6.5, color="#555555")
            for j in range(nc):
                v = values[i][j]
                self.ax.add_patch(Rectangle((x + j * cw, top + i * CH), cw, CH, facecolor=fill(i, j) if v is not None else "white",
                                            edgecolor="#333333" if v is not None else "#bbbbbb", linewidth=0.6,
                                            linestyle="-" if v is not None else (0, (2, 2)), zorder=2 if v is not None else 1))
                if v is not None:
                    self.text(x + (j + 0.5) * cw, top + (i + 0.5) * CH, num(v), 7.5, zorder=3)
        for n, line in enumerate(note):
            self.text(x + nc * cw / 2, y + TITLE + 3 * CH + 0.09 + n * 0.12, line, 6.2, color="#444444")
        return x + nc * cw

    def op(self, x, y, s):
        self.text(x + G / 2, y + TITLE + 1.5 * CH, s, 13 if s == "·" else 10)
        return x + G

    def arrow_op(self, x, y, label, w=AR):
        yy = y + TITLE + 1.5 * CH
        self.ax.add_patch(FancyArrowPatch((x + 0.05, yy), (x + w - 0.05, yy), arrowstyle="-|>", mutation_scale=7, linewidth=0.8, color="black"))
        for n, line in enumerate(reversed(label.split("\n"))):
            self.text(x + w / 2, yy - 0.09 - n * 0.12, line, 6.5)
        return x + w

    def arrow(self, p, q, colour, style="-|>", ls="-"):
        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, linewidth=1.4, color=colour, linestyle=ls, zorder=5))

    def label(self, x, y, s, colour, bold=True):
        self.ax.text(x, y, s, fontsize=7, ha="center", va="bottom", color=colour, weight="bold" if bold else "normal", zorder=6,
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9))

    def swatches(self, y, items, x=0.1):
        for fill, label in items:
            self.ax.add_patch(Rectangle((x, y - 0.07), 0.14, 0.14, facecolor=fill or "white", edgecolor="#333333" if fill else "#bbbbbb",
                                        linewidth=0.6, linestyle="-" if fill else (0, (2, 2))))
            self.text(x + 0.2, y, label, 7, ha="left")
            x += 0.32 + 0.062 * len(label)
        return x

    def save(self, path):
        self.fig.savefig(path, dpi=200, facecolor="white")
        plt.close(self.fig)


def single(path):
    """One core: every step with its numbers, floats and integers."""
    c = Canvas(4 * LINE + 0.55 + 3 * 0.12)
    c.ax.add_patch(FancyBboxPatch((0.03, 0.03), FIG_W - 0.06, 4 * LINE + 0.36 + 0.14, boxstyle="round,pad=0,rounding_size=0.06",
                                  facecolor="#fafafa", edgecolor=CORE[0], linewidth=1.6, zorder=0))
    f, i8, i32 = (lambda i, j: FLOAT), (lambda i, j: INT8), (lambda i, j: INT32)
    x0 = 2.55
    ax_, aw = max(abs(v) for v in flat(X)), [max(abs(v) for v in flat(w)) for w in W]
    aq = [max(abs(v) for v in flat(a)) for a in ACT]

    def step(line, a, b):
        y = 0.1 + line * (LINE + 0.12)
        c.text(0.15, y + TITLE + 1.5 * CH - 0.08, a, 7.5, ha="left", weight="bold")
        c.text(0.15, y + TITLE + 1.5 * CH + 0.08, b, 6.8, ha="left", color="#444444")
        return y

    y = step(0, "Layer 1, quantize", "x and W1 to 8-bit integers")
    x = c.matrix(x0, y, "x", X, f, rows=True, note=(f"largest |value| = {ax_}",))
    x = c.arrow_op(x, y, f"× {p2(KX)}")
    x = c.matrix(x, y, "q_x", QX, i8, note=(f"{ax_} · {2**KX} = {ax_ * 2**KX} ≤ 127",))
    x = c.matrix(x + 0.7, y, "W1", W[0], f, note=(f"largest |value| = {aw[0]}",))
    x = c.arrow_op(x, y, f"× {p2(KW[0])}")
    c.matrix(x, y, "q_W1", QW[0], i8, note=(f"{aw[0]} · {2**KW[0]} = {aw[0] * 2**KW[0]} ≤ 127",))

    y = step(1, "Layer 1, matmul,", "ReLU and requantize")
    x = c.matrix(x0, y, "q_x", QX, i8, rows=True)
    x = c.op(x, y, "·")
    x = c.matrix(x, y, "q_W1", QW[0], i8)
    x = c.op(x, y, "=")
    x = c.matrix(x, y, "acc1", ACC[0], i32, CW_ACC, note=("exact, int32",))
    x = c.arrow_op(x, y, "ReLU")
    x = c.matrix(x, y, "acc1 after ReLU", ACT[0], i32, CW_ACC, note=(f"largest |value| = {aq[0]}",))
    x = c.arrow_op(x, y, f"× {p2(KQ[0])}")
    c.matrix(x, y, "out1", OUT[0], i8, CW + 0.04, note=(f"{aq[0]} / {2**-KQ[0]} = {aq[0] // 2**-KQ[0]} ≤ 127",))

    y = step(2, "Layer 2, quantize", "only W2: its input is out1")
    x = c.matrix(x0, y, "W2", W[1], f, note=(f"largest |value| = {aw[1]}",))
    x = c.arrow_op(x, y, f"× {p2(KW[1])}")
    c.matrix(x, y, "q_W2", QW[1], i8, note=(f"{aw[1]} · {2**KW[1]} = {aw[1] * 2**KW[1]} ≤ 127",))

    y = step(3, "Layer 2, matmul", "and requantize (no ReLU)")
    x = c.matrix(x0, y, "out1", OUT[0], i8, CW + 0.04, rows=True)
    x = c.op(x, y, "·")
    x = c.matrix(x, y, "q_W2", QW[1], i8)
    x = c.op(x, y, "=")
    x = c.matrix(x, y, "acc2", ACC[1], i32, CW_ACC, note=(f"largest |value| = {aq[1]}",))
    x = c.arrow_op(x, y, f"× {p2(KQ[1])}")
    c.matrix(x, y, "out2", OUT[1], i8, CW + 0.04, note=(f"{aq[1]} / {2**-KQ[1]} = {aq[1] // 2**-KQ[1]} ≤ 127",))

    c.swatches(c.H - 0.2, [(FLOAT, "float"), (INT8, "8-bit integer, at most 127 in size"), (INT32, "32-bit integer accumulator")])
    c.save(path)


class Split:
    def __init__(self, R, C):
        self.R, self.C = R, C
        self.vertical = C > 1
        self.l1_w = 0.2 + 3 * CW + G + 2 * CW + G + 2 * CW_ACC + AR + 2 * (CW + 0.04)
        self.l2_w = 0.2 + 2 * (CW + 0.04) + G + 2 * CW + G + 2 * CW_ACC + AR + 2 * (CW + 0.04)
        self.gut_x = 0.3
        self.gut_y = (0.5 if R > 1 else 0.0)
        self.pw = (FIG_W - 0.3) / C if self.vertical else FIG_W
        self.ph = HEAD + (LINE + BAND + LINE if self.vertical else LINE) + 0.08
        self.c = Canvas(R * self.ph + (R - 1) * self.gut_y + 0.55)

    def rows(self, r):
        return [r] if self.R > 1 else list(range(M))

    def cols(self, c):
        return [c] if self.C > 1 else list(range(N))

    def colour(self, r, c):
        return CORE[r * self.C + c]

    def origin(self, i, j):
        return self.colour(i if self.R > 1 else 0, j if self.C > 1 else 0)

    def name(self, r, c):
        what = ([f"input {'AB'[r]}"] if self.R > 1 else []) + ([f"neuron {c}"] if self.C > 1 else [])
        core = f"core ({'AB'[r]}, {c})" if self.R > 1 and self.C > 1 else f"core {r * self.C + c}"
        return core, ", ".join(what)

    @staticmethod
    def pick(full, rows, cols):
        return [[full[i][j] if i in rows and j in cols else None for j in range(len(full[0]))] for i in range(len(full))]

    def note(self, local, agreed, group):
        """What the core finds from its own part and what the group agrees on."""
        if group == 1:
            return (f"scaler {p2(local)}",)
        return ("own part: all 0" if local == 127 else f"own part: {p2(local)}", f"agreed: {p2(agreed)}")

    def layer(self, l, x, y, r, c):
        rows, cols, own = self.rows(r), self.cols(c), self.colour(r, c)
        cv = self.c
        x += 0.2
        if l == 0:
            part = [X[i][j] for i in rows for j in range(3)]
            x = cv.matrix(x, y, "q_x", self.pick(QX, rows, range(3)), lambda i, j: SHARED if self.C > 1 else own, rows=True,
                          note=self.note(k_of(part), KX, self.R))
        else:
            x = cv.matrix(x, y, "out1", self.pick(OUT[0], rows, range(N)), self.origin, CW + 0.04, rows=True)
        x = cv.op(x, y, "·")
        wpart = [W[l][i][j] for i in range(len(W[l])) for j in cols]
        x = cv.matrix(x, y, f"q_W{l + 1}", self.pick(QW[l], range(len(W[l])), cols), lambda i, j: SHARED if self.R > 1 else own,
                      note=self.note(k_of(wpart), KW[l], self.C))
        x = cv.op(x, y, "=")
        x = cv.matrix(x, y, f"acc{l + 1}", self.pick(ACC[l], rows, cols), lambda i, j: own, CW_ACC)
        x = cv.arrow_op(x, y, ("ReLU,\n" if RELU[l] else "") + f"× {p2(KQ[l])}")
        apart = [ACT[l][i][j] for i in rows for j in cols]
        cv.matrix(x, y, f"out{l + 1}", self.pick(OUT[l], rows, cols), lambda i, j: own, CW + 0.04,
                  note=self.note(k_of(apart), KQ[l], self.R * self.C))

    def panel(self, r, c):
        cv = self.c
        x0, y0 = c * (self.pw + self.gut_x), r * (self.ph + self.gut_y)
        cv.ax.add_patch(FancyBboxPatch((x0 + 0.03, y0 + 0.03), self.pw - 0.06, self.ph - 0.06, boxstyle="round,pad=0,rounding_size=0.06",
                                       facecolor="#fafafa", edgecolor=self.colour(r, c), linewidth=1.6, zorder=0))
        core, what = self.name(r, c)
        cv.text(x0 + 0.14, y0 + HEAD / 2 + 0.03, f"{core}: {what}", 8, ha="left", weight="bold")
        if self.vertical:
            off = (self.pw - self.l1_w) / 2
            cv.text(x0 + self.pw - 0.14, y0 + HEAD / 2 + 0.03, "layer 1", 7, ha="right", color="#555555")
            self.layer(0, x0 + off, y0 + HEAD, r, c)
            cv.text(x0 + self.pw - 0.14, y0 + HEAD + LINE + BAND - 0.07, "layer 2", 7, ha="right", color="#555555")
            self.layer(1, x0 + off, y0 + HEAD + LINE + BAND, r, c)
        else:
            off = (self.pw - self.l1_w - 0.5 - self.l2_w) / 2
            self.layer(0, x0 + off, y0 + HEAD, r, c)
            xm = x0 + off + self.l1_w + 0.03
            yy = y0 + HEAD + TITLE + 1.5 * CH
            cv.ax.add_patch(FancyArrowPatch((xm, yy), (xm + 0.44, yy), arrowstyle="-|>", mutation_scale=7, linewidth=0.8, color="#555555"))
            cv.text(xm + 0.22, yy - 0.2, "stays on", 6, color="#555555")
            cv.text(xm + 0.22, yy - 0.1, "the core", 6, color="#555555")
            self.layer(1, x0 + off + self.l1_w + 0.5, y0 + HEAD, r, c)

    def exchange(self, r):
        cv = self.c
        y0 = r * (self.ph + self.gut_y) + HEAD + LINE
        xa, xb = self.pw * 0.55, self.pw + self.gut_x + self.pw * 0.45
        for c, (ya, p, q) in enumerate(((y0 + 0.17, xa, xb), (y0 + 0.40, xb, xa))):
            vals = [OUT[0][i][c] for i in self.rows(r)]
            what = num(vals[0]) if len(vals) == 1 else "(" + ", ".join(num(v) for v in vals) + ")"
            cv.arrow((p, ya), (q, ya), BLUE)
            cv.label((xa + xb) / 2, ya - 0.035, f"{self.name(r, c)[0]} sends its out1 = {what}", BLUE)
        ya = y0 + 0.64
        cv.arrow((xa, ya), (xb, ya), RED, "<|-|>", (0, (3, 2)))
        cv.label((xa + xb) / 2, ya - 0.035, "agree: scaler of each W, scaler of each requantization", RED, False)

    def between_rows(self):
        cv = self.c
        y1, y2 = self.ph - 0.02, self.ph + self.gut_y + 0.02
        for c in range(self.C):
            x = c * (self.pw + self.gut_x) + self.pw / 2
            cv.arrow((x, y1), (x, y2), RED, "<|-|>", (0, (3, 2)))
            if c == 0:
                cv.text(x + 0.1, (y1 + y2) / 2, "agree: scaler of x, scaler of each requantization", 7, ha="left", color=RED)

    def build(self, path):
        cv = self.c
        for r in range(self.R):
            for c in range(self.C):
                self.panel(r, c)
            if self.C > 1:
                self.exchange(r)
        if self.R > 1:
            self.between_rows()
        y = cv.H - 0.36
        x = cv.swatches(y, [(SHARED, "same data on several cores"), (None, "not on this core")])
        cv.text(x, y, "coloured: held or computed by the core of that colour", 7, ha="left")
        x = 0.1
        if self.C > 1:
            cv.arrow((x, y + 0.2), (x + 0.35, y + 0.2), BLUE)
            cv.text(x + 0.42, y + 0.2, "exchange: 8-bit output values sent to another core", 7, ha="left", color=BLUE)
            x = 3.7
        cv.arrow((x, y + 0.2), (x + 0.35, y + 0.2), RED, "<|-|>", (0, (3, 2)))
        cv.text(x + 0.42, y + 0.2, "agreement: every core sends the scaler of its own part, all use the smallest", 7, ha="left", color=RED)
        cv.save(path)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    single(os.path.join(here, "quant_single.png"))
    for name, (R, C) in {"batch": (2, 1), "column": (1, 2), "both": (2, 2)}.items():
        Split(R, C).build(os.path.join(here, f"quant_{name}.png"))
    print("kx", KX, "kw", KW, "kq", KQ)
    print("q_x", QX, "q_w", QW)
    print("acc", ACC, "out", OUT)
