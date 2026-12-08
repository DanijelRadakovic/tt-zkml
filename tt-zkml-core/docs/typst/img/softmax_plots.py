#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Danijel Radakovic
#
# SPDX-License-Identifier: MIT
"""The figures of docs/typst/softmax.typ. Writes softmax_function.png, softmax_examples.png, softmax_overflow.png and
softmax_tables.png next to this file.

usage: python3 softmax_plots.py        (from anywhere; needs matplotlib)

The integer tables are computed with the formula of scripts/gen_activation_tables.py, X_e[d] = round_half_even(4096 * exp(-d * 2^-e)).
"""
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, GREEN, ORANGE, RED, GREY = "#3d85c6", "#6aa84f", "#e69138", "#cc0000", "#666666"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def softmax(x):
    ex = [math.exp(v) for v in x]
    return [v / sum(ex) for v in ex]


def function():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.5))
    xs = [i / 50 for i in range(-200, 151)]
    a.plot(xs, [math.exp(x) for x in xs], color=BLUE)
    for x, c in ((2, RED), (1, ORANGE), (0.1, GREEN)):
        a.plot([x, x], [0, math.exp(x)], color=c, lw=0.8, ls=":")
        a.plot([x], [math.exp(x)], "o", color=c, ms=4)
        a.annotate(f"exp({x:g}) = {math.exp(x):.3f}", (x, math.exp(x)), textcoords="offset points", xytext=(-78, 2), color=c)
    a.set_xlabel("x")
    a.set_title("step 1: exp(x) makes every value positive\nand stretches the differences", fontsize=8)
    a.set_ylim(0, 9)
    ds = [i / 20 for i in range(-160, 161)]
    b.plot(ds, [1 / (1 + math.exp(-d)) for d in ds], color=BLUE)
    b.axhline(0.5, color=GREY, lw=0.5, ls=":")
    b.axvline(0, color=GREY, lw=0.5, ls=":")
    p1 = 1 / (1 + math.exp(-1))
    b.plot([1, 1], [0, p1], color=RED, lw=0.8, ls=":")
    b.plot([-8, 1], [p1, p1], color=RED, lw=0.8, ls=":")
    b.plot([1], [p1], "o", color=RED, ms=5)
    b.annotate("(1, 0), (5, 4), (100, 99):\ndifference 1, p$_1$ = 0.731", (1, p1), textcoords="offset points", xytext=(10, -22), color=RED)
    b.set_ylim(0, 1.05)
    b.set_xlabel("x$_1$ - x$_2$   (the difference of the two inputs)")
    b.set_ylabel("p$_1$")
    b.set_title("two values: the probability of the first\ndepends only on the difference", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "softmax_function.png"), dpi=200)
    plt.close(fig)


def examples():
    cases = [("[2, 1, 0.1]", [2, 1, 0.1]), ("[1, 1, 1, 1]", [1, 1, 1, 1]), ("[5, 0, 0]", [5, 0, 0])]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 3.0))
    for k, (name, x) in enumerate(cases):
        p = softmax(x)
        idx = list(range(len(x)))
        axes[0][k].bar(idx, x, color=GREY, width=0.6)
        axes[0][k].set_title(f"x = {name}", fontsize=8)
        axes[0][k].set_xticks(idx)
        axes[0][k].set_ylim(0, 5.5)
        axes[1][k].bar(idx, p, color=BLUE, width=0.6)
        axes[1][k].set_xticks(idx)
        axes[1][k].set_ylim(0, 1.12)
        for i, v in enumerate(p):
            axes[1][k].text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=7)
    axes[0][0].set_ylabel("input x")
    axes[1][0].set_ylabel("softmax p")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "softmax_examples.png"), dpi=200)
    plt.close(fig)


def overflow():
    fig, a = plt.subplots(figsize=(7.4, 2.4))
    xs = list(range(0, 761))
    a.plot(xs, [x / math.log(10) for x in xs], color=BLUE)  # log10(exp(x))
    for x, label, c in ((88.72, "largest 32-bit float\n3.4e38, at x = 88.7", RED), (709.78, "largest 64-bit float\n1.8e308, at x = 709.8", ORANGE)):
        a.axvline(x, color=c, lw=0.8, ls="--")
        a.text(x + 6, 40 if x < 100 else 120, label, color=c, fontsize=7)
    a.axvspan(88.72, 760, color=RED, alpha=0.06)
    a.set_xlabel("x")
    a.set_ylabel("exp(x), as a power of ten")
    a.set_yticks([0, 38, 100, 200, 308])
    a.set_yticklabels(["1", "1e38", "1e100", "1e200", "1e308"])
    a.set_xlim(0, 760)
    a.set_title("exp(x) leaves the range of a float quickly: beyond the dashed line the result is infinity", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "softmax_overflow.png"), dpi=200)
    plt.close(fig)


def rne(v):
    f = math.floor(v)
    d = v - f
    return f + 1 if d > 0.5 or (d == 0.5 and f % 2 == 1) else f


def tables():
    fig, a = plt.subplots(figsize=(7.4, 2.5))
    for e, c in ((0, RED), (2, ORANGE), (4, GREEN), (6, BLUE), (8, GREY)):
        a.step(range(255), [rne(4096 * math.exp(-d * 2.0**-e)) for d in range(255)], where="mid", color=c, lw=1, label=f"e = {e}")
    a.set_xlabel("d = m - r   (the distance of a value to the largest value of its row)")
    a.set_ylabel("X$_e$[d]")
    a.set_yticks([0, 1024, 2048, 3072, 4096])
    a.set_xlim(0, 254)
    a.legend(frameon=False, ncol=5, loc="upper right")
    a.set_title("the table of exp: integers from 4096 (d = 0) down to 0", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "softmax_tables.png"), dpi=200)
    plt.close(fig)


def int_softmax(r, e):
    t = [rne(4096 * math.exp(-d * 2.0**-e)) for d in range(255)]
    m = max(r)
    E = [t[m - v] for v in r]
    S = sum(E)
    return [min(127, (256 * x + S) // (2 * S)) for x in E]


def int_examples():
    cases = [("r = [31, -78, 9], e = 6", [31, -78, 9], 6), ("r = [5, 5, 5, 5], e = 6", [5, 5, 5, 5], 6), ("r = [127, -127, -127, -127], e = 0", [127, -127, -127, -127], 0)]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 3.0))
    for k, (name, r, e) in enumerate(cases):
        o = int_softmax(r, e)
        real = softmax([v * 2.0**-e for v in r])
        idx = list(range(1, len(r) + 1))
        axes[0][k].bar(idx, r, color=GREY, width=0.6)
        axes[0][k].axhline(0, color="black", lw=0.5)
        axes[0][k].set_title(name, fontsize=8)
        axes[0][k].set_xticks(idx)
        axes[0][k].set_ylim(-140, 140)
        axes[1][k].bar([i - 0.2 for i in idx], [128 * v for v in real], color=ORANGE, width=0.38, label="128 x real softmax")
        axes[1][k].bar([i + 0.2 for i in idx], o, color=BLUE, width=0.38, label="integer result o")
        axes[1][k].set_xticks(idx)
        axes[1][k].set_ylim(0, 150)
        for i, v in zip(idx, o):
            axes[1][k].text(i + 0.2, v + 4, str(v), ha="center", fontsize=7, color=BLUE)
    axes[0][0].set_ylabel("input r (int8)")
    axes[1][0].set_ylabel("output, in 1/128")
    axes[1][1].legend(frameon=False, fontsize=7, loc="upper center")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "softmax_int_examples.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    int_examples()
    function()
    examples()
    overflow()
    tables()
