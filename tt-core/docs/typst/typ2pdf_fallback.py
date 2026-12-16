#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Danijel Radakovic
#
# SPDX-License-Identifier: MIT
"""Fallback renderer for multicore.typ on a host without the typst binary: the subset of Typst that file uses -> PDF, with matplotlib.

usage: python3 typ2pdf_fallback.py multicore.typ ../multicore.pdf

With typst installed use `typst compile multicore.typ ../multicore.pdf` instead: this script knows only the markup of multicore.typ
(headings, paragraphs, lists, `#tbl`, `#note` / `#warn` / `#good`, `#figure(image(...))`) and draws its three hand-made figures itself.
"""
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

PW, PH = 595.28, 841.89
MX, MY = 48.0, 51.0
AVAIL = PW - 2 * MX
R = RendererAgg(700, 900, 72)
FAMILY = {"r": ("DejaVu Sans", "normal"), "b": ("DejaVu Sans", "bold"), "m": ("DejaVu Sans Mono", "normal")}
_fp, _tw = {}, {}


def fp(style, size):
    key = (style, size)
    if key not in _fp:
        fam, weight = FAMILY[style]
        _fp[key] = FontProperties(family=fam, weight=weight, size=size * (0.9 if style == "m" else 1.0))
    return _fp[key]


def tw(s, style, size):
    key = (s, style, size)
    if key not in _tw:
        _tw[key] = R.get_text_width_height_descent(s, fp(style, size), False)[0]
    return _tw[key]


def space(size):
    return tw("a a", "r", size) - tw("aa", "r", size)


SUPER = {"2": "²", "5": "⁵", "6": "⁶"}


def inline(s, labels, base="r"):
    """Typst inline markup -> list of words; a word is a list of (text, style) fragments."""
    words, word, frag, style = [], [], "", base
    mono = bold = False

    def cur():
        return "m" if mono else ("b" if bold or base == "b" else "r")

    def flush_frag():
        nonlocal frag
        if frag:
            word.append((frag, style))
            frag = ""

    def flush_word():
        nonlocal word
        flush_frag()
        if word:
            words.append(word)
            word = []

    i = 0
    while i < len(s):
        c = s[i]
        if c == "`":
            flush_frag()
            mono = not mono
            style = cur()
        elif mono:
            if c == " ":
                flush_word()
            else:
                frag += c
        elif c == "*":
            flush_frag()
            bold = not bold
            style = cur()
        elif s.startswith("#super[", i):
            j = s.index("]", i)
            t = s[i + 7 : j]
            frag += SUPER.get(t, "^" + t)
            i = j
        elif c == "@" and re.match(r"@(\w+)", s[i:]):
            name = re.match(r"@(\w+)", s[i:]).group(1)
            frag += "section " + labels.get(name, "?")
            i += len(name)
        elif c.isspace():
            flush_word()
        else:
            frag += c
        i += 1
    flush_word()
    return words


def word_width(word, size):
    return sum(tw(t, st, size) for t, st in word)


def wrap(words, width, size):
    """-> lines; a line is a list of (x offset, text, style)."""
    lines, line, x, sp = [], [], 0.0, space(size)
    for word in words:
        w = word_width(word, size)
        if line and x + w > width:
            lines.append(line)
            line, x = [], 0.0
        for t, st in word:
            line.append((x, t, st))
            x += tw(t, st, size)
        x += sp
    if line:
        lines.append(line)
    return lines


def balanced(lines, i, open_c, close_c):
    """Join lines from i until open_c / close_c balance (outside backticks). -> (text, next index)."""
    depth, out, started = 0, [], False
    while i < len(lines):
        in_code = False
        for ch in lines[i]:
            if ch == "`":
                in_code = not in_code
            elif not in_code and ch == open_c:
                depth += 1
                started = True
            elif not in_code and ch == close_c:
                depth -= 1
        out.append(lines[i])
        i += 1
        if started and depth == 0:
            break
    return "\n".join(out), i


def groups(s):
    """Top-level [...] groups of s (outside backticks)."""
    res, depth, start, in_code = [], 0, 0, False
    for i, ch in enumerate(s):
        if ch == "`":
            in_code = not in_code
        elif in_code:
            continue
        elif ch == "[":
            if depth == 0:
                start = i + 1
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                res.append(s[start:i])
    return res


class Doc:
    BOX = {"note": ("#fff7e0", "#d9b44a"), "warn": ("#fdecec", "#d98a8a"), "good": ("#eef7ee", "#8ab98a")}
    CORE = ["#cfe2f3", "#d9ead3", "#fce5cd", "#e6e0f0"]

    def __init__(self, src, src_dir, out, toc_pages):
        self.lines = src.split("\n")
        self.src_dir = src_dir
        self.pdf = PdfPages(out) if out else None
        self.toc_pages = toc_pages
        self.page = 0
        self.fig = None
        self.heads = []  # (level, number, title, page)
        self.labels = {}
        self.prescan()
        self.new_page()

    # ---- pages and primitives ----
    def new_page(self):
        self.end_page()
        self.page += 1
        self.fig = plt.figure(figsize=(PW / 72, PH / 72), dpi=72)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, PW)
        self.ax.set_ylim(PH, 0)
        self.ax.axis("off")
        self.y = MY
        self.text(PW / 2, PH - 28, str(self.page), "r", 9, ha="center")

    def end_page(self):
        if self.fig is not None:
            if self.pdf:
                self.pdf.savefig(self.fig, dpi=220)
                if os.environ.get("PNGDIR"):
                    self.fig.savefig(f"{os.environ['PNGDIR']}/p{self.page}.png", dpi=105, facecolor="white")
            plt.close(self.fig)
            self.fig = None

    def close(self):
        self.end_page()
        if self.pdf:
            self.pdf.infodict()["Title"] = "execute_network on one Tensix core and on several"
            self.pdf.close()

    def ensure(self, h):
        if self.y + h > PH - MY:
            self.new_page()

    def text(self, x, y, s, style, size, ha="left", color="black"):
        self.ax.text(x, y, s, fontproperties=fp(style, size), ha=ha, va="baseline", color=color)

    def rect(self, x, y, w, h, fill=None, edge="#aaaaaa", lw=0.4):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=fill or "none", edgecolor=edge, linewidth=lw))

    def draw_lines(self, lines, x, y, size, lh):
        for k, line in enumerate(lines):
            for xo, t, st in line:
                self.text(x + xo, y + k * lh + size * 0.95, t, st, size)

    def centered(self, s, x, y, w, size, style="r"):
        self.text(x + w / 2, y, s, style, size, ha="center")

    # ---- blocks ----
    def para(self, s, size=10, lh=13.6, indent=0.0, after=7.0, x0=MX, width=AVAIL, base="r"):
        lines = wrap(inline(s, self.labels, base), width - indent, size)
        k = 0
        while k < len(lines):
            self.ensure(lh)
            n = max(1, min(len(lines) - k, int((PH - MY - self.y) // lh)))
            self.draw_lines(lines[k : k + n], x0 + indent, self.y, size, lh)
            self.y += n * lh
            k += n
        self.y += after

    def item(self, marker, s):
        self.ensure(13.6)
        self.text(MX + 6, self.y + 9.5, marker, "r", 10)
        self.para(s, indent=20, after=3.0)

    def heading(self, level, title):
        num = self.next_number(level)
        size = 15 if level == 1 else 12
        self.y += 8 if level == 1 else 4
        self.ensure(size + 60)
        self.heads.append((level, num, title, self.page))
        self.para(f"{num} {title}", size=size, lh=size * 1.35, after=6, base="b")

    def next_number(self, level):
        if level == 1:
            self.h1 += 1
            self.h2 = 0
            return f"{self.h1}."
        self.h2 += 1
        return f"{self.h1}.{self.h2}."

    def prescan(self):
        h1 = h2 = 0
        for ln in self.lines:
            m = re.match(r"(=+) (.*?)(?: <(\w+)>)?$", ln)
            if m:
                if len(m.group(1)) == 1:
                    h1, h2 = h1 + 1, 0
                    num = f"{h1}"
                else:
                    h2 += 1
                    num = f"{h1}.{h2}"
                if m.group(3):
                    self.labels[m.group(3)] = num
        self.h1 = self.h2 = 0

    def table(self, block):
        size, lh, pad = 9, 12.0, 4.0
        spec = block[block.index("((") + 2 : block.index(")")]
        cols = [c.strip() for c in spec.split(",") if c.strip()]
        n = len(cols)
        cells = [inline(g.replace("\n", " "), self.labels) for g in groups(block[block.index(")") + 1 :])]
        rows = [cells[i : i + n] for i in range(0, len(cells), n)]
        nat = [max(sum(word_width(w, size) for w in r[c]) + space(size) * max(0, len(r[c]) - 1) for r in rows if c < len(r)) + 2 * pad + 1
               for c in range(n)]
        nfr = sum(1 for c in cols if c != "auto")
        widths = [0.0] * n
        if nfr:
            for c in range(n):
                if cols[c] == "auto":
                    widths[c] = min(nat[c], 0.42 * AVAIL)
            rest = AVAIL - sum(widths)
            for c in range(n):
                if cols[c] != "auto":
                    widths[c] = rest / nfr
        else:
            widths = nat[:]
            if sum(widths) > AVAIL:
                fair = AVAIL / n
                small = sum(w for w in widths if w <= fair)
                big = sum(w for w in widths if w > fair)
                widths = [w if w <= fair else w * (AVAIL - small) / big for w in widths]
        for r in rows:
            laid = [wrap(r[c], widths[c] - 2 * pad, size) if c < len(r) else [] for c in range(n)]
            h = max(1, max(len(l) for l in laid)) * lh + 2 * pad - 2
            self.ensure(h)
            x = MX
            for c in range(n):
                self.rect(x, self.y, widths[c], h)
                self.draw_lines(laid[c], x + pad, self.y + pad - 1, size, lh)
                x += widths[c]
            self.y += h
        self.y += 9

    def callout(self, kind, content):
        inset, lh, size = 7.0, 13.6, 10
        width = AVAIL - 2 * inset
        parts, h = [], 2 * inset
        for ln in [l.strip() for l in content.split("\n") if l.strip()]:
            bullet = ln.startswith("- ")
            lines = wrap(inline(ln[2:] if bullet else ln, self.labels), width - (14 if bullet else 0), size)
            parts.append((bullet, lines))
            h += len(lines) * lh + 3
        h -= 3
        self.ensure(h)
        fill, edge = self.BOX[kind]
        self.rect(MX, self.y, AVAIL, h, fill=fill, edge=edge, lw=0.6)
        y = self.y + inset
        for bullet, lines in parts:
            if bullet:
                self.text(MX + inset + 2, y + 9.5, "•", "r", 10)
            self.draw_lines(lines, MX + inset + (14 if bullet else 0), y, size, lh)
            y += len(lines) * lh + 3
        self.y += h + 9

    def bar(self, x, y, w, fill, label, h=14.0, size=7):
        self.rect(x, y, w, h, fill=fill, edge="black")
        if label:
            self.centered(label, x, y + h / 2 + size * 0.36, w, size)

    def caption(self, n, s):
        self.y += 6
        for line in wrap(inline(f"Figure {n}: " + s, self.labels), AVAIL - 40, 9):
            w = line[-1][0] + tw(line[-1][1], line[-1][2], 9)
            self.draw_lines([line], MX + (AVAIL - w) / 2, self.y, 9, 12)
            self.y += 12
        self.y += 10

    def figure(self, n, block):
        cap = re.search(r"caption: \[(.*)\],\s*\)\s*$", block, re.S).group(1)
        m = re.search(r'image\("([^"]+)"(?:, width: (\d+)%)?', block)
        if m:  # an image file, relative to the .typ
            img = mpimg.imread(os.path.join(self.src_dir, m.group(1)))
            w = AVAIL * int(m.group(2) or 100) / 100
            h = w * img.shape[0] / img.shape[1]
            cap_h = 12 * len(wrap(inline(f"Figure {n}: " + cap, self.labels), AVAIL - 40, 9)) + 20
            if self.y + h + cap_h > PH - MY:
                self.new_page()
            x = MX + (AVAIL - w) / 2
            self.ax.imshow(img, extent=(x, x + w, self.y + h, self.y), aspect="auto", interpolation="lanczos", zorder=1)
            self.ax.set_xlim(0, PW)
            self.ax.set_ylim(PH, 0)
            self.y += h
            self.caption(n, cap)
            return
        self.drawn += 1  # the figures made of Typst boxes: drawn here by hand, in their order in the file
        self.ensure(150)
        self.y += 4
        if self.drawn == 1:
            x0, lab = MX + 20, 52
            rows = [
                ("compute", [(150, "#cfe2f3", "QUANT_W(l) 49.9 us"), (172, "#d9ead3", "MATMUL(l) 57.2 us"), (74, "#fce5cd", "REQUANT(l) 24.7 us")]),
                ("reader", [(150, None, ""), (27, "#e6e0f0", "W(l+1)"), (219, "#f0f0f0", "blocked: CB 1 full until QUANT_W(l+1) ends")]),
                ("writer", [(17, "#e6e0f0", "acc"), (379, "#f0f0f0", "waits for the scaler of layer l")]),
            ]
            for name, bars in rows:
                self.text(x0, self.y + 10, name, "r", 8)
                x = x0 + lab
                for w, fill, label in bars:
                    if fill:
                        self.bar(x, self.y, w, fill, label)
                    x += w
                self.y += 19
        else:
            total = 0.78 * AVAIL
            pw = (total - 28) / 3
            x0 = MX + (AVAIL - total) / 2
            col = self.drawn == 2
            heads = (
                [("input, M x K", "whole, on every core"), ("W, K x N", "one slice of columns per core"), ("output, M x N", "one slice of columns per core")]
                if col
                else [("input, M x K", "one slice of rows per core"), ("W, K x N", "whole, on every core"), ("output, M x N", "one slice of rows per core")]
            )
            body_h = 16 if col else 64
            for p in range(3):
                x = x0 + p * (pw + 14)
                self.centered(heads[p][0], x, self.y + 8, pw, 8)
                self.centered(heads[p][1], x, self.y + 18, pw, 8)
                y = self.y + 24
                whole = (p == 0) if col else (p == 1)
                if whole:
                    self.rect(x, y, pw, body_h, fill="#ebebeb", edge="black")
                    if col:
                        self.centered("all rows, all K", x, y + 10.5, pw, 7)
                    else:
                        self.centered("all of W,", x, y + 30, pw, 7)
                        self.centered("quantized by every core", x, y + 39, pw, 7)
                else:
                    for i in range(4):
                        if col:
                            self.bar(x + i * pw / 4, y, pw / 4, self.CORE[i], f"core {i}", h=16)
                        else:
                            self.bar(x, y + i * 16, pw, self.CORE[i], f"core {i}", h=16)
                if p < 2:
                    self.centered("x" if p == 0 else "=", x + pw, y + body_h / 2 + 3.5, 14, 10)
            self.y += 24 + body_h
        self.caption(n, cap)

    def toc(self):
        self.para("Contents", size=12, lh=16, after=4, base="b")
        for level, num, title, page in self.toc_pages:
            ind = 0 if level == 1 else 16
            self.ensure(14)
            self.text(MX + ind, self.y + 10, f"{num} {title}", "b" if level == 1 else "r", 10)
            self.text(MX + AVAIL, self.y + 10, str(page), "r", 10, ha="right")
            self.y += 14 if level == 2 else 15
        self.y += 6

    # ---- driver ----
    def run(self):
        L = self.lines
        title, sub = re.findall(r"#text\(size: \d+pt(?:, weight: \"bold\")?\)\[(.*?)\] ?\\?$", "\n".join(L), re.M)[:2]
        for s, size, base in ((title, 17, "b"), (sub, 11, "r")):
            for line in wrap(inline(s, self.labels, base), AVAIL, size):
                w = line[-1][0] + tw(line[-1][1], line[-1][2], size)
                self.draw_lines([line], MX + (AVAIL - w) / 2, self.y, size, size * 1.4)
                self.y += size * 1.4
            self.y += 3
        self.y += 8
        i = next(k for k, ln in enumerate(L) if ln.startswith("#v(6pt)")) + 1
        nfig, counter, self.drawn = 0, 0, 0
        while i < len(L):
            ln = L[i]
            s = ln.strip()
            if not s:
                i += 1
                continue
            m = re.match(r"(=+) (.*?)(?: <(\w+)>)?$", ln)
            if m:
                self.heading(len(m.group(1)), m.group(2))
                i += 1
            elif s.startswith("#tbl("):
                block, i = balanced(L, i, "(", ")")
                self.table(block)
            elif re.match(r"#(note|warn|good)\[", s):
                kind = s[1:5]
                block, i = balanced(L, i, "[", "]")
                self.callout(kind, block[block.index("[") + 1 : block.rindex("]")])
            elif s.startswith("#figure("):
                block, i = balanced(L, i, "(", ")")
                nfig += 1
                self.figure(nfig, block)
            elif s.startswith("#align(center)["):
                line = wrap(inline(s[len("#align(center)[") : -1], self.labels), AVAIL, 10.5)[0]
                w = line[-1][0] + tw(line[-1][1], line[-1][2], 10.5)
                self.ensure(20)
                self.draw_lines([line], MX + (AVAIL - w) / 2, self.y, 10.5, 14)
                self.y += 22
                i += 1
            elif s.startswith("#outline"):
                self.toc()
                i += 1
            elif s.startswith("#pagebreak"):
                self.new_page()
                i += 1
            elif ln.startswith("- "):
                self.item("•", ln[2:])
                i += 1
                if i >= len(L) or not L[i].startswith("- "):
                    self.y += 4
            elif ln.startswith("+ "):
                counter += 1
                self.item(f"{counter}.", ln[2:])
                i += 1
                if i >= len(L) or not L[i].startswith("+ "):
                    self.y += 4
                    counter = 0
            elif s.startswith("#"):
                raise SystemExit(f"unhandled markup at line {i + 1}: {s[:60]}")
            else:
                self.para(s)
                i += 1
        self.close()
        return self.heads


if __name__ == "__main__":
    src_path = sys.argv[1]
    src, src_dir = open(src_path).read(), os.path.dirname(os.path.abspath(src_path))
    heads = Doc(src, src_dir, None, []).run()
    heads = Doc(src, src_dir, None, heads).run()  # with the table of contents in place the page numbers are final
    Doc(src, src_dir, sys.argv[2], heads).run()
    print("pages", max(h[3] for h in heads), "headings", len(heads))
