#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Danijel Radakovic
#
# SPDX-License-Identifier: MIT
"""Generates the int8 lookup tables of the activation functions, once, for the device (C++) and for the circuit (Rust).

An activation is applied to the requantized int8 value r of a layer, which stands for the real x = r * 2^-e (e is the exponent of the layer:
e_in + kw + ko). The result is again an int8:

    sigmoid   out = min(127, RNE(128 * s(x)))            its exponent is 7        s(x) = 1 / (1 + exp(-x))
    tanh      out = clamp(RNE(128 * tanh(x)), +-127)     its exponent is 7
    swish     out = RNE(r * s(x))                        its exponent is e
    gelu      out = RNE(r * (1 + tanh(C1 * x * (1 + C2 * x^2))) / 2)   its exponent is e (the tanh form luminal / LuminAIR use)

The softmax works on a whole row of requantized values r_j (one row of the batch): with m = max_j r_j and d_j = m - r_j in [0, 254],

    E_j = SOFTMAX_TABLES[e][d_j] = RNE(4096 * exp(-d_j * 2^-e))        (4096 for the largest element)
    S   = sum_j E_j
    out_j = min(127, floor((256 * E_j + S) / (2 * S)))                 (128 * E_j / S rounded half up; its exponent is 7)

Only the table of exp is generated here (for SOFTMAX_E_MIN <= e <= SOFTMAX_E_MAX, constant outside: below, every other element is 0; above,
every element is 4096); the sum and the division are integer arithmetic on the device and in the circuit.

RNE = round half to even. The tables are computed with 400 significant digits (mpmath); no value is closer than 1e-60 to a tie, so the result
does not depend on the precision, the libm or the compiler. Outside [E_MIN, E_MAX] the tables do not change any more (checked here for
-40 <= e < 90; beyond that the functions are saturated / linear), so the exponent is clamped to that range.

The two generated files hold the same numbers; `CHECKSUM` (FNV-1a 64 of all entries) is tested on both sides.

The 10-bit activations ("wide": `activation_bits = 10`, r in [-1023, 1023]) have tables of their own, in two more generated files
(activation_tables_wide.hpp, act_tables_wide.rs), with the same definitions on the wider values:

    sigmoid   out = min(1023, RNE(1024 * s(x)))           its exponent is 10
    tanh      out = clamp(RNE(1024 * tanh(x)), +-1023)    its exponent is 10
    swish, gelu as above (r in [-1023, 1023])             the exponent is e
    softmax   E_j = WIDE_SOFTMAX_TABLES[e][d_j] = RNE(4096 * exp(-d_j * 2^-e)),  d_j in [0, 2046]
              out_j = min(1023, floor((2048 * E_j + S) / (2 * S)))               its exponent is 10

    python3 scripts/gen_activation_tables.py        (from tt-zkml-core; needs mpmath)
"""
import os
from mpmath import mp, mpf, exp, tanh, floor

mp.dps = 400
E_MIN, E_MAX = -3, 15
KINDS = ["sigmoid", "tanh", "swish", "gelu"]
SOFTMAX_E_MIN, SOFTMAX_E_MAX, SOFTMAX_BITS = -4, 21, 12
# the 10-bit activations
W_Q, W_E_MIN, W_E_MAX = 1023, -3, 21
W_SOFTMAX_E_MIN, W_SOFTMAX_E_MAX = -4, 24
C1, C2 = mpf("0.7978845608"), mpf("0.044715")
HALF = mpf(1) / 2


def rne(v):
    f = floor(v)
    d = v - f
    if d == HALF:
        return int(f) + (int(f) & 1)
    assert abs(d - HALF) > mpf(10) ** -60, "too close to a tie"
    return int(f) + (1 if d > HALF else 0)


def sig(x):
    return 1 / (1 + exp(-x))


def table(kind, e, q=127):
    """The table of `kind` at the exponent e for r in [-q, q] (q = 127, or 1023 for the 10-bit activations)."""
    out = []
    for r in range(-q, q + 1):
        x = mpf(r) * mpf(2) ** (-e)
        if kind == "sigmoid":
            v = min(q, rne((q + 1) * sig(x)))
        elif kind == "tanh":
            v = max(-q, min(q, rne((q + 1) * tanh(x))))
        elif kind == "swish":
            v = rne(r * sig(x))
        else:
            v = rne(r * (1 + tanh(C1 * x * (1 + C2 * x * x))) / 2)
        assert -q <= v <= q
        out.append(v)
    return out


def wide_files(here, note):
    """The tables of the 10-bit activations: activation_tables_wide.hpp and act_tables_wide.rs."""
    n = 2 * W_Q + 1
    tables = {}
    for kind in KINDS:
        # (the range checked is narrower than for the 7-bit tables, which took minutes at this size: beyond it the argument is the same)
        probe = {e: table(kind, e, W_Q) for e in list(range(-12, W_E_MIN)) + list(range(W_E_MAX + 1, 40))}
        tables[kind] = [table(kind, e, W_Q) for e in range(W_E_MIN, W_E_MAX + 1)]
        assert all(t == tables[kind][0] for e, t in probe.items() if e < W_E_MIN), kind
        assert all(t == tables[kind][-1] for e, t in probe.items() if e > W_E_MAX), kind
        assert all(t[W_Q] == tables[kind][0][W_Q] for t in tables[kind])

    def exp_table(e):
        return [rne(mpf(2) ** SOFTMAX_BITS * exp(-mpf(d) * mpf(2) ** (-e))) for d in range(n)]

    softmax = [exp_table(e) for e in range(W_SOFTMAX_E_MIN, W_SOFTMAX_E_MAX + 1)]
    assert all(exp_table(e) == softmax[0] for e in range(-12, W_SOFTMAX_E_MIN))
    assert all(exp_table(e) == softmax[-1] for e in range(W_SOFTMAX_E_MAX + 1, 40))
    assert all(t[0] == 1 << SOFTMAX_BITS and all(0 <= v <= 1 << SOFTMAX_BITS for v in t) for t in softmax)

    def fnv16(groups):
        h = 0xCBF29CE484222325
        for t in groups:
            for v in t:
                for byte in (v & 0xFF, (v >> 8) & 0xFF):  # little endian, two's complement
                    h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        return h

    h = fnv16(t for kind in KINDS for t in tables[kind])
    hs = fnv16(softmax)
    n_e, n_se = W_E_MAX - W_E_MIN + 1, W_SOFTMAX_E_MAX - W_SOFTMAX_E_MIN + 1

    def rows(t, indent):
        return "\n".join(indent + ",".join(str(v) for v in t[i : i + 40]) + "," for i in range(0, n, 40))

    cpp = [
        "// SPDX-FileCopyrightText: © 2026 Danijel Radakovic",
        "//",
        "// SPDX-License-Identifier: MIT",
        "",
        f"// {note}",
        "// The tables of the 10-bit activations: TABLES[kind][e - E_MIN][r + 1023], the result of the activation `kind` (order: sigmoid, tanh,",
        "// swish, gelu) on the value r in [-1023, 1023] at exponent e. See the script for the definitions.",
        "",
        "#pragma once",
        "",
        "#include <cstdint>",
        "",
        "namespace zkml::activation_tables::wide {",
        "",
        f"constexpr int32_t Q = {W_Q};",
        f"constexpr uint32_t ENTRIES = {n};",
        f"constexpr int32_t E_MIN = {W_E_MIN};",
        f"constexpr int32_t E_MAX = {W_E_MAX};",
        f"constexpr uint32_t N_E = {n_e};",
        f"constexpr uint32_t N_KINDS = {len(KINDS)};",
        f"constexpr uint64_t CHECKSUM = 0x{h:016X}ull;  // FNV-1a 64 of the entries as little-endian 16-bit values",
        "// The softmax: SOFTMAX_TABLES[e - SOFTMAX_E_MIN][d] = RNE(2^SOFTMAX_BITS * exp(-d * 2^-e)), d = max - r in [0, 2046].",
        f"constexpr int32_t SOFTMAX_E_MIN = {W_SOFTMAX_E_MIN};",
        f"constexpr int32_t SOFTMAX_E_MAX = {W_SOFTMAX_E_MAX};",
        f"constexpr uint32_t SOFTMAX_N_E = {n_se};",
        f"constexpr uint32_t SOFTMAX_BITS = {SOFTMAX_BITS};",
        f"constexpr uint64_t SOFTMAX_CHECKSUM = 0x{hs:016X}ull;",
        "",
        "// clang-format off",
        "inline constexpr int16_t TABLES[N_KINDS][N_E][ENTRIES] = {",
    ]
    rs = [
        f"// {note}",
        "// The tables of the 10-bit activations: TABLES[kind][e - E_MIN][r + 1023], the result of the activation `kind` (order: sigmoid, tanh,",
        "// swish, gelu) on the value r in [-1023, 1023] at exponent e. See the script for the definitions.",
        "",
        f"pub const Q: i32 = {W_Q};",
        f"pub const ENTRIES: usize = {n};",
        f"pub const E_MIN: i32 = {W_E_MIN};",
        f"pub const E_MAX: i32 = {W_E_MAX};",
        f"pub const N_E: usize = {n_e};",
        f"pub const N_KINDS: usize = {len(KINDS)};",
        f"pub const CHECKSUM: u64 = 0x{h:016X};",
        "/// The softmax: `SOFTMAX_TABLES[e - SOFTMAX_E_MIN][d] = RNE(2^SOFTMAX_BITS * exp(-d * 2^-e))`, `d = max - r` in `[0, 2046]`.",
        f"pub const SOFTMAX_E_MIN: i32 = {W_SOFTMAX_E_MIN};",
        f"pub const SOFTMAX_E_MAX: i32 = {W_SOFTMAX_E_MAX};",
        f"pub const SOFTMAX_N_E: usize = {n_se};",
        f"pub const SOFTMAX_BITS: u32 = {SOFTMAX_BITS};",
        f"pub const SOFTMAX_CHECKSUM: u64 = 0x{hs:016X};",
        "",
        "#[rustfmt::skip]",
        "pub static TABLES: [[[i16; ENTRIES]; N_E]; N_KINDS] = [",
    ]
    for kind in KINDS:
        cpp.append(f"    {{  // {kind}")
        rs.append(f"    [ // {kind}")
        for i, t in enumerate(tables[kind]):
            cpp += [f"        {{  // e = {W_E_MIN + i}", rows(t, "            "), "        },"]
            rs += [f"        [ // e = {W_E_MIN + i}", rows(t, "            "), "        ],"]
        cpp.append("    },")
        rs.append("    ],")
    cpp += ["};", "", "inline constexpr uint16_t SOFTMAX_TABLES[SOFTMAX_N_E][ENTRIES] = {"]
    rs += ["];", "", "#[rustfmt::skip]", "pub static SOFTMAX_TABLES: [[u16; ENTRIES]; SOFTMAX_N_E] = ["]
    for i, t in enumerate(softmax):
        cpp += [f"    {{  // e = {W_SOFTMAX_E_MIN + i}", rows(t, "        "), "    },"]
        rs += [f"    [ // e = {W_SOFTMAX_E_MIN + i}", rows(t, "        "), "    ],"]
    cpp += ["};", "// clang-format on", "", "}  // namespace zkml::activation_tables::wide", ""]
    rs += ["];", ""]
    with open(os.path.join(here, "..", "src", "common", "activation_tables_wide.hpp"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(cpp))
    with open(os.path.join(here, "..", "..", "tt-zkml", "lib", "tt-zkml", "src", "air", "act_tables_wide.rs"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(rs))
    print(f"wide: checksum 0x{h:016X}, {len(KINDS)} kinds x {n_e} exponents x {n} entries; softmax 0x{hs:016X}, {n_se} exponents")


def main():
    tables = {}
    for kind in KINDS:
        wide = {e: table(kind, e) for e in range(-40, 90)}
        assert all(wide[e] == wide[E_MIN] for e in range(-40, E_MIN)), kind
        assert all(wide[e] == wide[E_MAX] for e in range(E_MAX, 90)), kind
        tables[kind] = [wide[e] for e in range(E_MIN, E_MAX + 1)]
        assert all(t[127] == tables[kind][0][127] for t in tables[kind])  # f(0) does not depend on e

    def exp_table(e):
        return [rne(mpf(2) ** SOFTMAX_BITS * exp(-mpf(d) * mpf(2) ** (-e))) for d in range(255)]

    wide = {e: exp_table(e) for e in range(-40, 90)}
    assert all(wide[e] == wide[SOFTMAX_E_MIN] for e in range(-40, SOFTMAX_E_MIN))
    assert all(wide[e] == wide[SOFTMAX_E_MAX] for e in range(SOFTMAX_E_MAX, 90))
    softmax = [wide[e] for e in range(SOFTMAX_E_MIN, SOFTMAX_E_MAX + 1)]
    assert all(t[0] == 1 << SOFTMAX_BITS and all(0 <= v <= 1 << SOFTMAX_BITS for v in t) for t in softmax)
    hs = 0xCBF29CE484222325
    for t in softmax:
        for v in t:
            for byte in (v & 0xFF, v >> 8):
                hs = ((hs ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF

    h = 0xCBF29CE484222325
    for kind in KINDS:
        for t in tables[kind]:
            for v in t:
                h = ((h ^ (v & 0xFF)) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF

    n_e = E_MAX - E_MIN + 1
    note = "GENERATED by tt-zkml-core/scripts/gen_activation_tables.py: do not edit."
    here = os.path.dirname(os.path.abspath(__file__))

    def rows(t, indent):
        lines = []
        for i in range(0, 255, 20):
            lines.append(indent + ", ".join(str(v) for v in t[i : i + 20]) + ",")
        return "\n".join(lines)

    cpp = [
        "// SPDX-FileCopyrightText: © 2026 Danijel Radakovic",
        "//",
        "// SPDX-License-Identifier: MIT",
        "",
        f"// {note}",
        "// TABLES[kind][e - E_MIN][r + 127]: the int8 result of the activation `kind` (order: sigmoid, tanh, swish, gelu) on the int8",
        "// value r at exponent e. See the script for the definitions.",
        "",
        "#pragma once",
        "",
        "#include <cstdint>",
        "",
        "namespace zkml::activation_tables {",
        "",
        f"constexpr int32_t E_MIN = {E_MIN};",
        f"constexpr int32_t E_MAX = {E_MAX};",
        f"constexpr uint32_t N_E = {n_e};",
        f"constexpr uint32_t N_KINDS = {len(KINDS)};",
        f"constexpr uint64_t CHECKSUM = 0x{h:016X}ull;",
        "// The softmax: SOFTMAX_TABLES[e - SOFTMAX_E_MIN][d] = RNE(2^SOFTMAX_BITS * exp(-d * 2^-e)), d = max - r in [0, 254].",
        f"constexpr int32_t SOFTMAX_E_MIN = {SOFTMAX_E_MIN};",
        f"constexpr int32_t SOFTMAX_E_MAX = {SOFTMAX_E_MAX};",
        f"constexpr uint32_t SOFTMAX_N_E = {SOFTMAX_E_MAX - SOFTMAX_E_MIN + 1};",
        f"constexpr uint32_t SOFTMAX_BITS = {SOFTMAX_BITS};",
        f"constexpr uint64_t SOFTMAX_CHECKSUM = 0x{hs:016X}ull;  // FNV-1a 64 of the entries as little-endian 16-bit values",
        "",
        "// clang-format off",
        "inline constexpr int8_t TABLES[N_KINDS][N_E][255] = {",
    ]
    rs = [
        f"// {note}",
        "// TABLES[kind][e - E_MIN][r + 127]: the int8 result of the activation `kind` (order: sigmoid, tanh, swish, gelu) on the int8",
        "// value r at exponent e. See the script for the definitions.",
        "",
        f"pub const E_MIN: i32 = {E_MIN};",
        f"pub const E_MAX: i32 = {E_MAX};",
        f"pub const N_E: usize = {n_e};",
        f"pub const N_KINDS: usize = {len(KINDS)};",
        f"pub const CHECKSUM: u64 = 0x{h:016X};",
        "/// The softmax: `SOFTMAX_TABLES[e - SOFTMAX_E_MIN][d] = RNE(2^SOFTMAX_BITS * exp(-d * 2^-e))`, `d = max - r` in `[0, 254]`.",
        f"pub const SOFTMAX_E_MIN: i32 = {SOFTMAX_E_MIN};",
        f"pub const SOFTMAX_E_MAX: i32 = {SOFTMAX_E_MAX};",
        f"pub const SOFTMAX_N_E: usize = {SOFTMAX_E_MAX - SOFTMAX_E_MIN + 1};",
        f"pub const SOFTMAX_BITS: u32 = {SOFTMAX_BITS};",
        f"pub const SOFTMAX_CHECKSUM: u64 = 0x{hs:016X};",
        "",
        "#[rustfmt::skip]",
        "pub static TABLES: [[[i8; 255]; N_E]; N_KINDS] = [",
    ]
    for kind in KINDS:
        cpp.append(f"    {{  // {kind}")
        rs.append(f"    [ // {kind}")
        for i, t in enumerate(tables[kind]):
            cpp.append(f"        {{  // e = {E_MIN + i}")
            cpp.append(rows(t, "            "))
            cpp.append("        },")
            rs.append(f"        [ // e = {E_MIN + i}")
            rs.append(rows(t, "            "))
            rs.append("        ],")
        cpp.append("    },")
        rs.append("    ],")
    cpp += ["};", "", "inline constexpr uint16_t SOFTMAX_TABLES[SOFTMAX_N_E][255] = {"]
    rs += ["];", "", "#[rustfmt::skip]", "pub static SOFTMAX_TABLES: [[u16; 255]; SOFTMAX_N_E] = ["]
    for i, t in enumerate(softmax):
        cpp += [f"    {{  // e = {SOFTMAX_E_MIN + i}", rows(t, "        "), "    },"]
        rs += [f"    [ // e = {SOFTMAX_E_MIN + i}", rows(t, "        "), "    ],"]
    cpp += ["};", "// clang-format on", "", "}  // namespace zkml::activation_tables", ""]
    rs += ["];", ""]

    out_cpp = os.path.join(here, "..", "src", "common", "activation_tables.hpp")
    out_rs = os.path.join(here, "..", "..", "tt-zkml", "lib", "tt-zkml", "src", "air", "act_tables.rs")
    with open(out_cpp, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(cpp))
    with open(out_rs, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(rs))
    print(f"checksum 0x{h:016X}, {len(KINDS)} kinds x {n_e} exponents")
    wide_files(here, note)


if __name__ == "__main__":
    main()
