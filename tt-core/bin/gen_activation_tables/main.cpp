// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// Generates the lookup tables of the activation functions for the device, once: src/common/activation_tables.hpp,
// activation_tables_wide.hpp and activation_tables_exp.hpp. (The circuit has the same tables in Rust, from a generator of its own: tt-zkml/bin/gen-act-tables. The
// two are written and run independently; tt-zkml/lib/tt-zkml/tests/r11_tables.rs compares their results entry for entry.)
//
//     bin/gen_activation_tables.sh            (from tt-core; needs cmake, a C++20 compiler, libmpfr-dev, and the network once, for inja)
//
// An activation is applied to the requantized int8 value r of a layer, which stands for the real x = r * 2^-e (e is the exponent of the
// layer: e_in + kw + ko). The result is again an int8:
//
//     sigmoid   out = min(127, RNE(128 * s(x)))            its exponent is 7        s(x) = 1 / (1 + exp(-x))
//     tanh      out = clamp(RNE(128 * tanh(x)), +-127)     its exponent is 7
//     swish     out = RNE(r * s(x))                        its exponent is e
//     gelu      out = RNE(r * (1 + tanh(C1 * x * (1 + C2 * x^2))) / 2)   its exponent is e (the tanh form luminal / LuminAIR use)
//
// The softmax works on a whole row of requantized values r_j (one row of the batch): with m = max_j r_j and d_j = m - r_j in [0, 254],
//
//     E_j = SOFTMAX_TABLES[e][d_j] = RNE(4096 * exp(-d_j * 2^-e))        (4096 for the largest element)
//     S   = sum_j E_j
//     out_j = min(127, floor((256 * E_j + S) / (2 * S)))                 (128 * E_j / S rounded half up; its exponent is 7)
//
// Only the table of exp is generated here (for SOFTMAX_E_MIN <= e <= SOFTMAX_E_MAX, constant outside: below, every other element is 0;
// above, every element is 4096); the sum and the division are integer arithmetic on the device and in the circuit.
//
// RNE = round half to even. The tables are computed with 1400 bits (MPFR; more than 400 decimal digits); no value is closer than 1e-60 to
// a tie (checked for every entry), so the result does not depend on the precision or the library. Outside [E_MIN, E_MAX] the tables do
// not change any more (checked here for -40 <= e < 90; beyond that the functions are saturated / linear), so the exponent is clamped to
// that range.
//
// `CHECKSUM` (FNV-1a 64 of all entries) is tested on both sides.
//
// The 10-bit activations ("wide": `activation_bits = 10`, r in [-1023, 1023]) have tables of their own (activation_tables_wide.hpp),
// with the same definitions on the wider values:
//
//     sigmoid   out = min(1023, RNE(1024 * s(x)))           its exponent is 10
//     tanh      out = clamp(RNE(1024 * tanh(x)), +-1023)    its exponent is 10
//     swish, gelu as above (r in [-1023, 1023])             the exponent is e
//     softmax   E_j = WIDE_SOFTMAX_TABLES[e][d_j] = RNE(4096 * exp(-d_j * 2^-e)),  d_j in [0, 2046]
//               out_j = min(1023, floor((2048 * E_j + S) / (2 * S)))               its exponent is 10
//
// The activation exp (not the exp of the softmax) has tables of its own for both widths, activation_tables_exp.hpp: an exponent
// of the output per exponent of the input,
//
//     e_out = floor(log2(Q / exp(Q * 2^-e)))                 the largest at which exp of the largest value still fits (Q = 127, 1023)
//     exp     out = RNE(exp(r * 2^-e) * 2^e_out)             its exponent is e_out
//
// The layout of the files is in templates/ (inja); this program computes the numbers.

#include <mpfr.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <inja/inja.hpp>

namespace {

constexpr mpfr_prec_t PREC = 1400;
const char* const KINDS[4] = {"sigmoid", "tanh", "swish", "gelu"};
constexpr int SOFTMAX_BITS = 12;

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

// A number of PREC bits (every operation rounds to nearest).
struct Real {
    mpfr_t v;
    Real() { mpfr_init2(v, PREC); }
    explicit Real(long i) : Real() { mpfr_set_si(v, i, MPFR_RNDN); }
    explicit Real(const char* decimal) : Real() { mpfr_set_str(v, decimal, 10, MPFR_RNDN); }
    Real(const Real& o) : Real() { mpfr_set(v, o.v, MPFR_RNDN); }
    Real& operator=(const Real& o) {
        mpfr_set(v, o.v, MPFR_RNDN);
        return *this;
    }
    ~Real() { mpfr_clear(v); }
};
Real operator+(const Real& a, const Real& b) { Real r; mpfr_add(r.v, a.v, b.v, MPFR_RNDN); return r; }
Real operator-(const Real& a, const Real& b) { Real r; mpfr_sub(r.v, a.v, b.v, MPFR_RNDN); return r; }
Real operator*(const Real& a, const Real& b) { Real r; mpfr_mul(r.v, a.v, b.v, MPFR_RNDN); return r; }
Real operator/(const Real& a, const Real& b) { Real r; mpfr_div(r.v, a.v, b.v, MPFR_RNDN); return r; }
Real exp(const Real& a) { Real r; mpfr_exp(r.v, a.v, MPFR_RNDN); return r; }
Real tanh(const Real& a) { Real r; mpfr_tanh(r.v, a.v, MPFR_RNDN); return r; }
Real neg(const Real& a) { Real r; mpfr_neg(r.v, a.v, MPFR_RNDN); return r; }
// a * 2^k, exact
Real scaled(const Real& a, long k) { Real r; mpfr_mul_2si(r.v, a.v, k, MPFR_RNDN); return r; }

// Round half to even. A value that is not a tie must be further than 1e-60 from one: then no rounding of the arithmetic decides.
long rne(const Real& x) {
    static const Real half = scaled(Real(1), -1), margin("1e-60");
    Real f, d, gap;
    mpfr_floor(f.v, x.v);
    mpfr_sub(d.v, x.v, f.v, MPFR_RNDN);
    const long fi = mpfr_get_si(f.v, MPFR_RNDN);
    const int c = mpfr_cmp(d.v, half.v);
    if (c == 0) {
        return fi + (fi & 1);
    }
    mpfr_sub(gap.v, d.v, half.v, MPFR_RNDN);
    mpfr_abs(gap.v, gap.v, MPFR_RNDN);
    require(mpfr_cmp(gap.v, margin.v) > 0, "a value is too close to a tie");
    return fi + (c > 0 ? 1 : 0);
}

Real sigmoid(const Real& x) { return Real(1) / (Real(1) + exp(neg(x))); }

// The table of `kind` (0 sigmoid, 1 tanh, 2 swish, 3 gelu) at the exponent e for r in [-q, q] (q = 127, or 1023 for the 10-bit
// activations).
std::vector<long> table(int kind, int e, long q) {
    static const Real c1("0.7978845608"), c2("0.044715");
    std::vector<long> out;
    for (long r = -q; r <= q; r++) {
        const Real x = scaled(Real(r), -e);
        long v;
        if (kind == 0) {
            v = std::min(q, rne(Real(q + 1) * sigmoid(x)));
        } else if (kind == 1) {
            v = std::max(-q, std::min(q, rne(Real(q + 1) * tanh(x))));
        } else if (kind == 2) {
            v = rne(Real(r) * sigmoid(x));
        } else {
            v = rne(scaled(Real(r) * (Real(1) + tanh(c1 * x * (Real(1) + c2 * x * x))), -1));
        }
        require(-q <= v && v <= q, "an entry is outside the range of the activations");
        out.push_back(v);
    }
    return out;
}

// RNE(2^SOFTMAX_BITS * exp(-d * 2^-e)) for d in [0, n).
std::vector<long> exp_table(int e, long n) {
    std::vector<long> out;
    for (long d = 0; d < n; d++) {
        out.push_back(rne(scaled(exp(neg(scaled(Real(d), -e))), SOFTMAX_BITS)));
    }
    return out;
}

// The activation exp at the exponent e for r in [-q, q]: the exponent of its output, and the table RNE(exp(r * 2^-e) * 2^e_out).
std::pair<long, std::vector<long>> exp_activation(int e, long q) {
    static const Real margin("1e-60"), nothing("1e-30");
    // log2(q) - x_max / ln 2: not near an integer (then no rounding of the arithmetic decides its floor)
    Real log2_q, ln2, f, below, above;
    mpfr_log2(log2_q.v, Real(q).v, MPFR_RNDN);
    mpfr_log(ln2.v, Real(2).v, MPFR_RNDN);
    const Real v = log2_q - scaled(Real(q), -e) / ln2;
    mpfr_floor(f.v, v.v);
    mpfr_sub(below.v, v.v, f.v, MPFR_RNDN);
    mpfr_sub(above.v, (f + Real(1)).v, v.v, MPFR_RNDN);
    require(mpfr_cmp(below.v, margin.v) > 0 && mpfr_cmp(above.v, margin.v) > 0, "exp: the exponent of the output is too close to an integer");
    const long e_out = mpfr_get_si(f.v, MPFR_RNDN);
    std::vector<long> out;
    for (long r = -q; r <= q; r++) {
        const Real y = scaled(exp(scaled(Real(r), -e)), e_out);
        // (far below one half: 0, without asking for the distance to a tie of a number of a thousand binary digits)
        const long value = mpfr_cmp(y.v, nothing.v) < 0 ? 0 : rne(y);
        require(0 <= value && value <= q, "exp: an entry is outside the range of the activations");
        out.push_back(value);
    }
    require(out.back() > q / 2, "exp: the largest value does not use the upper half of the range");
    return {e_out, out};
}

// FNV-1a 64 of the entries, each as `bytes` little-endian bytes (two's complement).
uint64_t fnv(const std::vector<std::vector<long>>& tables, int bytes) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (const auto& t : tables) {
        for (const long v : t) {
            for (int b = 0; b < bytes; b++) {
                h = (h ^ ((static_cast<uint64_t>(v) >> (8 * b)) & 0xFF)) * 0x100000001B3ull;
            }
        }
    }
    return h;
}

std::string hex(uint64_t h) {
    char s[32];
    std::snprintf(s, sizeof s, "0x%016llX", static_cast<unsigned long long>(h));
    return s;
}

// The lines of a table in a file: `per_line` entries each, with `separator` between them and a comma at the end.
inja::json rows(const std::vector<long>& t, size_t per_line, const std::string& separator) {
    inja::json lines = inja::json::array();
    for (size_t i = 0; i < t.size(); i += per_line) {
        std::string line;
        for (size_t k = i; k < std::min(t.size(), i + per_line); k++) {
            line += (k > i ? separator : "") + std::to_string(t[k]);
        }
        lines.push_back(line + ",");
    }
    return lines;
}

struct Shape {
    long q;                      // the largest magnitude of an activation
    int e_min, e_max;            // the exponents of the tables of the four functions
    int s_min, s_max;            // the exponents of the tables of exp
    int probe_lo, probe_hi;      // outside [min, max] the tables are checked to be constant for these exponents
    int entry_bytes;             // of an entry of the four functions, for the checksum
    size_t per_line;
    const char* separator;
    const char* template_file;
    const char* output_file;
};

void generate(const Shape& s, inja::Environment& env) {
    const long n = 2 * s.q + 1;
    inja::json data;
    std::vector<std::vector<long>> all;
    data["kinds"] = inja::json::array();
    for (int kind = 0; kind < 4; kind++) {
        std::vector<std::vector<long>> tables;
        for (int e = s.e_min; e <= s.e_max; e++) {
            tables.push_back(table(kind, e, s.q));
        }
        // below E_MIN and above E_MAX the table does not change any more; f(0) does not depend on e
        for (int e = s.probe_lo; e < s.probe_hi; e++) {
            if (e < s.e_min) {
                require(table(kind, e, s.q) == tables.front(), std::string(KINDS[kind]) + ": the table changes below E_MIN");
            } else if (e > s.e_max) {
                require(table(kind, e, s.q) == tables.back(), std::string(KINDS[kind]) + ": the table changes above E_MAX");
            }
        }
        inja::json k;
        k["name"] = KINDS[kind];
        k["tables"] = inja::json::array();
        for (size_t i = 0; i < tables.size(); i++) {
            require(tables[i][s.q] == tables[0][s.q], "f(0) depends on the exponent");
            k["tables"].push_back({{"e", s.e_min + static_cast<int>(i)}, {"rows", rows(tables[i], s.per_line, s.separator)}});
            all.push_back(tables[i]);
        }
        data["kinds"].push_back(k);
    }
    std::vector<std::vector<long>> softmax;
    for (int e = s.s_min; e <= s.s_max; e++) {
        softmax.push_back(exp_table(e, n));
    }
    for (int e = s.probe_lo; e < s.probe_hi; e++) {
        if (e < s.s_min) {
            require(exp_table(e, n) == softmax.front(), "the table of exp changes below SOFTMAX_E_MIN");
        } else if (e > s.s_max) {
            require(exp_table(e, n) == softmax.back(), "the table of exp changes above SOFTMAX_E_MAX");
        }
    }
    data["softmax"] = inja::json::array();
    for (size_t i = 0; i < softmax.size(); i++) {
        require(softmax[i][0] == 1l << SOFTMAX_BITS, "exp(0) is not 2^SOFTMAX_BITS");
        for (const long v : softmax[i]) {
            require(0 <= v && v <= 1l << SOFTMAX_BITS, "an entry of exp is out of range");
        }
        data["softmax"].push_back({{"e", s.s_min + static_cast<int>(i)}, {"rows", rows(softmax[i], s.per_line, s.separator)}});
    }
    data["q"] = s.q;
    data["entries"] = n;
    data["e_min"] = s.e_min;
    data["e_max"] = s.e_max;
    data["n_e"] = s.e_max - s.e_min + 1;
    data["n_kinds"] = 4;
    data["checksum"] = hex(fnv(all, s.entry_bytes));
    data["softmax_e_min"] = s.s_min;
    data["softmax_e_max"] = s.s_max;
    data["softmax_n_e"] = s.s_max - s.s_min + 1;
    data["softmax_bits"] = SOFTMAX_BITS;
    data["softmax_checksum"] = hex(fnv(softmax, 2));

    const std::string text = env.render_file(std::string(GEN_TEMPLATES_DIR) + "/" + s.template_file, data);
    const std::string path = std::string(GEN_OUTPUT_DIR) + "/" + s.output_file;
    std::ofstream out(path, std::ios::binary);
    out << text;
    require(out.good(), path + " could not be written");
    std::printf(
        "%s: checksum %s, 4 kinds x %d exponents x %ld entries; softmax %s, %d exponents\n",
        s.output_file,
        data["checksum"].get<std::string>().c_str(),
        s.e_max - s.e_min + 1,
        n,
        data["softmax_checksum"].get<std::string>().c_str(),
        s.s_max - s.s_min + 1);
}

// The tables of the activation exp of one width (`ns`: its namespace, `type`: of an entry), with the check above E_MAX.
inja::json generate_exp(const Shape& s, const char* ns, const char* type) {
    std::vector<std::vector<long>> tables;
    std::vector<long> e_out;
    for (int e = s.e_min; e <= s.e_max; e++) {
        auto [o, t] = exp_activation(e, s.q);
        e_out.push_back(o);
        tables.push_back(std::move(t));
    }
    for (int e = s.e_max + 1; e < s.probe_hi; e++) {
        const auto [o, t] = exp_activation(e, s.q);
        require(o == e_out.back() && t == tables.back(), "exp: the table or the exponent of its output changes above E_MAX");
    }
    inja::json d;
    d["ns"] = ns;
    d["type"] = type;
    d["n_e"] = s.e_max - s.e_min + 1;
    d["entries"] = 2 * s.q + 1;
    // (the entries, then the exponents of the outputs as 4 bytes each)
    d["checksum"] = hex(fnv(tables, s.entry_bytes) ^ fnv({e_out}, 4));
    std::string list;
    for (const long o : e_out) {
        list += (list.empty() ? "" : ", ") + std::to_string(o);
    }
    d["e_out"] = list;
    d["tables"] = inja::json::array();
    for (size_t i = 0; i < tables.size(); i++) {
        d["tables"].push_back({{"e", s.e_min + static_cast<int>(i)}, {"rows", rows(tables[i], s.per_line, s.separator)}});
    }
    std::printf("activation_tables_exp.hpp (%s): checksum %s, exponents of the output %s\n", type, d["checksum"].get<std::string>().c_str(), list.c_str());
    return d;
}

}  // namespace

int main() {
    try {
        inja::Environment env;
        env.set_trim_blocks(true);    // a line that is only a statement leaves no empty line
        env.set_lstrip_blocks(true);
        // the 7-bit activations: every exponent from -40 to 89 is checked
        generate({127, -3, 15, -4, 21, -40, 90, 1, 20, ", ", "activation_tables.hpp.inja", "activation_tables.hpp"}, env);
        // the 10-bit activations (the range checked is narrower: beyond it the argument is the same, and the tables are 8 times larger)
        generate({1023, -3, 21, -4, 24, -12, 40, 2, 40, ",", "activation_tables_wide.hpp.inja", "activation_tables_wide.hpp"}, env);
        // the activation exp, both widths, in a file of its own (the exponents of the other tables)
        inja::json data;
        data["shapes"] = inja::json::array();
        data["shapes"].push_back(generate_exp({127, -3, 15, 0, 0, -40, 90, 1, 20, ", ", "", ""}, "zkml::activation_tables", "int8_t"));
        data["shapes"].push_back(generate_exp({1023, -3, 21, 0, 0, -12, 40, 2, 40, ",", "", ""}, "zkml::activation_tables::wide", "int16_t"));
        const std::string path = std::string(GEN_OUTPUT_DIR) + "/activation_tables_exp.hpp";
        std::ofstream out(path, std::ios::binary);
        out << env.render_file(std::string(GEN_TEMPLATES_DIR) + "/activation_tables_exp.hpp.inja", data);
        require(out.good(), path + " could not be written");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "gen_activation_tables: %s\n", e.what());
        return 1;
    }
    return 0;
}
