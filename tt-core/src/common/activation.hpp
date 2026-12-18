// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The activation functions of a quantized layer that are lookup tables on its int8 output (host code: plain integers, no device calls).
//
// A layer computes `r = requantize(acc)`, an int8 value that stands for the real `x = r * 2^-e` with `e = e_in + kw + ko` (the exponent of the
// layer's input, of its weights and of the requantization). A table activation replaces r by `T[r]`:
//
//     Sigmoid    T[r] = min(127, RNE(128 * sigmoid(x)))        the output has exponent 7 (it stands for T[r] / 128)
//     Tanh       T[r] = clamp(RNE(128 * tanh(x)), -127, 127)   the output has exponent 7
//     Swish      T[r] = RNE(r * sigmoid(x))                    the output keeps the exponent e
//     Gelu       T[r] = RNE(r * (1 + tanh(0.7978845608 * x * (1 + 0.044715 * x^2))) / 2)     keeps e (the tanh form of luminal / LuminAIR)
//     LeakyReLU  T[r] = r for r >= 0, -RNE(|r| * slope) otherwise                            keeps e; does not depend on e
//     ReLU6      T[r] = 0 for r <= 0, min(r, RNE(6 * 2^e)) otherwise                         keeps e (`relu6_level`)
//
// Four functions whose output has an exponent that follows from e (b: the bits of the activations, Q = 2^b - 1):
//
//     sqrt       T[r] = RNE(sqrt(r * 2^(b-1-i))) for r > 0, 0 otherwise                      floor((e + b - 1) / 2); i its parity
//     rsqrt      T[r] = RNE(sqrt(2^(2b-1-i) / r)) for r > 0, Q for 0, 0 for r < 0            floor((2b - 1 - e) / 2); i its parity
//     exp        T[r] = RNE(exp(r * 2^-e) * 2^e')   (generated: activation_tables_exp.hpp)   e' = EXP_E_OUT[e - E_MIN]
//     x^p        T[r] = RNE(r^p / 2^((p-1) b)) with the sign of r^p, p = 2 .. 5              p e - (p - 1) b
//
// The first four depend on e: their tables are generated once with exact arithmetic (activation_tables.hpp, by bin/gen_activation_tables)
// for e in [E_MIN, E_MAX]; outside that range the tables do not change, so e is clamped. The leaky ReLU is computed here in integers from the bits
// of the slope, and the ReLU6 from its level at the exponent, for the same exponents as the generated tables. The same numbers are in the Rust crate (the circuit proves `out = T[r]` with them).

#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "common/activation_tables.hpp"
#include "common/activation_tables_exp.hpp"
#include "common/activation_tables_wide.hpp"

namespace zkml::activation {

//
// The softmax is not a table on one value but a function of a row of the batch, r_0 .. r_{N-1} (N <= 1024). With m = max_j r_j and d_j = m - r_j:
//
//     E_j = SOFTMAX_TABLES[e][d_j] = RNE(4096 * exp(-d_j * 2^-e))       (the table of exp for the exponent e, clamped to its own range)
//     S = sum_j E_j,    out_j = min(127, floor((256 * E_j + S) / (2 * S)))    (128 * E_j / S rounded half up; the output has exponent 7)
//
// in integers: the same on the device (`act_lut.hpp`), here (`softmax_row`) and in the circuit. The output has 7 bits: a probability below
// 1/256 is 0, so a flat row of more than 256 features is all zeros, and a lone maximum gives 127 (not 128).

/// The table activations, in the order of `activation_tables::TABLES`; `Leaky` has no generated table, `Softmax` its own tables of exp.
enum class Lut : uint32_t { Sigmoid = 0, Tanh = 1, Swish = 2, Gelu = 3, Leaky = 4, Softmax = 5, Relu6 = 6, Sqrt = 7, Rsqrt = 8, Exp = 9, Pow = 10 };
/// The number of `Lut` values.
constexpr uint32_t lut_kinds = 11;

/// The largest number of features of a softmax layer: the sum of the row, at most 1024 * 4096 = 2^22, keeps every product of the division (in the
/// circuit, a field of 31 bits) below the modulus.
constexpr uint32_t softmax_max_features = 1024;

/// Sigmoid and Tanh produce values at the fixed exponent 7; the others keep the exponent of their input.
constexpr int32_t fixed_output_exponent = 7;
constexpr bool has_fixed_exponent(Lut k) { return k == Lut::Sigmoid || k == Lut::Tanh || k == Lut::Softmax; }
/// Number of tables of an activation: one per exponent, or one.
constexpr uint32_t tables_of(Lut k) {
    return k == Lut::Leaky || k == Lut::Pow ? 1u : k == Lut::Sqrt || k == Lut::Rsqrt ? 2u : (k == Lut::Softmax ? activation_tables::SOFTMAX_N_E : activation_tables::N_E);
}
static_assert(sizeof(activation_tables::EXP_TABLES) / sizeof(activation_tables::EXP_TABLES[0]) == activation_tables::N_E, "exp has a table per exponent of the others");
static_assert(sizeof(activation_tables::wide::EXP_TABLES) / sizeof(activation_tables::wide::EXP_TABLES[0]) == activation_tables::wide::N_E);

/// RNE(sqrt(num / den)), exactly (den > 0): the integer part of the root, one more above its half step
/// (4 num > (2y + 1)^2 den), and on the half step itself the even one.
constexpr int32_t round_sqrt(uint64_t num, uint64_t den) {
    uint64_t y = 0;
    while ((y + 1) * (y + 1) * den <= num) {
        y++;
    }
    const uint64_t lhs = 4 * num, rhs = (2 * y + 1) * (2 * y + 1) * den;
    return static_cast<int32_t>(lhs > rhs || (lhs == rhs && (y & 1)) ? y + 1 : y);
}
/// The entries of sqrt, 1 / sqrt and a power for activations of `bits` bits (`index`: the parity that decides a root).
constexpr int32_t sqrt_entry(int32_t r, uint32_t index, uint32_t bits) { return r <= 0 ? 0 : round_sqrt(static_cast<uint64_t>(r) << (bits - 1 - index), 1); }
constexpr int32_t rsqrt_entry(int32_t r, uint32_t index, uint32_t bits) {
    return r == 0 ? (1 << bits) - 1 : (r < 0 ? 0 : round_sqrt(uint64_t{1} << (2 * bits - 1 - index), static_cast<uint64_t>(r)));
}
constexpr int32_t pow_entry(int32_t r, uint32_t p, uint32_t bits) {
    uint64_t mag = 1;
    for (uint32_t i = 0; i < p; i++) {
        mag *= static_cast<uint64_t>(r < 0 ? -r : r);
    }
    const uint32_t s = (p - 1) * bits;
    const int32_t q = static_cast<int32_t>((mag + (uint64_t{1} << (s - 1)) - 1 + ((mag >> s) & 1)) >> s);
    return r < 0 && (p & 1) ? -q : q;
}
static_assert(sqrt_entry(49, 0, 7) == 56 && rsqrt_entry(4, 1, 7) == 32 && pow_entry(-100, 3, 7) == -61 && pow_entry(100, 2, 7) == 78 && round_sqrt(1, 4) == 0 && round_sqrt(9, 4) == 2);
/// The exponent of a power is 2 .. 5.
constexpr bool valid_power(uint32_t p) { return p >= 2 && p <= 5; }

/// The index of the softmax's table of exp for the exponent e (clamped to its generated range).
constexpr uint32_t softmax_exponent_index(int64_t e) {
    const int64_t lo = activation_tables::SOFTMAX_E_MIN, hi = activation_tables::SOFTMAX_E_MAX;
    return static_cast<uint32_t>((e < lo ? lo : (e > hi ? hi : e)) - lo);
}

/// The softmax of one row of requantized values (each in [-127, 127]) with the table of exp `e_index`: values in [0, 127].
inline std::vector<int32_t> softmax_row(const int32_t* r, size_t n, uint32_t e_index) {
    const uint16_t* t = activation_tables::SOFTMAX_TABLES[e_index];
    int32_t m = -127;
    for (size_t j = 0; j < n; j++) {
        m = r[j] > m ? r[j] : m;
    }
    uint32_t sum = 0;
    for (size_t j = 0; j < n; j++) {
        sum += t[m - r[j]];
    }
    std::vector<int32_t> out(n);
    for (size_t j = 0; j < n; j++) {
        const uint32_t q = (256u * t[m - r[j]] + sum) / (2u * sum);
        out[j] = static_cast<int32_t>(q > 127 ? 127 : q);
    }
    return out;
}

/// The index of the table for the exponent e (clamped to the generated range).
constexpr uint32_t exponent_index(int64_t e) {
    const int64_t lo = activation_tables::E_MIN, hi = activation_tables::E_MAX;
    return static_cast<uint32_t>((e < lo ? lo : (e > hi ? hi : e)) - lo);
}

/// The level of a ReLU6 at the exponent e: the value 6 in units of 2^-e, RNE(6 * 2^e) (3 at -1, 2 at -2, 1 at -3, 0 below; 6 * 2^e from 0
/// on). The table of an exponent outside the generated range is that of the nearest one in it, as for every table activation.
constexpr int32_t relu6_level(int64_t e) {
    if (e >= 0) {
        return e >= 24 ? INT32_MAX : static_cast<int32_t>(6u << e);
    }
    const uint32_t s = static_cast<uint32_t>(-e > 32 ? 32 : -e);
    const uint64_t v = 6;
    return static_cast<int32_t>((v + (uint64_t{1} << (s - 1)) - 1 + ((v >> s) & 1)) >> s);
}
static_assert(relu6_level(-4) == 0 && relu6_level(-3) == 1 && relu6_level(-2) == 2 && relu6_level(-1) == 3 && relu6_level(0) == 6 && relu6_level(4) == 96);
/// The ReLU6 of the requantized value r at the level `level`.
constexpr int32_t relu6(int32_t r, int32_t level) { return r <= 0 ? 0 : (r < level ? r : level); }

/// The slope of a leaky ReLU must be a finite float in [0, 1] (so that the result fits the int8 of its input).
/// `-0.0` is refused: it would be a second spelling of the slope 0.
inline bool valid_slope(float slope) { return slope >= 0.0f && slope <= 1.0f && !std::signbit(slope); }

/// `-RNE(mag * slope)` computed exactly: slope = m * 2^(ep - 150) with the 24-bit significand m.
inline int32_t leaky_negative(uint32_t mag, float slope) {
    uint32_t bits;
    std::memcpy(&bits, &slope, sizeof bits);
    const uint32_t exp = (bits >> 23) & 0xff, frac = bits & 0x007fffffu;
    const uint64_t m = exp == 0 ? frac : (frac | 0x00800000u);
    const uint32_t sh = 150 - (exp == 0 ? 1 : exp);  // >= 23 for slope <= 1
    if (sh >= 63) {
        return 0;
    }
    const uint64_t v = static_cast<uint64_t>(mag) * m;
    const uint64_t q = (v + (uint64_t{1} << (sh - 1)) - 1 + ((v >> sh) & 1)) >> sh;
    return -static_cast<int32_t>(q);
}

/// The table of one activation at one exponent index: `T[r + 127]`, r in [-127, 127].
inline std::array<int8_t, 255> table(Lut kind, uint32_t e_index, float slope) {
    std::array<int8_t, 255> t{};
    if (kind == Lut::Softmax) {
        throw std::invalid_argument("the softmax is not a table on one value");
    }
    if (kind == Lut::Leaky) {
        if (!valid_slope(slope)) {
            throw std::invalid_argument("the slope of a leaky ReLU must be in [0, 1]");
        }
        for (int32_t r = -127; r <= 127; r++) {
            t[r + 127] = static_cast<int8_t>(r >= 0 ? r : leaky_negative(static_cast<uint32_t>(-r), slope));
        }
    } else if (kind == Lut::Relu6) {
        const int32_t level = relu6_level(int64_t{activation_tables::E_MIN} + e_index);
        for (int32_t r = -127; r <= 127; r++) {
            t[r + 127] = static_cast<int8_t>(relu6(r, level));
        }
    } else if (kind == Lut::Sqrt || kind == Lut::Rsqrt || kind == Lut::Pow) {
        // (`slope`: the exponent of a power)
        const uint32_t p = static_cast<uint32_t>(slope);
        if (e_index > 1) {
            throw std::invalid_argument("a square root has two tables, a power one");
        }
        if (kind == Lut::Pow && !valid_power(p)) {
            throw std::invalid_argument("the exponent of a power is 2 .. 5");
        }
        for (int32_t r = -127; r <= 127; r++) {
            t[r + 127] = static_cast<int8_t>(kind == Lut::Sqrt ? sqrt_entry(r, e_index, 7) : kind == Lut::Rsqrt ? rsqrt_entry(r, e_index, 7) : pow_entry(r, p, 7));
        }
    } else if (kind == Lut::Exp) {
        std::memcpy(t.data(), activation_tables::EXP_TABLES[e_index], 255);
    } else {
        std::memcpy(t.data(), activation_tables::TABLES[static_cast<uint32_t>(kind)][e_index], 255);
    }
    return t;
}

/// The table as the device uses it: indexed by the sign-magnitude byte of r (bit 7 = sign; 0x80 is -0), holding sign-magnitude bytes.
inline std::array<uint8_t, 256> sign_magnitude_table(const std::array<int8_t, 255>& t) {
    std::array<uint8_t, 256> lut{};
    for (uint32_t b = 0; b < 256; b++) {
        const int32_t mag = b & 0x7f;
        const int32_t v = t[((b & 0x80) ? -mag : mag) + 127];
        lut[b] = static_cast<uint8_t>(v < 0 ? (0x80 | -v) : v);
    }
    return lut;
}

// ---- the 10-bit activations ("wide": r in [-1023, 1023]; common/activation_tables_wide.hpp) ----
//
// The same definitions on the wider values: sigmoid and tanh in units of 1/1024 (the output has exponent 10), clamped to +-1023; swish, gelu
// and the leaky ReLU keep the exponent; the softmax is out_j = min(1023, floor((2048 * E_j + S) / (2 * S))) with the table of exp of d_j in
// [0, 2046] (the output has exponent 10: a probability below 1/2048 is 0).

/// The exponent of the output of sigmoid, tanh and softmax: the bits of magnitude of the activations.
constexpr int32_t fixed_exponent_of(uint32_t activation_bits) { return activation_bits == 10 ? 10 : fixed_output_exponent; }
constexpr uint32_t wide_entries = activation_tables::wide::ENTRIES;  // 2047: r + 1023
constexpr uint32_t tables_of_wide(Lut k) {
    return k == Lut::Leaky || k == Lut::Pow ? 1u
           : k == Lut::Sqrt || k == Lut::Rsqrt ? 2u
           : (k == Lut::Softmax ? activation_tables::wide::SOFTMAX_N_E : activation_tables::wide::N_E);
}
constexpr uint32_t exponent_index_wide(int64_t e) {
    const int64_t lo = activation_tables::wide::E_MIN, hi = activation_tables::wide::E_MAX;
    return static_cast<uint32_t>((e < lo ? lo : (e > hi ? hi : e)) - lo);
}
constexpr uint32_t softmax_exponent_index_wide(int64_t e) {
    const int64_t lo = activation_tables::wide::SOFTMAX_E_MIN, hi = activation_tables::wide::SOFTMAX_E_MAX;
    return static_cast<uint32_t>((e < lo ? lo : (e > hi ? hi : e)) - lo);
}

/// The softmax of one row of requantized values (each in [-1023, 1023]) with the wide table of exp `e_index`: values in [0, 1023].
inline std::vector<int32_t> softmax_row_wide(const int32_t* r, size_t n, uint32_t e_index) {
    const uint16_t* t = activation_tables::wide::SOFTMAX_TABLES[e_index];
    int32_t m = -1023;
    for (size_t j = 0; j < n; j++) {
        m = r[j] > m ? r[j] : m;
    }
    uint32_t sum = 0;
    for (size_t j = 0; j < n; j++) {
        sum += t[m - r[j]];
    }
    std::vector<int32_t> out(n);
    for (size_t j = 0; j < n; j++) {
        const uint32_t q = (2048u * t[m - r[j]] + sum) / (2u * sum);
        out[j] = static_cast<int32_t>(q > 1023 ? 1023 : q);
    }
    return out;
}

/// The wide table of one activation at one exponent index: `T[r + 1023]`, r in [-1023, 1023].
inline std::vector<int16_t> table_wide(Lut kind, uint32_t e_index, float slope) {
    std::vector<int16_t> t(wide_entries);
    if (kind == Lut::Softmax) {
        throw std::invalid_argument("the softmax is not a table on one value");
    }
    if (kind == Lut::Leaky) {
        if (!valid_slope(slope)) {
            throw std::invalid_argument("the slope of a leaky ReLU must be in [0, 1]");
        }
        for (int32_t r = -1023; r <= 1023; r++) {
            t[r + 1023] = static_cast<int16_t>(r >= 0 ? r : leaky_negative(static_cast<uint32_t>(-r), slope));
        }
    } else if (kind == Lut::Relu6) {
        const int32_t level = relu6_level(int64_t{activation_tables::wide::E_MIN} + e_index);
        for (int32_t r = -1023; r <= 1023; r++) {
            t[r + 1023] = static_cast<int16_t>(relu6(r, level));
        }
    } else if (kind == Lut::Sqrt || kind == Lut::Rsqrt || kind == Lut::Pow) {
        const uint32_t p = static_cast<uint32_t>(slope);
        if (e_index > 1) {
            throw std::invalid_argument("a square root has two tables, a power one");
        }
        if (kind == Lut::Pow && !valid_power(p)) {
            throw std::invalid_argument("the exponent of a power is 2 .. 5");
        }
        for (int32_t r = -1023; r <= 1023; r++) {
            t[r + 1023] = static_cast<int16_t>(kind == Lut::Sqrt ? sqrt_entry(r, e_index, 10) : kind == Lut::Rsqrt ? rsqrt_entry(r, e_index, 10) : pow_entry(r, p, 10));
        }
    } else if (kind == Lut::Exp) {
        std::memcpy(t.data(), activation_tables::wide::EXP_TABLES[e_index], wide_entries * sizeof(int16_t));
    } else {
        std::memcpy(t.data(), activation_tables::wide::TABLES[static_cast<uint32_t>(kind)][e_index], wide_entries * sizeof(int16_t));
    }
    return t;
}

/// A wide value as the device holds it in a 16-bit tile: the FPU's integer type, bit 15 the sign, bits 10..14 the raw exponent 16, bits
/// 0..9 the magnitude; zero is 0.
constexpr uint16_t wide_datum(int32_t v) {
    return v == 0 ? uint16_t{0} : static_cast<uint16_t>((v < 0 ? 0x8000u : 0u) | 0x4000u | static_cast<uint32_t>(v < 0 ? -v : v));
}
/// The index of a wide datum in a device table: the sign and the magnitude (0 ..= 2047).
constexpr uint32_t wide_index(uint16_t datum) { return ((datum >> 15) << 10) | (datum & 0x3ffu); }

/// The wide table as the device uses it: 2048 entries indexed by `wide_index` of the datum of r, holding the datum of the result.
inline std::vector<uint16_t> device_table_wide(const std::vector<int16_t>& t) {
    std::vector<uint16_t> lut(2048);
    for (uint32_t i = 0; i < 2048; i++) {
        const int32_t mag = i & 0x3ff;
        lut[i] = wide_datum(t[((i >> 10) ? -mag : mag) + 1023]);
    }
    return lut;
}

/// FNV-1a 64 of 16-bit values, little endian.
inline uint64_t fnv16(uint64_t h, uint16_t v) {
    h = (h ^ (v & 0xff)) * 0x100000001B3ull;
    return (h ^ (v >> 8)) * 0x100000001B3ull;
}
/// Equal to `activation_tables::wide::CHECKSUM` / `SOFTMAX_CHECKSUM`.
inline uint64_t checksum_wide() {
    uint64_t h = 0xCBF29CE484222325ull;
    for (const auto& kind : activation_tables::wide::TABLES) {
        for (const auto& t : kind) {
            for (const int16_t v : t) {
                h = fnv16(h, static_cast<uint16_t>(v));
            }
        }
    }
    return h;
}
inline uint64_t softmax_checksum_wide() {
    uint64_t h = 0xCBF29CE484222325ull;
    for (const auto& t : activation_tables::wide::SOFTMAX_TABLES) {
        for (const uint16_t v : t) {
            h = fnv16(h, v);
        }
    }
    return h;
}

/// FNV-1a 64 of the softmax's tables of exp, as little-endian 16-bit values (equal to `activation_tables::SOFTMAX_CHECKSUM`).
inline uint64_t softmax_checksum() {
    uint64_t h = 0xCBF29CE484222325ull;
    for (const auto& t : activation_tables::SOFTMAX_TABLES) {
        for (const uint16_t v : t) {
            h = (h ^ (v & 0xff)) * 0x100000001B3ull;
            h = (h ^ (v >> 8)) * 0x100000001B3ull;
        }
    }
    return h;
}

/// FNV-1a 64 of the generated tables (equal to `activation_tables::CHECKSUM`, which the Rust crate also checks).
inline uint64_t checksum() {
    uint64_t h = 0xCBF29CE484222325ull;
    for (const auto& kind : activation_tables::TABLES) {
        for (const auto& t : kind) {
            for (const int8_t v : t) {
                h = (h ^ static_cast<uint8_t>(v)) * 0x100000001B3ull;
            }
        }
    }
    return h;
}

}  // namespace zkml::activation
