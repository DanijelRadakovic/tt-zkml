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
//
// The first four depend on e: their tables are generated once with exact arithmetic (activation_tables.hpp, by scripts/gen_activation_tables.py)
// for e in [E_MIN, E_MAX]; outside that range the tables do not change, so e is clamped. The leaky ReLU is computed here in integers from the bits
// of the slope. The same numbers are in the Rust crate (the circuit proves `out = T[r]` with them).

#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "common/activation_tables.hpp"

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
enum class Lut : uint32_t { Sigmoid = 0, Tanh = 1, Swish = 2, Gelu = 3, Leaky = 4, Softmax = 5 };

/// The largest number of features of a softmax layer: the sum of the row, at most 1024 * 4096 = 2^22, keeps every product of the division (in the
/// circuit, a field of 31 bits) below the modulus.
constexpr uint32_t softmax_max_features = 1024;

/// Sigmoid and Tanh produce values at the fixed exponent 7; the others keep the exponent of their input.
constexpr int32_t fixed_output_exponent = 7;
constexpr bool has_fixed_exponent(Lut k) { return k == Lut::Sigmoid || k == Lut::Tanh || k == Lut::Softmax; }
/// Number of tables of an activation: one per exponent, or one.
constexpr uint32_t tables_of(Lut k) {
    return k == Lut::Leaky ? 1u : (k == Lut::Softmax ? activation_tables::SOFTMAX_N_E : activation_tables::N_E);
}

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
