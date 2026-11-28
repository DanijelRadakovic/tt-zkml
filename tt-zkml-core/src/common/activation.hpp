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

/// The table activations, in the order of `activation_tables::TABLES`; `Leaky` has no generated table.
enum class Lut : uint32_t { Sigmoid = 0, Tanh = 1, Swish = 2, Gelu = 3, Leaky = 4 };

/// Sigmoid and Tanh produce values at the fixed exponent 7; the others keep the exponent of their input.
constexpr int32_t fixed_output_exponent = 7;
constexpr bool has_fixed_exponent(Lut k) { return k == Lut::Sigmoid || k == Lut::Tanh; }
/// Number of tables of an activation: one per exponent, or one.
constexpr uint32_t tables_of(Lut k) { return k == Lut::Leaky ? 1u : activation_tables::N_E; }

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
