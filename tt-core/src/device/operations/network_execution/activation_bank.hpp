// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The lookup tables of the table activations of one network, as the device holds them (host code).
//
// The bank is a UINT8 tensor of `tiles()` tiles. A UInt8 tile is four 16x16 faces of 256 bytes, so a face holds one table: table t is face `t % 4`
// of tile `t / 4`, indexed by the sign-magnitude byte of the requantized value and holding the sign-magnitude byte of the result. An activation that
// depends on the exponent (sigmoid, tanh, swish, gelu, ReLU6) has `N_E` consecutive tables, one per exponent, once per network however many layers use it;
// every leaky ReLU layer has one table of its own (its slope). The softmax has, per exponent, a table of exp with 255 entries of 16 bits (little
// endian), which takes two consecutive faces.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <vector>

#include "common/activation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "device/operations/layer_execution/execute_layer.hpp"
#include "device/operations/network_execution/device/network_layout.hpp"

namespace zkml::prim {

// The limits and the numbering are written down in several places (kernel layout, host, C ABI, Python, Rust): tie the ones C++ can see.
static_assert(zkml::network::softmax_max_n_tiles * 32 == zkml::activation::softmax_max_features, "the two limits of a softmax layer differ");
// what the kernels derive from the activation of a layer (network_layout.hpp, `layer_arg`)
static_assert(
    zkml::network::lut_tables_per_activation == zkml::activation_tables::N_E && zkml::network::lut_tables_softmax == zkml::activation_tables::SOFTMAX_N_E &&
        zkml::network::act_relu == static_cast<uint32_t>(Activation::ReLU) && zkml::network::act_sigmoid == static_cast<uint32_t>(Activation::Sigmoid) &&
        zkml::network::act_tanh == static_cast<uint32_t>(Activation::Tanh) && zkml::network::act_leaky == static_cast<uint32_t>(Activation::LeakyReLU) &&
        zkml::network::act_softmax == static_cast<uint32_t>(Activation::Softmax) && zkml::network::act_relu6 == static_cast<uint32_t>(Activation::ReLU6) &&
        zkml::network::lut_tables_per_activation_wide == zkml::activation_tables::wide::N_E &&
        zkml::network::lut_tables_softmax_wide == zkml::activation_tables::wide::SOFTMAX_N_E,
    "the kernels' view of the activations differs from the host's");
static_assert(
    static_cast<uint32_t>(Activation::None) == 0 && static_cast<uint32_t>(Activation::ReLU) == 1 && static_cast<uint32_t>(Activation::Sigmoid) == 2 &&
        static_cast<uint32_t>(Activation::Tanh) == 3 && static_cast<uint32_t>(Activation::Swish) == 4 && static_cast<uint32_t>(Activation::Gelu) == 5 &&
        static_cast<uint32_t>(Activation::LeakyReLU) == 6 && static_cast<uint32_t>(Activation::Softmax) == 7 && static_cast<uint32_t>(Activation::ReLU6) == 8,
    "the activation ids are part of the C ABI and of the proofs");

/// The table activation of `a`, if it is one.
inline std::optional<zkml::activation::Lut> lut_of(Activation a) {
    using zkml::activation::Lut;
    switch (a) {
        case Activation::Sigmoid: return Lut::Sigmoid;
        case Activation::Tanh: return Lut::Tanh;
        case Activation::Swish: return Lut::Swish;
        case Activation::Gelu: return Lut::Gelu;
        case Activation::LeakyReLU: return Lut::Leaky;
        case Activation::Softmax: return Lut::Softmax;
        case Activation::ReLU6: return Lut::Relu6;
        case Activation::Sqrt: return Lut::Sqrt;
        case Activation::Rsqrt: return Lut::Rsqrt;
        case Activation::Exp: return Lut::Exp;
        case Activation::Pow2:
        case Activation::Pow3:
        case Activation::Pow4:
        case Activation::Pow5: return Lut::Pow;
        default: return std::nullopt;
    }
}

/// The exponent of a power activation (2 .. 5); 0 for the others.
inline uint32_t power_of(Activation a) {
    return zkml::network::act_is_pow(static_cast<uint32_t>(a)) ? static_cast<uint32_t>(a) - zkml::network::act_pow_base : 0u;
}
static_assert(
    zkml::network::act_sqrt == static_cast<uint32_t>(Activation::Sqrt) && zkml::network::act_rsqrt == static_cast<uint32_t>(Activation::Rsqrt) &&
        zkml::network::act_exp == static_cast<uint32_t>(Activation::Exp) && zkml::network::act_pow2 == static_cast<uint32_t>(Activation::Pow2) &&
        zkml::network::act_pow5 == static_cast<uint32_t>(Activation::Pow5) && zkml::network::lut_e_min == zkml::activation_tables::E_MIN &&
        zkml::network::lut_e_min == zkml::activation_tables::wide::E_MIN,
    "the kernels' view of the activations differs from the host's");
// (the exponents of the outputs of exp that the kernels have are the generated ones)
static_assert(std::equal(std::begin(zkml::network::exp_e_out_narrow), std::end(zkml::network::exp_e_out_narrow), std::begin(zkml::activation_tables::EXP_E_OUT)));
static_assert(std::equal(std::begin(zkml::network::exp_e_out_wide), std::end(zkml::network::exp_e_out_wide), std::begin(zkml::activation_tables::wide::EXP_E_OUT)));
static_assert(sizeof(zkml::network::exp_e_out_narrow) == sizeof(zkml::activation_tables::EXP_E_OUT) && sizeof(zkml::network::exp_e_out_wide) == sizeof(zkml::activation_tables::wide::EXP_E_OUT));

/// Where the tables of every layer are in the bank. It depends on the activations only (not on the slopes), so it is part of the program.
struct LutLayout {
    std::vector<uint32_t> base;   // per layer: its first table, or `network::no_lut`
    std::vector<uint32_t> count;  // per layer: its number of tables (one per exponent, or 1)
    std::vector<uint32_t> fixed;  // per layer: 1 if its output has the fixed exponent 7
    std::vector<uint32_t> softmax;  // per layer: 1 for a softmax (its tables are two faces each)
    uint32_t tables = 0;            // faces of the bank (wide: tables of four tiles)
    bool wide = false;              // the tables of the 10-bit activations

    uint32_t tiles() const {
        return wide ? tables * zkml::network::lut_tiles_per_table_wide : (tables + zkml::network::luts_per_tile - 1) / zkml::network::luts_per_tile;
    }

    static LutLayout make(const std::vector<Activation>& activations, bool wide = false) {
        LutLayout p;
        p.wide = wide;
        std::vector<uint32_t> shared(zkml::network::act_codes, zkml::network::no_lut);  // by the activation, as the kernels do (`LutCursor`)
        for (const Activation a : activations) {
            const auto lut = lut_of(a);
            if (!lut) {
                p.base.push_back(zkml::network::no_lut);
                p.count.push_back(0);
                p.fixed.push_back(0);
                p.softmax.push_back(0);
                continue;
            }
            const bool softmax = *lut == zkml::activation::Lut::Softmax;
            const uint32_t count = wide ? zkml::activation::tables_of_wide(*lut) : zkml::activation::tables_of(*lut);
            const uint32_t n = count * (softmax && !wide ? 2u : 1u);  // faces (wide: tables)
            uint32_t base = p.tables;
            if (*lut == zkml::activation::Lut::Leaky) {
                p.tables += n;
            } else if (shared[static_cast<uint32_t>(a)] != zkml::network::no_lut) {
                base = shared[static_cast<uint32_t>(a)];
            } else {
                shared[static_cast<uint32_t>(a)] = base;
                p.tables += n;
            }
            p.base.push_back(base);
            p.count.push_back(count);
            p.fixed.push_back(zkml::activation::has_fixed_exponent(*lut) ? 1u : 0u);
            p.softmax.push_back(softmax ? 1u : 0u);
        }
        return p;
    }
};

/// The bank as the row-major values of a UINT8 tensor `[32 * tiles, 32]` whose tiles, on the device, are the tables face by face. `slopes[l]` is
/// used for the leaky ReLU layers only (`slopes` may be shorter than the layers if no later layer is one).
/// `wide`: the bank of the 10-bit activations: table t is the tiles 4t .. 4t + 3, its 4096 bytes face after face (2048 little-endian 16-bit
/// entries: for a table activation indexed by the sign and the magnitude of the value and holding the device's datum of the result, for
/// the softmax the 2047 entries of the table of exp).
inline std::vector<uint8_t> activation_bank_values(const std::vector<Activation>& activations, const std::vector<float>& slopes, bool wide = false) {
    const LutLayout layout = LutLayout::make(activations, wide);
    std::vector<uint8_t> values(static_cast<size_t>(layout.tiles()) * 32 * 32, 0);
    if (wide) {
        // byte `b` of the bank as the device sees it (tile after tile, face after face) is this element of the row-major tensor
        auto put16 = [&](uint32_t table, const std::vector<uint16_t>& entries) {
            for (uint32_t i = 0; i < entries.size(); i++) {
                for (uint32_t half = 0; half < 2; half++) {
                    const uint32_t b = table * zkml::network::lut_bytes_wide + 2 * i + half;
                    const uint32_t tile = b / 1024, face = (b / 256) % 4, in_face = b % 256;
                    const uint32_t row = (face / 2) * 16 + in_face / 16, col = (face % 2) * 16 + in_face % 16;
                    values[(static_cast<size_t>(tile) * 32 + row) * 32 + col] = static_cast<uint8_t>(entries[i] >> (8 * half));
                }
            }
        };
        std::vector<bool> done(layout.tables, false);
        for (size_t l = 0; l < activations.size(); l++) {
            const auto lut = lut_of(activations[l]);
            if (!lut || done[layout.base[l]]) {
                continue;
            }
            float slope = 0.0f;
            if (*lut == zkml::activation::Lut::Leaky) {
                if (l >= slopes.size()) {
                    throw std::invalid_argument("execute_network: a leaky ReLU layer needs its slope");
                }
                slope = slopes[l];
            } else if (*lut == zkml::activation::Lut::Pow) {
                slope = static_cast<float>(power_of(activations[l]));  // (the parameter of the table: the exponent of the power)
            }
            for (uint32_t e = 0; e < layout.count[l]; e++) {
                if (*lut == zkml::activation::Lut::Softmax) {
                    const uint16_t* t = zkml::activation_tables::wide::SOFTMAX_TABLES[e];
                    put16(layout.base[l] + e, std::vector<uint16_t>(t, t + zkml::activation::wide_entries));
                } else {
                    put16(layout.base[l] + e, zkml::activation::device_table_wide(zkml::activation::table_wide(*lut, e, slope)));
                }
                done[layout.base[l] + e] = true;
            }
        }
        return values;
    }
    auto put = [&](uint32_t t, const std::array<uint8_t, 256>& lut) {
        const uint32_t tile = t / 4, face = t % 4;
        for (uint32_t i = 0; i < 256; i++) {
            const uint32_t row = (face / 2) * 16 + i / 16, col = (face % 2) * 16 + i % 16;
            values[(static_cast<size_t>(tile) * 32 + row) * 32 + col] = lut[i];
        }
    };
    std::vector<bool> done(layout.tables, false);
    for (size_t l = 0; l < activations.size(); l++) {
        const auto lut = lut_of(activations[l]);
        if (!lut || done[layout.base[l]]) {
            continue;
        }
        if (*lut == zkml::activation::Lut::Softmax) {
            // the table of exp of exponent e: 255 little-endian 16-bit entries in the faces base + 2e and base + 2e + 1
            for (uint32_t e = 0; e < layout.count[l]; e++) {
                std::array<uint8_t, 256> lo{}, hi{};
                for (uint32_t d = 0; d < 255; d++) {
                    const uint16_t v = zkml::activation_tables::SOFTMAX_TABLES[e][d];
                    auto& face = d < 128 ? lo : hi;
                    face[(2 * d) % 256] = static_cast<uint8_t>(v & 0xff);
                    face[(2 * d) % 256 + 1] = static_cast<uint8_t>(v >> 8);
                }
                put(layout.base[l] + 2 * e, lo);
                put(layout.base[l] + 2 * e + 1, hi);
                done[layout.base[l] + 2 * e] = done[layout.base[l] + 2 * e + 1] = true;
            }
            continue;
        }
        float slope = 0.0f;
        if (*lut == zkml::activation::Lut::Leaky) {
            if (l >= slopes.size()) {
                throw std::invalid_argument("execute_network: a leaky ReLU layer needs its slope");
            }
            slope = slopes[l];
        } else if (*lut == zkml::activation::Lut::Pow) {
            slope = static_cast<float>(power_of(activations[l]));
        }
        for (uint32_t e = 0; e < layout.count[l]; e++) {
            put(layout.base[l] + e, zkml::activation::sign_magnitude_table(zkml::activation::table(*lut, e, slope)));
            done[layout.base[l] + e] = true;
        }
    }
    return values;
}

/// The bank on the device together with what it was built for, so that it cannot be used for other activations or slopes by mistake.
struct ActivationBank {
    ttnn::Tensor tensor;
    std::vector<Activation> activations;
    std::vector<uint32_t> slope_bits;  // per layer: the bits of the slope of a leaky ReLU, 0 for the other layers
    uint32_t activation_bits = 7;      // the bits of magnitude of the activations the tables are for (7 or 10)

    /// The slope bits `activation_bank_values` uses for these layers.
    static std::vector<uint32_t> bits_of(const std::vector<Activation>& activations, const std::vector<float>& slopes) {
        std::vector<uint32_t> bits(activations.size(), 0);
        for (size_t l = 0; l < activations.size(); l++) {
            if (activations[l] == Activation::LeakyReLU && l < slopes.size()) {
                std::memcpy(&bits[l], &slopes[l], sizeof(uint32_t));
            }
        }
        return bits;
    }

    bool matches(const std::vector<Activation>& acts, const std::vector<float>& slopes, uint32_t bits = 7) const {
        return activations == acts && slope_bits == bits_of(acts, slopes) && activation_bits == bits;
    }
};

}  // namespace zkml::prim
