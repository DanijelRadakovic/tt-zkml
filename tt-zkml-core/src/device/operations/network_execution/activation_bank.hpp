// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The lookup tables of the table activations of one network, as the device holds them (host code).
//
// The bank is a UINT8 tensor of `tiles()` tiles. A UInt8 tile is four 16x16 faces of 256 bytes, so a face holds one table: table t is face `t % 4`
// of tile `t / 4`, indexed by the sign-magnitude byte of the requantized value and holding the sign-magnitude byte of the result. An activation that
// depends on the exponent (sigmoid, tanh, swish, gelu) has `N_E` consecutive tables, one per exponent, once per network however many layers use it;
// every leaky ReLU layer has one table of its own (its slope).

#pragma once

#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

#include "common/activation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "device/operations/layer_execution/execute_layer.hpp"
#include "device/operations/network_execution/device/network_layout.hpp"

namespace zkml::prim {

/// The table activation of `a`, if it is one.
inline std::optional<zkml::activation::Lut> lut_of(Activation a) {
    using zkml::activation::Lut;
    switch (a) {
        case Activation::Sigmoid: return Lut::Sigmoid;
        case Activation::Tanh: return Lut::Tanh;
        case Activation::Swish: return Lut::Swish;
        case Activation::Gelu: return Lut::Gelu;
        case Activation::LeakyReLU: return Lut::Leaky;
        default: return std::nullopt;
    }
}

/// Where the tables of every layer are in the bank. It depends on the activations only (not on the slopes), so it is part of the program.
struct LutLayout {
    std::vector<uint32_t> base;   // per layer: its first table, or `network::no_lut`
    std::vector<uint32_t> count;  // per layer: its number of tables (one per exponent, or 1)
    std::vector<uint32_t> fixed;  // per layer: 1 if its output has the fixed exponent 7
    uint32_t tables = 0;

    uint32_t tiles() const { return (tables + zkml::network::luts_per_tile - 1) / zkml::network::luts_per_tile; }

    static LutLayout make(const std::vector<Activation>& activations) {
        LutLayout p;
        std::vector<uint32_t> shared(zkml::activation_tables::N_KINDS, zkml::network::no_lut);
        for (const Activation a : activations) {
            const auto lut = lut_of(a);
            if (!lut) {
                p.base.push_back(zkml::network::no_lut);
                p.count.push_back(0);
                p.fixed.push_back(0);
                continue;
            }
            const uint32_t n = zkml::activation::tables_of(*lut);
            uint32_t base = p.tables;
            if (*lut == zkml::activation::Lut::Leaky) {
                p.tables += n;
            } else if (shared[static_cast<uint32_t>(*lut)] != zkml::network::no_lut) {
                base = shared[static_cast<uint32_t>(*lut)];
            } else {
                shared[static_cast<uint32_t>(*lut)] = base;
                p.tables += n;
            }
            p.base.push_back(base);
            p.count.push_back(n);
            p.fixed.push_back(zkml::activation::has_fixed_exponent(*lut) ? 1u : 0u);
        }
        return p;
    }
};

/// The bank as the row-major values of a UINT8 tensor `[32 * tiles, 32]` whose tiles, on the device, are the tables face by face. `slopes[l]` is
/// used for the leaky ReLU layers only (`slopes` may be shorter than the layers if no later layer is one).
inline std::vector<uint8_t> activation_bank_values(const std::vector<Activation>& activations, const std::vector<float>& slopes) {
    const LutLayout layout = LutLayout::make(activations);
    std::vector<uint8_t> values(static_cast<size_t>(layout.tiles()) * 32 * 32, 0);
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
        float slope = 0.0f;
        if (*lut == zkml::activation::Lut::Leaky) {
            if (l >= slopes.size()) {
                throw std::invalid_argument("execute_network: a leaky ReLU layer needs its slope");
            }
            slope = slopes[l];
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

    bool matches(const std::vector<Activation>& acts, const std::vector<float>& slopes) const {
        return activations == acts && slope_bits == bits_of(acts, slopes);
    }
};

}  // namespace zkml::prim
