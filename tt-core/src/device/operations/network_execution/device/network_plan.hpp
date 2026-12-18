// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The plan of one execute_network call on one core: the dimensions of every layer, the capacities of the reused
// buffers, and the circular buffers with their sizes (so that the L1 budget can be checked before a program is built).

#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>

#include "common/l1_check.hpp"
#include "device/operations/network_execution/activation_bank.hpp"
#include "device/operations/layer_execution/execute_layer.hpp"
#include "device/operations/network_execution/device/network_layout.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace zkml::operations::network_execution {

struct NetworkPlan {
    uint32_t layers = 0;
    uint32_t Mt = 0;                        // tiles of the batch dimension
    bool fp32_in = true;                    // fp32 or bf16 inputs
    uint32_t act_bits = zkml::network::act_bits_narrow;  // bits of magnitude of the activations: 7 (bytes) or 10 (16-bit tiles)
    bool wide() const { return act_bits == zkml::network::act_bits_wide; }
    /// The format of the activation buffers and of the output ring (UInt8 and UInt16 are exempt from the JIT's exponent-family check; the
    /// kernels configure the unpackers and the packer for what the tiles really hold by hand).
    tt::DataFormat act_format() const { return wide() ? tt::DataFormat::UInt16 : tt::DataFormat::UInt8; }
    std::vector<uint32_t> Kt, Nt;           // per layer: tiles of the input and of the output features
    std::vector<uint32_t> relu;             // per layer: 1 with ReLU
    zkml::prim::LutLayout lut;              // the tables of the table activations (per layer: first table, number of tables, fixed exponent)
    std::vector<uint32_t> activation;       // per layer: the value of its `Activation`
    std::vector<uint32_t> nt_off;           // per layer: the first column tile of its accumulator in the packed acc output
    uint32_t total_nt = 0;                  // column tiles of the packed acc output (sum of Nt)
    uint32_t cap_w = 0;                     // tiles of the weight buffer (the largest layer)
    uint32_t cap_qw = 0;                    // tiles of the quantized-weight buffer
    uint32_t cap_acc = 0;                   // tiles of the accumulator buffer
    uint32_t cap_act = 0;                   // tiles of each of the two activation buffers (the largest layer input)
    uint32_t out_ring_pages = 0;            // pages of the output ring
    std::vector<zkml::common::CbSpec> cbs;  // in the order the program creates them
    // Bias and skip connections (network_layout.hpp, `layer_arg`)
    std::vector<uint32_t> bias;             // per layer: 1 if its weight tensor has the bias in the row after the weights
    std::vector<uint32_t> skip;             // per layer: where the activations it adds are (skip_none, skip_input, skip_slot_a / b)
    std::vector<uint32_t> save;             // per layer: the slot its output is saved in (0: none, 1: skip_a, 2: skip_b)
    uint32_t save_x = 0;                    // the slot the quantized input of the network is saved in
    uint32_t cap_skip[2] = {0, 0};          // tile columns of the two skip buffers (0: not needed); times the tile rows of the core
    uint32_t cap_skip_layers[2] = {0, 0};   // the same without the input of the network (on a grid a core saves its column slice of a
                                            // layer's output, but all the columns of the input)
    uint32_t cap_bias = 0;                  // tile columns of the bias buffer (the widest layer with a bias)
    bool has_bias() const { return cap_bias != 0; }
    /// A layer has a bias or a skip connection: only then do the kernels carry the code for them.
    bool has_extras() const {
        return has_bias() || save_x != 0 || std::any_of(skip.begin(), skip.end(), [](uint32_t s) { return s != 0; });
    }

    uint32_t x_tiles() const { return Mt * Kt.front(); }
    /// The tiles the reader loads for layer l: its weights, and the tile row of its bias.
    uint32_t w_tiles(uint32_t l) const { return (Kt[l] + bias[l]) * Nt[l]; }
    uint32_t out_tiles(uint32_t l) const { return Mt * Nt[l]; }
    uint32_t lut_tiles() const { return lut.tiles(); }

    /// The run-time arguments of a compute kernel: `[0]` layers, then the word of every layer (network_layout.hpp, `layer_arg`).
    std::vector<uint32_t> compute_args() const {
        namespace n = zkml::network;
        std::vector<uint32_t> args = {n::layers_arg(layers, save_x)};
        n::LutCursor cursor{};
        cursor.reset();
        for (uint32_t l = 0; l < layers; l++) {
            TT_FATAL(
                Kt[l] <= n::layer_arg_max_tiles && Nt[l] <= n::layer_arg_max_n_tiles,
                "execute_network: layer {} has {} x {} tiles, more than the arguments of the kernel can say",
                l,
                Kt[l],
                Nt[l]);
            const uint32_t w = n::layer_arg(Kt[l], Nt[l], activation[l]) | n::layer_arg_extras(bias[l] != 0, skip[l], save[l]);
            // the kernels derive everything else from the word: it must be what the plan (and the bank of tables) says
            const uint32_t base = cursor.next(activation[l], wide());
            TT_FATAL(
                base == lut.base[l] && n::layer_arg_tables(w, wide()) == lut.count[l] && n::layer_arg_fixed(w) == (lut.fixed[l] != 0) &&
                    n::layer_arg_softmax(w) == (lut.softmax[l] != 0) && n::layer_arg_relu(w) == (relu[l] != 0),
                "execute_network: the kernels would place the tables of layer {} at {}, the plan at {}",
                l,
                base,
                lut.base[l]);
            args.push_back(w);
        }
        return args;
    }

    /// Checks the tensors and the activations (TT_FATAL on a violation) and plans the buffers.
    static NetworkPlan make(
        const ttnn::Tensor& x,
        const std::vector<ttnn::Tensor>& weights,
        const std::vector<zkml::prim::Activation>& activations,
        const std::optional<ttnn::Tensor>& lut_bank,
        bool need_bank = true,
        uint32_t act_bits = zkml::network::act_bits_narrow,
        const std::vector<uint32_t>& bias = {},
        const std::vector<int32_t>& skip_from = {}) {
        namespace n = zkml::network;
        TT_FATAL(
            act_bits == n::act_bits_narrow || act_bits == n::act_bits_wide,
            "execute_network: the activations have {} or {} bits of magnitude, got {}",
            n::act_bits_narrow,
            n::act_bits_wide,
            act_bits);
        const bool wide = act_bits == n::act_bits_wide;
        using tt::tt_metal::DataType;
        TT_FATAL(!weights.empty(), "execute_network: at least one weight tensor is needed");
        TT_FATAL(
            weights.size() <= n::max_layers,
            "execute_network: at most {} layers, got {}",
            n::max_layers,
            weights.size());
        TT_FATAL(
            activations.size() == weights.size(),
            "execute_network: {} activations for {} layers",
            activations.size(),
            weights.size());
        auto check_tensor = [&](const ttnn::Tensor& t, const char* what) {
            TT_FATAL(t.storage_type() == ttnn::StorageType::DEVICE, "execute_network: {} must be on device", what);
            TT_FATAL(t.buffer() != nullptr, "execute_network: {} must be allocated on device", what);
            TT_FATAL(t.layout() == ttnn::Layout::TILE, "execute_network: {} must be in TILE layout", what);
            TT_FATAL(
                t.dtype() == DataType::FLOAT32 || t.dtype() == DataType::BFLOAT16,
                "execute_network: {} must be FLOAT32 or BFLOAT16, got {}",
                what,
                t.dtype());
            TT_FATAL(!t.memory_config().is_sharded(), "execute_network: sharded {} is not supported", what);
            TT_FATAL(t.logical_shape().rank() == 2, "execute_network: {} must be 2-D", what);
            TT_FATAL(t.dtype() == x.dtype(), "execute_network: {} must have the dtype of x ({})", what, x.dtype());
        };
        TT_FATAL(bias.empty() || bias.size() == weights.size(), "execute_network: {} bias flags for {} layers", bias.size(), weights.size());
        TT_FATAL(
            skip_from.empty() || skip_from.size() == weights.size(), "execute_network: {} skip connections for {} layers", skip_from.size(), weights.size());
        check_tensor(x, "x");
        for (const auto& w : weights) {
            check_tensor(w, "a weight");
            // the reader has one set of accessor arguments for all the weights
            TT_FATAL(
                w.memory_config().buffer_type() == weights.front().memory_config().buffer_type(),
                "execute_network: all weights must be in the same kind of memory (DRAM or L1)");
        }

        NetworkPlan p;
        p.act_bits = act_bits;
        p.layers = static_cast<uint32_t>(weights.size());
        p.fp32_in = x.dtype() == DataType::FLOAT32;
        const uint32_t m = x.logical_shape()[0];
        uint32_t k = x.logical_shape()[1];
        TT_FATAL(
            m % tt::constants::TILE_HEIGHT == 0 && k % tt::constants::TILE_WIDTH == 0,
            "execute_network: M and K must be multiples of 32, got M={} K={}",
            m,
            k);
        p.Mt = m / tt::constants::TILE_HEIGHT;
        for (uint32_t l = 0; l < p.layers; l++) {
            // a layer with a bias has it in the row after its weights: the tensor is [K + 32, N]
            const uint32_t has_bias = !bias.empty() && bias[l] != 0 ? 1u : 0u;
            const uint32_t rows = weights[l].logical_shape()[0], nw = weights[l].logical_shape()[1];
            const uint32_t kw = rows - has_bias * tt::constants::TILE_HEIGHT;
            p.bias.push_back(has_bias);
            TT_FATAL(
                rows > has_bias * tt::constants::TILE_HEIGHT && kw == k,
                "execute_network: layer {} has weight [{}, {}]{} but its input has {} features",
                l,
                rows,
                nw,
                has_bias != 0 ? " (the last 32 rows hold the bias)" : "",
                k);
            TT_FATAL(
                nw % tt::constants::TILE_WIDTH == 0,
                "execute_network: layer {} has {} output features, not a multiple of 32",
                l,
                nw);
            const uint32_t kt = kw / tt::constants::TILE_WIDTH, nt = nw / tt::constants::TILE_WIDTH;
            TT_FATAL(
                kt <= n::max_k_tiles,
                "execute_network: layer {} has K = {}, at most {} (K * 127 * 127 must stay below 2^30)",
                l,
                kw,
                n::max_k_tiles * tt::constants::TILE_WIDTH);
            TT_FATAL(
                !wide || kt <= n::max_k_tiles_wide,
                "execute_network: with {}-bit activations layer {} has K = {}, at most {} (K * 1023 * 127 must stay below 2^29)",
                act_bits,
                l,
                kw,
                n::max_k_tiles_wide * tt::constants::TILE_WIDTH);
            p.Kt.push_back(kt);
            p.Nt.push_back(nt);
            p.relu.push_back(activations[l] == zkml::prim::Activation::ReLU ? 1u : 0u);
            p.activation.push_back(static_cast<uint32_t>(activations[l]));
            TT_FATAL(
                activations[l] == zkml::prim::Activation::None || activations[l] == zkml::prim::Activation::ReLU ||
                    zkml::prim::lut_of(activations[l]).has_value(),
                "execute_network: unknown activation in layer {}",
                l);
            k = nw;
        }
        for (uint32_t l = 0; l < p.layers; l++) {
            p.nt_off.push_back(p.total_nt);
            p.total_nt += p.Nt[l];
            p.cap_w = std::max(p.cap_w, p.w_tiles(l));
            p.cap_acc = std::max(p.cap_acc, p.out_tiles(l));
            p.cap_act = std::max(p.cap_act, p.Mt * p.Kt[l]);  // the input of layer l; the output of layer l is the input of l + 1
        }
        p.cap_qw = p.cap_w;
        for (uint32_t l = 0; l < p.layers; l++) {
            if (p.bias[l] != 0) {
                p.cap_bias = std::max(p.cap_bias, p.Nt[l]);
            }
        }
        // Skip connections: layer l adds the output of layer s = skip_from[l] (-1: the input of the network) to its accumulator. The output
        // of layer l - 1 is the layer's own input, still in its activation buffer; an earlier one is saved when it is made, in one of two
        // buffers, until the last layer that adds it has run.
        p.skip.assign(p.layers, n::skip_none);
        p.save.assign(p.layers, 0);
        {
            auto width_of = [&](int32_t s) { return s < 0 ? p.Kt[0] : p.Nt[s]; };
            std::vector<int32_t> last_use(p.layers + 1, -1);  // by source + 1: the last layer that reads its saved copy
            for (uint32_t l = 0; l < p.layers && !skip_from.empty(); l++) {
                const int32_t s = skip_from[l];
                if (s == n::no_skip) {
                    continue;
                }
                TT_FATAL(
                    s >= -1 && s < static_cast<int32_t>(l),
                    "execute_network: layer {} adds the output of layer {}: it must be an earlier layer (or -1, the input of the network)",
                    l,
                    s);
                TT_FATAL(
                    width_of(s) == p.Nt[l],
                    "execute_network: layer {} has {} output features but adds {} features (the output of layer {})",
                    l,
                    p.Nt[l] * tt::constants::TILE_WIDTH,
                    width_of(s) * tt::constants::TILE_WIDTH,
                    s);
                if (s == static_cast<int32_t>(l) - 1) {
                    p.skip[l] = n::skip_input;
                } else {
                    TT_FATAL(
                        s < 0 || activations[s] == zkml::prim::Activation::None || activations[s] == zkml::prim::Activation::ReLU,
                        "execute_network: layer {} adds the output of layer {}, which is not the layer before it: that layer may have ReLU or no "
                        "activation only",
                        l,
                        s);
                    last_use[s + 1] = static_cast<int32_t>(l);
                }
            }
            int32_t busy_until[2] = {-1, -1};  // the last layer that reads the slot's present contents
            for (int32_t s = -1; s < static_cast<int32_t>(p.layers); s++) {
                if (last_use[s + 1] < 0) {
                    continue;
                }
                // the copy is made in the requantization of layer s, after the matmul of layer s has read its own skip
                const uint32_t slot = busy_until[0] <= s ? 0 : (busy_until[1] <= s ? 1 : 2);
                TT_FATAL(slot < 2, "execute_network: more than two saved activations are needed at layer {} for the skip connections", s);
                busy_until[slot] = last_use[s + 1];
                p.cap_skip[slot] = std::max(p.cap_skip[slot], width_of(s));
                if (s >= 0) {
                    p.cap_skip_layers[slot] = std::max(p.cap_skip_layers[slot], width_of(s));
                }
                (s < 0 ? p.save_x : p.save[s]) = slot + 1;
                for (uint32_t l = 0; l < p.layers; l++) {
                    if (!skip_from.empty() && skip_from[l] == s && p.skip[l] == n::skip_none) {
                        p.skip[l] = slot == 0 ? n::skip_slot_a : n::skip_slot_b;
                    }
                }
            }
        }
        p.lut = zkml::prim::LutLayout::make(activations, wide);
        if (p.lut.tables != 0 && (need_bank || lut_bank.has_value())) {
            TT_FATAL(lut_bank.has_value(), "execute_network: the table activations need their lookup tables (see make_activation_bank)");
            const auto& t = *lut_bank;
            TT_FATAL(
                t.storage_type() == ttnn::StorageType::DEVICE && t.buffer() != nullptr && t.layout() == ttnn::Layout::TILE &&
                    t.dtype() == DataType::UINT8 && !t.memory_config().is_sharded() && t.logical_shape().rank() == 2 &&
                    t.logical_shape()[0] == tt::constants::TILE_HEIGHT * p.lut.tiles() && t.logical_shape()[1] == tt::constants::TILE_WIDTH,
                "execute_network: the lookup tables must be a UINT8 [{}, 32] tensor in TILE layout on the device",
                tt::constants::TILE_HEIGHT * p.lut.tiles());
        }
        p.out_ring_pages = 2 * n::dst_tiles;
        for (uint32_t l = 0; l < p.layers; l++) {
            if (activations[l] == zkml::prim::Activation::Softmax) {
                TT_FATAL(
                    p.Nt[l] <= n::softmax_max_n_tiles,
                    "execute_network: the softmax layer {} has {} features, at most {}",
                    l,
                    p.Nt[l] * tt::constants::TILE_WIDTH,
                    n::softmax_max_n_tiles * tt::constants::TILE_WIDTH);
            }
        }
        if (activations.back() == zkml::prim::Activation::Softmax) {
            // The softmax needs a whole band of the batch (Nt tiles) before it can work on its rows, so the output is pushed a band at a time:
            // the ring is a whole number of bands (a band never wraps), at least two of them and at least the usual size.
            const uint32_t nt = p.Nt.back();
            p.out_ring_pages = nt * std::max<uint32_t>(2, (2 * n::dst_tiles + nt - 1) / nt);
        }

        const uint32_t in_bytes = tt::tile_size(p.fp32_in ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b);
        const uint32_t u8_bytes = tt::tile_size(tt::DataFormat::UInt8);
        // the activations: bytes, or 16-bit tiles (wide)
        const uint32_t act_bytes = tt::tile_size(p.act_format());
        const uint32_t i32_bytes = tt::tile_size(tt::DataFormat::Int32);
        const uint32_t f32_bytes = tt::tile_size(tt::DataFormat::Float32);
        p.cbs.push_back({n::c_x, p.x_tiles(), in_bytes});
        p.cbs.push_back({n::c_w, p.cap_w, in_bytes});
        p.cbs.push_back({n::c_qw, p.cap_qw, u8_bytes});
        p.cbs.push_back({n::c_acc, p.cap_acc, i32_bytes});
        p.cbs.push_back({n::c_act_a, p.cap_act, act_bytes});
        p.cbs.push_back({n::c_act_b, p.cap_act, act_bytes});
        if (p.lut.tables != 0) {
            p.cbs.push_back({n::c_lut, p.lut.tiles(), u8_bytes});
        }
        for (uint32_t slot = 0; slot < 2; slot++) {
            if (p.cap_skip[slot] != 0) {
                p.cbs.push_back({slot == 0 ? n::c_skip_a : n::c_skip_b, p.Mt * p.cap_skip[slot], act_bytes});
            }
        }
        if (p.has_bias()) {
            p.cbs.push_back({n::c_bias, p.cap_bias, i32_bytes});
        }
        p.cbs.push_back({n::c_out, p.out_ring_pages, act_bytes});
        p.cbs.push_back({n::c_scale_x, n::scaler_pages, f32_bytes});
        p.cbs.push_back({n::c_scale_w, n::scaler_pages, f32_bytes});
        p.cbs.push_back({n::c_scale_out, n::scaler_pages, f32_bytes});
        return p;
    }
};

}  // namespace zkml::operations::network_execution
