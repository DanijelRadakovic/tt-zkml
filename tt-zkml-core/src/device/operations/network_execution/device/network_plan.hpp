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

    uint32_t x_tiles() const { return Mt * Kt.front(); }
    uint32_t w_tiles(uint32_t l) const { return Kt[l] * Nt[l]; }
    uint32_t out_tiles(uint32_t l) const { return Mt * Nt[l]; }
    uint32_t lut_tiles() const { return lut.tiles(); }

    /// The run-time arguments of a compute kernel: `[0]` layers, then the word of every layer (network_layout.hpp, `layer_arg`).
    std::vector<uint32_t> compute_args() const {
        namespace n = zkml::network;
        std::vector<uint32_t> args = {layers};
        n::LutCursor cursor{};
        cursor.reset();
        for (uint32_t l = 0; l < layers; l++) {
            TT_FATAL(
                Kt[l] <= n::layer_arg_max_tiles && Nt[l] <= n::layer_arg_max_tiles,
                "execute_network: layer {} has {} x {} tiles, more than the arguments of the kernel can say",
                l,
                Kt[l],
                Nt[l]);
            const uint32_t w = n::layer_arg(Kt[l], Nt[l], activation[l]);
            // the kernels derive everything else from the word: it must be what the plan (and the bank of tables) says
            const uint32_t base = cursor.next(activation[l]);
            TT_FATAL(
                base == lut.base[l] && n::layer_arg_tables(w) == lut.count[l] && n::layer_arg_fixed(w) == (lut.fixed[l] != 0) &&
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
        bool need_bank = true) {
        namespace n = zkml::network;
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
        check_tensor(x, "x");
        for (const auto& w : weights) {
            check_tensor(w, "a weight");
            // the reader has one set of accessor arguments for all the weights
            TT_FATAL(
                w.memory_config().buffer_type() == weights.front().memory_config().buffer_type(),
                "execute_network: all weights must be in the same kind of memory (DRAM or L1)");
        }

        NetworkPlan p;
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
            const uint32_t kw = weights[l].logical_shape()[0], nw = weights[l].logical_shape()[1];
            TT_FATAL(
                kw == k, "execute_network: layer {} has weight [{}, {}] but its input has {} features", l, kw, nw, k);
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
        p.lut = zkml::prim::LutLayout::make(activations);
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
        const uint32_t i32_bytes = tt::tile_size(tt::DataFormat::Int32);
        const uint32_t f32_bytes = tt::tile_size(tt::DataFormat::Float32);
        p.cbs.push_back({n::c_x, p.x_tiles(), in_bytes});
        p.cbs.push_back({n::c_w, p.cap_w, in_bytes});
        p.cbs.push_back({n::c_qw, p.cap_qw, u8_bytes});
        p.cbs.push_back({n::c_acc, p.cap_acc, i32_bytes});
        p.cbs.push_back({n::c_act_a, p.cap_act, u8_bytes});
        p.cbs.push_back({n::c_act_b, p.cap_act, u8_bytes});
        if (p.lut.tables != 0) {
            p.cbs.push_back({n::c_lut, p.lut.tiles(), u8_bytes});
        }
        p.cbs.push_back({n::c_out, p.out_ring_pages, u8_bytes});
        p.cbs.push_back({n::c_scale_x, n::scaler_pages, f32_bytes});
        p.cbs.push_back({n::c_scale_w, n::scaler_pages, f32_bytes});
        p.cbs.push_back({n::c_scale_out, n::scaler_pages, f32_bytes});
        return p;
    }
};

}  // namespace zkml::operations::network_execution
