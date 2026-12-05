// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>
#include <vector>

#include "device/operations/layer_execution/execute_layer.hpp"
#include "device/operations/network_execution/activation_bank.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace zkml::prim {

/// The cores a network runs on: `rows` slices of the batch times `cols` slices of the output columns of every layer (docs/multicore.pdf).
/// 1 x 1 is one core.
struct NetworkGrid {
    uint32_t rows = 1;
    uint32_t cols = 1;
    uint32_t cores() const { return rows * cols; }
};

/// The grid `execute_network` would choose for these tensors (the fastest by its estimate; 1 x 1 if one core is).
NetworkGrid network_grid(const ttnn::Tensor& x, const std::vector<ttnn::Tensor>& weights, const std::vector<Activation>& activations);

/// The outputs of `execute_network` for a network of L layers. Three device tensors however many layers there are (the host pays about
/// 3.6 us per allocated output tensor), and host helpers that read one value out of them.
struct NetworkResult {
    /// `[M, N_last]`, UINT8: the sign-magnitude int8 bytes of the last layer (bit 7 = sign, bits 0..6 = magnitude).
    ttnn::Tensor out;
    /// FLOAT32 `[32 * S, 32]`, S = 1 + 2L tiles, tile i holding the scaler `2^k` in its first element (on one core: in every element). Tile order: `scaler_x`, then
    /// `scaler_w` of layer 0 .. L-1, then `scaler_out` of layer 0 .. L-1.
    ttnn::Tensor scalers;
    /// UINT32 `[M, N_0 + ... + N_{L-1}]`: the raw *sign-magnitude* bits of the int32 accumulator of every layer, `q_x_l @ q_w_l`, before the
    /// activation (bit 31 = sign, bits 0..30 = magnitude), side by side: layer l is the columns `[N_0 + .. + N_{l-1}, N_0 + .. + N_l)`.
    ttnn::Tensor acc;
    /// `N_l`, the output features of every layer.
    std::vector<uint32_t> widths;

    uint32_t layers() const { return static_cast<uint32_t>(widths.size()); }

    /// `2^kx`, the quantization scaler of the input of layer 0 (reads the device).
    float scaler_x() const;
    /// `2^kw_l`, the quantization scaler of the weights of layer l.
    float scaler_w(uint32_t l) const;
    /// `2^k_l` of the requantization of layer l (usually negative k). The requantized output of layer l is the quantized input of layer l + 1.
    float scaler_out(uint32_t l) const;
    /// All scalers with ONE read of the device: `scaler_x`, then `scaler_w` of layer 0 .. L-1, then `scaler_out` of layer 0 .. L-1. (Each of
    /// the three accessors above reads the whole scalers tensor; for a deep network use this.)
    std::vector<float> scaler_values() const;
    /// The accumulators of all layers with ONE read of the device (`acc_raw(l)` reads the whole packed tensor for every layer).
    std::vector<std::vector<uint32_t>> acc_raw_all() const;
    /// The same into memory of the caller: `dst[l]` has room for `[M, N_l]` row-major. No copy besides the one out of the device tensor.
    void acc_raw_into(const std::vector<uint32_t*>& dst) const;
    /// The accumulator of layer l, `[M, N_l]` row-major, raw sign-magnitude bits (as in `acc`).
    std::vector<uint32_t> acc_raw(uint32_t l) const;
    /// The accumulator of layer l as signed integers.
    std::vector<int32_t> acc_values(uint32_t l) const;
};

/**
 * @brief A network of quantized layers in one program, on one core or on a grid of cores: `y = layer_{L-1}(... layer_1(layer_0(x)))`.
 *
 * Layer `l` is what `execute_layer` computes: `out_l = requantize(activation(q_x_l @ q_w_l))`; for the table activations (sigmoid, tanh, swish,
 * gelu, leaky ReLU: common/activation.hpp) it is `out_l = T(requantize(q_x_l @ q_w_l))`, a lookup on the requantized int8 value. Only the input `x` of
 * layer 0 and the weights are quantized (per tensor, to 8 bits, with a power-of-two scaler, `Q = 127`, round half to
 * even). The requantized output of layer l is the quantized input of layer l + 1: it stays in L1 as int8 between the
 * layers and is never dequantized. All layers run in one compute kernel; the weights are streamed one layer at a time,
 * so the next layer's weights are read while the previous layer computes. The quantized activations ping-pong between two L1 buffers, so the L1 use does not grow with L.
 *
 * @param x `[M, K_0]`, FLOAT32 or BFLOAT16, TILE layout, interleaved, on device; `M`, `K_0` multiples of 32.
 * @param weights L tensors, `weights[l]` is `[K_l, N_l]` with `K_{l+1} == N_l`, same dtype as `x`, TILE layout,
 * interleaved, on device; `N_l` a multiple of 32; `K_l <= 66560`. L is at most 1024 (one kernel loops over the layers; the limit
 * is the run-time arguments of the kernels).
 * @param activations one per layer. ReLU is applied to the integer accumulator before the requantization; a table activation to the requantized
 * value. The scaler of the requantization of a layer is the largest `2^k` with `max |acc| * 2^k <= 127` over the RAW accumulators, for every
 * activation (also ReLU: not over `max(0, acc)`), which is how the proof of an execution defines it.
 * @param output_memory_config Memory config of all outputs. Defaults to the one of `x`.
 * @param leaky_slopes `leaky_slopes[l]` is the slope of layer l if it is a leaky ReLU (in [0, 1]); ignored for the other layers. May be empty if no
 * layer is one.
 * @param lut_bank The lookup tables of the table activations, from `make_activation_bank` with the same activations and slopes. If not given and
 * a layer needs them, they are built and copied to the device in this call (a model should build them once).
 * @param grid The cores to run on. Not given: the operation chooses between one core and a grid of cores by an estimate of the run time
 * (`network_grid` returns the choice). `{1, 1}` forces one core; any other grid must be possible: `rows` divides the tile rows of the batch,
 * `cols` the tile columns of every layer, at most 16 each, every `K_l <= 1024`, and the grid fits on the chip (the operation throws otherwise).
 *
 * The result does not depend on the grid: the output, the accumulators and the scalers are the same bit for bit.
 *
 * Limits of this version: the tensors of one core (`x`, one layer of weights, one accumulator, the int8 activations and the output; on a
 * grid the core's slice of each) must fit in its L1 (the operation throws otherwise).
 */
NetworkResult execute_network(
    const ttnn::Tensor& x,
    const std::vector<ttnn::Tensor>& weights,
    const std::vector<Activation>& activations,
    const std::optional<tt::tt_metal::MemoryConfig>& output_memory_config = std::nullopt,
    const std::vector<float>& leaky_slopes = {},
    const std::optional<ActivationBank>& lut_bank = std::nullopt,
    const std::optional<NetworkGrid>& grid = std::nullopt);

/// The lookup tables of the table activations of a network as a device tensor (UINT8, a few tiles), or nothing if no layer has one. The
/// requantized bytes of a layer are replaced by `table[byte]` on the device; which table depends on the exponents of the forward pass.
std::optional<ActivationBank> make_activation_bank(
    tt::tt_metal::distributed::MeshDevice* device, const std::vector<Activation>& activations, const std::vector<float>& leaky_slopes = {});

/// As above with one activation for the network: applied to every layer except the last, which has none (the convention
/// of ttml's `MultiLayerPerceptron`).
NetworkResult execute_network(
    const ttnn::Tensor& x,
    const std::vector<ttnn::Tensor>& weights,
    Activation activation = Activation::ReLU,
    const std::optional<tt::tt_metal::MemoryConfig>& output_memory_config = std::nullopt);

}  // namespace zkml::prim
