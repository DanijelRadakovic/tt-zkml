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
/// "No skip connection" in the `skip_from` argument of `execute_network` (-1 is the input of the network, l >= 0 the output of layer l).
constexpr int32_t no_skip = zkml::network::no_skip;

NetworkGrid network_grid(const ttnn::Tensor& x, const std::vector<ttnn::Tensor>& weights, const std::vector<Activation>& activations);

/// The outputs of `execute_network` for a network of L layers. Three device tensors however many layers there are (the host pays about
/// 3.6 us per allocated output tensor), and host helpers that read one value out of them.
struct NetworkResult {
    /// `[M, N_last]`, UINT8: the sign-magnitude int8 bytes of the last layer (bit 7 = sign, bits 0..6 = magnitude). With 10-bit
    /// activations UINT16: the FPU's integer type (bit 15 = sign, bits 0..9 = magnitude, bits 10..14 an exponent field to ignore).
    ttnn::Tensor out;
    /// The bits of magnitude of the activations the network ran with: 7 or 10.
    uint32_t activation_bits = 7;
    /// FLOAT32 `[32 * S, 32]`, S = 1 + 2L tiles, tile i holding the scaler `2^k` in its first element (on one core: in every element). Tile order: `scaler_x`, then
    /// `scaler_w` of layer 0 .. L-1, then `scaler_out` of layer 0 .. L-1.
    ttnn::Tensor scalers;
    /// UINT32 `[M, N_0 + ... + N_{L-1}]`: the raw *sign-magnitude* bits of the int32 accumulator of every layer, `q_x_l @ q_w_l`, before the
    /// activation (bit 31 = sign, bits 0..30 = magnitude), side by side: layer l is the columns `[N_0 + .. + N_{l-1}, N_0 + .. + N_l)`.
    ttnn::Tensor acc;
    /// `N_l`, the output features of every layer.
    std::vector<uint32_t> widths;

    uint32_t layers() const { return static_cast<uint32_t>(widths.size()); }

    /// The output of the last layer as integers, `[M, N_last]` row-major, in [-127, 127] or [-1023, 1023] (reads the device).
    std::vector<int32_t> output_values() const;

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
 * @param activation_bits The bits of magnitude of the quantized activations (the input of layer 0 and the output of every layer): 7, the
 * default, or 10. With 10 the activations are in [-1023, 1023] (`Q = 1023` in every place this text says 127 for an activation), kept in
 * 16-bit tiles; `out` is then a UINT16 tensor (`NetworkResult::output_values` decodes both). The weights are quantized to 7 bits in both
 * cases. With 10 bits: `K_l <= 2048` (also on a grid, where 7 bits allow 1024); the table activations use tables of their own (2048
 * entries of 16 bits, 4 KB each in L1: 25 per activation that depends on the exponent, 29 for the softmax), sigmoid, tanh and softmax results
 * are in units of 1/1024, and the softmax is `min(1023, (2048 E_j + S) / 2S)` on a table of exp of 2047 entries (always computed with three
 * passes per row: slower than with 7 bits for wide rows). 8 times finer steps for the activations, at twice the L1 for them.
 *
 * @param bias `bias[l] != 0`: layer l has a bias. Its weight tensor is then `[K_l + 32, N_l]`: the weights, and one more tile row whose
 * first row is the bias and whose second row holds `2^z` in every element, `z` the exponent an all-zero input tensor of the layer
 * counts as (`zkml::network::zero_input_exponent`, from the bias and the exponent of the weights; read only in a run in which that
 * tensor is all zero; `zkml::Model` writes it). The other 30 rows are ignored. The bias is quantized at the scale of the accumulator, `b_q = RNE(b * 2^(e_in +
 * kw))` (`e_in` the exponent of the layer's input, `kw` of its weights), and is the start value of every accumulator of its column:
 * `acc = b_q + x @ w`. Supported while `|b_q| < 2^23`. Empty: no layer has one.
 * @param skip_from `skip_from[l] = s`: layer l adds the output of layer s (after its activation; `s = -1`: the quantized input of the
 * network; `no_skip`: nothing) to its accumulator, before its own activation: `acc = b_q + a_s * 2^d + x @ w`, `d` the exponent of the
 * accumulator minus the exponent of `a_s`. Supported while `d <= 20`: with 7-bit activations every such run, with 10 bits every run
 * with `d <= 19`, and `d = 20` while no accumulator passes `1023 * 2^20` (added values near 1023 at that shift need a requantization
 * that the proofs cannot hold, and the host refuses the run: README.md, "Notes"). For `d < 0` (the added activations are finer than the accumulator:
 * large weights, or a source of much smaller values than the layer's input) they are rounded to it, `RNE(a_s / 2^-d)`, round half to even. `s` must be an earlier layer with as many output features as layer l; a layer that is added
 * by a layer other than the next one may have ReLU or no activation only, and at most two such saved outputs are alive at a time.
 * The accumulator output (`acc`) and the scaler of the requantization are those of the sum. Empty: no skip connections.
 *
 * A network with a bias or a skip connection uses the integer requantizer for every layer, and its kernels carry the code for the two
 * (about 4 KB), which leaves less of the kernel-config buffer for the arguments of the layers: measured on 4 x 16 cores, 128 x 512, a
 * network with a table activation, a softmax, biases and skip connections runs with 720 layers at 7 bits and 980 at 10 bits (tt-metal
 * refuses a deeper one: "Program size too large"); with ReLU only, 1024.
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
    const std::optional<NetworkGrid>& grid = std::nullopt,
    uint32_t activation_bits = 7,
    const std::vector<uint32_t>& bias = {},
    const std::vector<int32_t>& skip_from = {});

/// The lookup tables of the table activations of a network as a device tensor (UINT8, a few tiles), or nothing if no layer has one. The
/// requantized bytes of a layer are replaced by `table[byte]` on the device; which table depends on the exponents of the forward pass.
/// `activation_bits`: 7 or 10, as for `execute_network`: the tables of the 10-bit activations are others (and larger: 4 KB each).
std::optional<ActivationBank> make_activation_bank(
    tt::tt_metal::distributed::MeshDevice* device,
    const std::vector<Activation>& activations,
    const std::vector<float>& leaky_slopes = {},
    uint32_t activation_bits = 7);

/// As above with one activation for the network: applied to every layer except the last, which has none (the convention
/// of ttml's `MultiLayerPerceptron`).
NetworkResult execute_network(
    const ttnn::Tensor& x,
    const std::vector<ttnn::Tensor>& weights,
    Activation activation = Activation::ReLU,
    const std::optional<tt::tt_metal::MemoryConfig>& output_memory_config = std::nullopt);

}  // namespace zkml::prim
