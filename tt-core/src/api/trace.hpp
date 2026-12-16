// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

namespace zkml {

/// The execution trace of one forward pass of a quantized network, copied to the host. Everything the constraints need to check the
/// execution is here as plain integers and floats.
struct Trace {
    uint32_t batch = 0;        ///< M, the rows of the input
    uint32_t in_features = 0;  ///< K_0
    std::vector<uint32_t> widths;  ///< N_l, the output features of every layer

    /// The bits of magnitude of the quantized activations (the input of layer 0 and the output of every layer): 7, or 10 for a model made
    /// with 10-bit activations. The weights have 7 bits in both cases.
    uint32_t activation_bits = 7;

    /// `[batch, N_last]` row-major: the sign-magnitude int8 bytes of the last layer (bit 7 = sign, bits 0..6 = magnitude). Empty with
    /// 10-bit activations: see `output16`.
    std::vector<uint8_t> output;
    /// With 10-bit activations, `[batch, N_last]` row-major: the output of the last layer as sign-magnitude 16-bit values (bit 15 = sign,
    /// bits 0..9 = magnitude, the other bits zero). Empty otherwise.
    std::vector<uint16_t> output16;

    /// The output as integers, in [-127, 127] or [-1023, 1023].
    std::vector<int32_t> output_values() const {
        std::vector<int32_t> v;
        v.reserve(output.size() + output16.size());
        for (const uint8_t b : output) {
            v.push_back((b & 0x80) ? -static_cast<int32_t>(b & 0x7f) : static_cast<int32_t>(b));
        }
        for (const uint16_t h : output16) {
            v.push_back((h & 0x8000) ? -static_cast<int32_t>(h & 0x3ff) : static_cast<int32_t>(h & 0x3ff));
        }
        return v;
    }

    float scaler_x = 0.f;               ///< 2^kx, the quantization scaler of the input of layer 0
    std::vector<float> scaler_w;        ///< 2^kw_l, the quantization scaler of the weights of layer l
    std::vector<float> scaler_out;      ///< 2^k_l of the requantization of layer l; its output is the quantized input of layer l + 1

    /// The exponent of the output: an output value `v` stands for the real `v * 2^-output_exponent`. It is `kx + sum(kw_l + k_l)`, restarted at 7
    /// after a sigmoid, a tanh or a softmax layer (whose results are in units of 1/128; 10 with 10-bit activations: units of 1/1024).
    int32_t output_exponent = 0;

    /// Per layer, `[batch, N_l]` row-major: the raw sign-magnitude bits of the int32 accumulator `q_x @ q_w`, before the activation
    /// (bit 31 = sign, bits 0..30 = magnitude).
    std::vector<std::vector<uint32_t>> acc;

    uint32_t layers() const { return static_cast<uint32_t>(widths.size()); }
};

}  // namespace zkml
