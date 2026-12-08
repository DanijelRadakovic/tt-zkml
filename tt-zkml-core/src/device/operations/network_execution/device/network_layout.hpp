// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// Circular-buffer indices of execute_network, shared by the program factory and the three kernels (plain constants
// only: this header is included on the host and on the device).
//
//   c_0   x             input tiles (fp32 or bf16), layer 0 only
//   c_1   w             weight tiles of the layer being run (fp32 or bf16), reused for every layer
//   c_2   q_w           quantized weights (UInt8, read by the FPU as Int8), reused for every layer
//   c_3   acc           raw int32 accumulator (sign-magnitude), reused for every layer
//   c_4   act_a         the quantized activations, ping-pong: layer l reads act_a (even l) or act_b (odd l), which holds the
//   c_5   act_b         requantized output of layer l - 1 (layer 0: the quantized x), and writes the other one
//   c_6   lut           the lookup tables of the table activations (256 bytes each, four per UInt8 tile), resident; only when a layer has one
//   c_16  out           the output tiles of the last layer (a ring drained by the writer)
//   c_17  scaler_x      c_18 scaler_w     c_19 scaler_out
//
// Every buffer except c_0 and c_16 is reused: every layer pushes and pops the full capacity (the tiles it does not use are
// padding), so that the read and write pointers are back at the start of the buffer before the next layer. The tiles of a layer
// are read by index, which assumes they are contiguous.

#pragma once

#include <cstdint>

namespace zkml::network {

constexpr uint32_t c_x = 0;
constexpr uint32_t c_w = 1;
constexpr uint32_t c_qw = 2;
constexpr uint32_t c_acc = 3;
constexpr uint32_t c_act_a = 4;
constexpr uint32_t c_act_b = 5;
constexpr uint32_t c_lut = 6;
constexpr uint32_t c_out = 16;
constexpr uint32_t c_scale_x = 17;
constexpr uint32_t c_scale_w = 18;
constexpr uint32_t c_scale_out = 19;

/// A layer without a table activation (the `lut_base` run-time argument of the compute kernel).
constexpr uint32_t no_lut = 0xFFFFFFFFu;
/// Features of a softmax layer, at most (see common/activation.hpp): 32 tiles of one band of the batch are held back until its rows are done.
constexpr uint32_t softmax_max_n_tiles = 32;
/// Bytes of one lookup table, and tables per UInt8 tile (one per 16x16 face).
constexpr uint32_t lut_bytes = 256;
constexpr uint32_t luts_per_tile = 4;

/// The layers of one network. The layer sizes are run-time arguments of one compute kernel that loops over the layers, so the
/// kernel text does not depend on the number of layers, and neither do the buffers in L1. What grows with the depth: the run-time
/// arguments, the scalers tensor (1 + 2 per layer tiles), the packed accumulators, and on a grid the stored scalers of the mailbox (64
/// bytes per scaler).
///
/// The limit is the kernel-config buffer of a core (70688 bytes on Blackhole), which the arguments of the three kernels share with the
/// kernel text (about 42 to 43 KB, about 8 KB more with a softmax layer): 16 bytes per layer (see `layer_arg` below; 24 when this was measured). Measured by
/// running it (2026-12-05, bit for bit against the CPU): 1126 layers in the tightest case found (fp32 input, 11 x 10 cores, every
/// activation; 1127 is refused by tt-metal: "Program size too large for kernel config buffer"), 1190 on one core in bf16. 1024 leaves about
/// 2.4 KB for the kernels to grow before a network at the limit stops fitting: the limit was once set at the edge (584, when the compute
/// kernel had 7 words per layer and a kernel may have 4094), and the next addition to a kernel then needed the arguments packed first.
/// The numbers of arguments are far from their limit (reader 4 + 3 L = 3076 of 4094). The prover has the same limit (`MAX_LAYERS` of the
/// Rust crate). What else grows with the depth: the scalers tensor, the packed accumulators, and on a grid 128 bytes of L1 per layer for the
/// stored scalers of the mailbox (140 KB per core at 1024 layers).
constexpr uint32_t max_layers = 1024;
/// The run-time arguments of the compute kernels: `[0]` layers, then one word per layer; the MultiCore kernel has `compute_tail_args` more
/// (the nonce of the launch at `compute_nonce_arg(layers)`, then the grid column of the core).
///
/// The arguments of a deep network are what fills the kernel-config buffer of a core, so a layer costs 16 bytes in all: this word, the
/// reader's two and the writer's one (7 words for the compute kernel alone until 2026-12-05, 24 bytes in all until 2026-12-08, when the
/// softmax code went into all three compute kernels, about 8 KB of text, and a network with a softmax held 846 layers). At 1024 layers now:
/// 2560 B left in the tightest case measured (128 x 512 on 4 x 16 cores, every activation), 18.7 KB without a softmax. The word of a layer:
///
///     bits  0..11   Kt, the tile columns of the layer's input      (at most 4095: `layer_arg_max_tiles`)
///     bits 12..23   Nt, the tile columns of its output
///     bits 24..26   its activation (the values of `zkml::prim::Activation`, which are also those of the C ABI and of the proofs)
///
/// What the kernels need to know about an activation follows from it (`layer_arg_relu` .. `layer_arg_fixed`), and so does the place of the
/// layer's tables in the bank: the kernels replay the host's layout (`LutCursor`), which is checked against it when the arguments are made.
constexpr uint32_t compute_args_per_layer = 1;
constexpr uint32_t compute_tail_args = 2;
constexpr uint32_t compute_nonce_arg(uint32_t layers) { return 1 + compute_args_per_layer * layers; }
constexpr uint32_t layer_arg_max_tiles = 4095;
constexpr uint32_t act_relu = 1, act_sigmoid = 2, act_tanh = 3, act_leaky = 6, act_softmax = 7;
constexpr uint32_t lut_tables_per_activation = 19;  // one per exponent (activation_tables::N_E; tied in activation_bank.hpp)
constexpr uint32_t lut_tables_softmax = 26;         // activation_tables::SOFTMAX_N_E
constexpr uint32_t layer_arg(uint32_t Kt, uint32_t Nt, uint32_t activation) { return Kt | (Nt << 12) | (activation << 24); }
constexpr uint32_t layer_arg_kt(uint32_t w) { return w & 0xfff; }
constexpr uint32_t layer_arg_nt(uint32_t w) { return (w >> 12) & 0xfff; }
constexpr uint32_t layer_arg_activation(uint32_t w) { return (w >> 24) & 7; }
constexpr bool layer_arg_relu(uint32_t w) { return layer_arg_activation(w) == act_relu; }
constexpr bool layer_arg_softmax(uint32_t w) { return layer_arg_activation(w) == act_softmax; }
/// The output of the layer's table activation has the fixed exponent 7.
constexpr bool layer_arg_fixed(uint32_t w) {
    return layer_arg_activation(w) == act_sigmoid || layer_arg_activation(w) == act_tanh || layer_arg_activation(w) == act_softmax;
}
/// The number of tables of the layer's activation: one per exponent, one for a leaky ReLU, none without a table.
constexpr uint32_t activation_tables_of(uint32_t activation) {
    return activation <= act_relu ? 0u : activation == act_leaky ? 1u : activation == act_softmax ? lut_tables_softmax : lut_tables_per_activation;
}
constexpr uint32_t layer_arg_tables(uint32_t w) { return activation_tables_of(layer_arg_activation(w)); }
static_assert(layer_arg_kt(layer_arg(4095, 1, 7)) == 4095 && layer_arg_nt(layer_arg(1, 4095, 0)) == 4095 && layer_arg_activation(layer_arg(4095, 4095, 5)) == 5);
static_assert(layer_arg_softmax(layer_arg(1, 1, 7)) && layer_arg_fixed(layer_arg(1, 1, 3)) && !layer_arg_fixed(layer_arg(1, 1, 6)) && layer_arg_tables(layer_arg(1, 1, 6)) == 1);

/// Where the tables of the layers are in the bank, layer after layer: the layout of `LutLayout::make` (activation_bank.hpp), which the
/// kernels replay so that it need not be an argument. An activation with a table per exponent has its tables once in the bank, at the place
/// of the first layer that uses it; every leaky ReLU layer has a table of its own; a table of the softmax takes two faces. No constructor:
/// a kernel may not have one for a global (`reset` first).
struct LutCursor {
    uint32_t shared[8];
    uint32_t tables;
    constexpr void reset() {
        for (uint32_t i = 0; i < 8; i++) {
            shared[i] = no_lut;
        }
        tables = 0;
    }
    /// The first table of the next layer, with this activation; `no_lut` if it has none.
    constexpr uint32_t next(uint32_t activation) {
        const uint32_t n = activation_tables_of(activation) * (activation == act_softmax ? 2u : 1u);  // faces
        if (n == 0) {
            return no_lut;
        }
        if (activation != act_leaky && shared[activation] != no_lut) {
            return shared[activation];
        }
        const uint32_t base = tables;
        tables += n;
        if (activation != act_leaky) {
            shared[activation] = base;
        }
        return base;
    }
};
constexpr uint32_t max_kernel_args = 4094;  // tt-metal: 4096 words per Tensix kernel, 2 of them its own
static_assert(1 + compute_args_per_layer * max_layers + compute_tail_args <= max_kernel_args, "max_layers: the arguments of the compute kernel");

/// A fp32 DST (fp32_dest_acc_en) with half sync holds 4 tiles.
constexpr uint32_t dst_tiles = 4;
/// Pages of the scaler buffers: a layer's scaler is pushed before the writer has popped the previous one.
constexpr uint32_t scaler_pages = 2;
/// Largest K in tiles: K * 127 * 127 stays below 2^30 (31 magnitude bits of the accumulator).
constexpr uint32_t max_k_tiles = 2080;
/// Largest K in tiles for the float requantizer: |acc| <= K * 127 * 127 <= 2^24 converts to fp32 exactly (K <= 1024).
constexpr uint32_t max_float_requant_kt = 32;

}  // namespace zkml::network
