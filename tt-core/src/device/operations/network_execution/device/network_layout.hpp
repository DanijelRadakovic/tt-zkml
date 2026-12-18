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
//   c_6   lut           the lookup tables of the table activations (256 bytes each, four per UInt8 tile; 10-bit activations: 4096 bytes
//                       each, four tiles), resident; only when a layer has one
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
// Bias and skip connections (the same indices in the MultiCore program):
//   c_10, c_11  skip_a, skip_b   a saved copy of the output of a layer that a later layer (not the next one) adds to its accumulator
//   c_12        bias             the quantized bias of the layer being run: int32 tiles of which only the first four rows are written
constexpr uint32_t c_skip_a = 10;
constexpr uint32_t c_skip_b = 11;
constexpr uint32_t c_bias = 12;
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
/// With 10-bit activations ("wide") a table has 2048 entries of 16 bits, indexed by the sign and the magnitude of the value: four UInt8
/// tiles. A table of exp of the softmax (2047 entries of 16 bits) is one such table too (with 7 bits it takes two of the 256-byte tables).
constexpr uint32_t lut_bytes_wide = 4096;
constexpr uint32_t lut_tiles_per_table_wide = 4;
constexpr uint32_t lut_bytes_of(bool wide) { return wide ? lut_bytes_wide : lut_bytes; }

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
///     bits 12..22   Nt, the tile columns of its output             (at most 2047: `layer_arg_max_n_tiles`; 4095 until 2026-12-19,
///                   when the activation took a fourth bit for the ReLU6, number 8)
///     bits 23..26   its activation (the values of `zkml::prim::Activation`, which are also those of the C ABI and of the proofs)
///     bit  27       the layer has a bias (the row tiles after its weights: `Kt + 1` tile rows are read for it)
///     bits 28..29   its skip connection: 0 none, 1 its own input is added to the accumulator, 2 / 3 the saved copy in skip_a / skip_b
///     bits 30..31   1 / 2: its output is saved in skip_a / skip_b for a later layer
///
/// What the kernels need to know about an activation follows from it (`layer_arg_relu` .. `layer_arg_fixed`), and so does the place of the
/// layer's tables in the bank: the kernels replay the host's layout (`LutCursor`), which is checked against it when the arguments are made.
constexpr uint32_t compute_args_per_layer = 1;
constexpr uint32_t compute_tail_args = 2;
constexpr uint32_t compute_nonce_arg(uint32_t layers) { return 1 + compute_args_per_layer * layers; }
constexpr uint32_t layer_arg_max_tiles = 4095;
constexpr uint32_t layer_arg_max_n_tiles = 2047;
constexpr uint32_t act_relu = 1, act_sigmoid = 2, act_tanh = 3, act_leaky = 6, act_softmax = 7, act_relu6 = 8;
// sqrt, 1 / sqrt, exp, and the powers 2 .. 5 (a number each: the exponent of a power is `activation - act_pow_base`)
constexpr uint32_t act_sqrt = 9, act_rsqrt = 10, act_exp = 11, act_pow2 = 12, act_pow5 = 15, act_pow_base = 10;
constexpr bool act_is_pow(uint32_t a) { return a >= act_pow2 && a <= act_pow5; }
// The exponents of the outputs of the activation exp, per exponent of its input from `lut_e_min` (activation_tables_exp.hpp,
// `EXP_E_OUT`: tied in activation_bank.hpp; here for the kernels, which track the exponent of every layer).
constexpr int32_t lut_e_min = -3;
constexpr int16_t exp_e_out_narrow[19] = {-1459, -726, -360, -177, -85, -39, -16, -5, 1, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6};
constexpr int16_t exp_e_out_wide[25] = {-11798, -5894, -2942, -1466, -728, -359, -175, -83, -37, -14, -2, 4, 7, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9};
/// The activations a layer word can name: 4 bits.
constexpr uint32_t act_codes = 16;
constexpr uint32_t lut_tables_per_activation = 19;  // one per exponent (activation_tables::N_E; tied in activation_bank.hpp)
constexpr uint32_t lut_tables_softmax = 26;         // activation_tables::SOFTMAX_N_E
constexpr uint32_t lut_tables_per_activation_wide = 25;  // activation_tables::wide::N_E
constexpr uint32_t lut_tables_softmax_wide = 29;         // activation_tables::wide::SOFTMAX_N_E
constexpr uint32_t layer_arg(uint32_t Kt, uint32_t Nt, uint32_t activation) { return Kt | (Nt << 12) | (activation << 23); }
constexpr uint32_t layer_arg_kt(uint32_t w) { return w & 0xfff; }
constexpr uint32_t layer_arg_nt(uint32_t w) { return (w >> 12) & 0x7ff; }
constexpr uint32_t layer_arg_activation(uint32_t w) { return (w >> 23) & 15; }
constexpr uint32_t layer_arg_extras(bool bias, uint32_t skip, uint32_t save) { return (bias ? 1u << 27 : 0u) | (skip << 28) | (save << 30); }
constexpr bool layer_arg_bias(uint32_t w) { return ((w >> 27) & 1) != 0; }
constexpr uint32_t layer_arg_skip(uint32_t w) { return (w >> 28) & 3; }
constexpr uint32_t layer_arg_save(uint32_t w) { return w >> 30; }
/// "No skip connection" in the `skip_from` argument of `execute_network` (-1 is the input of the network, l >= 0 the output of layer l).
constexpr int32_t no_skip = -2;
constexpr uint32_t skip_none = 0, skip_input = 1, skip_slot_a = 2, skip_slot_b = 3;
/// Argument 0 of the compute kernels: the number of layers, and in bits 30..31 the slot the quantized input of the network is saved in
/// (0: not saved), for a layer that adds the input of the network.
constexpr uint32_t layers_arg(uint32_t layers, uint32_t save_x) { return layers | (save_x << 30); }
constexpr uint32_t layers_arg_layers(uint32_t w) { return w & 0xffff; }
constexpr uint32_t layers_arg_save_x(uint32_t w) { return w >> 30; }
/// A skip connection adds `a * 2^d`, `d` the exponent of the accumulator minus the exponent of the added activations: d <= this (the
/// device shifts by a clamped d; a run above it is not a supported execution and the host reports it). A negative d: `max_skip_round`.
/// (With 7-bit activations every d up to 20 runs and has a proof; with 10 bits every d up to 19, and d = 20 while the accumulators
/// stay within `1023 * 2^20`, `max_requant_shift`: README.md, "Notes".)
constexpr int32_t max_skip_shift = 20;
/// With 10-bit activations the largest d is 19 (2026-12-18): with d = 20 the added activations alone reach 2^30 - 2^20, an accumulator
/// can pass 2^30, and the proof system, whose field has 31 bits, cannot tell such an accumulator from a negative one. The device
/// would compute such a run; the host refuses it, as the prover and the verifier do (tt-zkml, spec.rs, MAX_SKIP_SHIFT_WIDE).
constexpr int32_t max_skip_shift_wide = 19;
constexpr int32_t max_skip_shift_of(uint32_t activation_bits) { return activation_bits == 10 ? max_skip_shift_wide : max_skip_shift; }
/// A source that is FINER than the accumulator (d < 0) is rounded to it: the added value is `RNE(a / 2^s)`, round half to even, with
/// `s = min(-d, max_skip_round)`. Beyond 11 bits every activation (at most 1023) rounds to 0, so any negative d is supported. The same
/// integer code on the device (the vector unit, `acc_init_round_body`), in the reference of the tests and in the proofs (`skip_round`
/// of spec.rs).
constexpr int32_t max_skip_round = 11;
constexpr int32_t skip_round(int32_t a, uint32_t s) {
    if (s == 0) {
        return a;
    }
    const uint32_t mag = a < 0 ? static_cast<uint32_t>(-a) : static_cast<uint32_t>(a);
    const uint32_t shift = s > 31 ? 31 : s;
    const uint32_t floor_q = mag >> shift, rem = mag & ((uint32_t{1} << shift) - 1), half = uint32_t{1} << (shift - 1);
    const uint32_t q = floor_q + ((rem > half || (rem == half && (floor_q & 1) != 0)) ? 1 : 0);
    return a < 0 ? -static_cast<int32_t>(q) : static_cast<int32_t>(q);
}
/// The scaler of a tensor that is all zero is `2^127` (every exponent fits a zero, and 127 is what the device writes): a mark, not a scale.
/// In the CHAIN of exponents (the exponent of a layer's output is `e_in + kw + ko`, of its accumulator `e_in + kw`) such a tensor counts
/// as the exponent 0, so that the layers after it still have a scale: a bias is quantized at it and a skip connection shifted by it.
/// Without this an all-zero input (or an all-zero layer) put the chain 127 off, and no bias or skip connection after it could run.
/// The same rule on the device (`act_lut.hpp`), on the host (`Model::finish_into`) and in the proofs (`spec.rs`, `chain_exponent`).
constexpr int32_t zero_tensor_exponent = 127;
constexpr int32_t chain_exponent(int32_t k) { return k >= zero_tensor_exponent ? 0 : k; }
/// The largest right shift of a requantization that the proofs support (`MAX_SHIFT`, `MAX_SHIFT_WIDE` of spec.rs): the scaler of a
/// layer's output is at least `2^-22` (`2^-20` with 10-bit activations). That is what the largest accumulator of a layer with a bias
/// and a skip connection needs: with 7 bits `127 * 2^20 + 127 * 127 * 8192 + 2^23 <= 127 * 2^22`, every supported layer; with 10 bits
/// `1023 * 2^19 + 1023 * 127 * 2048 + 2^23 <= 1023 * 2^20`, every layer whose skip connection has a shift of at most 19. (A plain
/// layer needs 20, or 18: the limits until 2026-12-15.) What is left is 10 bits with a skip shift of 20 and added values near 1023:
/// it would need 21, and `1023 * 2^21` is above the modulus of the proofs' field. The device computes such a run, the host reports it
/// (`Model::finish_into`): it has no proof.
constexpr int32_t max_requant_shift(uint32_t activation_bits) { return activation_bits == 10 ? 20 : 22; }
/// The bias at the scale of the accumulator, `RNE(b * 2^(e_in + kw))`, must be below 2^23 in magnitude (its float is then shifted right).
constexpr uint32_t bias_magnitude_bits = 23;
/// Sign-magnitude / plain int32 of a float at the exponent k: `RNE(f * 2^k)` from the bits of the float (fp32). The same integer code on the
/// device (the pack RISC-V quantizes the bias of a layer with it), on the host and in the proofs. A value of 2^23 or more (the float would be
/// shifted left) saturates to 2^23: not a supported bias.
constexpr int32_t quantize_float_bits(uint32_t bits, int32_t k) {
    const uint32_t exp = (bits >> 23) & 0xff, frac = bits & 0x007fffffu;
    const uint32_t m = exp == 0 ? frac : (frac | 0x00800000u);
    const int32_t raw = 150 - static_cast<int32_t>(exp == 0 ? 1 : exp) - k;
    uint32_t q = 0;
    if (m == 0 || raw >= 25) {
        q = 0;
    } else if (raw >= 1) {
        q = (m + (1u << (raw - 1)) - 1 + ((m >> raw) & 1)) >> raw;
    } else {
        q = 1u << bias_magnitude_bits;
    }
    return (bits >> 31) ? -static_cast<int32_t>(q) : static_cast<int32_t>(q);
}
/// An all-zero tensor of ACTIVATIONS (the input of the network; the results of a layer whose accumulators are all zero, under an
/// activation that keeps a zero: every one but the sigmoid and the softmax) has no scale either, and the layer that reads it needs
/// one for its bias. It counts as `zero_input_exponent` of that layer: the bits of the activations (7, or 10), the exponent of an
/// input whose largest magnitude is in [1/2, 1), or, when the bias of the layer would not fit at that scale (`|b_q| < 2^23`), the
/// largest exponent below it at which it does. So a batch of zeros is treated like an ordinary input of the range [-1, 1), and is
/// never refused for its bias where a coarser scale would do (2026-12-16; it counted as 0 until 2026-12-15, then as the bits alone).
/// The value depends on the model only (the bias and the exponent of the weights of the layer). The device does not compute it: the
/// host writes `2^z` into row 1 of the tile row of the bias (every element; row 0 is the bias), where the pack RISC-V of every core
/// reads it. `zero_input_exponent` of spec.rs; the proofs have it in the commitment of the model.
constexpr int32_t zero_exponent_span = 64;  // (at most this far below the bits: a bias that does not fit there is refused)
/// `max_bias_bits`: the float bits of the bias of the largest magnitude, the sign cleared (as the device reads it: bf16 rounded).
/// `kw_chain`: the exponent of the layer's weights in the chain (`chain_exponent`).
constexpr int32_t zero_input_exponent(bool bias, uint32_t max_bias_bits, int32_t kw_chain, uint32_t activation_bits) {
    int32_t z = static_cast<int32_t>(activation_bits);
    if (!bias) {
        return z;
    }
    const int32_t z_min = z - zero_exponent_span;
    while (z > z_min && quantize_float_bits(max_bias_bits & 0x7fffffffu, z + kw_chain) >= (int32_t{1} << bias_magnitude_bits)) {
        z--;
    }
    return z;
}
/// The exponent of the requantized values of a layer whose accumulator has the exponent `e_acc` (`e_in + kw`): `e_acc + ko`, or, when
/// its accumulators are all zero (`ko` is the mark), the bits of the activations (it selects the table of a table activation, and
/// every table has the same entry for 0). Whether the results are an all-zero tensor: `keeps_zero`.
constexpr int64_t layer_exponent(int64_t e_acc, int32_t ko, uint32_t activation_bits) {
    return ko >= zero_tensor_exponent ? static_cast<int64_t>(activation_bits) : e_acc + ko;
}
constexpr bool layer_arg_relu(uint32_t w) { return layer_arg_activation(w) == act_relu; }
constexpr bool layer_arg_softmax(uint32_t w) { return layer_arg_activation(w) == act_softmax; }
/// The activation of the layer maps 0 to 0: zero accumulators give an all-zero tensor (not after a sigmoid or a softmax).
constexpr bool activation_keeps_zero(uint32_t a) { return a != act_sigmoid && a != act_softmax && a != act_exp && a != act_rsqrt; }
constexpr bool layer_arg_keeps_zero(uint32_t w) { return activation_keeps_zero(layer_arg_activation(w)); }
/// The output of the layer's table activation has the fixed exponent 7.
constexpr bool layer_arg_fixed(uint32_t w) {
    return layer_arg_activation(w) == act_sigmoid || layer_arg_activation(w) == act_tanh || layer_arg_activation(w) == act_softmax;
}
/// The number of tables of the layer's activation: one per exponent, one for a leaky ReLU, none without a table.
constexpr uint32_t activation_tables_of(uint32_t activation, bool wide = false) {
    return activation <= act_relu ? 0u
           : activation == act_leaky || act_is_pow(activation) ? 1u
           : activation == act_sqrt || activation == act_rsqrt ? 2u  // by the parity of the exponent
           : activation == act_softmax ? (wide ? lut_tables_softmax_wide : lut_tables_softmax)
           : (wide ? lut_tables_per_activation_wide : lut_tables_per_activation);
}
constexpr uint32_t layer_arg_tables(uint32_t w, bool wide = false) { return activation_tables_of(layer_arg_activation(w), wide); }
static_assert(layer_arg_kt(layer_arg(4095, 1, 7)) == 4095 && layer_arg_nt(layer_arg(1, 2047, 0)) == 2047 && layer_arg_activation(layer_arg(4095, 2047, 5)) == 5);
static_assert(layer_arg_activation(layer_arg(4095, 2047, act_relu6)) == act_relu6 && layer_arg_nt(layer_arg(4095, 2047, 15)) == 2047 && (layer_arg(4095, 2047, 15) >> 27) == 0);
static_assert(layer_arg_tables(layer_arg(1, 1, act_relu6)) == lut_tables_per_activation && !layer_arg_fixed(layer_arg(1, 1, act_relu6)) && layer_arg_keeps_zero(layer_arg(1, 1, act_relu6)));
static_assert(layer_arg_softmax(layer_arg(1, 1, 7)) && layer_arg_fixed(layer_arg(1, 1, 3)) && !layer_arg_fixed(layer_arg(1, 1, 6)) && layer_arg_tables(layer_arg(1, 1, 6)) == 1);

/// The index of the table of a layer's activation at the exponent `e` of its requantized values, among its `count` tables: by
/// the parity that decides a square root, or the exponent clamped to the `count` exponents from `e_min`.
constexpr uint32_t activation_table_index(uint32_t activation, int32_t e, uint32_t count, int32_t e_min, bool wide) {
    const int32_t b = wide ? 10 : 7;
    if (activation == act_sqrt) {
        return static_cast<uint32_t>(e + b - 1) & 1u;
    }
    if (activation == act_rsqrt) {
        return static_cast<uint32_t>(2 * b - 1 - e) & 1u;
    }
    if (count <= 1) {
        return 0;
    }
    const int32_t e_max = e_min + static_cast<int32_t>(count) - 1;
    return static_cast<uint32_t>((e < e_min ? e_min : (e > e_max ? e_max : e)) - e_min);
}
/// The exponent of the output of a layer whose requantized values have the exponent `e` (common/activation.hpp): the bits of the
/// activations after a sigmoid, a tanh or a softmax; half of it after a square root; what was generated with its table after
/// an exp; `e` itself after the others.
constexpr int32_t activation_output_exponent(uint32_t activation, int32_t e, bool wide) {
    const int32_t b = wide ? 10 : 7;
    if (activation == act_sigmoid || activation == act_tanh || activation == act_softmax) {
        return b;
    }
    if (activation == act_sqrt) {
        return (e + b - 1) >> 1;  // (an arithmetic shift: the floor)
    }
    if (activation == act_rsqrt) {
        return (2 * b - 1 - e) >> 1;
    }
    if (act_is_pow(activation)) {
        const int32_t p = static_cast<int32_t>(activation - act_pow_base);
        return p * e - (p - 1) * b;
    }
    if (activation == act_exp) {
        const uint32_t i = activation_table_index(activation, e, wide ? 25 : 19, lut_e_min, wide);
        return wide ? exp_e_out_wide[i] : exp_e_out_narrow[i];
    }
    return e;
}
static_assert(activation_output_exponent(act_sqrt, -3, false) == 1 && activation_output_exponent(act_sqrt, 7, false) == 6 && activation_output_exponent(act_rsqrt, 1, false) == 6);
static_assert(activation_output_exponent(act_rsqrt, 14, false) == -1 && activation_output_exponent(act_pow2, 3, false) == -1 && activation_output_exponent(act_exp, 7, false) == 5);
static_assert(activation_table_index(act_sqrt, -3, 2, 0, false) == 1 && activation_table_index(act_rsqrt, 0, 2, 0, false) == 1 && activation_table_index(act_exp, 99, 19, -3, false) == 18);

/// Where the tables of the layers are in the bank, layer after layer: the layout of `LutLayout::make` (activation_bank.hpp), which the
/// kernels replay so that it need not be an argument. An activation with a table per exponent has its tables once in the bank, at the place
/// of the first layer that uses it; every leaky ReLU layer has a table of its own; a table of the softmax takes two faces. No constructor:
/// a kernel may not have one for a global (`reset` first).
struct LutCursor {
    uint32_t shared[act_codes];
    uint32_t tables;
    constexpr void reset() {
        for (uint32_t i = 0; i < act_codes; i++) {
            shared[i] = no_lut;
        }
        tables = 0;
    }
    /// The first table of the next layer, with this activation; `no_lut` if it has none. `wide`: the tables of the 10-bit activations.
    constexpr uint32_t next(uint32_t activation, bool wide = false) {
        const uint32_t n = activation_tables_of(activation, wide) * (activation == act_softmax && !wide ? 2u : 1u);  // faces (wide: tables)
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
/// The activations of a network have 7 bits of magnitude (bytes) or 10 (16-bit tiles, the FPU's integer type; the weights are bytes of
/// 7 bits in both cases). Wide: K * 1023 * 127 must stay below 2^29 (the requantizer of the device needs |acc| <= 1023 * 2^20, which K <= 4096
/// gives; the proof needs |acc| < 2^28, its largest shift being 18), so K <= 2048, the limit of the proof.
constexpr uint32_t act_bits_narrow = 7;
constexpr uint32_t act_bits_wide = 10;
constexpr uint32_t max_k_tiles_wide = 64;
/// Largest K in tiles for the float requantizer: |acc| <= K * 127 * 127 <= 2^24 converts to fp32 exactly (K <= 1024).
constexpr uint32_t max_float_requant_kt = 32;

}  // namespace zkml::network
