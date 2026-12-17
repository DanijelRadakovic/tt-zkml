// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The layout of the program of execute_conv_network, shared by the host and its three kernels: the circular buffers and the
// words of the run-time arguments.
//
// The program runs a network of convolutions, 2 x 2 max poolings and fully connected layers as ONE launch, on a row of `C`
// cores. Every layer is a matmul `[M_l, K_l] @ [K_l, N_l]` whose rows are the output positions of every image (execute_network
// has one M for all layers; here it changes with every pooling). Core `c` has the tile columns `[c * nt_l, (c + 1) * nt_l)` of
// the weights of layer l, which the host has quantized (`N_l` is filled up with zero columns to `C * nt_l` tiles), and computes
// those columns of the accumulator.
//
// Between two layers:
//   * the cores agree on the scaler of the requantization (the mailbox of multi_core_layout.hpp) and requantize their columns;
//   * a core whose layer is followed by a max pooling pools its columns (the writer's RISC-V: the largest of four rows);
//   * every core sends its columns to every core of the row: `c_prev` then holds the whole output, `[rows, channels]` tiles;
//   * every core builds the input of the next layer from it, `c_act`: the matrix of windows, `[M, taps * channel tiles]`. A tile
//     of it is `sum_s G_s @ prev_s`: the matrix unit multiplies tiles of the output by 0/1 SELECTION tiles `G` that the host
//     has made ("row r of the window tile is row q of that output tile"), so no RISC-V moves a byte. The run-time arguments say
//     which selection tile goes with which output tile (`gather_*`).
//
// Tiles of `c_act`, `c_prev`, `c_acc`, `c_own` are in column-major order: tile (m, k) is tile `k * mt + m`.

#pragma once

#include <cstdint>

namespace zkml::network::cv {

constexpr uint32_t c_x = 0;       // the floats of the input of layer 0 (the host's matrix of windows), mt_0 x Kt_0 tiles
constexpr uint32_t c_g = 1;       // the selection tiles of the whole network, resident
constexpr uint32_t c_qw = 2;      // the quantized weights of a layer: the core's columns
constexpr uint32_t c_acc = 3;     // the accumulator of a layer: the core's columns
constexpr uint32_t c_act = 4;     // the input of a layer (bytes): quantized from c_x, or gathered from c_prev
constexpr uint32_t c_prev = 5;    // the output of the layer in front (bytes, pooled if a pooling follows it): all the columns
constexpr uint32_t c_bf = 6;      // the floats of the bias of a layer: the core's columns, one tile row
constexpr uint32_t c_gscale = 7;  // the agreed scaler of a requantization, from the writer
constexpr uint32_t c_done = 8;    // "the requantization of the layer has read the accumulator", to the writer
constexpr uint32_t c_one = 9;     // a tile of 1.0f, resident: the scaler 2^0 of the gather
// (12: zkml::network::c_bias, the quantized bias of a layer)
constexpr uint32_t c_own = 16;       // the requantized bytes of the core's columns, to the writer
constexpr uint32_t c_scale_x = 17;   // the scaler of the input
constexpr uint32_t c_scale_out = 19; // the local scaler of a requantization, to the writer
constexpr uint32_t c_mail = 20;      // the mailbox (multi_core_layout.hpp)
constexpr uint32_t c_pool = 21;      // the writer's: the pooled columns before they are sent

constexpr uint32_t max_cores = 16;

// ---- the run-time arguments of the compute kernel: [0] layers, then `compute_layer_args` words per layer, then the tables ----
constexpr uint32_t compute_fixed_args = 1;
constexpr uint32_t compute_layer_args = 4;
/// word 0 of a layer: tile rows, tile columns of its input, tile columns of a core, ReLU
constexpr uint32_t layer_word(uint32_t mt, uint32_t kt, uint32_t nt, bool relu) { return mt | (kt << 12) | (nt << 24) | (relu ? 1u << 30 : 0u); }
constexpr uint32_t layer_mt(uint32_t w) { return w & 0xfff; }
constexpr uint32_t layer_kt(uint32_t w) { return (w >> 12) & 0xfff; }
constexpr uint32_t layer_nt(uint32_t w) { return (w >> 24) & 0x3f; }
constexpr bool layer_relu(uint32_t w) { return ((w >> 30) & 1) != 0; }
// word 1: the exponent of the scaler of its weights (a signed integer)
/// word 2 of a layer but the first: the tile rows of `c_prev`, the tile columns of the channels it reads, the positions of its window
constexpr uint32_t gather_word(uint32_t mtp, uint32_t ct, uint32_t taps) { return mtp | (ct << 12) | (taps << 24); }
constexpr uint32_t gather_mtp(uint32_t w) { return w & 0xfff; }
constexpr uint32_t gather_ct(uint32_t w) { return (w >> 12) & 0xfff; }
constexpr uint32_t gather_taps(uint32_t w) { return w >> 24; }
// word 3 of a layer but the first: the index of the first word of its table among the arguments.
//
// The table: for every position of the window, for every tile row m of the input, the tiles of `c_prev` that the tile
// (m, position) reads, one word each: the tile row of `c_prev`, the selection tile, and "the last one of this tile". Every
// tile has at least one (a tile whose windows are all in the padding: the selection tile of zeros).
constexpr uint32_t gather_last = 1u << 31;
constexpr uint32_t gather_entry(uint32_t src_row, uint32_t g, bool last) { return src_row | (g << 12) | (last ? gather_last : 0u); }
constexpr uint32_t entry_src(uint32_t w) { return w & 0xfff; }
constexpr uint32_t entry_g(uint32_t w) { return (w >> 12) & 0xffff; }

// ---- the writer: [0] scalers address, [1] accumulators address, [2] the core, [3] the nonce of the launch, then per layer ----
constexpr uint32_t writer_fixed_args = 4;
constexpr uint32_t writer_layer_args = 4;
/// word 0: tile rows, tile columns of a core, the tile columns of the layer that are not padding, "a max pooling follows"
constexpr uint32_t writer_word(uint32_t mt, uint32_t nt, uint32_t real, bool pool) { return mt | (nt << 12) | (real << 18) | (pool ? 1u << 30 : 0u); }
constexpr uint32_t writer_mt(uint32_t w) { return w & 0xfff; }
constexpr uint32_t writer_nt(uint32_t w) { return (w >> 12) & 0x3f; }
constexpr uint32_t writer_real(uint32_t w) { return (w >> 18) & 0xfff; }
constexpr bool writer_pool(uint32_t w) { return ((w >> 30) & 1) != 0; }
// word 1: the first tile of the layer in the tensor of the accumulators
/// word 2: the feature map a pooling reads (the output of the layer): height, width, images
constexpr uint32_t pool_word(uint32_t h, uint32_t w, uint32_t images) { return h | (w << 12) | (images << 24); }
constexpr uint32_t pool_h(uint32_t w) { return w & 0xfff; }
constexpr uint32_t pool_w(uint32_t w) { return (w >> 12) & 0xfff; }
constexpr uint32_t pool_images(uint32_t w) { return w >> 24; }
// word 3: the tile rows of what is sent (of the pooled map, or of the layer)

// ---- the reader: [0] x address, [1] selection tiles address, [2] the core, then per layer ----
constexpr uint32_t reader_fixed_args = 3;
constexpr uint32_t reader_layer_args = 3;  // the address of the quantized weights, of the bias, and `reader_word`
constexpr uint32_t reader_word(uint32_t kt, uint32_t nt, uint32_t nt_all) { return kt | (nt << 12) | (nt_all << 18); }
constexpr uint32_t reader_kt(uint32_t w) { return w & 0xfff; }
constexpr uint32_t reader_nt(uint32_t w) { return (w >> 12) & 0x3f; }
constexpr uint32_t reader_nt_all(uint32_t w) { return w >> 18; }

}  // namespace zkml::network::cv
