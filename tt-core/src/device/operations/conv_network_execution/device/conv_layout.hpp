// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The layout of the program of execute_conv_network, shared by the host and its three kernels: the circular buffers and the
// words of the run-time arguments.
//
// The program runs a network of convolutions, 2 x 2 max poolings and fully connected layers as ONE launch, on a row of `C`
// cores, whatever the sizes of its tensors. Every layer is a matmul `[M_l, K_l] @ [K_l, N_l]` whose rows are the output
// positions of every image. Core `c` has the tile columns `[c * nt_l, (c + 1) * nt_l)` of the weights of layer l, which the host
// has quantized (`N_l` is filled up with zero columns to `C * nt_l` tiles), and computes those columns of the accumulator.
//
// **The output of every layer is in DRAM** (the "store": one tile per 32 rows and 32 channels, column-major). A layer reads the
// output of any earlier layer from there: the one in front of it, another one (a branch), or one it adds (a skip connection).
// Nothing but the piece a core is working on is in its L1, so the sizes of the tensors do not matter:
//
//   * a layer is run in BANDS of `bm` tile rows. For a band the reader fetches the tile rows of the source that the windows of
//     the band read (`c_prev`), and compute builds the matrix of windows from them (`c_act`): a tile of it is
//     `sum_s G_s @ prev_s` for 0/1 SELECTION tiles `G` the host has made ("row r of the window tile is row q of that source
//     tile"). Which tiles go together is in a table, also in DRAM, a piece per band (`c_tab`).
//   * the core's columns are run in CHUNKS of `nc` tile columns, if the weights of all of them do not fit.
//   * the accumulators of a band and a chunk go to DRAM as they are computed (`c_acc`), with their local scaler. When the row
//     of cores has agreed on the scaler of the layer, the accumulators come back from DRAM (`c_accr`), are requantized
//     (`c_own`) and go into the store.
//   * a max pooling behind the layer is done by the writer, from the store into the store of the pooling.
//
// Tiles of a band are in column-major order: tile (m, k) is tile `k * bm + m`.

#pragma once

#include <cstdint>

namespace zkml::network::cv {

constexpr uint32_t c_prev = 0;    // the tile rows of the source a band reads: its channels, column-major
constexpr uint32_t c_g = 1;       // the selection tiles of the whole network, resident
constexpr uint32_t c_qw = 2;      // the quantized weights of a layer: the columns of a chunk
constexpr uint32_t c_acc = 3;     // the accumulators of a band and a chunk, to the writer (a ring)
constexpr uint32_t c_act = 4;     // the matrix of windows of a band (bytes)
constexpr uint32_t c_tab = 5;     // the gather table of a band
constexpr uint32_t c_bf = 6;      // the floats of the bias: the columns of a chunk, one tile row
constexpr uint32_t c_gscale = 7;  // the agreed scaler of a requantization, from the writer
constexpr uint32_t c_one = 9;     // a tile of 1.0f, resident: the scaler 2^0 of the gather
constexpr uint32_t c_skip = 10;   // the tiles a skip connection adds to a band and a chunk
constexpr uint32_t c_accr = 11;   // the accumulators back from DRAM, for the requantization (a ring)
// (12: zkml::network::c_bias, the quantized bias of a chunk)
constexpr uint32_t c_go = 13;     // the writer to the reader: "the source of the layer is complete", "its accumulators are in DRAM"
constexpr uint32_t c_own = 16;       // the requantized bytes of a band and a chunk, to the writer (a ring)
constexpr uint32_t c_scale_out = 19; // the local scaler of a band and a chunk, to the writer
constexpr uint32_t c_mail = 20;      // the mailbox (multi_core_layout.hpp)
constexpr uint32_t c_pin = 21;       // the writer's: the tiles a pooled tile is made from
constexpr uint32_t c_pout = 22;      // the writer's: a pooled tile
constexpr uint32_t c_hdr = 23;       // the reader's: a tile of band headers
constexpr uint32_t c_lut = 24;       // the tables of the table activations, resident (activation_bank.hpp: a table a face)

constexpr uint32_t max_cores = 16;
constexpr uint32_t ring_pages = 8;   // of c_acc, c_accr, c_own
constexpr uint32_t acc_block = 2;    // tiles of a matmul block (layer_sfpu.hpp, `sfpu_bias_block`): what c_acc is padded to
constexpr uint32_t requant_block = 4;  // tiles of a requantization block: what c_accr and c_own are padded to
constexpr uint32_t up_to(uint32_t n, uint32_t block) { return (n + block - 1) / block * block; }

// ---- the gather table of a band, a tile of words (c_tab) ----
// word 0: the tile rows of the band's piece of the source (the tile (s, t) of it is tile `t * rows + s` of c_prev)
// from word `table_first`: for every position of the window, for every tile row m of the band, `S` entries: the source tile row
// (in the piece) and the selection tile. A tile with fewer has entries of the selection tile of zeros.
constexpr uint32_t table_first = 4;
constexpr uint32_t table_entry(uint32_t src_row, uint32_t g) { return src_row | (g << 12); }
constexpr uint32_t entry_src(uint32_t w) { return w & 0xfff; }
constexpr uint32_t entry_g(uint32_t w) { return w >> 12; }
// ---- the headers of the bands of a layer, 256 to a tile of words: four words per band ----
constexpr uint32_t header_words = 4;  // the first source tile row, how many, the first page of its table, the pages of its table
constexpr uint32_t headers_per_tile = 1024 / header_words;

// ---- the compute kernel: [0] layers, [1] the core, [2] the exponent of the scaler of the input, then per layer ----
constexpr uint32_t compute_fixed_args = 3;
constexpr uint32_t compute_layer_args = 6;
/// word 0: tile rows, tile columns of the input, tile columns of a core, ReLU
constexpr uint32_t layer_word(uint32_t mt, uint32_t kt, uint32_t nt, bool relu) { return mt | (kt << 12) | (nt << 24) | (relu ? 1u << 30 : 0u); }
constexpr uint32_t layer_mt(uint32_t w) { return w & 0xfff; }
constexpr uint32_t layer_kt(uint32_t w) { return (w >> 12) & 0xfff; }
constexpr uint32_t layer_nt(uint32_t w) { return (w >> 24) & 0x3f; }
constexpr bool layer_relu(uint32_t w) { return ((w >> 30) & 1) != 0; }
// word 1: the exponent of the scaler of the weights (a signed integer)
/// word 2: the tile rows of a band, the tile columns of a chunk, the entries per tile of the table, "the weights stay for all bands"
constexpr uint32_t piece_word(uint32_t bm, uint32_t nc, uint32_t s, bool resident) { return bm | (nc << 12) | (s << 18) | (resident ? 1u << 22 : 0u); }
constexpr uint32_t piece_bm(uint32_t w) { return w & 0xfff; }
constexpr uint32_t piece_nc(uint32_t w) { return (w >> 12) & 0x3f; }
constexpr uint32_t piece_s(uint32_t w) { return (w >> 18) & 0xf; }
constexpr bool piece_resident(uint32_t w) { return ((w >> 22) & 1) != 0; }
/// word 3: the positions of the window, the tile columns of the channels it reads
constexpr uint32_t window_word(uint32_t taps, uint32_t ct) { return taps | (ct << 8); }
constexpr uint32_t window_taps(uint32_t w) { return w & 0xff; }
constexpr uint32_t window_ct(uint32_t w) { return w >> 8; }
/// word 4: whose scale the input has, and the tensor a skip connection adds (0: none): 1 + the layer of the device, 0 the input
constexpr uint32_t scale_word(uint32_t input_of, uint32_t skip_of) { return input_of | (skip_of << 8); }
constexpr uint32_t scale_input(uint32_t w) { return w & 0xff; }
constexpr uint32_t scale_skip(uint32_t w) { return (w >> 8) & 0xff; }  // (1 + its scale index; 0: no skip connection)
/// word 5: the tile columns of the layer that are not padding, and its activation (network_layout.hpp: the numbers of the
/// activations; ReLU is also the flag of word 0). The last layer has none here: the host requantizes and activates its output.
constexpr uint32_t real_word(uint32_t real, uint32_t activation) { return real | (activation << 16); }
constexpr uint32_t real_tiles(uint32_t w) { return w & 0xffff; }
constexpr uint32_t real_activation(uint32_t w) { return w >> 16; }

// ---- the writer: [0] scalers, [1] accumulators, [2] store address, [3] the core, [4] the nonce, then per layer ----
constexpr uint32_t writer_fixed_args = 5;
constexpr uint32_t writer_layer_args = 8;
/// word 0: tile rows, tile columns of a core, the tile columns that are not padding, "a max pooling follows"
constexpr uint32_t writer_word(uint32_t mt, uint32_t nt, uint32_t real, bool pool) { return mt | (nt << 12) | (real << 18) | (pool ? 1u << 30 : 0u); }
constexpr uint32_t writer_mt(uint32_t w) { return w & 0xfff; }
constexpr uint32_t writer_nt(uint32_t w) { return (w >> 12) & 0x3f; }
constexpr uint32_t writer_real(uint32_t w) { return (w >> 18) & 0xfff; }
constexpr bool writer_pool(uint32_t w) { return ((w >> 30) & 1) != 0; }
// word 1: the first page of the layer in the accumulators; word 2: `piece_word`; word 3: the first page of its output in the store
// word 4: the feature map a pooling reads, height | width << 16; word 5: images; word 6: the first page of the pooled output in the
// store; word 7: its tile rows | the most tiles a pooled tile is made from << 16

// ---- the reader: [0] x, [1] store, [2] selection tiles, [3] tables, [4] accumulators (addresses), [5] the core, then per layer ----
// [6] the tables of the activations (an address)
constexpr uint32_t reader_fixed_args = 7;
constexpr uint32_t reader_layer_args = 12;
// 0: weights address, 1: bias address, 2: `reader_word`, 3: `piece_word`, 4: tile rows, 5: tile columns that are not padding,
// 6: first page in the accumulators, 7: address of the source (x, or the store), 8: its first page, 9: its tile rows | the tile
// columns read << 16, 10: first page of the band headers, 11: 1 + first page of the tensor a skip connection adds (0: none)
constexpr uint32_t reader_word(uint32_t kt, uint32_t nt, uint32_t nt_all) { return kt | (nt << 12) | (nt_all << 18); }
constexpr uint32_t reader_kt(uint32_t w) { return w & 0xfff; }
constexpr uint32_t reader_nt(uint32_t w) { return (w >> 12) & 0x3f; }
constexpr uint32_t reader_nt_all(uint32_t w) { return w >> 18; }

}  // namespace zkml::network::cv
