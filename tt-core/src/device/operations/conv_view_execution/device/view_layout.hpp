// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The layout of the program of execute_conv_view, shared by the host and its three kernels: the circular buffers and the
// words of the run-time arguments.
//
// The program runs a network of convolutions (any stride, depthwise or not), 2 x 2 max poolings and fully connected layers as ONE launch on a
// set of cores, like execute_conv_network (conv_layout.hpp), with two differences:
//
// **A layer reads its windows in place.** The output of a layer is in DRAM as a MAP: a row per position, its channels in
// a row (`cb` bytes: whole tiles of channels), the positions of an image in raster order WITH the padding the layer
// behind it has (`ph x pw` positions per image; the padding is rows of zeros, written once by the host). A window at one
// tap is then the map shifted by a constant number of rows, and the activations of (tile row, tap, tile of channels) are
// 32 rows of the map itself: unpacker 1 reads them where they are, in its tileize mode (benchmarks/conv_view). No matrix
// of windows is made.
//
// Every layer is `out[i] = sum over the taps t of map[i * S + offset(t)] @ W_t`, with `offset(t) = (t / KW) * pw + t % KW`
// from the first row the layer reads:
//   * a convolution `KH x KW` (stride 1; a stride: "planes" below): S = 1, and output row `i` is the window whose top left corner is position `i`
//     of the padded raster. The rows that are no output (the corner in the padding on the right or below) are computed and
//     ignored: a MASK tile per tile row keeps them out of the scaler, and the writer does not store them.
//   * a fully connected layer on a map `h x w`: a window of the whole map, `KH x KW = h x w`, S = the rows of an image, so
//     output row `i` is image `i`. (One behind a fully connected layer: a map of 1 x 1.)
//
// **The cores are a grid of every layer's own.** A layer of `Mt` tile rows and `Nt` tile columns runs on `R x C` cores:
// core `k < R * C` has the tile rows `[r * mt, (r + 1) * mt)` and the tile columns `[c * nc, (c + 1) * nc)`, `r = k / C`,
// `c = k % C`; the other cores have nothing in that layer. A core's columns are run in CHUNKS of `chunk` tile columns, whose
// weights stay in its L1 for the chunk; inside a chunk its rows are run in BANDS of `bm` tile rows, for which the reader
// fetches the rows of the map they read. The tiles of a core are computed in the order (chunk, tile row, tile column).
//
// **Planes: a convolution with a stride s > 1, without rows that are computed for nothing.** The map such a layer reads is
// stored as s planes, plane r the lines Y = r, r + s, ... of all its images, a line after the other (the width pw a multiple
// of s; a plane a multiple of 32 rows, so of 1024 bytes). Output (b, oy, x) of the layer is row j = (b * lines + oy) * (pw / s) + x
// of its raster (lines: the lines of an image in a plane), and position (ky, kx) of its window is row
// s * j + (ky / s) * pw + kx of plane ky % s: again a view with a constant stride, s rows. A band has the same rows of every
// plane, a plane after the other in `c_x`. A map with one plane is the map as described above.
//
// **Branches: a map with several readers.** The output of a layer is one map, whatever reads it: the layer behind it, a
// layer further on (`input_from`), a pooling, a skip connection. Its padding is the largest of its convolutions; a
// convolution with less starts its windows that much further in (`plane_inset`). It is in planes only if every reader is a
// convolution with the same stride s > 1. Otherwise it has one plane, and a convolution with a stride s > 1 reads it as the
// view with the row stride s: output (b, oy, x) is row (b * lines / s + oy) * pw + x of a raster as wide as the map (lines:
// the lines of an image, a multiple of s), of which the rows x >= ow are computed for nothing.
//
// **A depthwise convolution**: an output channel reads its own channel only, so of the tiles of channels of a position of the
// window only the one of the output tile gives a product; its weights are one tile per position and tile column, the weights
// of the 32 channels on the diagonal.
//
// **A skip connection** adds the output of an earlier layer to the accumulators: the reader makes, for every output tile,
// the tile of the values its rows add, out of the rows of that layer's map (row `i` of the raster is output (image, oy, ox),
// which is one row of the map), and compute starts the accumulator from it (execute_conv_network: `acc_init`).
//
// As in execute_conv_network: the accumulators go to DRAM as they are computed, with the local scaler of the core; when
// all the cores have agreed on the scaler of the layer (the mailbox of multi_core_layout.hpp, along a row of the cores
// and then along a column), they come back, are requantized, and the writer puts the rows that are outputs into the map
// of the layer. A max pooling behind a layer is done by the writers, from that map into the map of the pooling.

#pragma once

#include <cstdint>

namespace zkml::network::vw {

constexpr uint32_t c_x = 0;       // the rows of the map a band reads: pages of 1024 bytes, row-major
constexpr uint32_t c_qw = 2;      // the quantized weights of the core's columns of a layer: tiles [Kt][nc]
constexpr uint32_t c_acc = 3;     // the accumulators, to the writer (a ring)
constexpr uint32_t c_mask = 4;    // the mask of a tile row: 0x7fffffff where the row is an output, 0 where not (a ring)
constexpr uint32_t c_skx = 5;     // the reader's: the rows of the map a skip connection adds to a band, pages of 1024 bytes
constexpr uint32_t c_bf = 6;      // the floats of the bias of the core's columns, one tile row
constexpr uint32_t c_gscale = 7;  // the agreed scaler of a requantization, from the writer
constexpr uint32_t c_skip = 10;   // the tiles a skip connection adds, one per output tile, made by the reader (a ring)
constexpr uint32_t c_accr = 11;   // the accumulators back from DRAM, for the requantization (a ring)
// (12: zkml::network::c_bias, the quantized bias of the core's columns)
constexpr uint32_t c_go = 13;     // the writer to the reader: "the source of the layer is complete", "its accumulators are in DRAM"
constexpr uint32_t c_own = 16;       // the requantized bytes, to the writer (a ring)
constexpr uint32_t c_scale_out = 19; // the local scaler of the core, to the writer
constexpr uint32_t c_mail = 20;      // the mailbox (multi_core_layout.hpp)
constexpr uint32_t c_stage = 21;     // the writer's: the rows it is about to write into a map
constexpr uint32_t c_pin = 22;       // the writer's: the two lines of a map a pooled line is made from
// (24: zkml::network::cv::c_lut, the tables of the table activations, resident)

constexpr uint32_t ring_pages = 8;     // of c_acc, c_accr, c_own, c_mask
constexpr uint32_t requant_block = 4;  // tiles of a requantization block: what c_accr and c_own are padded to
constexpr uint32_t stage_bytes = 8192; // of c_stage
constexpr uint32_t max_mail_group = 16;  // cores of a row, and of a column, of the mailbox (multi_core_layout.hpp)

// ---- the compute kernel: [0] layers, [1] the exponent of the scaler of the input, then per layer ----
constexpr uint32_t compute_fixed_args = 2;
constexpr uint32_t compute_layer_args = 10;
/// word 0: the window (KW, KH), the tile columns of the channels it reads, ReLU
constexpr uint32_t geo_word(uint32_t kw, uint32_t kh, uint32_t ct, bool relu) { return kw | (kh << 8) | (ct << 16) | (relu ? 1u << 28 : 0u); }
constexpr uint32_t geo_kw(uint32_t w) { return w & 0xff; }
constexpr uint32_t geo_kh(uint32_t w) { return (w >> 8) & 0xff; }
constexpr uint32_t geo_ct(uint32_t w) { return (w >> 16) & 0xfff; }
constexpr bool geo_relu(uint32_t w) { return ((w >> 28) & 1) != 0; }
// word 1: the exponent of the scaler of the weights (a signed integer)
// word 2: the width of the padded raster the layer reads
/// word 3: the bytes of a row of the map in units of 16, and S (the rows of the map from one output row to the next)
constexpr uint32_t row_word(uint32_t cb16, uint32_t s) { return cb16 | (s << 12); }
constexpr uint32_t row_cb16(uint32_t w) { return w & 0xfff; }
constexpr uint32_t row_s(uint32_t w) { return w >> 12; }
// word 4: conv_layout.hpp `scale_word` (whose scale the input has); word 5: `real_word` (tile columns that are not padding, activation)
/// word 6 (of the core): its tile rows, the tile rows of a band, and the rows of its last tile row that exist (32: all)
constexpr uint32_t rows_word(uint32_t mt, uint32_t bm, uint32_t last_rows) { return mt | (bm << 12) | (last_rows << 24); }
constexpr uint32_t rows_mt(uint32_t w) { return w & 0xfff; }
constexpr uint32_t rows_bm(uint32_t w) { return (w >> 12) & 0xfff; }
constexpr uint32_t rows_last(uint32_t w) { return w >> 24; }
/// word 7 (of the core): its tile columns, its first tile column, and where the first row of a band is in its first page (units of 16 bytes)
constexpr uint32_t cols_word(uint32_t nc, uint32_t n0, uint32_t off16) { return nc | (n0 << 8) | (off16 << 24); }
constexpr uint32_t cols_nc(uint32_t w) { return w & 0xff; }
constexpr uint32_t cols_n0(uint32_t w) { return (w >> 8) & 0xffff; }
constexpr uint32_t cols_off16(uint32_t w) { return w >> 24; }
// word 8: the tile columns of a chunk
/// word 9: the planes of the map the layer reads (the stride of a convolution, 1 otherwise), whether it is depthwise, and the
/// pages of 1024 bytes a plane has in the piece of the map of a band
/// (and how much more padding the map has than the layer: the window starts that many lines and columns further in)
constexpr uint32_t plane_word(uint32_t planes, bool depthwise, uint32_t seg_pages, uint32_t inset) { return planes | (depthwise ? 1u << 8 : 0u) | (inset << 9) | (seg_pages << 16); }
constexpr uint32_t plane_count(uint32_t w) { return w & 0xff; }
constexpr bool plane_depthwise(uint32_t w) { return ((w >> 8) & 1) != 0; }
constexpr uint32_t plane_inset(uint32_t w) { return (w >> 9) & 0x7f; }
constexpr uint32_t plane_seg_pages(uint32_t w) { return w >> 16; }

// ---- the reader: [0] x, [1] store, [2] masks, [3] accumulators, [4] the tables of the activations (addresses), then per layer ----
constexpr uint32_t reader_fixed_args = 5;
constexpr uint32_t reader_layer_args = 25;
// 0: weights address, 1: bias address, 2: Kt | Nt << 16, 3: n0 | nc << 16 (the core), 4: m0 | mt << 16 (the core), 5: bm | chunk << 16,
// 6: first page of the layer in the accumulators, 7: address of the map it reads (x, or the store), 8: its first page,
// 9: bytes from the start of the map to the first row output row 0 reads, 10: bytes of the map per tile row (32 * S * cb),
// 11: bytes behind the first row of the last output row of a band that it reads ((span of the window + 1) * cb),
// 12: first page of the masks of the layer, 13: tile rows of the layer, 14: the rows of the last tile row that exist,
// 15: S * cb (bytes of the map from one output row to the next)
// a skip connection: 16: 1 + the first page of the map it adds (0: none), 17: the bytes of a row of that map, 18: its rows per
// image, 19: its pw | pad << 16; the raster of the output rows: 20: pw | oh << 16, 21: rows per image, 22: ow | images << 16
// the planes of the map it reads: 23: the bytes of a plane (a multiple of 1024), 24: planes | the pages of a plane in a band << 16

// ---- the writer: [0] scalers, [1] accumulators, [2] store (addresses), [3] the core, [4] the nonce, [5] the columns of
// ---- the mail grid, then per layer; then the NoC coordinates (x, y) of every core ----
constexpr uint32_t writer_fixed_args = 6;
constexpr uint32_t writer_layer_args = 19;
// 0: Mt | Nt << 16, 1: first page of the layer in the accumulators, 2: m0 | mt << 16, 3: n0 | nc << 16 (the core),
// 4: flags (bit 0: the output goes into a map; bit 1: a max pooling follows) | chunk << 8,
// the raster of the output rows: 5: pw | oh << 16, 6: rows per image, 7: ow | images << 16,
// the map the output goes into: 8: first page, 9: pw | pad << 16 | planes << 24, 10: rows of an image in a plane, 11: bytes of a row,
// the pooling: 12: first page of its map, 13: pw | pad << 16 | planes << 24, 14: rows of an image in a plane, 15: the core's first
// pooled line | lines << 16 (a line: an image row of the pooled map), 16: the pooled lines of an image | its positions in a line << 16,
// 17: the rows of a plane of the map the output goes into, 18: of the map of the pooling
/// The row of a map that holds position (image b, line Y, column X) of its padded images (see "planes" above).
constexpr uint32_t map_row(uint32_t b, uint32_t Y, uint32_t X, uint32_t pw, uint32_t image_rows, uint32_t planes, uint32_t plane_rows) {
    return planes == 1 ? b * image_rows + Y * pw + X : (Y % planes) * plane_rows + b * image_rows + (Y / planes) * pw + X;
}
constexpr uint32_t flag_store = 1, flag_pool = 2;

}  // namespace zkml::network::vw
