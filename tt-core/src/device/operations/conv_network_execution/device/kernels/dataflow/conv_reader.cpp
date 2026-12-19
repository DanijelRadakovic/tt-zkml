// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "device/operations/conv_network_execution/device/conv_profile.hpp"
#include "api/dataflow/dataflow_api.h"
#include "device/operations/conv_network_execution/device/conv_layout.hpp"
#include "internal/tt-1xx/cache.h"

// clang-format off
/**
 * @brief Reader of one core of execute_conv_network (conv_layout.hpp): everything a core takes out of DRAM.
 *
 * Per layer, when the writer says that the source of the layer is complete (`c_go`):
 *   - for every band: the header of the band; the tile rows of the source its windows read (`c_prev`); its gather table (`c_tab`);
 *     for every chunk of the core's columns: the quantized weights and the bias of the chunk (once per layer if they stay for all
 *     bands), and the tiles a skip connection adds;
 *   - when the writer says that the accumulators of the layer are in DRAM (not for the last layer): the accumulators of the columns
 *     that are not padding, band by band and chunk by chunk, for the requantization (`c_accr`).
 *
 * **Compile-time args**: `[0]` layers, `[1]` selection tiles, `[2]` CAP_PREV, `[3]` CAP_TAB, `[4]` CAP_QW, `[5]` CAP_BF, `[6]` CAP_SKIP,
 * then `TensorAccessorArgs` of the store (x has the same), of the selection tiles, of the tables, of the weights, of the biases and of
 * the accumulators.
 * **Runtime args**: conv_layout.hpp, "the reader".
 */
// clang-format on

namespace cv = zkml::network::cv;

constexpr uint32_t LAYERS = get_compile_time_arg_val(0);
constexpr uint32_t G_TILES = get_compile_time_arg_val(1);
constexpr uint32_t CAP_PREV = get_compile_time_arg_val(2);
constexpr uint32_t CAP_TAB = get_compile_time_arg_val(3);
constexpr uint32_t CAP_QW = get_compile_time_arg_val(4);
constexpr uint32_t CAP_BF = get_compile_time_arg_val(5);
constexpr uint32_t CAP_SKIP = get_compile_time_arg_val(6);
constexpr uint32_t LUT_TILES = get_compile_time_arg_val(7);  // the tables of the table activations (0: none)
constexpr uint32_t BATCH = 8;  // tiles per barrier
constexpr uint32_t f32_tile = 4096, u8_tile = 1024, word_tile = 4096;

// `tiles` pages of `cb` from DRAM, then empty pages up to `cap` (a buffer that is filled and emptied whole starts at its start).
template <typename Page>
inline void fill(uint32_t cb, uint32_t tiles, uint32_t cap, uint32_t bytes, Page&& page) {
    for (uint32_t done = 0; done < tiles; done += BATCH) {
        const uint32_t n = tiles - done < BATCH ? tiles - done : BATCH;
        cb_reserve_back(cb, n);
        const uint32_t dst = get_write_ptr(cb);
        for (uint32_t i = 0; i < n; i++) {
            noc_async_read(page(done + i), dst + i * bytes, bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb, n);
    }
    if (cap > tiles) {
        cb_reserve_back(cb, cap - tiles);
        cb_push_back(cb, cap - tiles);
    }
}

// The cycles of the reader over the whole program (conv_profile.hpp): waiting for the writer's "go" (every core is done with
// what comes before), fetching the weights and the bias, the piece of the source and the table of a band, the accumulators.
ZKML_COUNTER(n_go);
ZKML_COUNTER(n_param);
ZKML_COUNTER(n_src);
ZKML_COUNTER(n_acc);

inline void wait_go() {
    ZKML_COUNT(n_go);
    cb_wait_front(cv::c_go, 1);
    cb_pop_front(cv::c_go, 1);
}

void kernel_main() {
    const uint32_t col = get_arg_val<uint32_t>(5);
    constexpr auto act_args = TensorAccessorArgs<8>();
    constexpr auto g_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();
    constexpr auto tab_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<tab_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto acc_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto lut_args = TensorAccessorArgs<acc_args.next_compile_time_args_offset()>();
    const auto store = TensorAccessor(act_args, get_arg_val<uint32_t>(1), u8_tile);
    const auto tables = TensorAccessor(tab_args, get_arg_val<uint32_t>(3), word_tile);
    const auto accs = TensorAccessor(acc_args, get_arg_val<uint32_t>(4), word_tile);

    // the selection tiles: resident for the whole program
    if constexpr (G_TILES != 0) {
        const auto g = TensorAccessor(g_args, get_arg_val<uint32_t>(2), u8_tile);
        fill(cv::c_g, G_TILES, G_TILES, u8_tile, [&](uint32_t t) { return g.get_noc_addr(t); });
    }
    // the tables of the activations: resident for the whole program (the pack RISC-V of the core waits for them, act_lut.hpp)
    if constexpr (LUT_TILES != 0) {
        const auto lut = TensorAccessor(lut_args, get_arg_val<uint32_t>(6), u8_tile);
        fill(cv::c_lut, LUT_TILES, LUT_TILES, u8_tile, [&](uint32_t t) { return lut.get_noc_addr(t); });
    }
    const uint32_t hdr_addr = get_write_ptr(cv::c_hdr);
    volatile tt_l1_ptr uint32_t* hdr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_addr);

    for (uint32_t l = 0; l < LAYERS; l++) {
        const uint32_t a = cv::reader_fixed_args + cv::reader_layer_args * l;
        const uint32_t word = get_arg_val<uint32_t>(a + 2), piece = get_arg_val<uint32_t>(a + 3);
        const uint32_t Kt = cv::reader_kt(word), nt = cv::reader_nt(word), Nt = cv::reader_nt_all(word), c0 = col * nt;
        const uint32_t bm = cv::piece_bm(piece), nc = cv::piece_nc(piece);
        const bool resident = cv::piece_resident(piece);
        const uint32_t mt = get_arg_val<uint32_t>(a + 4), real = get_arg_val<uint32_t>(a + 5), acc_first = get_arg_val<uint32_t>(a + 6);
        const uint32_t src_first = get_arg_val<uint32_t>(a + 8), src_word = get_arg_val<uint32_t>(a + 9);
        const uint32_t src_mt = src_word & 0xffff, src_ct = src_word >> 16;
        const uint32_t hdr_first = get_arg_val<uint32_t>(a + 10), skip_arg = get_arg_val<uint32_t>(a + 11);
        const auto source = TensorAccessor(act_args, get_arg_val<uint32_t>(a + 7), u8_tile);
        const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(a), u8_tile);
        const auto b = TensorAccessor(b_args, get_arg_val<uint32_t>(a + 1), f32_tile);
        const uint32_t bands = (mt + bm - 1) / bm, chunks = (nt + nc - 1) / nc;

        // the weights and the bias of the columns [j0, j0 + n) of the core
        auto parameters = [&](uint32_t j0, uint32_t n) {
            ZKML_COUNT(n_param);
            fill(cv::c_bf, n, CAP_BF, f32_tile, [&](uint32_t t) { return b.get_noc_addr(c0 + j0 + t); });
            fill(cv::c_qw, Kt * n, CAP_QW, u8_tile, [&](uint32_t t) { return w.get_noc_addr((t / n) * Nt + c0 + j0 + t % n); });
        };

        wait_go();  // every core has written the output the layer reads
        if (resident) {
            parameters(0, nt);
        }
        for (uint32_t band = 0; band < bands; band++) {
            const uint32_t m0 = band * bm, rows = mt - m0 < bm ? mt - m0 : bm;
            {
            ZKML_COUNT(n_src);  // the piece of the source and the table of the band
            if (band % cv::headers_per_tile == 0) {
                noc_async_read(tables.get_noc_addr(hdr_first + band / cv::headers_per_tile), hdr_addr, word_tile);
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
            const uint32_t h = (band % cv::headers_per_tile) * cv::header_words;
            const uint32_t s0 = hdr[h], s_rows = hdr[h + 1], tab_first = hdr[h + 2], tab_pages = hdr[h + 3];
            // the piece of the source: tile (s, t) is tile t * s_rows + s
            fill(cv::c_prev, s_rows * src_ct, CAP_PREV, u8_tile, [&](uint32_t t) {
                return source.get_noc_addr(src_first + (t / s_rows) * src_mt + s0 + t % s_rows);
            });
            fill(cv::c_tab, tab_pages, CAP_TAB, word_tile, [&](uint32_t t) { return tables.get_noc_addr(tab_first + t); });
            }
            for (uint32_t chunk = 0; chunk < chunks; chunk++) {
                const uint32_t j0 = chunk * nc, n = nt - j0 < nc ? nt - j0 : nc;
                if (!resident) {
                    parameters(j0, n);
                }
                if (skip_arg != 0) {
                    // the tiles the skip connection adds to the accumulators of this band and chunk, in their order; the columns
                    // that are padding have no tiles in the store: zeros
                    const uint32_t tiles = rows * n;
                    cb_reserve_back(cv::c_skip, CAP_SKIP);
                    const uint32_t dst = get_write_ptr(cv::c_skip);
                    for (uint32_t t = 0; t < tiles; t++) {
                        const uint32_t j = c0 + j0 + t / rows;
                        if (j < real) {
                            noc_async_read(store.get_noc_addr(skip_arg - 1 + j * mt + m0 + t % rows), dst + t * u8_tile, u8_tile);
                        } else {
                            volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + t * u8_tile);
                            for (uint32_t i = 0; i < u8_tile / 4; i++) {
                                z[i] = 0;
                            }
                        }
                        if ((t & 7) == 7) {
                            noc_async_read_barrier();
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(cv::c_skip, CAP_SKIP);
                }
            }
        }
        if (l + 1 == LAYERS) {
            break;  // the host requantizes the accumulators of the last layer
        }
        wait_go();  // the accumulators of the layer are in DRAM
        ZKML_COUNT(n_acc);
        for (uint32_t band = 0; band < bands; band++) {
            const uint32_t m0 = band * bm, rows = mt - m0 < bm ? mt - m0 : bm;
            for (uint32_t chunk = 0; chunk < chunks; chunk++) {
                const uint32_t j0 = chunk * nc, n = nt - j0 < nc ? nt - j0 : nc;
                const uint32_t first = c0 + j0, mine = first < real ? (real - first < n ? real - first : n) : 0;
                const uint32_t tiles = mine * rows;
                for (uint32_t done = 0; done < tiles; done += cv::requant_block) {
                    const uint32_t k = tiles - done < cv::requant_block ? tiles - done : cv::requant_block;
                    cb_reserve_back(cv::c_accr, cv::requant_block);
                    const uint32_t dst = get_write_ptr(cv::c_accr);
                    for (uint32_t i = 0; i < k; i++) {
                        const uint32_t t = done + i;
                        noc_async_read(accs.get_noc_addr(acc_first + (first + t / rows) * mt + m0 + t % rows), dst + i * word_tile, word_tile);
                    }
                    noc_async_read_barrier();
                    cb_push_back(cv::c_accr, cv::requant_block);  // (whole blocks: the ring stays aligned)
                }
            }
        }
    }
    ZKML_COUNT_EMIT("N_RD_GO", n_go);
    ZKML_COUNT_EMIT("N_RD_PARAM", n_param);
    ZKML_COUNT_EMIT("N_RD_SRC", n_src);
    ZKML_COUNT_EMIT("N_RD_ACC", n_acc);
}
