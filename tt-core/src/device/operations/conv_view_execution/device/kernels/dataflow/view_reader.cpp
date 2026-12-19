// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "device/operations/conv_network_execution/device/conv_profile.hpp"
#include "device/operations/conv_network_execution/device/conv_layout.hpp"
#include "device/operations/conv_view_execution/device/view_layout.hpp"
#include "internal/tt-1xx/cache.h"

// clang-format off
/**
 * @brief Reader of one core of execute_conv_view (view_layout.hpp): everything a core takes from DRAM. Per layer, if the core has
 *        tile rows and tile columns of it:
 *
 *   - when the writer says that the map the layer reads is complete: the floats of the bias and the weights of the core's columns
 *     (`c_bf`, `c_qw`: they stay for the layer); then for every band of its tile rows the rows of the map the band reads, as pages
 *     of 1024 bytes (`c_x`), and the mask of every tile row of the band (`c_mask`);
 *   - when the writer says that the accumulators of the layer are in DRAM (not for the last layer): the core's accumulators, a
 *     tile row after the other, for the requantization (`c_accr`).
 *
 * A layer with a skip connection: for every band the rows of the map it adds (`c_skx`), and for every output tile, behind the
 * mask of its tile row, the tile of the values its rows add (`c_skip`: row `i` of the raster is output (image, oy, ox), whose
 * values are one row of that map; a row that is no output adds zeros). At the start: the tables of the activations (`c_lut`).
 *
 * **Compile-time args**: `[0]` layers, `[1]` the pages of `c_x`, `[2]` the tiles of `c_qw`, `[3]` the tiles of `c_bf`, `[4]` the
 * pages of `c_skx`, `[5]` the tiles of the tables of the activations, then `TensorAccessorArgs` of the store (x has the same), of
 * the masks, of the weights, of the biases, of the accumulators and of the tables.
 * **Runtime args**: view_layout.hpp, "the reader".
 */
// clang-format on

namespace vw = zkml::network::vw;

constexpr uint32_t LAYERS = get_compile_time_arg_val(0);
constexpr uint32_t CAP_X = get_compile_time_arg_val(1);
constexpr uint32_t CAP_QW = get_compile_time_arg_val(2);
constexpr uint32_t CAP_NC = get_compile_time_arg_val(3);
constexpr uint32_t CAP_SX = get_compile_time_arg_val(4);
constexpr uint32_t LUT_TILES = get_compile_time_arg_val(5);
constexpr uint32_t none = 0xffffffffu;
constexpr uint32_t BATCH = 8;  // pages per barrier
constexpr uint32_t f32_tile = 4096, u8_page = 1024, word_tile = 4096;

ZKML_COUNTER(n_go);
ZKML_COUNTER(n_param);
ZKML_COUNTER(n_map);
ZKML_COUNTER(n_acc);
ZKML_COUNTER(n_skip);

// `pages` pages of `cb` from DRAM, then empty pages up to `cap` (a buffer that is filled and emptied whole starts at its start).
template <typename Page>
inline void fill(uint32_t cb, uint32_t pages, uint32_t cap, uint32_t bytes, Page&& page) {
    for (uint32_t done = 0; done < pages; done += BATCH) {
        const uint32_t n = pages - done < BATCH ? pages - done : BATCH;
        cb_reserve_back(cb, n);
        const uint32_t dst = get_write_ptr(cb);
        for (uint32_t i = 0; i < n; i++) {
            noc_async_read(page(done + i), dst + i * bytes, bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb, n);
    }
    if (cap > pages) {
        cb_reserve_back(cb, cap - pages);
        cb_push_back(cb, cap - pages);
    }
}

inline void wait_go() {
    ZKML_COUNT(n_go);
    cb_wait_front(vw::c_go, 1);
    cb_pop_front(vw::c_go, 1);
}

void kernel_main() {
    constexpr auto map_args = TensorAccessorArgs<6>();
    constexpr auto mask_args = TensorAccessorArgs<map_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto acc_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto lut_args = TensorAccessorArgs<acc_args.next_compile_time_args_offset()>();
    const auto masks = TensorAccessor(mask_args, get_arg_val<uint32_t>(2), word_tile);
    const auto accs = TensorAccessor(acc_args, get_arg_val<uint32_t>(3), word_tile);

    // the tables of the activations: resident for the whole program (the pack RISC-V of the core waits for them, act_lut.hpp)
    if constexpr (LUT_TILES != 0) {
        const auto lut = TensorAccessor(lut_args, get_arg_val<uint32_t>(4), u8_page);
        fill(zkml::network::cv::c_lut, LUT_TILES, LUT_TILES, u8_page, [&](uint32_t t) { return lut.get_noc_addr(t); });
    }
    const auto map_store = TensorAccessor(map_args, get_arg_val<uint32_t>(1), u8_page);  // (a skip connection adds a map of the store)
    const uint32_t skx = CAP_SX != 0 ? get_write_ptr(vw::c_skx) : 0;

    for (uint32_t l = 0; l < LAYERS; l++) {
        const uint32_t a = vw::reader_fixed_args + vw::reader_layer_args * l;
        const uint32_t Kt = get_arg_val<uint32_t>(a + 2) & 0xffff, Nt = get_arg_val<uint32_t>(a + 2) >> 16;
        const uint32_t n0 = get_arg_val<uint32_t>(a + 3) & 0xffff, nc = get_arg_val<uint32_t>(a + 3) >> 16;
        const uint32_t m0 = get_arg_val<uint32_t>(a + 4) & 0xffff, mt = get_arg_val<uint32_t>(a + 4) >> 16;
        const uint32_t bm = get_arg_val<uint32_t>(a + 5) & 0xffff, chunk = get_arg_val<uint32_t>(a + 5) >> 16, acc_first = get_arg_val<uint32_t>(a + 6);
        const uint32_t map_first = get_arg_val<uint32_t>(a + 8), base = get_arg_val<uint32_t>(a + 9), step = get_arg_val<uint32_t>(a + 10);
        const uint32_t tail = get_arg_val<uint32_t>(a + 11), mask_first = get_arg_val<uint32_t>(a + 12);
        const uint32_t Mt = get_arg_val<uint32_t>(a + 13), last_rows = get_arg_val<uint32_t>(a + 14), s_cb = get_arg_val<uint32_t>(a + 15);
        const auto map = TensorAccessor(map_args, get_arg_val<uint32_t>(a + 7), u8_page);
        const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(a), u8_page);
        const auto b = TensorAccessor(b_args, get_arg_val<uint32_t>(a + 1), f32_tile);
        const bool mine = mt != 0 && nc != 0;
        const uint32_t plane_bytes = get_arg_val<uint32_t>(a + 23), planes = get_arg_val<uint32_t>(a + 24) & 0xffff, seg_pages = get_arg_val<uint32_t>(a + 24) >> 16;
        // a skip connection: the map it adds and the raster of the output rows
        const uint32_t sk_first = get_arg_val<uint32_t>(a + 16), sk_cb = get_arg_val<uint32_t>(a + 17), sk_rpi = get_arg_val<uint32_t>(a + 18);
        const uint32_t sk_pw = get_arg_val<uint32_t>(a + 19) & 0xffff, sk_pad = get_arg_val<uint32_t>(a + 19) >> 16;
        const uint32_t r_pw = get_arg_val<uint32_t>(a + 20) & 0xffff, r_oh = get_arg_val<uint32_t>(a + 20) >> 16, r_rpi = get_arg_val<uint32_t>(a + 21);
        const uint32_t r_ow = get_arg_val<uint32_t>(a + 22) & 0xffff, images = get_arg_val<uint32_t>(a + 22) >> 16;
        // the row of the skip map that output row `row` of the raster adds (`none`: it is no output)
        auto skip_row = [&](uint32_t row) {
            const uint32_t b = row / r_rpi, q = row % r_rpi, oy = q / r_pw, ox = q % r_pw;
            return b < images && oy < r_oh && ox < r_ow ? b * sk_rpi + (oy + sk_pad) * sk_pw + ox + sk_pad : none;
        };

        wait_go();  // every core has written the map the layer reads
        if (mine) {
            {
                ZKML_COUNT(n_param);
                fill(vw::c_bf, nc, CAP_NC, f32_tile, [&](uint32_t t) { return b.get_noc_addr(n0 + t); });
            }
            for (uint32_t q0 = 0; q0 < nc; q0 += chunk) {
            const uint32_t ncc = nc - q0 < chunk ? nc - q0 : chunk;
            {
                ZKML_COUNT(n_param);
                fill(vw::c_qw, Kt * ncc, CAP_QW, u8_page, [&](uint32_t t) { return w.get_noc_addr((t / ncc) * Nt + n0 + q0 + t % ncc); });
            }
            for (uint32_t ma = 0; ma < mt; ma += bm) {
                const uint32_t rows = mt - ma < bm ? mt - ma : bm;
                {
                    ZKML_COUNT(n_map);
                    // the rows of the map from the first row of the band's first output row to the last row of its last one that exists
                    const uint32_t valid = 32 * rows - (m0 + ma + rows == Mt ? 32 - last_rows : 0);
                    const uint32_t first = base + (m0 + ma) * step;
                    const uint32_t bytes = (valid - 1) * s_cb + tail;
                    const uint32_t page0 = map_first + first / u8_page, pages = (first % u8_page + bytes + u8_page - 1) / u8_page;
                    if (planes == 1) {
                        fill(vw::c_x, pages, CAP_X, u8_page, [&](uint32_t t) { return map.get_noc_addr(page0 + t); });
                    } else {
                        // the same rows of every plane, a plane after the other
                        cb_reserve_back(vw::c_x, CAP_X);
                        const uint32_t dst = get_write_ptr(vw::c_x);
                        for (uint32_t r = 0; r < planes; r++) {
                            for (uint32_t t = 0; t < pages; t++) {
                                noc_async_read(map.get_noc_addr(page0 + r * (plane_bytes / u8_page) + t), dst + (r * seg_pages + t) * u8_page, u8_page);
                                if ((t & (BATCH - 1)) == BATCH - 1) {
                                    noc_async_read_barrier();
                                }
                            }
                        }
                        noc_async_read_barrier();
                        cb_push_back(vw::c_x, CAP_X);
                    }
                }
                // a skip connection: the rows of its map from the one the first output of the band adds to the one the last adds
                uint32_t sk_byte0 = 0;  // of the store: the first byte of c_skx
                if (sk_first != 0) {
                    ZKML_COUNT(n_skip);
                    uint32_t lo = none, hi = 0;
                    for (uint32_t j = 0; j < 32 * rows; j++) {
                        const uint32_t s = skip_row(32 * (m0 + ma) + j);
                        if (s != none) {
                            lo = lo == none ? s : lo;
                            hi = s;
                        }
                    }
                    if (lo != none) {
                        const uint32_t page0 = (sk_first - 1) + lo * sk_cb / u8_page, page1 = (sk_first - 1) + ((hi + 1) * sk_cb - 1) / u8_page;
                        sk_byte0 = (page0 - (sk_first - 1)) * u8_page;  // of the map
                        for (uint32_t pg = page0; pg <= page1; pg++) {
                            noc_async_read(map_store.get_noc_addr(pg), skx + (pg - page0) * u8_page, u8_page);
                            if (((pg - page0) & (BATCH - 1)) == BATCH - 1) {
                                noc_async_read_barrier();
                            }
                        }
                        noc_async_read_barrier();
                        invalidate_l1_cache();  // the NoC wrote the rows this RISC-V reads
                    }
                }
                for (uint32_t r = 0; r < rows; r++) {
                    cb_reserve_back(vw::c_mask, 1);
                    noc_async_read(masks.get_noc_addr(mask_first + m0 + ma + r), get_write_ptr(vw::c_mask), word_tile);
                    noc_async_read_barrier();
                    cb_push_back(vw::c_mask, 1);
                    if (sk_first != 0) {
                        // the tiles of the tile row: row j of tile n is the 32 bytes of its row of the skip map from the tile's
                        // first channel on (a tile is four faces of 16 x 16: the left halves of 16 rows, then the right ones)
                        ZKML_COUNT(n_skip);
                        uint32_t from[32];
                        for (uint32_t j = 0; j < 32; j++) {
                            const uint32_t s = skip_row(32 * (m0 + ma + r) + j);
                            from[j] = s == none ? 0 : skx + s * sk_cb - sk_byte0;
                        }
                        for (uint32_t n = q0; n < q0 + ncc; n++) {
                            cb_reserve_back(vw::c_skip, 1);
                            const uint32_t tile = get_write_ptr(vw::c_skip);
                            for (uint32_t j = 0; j < 32; j++) {
                                volatile tt_l1_ptr uint32_t* left = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + (j >> 4) * 512 + (j & 15) * 16);
                                volatile tt_l1_ptr uint32_t* right = left + 64;
                                if (from[j] != 0) {
                                    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from[j] + 32 * (n0 + n));
                                    left[0] = s[0], left[1] = s[1], left[2] = s[2], left[3] = s[3];
                                    right[0] = s[4], right[1] = s[5], right[2] = s[6], right[3] = s[7];
                                } else {
                                    left[0] = 0, left[1] = 0, left[2] = 0, left[3] = 0;
                                    right[0] = 0, right[1] = 0, right[2] = 0, right[3] = 0;
                                }
                            }
                            [[maybe_unused]] const uint32_t settled = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + u8_page - 4);  // in L1
                            cb_push_back(vw::c_skip, 1);
                        }
                    }
                }
            }
            }
        }
        if (l + 1 == LAYERS) {
            break;  // the host requantizes the accumulators of the last layer
        }
        wait_go();  // the accumulators of the layer are in DRAM
        if (mine) {
            ZKML_COUNT(n_acc);
            const uint32_t tiles = mt * nc;
            for (uint32_t done = 0; done < tiles; done += vw::requant_block) {
                const uint32_t k = tiles - done < vw::requant_block ? tiles - done : vw::requant_block;
                cb_reserve_back(vw::c_accr, vw::requant_block);
                const uint32_t dst = get_write_ptr(vw::c_accr);
                for (uint32_t i = 0; i < k; i++) {
                    const uint32_t t = done + i;  // tile (t / nc, t % nc) of the core
                    noc_async_read(accs.get_noc_addr(acc_first + (n0 + t % nc) * Mt + m0 + t / nc), dst + i * word_tile, word_tile);
                }
                noc_async_read_barrier();
                cb_push_back(vw::c_accr, vw::requant_block);  // (whole blocks: the ring stays aligned)
            }
        }
    }
    ZKML_COUNT_EMIT("V_RD_GO", n_go);
    ZKML_COUNT_EMIT("V_RD_PARAM", n_param);
    ZKML_COUNT_EMIT("V_RD_MAP", n_map);
    ZKML_COUNT_EMIT("V_RD_ACC", n_acc);
    ZKML_COUNT_EMIT("V_RD_SKIP", n_skip);
}
