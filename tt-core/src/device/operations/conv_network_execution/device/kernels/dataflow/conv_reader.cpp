// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "device/operations/conv_network_execution/device/conv_layout.hpp"

// clang-format off
/**
 * @brief Reader of one core of execute_conv_network (conv_layout.hpp): the input of layer 0, the selection tiles, and per layer the
 *        core's columns of the quantized weights and of the bias.
 *
 * **Compile-time args**: `[0]` layers, `[1]` tile rows of x, `[2]` tile columns of x, `[3]` selection tiles, `[4]` CAP_QW, `[5]` CAP_BF,
 * then `TensorAccessorArgs` of x, of the selection tiles, of the weights and of the biases.
 * **Runtime args**: conv_layout.hpp, "the reader".
 */
// clang-format on

namespace cv = zkml::network::cv;

constexpr uint32_t LAYERS = get_compile_time_arg_val(0);
constexpr uint32_t MT0 = get_compile_time_arg_val(1);
constexpr uint32_t KT0 = get_compile_time_arg_val(2);
constexpr uint32_t G_TILES = get_compile_time_arg_val(3);
constexpr uint32_t CAP_QW = get_compile_time_arg_val(4);
constexpr uint32_t CAP_BF = get_compile_time_arg_val(5);
constexpr uint32_t BATCH = 8;  // tiles per barrier

template <typename Page>
inline void fill(uint32_t cb, uint32_t tiles, uint32_t bytes, Page&& page) {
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
}

inline void pad(uint32_t cb, uint32_t pages) {
    if (pages != 0) {
        cb_reserve_back(cb, pages);
        cb_push_back(cb, pages);
    }
}

void kernel_main() {
    const uint32_t col = get_arg_val<uint32_t>(2);
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr uint32_t f32_tile = 4096, u8_tile = 1024;

    // the selection tiles: resident for the whole program
    if constexpr (G_TILES != 0) {
        const auto g = TensorAccessor(g_args, get_arg_val<uint32_t>(1), u8_tile);
        fill(cv::c_g, G_TILES, u8_tile, [&](uint32_t t) { return g.get_noc_addr(t); });
    }
    // x in column-major tile order (every core has all of it)
    {
        const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), f32_tile);
        fill(cv::c_x, MT0 * KT0, f32_tile, [&](uint32_t t) { return x.get_noc_addr((t % MT0) * KT0 + t / MT0); });
    }
    for (uint32_t l = 0; l < LAYERS; l++) {
        const uint32_t a = cv::reader_fixed_args + cv::reader_layer_args * l;
        const uint32_t word = get_arg_val<uint32_t>(a + 2);
        const uint32_t Kt = cv::reader_kt(word), nt = cv::reader_nt(word), Nt = cv::reader_nt_all(word), c0 = col * nt;
        // the bias first: the pack RISC-V quantizes it before the matmul
        const auto b = TensorAccessor(b_args, get_arg_val<uint32_t>(a + 1), f32_tile);
        fill(cv::c_bf, nt, f32_tile, [&](uint32_t t) { return b.get_noc_addr(c0 + t); });
        pad(cv::c_bf, CAP_BF - nt);
        // the weights: tile (k, j) of the core's columns is tile k * nt + j
        const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(a), u8_tile);
        fill(cv::c_qw, Kt * nt, u8_tile, [&](uint32_t t) { return w.get_noc_addr((t / nt) * Nt + c0 + t % nt); });
        pad(cv::c_qw, CAP_QW - Kt * nt);
    }
}
