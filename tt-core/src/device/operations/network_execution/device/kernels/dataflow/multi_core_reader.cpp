// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "device/operations/network_execution/device/multi_core_layout.hpp"

// clang-format off
/**
 * @brief Reader of one core of the MultiCore program of execute_network: the lookup tables (if any), the core's tile rows of x, then for
 *        every layer the core's tile columns of the weights.
 *
 * x is read in column-major tile order (tile column outer), the order of the activation buffers. The weights stay row-major: tile
 * (kt, c0 + j) of a layer is tile kt * nt + j of the slice. The weight buffer is padded to `CAP_W` per layer, like the other reused buffers.
 *
 * **Compile-time args**: `[0]` tiles per barrier, `[1]` layers, `[2]` CAP_W, `[3]` C, `[4]` mt, `[5]` tiles of the lookup tables, then
 * `TensorAccessorArgs` of x, of a weight tensor (the same for all) and of the lookup tables (a placeholder when there are none).
 * **Runtime args**: `[0]` x address, `[1]` the first tile row of the core, `[2]` the grid column of the core, `[3]` address of the lookup
 * tables, then per layer `(weight address, Kt | Nt << 12)` (two words: the arguments of a deep network fill the kernel-config buffer).
 */
// clang-format on

namespace mc = zkml::network::mc;

constexpr uint32_t BATCH = get_compile_time_arg_val(0);
constexpr uint32_t LAYERS = get_compile_time_arg_val(1);
constexpr uint32_t CAP_W = get_compile_time_arg_val(2);
constexpr uint32_t C = get_compile_time_arg_val(3);
constexpr uint32_t mt = get_compile_time_arg_val(4);
constexpr uint32_t LUT_TILES = get_compile_time_arg_val(5);
constexpr uint32_t ARGS = 4;

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t row0 = get_arg_val<uint32_t>(1);
    const uint32_t col = get_arg_val<uint32_t>(2);

    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto lut_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const uint32_t tile_bytes = get_tile_size(mc::c_x);

    if constexpr (LUT_TILES != 0) {
        const uint32_t lut_bytes = get_tile_size(mc::c_lut);
        const auto lut = TensorAccessor(lut_args, get_arg_val<uint32_t>(3), lut_bytes);
        cb_reserve_back(mc::c_lut, LUT_TILES);
        const uint32_t dst = get_write_ptr(mc::c_lut);
        for (uint32_t i = 0; i < LUT_TILES; i++) {
            noc_async_read(lut.get_noc_addr(i), dst + i * lut_bytes, lut_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(mc::c_lut, LUT_TILES);
    }

    const auto x = TensorAccessor(x_args, x_addr, tile_bytes);
    const uint32_t Kt0 = get_arg_val<uint32_t>(ARGS + 1) & 0xfff;
    const uint32_t x_tiles = mt * Kt0;
    uint32_t xi = 0, xk = 0;
    for (uint32_t done = 0; done < x_tiles; done += BATCH) {
        const uint32_t n = x_tiles - done < BATCH ? x_tiles - done : BATCH;
        cb_reserve_back(mc::c_x, n);
        const uint32_t dst = get_write_ptr(mc::c_x);
        for (uint32_t i = 0; i < n; i++) {
            noc_async_read(x.get_noc_addr((row0 + xi) * Kt0 + xk), dst + i * tile_bytes, tile_bytes);
            if (++xi == mt) {
                xi = 0;
                xk++;
            }
        }
        noc_async_read_barrier();
        cb_push_back(mc::c_x, n);
    }

    for (uint32_t l = 0; l < LAYERS; l++) {
        const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(ARGS + 2 * l), tile_bytes);
        const uint32_t shape = get_arg_val<uint32_t>(ARGS + 2 * l + 1);  // Kt, Nt from bit 12 on, bit 31: a bias
        // (a layer with a bias has one more tile row in its weight tensor, whose first row is the bias: read like the rows of weights)
        const uint32_t Kt = (shape & 0xfff) + (shape >> 31), Nt = (shape >> 12) & 0xfff;
        const uint32_t nt = Nt / C, c0 = col * nt, w_tiles = Kt * nt;
        uint32_t kt = 0, j = 0;
        for (uint32_t done = 0; done < w_tiles; done += BATCH) {
            const uint32_t n = w_tiles - done < BATCH ? w_tiles - done : BATCH;
            cb_reserve_back(mc::c_w, n);
            const uint32_t dst = get_write_ptr(mc::c_w);
            for (uint32_t i = 0; i < n; i++) {
                noc_async_read(w.get_noc_addr(kt * Nt + c0 + j), dst + i * tile_bytes, tile_bytes);
                if (++j == nt) {
                    j = 0;
                    kt++;
                }
            }
            noc_async_read_barrier();
            cb_push_back(mc::c_w, n);
        }
        if (w_tiles < CAP_W) {
            cb_reserve_back(mc::c_w, CAP_W - w_tiles);
            cb_push_back(mc::c_w, CAP_W - w_tiles);
        }
    }
}
