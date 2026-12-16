// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "mc_layout.hpp"

// clang-format off
/**
 * @brief Reader of the multi-core network benchmark: the core's rows of x into `c_0`, then, layer by layer, the core's columns of the
 *        weights into `c_1` (see execute_network's reader: batches behind one barrier, padding up to `CAP_W`, one layer ahead of compute).
 *
 * **Compile-time args**: `[0]` batch, `[1]` layers, `[2]` CAP_W, `[3]` C, `[4]` mt, then `TensorAccessorArgs` of x and of the weights.
 * **Runtime args**: `[0]` x address, `[1]` first tile row of the core, `[2]` grid column of the core, then per layer
 * `(weight address, Kt, Nt)`.
 */
// clang-format on

namespace mc = zkml::mc;

constexpr uint32_t BATCH = get_compile_time_arg_val(0);
constexpr uint32_t LAYERS = get_compile_time_arg_val(1);
constexpr uint32_t CAP_W = get_compile_time_arg_val(2);
constexpr uint32_t C = get_compile_time_arg_val(3);
constexpr uint32_t mt = get_compile_time_arg_val(4);

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t row0 = get_arg_val<uint32_t>(1);
    const uint32_t col = get_arg_val<uint32_t>(2);

    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const uint32_t tile_bytes = get_tile_size(mc::c_x);
    const auto x = TensorAccessor(x_args, x_addr, tile_bytes);

    // rows [row0, row0 + mt) of x, all Kt0 columns, in column-major order (tile column outer): the order of the activation buffers
    const uint32_t Kt0 = get_arg_val<uint32_t>(4);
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
        const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(3 + 3 * l), tile_bytes);
        const uint32_t Kt = get_arg_val<uint32_t>(4 + 3 * l);
        const uint32_t Nt = get_arg_val<uint32_t>(5 + 3 * l);
        const uint32_t nt = Nt / C, c0 = col * nt, w_tiles = Kt * nt;
        // tile (kt, c0 + j) of the weights is tile kt * nt + j of the slice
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
