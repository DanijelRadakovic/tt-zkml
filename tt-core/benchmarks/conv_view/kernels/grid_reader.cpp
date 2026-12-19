// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The reader of a core of the grid (grid_compute.cpp): its rows of the map and the weights of its columns, from DRAM.
// Runtime args: 0 the address of the map, 1 its first page, 2 its pages; 3 the address of the weights, 4 KT (9 * CT),
// 5 NT (the tile columns of the layer), 6 the first tile column of the core, 7 its tile columns.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), 1024);
    const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(3), 1024);
    const uint32_t page0 = get_arg_val<uint32_t>(1), pages = get_arg_val<uint32_t>(2);
    const uint32_t KT = get_arg_val<uint32_t>(4), NT = get_arg_val<uint32_t>(5), n0 = get_arg_val<uint32_t>(6), nc = get_arg_val<uint32_t>(7);
    cb_reserve_back(tt::CBIndex::c_0, pages);
    uint32_t dst = get_write_ptr(tt::CBIndex::c_0);
    for (uint32_t p = 0; p < pages; p++) {
        noc_async_read(x.get_noc_addr(page0 + p), dst + p * 1024, 1024);
        if ((p & 15) == 15) {
            noc_async_read_barrier();
        }
    }
    cb_reserve_back(tt::CBIndex::c_1, KT * nc);
    dst = get_write_ptr(tt::CBIndex::c_1);
    for (uint32_t t = 0; t < KT * nc; t++) {
        noc_async_read(w.get_noc_addr((t / nc) * NT + n0 + t % nc), dst + t * 1024, 1024);
        if ((t & 15) == 15) {
            noc_async_read_barrier();
        }
    }
    noc_async_read_barrier();
    cb_push_back(tt::CBIndex::c_0, pages);
    cb_push_back(tt::CBIndex::c_1, KT * nc);
}
