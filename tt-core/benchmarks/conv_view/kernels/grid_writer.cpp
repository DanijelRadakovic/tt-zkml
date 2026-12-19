// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The writer of a core of the grid (grid_compute.cpp): its accumulator tiles to DRAM, as they come.
// Runtime args: 0 the address of the output, 1 NT, 2 the first tile row of the core, 3 its tile rows, 4 its first tile
// column, 5 its tile columns.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(args, get_arg_val<uint32_t>(0), 4096);
    const uint32_t NT = get_arg_val<uint32_t>(1), m0 = get_arg_val<uint32_t>(2), mt = get_arg_val<uint32_t>(3);
    const uint32_t n0 = get_arg_val<uint32_t>(4), nc = get_arg_val<uint32_t>(5);
    for (uint32_t m = 0; m < mt; m++) {
        for (uint32_t n = 0; n < nc; n++) {
            cb_wait_front(tt::CBIndex::c_16, 1);
            noc_async_write(get_read_ptr(tt::CBIndex::c_16), out.get_noc_addr((m0 + m) * NT + n0 + n), 4096);
            noc_async_write_barrier();  // acknowledged before the page is popped
            cb_pop_front(tt::CBIndex::c_16, 1);
        }
    }
}
