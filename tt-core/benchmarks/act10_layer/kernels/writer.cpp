// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

// The output tiles (c_16, 16 bits per element) and then the accumulator tiles (c_17, Int32), to DRAM.
// Runtime args: 0 output address, 1 accumulator address, 2 tiles. Compile-time args: the accessors of the two buffers.
void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0), acc_addr = get_arg_val<uint32_t>(1), tiles = get_arg_val<uint32_t>(2);
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto acc_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, out_addr, 2048);
    const auto acc = TensorAccessor(acc_args, acc_addr, 4096);
    cb_wait_front(16, tiles);
    uint32_t p = get_read_ptr(16);
    for (uint32_t i = 0; i < tiles; i++) {
        noc_async_write(p + i * 2048, out.get_noc_addr(i), 2048);
    }
    noc_async_write_barrier();
    cb_pop_front(16, tiles);
    cb_wait_front(17, tiles);
    p = get_read_ptr(17);
    for (uint32_t i = 0; i < tiles; i++) {
        noc_async_write(p + i * 4096, acc.get_noc_addr(i), 4096);
    }
    noc_async_write_barrier();
    cb_pop_front(17, tiles);
}
