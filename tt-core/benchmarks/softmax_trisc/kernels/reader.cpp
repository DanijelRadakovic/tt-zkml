// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

// The table of exp (one 1 KB page) into c_1, then the `tiles` Int32 tiles of the accumulator into c_0 (resident: compute never pops them).
// Runtime args: 0 table address, 1 accumulator address, 2 tiles. Compile-time args: the accessors of the two buffers.
void kernel_main() {
    const uint32_t table_addr = get_arg_val<uint32_t>(0);
    const uint32_t acc_addr = get_arg_val<uint32_t>(1);
    const uint32_t tiles = get_arg_val<uint32_t>(2);
    constexpr auto table_args = TensorAccessorArgs<0>();
    constexpr auto acc_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    const auto table = TensorAccessor(table_args, table_addr, 1024);
    const auto acc = TensorAccessor(acc_args, acc_addr, 4096);

    cb_reserve_back(1, 1);
    noc_async_read(table.get_noc_addr(0), get_write_ptr(1), 1024);
    noc_async_read_barrier();
    cb_push_back(1, 1);

    cb_reserve_back(0, tiles);
    const uint32_t dst = get_write_ptr(0);
    for (uint32_t i = 0; i < tiles; i++) {
        noc_async_read(acc.get_noc_addr(i), dst + i * 4096, 4096);
    }
    noc_async_read_barrier();
    cb_push_back(0, tiles);
}
