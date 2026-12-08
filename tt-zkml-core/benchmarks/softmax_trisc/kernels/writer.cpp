// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

// Per repetition and band: the `Nt` tiles compute pushed to c_16, written to the output and popped. Then the result page (c_18).
// Runtime args: 0 output address, 1 result address, 2 repetitions. Compile-time args: Mt, Nt, the accessors of the two buffers.
void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t res_addr = get_arg_val<uint32_t>(1);
    const uint32_t reps = get_arg_val<uint32_t>(2);
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();
    constexpr auto res_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, out_addr, 1024);
    const auto res = TensorAccessor(res_args, res_addr, 256);

    for (uint32_t r = 0; r < reps; r++) {
        for (uint32_t m = 0; m < Mt; m++) {
            cb_wait_front(16, Nt);
            const uint32_t src = get_read_ptr(16);
            for (uint32_t k = 0; k < Nt; k++) {
                noc_async_write(src + k * 1024, out.get_noc_addr(m * Nt + k), 1024);
            }
            noc_async_write_barrier();
            cb_pop_front(16, Nt);
        }
    }
    cb_wait_front(18, 1);
    noc_async_write(get_read_ptr(18), res.get_noc_addr(0), 256);
    noc_async_write_barrier();
    cb_pop_front(18, 1);
}
