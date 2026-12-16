// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "internal/tt-1xx/cache.h"

// clang-format off
/**
 * @brief The other half of `worker.cpp` in the split mode: the RISC-V that talks to the cores of the grid row (in the operation: the
 *        writer). Per iteration and round it takes the worker's vector, writes it into slot [me] of every core of the row (its own
 *        included), waits until the slots of all cores carry the tag of this round, and gives the worker a token.
 *
 * **Runtime args:** 0 iterations (0: nothing to do), 1 mt, 2 C, 3 grid column, then the NoC `(x, y)` of the C cores of the grid row.
 */
// clang-format on
void kernel_main() {
    const uint32_t iters = get_arg_val<uint32_t>(0);
    const uint32_t mt = get_arg_val<uint32_t>(1);
    const uint32_t C = get_arg_val<uint32_t>(2);
    const uint32_t me = get_arg_val<uint32_t>(3);
    constexpr uint32_t PEERS = 4;
    const uint32_t rows = 32 * mt;
    const uint32_t slot[2] = {(16 + rows + 63) & ~63u, (16 + 4 * rows + 63) & ~63u};
    const uint32_t share[2] = {get_write_ptr(5), get_write_ptr(6)};

    for (uint32_t it = 0; it < iters; it++) {
        for (uint32_t round = 0; round < 2; round++) {
            cb_wait_front(3, 1);
            const uint32_t src = get_read_ptr(3);
            for (uint32_t p = 0; p < C; p++) {
                noc_async_write(
                    src,
                    get_noc_addr(get_arg_val<uint32_t>(PEERS + 2 * p), get_arg_val<uint32_t>(PEERS + 2 * p + 1), share[round] + me * slot[round]),
                    slot[round]);
            }
            noc_async_write_barrier();  // acknowledged before the page is free again
            cb_pop_front(3, 1);
            const uint32_t tag = 0xB0000000u | (round << 24) | (it + 1);
            for (uint32_t p = 0; p < C; p++) {
                volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(share[round] + p * slot[round]);
                do {
                    invalidate_l1_cache();
                } while (s[0] != tag);
            }
            cb_reserve_back(4, 1);
            cb_push_back(4, 1);
        }
    }
}
