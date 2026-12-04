// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "internal/tt-1xx/cache.h"

// clang-format off
/**
 * @brief Stress test of one question: may the source of a `noc_async_write` be overwritten as soon as `noc_async_writes_flushed()`
 *        returns? (The writer of the multi-core execute_network frees a page of a circular buffer at that point.)
 *
 * One iteration of a sender: fill the source with the value `v` of the iteration, issue `K` writes of `bytes` bytes to each of the `P`
 * destinations, wait as the mode says, then overwrite the source with `~v` at once (from the last word backwards on even iterations: the
 * NoC reads those last; from the first word on odd ones). Then wait for the acknowledgements, read every destination back and count the
 * words that are not `v`.
 *
 * | Mode | Wait between the writes and the overwrite                 |
 * |------|-----------------------------------------------------------|
 * | 0    | none: the control, the test must find wrong words here    |
 * | 1    | `noc_async_writes_flushed()`: the question                |
 * | 2    | `noc_async_write_barrier()`: safe by definition           |
 *
 * **Compile-time args:** `TensorAccessorArgs` of the DRAM target buffer (4 KB pages), then of the results buffer (256 B pages).
 * **Runtime args:** 0 mode, 1 results address, 2 result page, 3 iterations, 4 bytes, 5 K, 6 to DRAM, 7 DRAM target address, 8 sender id,
 * 9 P, then the NoC `(x, y)` of the P destinations. Iterations 0: the core is only a destination.
 * **CBs:** `c_0` source (64 KB), `c_1` landing area (16 KB per sender id, same L1 address on every core), `c_2` read-back (64 KB), `c_3`
 * the result page.
 *
 * Result words: 0/1 NoC x/y, 2 iterations, 3 wrong iterations, 4 wrong words, 5..9 the first wrong word (iteration, destination, word
 * index, value found, value expected), 10/11 smallest / largest wrong word index, 12 wrong words that are `~v` (the overwrite), 13 wrong
 * words that are the `v` of the iteration before, 14 other wrong words, 15/16 cycles of all iterations (lo/hi).
 */
// clang-format on
void kernel_main() {
    const uint32_t mode = get_arg_val<uint32_t>(0);
    const uint32_t res_addr = get_arg_val<uint32_t>(1);
    const uint32_t res_page = get_arg_val<uint32_t>(2);
    const uint32_t iters = get_arg_val<uint32_t>(3);
    const uint32_t bytes = get_arg_val<uint32_t>(4);
    const uint32_t K = get_arg_val<uint32_t>(5);
    const bool to_dram = get_arg_val<uint32_t>(6) != 0;
    const uint32_t dram_addr = get_arg_val<uint32_t>(7);
    const uint32_t sender = get_arg_val<uint32_t>(8);
    const uint32_t P = get_arg_val<uint32_t>(9);
    constexpr uint32_t PEERS = 10;
    constexpr uint32_t area = 16384, page = 4096;

    constexpr auto dram_args = TensorAccessorArgs<0>();
    constexpr auto res_args = TensorAccessorArgs<dram_args.next_compile_time_args_offset()>();
    const auto dram = TensorAccessor(dram_args, dram_addr, page);
    const auto res = TensorAccessor(res_args, res_addr, 256);

    const uint32_t src_addr = get_write_ptr(0);
    const uint32_t land = get_write_ptr(1) + sender * area;
    const uint32_t chk_addr = get_write_ptr(2);
    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_addr);
    volatile tt_l1_ptr uint32_t* chk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chk_addr);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(3));
    for (uint32_t i = 0; i < 64; i++) {
        out[i] = 0;
    }
    out[0] = my_x[noc_index];
    out[1] = my_y[noc_index];
    out[10] = 0xffffffffu;

    const uint32_t words = K * bytes / 4;
    const uint32_t dests = to_dram ? 1 : P;
    uint32_t bad_iters = 0, bad_words = 0, is_over = 0, is_prev = 0, is_other = 0;
    const uint64_t t0 = get_timestamp();
    for (uint32_t it = 0; it < iters; it++) {
        const uint32_t v = ((sender + 1) << 24) | (it + 1);
        for (uint32_t w = 0; w < words; w++) {
            src[w] = v;
        }
        [[maybe_unused]] const uint32_t settled = src[0] + src[words - 1];  // the stores are in L1 before the NoC is asked
        for (uint32_t k = 0; k < K; k++) {
            if (to_dram) {
                noc_async_write(src_addr + k * bytes, dram.get_noc_addr(sender * 16 + k), bytes);
            } else {
                for (uint32_t p = 0; p < P; p++) {
                    noc_async_write(
                        src_addr + k * bytes,
                        get_noc_addr(get_arg_val<uint32_t>(PEERS + 2 * p), get_arg_val<uint32_t>(PEERS + 2 * p + 1), land + k * bytes),
                        bytes);
                }
            }
        }
        if (mode == 1) {
            noc_async_writes_flushed();
        } else if (mode == 2) {
            noc_async_write_barrier();
        }
        // the source is "free": overwrite it at once
        if ((it & 1) == 0) {
            for (uint32_t w = words; w-- > 0;) {
                src[w] = ~v;
            }
        } else {
            for (uint32_t w = 0; w < words; w++) {
                src[w] = ~v;
            }
        }
        noc_async_write_barrier();  // everything has arrived

        bool bad = false;
        for (uint32_t d = 0; d < dests; d++) {
            for (uint32_t k = 0; k < K; k++) {
                if (to_dram) {
                    noc_async_read(dram.get_noc_addr(sender * 16 + k), chk_addr + k * bytes, bytes);
                } else {
                    noc_async_read(
                        get_noc_addr(get_arg_val<uint32_t>(PEERS + 2 * d), get_arg_val<uint32_t>(PEERS + 2 * d + 1), land + k * bytes),
                        chk_addr + k * bytes,
                        bytes);
                }
            }
            noc_async_read_barrier();
            for (uint32_t w = 0; w < words; w++) {
                if ((w & 3) == 0) {
                    invalidate_l1_cache();  // the NoC wrote it, and the same words were read in the iteration before
                }
                const uint32_t g = chk[w];
                if (g != v) {
                    if (bad_words == 0) {
                        out[5] = it;
                        out[6] = d;
                        out[7] = w;
                        out[8] = g;
                        out[9] = v;
                    }
                    bad_words++;
                    bad = true;
                    out[10] = w < out[10] ? w : out[10];
                    out[11] = w > out[11] ? w : out[11];
                    if (g == ~v) {
                        is_over++;
                    } else if (g == v - 1) {
                        is_prev++;
                    } else {
                        is_other++;
                    }
                }
            }
        }
        bad_iters += bad ? 1 : 0;
    }
    const uint64_t t = get_timestamp() - t0;
    out[2] = iters;
    out[3] = bad_iters;
    out[4] = bad_words;
    out[12] = is_over;
    out[13] = is_prev;
    out[14] = is_other;
    out[15] = static_cast<uint32_t>(t);
    out[16] = static_cast<uint32_t>(t >> 32);
    [[maybe_unused]] const uint32_t settled = out[16];
    noc_async_write(reinterpret_cast<uint32_t>(out), res.get_noc_addr(res_page), 256);
    noc_async_write_barrier();
}
