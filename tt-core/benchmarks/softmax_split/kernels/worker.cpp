// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "internal/tt-1xx/cache.h"

// clang-format off
/**
 * @brief The softmax of a layer on a grid row of C cores, two ways (benchmarks/softmax_split). This kernel is the core's arithmetic (in the
 *        operation: the pack RISC-V of the compute kernel); it does not talk to other cores, `writer.cpp` on the same core does.
 *
 * - **full** (as the operation today): the core has the complete rows (`mt` bands of `Nt` tiles) and computes the softmax of all of them.
 * - **split** (option B): the core has only its slice (`mt` bands of `nt = Nt / C` tiles). Per batch row it computes the largest value of
 *   the slice, hands the vector to the writer, and gets the token when the vectors of all cores of the grid row are in the shared slots
 *   (L1, one slot per sender); the row maximum is the largest of them. Then the same with the partial sums of exp, which add up to the row
 *   sum. Then the results of its slice.
 * - **splith** (option 3): the split, with the table of results per row that the complete rows use (the histogram). The byte values of a
 *   row of the slice are counted once, in the first step, and the 256 counts of every row are kept in L1 (`c_8`, 512 bytes per row) for
 *   the two later steps: the largest value and, after round 1, the partial sum come from the counts, and after round 2 the result of
 *   every value that occurs; one pass then replaces the bytes. Two passes over the bytes instead of three, and no division per element.
 *
 * **Compile-time args:** `TensorAccessorArgs` of the input (1 KB pages: page 0 the table of exp, then tile (tr, tk) at 1 + tr * Nt + tk),
 * of the output (tile (tr, tk) at tr * Nt + tk) and of the results (256 B pages).
 * **Runtime args:** 0 mode (0 full, 1 split, 2 splith), 1 input address, 2 output address, 3 results address, 4 result page, 5 mt, 6 Nt, 7 C,
 * 8 first tile row, 9 grid column, 10 iterations.
 * **CBs:** c_0 table, c_1 the tiles as read, c_2 the tiles being worked on, c_3 the vector for the writer (1 KB pages: word 0 the tag, the
 * values from byte 16), c_4 tokens from the writer, c_5 / c_6 the shared slots of round 1 / 2, c_7 the result page, c_8 the counts of the rows (splith).
 * **Result words:** 0/1 cycles of all iterations (lo/hi; from the first pass to the last result, waits included), 2/3 of that the cycles
 * spent waiting for the writer's tokens, 4 iterations.
 */
// clang-format on

namespace {

uint16_t tloc[256];
uint16_t hist[256];
uint8_t memo[256];
int8_t row_max[128];
uint32_t row_sum[128];

struct Run {
    uint32_t w[4];
};
inline Run load_run(const uint8_t* p) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
    return {{q[0], q[1], q[2], q[3]}};
}
inline int32_t value(uint32_t b) { return (b & 0x80) ? -static_cast<int32_t>(b & 0x7f) : static_cast<int32_t>(b); }
inline uint8_t* run(uint8_t* base, uint32_t row, uint32_t c) {
    return base + (c >> 1) * 1024 + (row >> 4) * 512 + (row & 15) * 16 + (c & 1) * 256;
}
inline uint32_t div_by(uint32_t num, uint32_t twice, uint32_t inv) {
    uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(num) * inv) >> 32);
    uint32_t rem = num - q * twice;
    while (rem >= twice) {
        rem -= twice;
        q++;
    }
    return q;
}

// the three passes of a row, one at a time (the split needs them apart)
inline int32_t pass_max(uint8_t* base, uint32_t row, uint32_t chunks) {
    int32_t m = -127;
    for (uint32_t c = 0; c < chunks; c++) {
        const Run r = load_run(run(base, row, c));
        for (uint32_t i = 0; i < 4; i++) {
            for (uint32_t k = 0; k < 32; k += 8) {
                const int32_t v = value((r.w[i] >> k) & 0xff);
                m = v > m ? v : m;
            }
        }
    }
    return m;
}
inline uint32_t pass_sum(uint8_t* base, uint32_t row, uint32_t chunks, int32_t m) {
    uint32_t sum = 0;
    for (uint32_t c = 0; c < chunks; c++) {
        const Run r = load_run(run(base, row, c));
        for (uint32_t i = 0; i < 4; i++) {
            for (uint32_t k = 0; k < 32; k += 8) {
                sum += tloc[m - value((r.w[i] >> k) & 0xff)];
            }
        }
    }
    return sum;
}
inline void pass_out(uint8_t* base, uint32_t row, uint32_t chunks, int32_t m, uint32_t sum) {
    const uint32_t twice = 2 * sum, inv = 0xffffffffu / twice;
    for (uint32_t c = 0; c < chunks; c++) {
        uint32_t* q = reinterpret_cast<uint32_t*>(run(base, row, c));
        const Run r = load_run(reinterpret_cast<const uint8_t*>(q));
        uint32_t o[4];
        for (uint32_t i = 0; i < 4; i++) {
            uint32_t ow = 0;
            for (uint32_t k = 0; k < 32; k += 8) {
                const uint32_t d = div_by(256u * tloc[m - value((r.w[i] >> k) & 0xff)] + sum, twice, inv);
                ow |= (d > 127 ? 127u : d) << k;
            }
            o[i] = ow;
        }
        q[0] = o[0];
        q[1] = o[1];
        q[2] = o[2];
        q[3] = o[3];
    }
}

// a band of complete rows, as the operation does it from 128 features on (act_lut.hpp)
void band_hist(uint8_t* base, uint32_t nt) {
    const uint32_t chunks = 2 * nt;
    for (uint32_t row = 0; row < 32; row++) {
        for (uint32_t c = 0; c < chunks; c++) {
            const Run r = load_run(run(base, row, c));
            for (uint32_t i = 0; i < 4; i++) {
                const uint32_t w = r.w[i];
                hist[w & 0xff]++;
                hist[(w >> 8) & 0xff]++;
                hist[(w >> 16) & 0xff]++;
                hist[w >> 24]++;
            }
        }
        int32_t m = -128;
        for (int32_t b = 127; b >= 0; b--) {
            if (hist[b] != 0) {
                m = b;
                break;
            }
        }
        for (uint32_t b = 0x80; m == -128 && b < 0x100; b++) {
            if (hist[b] != 0) {
                m = -static_cast<int32_t>(b & 0x7f);
            }
        }
        uint32_t sum = 0;
        for (uint32_t b = 0; b < 256; b++) {
            const uint32_t n = hist[b];
            if (n != 0) {
                sum += n * tloc[m - value(b)];
            }
        }
        const uint32_t twice = 2 * sum, inv = 0xffffffffu / twice;
        for (uint32_t b = 0; b < 256; b++) {
            if (hist[b] != 0) {
                const uint32_t q = div_by(256u * tloc[m - value(b)] + sum, twice, inv);
                memo[b] = static_cast<uint8_t>(q > 127 ? 127 : q);
                hist[b] = 0;
            }
        }
        for (uint32_t c = 0; c < chunks; c++) {
            uint32_t* q = reinterpret_cast<uint32_t*>(run(base, row, c));
            const Run r = load_run(reinterpret_cast<const uint8_t*>(q));
            uint32_t o[4];
            for (uint32_t i = 0; i < 4; i++) {
                const uint32_t w = r.w[i];
                o[i] = memo[w & 0xff] | (memo[(w >> 8) & 0xff] << 8) | (memo[(w >> 16) & 0xff] << 16) | (memo[w >> 24] << 24);
            }
            q[0] = o[0];
            q[1] = o[1];
            q[2] = o[2];
            q[3] = o[3];
        }
    }
}

// splith, step 1 of a row: counts the byte values (in local memory), returns the largest value, and moves the counts to `keep` (L1).
inline int32_t count_row(uint8_t* base, uint32_t row, uint32_t chunks, uint16_t* keep) {
    for (uint32_t c = 0; c < chunks; c++) {
        const Run r = load_run(run(base, row, c));
        for (uint32_t i = 0; i < 4; i++) {
            const uint32_t w = r.w[i];
            hist[w & 0xff]++;
            hist[(w >> 8) & 0xff]++;
            hist[(w >> 16) & 0xff]++;
            hist[w >> 24]++;
        }
    }
    int32_t m = -128;
    for (int32_t b = 127; b >= 0; b--) {
        if (hist[b] != 0) {
            m = b;
            break;
        }
    }
    for (uint32_t b = 0x80; m == -128 && b < 0x100; b++) {
        if (hist[b] != 0) {
            m = -static_cast<int32_t>(b & 0x7f);
        }
    }
    uint32_t* k = reinterpret_cast<uint32_t*>(keep);
    for (uint32_t b = 0; b < 256; b += 2) {
        k[b >> 1] = hist[b] | (static_cast<uint32_t>(hist[b + 1]) << 16);
        hist[b] = 0;
        hist[b + 1] = 0;
    }
    return m;
}
// step 2: the partial sum of the row from its counts
inline uint32_t sum_from_counts(const uint16_t* keep, int32_t m) {
    const uint32_t* k = reinterpret_cast<const uint32_t*>(keep);
    uint32_t sum = 0;
    for (uint32_t b = 0; b < 256; b += 2) {
        const uint32_t w = k[b >> 1];
        if (w != 0) {
            const uint32_t n0 = w & 0xffff, n1 = w >> 16;
            if (n0 != 0) {
                sum += n0 * tloc[m - value(b)];
            }
            if (n1 != 0) {
                sum += n1 * tloc[m - value(b + 1)];
            }
        }
    }
    return sum;
}
// step 3: the result of every value that occurs, then the bytes of the row replaced
inline void out_from_counts(uint8_t* base, uint32_t row, uint32_t chunks, const uint16_t* keep, int32_t m, uint32_t sum) {
    const uint32_t* k = reinterpret_cast<const uint32_t*>(keep);
    const uint32_t twice = 2 * sum, inv = 0xffffffffu / twice;
    for (uint32_t b = 0; b < 256; b += 2) {
        const uint32_t w = k[b >> 1];
        if (w != 0) {
            for (uint32_t j = 0; j < 2; j++) {
                if (((w >> (16 * j)) & 0xffff) != 0) {
                    const uint32_t q = div_by(256u * tloc[m - value(b + j)] + sum, twice, inv);
                    memo[b + j] = static_cast<uint8_t>(q > 127 ? 127 : q);
                }
            }
        }
    }
    for (uint32_t c = 0; c < chunks; c++) {
        uint32_t* q = reinterpret_cast<uint32_t*>(run(base, row, c));
        const Run r = load_run(reinterpret_cast<const uint8_t*>(q));
        uint32_t o[4];
        for (uint32_t i = 0; i < 4; i++) {
            const uint32_t w = r.w[i];
            o[i] = memo[w & 0xff] | (memo[(w >> 8) & 0xff] << 8) | (memo[(w >> 16) & 0xff] << 16) | (memo[w >> 24] << 24);
        }
        q[0] = o[0];
        q[1] = o[1];
        q[2] = o[2];
        q[3] = o[3];
    }
}

}  // namespace

void kernel_main() {
    const uint32_t mode = get_arg_val<uint32_t>(0);
    const uint32_t in_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t res_addr = get_arg_val<uint32_t>(3);
    const uint32_t res_page = get_arg_val<uint32_t>(4);
    const uint32_t mt = get_arg_val<uint32_t>(5);
    const uint32_t Nt = get_arg_val<uint32_t>(6);
    const uint32_t C = get_arg_val<uint32_t>(7);
    const uint32_t tr0 = get_arg_val<uint32_t>(8);
    const uint32_t col = get_arg_val<uint32_t>(9);
    const uint32_t iters = get_arg_val<uint32_t>(10);

    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr auto res_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto in = TensorAccessor(in_args, in_addr, 1024);
    const auto out = TensorAccessor(out_args, out_addr, 1024);
    const auto res = TensorAccessor(res_args, res_addr, 256);

    const uint32_t nt_own = Nt / C, tk0 = col * nt_own;
    const uint32_t nt = mode == 0 ? Nt : nt_own;           // tiles of a band this core works on
    const uint32_t first = mode == 0 ? 0 : tk0;            // their first tile column
    const uint32_t tiles = mt * nt, rows = 32 * mt, chunks = 2 * nt;
    const uint32_t table_addr = get_write_ptr(0), src_addr = get_write_ptr(1), work_addr = get_write_ptr(2);
    const uint32_t share1 = get_write_ptr(5), share2 = get_write_ptr(6);
    const uint32_t slot1 = (16 + rows + 63) & ~63u, slot2 = (16 + 4 * rows + 63) & ~63u;
    volatile tt_l1_ptr uint32_t* result = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(7));

    noc_async_read(in.get_noc_addr(0), table_addr, 1024);
    for (uint32_t m = 0; m < mt; m++) {
        for (uint32_t k = 0; k < nt; k++) {
            noc_async_read(in.get_noc_addr(1 + (tr0 + m) * Nt + first + k), src_addr + (m * nt + k) * 1024, 1024);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint16_t* t = reinterpret_cast<const uint16_t*>(table_addr);
    for (uint32_t i = 0; i < 255; i++) {
        tloc[i] = t[i];
    }
    for (uint32_t i = 0; i < 256; i++) {
        hist[i] = 0;
    }

    uint16_t* counts = reinterpret_cast<uint16_t*>(get_write_ptr(8));  // splith: 256 counts per row, kept between the steps
    uint64_t cycles = 0, waited = 0;
    // hands `bytes` values (already at byte 16 of the page) to the writer and waits for its token: the vectors of all cores are in the slots
    auto exchange = [&](uint32_t round, uint32_t it) {
        volatile tt_l1_ptr uint32_t* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(3));
        page[0] = 0xB0000000u | (round << 24) | (it + 1);
        [[maybe_unused]] const uint32_t settled = page[0];
        const uint64_t w0 = get_timestamp();
        cb_push_back(3, 1);
        cb_wait_front(4, 1);
        cb_pop_front(4, 1);
        invalidate_l1_cache();  // the slots were written over the NoC
        waited += get_timestamp() - w0;
    };
    for (uint32_t it = 0; it < iters; it++) {
        const uint32_t* s = reinterpret_cast<const uint32_t*>(src_addr);
        uint32_t* w = reinterpret_cast<uint32_t*>(work_addr);
        for (uint32_t i = 0; i < tiles * 256; i++) {
            w[i] = s[i];
        }
        const uint64_t t0 = get_timestamp();
        if (mode == 0) {
            for (uint32_t m = 0; m < mt; m++) {
                uint8_t* base = reinterpret_cast<uint8_t*>(work_addr + m * nt * 1024);
                if (nt >= 4) {
                    band_hist(base, nt);
                } else {
                    for (uint32_t row = 0; row < 32; row++) {
                        const int32_t mx = pass_max(base, row, chunks);
                        pass_out(base, row, chunks, mx, pass_sum(base, row, chunks, mx));
                    }
                }
            }
        } else {
            // round 1: the largest value of every row
            cb_reserve_back(3, 1);
            int8_t* v1 = reinterpret_cast<int8_t*>(get_write_ptr(3) + 16);
            for (uint32_t m = 0; m < mt; m++) {
                uint8_t* base = reinterpret_cast<uint8_t*>(work_addr + m * nt * 1024);
                for (uint32_t row = 0; row < 32; row++) {
                    v1[m * 32 + row] = static_cast<int8_t>(
                        mode == 2 ? count_row(base, row, chunks, counts + (m * 32 + row) * 256) : pass_max(base, row, chunks));
                }
            }
            exchange(0, it);
            for (uint32_t r = 0; r < rows; r++) {
                int32_t mx = -127;
                for (uint32_t p = 0; p < C; p++) {
                    const int32_t v = reinterpret_cast<const int8_t*>(share1 + p * slot1 + 16)[r];
                    mx = v > mx ? v : mx;
                }
                row_max[r] = static_cast<int8_t>(mx);
            }
            // round 2: the partial sums
            cb_reserve_back(3, 1);
            uint32_t* v2 = reinterpret_cast<uint32_t*>(get_write_ptr(3) + 16);
            for (uint32_t m = 0; m < mt; m++) {
                uint8_t* base = reinterpret_cast<uint8_t*>(work_addr + m * nt * 1024);
                for (uint32_t row = 0; row < 32; row++) {
                    v2[m * 32 + row] = mode == 2 ? sum_from_counts(counts + (m * 32 + row) * 256, row_max[m * 32 + row])
                                                 : pass_sum(base, row, chunks, row_max[m * 32 + row]);
                }
            }
            exchange(1, it);
            for (uint32_t r = 0; r < rows; r++) {
                uint32_t sum = 0;
                for (uint32_t p = 0; p < C; p++) {
                    sum += reinterpret_cast<const uint32_t*>(share2 + p * slot2 + 16)[r];
                }
                row_sum[r] = sum;
            }
            for (uint32_t m = 0; m < mt; m++) {
                uint8_t* base = reinterpret_cast<uint8_t*>(work_addr + m * nt * 1024);
                for (uint32_t row = 0; row < 32; row++) {
                    if (mode == 2) {
                        out_from_counts(base, row, chunks, counts + (m * 32 + row) * 256, row_max[m * 32 + row], row_sum[m * 32 + row]);
                    } else {
                        pass_out(base, row, chunks, row_max[m * 32 + row], row_sum[m * 32 + row]);
                    }
                }
            }
        }
        cycles += get_timestamp() - t0;
    }
    invalidate_l1_cache();
    [[maybe_unused]] const uint32_t settled = *reinterpret_cast<volatile uint32_t*>(work_addr + tiles * 1024 - 4);
    // the core's own slice
    for (uint32_t m = 0; m < mt; m++) {
        for (uint32_t k = 0; k < nt_own; k++) {
            noc_async_write(work_addr + (m * nt + (tk0 - first) + k) * 1024, out.get_noc_addr((tr0 + m) * Nt + tk0 + k), 1024);
        }
    }
    for (uint32_t i = 0; i < 64; i++) {
        result[i] = 0;
    }
    result[0] = static_cast<uint32_t>(cycles);
    result[1] = static_cast<uint32_t>(cycles >> 32);
    result[2] = static_cast<uint32_t>(waited);
    result[3] = static_cast<uint32_t>(waited >> 32);
    result[4] = iters;
    [[maybe_unused]] const uint32_t settled2 = result[4];
    noc_async_write(reinterpret_cast<uint32_t>(result), res.get_noc_addr(res_page), 256);
    noc_async_write_barrier();
}
