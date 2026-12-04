// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "internal/tt-1xx/cache.h"

// clang-format off
/**
 * @brief The integer softmax of execute_network on a baby RISC-V, three ways, timed.
 *
 * The data is `mt` bands of `nt` UInt8 tiles (a band: 32 rows of 32 * nt sign-magnitude bytes; a tile is four 16 x 16 faces), as the pack
 * RISC-V of the operation sees a layer's requantized output. Per row: m = the largest value, S = sum of E[m - r_j] with the table of exp E
 * (255 entries of 16 bits), out_j = min(127, (256 * E[m - r_j] + S) / (2 * S)).
 *
 * | Variant | |
 * |---|---|
 * | 0 | The loop of the operation (`softmax_band` in act_lut.hpp, copied): three passes over the row, one division per element. |
 * | 1 | Memo: the same three passes, but the result of a byte value is computed once per row and kept in a 256-entry table (a stamp per entry says which row it belongs to, so nothing is cleared). One division per DISTINCT value of the row. |
 * | 2 | Histogram: one pass counts the byte values of the row; m, S and the table of results come from the 256 counts; a second pass replaces every byte by its table entry. |
 *
 * | 3 | Histogram, a word at a time: as 2, but the bytes are loaded and stored as 32-bit words (four of a run of 16 bytes), all loads of a run before its stores. |
 * | 4 | Memo, a word at a time: as 1 with the same access pattern. |
 * | 5 | The three passes a word at a time, the table of exp copied to the RISC-V's local memory, and the division replaced by a multiplication with the reciprocal of 2 S (one division per row) and an exact correction. No table of results. |
 * | 6 | Histogram a word at a time (3) with the local table of exp and the reciprocal of 5. |
 *
 * All give the same bytes: the division is the same, done once per value instead of once per element.
 *
 * **Compile-time args:** `TensorAccessorArgs` of the input (1 KB pages: page 0 the table of exp, then the tiles band by band), of the
 * output (the tiles) and of the result page.
 * **Runtime args:** 0 variant, 1 input address, 2 output address, 3 result address, 4 mt, 5 nt, 6 repetitions.
 * **CBs:** `c_0` the table, `c_1` the tiles as read, `c_2` the tiles being worked on, `c_3` the result page.
 * **Result words:** 0/1 cycles of the softmax over all repetitions (lo/hi), 2 repetitions.
 */
// clang-format on

namespace {

uint16_t hist[256];
uint16_t stamp[256];
uint8_t memo[256];

inline int32_t value(uint8_t b) { return (b & 0x80) ? -static_cast<int32_t>(b & 0x7f) : static_cast<int32_t>(b); }

// the 16 bytes of row `row` in face `c & 1` of tile `c >> 1` of the band
inline uint8_t* run(uint8_t* base, uint32_t row, uint32_t c) {
    return base + (c >> 1) * 1024 + (row >> 4) * 512 + (row & 15) * 16 + (c & 1) * 256;
}

void band_loop(uint8_t* base, uint32_t nt, const uint16_t* t) {
    const uint32_t chunks = 2 * nt;
    for (uint32_t row = 0; row < 32; row++) {
        int32_t m = -127;
        for (uint32_t c = 0; c < chunks; c++) {
            const uint8_t* p = run(base, row, c);
            for (uint32_t k = 0; k < 16; k++) {
                const int32_t v = value(p[k]);
                m = v > m ? v : m;
            }
        }
        uint32_t sum = 0;
        for (uint32_t c = 0; c < chunks; c++) {
            const uint8_t* p = run(base, row, c);
            for (uint32_t k = 0; k < 16; k++) {
                sum += t[m - value(p[k])];
            }
        }
        const uint32_t twice = 2 * sum;
        for (uint32_t c = 0; c < chunks; c++) {
            uint8_t* p = run(base, row, c);
            for (uint32_t k = 0; k < 16; k++) {
                const uint32_t q = (256u * t[m - value(p[k])] + sum) / twice;
                p[k] = static_cast<uint8_t>(q > 127 ? 127 : q);
            }
        }
    }
}

void band_memo(uint8_t* base, uint32_t nt, const uint16_t* t, uint32_t& row_id) {
    const uint32_t chunks = 2 * nt;
    for (uint32_t row = 0; row < 32; row++) {
        int32_t m = -127;
        for (uint32_t c = 0; c < chunks; c++) {
            const uint8_t* p = run(base, row, c);
            for (uint32_t k = 0; k < 16; k++) {
                const int32_t v = value(p[k]);
                m = v > m ? v : m;
            }
        }
        uint32_t sum = 0;
        for (uint32_t c = 0; c < chunks; c++) {
            const uint8_t* p = run(base, row, c);
            for (uint32_t k = 0; k < 16; k++) {
                sum += t[m - value(p[k])];
            }
        }
        const uint32_t twice = 2 * sum;
        if (++row_id == 0x10000) {  // the stamps are 16 bits: start again with a clean table
            for (uint32_t i = 0; i < 256; i++) {
                stamp[i] = 0;
            }
            row_id = 1;
        }
        const uint16_t id = static_cast<uint16_t>(row_id);
        for (uint32_t c = 0; c < chunks; c++) {
            uint8_t* p = run(base, row, c);
            for (uint32_t k = 0; k < 16; k++) {
                const uint8_t b = p[k];
                if (stamp[b] != id) {
                    const uint32_t q = (256u * t[m - value(b)] + sum) / twice;
                    memo[b] = static_cast<uint8_t>(q > 127 ? 127 : q);
                    stamp[b] = id;
                }
                p[k] = memo[b];
            }
        }
    }
}

void band_hist(uint8_t* base, uint32_t nt, const uint16_t* t) {
    const uint32_t chunks = 2 * nt;
    for (uint32_t row = 0; row < 32; row++) {
        for (uint32_t c = 0; c < chunks; c++) {
            const uint8_t* p = run(base, row, c);
            for (uint32_t k = 0; k < 16; k++) {
                hist[p[k]]++;
            }
        }
        // the largest value: the positive bytes from 127 down (0x00 is 0), then -0 (0x80), then the negative bytes -1 (0x81) .. -127 (0xff)
        int32_t m = -127;
        for (int32_t b = 127; b >= 0; b--) {
            if (hist[b] != 0) {
                m = b;
                break;
            }
        }
        if (m == -127) {
            for (uint32_t b = 0x80; b < 0x100; b++) {
                if (hist[b] != 0) {
                    m = -static_cast<int32_t>(b & 0x7f);
                    break;
                }
            }
        }
        uint32_t sum = 0;
        for (uint32_t b = 0; b < 256; b++) {
            const uint32_t n = hist[b];
            if (n != 0) {
                sum += n * t[m - value(static_cast<uint8_t>(b))];
            }
        }
        const uint32_t twice = 2 * sum;
        for (uint32_t b = 0; b < 256; b++) {
            if (hist[b] != 0) {
                const uint32_t q = (256u * t[m - value(static_cast<uint8_t>(b))] + sum) / twice;
                memo[b] = static_cast<uint8_t>(q > 127 ? 127 : q);
                hist[b] = 0;
            }
        }
        for (uint32_t c = 0; c < chunks; c++) {
            uint8_t* p = run(base, row, c);
            for (uint32_t k = 0; k < 16; k++) {
                p[k] = memo[p[k]];
            }
        }
    }
}

// A run of 16 bytes as four words.
struct Run {
    uint32_t w[4];
};
inline Run load_run(const uint8_t* p) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
    return {{q[0], q[1], q[2], q[3]}};
}

void band_hist_words(uint8_t* base, uint32_t nt, const uint16_t* t) {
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
        int32_t m = -127;
        for (int32_t b = 127; b >= 0; b--) {
            if (hist[b] != 0) {
                m = b;
                break;
            }
        }
        if (m == -127) {
            for (uint32_t b = 0x80; b < 0x100; b++) {
                if (hist[b] != 0) {
                    m = -static_cast<int32_t>(b & 0x7f);
                    break;
                }
            }
        }
        uint32_t sum = 0;
        for (uint32_t b = 0; b < 256; b++) {
            const uint32_t n = hist[b];
            if (n != 0) {
                sum += n * t[m - value(static_cast<uint8_t>(b))];
            }
        }
        const uint32_t twice = 2 * sum;
        for (uint32_t b = 0; b < 256; b++) {
            if (hist[b] != 0) {
                const uint32_t q = (256u * t[m - value(static_cast<uint8_t>(b))] + sum) / twice;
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

void band_memo_words(uint8_t* base, uint32_t nt, const uint16_t* t, uint32_t& row_id) {
    const uint32_t chunks = 2 * nt;
    for (uint32_t row = 0; row < 32; row++) {
        int32_t m = -127;
        for (uint32_t c = 0; c < chunks; c++) {
            const Run r = load_run(run(base, row, c));
            for (uint32_t i = 0; i < 4; i++) {
                for (uint32_t k = 0; k < 32; k += 8) {
                    const int32_t v = value(static_cast<uint8_t>(r.w[i] >> k));
                    m = v > m ? v : m;
                }
            }
        }
        uint32_t sum = 0;
        for (uint32_t c = 0; c < chunks; c++) {
            const Run r = load_run(run(base, row, c));
            for (uint32_t i = 0; i < 4; i++) {
                for (uint32_t k = 0; k < 32; k += 8) {
                    sum += t[m - value(static_cast<uint8_t>(r.w[i] >> k))];
                }
            }
        }
        const uint32_t twice = 2 * sum;
        if (++row_id == 0x10000) {
            for (uint32_t i = 0; i < 256; i++) {
                stamp[i] = 0;
            }
            row_id = 1;
        }
        const uint16_t id = static_cast<uint16_t>(row_id);
        for (uint32_t c = 0; c < chunks; c++) {
            uint32_t* q = reinterpret_cast<uint32_t*>(run(base, row, c));
            const Run r = load_run(reinterpret_cast<const uint8_t*>(q));
            uint32_t o[4];
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t ow = 0;
                for (uint32_t k = 0; k < 32; k += 8) {
                    const uint8_t b = static_cast<uint8_t>(r.w[i] >> k);
                    if (stamp[b] != id) {
                        const uint32_t d = (256u * t[m - value(b)] + sum) / twice;
                        memo[b] = static_cast<uint8_t>(d > 127 ? 127 : d);
                        stamp[b] = id;
                    }
                    ow |= static_cast<uint32_t>(memo[b]) << k;
                }
                o[i] = ow;
            }
            q[0] = o[0];
            q[1] = o[1];
            q[2] = o[2];
            q[3] = o[3];
        }
    }
}

uint16_t tloc[256];  // the table of exp in local memory (variants 5 and 6)

// floor(num / twice) with one multiplication: `inv` = floor((2^32 - 1) / twice) is at most 2^32 / twice, so the estimate is at most the
// quotient and less than 2 below it (num < 2^23); the loop makes it exact.
inline uint32_t div_by(uint32_t num, uint32_t twice, uint32_t inv) {
    uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(num) * inv) >> 32);
    uint32_t rem = num - q * twice;
    while (rem >= twice) {
        rem -= twice;
        q++;
    }
    return q;
}

void band_recip_words(uint8_t* base, uint32_t nt) {
    const uint32_t chunks = 2 * nt;
    for (uint32_t row = 0; row < 32; row++) {
        int32_t m = -127;
        for (uint32_t c = 0; c < chunks; c++) {
            const Run r = load_run(run(base, row, c));
            for (uint32_t i = 0; i < 4; i++) {
                for (uint32_t k = 0; k < 32; k += 8) {
                    const int32_t v = value(static_cast<uint8_t>(r.w[i] >> k));
                    m = v > m ? v : m;
                }
            }
        }
        uint32_t sum = 0;
        for (uint32_t c = 0; c < chunks; c++) {
            const Run r = load_run(run(base, row, c));
            for (uint32_t i = 0; i < 4; i++) {
                for (uint32_t k = 0; k < 32; k += 8) {
                    sum += tloc[m - value(static_cast<uint8_t>(r.w[i] >> k))];
                }
            }
        }
        const uint32_t twice = 2 * sum, inv = 0xffffffffu / twice;
        for (uint32_t c = 0; c < chunks; c++) {
            uint32_t* q = reinterpret_cast<uint32_t*>(run(base, row, c));
            const Run r = load_run(reinterpret_cast<const uint8_t*>(q));
            uint32_t o[4];
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t ow = 0;
                for (uint32_t k = 0; k < 32; k += 8) {
                    const uint32_t d = div_by(256u * tloc[m - value(static_cast<uint8_t>(r.w[i] >> k))] + sum, twice, inv);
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
}

void band_hist_recip(uint8_t* base, uint32_t nt) {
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
        int32_t m = -127;
        for (int32_t b = 127; b >= 0; b--) {
            if (hist[b] != 0) {
                m = b;
                break;
            }
        }
        if (m == -127) {
            for (uint32_t b = 0x80; b < 0x100; b++) {
                if (hist[b] != 0) {
                    m = -static_cast<int32_t>(b & 0x7f);
                    break;
                }
            }
        }
        uint32_t sum = 0;
        for (uint32_t b = 0; b < 256; b++) {
            const uint32_t n = hist[b];
            if (n != 0) {
                sum += n * tloc[m - value(static_cast<uint8_t>(b))];
            }
        }
        const uint32_t twice = 2 * sum, inv = 0xffffffffu / twice;
        for (uint32_t b = 0; b < 256; b++) {
            if (hist[b] != 0) {
                const uint32_t q = div_by(256u * tloc[m - value(static_cast<uint8_t>(b))] + sum, twice, inv);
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

}  // namespace

void kernel_main() {
    const uint32_t variant = get_arg_val<uint32_t>(0);
    const uint32_t in_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t res_addr = get_arg_val<uint32_t>(3);
    const uint32_t mt = get_arg_val<uint32_t>(4);
    const uint32_t nt = get_arg_val<uint32_t>(5);
    const uint32_t reps = get_arg_val<uint32_t>(6);

    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr auto res_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto in = TensorAccessor(in_args, in_addr, 1024);
    const auto out = TensorAccessor(out_args, out_addr, 1024);
    const auto res = TensorAccessor(res_args, res_addr, 256);

    const uint32_t table_addr = get_write_ptr(0), src_addr = get_write_ptr(1), work_addr = get_write_ptr(2);
    volatile tt_l1_ptr uint32_t* result = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(3));
    const uint32_t tiles = mt * nt;
    noc_async_read(in.get_noc_addr(0), table_addr, 1024);
    for (uint32_t i = 0; i < tiles; i++) {
        noc_async_read(in.get_noc_addr(1 + i), src_addr + i * 1024, 1024);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint16_t* t = reinterpret_cast<const uint16_t*>(table_addr);
    for (uint32_t i = 0; i < 256; i++) {
        hist[i] = 0;
        stamp[i] = 0;
    }
    uint32_t row_id = 0;
    uint64_t cycles = 0;
    for (uint32_t i = 0; i < 255; i++) {  // (in the operation: once per softmax layer, 255 loads)
        tloc[i] = t[i];
    }
    for (uint32_t r = 0; r < reps; r++) {
        const uint32_t* s = reinterpret_cast<const uint32_t*>(src_addr);
        uint32_t* w = reinterpret_cast<uint32_t*>(work_addr);
        for (uint32_t i = 0; i < tiles * 256; i++) {
            w[i] = s[i];
        }
        const uint64_t t0 = get_timestamp();
        for (uint32_t m = 0; m < mt; m++) {
            uint8_t* base = reinterpret_cast<uint8_t*>(work_addr + m * nt * 1024);
            if (variant == 0) {
                band_loop(base, nt, t);
            } else if (variant == 1) {
                band_memo(base, nt, t, row_id);
            } else if (variant == 2) {
                band_hist(base, nt, t);
            } else if (variant == 3) {
                band_hist_words(base, nt, t);
            } else if (variant == 4) {
                band_memo_words(base, nt, t, row_id);
            } else if (variant == 5) {
                band_recip_words(base, nt);
            } else {
                band_hist_recip(base, nt);
            }
        }
        cycles += get_timestamp() - t0;
    }
    invalidate_l1_cache();
    [[maybe_unused]] const uint32_t settled = *reinterpret_cast<volatile uint32_t*>(work_addr + tiles * 1024 - 4);
    for (uint32_t i = 0; i < tiles; i++) {
        noc_async_write(work_addr + i * 1024, out.get_noc_addr(i), 1024);
    }
    for (uint32_t i = 0; i < 64; i++) {
        result[i] = 0;
    }
    result[0] = static_cast<uint32_t>(cycles);
    result[1] = static_cast<uint32_t>(cycles >> 32);
    result[2] = reps;
    result[3] = reinterpret_cast<uint32_t>(&hist[0]);
    result[4] = work_addr;
    [[maybe_unused]] const uint32_t settled2 = result[2];
    noc_async_write(reinterpret_cast<uint32_t>(result), res.get_noc_addr(0), 256);
    noc_async_write_barrier();
}
