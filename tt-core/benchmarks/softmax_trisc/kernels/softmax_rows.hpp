// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The softmax of some rows of a band, for any of the three TRISCs (benchmark only). The code is `softmax_band` of the operation
// (src/device/kernels/compute/act_lut.hpp, which exists on the pack RISC-V only) with two additions: a range of rows, and the largest value
// of a row given from outside (the vector unit computed it) instead of found by a pass or a scan.

#pragma once

#include <cstdint>

#include "internal/tt-1xx/cache.h"

namespace bench {

using word = uint32_t __attribute__((may_alias));

#ifdef TRISC_PACK
// the pack RISC-V already has the operation's copy of this in its 4 KB of local memory: use it
#define BENCH_LOCAL zkml::act::softmax_local
#else
struct Local {
    uint16_t exp[256];    // the table of exp
    uint16_t count[256];  // per byte value: how often it occurs in the row; all zero between two rows
    uint8_t out[256];     // per byte value: its result in the current row
};
inline Local local;
#define BENCH_LOCAL bench::local
#endif

inline int32_t value(uint32_t b) { return (b & 0x80) ? -static_cast<int32_t>(b & 0x7f) : static_cast<int32_t>(b); }

inline uint32_t div(uint32_t num, uint32_t twice, uint32_t inv) {
    uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(num) * inv) >> 32);
    uint32_t rem = num - q * twice;
    while (rem >= twice) {
        rem -= twice;
        q++;
    }
    return q;
}

inline void copy_table(const uint8_t* table) {
    const uint16_t* t = reinterpret_cast<const uint16_t*>(table);
    for (uint32_t i = 0; i < 255; i++) {
        BENCH_LOCAL.exp[i] = t[i];
    }
    for (uint32_t i = 0; i < 256; i++) {
        BENCH_LOCAL.count[i] = 0;
    }
}

struct Row {
    uint8_t* base;
    uint32_t tile_bytes, chunks, in_tile;
    Row(uint8_t* b, uint32_t nt, uint32_t stride, uint32_t row) :
        base(b), tile_bytes(stride), chunks(2 * nt), in_tile((row >> 4) * 512 + (row & 15) * 16) {}
    word* run(uint32_t c) const { return reinterpret_cast<word*>(base + (c >> 1) * tile_bytes + in_tile + (c & 1) * 256); }
    int32_t largest() const {
        int32_t m = -127;
        for (uint32_t c = 0; c < chunks; c++) {
            const word* p = run(c);
            const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
            for (uint32_t i = 0; i < 4; i++) {
                for (uint32_t k = 0; k < 32; k += 8) {
                    const int32_t v = value((w[i] >> k) & 0xff);
                    m = v > m ? v : m;
                }
            }
        }
        return m;
    }
    uint32_t sum(int32_t m) const {
        uint32_t s = 0;
        for (uint32_t c = 0; c < chunks; c++) {
            const word* p = run(c);
            const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
            for (uint32_t i = 0; i < 4; i++) {
                for (uint32_t k = 0; k < 32; k += 8) {
                    s += BENCH_LOCAL.exp[m - value((w[i] >> k) & 0xff)];
                }
            }
        }
        return s;
    }
    void results(int32_t m, uint32_t sum) const {
        const uint32_t twice = sum == 0 ? 1 : 2 * sum, inv = 0xffffffffu / twice;
        for (uint32_t c = 0; c < chunks; c++) {
            word* p = run(c);
            const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
            uint32_t o[4];
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t ow = 0;
                for (uint32_t k = 0; k < 32; k += 8) {
                    const uint32_t q = div(256u * BENCH_LOCAL.exp[m - value((w[i] >> k) & 0xff)] + sum, twice, inv);
                    ow |= (q > 127 ? 127u : q) << k;
                }
                o[i] = ow;
            }
            p[0] = o[0];
            p[1] = o[1];
            p[2] = o[2];
            p[3] = o[3];
        }
    }
};

// The largest value of row `row` of the band from what the vector unit left: per block of the band one page at `maxes`, in which the 16 bytes
// of the row in the left faces hold, in the even bytes, the largest value of 8 groups of columns (the odd bytes are not written).
inline int32_t row_max_of(const uint8_t* maxes, uint32_t blocks, uint32_t row) {
    const uint32_t in_tile = (row >> 4) * 512 + (row & 15) * 16;
    int32_t m = -127;
    for (uint32_t b = 0; b < blocks; b++) {
        const word* p = reinterpret_cast<const word*>(maxes + b * 1024 + in_tile);
        const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
        for (uint32_t i = 0; i < 4; i++) {
            const int32_t lo = value(w[i] & 0xff), hi = value((w[i] >> 16) & 0xff);
            m = lo > m ? lo : m;
            m = hi > m ? hi : m;
        }
    }
    return m;
}

// The softmax of the rows [r0, r1) of the band of `nt` tiles at `base`, in place. `maxes`: null, or the pages of `row_max_of`.
inline void rows(uint8_t* base, uint32_t nt, uint32_t tile_bytes, uint32_t r0, uint32_t r1, const uint8_t* maxes, uint32_t blocks) {
    auto& L = BENCH_LOCAL;
    const uint32_t chunks = 2 * nt;
    for (uint32_t row = r0; row < r1; row++) {
        const Row r(base, nt, tile_bytes, row);
        const bool known = maxes != nullptr;
        int32_t m = known ? row_max_of(maxes, blocks, row) : -128;
        if (nt >= 4) {
            for (uint32_t c = 0; c < chunks; c++) {
                const word* p = r.run(c);
                const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
                for (uint32_t i = 0; i < 4; i++) {
                    L.count[w[i] & 0xff]++;
                    L.count[(w[i] >> 8) & 0xff]++;
                    L.count[(w[i] >> 16) & 0xff]++;
                    L.count[w[i] >> 24]++;
                }
            }
            if (!known) {
                for (int32_t b = 127; b >= 0; b--) {
                    if (L.count[b] != 0) {
                        m = b;
                        break;
                    }
                }
                for (uint32_t b = 0x80; m == -128 && b < 0x100; b++) {
                    if (L.count[b] != 0) {
                        m = -static_cast<int32_t>(b & 0x7f);
                    }
                }
            }
            uint32_t sum = 0;
            for (uint32_t b = 0; b < 256; b++) {
                const uint32_t n = L.count[b];
                if (n != 0) {
                    sum += n * L.exp[m - value(b)];
                }
            }
            const uint32_t twice = sum == 0 ? 1 : 2 * sum, inv = 0xffffffffu / twice;
            for (uint32_t b = 0; b < 256; b++) {
                if (L.count[b] != 0) {
                    const uint32_t q = div(256u * L.exp[m - value(b)] + sum, twice, inv);
                    L.out[b] = static_cast<uint8_t>(q > 127 ? 127 : q);
                    L.count[b] = 0;
                }
            }
            for (uint32_t c = 0; c < chunks; c++) {
                word* p = r.run(c);
                const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
                uint32_t o[4];
                for (uint32_t i = 0; i < 4; i++) {
                    o[i] = L.out[w[i] & 0xff] | (L.out[(w[i] >> 8) & 0xff] << 8) | (L.out[(w[i] >> 16) & 0xff] << 16) |
                           (static_cast<uint32_t>(L.out[w[i] >> 24]) << 24);
                }
                p[0] = o[0];
                p[1] = o[1];
                p[2] = o[2];
                p[3] = o[3];
            }
        } else {
            if (!known) {
                m = r.largest();
            }
            r.results(m, r.sum(m));
        }
    }
    // the stores are in L1 before anybody is told that the rows are done
    invalidate_l1_cache();
    if (r1 > r0) {
        const volatile uint32_t* last = reinterpret_cast<const volatile uint32_t*>(Row(base, nt, tile_bytes, r1 - 1).run(chunks - 1) + 3);
        [[maybe_unused]] const uint32_t settled = *last;
    }
}

}  // namespace bench
