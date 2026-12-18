// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The table activations of execute_network on the device: `out = T[r]` on the requantized int8 bytes (see common/activation.hpp).
//
// Everything here runs on the pack RISC-V (TRISC2), on bytes the packer has already written to L1:
//
//   * the exponents. The scalers `2^k` of the input, of the weights and of the requantization are computed by the SFPU and packed as fp32 tiles;
//     `note_scaler` reads the exponent of such a tile back from L1 (before it is pushed to the writer). The running exponent of the activations is
//     `e = e_in + kw + ko`, which selects the table of a layer.
//   * the tables. The reader puts them into the resident buffer `c_lut`, 256 bytes each: indexed by the sign-magnitude byte of r, holding the
//     sign-magnitude byte of the result.
//   * the pass. After the requantization sweep has packed a block of output tiles (and before they are pushed), every byte is replaced by its table
//     entry. This is a plain RISC-V loop, about a hundred times slower per tile than the SFPU sweep that produced it: the price of exactness without
//     a transcendental function on the device.
//
// Between a pack and the read of its bytes the RISC-V waits for the Tensix (`tensix_sync`): the pack thread has, by then, issued the instructions
// that release the DST half, which themselves wait for the packer to finish writing. Two more orderings are made explicit (audit round 5; neither
// was ever observed to fail): the RISC-V's small L1 data cache is not coherent with writes of the packer, so it is invalidated before such bytes are
// read (the same addresses are read again a layer or two later); and the last stores of the table pass are read back before the function returns,
// so that they have reached L1 before the push that releases the consumer is issued (stores to L1 and to the Tensix instruction buffer are not
// ordered against each other).

#pragma once

#include <cstdint>

#include "device/operations/network_execution/device/multi_core_layout.hpp"  // the slots of the softmax on a grid (plain constants)
#include "device/operations/network_execution/device/network_layout.hpp"     // bias and skip connections (plain constants)
#include "internal/tt-1xx/cache.h"

// A kernel of a network with 10-bit activations defines ZKML_ACT_WIDE as true before this header: the values are then 16-bit datums of
// the FPU's integer type (bit 15 the sign, bits 10..14 the raw exponent 16, bits 0..9 the magnitude; zero is 0) in tiles of 2048 bytes, and
// a table has 2048 entries of 16 bits, indexed by the sign and the magnitude and holding the datum of the result.
#ifndef ZKML_ACT_WIDE
#define ZKML_ACT_WIDE false
#endif

namespace zkml::act {

constexpr bool wide_act = ZKML_ACT_WIDE;

#if defined(TRISC_PACK) || defined(TRISC_UNPACK) || defined(TRISC_MATH)

// ---- the softmax: the code of a row, on any of the three TRISCs ----
//
// The rows of a band are independent, and while the pack RISC-V computes them the unpack and the math RISC-V of the core have nothing to do
// (the next thing they are asked for waits behind the softmax). So the rows are divided among the three (`softmax_part_begin`): the pack
// RISC-V, which knows when the bytes are in L1, sends the other two an address through the hardware mailboxes (a read of an empty mailbox
// blocks, so it is also the wait), computes its own rows and waits for a word from each. Every RISC-V has its own copy of the table of exp
// and of the counts. benchmarks/softmax_trisc has the measurements: 2.7 to 3.0 times for every width.

// The routines below are in the kernels of all three RISC-Vs and are called from several places: one copy each, not one per call (the
// text of the kernels is part of the kernel-config buffer, which is what limits the number of layers).
#define ZKML_SOFTMAX_FN __attribute__((noinline))

using wide_half = uint16_t __attribute__((may_alias));
constexpr uint32_t softmax_tile_bytes = wide_act ? 2048 : 1024;  // a tile of activations: what the packed bands and the activation buffers are made of

// What the softmax keeps in the RISC-V's local memory (see `softmax_band_rows`).
// A RISC-V has 4 KB of local memory for everything: 2 KB are the system's, the rest is the globals of the kernel AND its stack. The table
// of exp was once copied here too (512 bytes), which left the unpack RISC-V 292 bytes of stack; when its frames grew to about that, the
// stack ran into `of` (seen on the device as wrong rows of that RISC-V's part of a 10-bit softmax, the only case that reads `of` there).
// So the table of exp is read in L1 (`softmax_exp`), and with 10-bit activations, where the counts are not used, the two arrays are one
// element long.
constexpr uint32_t softmax_local_entries = wide_act ? 1 : 256;
struct SoftmaxLocal {
    uint16_t count[softmax_local_entries];  // per byte value: how often it occurs in the row; all zero between two rows
    uint8_t out[softmax_local_entries];     // per byte value: its result in the current row
    const uint8_t* of;    // the table of exp of the layer, in L1; pack RISC-V: reset by `begin` and `select` (no initializer: nothing here may need a constructor)
};
inline SoftmaxLocal softmax_local;
using softmax_half = uint16_t __attribute__((may_alias));
// Entry `d` of the table of exp of the layer (16 bits, little endian; the bank is 16-byte aligned).
inline uint32_t softmax_exp(int32_t d) { return reinterpret_cast<const softmax_half*>(softmax_local.of)[d]; }

// Rows [softmax_part_begin(rows, p), softmax_part_begin(rows, p + 1)) are those of part p: 0 the pack, 1 the unpack, 2 the math RISC-V.
// `rows` is a multiple of 32 (also used for the bytes of a block of tiles: a multiple of 1024, whose parts are multiples of 4).
inline uint32_t softmax_part_begin(uint32_t rows, uint32_t part) {
    return part == 0 ? 0 : part == 1 ? rows * 11 / 32 : part == 2 ? rows * 22 / 32 : rows;
}

// The stores of this RISC-V are in L1 before anybody is told about them: a fence, and the last word stored read back.
inline void softmax_settle(const void* last_word) {
    invalidate_l1_cache();
    [[maybe_unused]] const uint32_t settled = *reinterpret_cast<const volatile uint32_t*>(last_word);
}

// A table activation on the bytes [b0, b1) of a packed block at `p` (multiples of 4): every byte replaced by its entry of the table `t`
// (256 bytes in L1, indexed by the sign-magnitude byte).
ZKML_SOFTMAX_FN inline void apply_bytes(const uint8_t* t, uint8_t* p, uint32_t b0, uint32_t b1) {
    if (wide_act) {
        // 16-bit datums: the entry of the sign and the magnitude
        const wide_half* t16 = reinterpret_cast<const wide_half*>(t);
        wide_half* v = reinterpret_cast<wide_half*>(p);
        for (uint32_t i = b0 / 2; i < b1 / 2; i += 2) {
            const uint32_t x = v[i], y = v[i + 1];
            const uint16_t a = t16[((x >> 15) << 10) | (x & 0x3ff)], b = t16[((y >> 15) << 10) | (y & 0x3ff)];
            v[i] = a;
            v[i + 1] = b;
        }
        if (b1 > b0) {
            softmax_settle(p + b1 - 4);
        }
        return;
    }
    for (uint32_t i = b0; i < b1; i += 4) {
        const uint8_t a = t[p[i]], b = t[p[i + 1]], c = t[p[i + 2]], d = t[p[i + 3]];
        p[i] = a;
        p[i + 1] = b;
        p[i + 2] = c;
        p[i + 3] = d;
    }
    if (b1 > b0) {
        softmax_settle(p + b1 - 4);
    }
}

// The softmax of the 32 rows of the band of `nt` tiles just packed to `cb` (not yet pushed): row r of the band is the bytes r of every tile of the
// band, a tile being four 16x16 faces. Per row: the largest value m, the sum S of E_j = exp_table[m - r_j], and
// out_j = min(127, (256 * E_j + S) / (2 * S)), see common/activation.hpp. The requantized bytes are sign-magnitude; the results are not negative.
//
// `softmax_band_rows` is the work, for the rows [r0, r1) of a band: the band is the `nt` tiles at `base`, `base + stride`, `base + 2 * stride`, ... (bytes), already settled in L1.
// `softmax` is the band the packer has just written to `cb`, tile after tile.
//
// How it is computed (benchmarks/softmax_riscv has the measurements; every way gives the same bytes, the division is the same):
//  - The bytes are read and written as 32-bit words, the four words of a run of 16 bytes before anything is stored, and the table of exp is a
//    copy in the RISC-V's local memory (made once per softmax layer).
//  - floor(num / 2S) is a multiplication with the reciprocal of 2S (one division per row) and an exact correction (`softmax_div`).
//  - From 128 features on, a row is two passes: one counts its byte values, then m, S and the result of every value that occurs come from the
//    256 counts, and the second pass replaces every byte by the result of its value (one division per distinct value instead of per element).
//    Narrower rows are three passes (the largest value, the sum, the results): the scans of the 256 counts would cost more than they save.

using softmax_word = uint32_t __attribute__((may_alias));

// floor(num / twice) for num < 2^23: `inv` = floor((2^32 - 1) / twice) is at most 2^32 / twice, so the estimate is not above the quotient and
// less than 2 below it; the loop makes it exact.
inline uint32_t softmax_div(uint32_t num, uint32_t twice, uint32_t inv) {
    uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(num) * inv) >> 32);
    uint32_t rem = num - q * twice;
    while (rem >= twice) {
        rem -= twice;
        q++;
    }
    return q;
}

// The table of exp of a new layer, and the counts cleared.
ZKML_SOFTMAX_FN inline void softmax_local_copy(const uint8_t* table) {
    SoftmaxLocal& L = softmax_local;
    if (wide_act) {
        L.of = table;
        return;
    }
    for (uint32_t i = 0; i < 256; i++) {
        L.count[i] = 0;
    }
    L.of = table;
}

inline int32_t softmax_value(uint32_t b) { return (b & 0x80) ? -static_cast<int32_t>(b & 0x7f) : static_cast<int32_t>(b); }

// ---- wide (10-bit) values: 16-bit datums, 16 of them (8 words) in a run of a row; the output is min(1023, (2048 E + S) / 2S) ----
constexpr uint32_t run_words = wide_act ? 8 : 4;       // the words of one run of 16 values
constexpr uint32_t softmax_w = wide_act ? 2 : 1;       // bytes per value
inline int32_t softmax_value16(uint32_t h) { return (h & 0x8000) ? -static_cast<int32_t>(h & 0x3ff) : static_cast<int32_t>(h & 0x3ff); }
inline uint32_t softmax_exp16(int32_t d) { return softmax_exp(d); }
inline uint32_t softmax_result16(int32_t d, uint32_t sum, uint32_t twice, uint32_t inv) {
    const uint32_t q = softmax_div(2048u * softmax_exp16(d) + sum, twice, inv);
    return q == 0 ? 0u : (0x4000u | (q > 1023 ? 1023u : q));  // the datum of the result (not negative)
}

// One row of a band, the three passes one at a time (the split softmax of a grid needs them apart: softmax_split). `chunks` runs of 16 bytes;
// run c of row `row` is at `base + (c >> 1) * tile_bytes` in its tile.
struct SoftmaxRow {
    uint8_t* base;
    uint32_t tile_bytes, chunks, in_tile;
    SoftmaxRow(uint8_t* b, uint32_t nt, uint32_t stride, uint32_t row) :
        base(b), tile_bytes(stride), chunks(2 * nt), in_tile(softmax_w * ((row >> 4) * 512 + (row & 15) * 16)) {}
    softmax_word* run(uint32_t c) const { return reinterpret_cast<softmax_word*>(base + (c >> 1) * tile_bytes + in_tile + (c & 1) * 256 * softmax_w); }
    ZKML_SOFTMAX_FN int32_t largest() const {
        if (wide_act) {
            int32_t m = -1023;
            for (uint32_t c = 0; c < chunks; c++) {
                const softmax_word* p = run(c);
                for (uint32_t i = 0; i < 8; i++) {
                    const uint32_t w = p[i];
                    const int32_t a = softmax_value16(w & 0xffff), b = softmax_value16(w >> 16);
                    m = a > m ? a : m;
                    m = b > m ? b : m;
                }
            }
            return m;
        }
        int32_t m = -127;
        for (uint32_t c = 0; c < chunks; c++) {
            const softmax_word* p = run(c);
            const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
            for (uint32_t i = 0; i < 4; i++) {
                for (uint32_t k = 0; k < 32; k += 8) {
                    const int32_t v = softmax_value((w[i] >> k) & 0xff);
                    m = v > m ? v : m;
                }
            }
        }
        return m;
    }
    ZKML_SOFTMAX_FN uint32_t sum(int32_t m) const {
        uint32_t s = 0;
        if (wide_act) {
            for (uint32_t c = 0; c < chunks; c++) {
                const softmax_word* p = run(c);
                for (uint32_t i = 0; i < 8; i++) {
                    const uint32_t w = p[i];
                    s += softmax_exp16(m - softmax_value16(w & 0xffff)) + softmax_exp16(m - softmax_value16(w >> 16));
                }
            }
            return s;
        }
        for (uint32_t c = 0; c < chunks; c++) {
            const softmax_word* p = run(c);
            const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
            for (uint32_t i = 0; i < 4; i++) {
                for (uint32_t k = 0; k < 32; k += 8) {
                    s += softmax_exp(m - softmax_value((w[i] >> k) & 0xff));
                }
            }
        }
        return s;
    }
    ZKML_SOFTMAX_FN void results(int32_t m, uint32_t sum) const {
        // (a sum of 0 cannot come from the generated tables, where exp[0] = 4096; a foreign bank must not hang the core in `softmax_div`)
        const uint32_t twice = sum == 0 ? 1 : 2 * sum, inv = 0xffffffffu / twice;
        if (wide_act) {
            for (uint32_t c = 0; c < chunks; c++) {
                softmax_word* p = run(c);
                uint32_t o[8];
                for (uint32_t i = 0; i < 8; i++) {
                    const uint32_t w = p[i];
                    o[i] = softmax_result16(m - softmax_value16(w & 0xffff), sum, twice, inv) |
                           (softmax_result16(m - softmax_value16(w >> 16), sum, twice, inv) << 16);
                }
                for (uint32_t i = 0; i < 8; i++) {
                    p[i] = o[i];
                }
            }
            return;
        }
        for (uint32_t c = 0; c < chunks; c++) {
            softmax_word* p = run(c);
            const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
            uint32_t o[4];
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t ow = 0;
                for (uint32_t k = 0; k < 32; k += 8) {
                    const uint32_t q = softmax_div(256u * softmax_exp(m - softmax_value((w[i] >> k) & 0xff)) + sum, twice, inv);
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

ZKML_SOFTMAX_FN inline void softmax_band_rows(uint8_t* base, uint32_t nt, uint32_t tile_bytes, uint32_t r0, uint32_t r1) {
    SoftmaxLocal& L = softmax_local;
    const uint32_t chunks = 2 * nt;  // a row is 2 * nt runs of 16 bytes: the left and the right face of every tile
    auto value = softmax_value;
    for (uint32_t row = r0; row < r1; row++) {
        const SoftmaxRow r(base, nt, tile_bytes, row);
        auto run = [&](uint32_t c) { return r.run(c); };
        if (nt >= 4 && !wide_act) {  // (wide: 2047 values, no table of counts: always the three passes)
            for (uint32_t c = 0; c < chunks; c++) {
                const softmax_word* p = run(c);
                const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
                for (uint32_t i = 0; i < 4; i++) {
                    L.count[w[i] & 0xff]++;
                    L.count[(w[i] >> 8) & 0xff]++;
                    L.count[(w[i] >> 16) & 0xff]++;
                    L.count[w[i] >> 24]++;
                }
            }
            // the largest value: the positive bytes from 127 down (0x00 is 0), then -0 (0x80), then -1 (0x81) .. -127 (0xff)
            int32_t m = -128;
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
            uint32_t sum = 0;
            for (uint32_t b = 0; b < 256; b++) {
                const uint32_t n = L.count[b];
                if (n != 0) {
                    sum += n * softmax_exp(m - value(b));
                }
            }
            const uint32_t twice = sum == 0 ? 1 : 2 * sum, inv = 0xffffffffu / twice;
            for (uint32_t b = 0; b < 256; b++) {
                if (L.count[b] != 0) {
                    const uint32_t q = softmax_div(256u * softmax_exp(m - value(b)) + sum, twice, inv);
                    L.out[b] = static_cast<uint8_t>(q > 127 ? 127 : q);
                    L.count[b] = 0;
                }
            }
            for (uint32_t c = 0; c < chunks; c++) {
                softmax_word* p = run(c);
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
            const int32_t m = r.largest();
            r.results(m, r.sum(m));
        }
    }
    // the stores above are in L1 before anybody is told that the rows are done: a fence (the documented ordering point), and the last word
    // read back
    if (r1 > r0) {
        softmax_settle(SoftmaxRow(base, nt, tile_bytes, r1 - 1).run(chunks - 1) + run_words - 1);
    }
}

// The softmax of a layer on a grid of cores (multi_core_layout.hpp, "The softmax"): the core's slice of the layer's requantized output is in its
// own activation buffer `cb_act` (the writer put it there and stored the tag "landed"), `mt` bands of `nt` tiles from tile `first` on, in
// column-major order (tile row m of column tile k is tile k * mt + m). With one core in the grid row (`C == 1`) the slice is the complete rows
// and this is `softmax_band`. Otherwise: the largest value of every row of the slice goes to the writer (a page of `cb_out`), the largest of the
// C values in the slots is the row's; the same with the sums; then the results of the slice, in place. A last page tells the writer that the
// slice is final. `area`: `c_smx`; `me`: the grid column; `tag_of(kind)`: the tag of this layer.
struct SoftmaxSplit {
    uint32_t cb_act, cb_out, cb_area, mt, nt, first, C, me, nonce, layer;
    bool counts;  // `c_smx` has room for the counts of the rows: a slice of `smx_counts_tiles` tiles or more uses them
};

// A wide slice (multi_core_layout.hpp, `smx_counts`): the three steps of a row from the counts of its byte values instead of three passes.
// Step 1 counts the bytes of the row (in local memory), returns its largest value and moves the 256 counts to `keep` in L1.
ZKML_SOFTMAX_FN inline int32_t softmax_count_row(const SoftmaxRow& r, uint32_t* keep) {
    SoftmaxLocal& L = softmax_local;
    for (uint32_t c = 0; c < r.chunks; c++) {
        const softmax_word* p = r.run(c);
        const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
        for (uint32_t i = 0; i < 4; i++) {
            L.count[w[i] & 0xff]++;
            L.count[(w[i] >> 8) & 0xff]++;
            L.count[(w[i] >> 16) & 0xff]++;
            L.count[w[i] >> 24]++;
        }
    }
    int32_t m = -128;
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
    for (uint32_t b = 0; b < 256; b += 2) {
        keep[b >> 1] = L.count[b] | (static_cast<uint32_t>(L.count[b + 1]) << 16);
        L.count[b] = 0;
        L.count[b + 1] = 0;
    }
    return m;
}
// Step 2: the sum of exp of the row's slice against the row's largest value `m`.
ZKML_SOFTMAX_FN inline uint32_t softmax_sum_of_counts(const uint32_t* keep, int32_t m) {
    uint32_t sum = 0;
    for (uint32_t b = 0; b < 256; b += 2) {
        const uint32_t w = keep[b >> 1];
        if (w != 0) {
            sum += (w & 0xffff) * softmax_exp(m - softmax_value(b)) + (w >> 16) * softmax_exp(m - softmax_value(b + 1));
        }
    }
    return sum;
}
// Step 3: the result of every value that occurs in the row's slice, and the bytes replaced.
ZKML_SOFTMAX_FN inline void softmax_results_of_counts(const SoftmaxRow& r, const uint32_t* keep, int32_t m, uint32_t sum) {
    SoftmaxLocal& L = softmax_local;
    const uint32_t twice = sum == 0 ? 1 : 2 * sum, inv = 0xffffffffu / twice;
    for (uint32_t b = 0; b < 256; b += 2) {
        const uint32_t w = keep[b >> 1];
        if (w != 0) {
            for (uint32_t j = 0; j < 2; j++) {
                if (((w >> (16 * j)) & 0xffff) != 0) {
                    const uint32_t q = softmax_div(256u * softmax_exp(m - softmax_value(b + j)) + sum, twice, inv);
                    L.out[b + j] = static_cast<uint8_t>(q > 127 ? 127 : q);
                }
            }
        }
    }
    for (uint32_t c = 0; c < r.chunks; c++) {
        softmax_word* p = r.run(c);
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
}
#endif  // any TRISC

#ifdef TRISC_PACK

struct State {
    int32_t last = 0;                // the exponent of the scaler packed last
    bool last_zero = false;          // that scaler was the mark 2^127 of an all-zero tensor
    bool in_zero = false;            // the activations the next layer reads are an all-zero tensor (their exponent is nominal)
    int32_t e = 0;                   // the exponent of the activations the next layer reads
    int32_t kw = 0;                  // the exponent of the weights of the current layer
    const uint8_t* bank = nullptr;   // the tables in L1
    const uint8_t* table = nullptr;  // the table of the current layer, or null
    bool softmax = false;            // the current layer is a softmax: `table` is its table of exp (255 entries of 16 bits)
    int32_t slot_e[2] = {0, 0};      // the exponents of the activations saved in skip_a and skip_b (skip connections)
};
inline State state;

// The address of the first byte the packer writes for the pages reserved (not yet pushed) at the back of `cb`.
inline uint8_t* reserved_bytes(uint32_t cb) {
    return reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(get_local_cb_interface(cb).fifo_wr_ptr) << cb_addr_shift);
}

// The exponent k of the fp32 scaler tile `2^k` just packed to `cb` and not yet pushed.
inline void note_scaler(uint32_t cb) {
    ckernel::tensix_sync();
    invalidate_l1_cache();
    const uint32_t bits = *reinterpret_cast<volatile uint32_t*>(reserved_bytes(cb));
    // (the scaler 2^127 of an all-zero tensor counts as the exponent 0 in the chain: `chain_exponent`)
    const int32_t k = static_cast<int32_t>((bits >> 23) & 0xff) - 127;
    state.last = zkml::network::chain_exponent(k);
    state.last_zero = k >= zkml::network::zero_tensor_exponent;
}

// The scaler noted last is the one of the INPUT of the network: its exponent is the exponent of the activations layer 0 reads. An
// all-zero input has a nominal exponent (`zkml::network::zero_input_exponent`): the bits of the activations, 7 or 10, until a layer
// with a bias reads it, whose `quantize_bias` takes the exponent the host has put next to the bias.
inline void note_input() {
    state.in_zero = state.last_zero;
    state.e = state.last_zero ? static_cast<int32_t>(wide_act ? zkml::network::act_bits_wide : zkml::network::act_bits_narrow) : state.last;
}

// Waits for the reader to have filled the table buffer (`tiles` tiles; the pack thread has no other way to know) and resets the state.
inline void begin(uint32_t cb_lut, uint32_t tiles) {
    state = State{};
    softmax_local.of = nullptr;
    if (tiles != 0) {
        volatile tt_l1_ptr uint32_t* received = get_cb_tiles_received_ptr(cb_lut);
        while (static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(received))) < tiles) {
        }
        // On this RISC-V only the write side of a buffer's interface is initialized; the pack thread never writes this buffer, so its write
        // pointer is the start of the buffer.
        state.bank = reserved_bytes(cb_lut);
    }
}

// The table of the layer whose requantization scaler was noted last: `base` its first table (or `no_lut`), `count` its number of tables (one per
// exponent from `e_min`, or 1), `fixed`: its output has the exponent 7, `softmax`: the tables are the softmax's tables of exp, two faces each. Also
// moves the running exponent to the output of the layer. `keeps_zero`: the activation of the layer maps 0 to 0 (every one but the sigmoid
// and the softmax), so that zero accumulators give an all-zero tensor of activations (`state.in_zero`).
// `activation`: the number of the layer's activation (network_layout.hpp), which says what the exponent of its output is.
inline void select(uint32_t base, uint32_t count, uint32_t activation, bool softmax, int32_t e_min, uint32_t no_lut, uint32_t lut_bytes, bool keeps_zero) {
    state.in_zero = state.last_zero && keeps_zero;
    // (a layer whose accumulators are all zero has the nominal exponent of an all-zero tensor of activations: `layer_exponent`)
    const int32_t e = state.last_zero ? static_cast<int32_t>(wide_act ? zkml::network::act_bits_wide : zkml::network::act_bits_narrow) : state.e + state.kw + state.last;
    state.e = e;
    state.table = nullptr;
    state.softmax = softmax;
    softmax_local.of = nullptr;  // the tables of a new program may be at the same address
    if (base == no_lut) {
        return;
    }
    const uint32_t idx = zkml::network::activation_table_index(activation, e, count, e_min, wide_act);
    state.table = state.bank + lut_bytes * (base + (softmax && !wide_act ? 2 * idx : idx));
    // (sigmoid, tanh and softmax are in units of 1/128, or of 1/1024; a square root halves the exponent; ...)
    state.e = zkml::network::activation_output_exponent(activation, e, wide_act);
}

// ---- bias and skip connections (network_layout.hpp; execute_network.hpp has the definitions) ----
//
// Both are the START value of the accumulator, at the accumulator's exponent `e_in + kw`, which this RISC-V knows when the scaler of the
// layer's weights has been noted (`state.e` is still the exponent of the layer's input, `state.kw` is set).

// The activations just saved in `slot` (1: skip_a, 2: skip_b) have the present exponent: call when `state.e` is the exponent of what was
// saved (after the quantization of x; after `select` of a layer).
inline void note_saved(uint32_t slot) {
    if (slot != 0) {
        state.slot_e[slot - 1] = state.e;
    }
}

// Before the matmul of a layer with a skip connection: the shift `d` of the added activations to the math RISC-V, which builds the start
// values (`acc_init_begin`). A negative d (the source is finer than the accumulator) is sent as it is, in two's complement: the math
// RISC-V then rounds the added values (`acc_init_round_body`). Clamped to -max_skip_round .. max_skip_shift (beyond -11 every activation
// rounds to 0; the host reports a run above 20).
inline void skip_shift_to_math(uint32_t skip) {
    namespace net = zkml::network;
    if (skip == net::skip_none) {
        return;
    }
    const int32_t e_src = skip == net::skip_input ? state.e : state.slot_e[skip - net::skip_slot_a];
    const int32_t d = state.e + state.kw - e_src;
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, static_cast<uint32_t>(d < -net::max_skip_round ? -net::max_skip_round : (d > net::max_skip_shift ? net::max_skip_shift : d)));
}

// The bias of a layer, quantized at the exponent of its accumulator: the floats are row 0 of the `nt` tiles from tile `first` of the weight
// buffer `cb_w` (fp32 or bf16; they are there: the unpack RISC-V waits for them before the pass over the weights whose scaler this
// RISC-V has noted), the integers (two's complement)
// go into the first four rows of every face of the `nt` first tiles of `cb_bias` (the two lower faces repeat the two upper ones): all the
// vector unit reads of them (`acc_init_body`). The buffer is pushed whole (`cap` tiles).
template <bool fp32>
inline void quantize_bias(uint32_t cb_w, uint32_t first, uint32_t nt, uint32_t cb_bias, uint32_t cap) {
    invalidate_l1_cache();  // the reader wrote the floats
    const uint32_t w_tile = fp32 ? 4096 : 2048;
    const uint8_t* src = reserved_bytes(cb_w) + first * w_tile;  // (this RISC-V never writes the buffer: its write pointer is the start)
    llk_wait_for_free_tiles<false, false, false>(cb_bias, cap);
    uint32_t* dst = reinterpret_cast<uint32_t*>(reserved_bytes(cb_bias));
    if (state.in_zero) {
        // The layer reads an all-zero tensor: its exponent is the one the host chose for this layer (`zero_input_exponent`: the largest
        // up to the bits of the activations at which the bias fits) and wrote as 2^z into row 1 of the bias tiles (element 16 of the
        // first face: every core has it in its own tiles).
        const uint8_t* zp = src + (fp32 ? 64 : 32);
        const uint32_t zbits = fp32 ? reinterpret_cast<const softmax_word*>(zp)[0] : static_cast<uint32_t>(reinterpret_cast<const wide_half*>(zp)[0]) << 16;
        state.e = static_cast<int32_t>((zbits >> 23) & 0xff) - 127;
    }
    const int32_t k = state.e + state.kw;
    for (uint32_t t = 0; t < nt; t++) {
        for (uint32_t face = 0; face < 2; face++) {
            const uint8_t* row = src + t * w_tile + face * (w_tile / 4);
            uint32_t* out = dst + t * 1024 + face * 256;
            for (uint32_t c = 0; c < 16; c++) {
                const uint32_t bits = fp32 ? reinterpret_cast<const softmax_word*>(row)[c]
                                           : static_cast<uint32_t>(reinterpret_cast<const wide_half*>(row)[c]) << 16;
                const uint32_t v = static_cast<uint32_t>(zkml::network::quantize_float_bits(bits, k));
                // rows 0..3 of the face, and of the face below it (words 512 further)
                out[c] = v;
                out[16 + c] = v;
                out[32 + c] = v;
                out[48 + c] = v;
                out[512 + c] = v;
                out[528 + c] = v;
                out[544 + c] = v;
                out[560 + c] = v;
            }
        }
    }
    softmax_settle(dst + (nt - 1) * 1024 + 768 + 60);
    // The push also tells the unpack RISC-V that the floats have been read: only then does it pop the weight buffer (the kernels wait for
    // this buffer first). It runs ahead of this RISC-V (it is done with a small weight tensor before the packer has packed a tile of it),
    // and popped the buffer, which the reader then filled with the weights of the next layer, while the bias was still being read here
    // (seen on the device).
    llk_push_tiles<false, false>(cb_bias, cap);
}

// ---- the pack RISC-V leads the other two (table activations and softmax) ----
inline void softmax_to_peers(uint32_t word) {
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, word);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, word);
}
inline void softmax_wait_peers() {
    [[maybe_unused]] const uint32_t a = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
    [[maybe_unused]] const uint32_t b = ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);
}

// A table activation, like the softmax, is divided among the three RISC-Vs: a third of the bytes of a block each (`apply_bytes`).
// Before the first block of a requantization pass: the table of the layer to the other two (`apply_peer_begin`), 0 if the layer has none
// (or is a softmax, whose table is not applied here).
inline void apply_begin() {
    softmax_to_peers(state.table != nullptr && !state.softmax ? reinterpret_cast<uint32_t>(state.table) : 0u);
}
// Replaces every byte of the `tiles` tiles just packed to `cb` (not yet pushed) by its table entry, if the layer has a table. The other two
// RISC-Vs get the address of the block (`apply_peer`).
inline void apply(uint32_t cb, uint32_t tiles) {
    const uint8_t* t = state.table;
    if (t == nullptr || state.softmax) {
        return;
    }
    ckernel::tensix_sync();
    invalidate_l1_cache();
    uint8_t* p = reserved_bytes(cb);
    const uint32_t n = tiles * (static_cast<uint32_t>(get_local_cb_interface(cb).fifo_page_size) << cb_addr_shift);
    softmax_to_peers(reinterpret_cast<uint32_t>(p));
    apply_bytes(t, p, 0, softmax_part_begin(n, 1));
    softmax_wait_peers();
}

// ---- the softmax on the pack RISC-V, which leads the other two ----

inline void softmax_local_table() {
    if (softmax_local.of != state.table) {  // a new layer (`select` and `begin` reset `of`)
        softmax_local_copy(state.table);
    }
}
// One core. Before the first band of a softmax layer: the table of the layer to the other two RISC-Vs (`softmax_peer_layer`).
inline void softmax_layer_begin() { softmax_to_peers(reinterpret_cast<uint32_t>(state.table)); }
// The band of `nt` tiles the packer has just written to `cb` (not yet pushed): the other two get its address (`softmax_peer_band`).
inline void softmax(uint32_t cb, uint32_t nt) {
    ckernel::tensix_sync();
    invalidate_l1_cache();
    softmax_local_table();
    uint8_t* band = reserved_bytes(cb);
    softmax_to_peers(reinterpret_cast<uint32_t>(band));
    softmax_band_rows(band, nt, static_cast<uint32_t>(get_local_cb_interface(cb).fifo_page_size) << cb_addr_shift, 0, softmax_part_begin(32, 1));
    softmax_wait_peers();
}

// ---- several cores (the MultiCore program of execute_network) ----

// The exponent of the *global* scaler of a tensor: the fp32 tile the writer pushed to the one-page buffer `cb` (its address is the start of the
// buffer, which is this RISC-V's write pointer: the pack thread never writes it). Called after the pack thread has released the DST
// half the tile was copied to: the release is an instruction that waits for the math on the tile, the pack thread's own wait for the math stops
// no RISC-V, and `tensix_sync` returns only when the release has run. So the tile is there.
inline void note_global_scaler(uint32_t cb) {
    ckernel::tensix_sync();
    invalidate_l1_cache();
    const uint32_t bits = *reinterpret_cast<volatile uint32_t*>(reserved_bytes(cb));
    // (the scaler 2^127 of an all-zero tensor counts as the exponent 0 in the chain: `chain_exponent`)
    const int32_t k = static_cast<int32_t>((bits >> 23) & 0xff) - 127;
    state.last = zkml::network::chain_exponent(k);
    state.last_zero = k >= zkml::network::zero_tensor_exponent;
}

// The pack RISC-V's part of the softmax of a layer on a grid (see `SoftmaxSplit`). It leads: the other two RISC-Vs of the core
// (`softmax_split_peer`) get the table, the slice and `c_smx` once, then a word per step; all three write what a step produces for their rows
// into the scratch words of the sums, from which this RISC-V fills the page for the writer. `C` (the cores of a grid row, `a.C`) is a
// template argument so that a kernel has the code of its own case only.
template <uint32_t C>
inline void softmax_split(const SoftmaxSplit& a) {
    namespace mc = zkml::network::mc;
    ckernel::tensix_sync();
    uint8_t* area = reserved_bytes(a.cb_area);  // never pushed: the start of the buffer
    auto tag_of = [&](uint32_t kind) { return mc::mail_tag(a.nonce, kind, a.layer); };
    // another RISC-V or another core writes these words, which this RISC-V's L1 data cache does not see: invalidate before every read
    auto wait_for = [](const uint8_t* word, uint32_t tag) {
        const volatile uint32_t* w = reinterpret_cast<const volatile uint32_t*>(word);
        do {
            invalidate_l1_cache();
        } while (*w != tag);
    };
    wait_for(area, tag_of(mc::smx_landed));
    // the activation buffers are pushed whole (by the writer, or by this RISC-V for the input of the network): the buffer starts at the
    // write pointer
    const uint32_t tile_bytes = static_cast<uint32_t>(get_local_cb_interface(a.cb_act).fifo_page_size) << cb_addr_shift;
    uint8_t* slice = reserved_bytes(a.cb_act) + a.first * a.mt * tile_bytes;
    const uint32_t stride = a.mt * tile_bytes, rows = 32 * a.mt;
    softmax_local_table();
    softmax_to_peers(reinterpret_cast<uint32_t>(state.table));
    softmax_to_peers(reinterpret_cast<uint32_t>(slice));
    softmax_to_peers(reinterpret_cast<uint32_t>(area));
    // a page for the writer: `fill` writes the values, the tag goes into the last word of the slot of that round
    auto hand_over = [&](uint32_t round, uint32_t kind, auto&& fill) {
        llk_wait_for_free_tiles<false, false, false>(a.cb_out, 1);
        uint8_t* page = reserved_bytes(a.cb_out);
        fill(page);
        volatile uint32_t* tag = reinterpret_cast<volatile uint32_t*>(page + mc::smx_slot_bytes(round, a.mt) - 4);
        *tag = tag_of(kind);
        invalidate_l1_cache();
        [[maybe_unused]] const uint32_t settled = *tag;  // in L1 before the push that lets the writer send the page
        llk_push_tiles<false, false>(a.cb_out, 1);
    };
    if constexpr (C == 1) {
        for (uint32_t m = 0; m < a.mt; m++) {
            softmax_band_rows(slice + m * tile_bytes, a.nt, stride, 0, softmax_part_begin(32, 1));
        }
        softmax_wait_peers();
    } else {
        // a wide slice: the counts of the byte values of every row, kept in `c_smx` between the steps (in the 16 bits of a count: a slice
        // has at most 1024 features)
        const bool wide = !wide_act && a.counts && a.nt >= mc::smx_counts_tiles;  // ("wide" here: a wide slice, done with the counts)
        uint32_t* counts = reinterpret_cast<uint32_t*>(area + mc::smx_counts(a.mt, a.C));
        // (16 bits per row maximum: a value of the 10-bit activations does not fit a byte)
        using max_t = int16_t __attribute__((may_alias));
        max_t* row_max = reinterpret_cast<max_t*>(area + mc::smx_scratch(0, a.mt, a.C));
        uint32_t* row_sum = reinterpret_cast<uint32_t*>(area + mc::smx_scratch(1, a.mt, a.C));
        const uint32_t mine = softmax_part_begin(rows, 1);  // this RISC-V: the rows [0, mine)
        hand_over(0, mc::smx_max, [&](uint8_t* page) {
            softmax_to_peers(0);
            for (uint32_t r = 0; r < mine; r++) {
                const SoftmaxRow row(slice + (r >> 5) * tile_bytes, a.nt, stride, r & 31);
                row_sum[r] = static_cast<uint32_t>(wide ? softmax_count_row(row, counts + r * 128) : row.largest());
            }
            softmax_wait_peers();
            invalidate_l1_cache();
            max_t* maxima = reinterpret_cast<max_t*>(page);
            for (uint32_t r = 0; r < rows; r++) {
                maxima[r] = static_cast<int16_t>(row_sum[r]);
            }
        });
        for (uint32_t p = 0; p < a.C; p++) {
            wait_for(area + mc::smx_slot(0, p, a.mt, a.C) + mc::smx_slot_bytes(0, a.mt) - 4, tag_of(mc::smx_max));
        }
        invalidate_l1_cache();
        for (uint32_t r = 0; r < rows; r++) {
            int32_t m = -1023;
            for (uint32_t p = 0; p < a.C; p++) {
                const int32_t v = reinterpret_cast<const max_t*>(area + mc::smx_slot(0, p, a.mt, a.C))[r];
                m = v > m ? v : m;
            }
            row_max[r] = static_cast<int16_t>(m);
        }
        softmax_settle(reinterpret_cast<const uint8_t*>(row_max) + ((2 * rows - 1) & ~3u));  // the other two read the row maxima
        hand_over(1, mc::smx_sum, [&](uint8_t* page) {
            softmax_to_peers(1);
            for (uint32_t r = 0; r < mine; r++) {
                row_sum[r] = wide ? softmax_sum_of_counts(counts + r * 128, row_max[r])
                                  : SoftmaxRow(slice + (r >> 5) * tile_bytes, a.nt, stride, r & 31).sum(row_max[r]);
            }
            softmax_wait_peers();
            invalidate_l1_cache();
            uint32_t* sums = reinterpret_cast<uint32_t*>(page);
            for (uint32_t r = 0; r < rows; r++) {
                sums[r] = row_sum[r];
            }
        });
        for (uint32_t p = 0; p < a.C; p++) {
            wait_for(area + mc::smx_slot(1, p, a.mt, a.C) + mc::smx_slot_bytes(1, a.mt) - 4, tag_of(mc::smx_sum));
        }
        invalidate_l1_cache();
        for (uint32_t r = 0; r < rows; r++) {
            uint32_t sum = 0;
            for (uint32_t p = 0; p < a.C; p++) {
                sum += reinterpret_cast<const uint32_t*>(area + mc::smx_slot(1, p, a.mt, a.C))[r];
            }
            row_sum[r] = sum;
        }
        softmax_settle(row_sum + rows - 1);  // the other two read the sums
        softmax_to_peers(2);
        for (uint32_t r = 0; r < mine; r++) {
            const SoftmaxRow row(slice + (r >> 5) * tile_bytes, a.nt, stride, r & 31);
            if (wide) {
                softmax_results_of_counts(row, counts + r * 128, row_max[r], row_sum[r]);
            } else {
                row.results(row_max[r], row_sum[r]);
            }
        }
        softmax_wait_peers();
        // the results are in L1 before the writer is told to send them (the other two have settled theirs)
        if (mine != 0) {
            softmax_settle(SoftmaxRow(slice + ((mine - 1) >> 5) * tile_bytes, a.nt, stride, (mine - 1) & 31).run(2 * a.nt - 1) + run_words - 1);
        }
    }
    hand_over(0, mc::smx_landed, [](uint8_t*) {});  // "the slice is final" (the writer does not read the page)
}

#endif  // TRISC_PACK

#if defined(TRISC_UNPACK) || defined(TRISC_MATH)

// ---- the softmax on the unpack (part 1) and on the math (part 2) RISC-V: the rows the pack RISC-V leaves to them ----
//
// These are called at the same place of the kernel as the pack RISC-V's function, which is where this RISC-V has issued everything the
// layer needs from it. The first read blocks until the pack RISC-V has seen the bytes in L1. Another RISC-V (or the packer, or the writer)
// wrote what is read here: the L1 data cache is invalidated first.

// A table activation: once per requantization pass the table of the layer (0: none), then per block of `tiles` tiles its address.
inline const uint8_t* apply_peer_table;  // (no initializer: nothing here may need a constructor; set before it is read)
inline void apply_peer_begin() { apply_peer_table = reinterpret_cast<const uint8_t*>(ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)); }
inline void apply_peer(uint32_t tiles, uint32_t part) {
    if (apply_peer_table == nullptr) {
        return;
    }
    uint8_t* p = reinterpret_cast<uint8_t*>(ckernel::mailbox_read(ckernel::ThreadId::PackThreadId));
    invalidate_l1_cache();
    const uint32_t n = tiles * softmax_tile_bytes;
    apply_bytes(apply_peer_table, p, softmax_part_begin(n, part), softmax_part_begin(n, part + 1));
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, part);
}

// One core, once per softmax layer: the table.
inline void softmax_peer_layer() {
    const uint32_t table = ckernel::mailbox_read(ckernel::ThreadId::PackThreadId);
    invalidate_l1_cache();
    softmax_local_copy(reinterpret_cast<const uint8_t*>(table));
}
// One core, per band of `nt` tiles.
inline void softmax_peer_band(uint32_t nt, uint32_t part) {
    uint8_t* band = reinterpret_cast<uint8_t*>(ckernel::mailbox_read(ckernel::ThreadId::PackThreadId));
    invalidate_l1_cache();
    softmax_band_rows(band, nt, softmax_tile_bytes, softmax_part_begin(32, part), softmax_part_begin(32, part + 1));
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, part);
}
// A grid: the three steps of `softmax_split` for the rows of this RISC-V (only `mt`, `nt`, `C` and `counts` of `a` are used).
template <uint32_t C>
inline void softmax_split_peer(const SoftmaxSplit& a, uint32_t part) {
    namespace mc = zkml::network::mc;
    const uint8_t* table = reinterpret_cast<const uint8_t*>(ckernel::mailbox_read(ckernel::ThreadId::PackThreadId));
    uint8_t* slice = reinterpret_cast<uint8_t*>(ckernel::mailbox_read(ckernel::ThreadId::PackThreadId));
    uint8_t* area = reinterpret_cast<uint8_t*>(ckernel::mailbox_read(ckernel::ThreadId::PackThreadId));
    invalidate_l1_cache();
    softmax_local_copy(table);
    const uint32_t tile_bytes = softmax_tile_bytes, stride = a.mt * tile_bytes, rows = 32 * a.mt;
    if constexpr (C == 1) {
        for (uint32_t m = 0; m < a.mt; m++) {
            softmax_band_rows(slice + m * tile_bytes, a.nt, stride, softmax_part_begin(32, part), softmax_part_begin(32, part + 1));
        }
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, part);
    } else {
    const bool wide = !wide_act && a.counts && a.nt >= mc::smx_counts_tiles;
    uint32_t* counts = reinterpret_cast<uint32_t*>(area + mc::smx_counts(a.mt, a.C));
    using max_t = int16_t __attribute__((may_alias));
    const max_t* row_max = reinterpret_cast<const max_t*>(area + mc::smx_scratch(0, a.mt, a.C));
    uint32_t* row_sum = reinterpret_cast<uint32_t*>(area + mc::smx_scratch(1, a.mt, a.C));
    const uint32_t r0 = softmax_part_begin(rows, part), r1 = softmax_part_begin(rows, part + 1);
    auto step = [&](auto&& work) {
        [[maybe_unused]] const uint32_t go = ckernel::mailbox_read(ckernel::ThreadId::PackThreadId);
        invalidate_l1_cache();
        work();
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, part);
    };
    step([&] {  // the largest value of every row of the slice
        for (uint32_t r = r0; r < r1; r++) {
            const SoftmaxRow row(slice + (r >> 5) * tile_bytes, a.nt, stride, r & 31);
            row_sum[r] = static_cast<uint32_t>(wide ? softmax_count_row(row, counts + r * 128) : row.largest());
        }
        softmax_settle(row_sum + r1 - 1);
    });
    step([&] {  // the sum of every row of the slice against the row's largest value
        for (uint32_t r = r0; r < r1; r++) {
            row_sum[r] = wide ? softmax_sum_of_counts(counts + r * 128, row_max[r])
                              : SoftmaxRow(slice + (r >> 5) * tile_bytes, a.nt, stride, r & 31).sum(row_max[r]);
        }
        softmax_settle(row_sum + r1 - 1);
    });
    step([&] {  // the results
        for (uint32_t r = r0; r < r1; r++) {
            const SoftmaxRow row(slice + (r >> 5) * tile_bytes, a.nt, stride, r & 31);
            if (wide) {
                softmax_results_of_counts(row, counts + r * 128, row_max[r], row_sum[r]);
            } else {
                row.results(row_max[r], row_sum[r]);
            }
        }
        softmax_settle(SoftmaxRow(slice + ((r1 - 1) >> 5) * tile_bytes, a.nt, stride, (r1 - 1) & 31).run(2 * a.nt - 1) + run_words - 1);
    });
    }
}

#endif  // TRISC_UNPACK or TRISC_MATH

}  // namespace zkml::act
