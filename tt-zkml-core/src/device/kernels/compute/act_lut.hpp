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
#include "internal/tt-1xx/cache.h"

namespace zkml::act {

#ifdef TRISC_PACK

struct State {
    int32_t last = 0;                // the exponent of the scaler packed last
    int32_t e = 0;                   // the exponent of the activations the next layer reads
    int32_t kw = 0;                  // the exponent of the weights of the current layer
    const uint8_t* bank = nullptr;   // the tables in L1
    const uint8_t* table = nullptr;  // the table of the current layer, or null
    bool softmax = false;            // the current layer is a softmax: `table` is its table of exp (255 entries of 16 bits)
};
inline State state;

// What the softmax keeps in the RISC-V's local memory (see `softmax_band`).
struct SoftmaxLocal {
    uint16_t exp[256];    // the table of exp of the layer
    uint16_t count[256];  // per byte value: how often it occurs in the row; all zero between two rows
    uint8_t out[256];     // per byte value: its result in the current row
    const uint8_t* of;    // the table `exp` is a copy of; reset by `begin` and `select` (no initializer: nothing here may need a constructor)
};
inline SoftmaxLocal softmax_local;

// The address of the first byte the packer writes for the pages reserved (not yet pushed) at the back of `cb`.
inline uint8_t* reserved_bytes(uint32_t cb) {
    return reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(get_local_cb_interface(cb).fifo_wr_ptr) << cb_addr_shift);
}

// The exponent k of the fp32 scaler tile `2^k` just packed to `cb` and not yet pushed.
inline void note_scaler(uint32_t cb) {
    ckernel::tensix_sync();
    invalidate_l1_cache();
    const uint32_t bits = *reinterpret_cast<volatile uint32_t*>(reserved_bytes(cb));
    state.last = static_cast<int32_t>((bits >> 23) & 0xff) - 127;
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
// moves the running exponent to the output of the layer.
inline void select(uint32_t base, uint32_t count, bool fixed, bool softmax, int32_t e_min, uint32_t no_lut, uint32_t lut_bytes) {
    const int32_t e = state.e + state.kw + state.last;
    state.e = e;
    state.table = nullptr;
    state.softmax = softmax;
    softmax_local.of = nullptr;  // the tables of a new program may be at the same address
    if (base == no_lut) {
        return;
    }
    uint32_t idx = 0;
    if (count > 1) {
        const int32_t e_max = e_min + static_cast<int32_t>(count) - 1;
        idx = static_cast<uint32_t>((e < e_min ? e_min : (e > e_max ? e_max : e)) - e_min);
    }
    state.table = state.bank + lut_bytes * (base + (softmax ? 2 * idx : idx));
    if (fixed) {
        state.e = 7;
    }
}

// Replaces every byte of the `tiles` tiles just packed to `cb` (not yet pushed) by its table entry, if the layer has a table.
inline void apply(uint32_t cb, uint32_t tiles) {
    const uint8_t* t = state.table;
    if (t == nullptr || state.softmax) {
        return;
    }
    ckernel::tensix_sync();
    invalidate_l1_cache();
    uint8_t* p = reserved_bytes(cb);
    const uint32_t n = tiles * (static_cast<uint32_t>(get_local_cb_interface(cb).fifo_page_size) << cb_addr_shift);
    for (uint32_t i = 0; i < n; i += 4) {
        const uint8_t a = t[p[i]], b = t[p[i + 1]], c = t[p[i + 2]], d = t[p[i + 3]];
        p[i] = a;
        p[i + 1] = b;
        p[i + 2] = c;
        p[i + 3] = d;
    }
    // the stores above are in L1 before the caller issues the push: a fence (the documented ordering point), and the last word read back
    invalidate_l1_cache();
    if (n != 0) {
        const volatile uint32_t* last = reinterpret_cast<const volatile uint32_t*>(p + n - 4);
        [[maybe_unused]] const uint32_t settled = *last;
    }
}

// The softmax of the 32 rows of the band of `nt` tiles just packed to `cb` (not yet pushed): row r of the band is the bytes r of every tile of the
// band, a tile being four 16x16 faces. Per row: the largest value m, the sum S of E_j = exp_table[m - r_j], and
// out_j = min(127, (256 * E_j + S) / (2 * S)), see common/activation.hpp. The requantized bytes are sign-magnitude; the results are not negative.
//
// `softmax_band` is the work: the band is the `nt` tiles at `base`, `base + stride`, `base + 2 * stride`, ... (bytes), already settled in L1.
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

inline void softmax_local_table() {
    SoftmaxLocal& L = softmax_local;
    if (L.of != state.table) {  // a new layer (`select` and `begin` reset `of`)
        const uint16_t* t = reinterpret_cast<const uint16_t*>(state.table);  // the bank is 16-byte aligned
        for (uint32_t i = 0; i < 255; i++) {
            L.exp[i] = t[i];
        }
        for (uint32_t i = 0; i < 256; i++) {
            L.count[i] = 0;
        }
        L.of = state.table;
    }
}

inline int32_t softmax_value(uint32_t b) { return (b & 0x80) ? -static_cast<int32_t>(b & 0x7f) : static_cast<int32_t>(b); }

// One row of a band, the three passes one at a time (the split softmax of a grid needs them apart: softmax_split). `chunks` runs of 16 bytes;
// run c of row `row` is at `base + (c >> 1) * tile_bytes` in its tile.
struct SoftmaxRow {
    uint8_t* base;
    uint32_t tile_bytes, chunks, in_tile;
    SoftmaxRow(uint8_t* b, uint32_t nt, uint32_t stride, uint32_t row) :
        base(b), tile_bytes(stride), chunks(2 * nt), in_tile((row >> 4) * 512 + (row & 15) * 16) {}
    softmax_word* run(uint32_t c) const { return reinterpret_cast<softmax_word*>(base + (c >> 1) * tile_bytes + in_tile + (c & 1) * 256); }
    int32_t largest() const {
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
    uint32_t sum(int32_t m) const {
        uint32_t s = 0;
        for (uint32_t c = 0; c < chunks; c++) {
            const softmax_word* p = run(c);
            const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
            for (uint32_t i = 0; i < 4; i++) {
                for (uint32_t k = 0; k < 32; k += 8) {
                    s += softmax_local.exp[m - softmax_value((w[i] >> k) & 0xff)];
                }
            }
        }
        return s;
    }
    void results(int32_t m, uint32_t sum) const {
        // (a sum of 0 cannot come from the generated tables, where exp[0] = 4096; a foreign bank must not hang the core in `softmax_div`)
        const uint32_t twice = sum == 0 ? 1 : 2 * sum, inv = 0xffffffffu / twice;
        for (uint32_t c = 0; c < chunks; c++) {
            softmax_word* p = run(c);
            const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
            uint32_t o[4];
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t ow = 0;
                for (uint32_t k = 0; k < 32; k += 8) {
                    const uint32_t q = softmax_div(256u * softmax_local.exp[m - softmax_value((w[i] >> k) & 0xff)] + sum, twice, inv);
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

inline void softmax_band(uint8_t* base, uint32_t nt, uint32_t tile_bytes) {
    softmax_local_table();
    SoftmaxLocal& L = softmax_local;
    const uint32_t chunks = 2 * nt;  // a row is 2 * nt runs of 16 bytes: the left and the right face of every tile
    auto value = softmax_value;
    for (uint32_t row = 0; row < 32; row++) {
        const SoftmaxRow r(base, nt, tile_bytes, row);
        auto run = [&](uint32_t c) { return r.run(c); };
        if (nt >= 4) {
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
                    sum += n * L.exp[m - value(b)];
                }
            }
            const uint32_t twice = sum == 0 ? 1 : 2 * sum, inv = 0xffffffffu / twice;
            for (uint32_t b = 0; b < 256; b++) {
                if (L.count[b] != 0) {
                    const uint32_t q = softmax_div(256u * L.exp[m - value(b)] + sum, twice, inv);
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
    // the stores above are in L1 before the caller issues the push: a fence (the documented ordering point), and the last word read back
    invalidate_l1_cache();
    const volatile uint32_t* last = reinterpret_cast<const volatile uint32_t*>(base + (nt - 1) * tile_bytes + 1024 - 4);
    [[maybe_unused]] const uint32_t settled = *last;
}
inline void softmax(uint32_t cb, uint32_t nt) {
    ckernel::tensix_sync();
    invalidate_l1_cache();
    softmax_band(reserved_bytes(cb), nt, static_cast<uint32_t>(get_local_cb_interface(cb).fifo_page_size) << cb_addr_shift);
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
    state.last = static_cast<int32_t>((bits >> 23) & 0xff) - 127;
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
inline int32_t softmax_count_row(const SoftmaxRow& r, uint32_t* keep) {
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
inline uint32_t softmax_sum_of_counts(const uint32_t* keep, int32_t m) {
    uint32_t sum = 0;
    for (uint32_t b = 0; b < 256; b += 2) {
        const uint32_t w = keep[b >> 1];
        if (w != 0) {
            sum += (w & 0xffff) * softmax_local.exp[m - softmax_value(b)] + (w >> 16) * softmax_local.exp[m - softmax_value(b + 1)];
        }
    }
    return sum;
}
// Step 3: the result of every value that occurs in the row's slice, and the bytes replaced.
inline void softmax_results_of_counts(const SoftmaxRow& r, const uint32_t* keep, int32_t m, uint32_t sum) {
    SoftmaxLocal& L = softmax_local;
    const uint32_t twice = sum == 0 ? 1 : 2 * sum, inv = 0xffffffffu / twice;
    for (uint32_t b = 0; b < 256; b += 2) {
        const uint32_t w = keep[b >> 1];
        if (w != 0) {
            for (uint32_t j = 0; j < 2; j++) {
                if (((w >> (16 * j)) & 0xffff) != 0) {
                    const uint32_t q = softmax_div(256u * L.exp[m - softmax_value(b + j)] + sum, twice, inv);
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
    if (a.C == 1) {
        for (uint32_t m = 0; m < a.mt; m++) {
            softmax_band(slice + m * tile_bytes, a.nt, stride);
        }
    } else {
        // a wide slice: the counts of the byte values of every row, kept in `c_smx` between the steps (in the 16 bits of a count: a slice
        // has at most 1024 features)
        const bool wide = a.counts && a.nt >= mc::smx_counts_tiles;
        uint32_t* counts = reinterpret_cast<uint32_t*>(area + mc::smx_counts(a.mt, a.C));
        int8_t* row_max = reinterpret_cast<int8_t*>(area + mc::smx_scratch(0, a.mt, a.C));
        uint32_t* row_sum = reinterpret_cast<uint32_t*>(area + mc::smx_scratch(1, a.mt, a.C));
        hand_over(0, mc::smx_max, [&](uint8_t* page) {
            for (uint32_t r = 0; r < rows; r++) {
                const SoftmaxRow row(slice + (r >> 5) * tile_bytes, a.nt, stride, r & 31);
                page[r] = static_cast<uint8_t>(wide ? softmax_count_row(row, counts + r * 128) : row.largest());
            }
        });
        for (uint32_t p = 0; p < a.C; p++) {
            wait_for(area + mc::smx_slot(0, p, a.mt, a.C) + mc::smx_slot_bytes(0, a.mt) - 4, tag_of(mc::smx_max));
        }
        invalidate_l1_cache();
        for (uint32_t r = 0; r < rows; r++) {
            int32_t m = -127;
            for (uint32_t p = 0; p < a.C; p++) {
                const int32_t v = reinterpret_cast<const int8_t*>(area + mc::smx_slot(0, p, a.mt, a.C))[r];
                m = v > m ? v : m;
            }
            row_max[r] = static_cast<int8_t>(m);
        }
        hand_over(1, mc::smx_sum, [&](uint8_t* page) {
            uint32_t* sums = reinterpret_cast<uint32_t*>(page);
            for (uint32_t r = 0; r < rows; r++) {
                sums[r] = wide ? softmax_sum_of_counts(counts + r * 128, row_max[r])
                               : SoftmaxRow(slice + (r >> 5) * tile_bytes, a.nt, stride, r & 31).sum(row_max[r]);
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
        for (uint32_t r = 0; r < rows; r++) {
            const SoftmaxRow row(slice + (r >> 5) * tile_bytes, a.nt, stride, r & 31);
            if (wide) {
                softmax_results_of_counts(row, counts + r * 128, row_max[r], row_sum[r]);
            } else {
                row.results(row_max[r], row_sum[r]);
            }
        }
        // the results are in L1 before the writer is told to send them
        invalidate_l1_cache();
        const volatile uint32_t* last = reinterpret_cast<const volatile uint32_t*>(slice + (a.nt * a.mt - 1) * tile_bytes + 1024 - 4);
        [[maybe_unused]] const uint32_t settled = *last;
    }
    hand_over(0, mc::smx_landed, [](uint8_t*) {});  // "the slice is final" (the writer does not read the page)
}

#endif  // TRISC_PACK

}  // namespace zkml::act
