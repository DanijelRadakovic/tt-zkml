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

inline void softmax_band(uint8_t* base, uint32_t nt, uint32_t tile_bytes) {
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
    const uint32_t chunks = 2 * nt;  // a row is 2 * nt runs of 16 bytes: the left and the right face of every tile
    auto value = [](uint32_t b) { return (b & 0x80) ? -static_cast<int32_t>(b & 0x7f) : static_cast<int32_t>(b); };
    for (uint32_t row = 0; row < 32; row++) {
        // the 16 bytes of the row in face `c & 1` of tile `c >> 1`
        const uint32_t in_tile = (row >> 4) * 512 + (row & 15) * 16;
        auto run = [&](uint32_t c) { return reinterpret_cast<softmax_word*>(base + (c >> 1) * tile_bytes + in_tile + (c & 1) * 256); };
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
            const uint32_t twice = 2 * sum, inv = 0xffffffffu / twice;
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
            int32_t m = -127;
            for (uint32_t c = 0; c < chunks; c++) {
                const softmax_word* p = run(c);
                const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
                for (uint32_t i = 0; i < 4; i++) {
                    for (uint32_t k = 0; k < 32; k += 8) {
                        const int32_t v = value((w[i] >> k) & 0xff);
                        m = v > m ? v : m;
                    }
                }
            }
            uint32_t sum = 0;
            for (uint32_t c = 0; c < chunks; c++) {
                const softmax_word* p = run(c);
                const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
                for (uint32_t i = 0; i < 4; i++) {
                    for (uint32_t k = 0; k < 32; k += 8) {
                        sum += L.exp[m - value((w[i] >> k) & 0xff)];
                    }
                }
            }
            const uint32_t twice = 2 * sum, inv = 0xffffffffu / twice;
            for (uint32_t c = 0; c < chunks; c++) {
                softmax_word* p = run(c);
                const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
                uint32_t o[4];
                for (uint32_t i = 0; i < 4; i++) {
                    uint32_t ow = 0;
                    for (uint32_t k = 0; k < 32; k += 8) {
                        const uint32_t q = softmax_div(256u * L.exp[m - value((w[i] >> k) & 0xff)] + sum, twice, inv);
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

// The softmax of an activation buffer another RISC-V fills (the writer, with the slices of all cores of the grid row): waits until the buffer
// has been pushed `fills` times in all (`pages` each, always the whole buffer, so it starts at this RISC-V's write pointer), then works on
// the `mt` bands of `nt` tiles. The tiles are in column-major order: tile row m of column tile k is tile k * mt + m.
inline void softmax_resident(uint32_t cb, uint32_t fills, uint32_t pages, uint32_t mt, uint32_t nt) {
    volatile tt_l1_ptr uint32_t* received = get_cb_tiles_received_ptr(cb);
    const uint16_t want = static_cast<uint16_t>(fills * pages);
    // this RISC-V has pushed the buffer itself in an earlier layer, so the counter may sit in its L1 data cache, which does not see the
    // writer's push: invalidate before every read
    do {
        invalidate_l1_cache();
    } while (static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(received))) != want);
    ckernel::tensix_sync();
    invalidate_l1_cache();
    uint8_t* base = reserved_bytes(cb);
    const uint32_t tile_bytes = static_cast<uint32_t>(get_local_cb_interface(cb).fifo_page_size) << cb_addr_shift;
    for (uint32_t m = 0; m < mt; m++) {
        softmax_band(base + m * tile_bytes, nt, mt * tile_bytes);
    }
}

#endif  // TRISC_PACK

}  // namespace zkml::act
