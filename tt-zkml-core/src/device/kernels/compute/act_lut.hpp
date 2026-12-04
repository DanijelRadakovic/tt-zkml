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
inline void softmax_band(uint8_t* base, uint32_t nt, uint32_t tile_bytes) {
    const uint16_t* t = reinterpret_cast<const uint16_t*>(state.table);  // the bank is 16-byte aligned
    const uint32_t chunks = 2 * nt;  // a row is 2 * nt runs of 16 bytes: the left and the right face of every tile
    for (uint32_t row = 0; row < 32; row++) {
        // the 16 bytes of the row in face `half` of tile `tile`
        const uint32_t in_tile = (row >> 4) * 512 + (row & 15) * 16;
        auto run = [&](uint32_t c) { return base + (c >> 1) * tile_bytes + in_tile + (c & 1) * 256; };
        auto value = [](uint8_t b) { return (b & 0x80) ? -static_cast<int32_t>(b & 0x7f) : static_cast<int32_t>(b); };
        int32_t m = -127;
        for (uint32_t c = 0; c < chunks; c++) {
            const uint8_t* p = run(c);
            for (uint32_t k = 0; k < 16; k++) {
                const int32_t v = value(p[k]);
                m = v > m ? v : m;
            }
        }
        uint32_t sum = 0;
        for (uint32_t c = 0; c < chunks; c++) {
            const uint8_t* p = run(c);
            for (uint32_t k = 0; k < 16; k++) {
                sum += t[m - value(p[k])];
            }
        }
        const uint32_t twice = 2 * sum;
        for (uint32_t c = 0; c < chunks; c++) {
            uint8_t* p = run(c);
            for (uint32_t k = 0; k < 16; k++) {
                const uint32_t q = (256u * t[m - value(p[k])] + sum) / twice;
                p[k] = static_cast<uint8_t>(q > 127 ? 127 : q);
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
