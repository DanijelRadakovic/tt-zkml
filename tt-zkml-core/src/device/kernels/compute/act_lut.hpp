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
// exponent from `e_min`, or 1), `fixed`: its output has the exponent 7. Also moves the running exponent to the output of the layer.
inline void select(uint32_t base, uint32_t count, bool fixed, int32_t e_min, uint32_t no_lut, uint32_t lut_bytes) {
    const int32_t e = state.e + state.kw + state.last;
    state.e = e;
    state.table = nullptr;
    if (base == no_lut) {
        return;
    }
    uint32_t idx = 0;
    if (count > 1) {
        const int32_t e_max = e_min + static_cast<int32_t>(count) - 1;
        idx = static_cast<uint32_t>((e < e_min ? e_min : (e > e_max ? e_max : e)) - e_min);
    }
    state.table = state.bank + lut_bytes * (base + idx);
    if (fixed) {
        state.e = 7;
    }
}

// Replaces every byte of the `tiles` tiles just packed to `cb` (not yet pushed) by its table entry, if the layer has a table.
inline void apply(uint32_t cb, uint32_t tiles) {
    const uint8_t* t = state.table;
    if (t == nullptr) {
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
    // read the last word back: the stores above are in L1 before the caller issues the push
    if (n != 0) {
        const volatile uint32_t* last = reinterpret_cast<const volatile uint32_t*>(p + n - 4);
        [[maybe_unused]] const uint32_t settled = *last;
    }
}

#endif  // TRISC_PACK

}  // namespace zkml::act
