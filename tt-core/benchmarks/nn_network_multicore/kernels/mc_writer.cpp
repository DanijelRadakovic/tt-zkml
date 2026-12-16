// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "mc_layout.hpp"

// clang-format off
/**
 * @brief Writer of the multi-core network benchmark. Besides writing the accumulators and the output to DRAM it is the only kernel of
 *        the core that talks to the other cores, so it does everything a split needs:
 *
 * - **Agreement.** Compute pushes the *local* scaler of a tensor (computed from the core's slice). The writer sends it to the cores of
 *   its group, waits for theirs, takes the minimum (the scaler 2^k falls as the absmax grows, so the minimum is the scaler of the whole
 *   tensor) and hands it to compute as a tile in `c_gscale`. The weights are agreed among the cores of the grid row (the cores of a grid
 *   column hold the same columns), the requantization among the row and then among the column, x among the column.
 * - **Exchange.** With a column split the requantized bytes of the core's slice arrive in the ring `c_out`. The writer writes them into
 *   the next activation buffer of every core of the grid row (its own included; the buffers are at the same L1 address on every core),
 *   tells them when it is done, and pushes its own activation buffer to compute when every core of the row has said so.
 *
 * The cores of a grid row form a rectangle on the chip, so with `MULTICAST` everything sent to them is one multicast write; without it,
 * one write per core. The tiles of the activations
 * and of the accumulator are in column-major order (tile column outer, tile row inner), so the slice of a core is one contiguous block of
 * the activation buffer.
 *
 * Per layer, in order: agree on the scaler of the weights, wait for the slices of the previous layer's output and push the activation
 * buffer, agree on the scaler of the requantization, send the slice (or, last layer, write the output to DRAM), write the accumulator to
 * DRAM, tell the row that the slice has arrived. The wait for the others' slices comes after the next layer's weight agreement because
 * compute quantizes the next layer's weights before it needs the activations: the exchange overlaps that.
 *
 * The first core of the grid also writes the scalers (word 0 of tile i of the scalers tensor) and, into the tile after them, its run
 * time in cycles (two words).
 *
 * **Compile-time args**: `[0]` layers, `[1]` CAP_ACC, `[2]` CAP_ACT, `[3]` R, `[4]` C, `[5]` mt, `[6]` how the row is reached (0 one NoC, 1 multicast, 2 both NoCs), then `TensorAccessorArgs` of out, of the
 * scalers and of the accumulators.
 * **Runtime args**: `[0]` out address, `[1]` scalers address, `[2]` acc address, `[3]` grid row, `[4]` grid column, `[5]` column tiles of
 * the packed accumulators, `[6..9]` the NoC rectangle of the cores of the grid row `(x start, y start, x end, y end)`, then per layer
 * `(Nt, first column tile of its accumulator)`, then the NoC `(x, y)` of the R cores of the grid column, then of the C cores of the grid row.
 */
// clang-format on

namespace mc = zkml::mc;

constexpr uint32_t LAYERS = get_compile_time_arg_val(0);
constexpr uint32_t CAP_ACC = get_compile_time_arg_val(1);
constexpr uint32_t CAP_ACT = get_compile_time_arg_val(2);
constexpr uint32_t R = get_compile_time_arg_val(3);
constexpr uint32_t C = get_compile_time_arg_val(4);
constexpr uint32_t mt = get_compile_time_arg_val(5);
constexpr uint32_t ARGS = 10;
constexpr bool MULTICAST = get_compile_time_arg_val(6) == 1;
constexpr bool BOTH_NOCS = get_compile_time_arg_val(6) == 2;
constexpr uint32_t COL_PEERS = ARGS + 2 * LAYERS;
constexpr uint32_t ROW_PEERS = COL_PEERS + 2 * R;
constexpr uint32_t u8_tile = 1024, i32_tile = 4096;

static volatile tt_l1_ptr uint32_t* mail;
static uint32_t mail_addr;

// The cores of the grid row, as a multicast destination at L1 address `addr`.
inline uint64_t row_addr(uint32_t addr) {
    // NoC 1 runs the other way: the rectangle is given from its far corner
    return noc_index == 0 ? get_noc_multicast_addr(
                                get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7), get_arg_val<uint32_t>(8), get_arg_val<uint32_t>(9), addr)
                          : get_noc_multicast_addr(
                                get_arg_val<uint32_t>(8), get_arg_val<uint32_t>(9), get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7), addr);
}

// The NoC for a write to core (x, y): NoC 0 runs towards larger coordinates and NoC 1 towards smaller ones, so each write takes the
// direction of its target and the traffic of a group is shared between the two (`BOTH_NOCS`; otherwise everything on the kernel's NoC).
inline uint8_t noc_to(uint32_t x, uint32_t y) {
    if constexpr (!BOTH_NOCS) {
        return noc_index;
    }
    const uint32_t mx = my_x[noc_index], my = my_y[noc_index];
    return x != mx ? (x > mx ? 0 : 1) : (y > my ? 0 : 1);
}
inline void flush_writes() {
    if constexpr (BOTH_NOCS) {
        noc_async_writes_flushed(0);
        noc_async_writes_flushed(1);
    } else {
        noc_async_writes_flushed();
    }
}
inline void wait_writes() {
    if constexpr (BOTH_NOCS) {
        noc_async_write_barrier(0);
        noc_async_write_barrier(1);
    } else {
        noc_async_write_barrier();
    }
}

// Sends {value, tag} to slot [kind][round & 1][me] of every other core of the group: the grid row (one multicast) or the grid column
// (`n` cores, their NoC coordinates from runtime argument `peers`).
inline void mail_send(uint32_t kind, uint32_t round, bool to_row, uint32_t n, uint32_t me, uint32_t value) {
    mail[mc::mail_tx_word] = value;
    mail[mc::mail_tx_word + 1] = mc::mail_tag | (kind << 12) | (round + 1);
    const uint32_t src = mail_addr + 4 * mc::mail_tx_word;
    const uint32_t slot = mail_addr + 4 * mc::mail_slot(kind, round & 1, me);
    if (to_row && MULTICAST) {
        noc_async_write_multicast(src, row_addr(slot), 8, n - 1);
    } else {
        const uint32_t peers = to_row ? ROW_PEERS : COL_PEERS;
        for (uint32_t p = 0; p < n; p++) {
            if (p != me) {
                const uint32_t x = get_arg_val<uint32_t>(peers + 2 * p), y = get_arg_val<uint32_t>(peers + 2 * p + 1);
                const uint8_t noc = noc_to(x, y);
                noc_async_write(src, get_noc_addr(x, y, slot, noc), 8, noc);
            }
        }
    }
    flush_writes();
}

// Waits for the message of this round from every other core of the group; returns the minimum of their values and `value`.
inline uint32_t mail_min(uint32_t kind, uint32_t round, uint32_t n, uint32_t me, uint32_t value) {
    const uint32_t tag = mc::mail_tag | (kind << 12) | (round + 1);
    for (uint32_t p = 0; p < n; p++) {
        if (p != me) {
            volatile tt_l1_ptr uint32_t* slot = mail + mc::mail_slot(kind, round & 1, p);
            while (slot[1] != tag) {
            }
            const uint32_t v = slot[0];
            value = v < value ? v : value;
        }
    }
    return value;
}

inline uint32_t agree(uint32_t kind, uint32_t round, bool to_row, uint32_t n, uint32_t me, uint32_t value) {
    mail_send(kind, round, to_row, n, me, value);
    return mail_min(kind, round, n, me, value);
}

// The local scaler compute pushed to `cb` (the scaler is in every element of the tile: word 0).
inline uint32_t take_local_scaler(uint32_t cb) {
    cb_wait_front(cb, 1);
    const uint32_t v = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb));
    cb_pop_front(cb, 1);
    return v;
}

// The global scaler to compute: it loads LReg7 from the first four rows of the tile.
inline void give_global_scaler(uint32_t v) {
    cb_reserve_back(mc::c_gscale, 1);
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(mc::c_gscale));
    for (uint32_t i = 0; i < 64; i++) {
        t[i] = v;
    }
    cb_push_back(mc::c_gscale, 1);
}

void kernel_main() {
    const uint64_t t_start = get_timestamp();
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t sc_addr = get_arg_val<uint32_t>(1);
    const uint32_t acc_addr = get_arg_val<uint32_t>(2);
    const uint32_t row = get_arg_val<uint32_t>(3);
    const uint32_t col = get_arg_val<uint32_t>(4);
    const uint32_t total_nt = get_arg_val<uint32_t>(5);
    const bool first_core = row == 0 && col == 0;

    constexpr auto out_args = TensorAccessorArgs<7>();
    constexpr auto sc_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto acc_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, out_addr, u8_tile);
    const auto scalers = TensorAccessor(sc_args, sc_addr, i32_tile);
    const auto acc = TensorAccessor(acc_args, acc_addr, i32_tile);

    mail_addr = get_write_ptr(mc::c_mail);
    mail = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mail_addr);
    // the activation buffers are pushed and popped whole, so their write pointers are always at the start of the buffer
    const uint32_t act_addr[2] = {get_write_ptr(mc::c_act_a), get_write_ptr(mc::c_act_b)};

    uint32_t stored = 0;
    auto store = [&](uint32_t v) {  // the next scaler to DRAM (first core only)
        if (first_core) {
            const uint32_t w = mc::mail_store_word + stored * mc::mail_slot_words;
            mail[w] = v;
            noc_async_write(mail_addr + 4 * w, scalers.get_noc_addr(stored), 4);
            stored++;
        }
    };

    // the scaler of x: the cores of a grid row hold the same rows
    {
        uint32_t v = take_local_scaler(mc::c_scale_x);
        if (R > 1) {
            v = agree(mc::mail_q_col, 0, false, R, row, v);
            give_global_scaler(v);
        }
        store(v);
    }

    uint32_t sw[LAYERS], so[LAYERS];
    for (uint32_t l = 0; l < LAYERS; l++) {
        const uint32_t Nt = get_arg_val<uint32_t>(ARGS + 2 * l);
        const uint32_t nt_off = get_arg_val<uint32_t>(ARGS + 2 * l + 1);
        const uint32_t nt = Nt / C, c0 = col * nt, tiles = mt * nt;
        const bool last = l + 1 == LAYERS;

        // 1. the scaler of the weights
        {
            uint32_t v;
            {
                DeviceZoneScopedN("W_LOCAL");  // waiting for compute's pass over the weights
                v = take_local_scaler(mc::c_scale_w);
            }
            if (C > 1) {
                DeviceZoneScopedN("W_AGREE");
                v = agree(mc::mail_w_row, l, true, C, col, v);
                give_global_scaler(v);
            }
            sw[l] = v;
        }
        // the output of the previous layer: every core of the grid row has written its slice into this core's activation buffer
        if (l > 0 && C > 1) {
            DeviceZoneScopedN("ACT_WAIT");
            (void)mail_min(mc::mail_done, l - 1, C, col, 1);
            const uint32_t cb_in = (l & 1) ? mc::c_act_b : mc::c_act_a;
            cb_reserve_back(cb_in, CAP_ACT);
            cb_push_back(cb_in, CAP_ACT);
        }
        // 2. the scaler of the requantization
        {
            uint32_t v;
            {
                DeviceZoneScopedN("Q_LOCAL");  // waiting for compute's quantization of the weights and matmul
                v = take_local_scaler(mc::c_scale_out);
            }
            DeviceZoneScopedN("Q_AGREE");
            if (C > 1) {
                v = agree(mc::mail_q_row, l, true, C, col, v);
            }
            if (R > 1) {
                v = agree(mc::mail_q_col, l + 1, false, R, row, v);
            }
            if (R * C > 1) {
                give_global_scaler(v);
            }
            so[l] = v;
        }
        // 3. the requantized bytes of the slice, as the sweep produces them (tile s of the slice is column tile s / mt, tile row s % mt):
        //    to DRAM (last layer), or into the next activation buffer of every core of the grid row, where the slice is the contiguous
        //    block of tiles [c0 * mt, (c0 + nt) * mt)
        if (last || C > 1) {
            DeviceZoneScopedN("SLICE");
            const uint32_t next = act_addr[(l + 1) & 1] + c0 * mt * u8_tile;  // layer l reads act[l & 1] and writes the other
            uint32_t i = 0, j = 0, pos = 0;
            for (uint32_t done = 0; done < tiles;) {
                uint32_t n = tiles - done < mc::dst_tiles ? tiles - done : mc::dst_tiles;
                n = n < mc::out_ring_pages - pos ? n : mc::out_ring_pages - pos;
                cb_wait_front(mc::c_out, n);
                const uint32_t src = get_read_ptr(mc::c_out);
                if (last) {
                    for (uint32_t t = 0; t < n; t++) {
                        noc_async_write(src + t * u8_tile, out.get_noc_addr((row * mt + i) * Nt + c0 + j), u8_tile);
                        if (++i == mt) {
                            i = 0;
                            j++;
                        }
                    }
                } else if (MULTICAST) {
                    noc_async_write_multicast_loopback_src(src, row_addr(next + done * u8_tile), n * u8_tile, C);
                } else {
                    for (uint32_t p = 0; p < C; p++) {
                        const uint32_t x = get_arg_val<uint32_t>(ROW_PEERS + 2 * p), y = get_arg_val<uint32_t>(ROW_PEERS + 2 * p + 1);
                        const uint8_t noc = noc_to(x, y);
                        noc_async_write(src, get_noc_addr(x, y, next + done * u8_tile, noc), n * u8_tile, noc);
                    }
                }
                flush_writes();
                cb_pop_front(mc::c_out, n);
                done += n;
                pos += n;
                if (pos == mc::out_ring_pages) {
                    pos = 0;
                }
            }
        }
        // 4. the accumulator: tile j * mt + i of the slice is page (row * mt + i) * total_nt + nt_off + c0 + j of the packed tensor
        DeviceZoneScopedN("ACC");
        cb_wait_front(mc::c_done, 1);
        cb_pop_front(mc::c_done, 1);
        cb_wait_front(mc::c_acc, CAP_ACC);
        const uint32_t src = get_read_ptr(mc::c_acc);
        for (uint32_t j = 0; j < nt; j++) {
            for (uint32_t i = 0; i < mt; i++) {
                noc_async_write(
                    src + (j * mt + i) * i32_tile, acc.get_noc_addr((row * mt + i) * total_nt + nt_off + c0 + j), i32_tile);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(mc::c_acc, CAP_ACC);
        if (!last && C > 1) {
            DeviceZoneScopedN("DONE");
            wait_writes();  // the bytes of the slice are in the other cores' buffers
            mail_send(mc::mail_done, l, true, C, col, 1);
        }
    }
    noc_async_write_barrier();
    const uint64_t t_end = get_timestamp();

    for (uint32_t l = 0; l < LAYERS; l++) {
        store(sw[l]);
    }
    for (uint32_t l = 0; l < LAYERS; l++) {
        store(so[l]);
    }
    if (first_core) {
        const uint64_t dt = t_end - t_start;
        const uint32_t w = mc::mail_store_word + stored * mc::mail_slot_words;
        mail[w] = static_cast<uint32_t>(dt);
        mail[w + 1] = static_cast<uint32_t>(dt >> 32);
        noc_async_write(mail_addr + 4 * w, scalers.get_noc_addr(stored), 8);
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < mc::mail_words; i += mc::mail_slot_words) {
        mail[i + 1] = 0;  // the tags
    }
}
