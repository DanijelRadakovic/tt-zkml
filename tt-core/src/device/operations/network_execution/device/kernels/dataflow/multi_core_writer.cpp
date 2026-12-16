// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "device/operations/network_execution/device/multi_core_layout.hpp"
#include "internal/tt-1xx/cache.h"

// clang-format off
/**
 * @brief Writer of one core of the MultiCore program of execute_network. Besides writing the results to DRAM it is the RISC-V that talks to
 *        the other cores, so it does everything a split needs:
 *
 * - **Agreement.** Compute pushes the *local* scaler of a tensor (computed from the core's slice). The writer sends it to the cores of
 *   its group, waits for theirs, takes the minimum (the scaler 2^k falls as the absmax grows, so the minimum is the scaler of the whole
 *   tensor) and hands it to compute as a tile in `c_gscale`. The weights are agreed among the cores of the grid row (the cores of a grid
 *   column hold the same columns), the requantization among the row and then among the column, x among the column.
 * - **Exchange.** The requantized bytes of the core's slice arrive in the ring `c_out`. The writer writes them into the next activation
 *   buffer of every core of the grid row (its own included; the buffers are at the same L1 address on every core), tells the row when it
 *   is done, and pushes its own activation buffer to compute when every core of the row has said so. The tiles of the activations and of
 *   the accumulator are in column-major order, so the slice of a core is one contiguous block of the activation buffer.
 * - **Softmax.** In a network with a softmax layer every layer is exchanged, also without a column split (then only with the core
 *   itself). The slice of a softmax layer goes into the core's OWN next activation buffer first, where the pack RISC-V of compute computes
 *   the softmax of the slice (multi_core_layout.hpp, "The softmax"): the writer stores the tag "landed", forwards the two pages compute
 *   pushes to `c_smx_out` (the largest values, then the sums, of the rows of the slice) into the slots of every core of the grid row, and
 *   on the third page sends the finished slice to the other cores of the row, or, for the last layer, to DRAM.
 *
 * Per layer, in order: agree on the scaler of the weights, wait for the slices of the previous layer's output and push the activation
 * buffer, agree on the scaler of the requantization, send the slice (or, last layer, write the output to DRAM), write the accumulator to
 * DRAM, (softmax layer: the rounds of the softmax and the finished slice,) tell the row that the slice has arrived. The wait for the others' slices comes after the next layer's weight agreement because
 * compute quantizes the next layer's weights before it needs the activations: the exchange overlaps that.
 *
 * The first core of the grid also writes the scalers: the first element of tile i of the scalers tensor.
 *
 * **Compile-time args**: `[0]` layers, `[1]` CAP_ACC, `[2]` CAP_ACT, `[3]` R, `[4]` C, `[5]` mt, `[6]` bit 0: a layer is a softmax, bit 1: 10-bit activations (16-bit tiles), then `TensorAccessorArgs` of out, of the
 * scalers and of the accumulators.
 * **Runtime args**: `[0]` out address, `[1]` scalers address, `[2]` acc address, `[3]` grid row, `[4]` grid column, `[5]` column tiles of
 * the packed accumulators, `[6]` the nonce of the launch (multi_core_layout.hpp), then per layer one word (`Nt`, bit 31: the layer is a softmax; one word because the arguments of a deep network are what limits its depth: the first column tile of a layer's accumulator is the sum of the `Nt` before it), then the NoC `(x, y)` of the R cores of
 * the grid column, then of the C cores of the grid row.
 */
// clang-format on

namespace mc = zkml::network::mc;

constexpr uint32_t LAYERS = get_compile_time_arg_val(0);
constexpr uint32_t CAP_ACC = get_compile_time_arg_val(1);
constexpr uint32_t CAP_ACT = get_compile_time_arg_val(2);
constexpr uint32_t R = get_compile_time_arg_val(3);
constexpr uint32_t C = get_compile_time_arg_val(4);
constexpr uint32_t mt = get_compile_time_arg_val(5);
constexpr bool HAS_SOFTMAX = (get_compile_time_arg_val(6) & 1) != 0;
constexpr bool WIDE = (get_compile_time_arg_val(6) & 2) != 0;  // the activations are 10-bit values in 16-bit tiles
constexpr bool VIA_WRITER = C > 1 || HAS_SOFTMAX;  // the output of every layer goes through this kernel
constexpr uint32_t ARGS = 7;
constexpr uint32_t ARGS_PER_LAYER = 1;
constexpr uint32_t COL_PEERS = ARGS + ARGS_PER_LAYER * LAYERS;
constexpr uint32_t ROW_PEERS = COL_PEERS + 2 * R;
constexpr uint32_t u8_tile = WIDE ? 2048 : 1024, i32_tile = 4096;  // (`u8_tile`: a tile of activations)

static volatile tt_l1_ptr uint32_t* mail;
static uint32_t mail_addr;
static uint32_t nonce;  // of this launch: part of every tag

// Sends {value, tag} to slot [kind][round & 1][me] of every other core of the group: the grid row or the grid column (`n` cores).
inline void mail_send(uint32_t kind, uint32_t round, bool to_row, uint32_t n, uint32_t me, uint32_t value) {
    const uint32_t tx = mc::mail_tx_word(kind, round & 1);
    mail[tx] = value;
    mail[tx + 1] = mc::mail_tag(nonce, kind, round);
    // The NoC reads the message out of L1: read the stores back first, so that they have reached L1 (a store may still wait at the L1 port
    // when the request to the NoC is issued).
    [[maybe_unused]] const uint32_t settled = mail[tx] + mail[tx + 1];
    const uint32_t src = mail_addr + 4 * tx;
    const uint32_t slot = mail_addr + 4 * mc::mail_slot(kind, round & 1, me);
    const uint32_t peers = to_row ? ROW_PEERS : COL_PEERS;
    for (uint32_t p = 0; p < n; p++) {
        if (p != me) {
            noc_async_write(src, get_noc_addr(get_arg_val<uint32_t>(peers + 2 * p), get_arg_val<uint32_t>(peers + 2 * p + 1), slot), 8);
        }
    }
    // "Flushed" (the requests were sent), not the barrier (the destinations acknowledged), is enough here, unlike for the pages of step 3:
    // these transmit words are written again only for round + 2 of the same kind, and this core cannot get there before every core of
    // the group has sent its message of round + 1, which a core does only after it has read this message (the argument of the two
    // banks, multi_core_layout.hpp). So the message has arrived everywhere before its source changes, whatever "flushed" means. The
    // barrier here was measured: 2.5 to 4.5 % of the run time.
    noc_async_writes_flushed();
}

// Waits for the message of this round from every other core of the group; returns the minimum of their values and `value`.
inline uint32_t mail_min(uint32_t kind, uint32_t round, uint32_t n, uint32_t me, uint32_t value) {
    const uint32_t tag = mc::mail_tag(nonce, kind, round);
    for (uint32_t p = 0; p < n; p++) {
        if (p != me) {
            volatile tt_l1_ptr uint32_t* slot = mail + mc::mail_slot(kind, round & 1, p);
            // another core writes the slot over the NoC, which this RISC-V's L1 data cache does not see: invalidate it before every read
            do {
                invalidate_l1_cache();
            } while (slot[1] != tag);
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
    invalidate_l1_cache();  // the packer wrote the tile, and the same address was read two layers ago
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
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t sc_addr = get_arg_val<uint32_t>(1);
    const uint32_t acc_addr = get_arg_val<uint32_t>(2);
    const uint32_t row = get_arg_val<uint32_t>(3);
    const uint32_t col = get_arg_val<uint32_t>(4);
    const uint32_t total_nt = get_arg_val<uint32_t>(5);
    const bool first_core = row == 0 && col == 0;
    nonce = get_arg_val<uint32_t>(6);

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

    // tile `page` of the scalers tensor (first core only): scaler_x, then scaler_w of every layer, then scaler_out of every layer
    auto store = [&](uint32_t page, uint32_t v) {
        if (first_core) {
            const uint32_t w = mc::mail_store_word + page * mc::mail_slot_words;
            mail[w] = v;
            [[maybe_unused]] const uint32_t settled = mail[w];  // in L1 before the NoC reads it
            noc_async_write(mail_addr + 4 * w, scalers.get_noc_addr(page), 4);
        }
    };

    // the scaler of x: the cores of a grid row hold the same rows
    {
        uint32_t v = take_local_scaler(mc::c_scale_x);
        if (R > 1) {
            v = agree(mc::mail_q_col, 0, false, R, row, v);
            give_global_scaler(v);
        }
        store(0, v);
    }

    bool exchanged = false;  // the output of the previous layer went through the exchange: this core pushes the activation buffer
    uint32_t ring_pos = 0;  // where the ring c_out is: see step 3
    uint32_t nt_before = 0;  // the column tiles of the layers so far
    for (uint32_t l = 0; l < LAYERS; l++) {
        const uint32_t layer_arg = get_arg_val<uint32_t>(ARGS + ARGS_PER_LAYER * l);
        const uint32_t Nt = layer_arg & 0x7fffffffu;
        const bool softmax = (layer_arg >> 31) != 0;
        const uint32_t nt_off = nt_before;  // the first column tile of this layer's accumulator in the packed tensor
        nt_before += Nt;
        const uint32_t nt = Nt / C, c0 = col * nt, tiles = mt * nt;
        const bool last = l + 1 == LAYERS;
        const bool to_dram = last && !softmax;
        const bool exchange = !to_dram && VIA_WRITER;
        const uint32_t smx_addr = softmax ? get_write_ptr(mc::c_smx) : 0;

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
            store(1 + l, v);
        }
        // the output of the previous layer: every core of the grid row has written its slice into this core's activation buffer
        if (exchanged) {
            DeviceZoneScopedN("ACT_WAIT");
            if (C > 1) {
                (void)mail_min(mc::mail_done, l - 1, C, col, 1);
            }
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
            store(1 + LAYERS + l, v);
        }
        // 3. the requantized bytes of the slice, as the sweep produces them (tile s of the slice is column tile s / mt, tile row s % mt):
        //    to DRAM, or into the next activation buffer of every core of the grid row, where the slice is the contiguous block of tiles
        //    [c0 * mt, (c0 + nt) * mt)
        if (to_dram || exchange) {
            DeviceZoneScopedN("SLICE");
            const uint32_t next = act_addr[(l + 1) & 1] + c0 * mt * u8_tile;  // layer l reads act[l & 1] and writes the other
            // `pos` is the page of the ring its read pointer is at. It carries over from layer to layer (`ring_pos`): the slices of layers of
            // different widths have different numbers of tiles, so a layer may start in the middle of the ring.
            uint32_t i = 0, j = 0, pos = ring_pos;
            for (uint32_t done = 0; done < tiles;) {
                uint32_t n = tiles - done < 4 ? tiles - done : 4;
                n = n < mc::out_ring_pages - pos ? n : mc::out_ring_pages - pos;
                cb_wait_front(mc::c_out, n);
                const uint32_t src = get_read_ptr(mc::c_out);
                if (to_dram) {
                    for (uint32_t t = 0; t < n; t++) {
                        noc_async_write(src + t * u8_tile, out.get_noc_addr((row * mt + i) * Nt + c0 + j), u8_tile);
                        if (++i == mt) {
                            i = 0;
                            j++;
                        }
                    }
                } else {
                    for (uint32_t p = 0; p < C; p++) {
                        if (softmax && p != col) {
                            continue;  // the requantized slice of a softmax layer: only into this core's own buffer
                        }
                        noc_async_write(
                            src,
                            get_noc_addr(
                                get_arg_val<uint32_t>(ROW_PEERS + 2 * p), get_arg_val<uint32_t>(ROW_PEERS + 2 * p + 1), next + done * u8_tile),
                            n * u8_tile);
                    }
                }
                // The pages are popped (compute may overwrite them) only when every destination has acknowledged the data. "Flushed"
                // only says that the requests were sent; that the NoC has read the source by then is a convention of tt-metal's
                // kernels, not something its documentation states (it held in benchmarks/noc_flush_stress; the barrier costs <= 1 %).
                noc_async_write_barrier();
                cb_pop_front(mc::c_out, n);
                done += n;
                pos += n;
                if (pos == mc::out_ring_pages) {
                    pos = 0;
                }
            }
            ring_pos = pos;
            if (softmax) {
                // every write above is acknowledged (the barrier before each pop): the slice is in this core's buffer, compute may start
                volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(smx_addr);
                landed[0] = mc::mail_tag(nonce, mc::smx_landed, l);
            }
        }
        // 4. the accumulator: tile j * mt + i of the slice is page (row * mt + i) * total_nt + nt_off + c0 + j of the packed tensor
        {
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
            noc_async_write_barrier();  // as in step 3: acknowledged before the pages are popped
            cb_pop_front(mc::c_acc, CAP_ACC);
        }
        if (softmax) {
            DeviceZoneScopedN("SOFTMAX");
            // the two rounds: compute's page into slot [round][this core] of every core of the grid row (multi_core_layout.hpp)
            for (uint32_t round = 0; C > 1 && round < 2; round++) {
                cb_wait_front(mc::c_smx_out, 1);
                const uint32_t src = get_read_ptr(mc::c_smx_out);
                const uint32_t slot = smx_addr + mc::smx_slot(round, col, mt, C);
                // The values first, and the tag (the last 16 bytes of the slot) only when every core has acknowledged the values: a reader that
                // sees the tag then has the values, whatever the order in which a transfer reaches L1 (the words of one transfer are not
                // known to be written in order, and a slot of more than 16 KB is several transfers; audit round 8).
                const uint32_t body = mc::smx_slot_bytes(round, mt) - 16;
                for (uint32_t part = 0; part < 2; part++) {
                    for (uint32_t p = 0; p < C; p++) {
                        const uint64_t dst =
                            get_noc_addr(get_arg_val<uint32_t>(ROW_PEERS + 2 * p), get_arg_val<uint32_t>(ROW_PEERS + 2 * p + 1), slot + part * body);
                        noc_async_write(src + part * body, dst, part == 0 ? body : 16);
                    }
                    noc_async_write_barrier();  // part 0: the values are there before the tag is sent; part 1: before the page is popped
                }
                // the tag does not stay in the page: a later program may have a slot where this page is (the nonce is the guard; this
                // is the same hygiene as the clearing of the slots at the end)
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + mc::smx_slot_bytes(round, mt) - 4) = 0;
                cb_pop_front(mc::c_smx_out, 1);
            }
            // the third page: the softmax of the slice is in this core's buffer
            cb_wait_front(mc::c_smx_out, 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(mc::c_smx_out) + mc::smx_slot_bytes(0, mt) - 4) = 0;
            cb_pop_front(mc::c_smx_out, 1);
            const uint32_t slice = act_addr[(l + 1) & 1] + c0 * mt * u8_tile;
            if (last) {
                for (uint32_t j = 0; j < nt; j++) {
                    for (uint32_t i = 0; i < mt; i++) {
                        noc_async_write(slice + (j * mt + i) * u8_tile, out.get_noc_addr((row * mt + i) * Nt + c0 + j), u8_tile);
                    }
                }
            } else {
                for (uint32_t p = 0; p < C; p++) {
                    if (p != col) {
                        noc_async_write(
                            slice,
                            get_noc_addr(get_arg_val<uint32_t>(ROW_PEERS + 2 * p), get_arg_val<uint32_t>(ROW_PEERS + 2 * p + 1), slice),
                            tiles * u8_tile);
                    }
                }
            }
        }
        if (exchange && !(last && softmax)) {
            DeviceZoneScopedN("DONE");
            noc_async_write_barrier();  // the bytes of the slice are in the buffers of the row
            if (C > 1) {
                mail_send(mc::mail_done, l, true, C, col, 1);
            }
        }
        exchanged = exchange && !(last && softmax);
    }
    noc_async_write_barrier();
    // the tags of the slots and of the messages this core sent (every message sent to this core has been read: nothing arrives any more)
    for (uint32_t i = 0; i < mc::mail_store_word; i += mc::mail_slot_words) {
        mail[i + 1] = 0;
    }
    if (HAS_SOFTMAX) {  // the tags of the softmax: "landed" and the last word of every slot
        const uint32_t smx = get_write_ptr(mc::c_smx);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(smx) = 0;
        for (uint32_t round = 0; round < 2; round++) {
            for (uint32_t p = 0; p < C; p++) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(smx + mc::smx_slot(round, p, mt, C) + mc::smx_slot_bytes(round, mt) - 4) = 0;
            }
        }
    }
}
