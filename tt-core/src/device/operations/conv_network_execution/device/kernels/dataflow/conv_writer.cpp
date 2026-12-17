// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "device/operations/conv_network_execution/device/conv_layout.hpp"
#include "device/operations/network_execution/device/multi_core_layout.hpp"
#include "internal/tt-1xx/cache.h"

// clang-format off
/**
 * @brief Writer of one core of execute_conv_network (conv_layout.hpp). It is the RISC-V that talks to the other cores of the row and to
 *        DRAM. Per layer:
 *
 *   1. (not the first layer) waits until every core of the row has sent its columns of the output of the layer in front, and pushes
 *      `c_prev` to compute, which gathers the input of the layer from it;
 *   2. takes the local scaler of the requantization from compute, agrees on the smallest with the row (the mailbox of
 *      multi_core_layout.hpp), gives it to compute; the first core writes it to DRAM;
 *   3. (not the last layer) takes the requantized bytes of the core's columns from `c_own`; if a max pooling follows the layer, pools
 *      them (the largest of the four rows of every 2 x 2 window: rows are positions, columns channels); sends the columns that are not
 *      padding into `c_prev` of every core of the row;
 *   4. writes the accumulators of the columns that are not padding to DRAM;
 *   5. tells the row that its columns have arrived.
 *
 * **Compile-time args**: `[0]` layers, `[1]` cores, `[2]` CAP_ACC, `[3]` CAP_PREV, `[4]` CAP_OWN, then `TensorAccessorArgs` of the scalers
 * and of the accumulators.
 * **Runtime args**: conv_layout.hpp, "the writer"; then the NoC coordinates (x, y) of the cores of the row.
 */
// clang-format on

namespace cv = zkml::network::cv;
namespace mc = zkml::network::mc;

constexpr uint32_t LAYERS = get_compile_time_arg_val(0);
constexpr uint32_t C = get_compile_time_arg_val(1);
constexpr uint32_t CAP_ACC = get_compile_time_arg_val(2);
constexpr uint32_t CAP_PREV = get_compile_time_arg_val(3);
constexpr uint32_t CAP_OWN = get_compile_time_arg_val(4);
constexpr uint32_t PEERS = cv::writer_fixed_args + cv::writer_layer_args * LAYERS;
constexpr uint32_t u8_tile = 1024, i32_tile = 4096;

static volatile tt_l1_ptr uint32_t* mail;
static uint32_t mail_addr;
static uint32_t nonce;

inline uint64_t peer(uint32_t p, uint32_t addr) {
    return get_noc_addr(get_arg_val<uint32_t>(PEERS + 2 * p), get_arg_val<uint32_t>(PEERS + 2 * p + 1), addr);
}

// multi_core_writer.cpp: {value, tag} to slot [kind][round & 1][me] of every other core of the row
inline void mail_send(uint32_t kind, uint32_t round, uint32_t me, uint32_t value) {
    const uint32_t tx = mc::mail_tx_word(kind, round & 1);
    mail[tx] = value;
    mail[tx + 1] = mc::mail_tag(nonce, kind, round);
    [[maybe_unused]] const uint32_t settled = mail[tx] + mail[tx + 1];  // in L1 before the NoC reads it
    const uint32_t src = mail_addr + 4 * tx;
    const uint32_t slot = mail_addr + 4 * mc::mail_slot(kind, round & 1, me);
    for (uint32_t p = 0; p < C; p++) {
        if (p != me) {
            noc_async_write(src, peer(p, slot), 8);
        }
    }
    noc_async_writes_flushed();
}

// the message of this round from every other core of the row: the minimum of their values and `value`
inline uint32_t mail_min(uint32_t kind, uint32_t round, uint32_t me, uint32_t value) {
    const uint32_t tag = mc::mail_tag(nonce, kind, round);
    for (uint32_t p = 0; p < C; p++) {
        if (p != me) {
            volatile tt_l1_ptr uint32_t* slot = mail + mc::mail_slot(kind, round & 1, p);
            do {
                invalidate_l1_cache();  // another core writes the slot over the NoC
            } while (slot[1] != tag);
            const uint32_t v = slot[0];
            value = v < value ? v : value;
        }
    }
    return value;
}

inline uint32_t take_local_scaler(uint32_t cb) {
    cb_wait_front(cb, 1);
    invalidate_l1_cache();
    const uint32_t v = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb));
    cb_pop_front(cb, 1);
    return v;
}

inline void fill_tile(uint32_t cb, uint32_t v) {
    cb_reserve_back(cb, 1);
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb));
    for (uint32_t i = 0; i < 64; i++) {  // the first four rows of the two upper faces: all the vector unit reads
        t[i] = v;
        t[256 + i] = v;
    }
    cb_push_back(cb, 1);
}

// The larger of two words of four bytes below 128 each (requantized values behind a ReLU: no sign bit), byte by byte.
inline uint32_t max4(uint32_t a, uint32_t b) {
    const uint32_t ge = ((a | 0x80808080u) - b) & 0x80808080u;  // bit 7 of a byte: a >= b
    const uint32_t mask = (ge >> 7) * 0xffu;
    return (a & mask) | (b & ~mask);
}

// Row `r` of a tile of bytes: its two halves of 16 bytes (a tile is four faces of 16 x 16).
inline volatile tt_l1_ptr uint32_t* half_row(uint32_t tile, uint32_t r, uint32_t half) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + (((r >> 4) << 1) + half) * 256 + (r & 15) * 16);
}

// The 2 x 2 max pooling of `nt` tile columns of a feature map `images x h x w` (rows: positions; tiles in column-major order, `mt`
// tile rows) into `dst` (`mtp` tile rows).
inline void pool(uint32_t src, uint32_t dst, uint32_t nt, uint32_t mt, uint32_t mtp, uint32_t h, uint32_t w, uint32_t images) {
    const uint32_t ph = h / 2, pw = w / 2;
    for (uint32_t j = 0; j < nt; j++) {
        const uint32_t s = src + j * mt * u8_tile, d = dst + j * mtp * u8_tile;
        uint32_t q = 0;
        for (uint32_t b = 0; b < images; b++) {
            for (uint32_t py = 0; py < ph; py++) {
                const uint32_t r0 = (b * h + 2 * py) * w;
                for (uint32_t px = 0; px < pw; px++, q++) {
                    const uint32_t r[4] = {r0 + 2 * px, r0 + 2 * px + 1, r0 + w + 2 * px, r0 + w + 2 * px + 1};
                    for (uint32_t half = 0; half < 2; half++) {
                        volatile tt_l1_ptr uint32_t* o = half_row(d + (q >> 5) * u8_tile, q & 31, half);
                        volatile tt_l1_ptr uint32_t* a0 = half_row(s + (r[0] >> 5) * u8_tile, r[0] & 31, half);
                        volatile tt_l1_ptr uint32_t* a1 = half_row(s + (r[1] >> 5) * u8_tile, r[1] & 31, half);
                        volatile tt_l1_ptr uint32_t* a2 = half_row(s + (r[2] >> 5) * u8_tile, r[2] & 31, half);
                        volatile tt_l1_ptr uint32_t* a3 = half_row(s + (r[3] >> 5) * u8_tile, r[3] & 31, half);
                        for (uint32_t k = 0; k < 4; k++) {
                            o[k] = max4(max4(a0[k], a1[k]), max4(a2[k], a3[k]));
                        }
                    }
                }
            }
        }
    }
}

void kernel_main() {
    const uint32_t col = get_arg_val<uint32_t>(2);
    nonce = get_arg_val<uint32_t>(3);
    constexpr auto sc_args = TensorAccessorArgs<5>();
    constexpr auto acc_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    const auto scalers = TensorAccessor(sc_args, get_arg_val<uint32_t>(0), i32_tile);
    const auto acc = TensorAccessor(acc_args, get_arg_val<uint32_t>(1), i32_tile);

    mail_addr = get_write_ptr(mc::c_mail);
    mail = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mail_addr);
    // `c_prev` is pushed and popped whole: its write pointer is always the start of the buffer (the same address on every core)
    const uint32_t prev_addr = get_write_ptr(cv::c_prev);
    const uint32_t pool_addr = get_write_ptr(cv::c_pool);

    // tile `page` of the scalers tensor (first core only): scaler_x, then the scaler of the requantization of every layer
    auto store = [&](uint32_t page, uint32_t v) {
        if (col == 0) {
            const uint32_t w = mc::mail_store_word + page * mc::mail_slot_words;
            mail[w] = v;
            [[maybe_unused]] const uint32_t settled = mail[w];
            noc_async_write(mail_addr + 4 * w, scalers.get_noc_addr(page), 4);
        }
    };

    fill_tile(cv::c_one, 0x3f800000u);  // 1.0f: the scaler of the gather
    store(0, take_local_scaler(cv::c_scale_x));  // every core has all of x

    for (uint32_t l = 0; l < LAYERS; l++) {
        const uint32_t a = cv::writer_fixed_args + cv::writer_layer_args * l;
        const uint32_t word = get_arg_val<uint32_t>(a);
        const uint32_t mt = cv::writer_mt(word), nt = cv::writer_nt(word), real = cv::writer_real(word), c0 = col * nt;
        const uint32_t mine = c0 < real ? (real - c0 < nt ? real - c0 : nt) : 0;  // the core's tile columns that are not padding
        const bool last = l + 1 == LAYERS;

        // 1. the output of the layer in front is in this core's c_prev
        if (l != 0) {
            DeviceZoneScopedN("PREV_WAIT");
            if (C > 1) {
                (void)mail_min(mc::mail_done, l - 1, col, 1);
            }
            cb_reserve_back(cv::c_prev, CAP_PREV);
            cb_push_back(cv::c_prev, CAP_PREV);
        }
        // 2. the scaler of the requantization
        {
            uint32_t v = take_local_scaler(cv::c_scale_out);
            if (C > 1) {
                DeviceZoneScopedN("Q_AGREE");
                mail_send(mc::mail_q_row, l, col, v);
                v = mail_min(mc::mail_q_row, l, col, v);
                fill_tile(cv::c_gscale, v);
            }
            store(1 + l, v);
        }
        // 3. the core's columns of the output, to every core of the row
        if (!last) {
            DeviceZoneScopedN("SLICE");
            cb_wait_front(cv::c_own, CAP_OWN);
            if (mine != 0) {
                invalidate_l1_cache();  // the packer wrote the bytes
                uint32_t src = get_read_ptr(cv::c_own);
                const uint32_t mtp = get_arg_val<uint32_t>(a + 3);
                if (cv::writer_pool(word)) {
                    const uint32_t g = get_arg_val<uint32_t>(a + 2);
                    pool(src, pool_addr, mine, mt, mtp, cv::pool_h(g), cv::pool_w(g), cv::pool_images(g));
                    src = pool_addr;
                    // (the last store has reached L1 before the NoC reads the bytes)
                    [[maybe_unused]] const uint32_t settled = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pool_addr + mine * mtp * u8_tile - 4);
                }
                const uint32_t dst = prev_addr + c0 * mtp * u8_tile, bytes = mine * mtp * u8_tile;
                // (in pieces of four tiles: one write is one packet of the NoC, and a larger one did not arrive whole)
                for (uint32_t off = 0; off < bytes; off += 4 * u8_tile) {
                    const uint32_t n = bytes - off < 4 * u8_tile ? bytes - off : 4 * u8_tile;
                    for (uint32_t p = 0; p < C; p++) {
                        noc_async_write(src + off, peer(p, dst + off), n);
                    }
                }
                noc_async_write_barrier();  // acknowledged before the pages are popped (compute may overwrite them)
            }
            cb_pop_front(cv::c_own, CAP_OWN);
        }
        // 4. the accumulators: tile (i, j) of the core's columns is tile `first + (c0 + j) * mt + i` of the tensor
        {
            DeviceZoneScopedN("ACC");
            cb_wait_front(cv::c_done, 1);
            cb_pop_front(cv::c_done, 1);
            cb_wait_front(cv::c_acc, CAP_ACC);
            const uint32_t src = get_read_ptr(cv::c_acc);
            const uint32_t first = get_arg_val<uint32_t>(a + 1);
            for (uint32_t t = 0; t < mine * mt; t++) {
                noc_async_write(src + t * i32_tile, acc.get_noc_addr(first + c0 * mt + t), i32_tile);
            }
            noc_async_write_barrier();
            cb_pop_front(cv::c_acc, CAP_ACC);
        }
        // 5. the columns have arrived
        if (!last && C > 1) {
            mail_send(mc::mail_done, l, col, 1);
        }
    }
    noc_async_write_barrier();
    // the tags of the slots and of the messages this core sent (every message sent to this core has been read)
    for (uint32_t i = 0; i < mc::mail_store_word; i += mc::mail_slot_words) {
        mail[i + 1] = 0;
    }
}
