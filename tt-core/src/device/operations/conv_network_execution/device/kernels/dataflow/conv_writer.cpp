// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "device/operations/conv_network_execution/device/conv_profile.hpp"
#include "device/operations/conv_network_execution/device/conv_layout.hpp"
#include "device/operations/network_execution/device/multi_core_layout.hpp"
#include "internal/tt-1xx/cache.h"

// clang-format off
/**
 * @brief Writer of one core of execute_conv_network (conv_layout.hpp): everything a core puts into DRAM, and what it says to the other
 *        cores of the row. Per layer:
 *
 *   1. (not the first layer) waits until every core of the row has finished the layer in front (then every earlier output is whole in
 *      the store), and tells the reader (`c_go`);
 *   2. for every band and chunk: writes the accumulators of the columns that are not padding to DRAM, as compute packs them, and
 *      takes their local scaler; the smallest of them is the scaler of the core's columns;
 *   3. agrees on the smallest scaler with the row (the mailbox of multi_core_layout.hpp) and gives it to compute; the first core writes
 *      it to DRAM;
 *   4. (not the last layer) tells the reader that the accumulators are in DRAM, and writes the requantized bytes compute makes of them
 *      into the store;
 *   5. if a max pooling follows the layer: pools the core's columns, from the store into the store of the pooling (the largest of the
 *      four rows of every 2 x 2 window: rows are positions, columns channels);
 *   6. tells the row that it has finished the layer.
 *
 * **Compile-time args**: `[0]` layers, `[1]` cores, then `TensorAccessorArgs` of the scalers, of the accumulators and of the store.
 * **Runtime args**: conv_layout.hpp, "the writer"; then the NoC coordinates (x, y) of the cores of the row.
 */
// clang-format on

namespace cv = zkml::network::cv;
namespace mc = zkml::network::mc;

constexpr uint32_t LAYERS = get_compile_time_arg_val(0);
constexpr uint32_t C = get_compile_time_arg_val(1);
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

inline void go() {
    cb_reserve_back(cv::c_go, 1);
    cb_push_back(cv::c_go, 1);
}

// The larger of two words of four sign-magnitude bytes (bit 7 the sign: an activation may give negative values), byte by byte.
// A byte is compared by a key that is in the order of its value: `0x80 + magnitude` for a value that is not negative,
// `0x7f - magnitude` for a negative one (so -0 is below +0, and the result of the two is +0).
inline uint32_t order_key(uint32_t v) { return v ^ 0x80808080u ^ (((v >> 7) & 0x01010101u) * 0x7fu); }
inline uint32_t max4(uint32_t a, uint32_t b) {
    const uint32_t ka = order_key(a), kb = order_key(b);
    // bit 7 of a byte: ka >= kb. The low seven bits by a subtraction that cannot borrow into the next byte, the top bits apart.
    const uint32_t low = (ka | 0x80808080u) - (kb & 0x7f7f7f7fu);
    const uint32_t ge = ((ka & ~kb) | (~(ka ^ kb) & low)) & 0x80808080u;
    const uint32_t mask = (ge >> 7) * 0xffu;
    return (a & mask) | (b & ~mask);
}

// Row `r` of a tile of bytes: its two halves of 16 bytes (a tile is four faces of 16 x 16).
inline volatile tt_l1_ptr uint32_t* half_row(uint32_t tile, uint32_t r, uint32_t half) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + (((r >> 4) << 1) + half) * 256 + (r & 15) * 16);
}

// The four rows of the map `images x h x w` that the pooled position `q` is the largest of.
inline void pooled_from(uint32_t q, uint32_t h, uint32_t w, uint32_t r[4]) {
    const uint32_t ph = h / 2, pw = w / 2;
    const uint32_t b = q / (ph * pw), py = q / pw % ph, px = q % pw;
    r[0] = (b * h + 2 * py) * w + 2 * px;
    r[1] = r[0] + 1;
    r[2] = r[0] + w;
    r[3] = r[2] + 1;
}

// The cycles of the writer over the whole program (conv_profile.hpp): waiting for the accumulators of the compute kernel
// and writing them to DRAM, waiting for its requantized bytes and writing them into the store.
ZKML_COUNTER(n_acc_wait);
ZKML_COUNTER(n_acc_write);
ZKML_COUNTER(n_own_wait);
ZKML_COUNTER(n_own_write);

void kernel_main() {
    const uint32_t col = get_arg_val<uint32_t>(3);
    nonce = get_arg_val<uint32_t>(4);
    constexpr auto sc_args = TensorAccessorArgs<2>();
    constexpr auto acc_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto st_args = TensorAccessorArgs<acc_args.next_compile_time_args_offset()>();
    const auto scalers = TensorAccessor(sc_args, get_arg_val<uint32_t>(0), i32_tile);
    const auto acc = TensorAccessor(acc_args, get_arg_val<uint32_t>(1), i32_tile);
    const auto store = TensorAccessor(st_args, get_arg_val<uint32_t>(2), u8_tile);

    mail_addr = get_write_ptr(mc::c_mail);
    mail = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mail_addr);
    const uint32_t pin = get_write_ptr(cv::c_pin), pout = get_write_ptr(cv::c_pout);

    // tile `page` of the scalers tensor (first core only): tile 1 + l, the scaler of the requantization of layer l
    auto keep = [&](uint32_t page, uint32_t v) {
        if (col == 0) {
            const uint32_t w = mc::mail_store_word + page * mc::mail_slot_words;
            mail[w] = v;
            [[maybe_unused]] const uint32_t settled = mail[w];
            noc_async_write(mail_addr + 4 * w, scalers.get_noc_addr(page), 4);
        }
    };

    fill_tile(cv::c_one, 0x3f800000u);  // 1.0f: the scaler of the gather

    for (uint32_t l = 0; l < LAYERS; l++) {
        const uint32_t a = cv::writer_fixed_args + cv::writer_layer_args * l;
        const uint32_t word = get_arg_val<uint32_t>(a), piece = get_arg_val<uint32_t>(a + 2);
        const uint32_t mt = cv::writer_mt(word), nt = cv::writer_nt(word), real = cv::writer_real(word), c0 = col * nt;
        const uint32_t bm = cv::piece_bm(piece), nc = cv::piece_nc(piece);
        const uint32_t bands = (mt + bm - 1) / bm, chunks = (nt + nc - 1) / nc;
        const uint32_t acc_first = get_arg_val<uint32_t>(a + 1), out_first = get_arg_val<uint32_t>(a + 3);
        const bool last = l + 1 == LAYERS;

        // 1. every earlier output is whole in the store
        if (l != 0 && C > 1) {
            DeviceZoneScopedN("PREV_WAIT");
            (void)mail_min(mc::mail_done, l - 1, col, 1);
        }
        go();
        // 2. the accumulators, to DRAM; the scaler of the core's columns
        uint32_t scaler = 0xffffffffu;
        for (uint32_t band = 0; band < bands; band++) {
            const uint32_t m0 = band * bm, rows = mt - m0 < bm ? mt - m0 : bm;
            for (uint32_t chunk = 0; chunk < chunks; chunk++) {
                const uint32_t j0 = c0 + chunk * nc, n = nt - chunk * nc < nc ? nt - chunk * nc : nc;
                const uint32_t tiles = rows * n;
                for (uint32_t done = 0; done < tiles; done += cv::acc_block) {
                    const uint32_t k = tiles - done < cv::acc_block ? tiles - done : cv::acc_block;
                    {
                        ZKML_COUNT(n_acc_wait);
                        cb_wait_front(cv::c_acc, cv::acc_block);
                    }
                    ZKML_COUNT(n_acc_write);
                    const uint32_t src = get_read_ptr(cv::c_acc);
                    for (uint32_t i = 0; i < k; i++) {
                        const uint32_t t = done + i, j = j0 + t / rows;
                        if (j < real) {
                            noc_async_write(src + i * i32_tile, acc.get_noc_addr(acc_first + j * mt + m0 + t % rows), i32_tile);
                        }
                    }
                    noc_async_write_barrier();  // acknowledged before the pages are popped (compute overwrites them)
                    cb_pop_front(cv::c_acc, cv::acc_block);
                }
                const uint32_t v = take_local_scaler(cv::c_scale_out);
                scaler = v < scaler ? v : scaler;
            }
        }
        // 3. the scaler of the layer
        if (C > 1) {
            DeviceZoneScopedN("Q_AGREE");
            mail_send(mc::mail_q_row, l, col, scaler);
            scaler = mail_min(mc::mail_q_row, l, col, scaler);
        }
        fill_tile(cv::c_gscale, scaler);
        keep(1 + l, scaler);
        if (last) {
            break;
        }
        // 4. the requantized bytes, into the store
        go();  // (the accumulators are in DRAM: every write above was acknowledged)
        for (uint32_t band = 0; band < bands; band++) {
            const uint32_t m0 = band * bm, rows = mt - m0 < bm ? mt - m0 : bm;
            for (uint32_t chunk = 0; chunk < chunks; chunk++) {
                const uint32_t j0 = c0 + chunk * nc, n = nt - chunk * nc < nc ? nt - chunk * nc : nc;
                const uint32_t mine = j0 < real ? (real - j0 < n ? real - j0 : n) : 0;
                const uint32_t tiles = mine * rows;
                for (uint32_t done = 0; done < tiles; done += cv::requant_block) {
                    const uint32_t k = tiles - done < cv::requant_block ? tiles - done : cv::requant_block;
                    {
                        ZKML_COUNT(n_own_wait);
                        cb_wait_front(cv::c_own, cv::requant_block);
                    }
                    ZKML_COUNT(n_own_write);
                    const uint32_t src = get_read_ptr(cv::c_own);
                    for (uint32_t i = 0; i < k; i++) {
                        const uint32_t t = done + i;
                        noc_async_write(src + i * u8_tile, store.get_noc_addr(out_first + (j0 + t / rows) * mt + m0 + t % rows), u8_tile);
                    }
                    noc_async_write_barrier();
                    cb_pop_front(cv::c_own, cv::requant_block);
                }
            }
        }
        // 5. the max pooling behind the layer: the core's columns, a pooled tile at a time
        if (cv::writer_pool(word)) {
            DeviceZoneScopedN("POOL");
            const uint32_t geo = get_arg_val<uint32_t>(a + 4), images = get_arg_val<uint32_t>(a + 5);
            const uint32_t h = geo & 0xffff, w = geo >> 16;
            const uint32_t pooled_first = get_arg_val<uint32_t>(a + 6), pooled_mt = get_arg_val<uint32_t>(a + 7) & 0xffff;
            const uint32_t positions = images * (h / 2) * (w / 2);
            for (uint32_t j = c0; j < c0 + nt && j < real; j++) {
                for (uint32_t tile = 0; tile < pooled_mt; tile++) {
                    const uint32_t q0 = tile * 32, q1 = q0 + 32 < positions ? q0 + 32 : positions;
                    // the tile rows of the map that the positions of this pooled tile are made from
                    uint32_t r[4];
                    pooled_from(q0, h, w, r);
                    const uint32_t lo = r[0] >> 5;
                    pooled_from(q1 - 1, h, w, r);
                    const uint32_t hi = r[3] >> 5;
                    for (uint32_t s = lo; s <= hi; s++) {
                        noc_async_read(store.get_noc_addr(out_first + j * mt + s), pin + (s - lo) * u8_tile, u8_tile);
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    volatile tt_l1_ptr uint32_t* clear = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pout);
                    for (uint32_t i = 0; i < u8_tile / 4; i++) {
                        clear[i] = 0;
                    }
                    for (uint32_t q = q0; q < q1; q++) {
                        pooled_from(q, h, w, r);
                        for (uint32_t half = 0; half < 2; half++) {
                            volatile tt_l1_ptr uint32_t* o = half_row(pout, q & 31, half);
                            volatile tt_l1_ptr uint32_t* a0 = half_row(pin + ((r[0] >> 5) - lo) * u8_tile, r[0] & 31, half);
                            volatile tt_l1_ptr uint32_t* a1 = half_row(pin + ((r[1] >> 5) - lo) * u8_tile, r[1] & 31, half);
                            volatile tt_l1_ptr uint32_t* a2 = half_row(pin + ((r[2] >> 5) - lo) * u8_tile, r[2] & 31, half);
                            volatile tt_l1_ptr uint32_t* a3 = half_row(pin + ((r[3] >> 5) - lo) * u8_tile, r[3] & 31, half);
                            for (uint32_t k = 0; k < 4; k++) {
                                o[k] = max4(max4(a0[k], a1[k]), max4(a2[k], a3[k]));
                            }
                        }
                    }
                    [[maybe_unused]] const uint32_t settled = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pout + u8_tile - 4);
                    noc_async_write(pout, store.get_noc_addr(pooled_first + j * pooled_mt + tile), u8_tile);
                    noc_async_write_barrier();  // before the tile is made again
                }
            }
        }
        // 6. the layer is in the store
        noc_async_write_barrier();
        if (C > 1) {
            mail_send(mc::mail_done, l, col, 1);
        }
    }
    noc_async_write_barrier();
    ZKML_COUNT_EMIT("N_WR_ACC_WAIT", n_acc_wait);
    ZKML_COUNT_EMIT("N_WR_ACC_WRITE", n_acc_write);
    ZKML_COUNT_EMIT("N_WR_OWN_WAIT", n_own_wait);
    ZKML_COUNT_EMIT("N_WR_OWN_WRITE", n_own_write);
    // the tags of the slots and of the messages this core sent (every message sent to this core has been read)
    for (uint32_t i = 0; i < mc::mail_store_word; i += mc::mail_slot_words) {
        mail[i + 1] = 0;
    }
}
