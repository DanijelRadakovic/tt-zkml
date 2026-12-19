// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "device/operations/conv_network_execution/device/conv_profile.hpp"
#include "device/operations/conv_view_execution/device/view_layout.hpp"
#include "device/operations/network_execution/device/multi_core_layout.hpp"
#include "internal/tt-1xx/cache.h"

// clang-format off
/**
 * @brief Writer of one core of execute_conv_view (view_layout.hpp): everything a core puts into DRAM, and what it says to the
 *        other cores. Per layer:
 *
 *   1. tells the reader that the map the layer reads is complete (`c_go`);
 *   2. writes the accumulators of the core to DRAM as compute packs them, and takes its local scaler;
 *   3. agrees on the smallest scaler with all the cores (the mailbox of multi_core_layout.hpp: the cores are a grid for it, the
 *      smallest of a row first, then of a column) and gives it to compute; the first core writes it to DRAM;
 *   4. (not the last layer) tells the reader that the accumulators are in DRAM, and writes the rows of the requantized tiles that
 *      are outputs into the map of the layer: row `i` of the layer's raster is output (image, oy, ox), which is one row of the
 *      map, behind its padding;
 *   5. waits until every core has done that; if a max pooling follows the layer, pools the lines of the pooled map that are the
 *      core's (the largest of the four rows of every 2 x 2 window), from the map into the map of the pooling, and waits again.
 *
 * A row goes into a map through `c_stage`: the bytes are put together there, at the alignment they have in DRAM (a NoC transfer
 * needs the same alignment at both ends), and written page by page.
 *
 * **Compile-time args**: `[0]` layers, `[1]` cores, then `TensorAccessorArgs` of the scalers, of the accumulators and of the store.
 * **Runtime args**: view_layout.hpp, "the writer"; then the NoC coordinates (x, y) of the cores.
 */
// clang-format on

namespace vw = zkml::network::vw;
namespace mc = zkml::network::mc;

constexpr uint32_t LAYERS = get_compile_time_arg_val(0);
constexpr uint32_t N = get_compile_time_arg_val(1);
constexpr uint32_t PEERS = vw::writer_fixed_args + vw::writer_layer_args * LAYERS;
constexpr uint32_t u8_page = 1024, i32_tile = 4096;
// (the mailbox has four kinds of messages: the scaler along a row and along a column as in execute_network, "done" along a
// row, and, in the place of the scaler of the weights, which this program does not send, "done" along a column)
constexpr uint32_t done_row = mc::mail_done, done_col = mc::mail_w_row;

static volatile tt_l1_ptr uint32_t* mail;
static uint32_t mail_addr;
static uint32_t nonce;
static uint32_t me, GC, GR;  // this core, the columns and the rows of the mail grid (core k: row k / GC, column k % GC)

ZKML_COUNTER(n_acc_wait);
ZKML_COUNTER(n_acc_write);
ZKML_COUNTER(n_agree);
ZKML_COUNTER(n_store);
ZKML_COUNTER(n_done);
ZKML_COUNTER(n_pool);

inline uint64_t peer(uint32_t p, uint32_t addr) {
    return get_noc_addr(get_arg_val<uint32_t>(PEERS + 2 * p), get_arg_val<uint32_t>(PEERS + 2 * p + 1), addr);
}

// {value, tag} to slot [kind][round & 1][sender] of every other core of this core's row (`along_row`) or column of the mail grid
inline void mail_send(uint32_t kind, uint32_t round, uint32_t value, bool along_row) {
    const uint32_t tx = mc::mail_tx_word(kind, round & 1);
    mail[tx] = value;
    mail[tx + 1] = mc::mail_tag(nonce, kind, round);
    [[maybe_unused]] const uint32_t settled = mail[tx] + mail[tx + 1];  // in L1 before the NoC reads it
    const uint32_t src = mail_addr + 4 * tx;
    const uint32_t r = me / GC, c = me % GC;
    const uint32_t slot = mail_addr + 4 * mc::mail_slot(kind, round & 1, along_row ? c : r);
    const uint32_t group = along_row ? GC : GR;
    for (uint32_t p = 0; p < group; p++) {
        if (p != (along_row ? c : r)) {
            noc_async_write(src, peer(along_row ? r * GC + p : p * GC + c, slot), 8);
        }
    }
    noc_async_writes_flushed();
}

// the message of this round from every other core of the row or column: the minimum of their values and `value`
inline uint32_t mail_min(uint32_t kind, uint32_t round, uint32_t value, bool along_row) {
    const uint32_t tag = mc::mail_tag(nonce, kind, round);
    const uint32_t self = along_row ? me % GC : me / GC, group = along_row ? GC : GR;
    for (uint32_t p = 0; p < group; p++) {
        if (p != self) {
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

// The smallest value of all the cores: of the row, then of the column (every core of a column then has the smallest of its row).
inline uint32_t agree(uint32_t kind_row, uint32_t kind_col, uint32_t round, uint32_t value) {
    if (GC > 1) {
        mail_send(kind_row, round, value, true);
        value = mail_min(kind_row, round, value, true);
    }
    if (GR > 1) {
        mail_send(kind_col, round, value, false);
        value = mail_min(kind_col, round, value, false);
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
    cb_reserve_back(vw::c_go, 1);
    cb_push_back(vw::c_go, 1);
}

// The larger of two words of four sign-magnitude bytes, byte by byte (conv_writer.cpp).
inline uint32_t order_key(uint32_t v) { return v ^ 0x80808080u ^ (((v >> 7) & 0x01010101u) * 0x7fu); }
inline uint32_t max4(uint32_t a, uint32_t b) {
    const uint32_t ka = order_key(a), kb = order_key(b);
    const uint32_t low = (ka | 0x80808080u) - (kb & 0x7f7f7f7fu);
    const uint32_t ge = ((ka & ~kb) | (~(ka ^ kb) & low)) & 0x80808080u;
    const uint32_t mask = (ge >> 7) * 0xffu;
    return (a & mask) | (b & ~mask);
}

// Row `r` of a tile of bytes: its two halves of 16 bytes (a tile is four faces of 16 x 16).
inline volatile tt_l1_ptr uint32_t* half_row(uint32_t tile, uint32_t r, uint32_t half) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + (((r >> 4) << 1) + half) * 256 + (r & 15) * 16);
}

// ---- the stage: a run of bytes that are consecutive in the store, on their way there ----
static uint32_t stage_base;  // of c_stage
static uint32_t run_at = 0;  // the byte of the store the run starts at
static uint32_t run_len = 0;

template <typename Store>
inline void stage_flush(const Store& store) {
    if (run_len == 0) {
        return;
    }
    const uint32_t src0 = stage_base + (run_at & 63);
    [[maybe_unused]] const uint32_t settled = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src0 + ((run_len - 1) & ~3u));  // in L1
    for (uint32_t done = 0; done < run_len;) {
        const uint32_t at = run_at + done, in_page = at % u8_page;
        const uint32_t n = run_len - done < u8_page - in_page ? run_len - done : u8_page - in_page;
        noc_async_write(src0 + done, store.get_noc_addr(at / u8_page, in_page), n);
        done += n;
    }
    noc_async_write_barrier();  // before the stage is filled again
    run_len = 0;
}

// Where the `bytes` bytes of the store from byte `at` on are to be written (a multiple of 4, at most a few KB): the end of the
// run, if they follow it; a new run otherwise.
template <typename Store>
inline volatile tt_l1_ptr uint32_t* stage_put(const Store& store, uint32_t at, uint32_t bytes) {
    if (run_len != 0 && (at != run_at + run_len || run_len + bytes > vw::stage_bytes - 64)) {
        stage_flush(store);
    }
    if (run_len == 0) {
        run_at = at;
    }
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage_base + (run_at & 63) + run_len);
    run_len += bytes;
    return p;
}

void kernel_main() {
    me = get_arg_val<uint32_t>(3);
    nonce = get_arg_val<uint32_t>(4);
    GC = get_arg_val<uint32_t>(5);
    GR = N / GC;
    constexpr auto sc_args = TensorAccessorArgs<2>();
    constexpr auto acc_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto st_args = TensorAccessorArgs<acc_args.next_compile_time_args_offset()>();
    const auto scalers = TensorAccessor(sc_args, get_arg_val<uint32_t>(0), i32_tile);
    const auto acc = TensorAccessor(acc_args, get_arg_val<uint32_t>(1), i32_tile);
    const auto store = TensorAccessor(st_args, get_arg_val<uint32_t>(2), u8_page);

    mail_addr = get_write_ptr(mc::c_mail);
    mail = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mail_addr);
    stage_base = get_write_ptr(vw::c_stage);
    const uint32_t pin = get_write_ptr(vw::c_pin);

    // tile `page` of the scalers tensor (first core only): tile 1 + l, the scaler of the requantization of layer l
    auto keep = [&](uint32_t page, uint32_t v) {
        if (me == 0) {
            const uint32_t w = mc::mail_store_word + page * mc::mail_slot_words;
            mail[w] = v;
            [[maybe_unused]] const uint32_t settled = mail[w];
            noc_async_write(mail_addr + 4 * w, scalers.get_noc_addr(page), 4);
        }
    };
    uint32_t done_round = 0;
    // every core has finished what comes before
    auto all_done = [&]() {
        ZKML_COUNT(n_done);
        noc_async_write_barrier();
        (void)agree(done_row, done_col, done_round, 1);
        done_round++;
    };

    for (uint32_t l = 0; l < LAYERS; l++) {
        const uint32_t a = vw::writer_fixed_args + vw::writer_layer_args * l;
        const uint32_t Mt = get_arg_val<uint32_t>(a) & 0xffff;
        const uint32_t acc_first = get_arg_val<uint32_t>(a + 1);
        const uint32_t m0 = get_arg_val<uint32_t>(a + 2) & 0xffff, mt = get_arg_val<uint32_t>(a + 2) >> 16;
        const uint32_t n0 = get_arg_val<uint32_t>(a + 3) & 0xffff, nc = get_arg_val<uint32_t>(a + 3) >> 16;
        const uint32_t flags = get_arg_val<uint32_t>(a + 4) & 0xff, chunk = get_arg_val<uint32_t>(a + 4) >> 8;
        const bool last = l + 1 == LAYERS, mine = mt != 0 && nc != 0;
        const uint32_t tiles = mt * nc;

        // 1. the map the layer reads is complete
        go();
        // 2. the accumulators, to DRAM; the local scaler
        uint32_t scaler = 0xffffffffu;
        if (mine) {
            // (in the order compute makes them: chunk of columns, tile row, tile column)
            for (uint32_t q0 = 0; q0 < nc; q0 += chunk) {
                const uint32_t ncc = nc - q0 < chunk ? nc - q0 : chunk;
                for (uint32_t t = 0; t < mt * ncc; t++) {
                    {
                        ZKML_COUNT(n_acc_wait);
                        cb_wait_front(vw::c_acc, 1);
                    }
                    ZKML_COUNT(n_acc_write);
                    noc_async_write(get_read_ptr(vw::c_acc), acc.get_noc_addr(acc_first + (n0 + q0 + t % ncc) * Mt + m0 + t / ncc), i32_tile);
                    noc_async_write_barrier();  // acknowledged before the page is popped (compute overwrites it)
                    cb_pop_front(vw::c_acc, 1);
                }
            }
            scaler = take_local_scaler(vw::c_scale_out);
        }
        // 3. the scaler of the layer
        {
            ZKML_COUNT(n_agree);
            scaler = agree(mc::mail_q_row, mc::mail_q_col, l, scaler);
        }
        fill_tile(vw::c_gscale, scaler);
        keep(1 + l, scaler);
        if (last) {
            break;
        }
        // 4. the rows that are outputs, into the map of the layer
        go();  // (the accumulators are in DRAM: every write above was acknowledged)
        if (mine && (flags & vw::flag_store) != 0) {
            ZKML_COUNT(n_store);
            const uint32_t pw = get_arg_val<uint32_t>(a + 5) & 0xffff, oh = get_arg_val<uint32_t>(a + 5) >> 16;
            const uint32_t rpi = get_arg_val<uint32_t>(a + 6);
            const uint32_t ow = get_arg_val<uint32_t>(a + 7) & 0xffff, images = get_arg_val<uint32_t>(a + 7) >> 16;
            const uint32_t d_first = get_arg_val<uint32_t>(a + 8), d_pw = get_arg_val<uint32_t>(a + 9) & 0xffff, d_pad = (get_arg_val<uint32_t>(a + 9) >> 16) & 0xff;
            const uint32_t d_planes = get_arg_val<uint32_t>(a + 9) >> 24, d_plane = get_arg_val<uint32_t>(a + 17);
            const uint32_t d_rpi = get_arg_val<uint32_t>(a + 10), d_cb = get_arg_val<uint32_t>(a + 11);
            uint32_t to[32];  // of the rows of the current tile row: the byte of the store its row of the map starts at (~0: no output)
            for (uint32_t done = 0; done < tiles; done += vw::requant_block) {
                const uint32_t k = tiles - done < vw::requant_block ? tiles - done : vw::requant_block;
                cb_wait_front(vw::c_own, vw::requant_block);
                const uint32_t src = get_read_ptr(vw::c_own);
                for (uint32_t i = 0; i < k; i++) {
                    const uint32_t t = done + i, m = t / nc, n = t % nc;
                    if (n == 0) {
                        for (uint32_t j = 0; j < 32; j++) {
                            const uint32_t row = 32 * (m0 + m) + j, b = row / rpi, q = row % rpi, oy = q / pw, ox = q % pw;
                            to[j] = b < images && oy < oh && ox < ow ? d_first * u8_page + vw::map_row(b, oy + d_pad, ox + d_pad, d_pw, d_rpi, d_planes, d_plane) * d_cb : 0xffffffffu;
                        }
                    }
                    const uint32_t tile = src + i * u8_page;
                    for (uint32_t j = 0; j < 32; j++) {
                        if (to[j] != 0xffffffffu) {
                            volatile tt_l1_ptr uint32_t* p = stage_put(store, to[j] + 32 * (n0 + n), 32);
                            volatile tt_l1_ptr uint32_t* left = half_row(tile, j, 0);
                            volatile tt_l1_ptr uint32_t* right = half_row(tile, j, 1);
                            p[0] = left[0], p[1] = left[1], p[2] = left[2], p[3] = left[3];
                            p[4] = right[0], p[5] = right[1], p[6] = right[2], p[7] = right[3];
                        }
                    }
                }
                cb_pop_front(vw::c_own, vw::requant_block);
            }
            stage_flush(store);
        }
        // 5. every core has written its rows; the pooling behind the layer
        all_done();
        if ((flags & vw::flag_pool) != 0) {
            {
                ZKML_COUNT(n_pool);
                const uint32_t s_first = get_arg_val<uint32_t>(a + 8), s_pw = get_arg_val<uint32_t>(a + 9) & 0xffff, s_pad = (get_arg_val<uint32_t>(a + 9) >> 16) & 0xff;
                const uint32_t s_rpi = get_arg_val<uint32_t>(a + 10), cb = get_arg_val<uint32_t>(a + 11);
                const uint32_t p_first = get_arg_val<uint32_t>(a + 12), p_pw = get_arg_val<uint32_t>(a + 13) & 0xffff, p_pad = (get_arg_val<uint32_t>(a + 13) >> 16) & 0xff;
                const uint32_t p_rpi = get_arg_val<uint32_t>(a + 14), p_planes = get_arg_val<uint32_t>(a + 13) >> 24, p_plane = get_arg_val<uint32_t>(a + 18);
                const uint32_t line0 = get_arg_val<uint32_t>(a + 15) & 0xffff, lines = get_arg_val<uint32_t>(a + 15) >> 16;
                const uint32_t ph2 = get_arg_val<uint32_t>(a + 16) & 0xffff, pw2 = get_arg_val<uint32_t>(a + 16) >> 16;
                const uint32_t line_bytes = 2 * pw2 * cb, half = (line_bytes + 64 + 63) / 64 * 64;  // of c_pin: a line and its alignment
                for (uint32_t q = line0; q < line0 + lines; q++) {
                    const uint32_t b = q / ph2, py = q % ph2;
                    uint32_t at[2];  // where the two lines of the map are, in L1
                    for (uint32_t h = 0; h < 2; h++) {
                        // (a map that is pooled has one plane: position (b, y, x) is row b * rows + (y + pad) * width + x + pad)
                        const uint32_t from = s_first * u8_page + (b * s_rpi + (2 * py + h + s_pad) * s_pw + s_pad) * cb;
                        at[h] = pin + h * half + (from & 63);
                        for (uint32_t done = 0; done < line_bytes;) {
                            const uint32_t in_page = (from + done) % u8_page;
                            const uint32_t n = line_bytes - done < u8_page - in_page ? line_bytes - done : u8_page - in_page;
                            noc_async_read(store.get_noc_addr((from + done) / u8_page, in_page), at[h] + done, n);
                            done += n;
                        }
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    const uint32_t words = cb / 4;
                    for (uint32_t px = 0; px < pw2; px++) {
                        const uint32_t dst = p_first * u8_page + vw::map_row(b, py + p_pad, px + p_pad, p_pw, p_rpi, p_planes, p_plane) * cb;
                        volatile tt_l1_ptr uint32_t* a0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at[0] + 2 * px * cb);
                        volatile tt_l1_ptr uint32_t* b0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at[1] + 2 * px * cb);
                        for (uint32_t w0 = 0; w0 < words; w0 += 256) {
                            const uint32_t nw = words - w0 < 256 ? words - w0 : 256;
                            volatile tt_l1_ptr uint32_t* o = stage_put(store, dst + 4 * w0, 4 * nw);
                            for (uint32_t i = 0; i < nw; i++) {
                                o[i] = max4(max4(a0[w0 + i], a0[words + w0 + i]), max4(b0[w0 + i], b0[words + w0 + i]));
                            }
                        }
                    }
                }
                stage_flush(store);
            }
            all_done();
        }
    }
    noc_async_write_barrier();
    // the tags of the slots and of the messages this core sent (every message sent to this core has been read)
    for (uint32_t i = 0; i < mc::mail_store_word; i += mc::mail_slot_words) {
        mail[i + 1] = 0;
    }
    ZKML_COUNT_EMIT("V_WR_ACC_WAIT", n_acc_wait);
    ZKML_COUNT_EMIT("V_WR_ACC_WRITE", n_acc_write);
    ZKML_COUNT_EMIT("V_WR_AGREE", n_agree);
    ZKML_COUNT_EMIT("V_WR_STORE", n_store);
    ZKML_COUNT_EMIT("V_WR_DONE", n_done);
    ZKML_COUNT_EMIT("V_WR_POOL", n_pool);
}
