// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/kernel_profiler.hpp"
#define ZKML_ACT_WIDE false  // act_lut.hpp: 7-bit activations
#include "device/kernels/compute/hw_startup.hpp"
#include "device/kernels/compute/layer_stages.hpp"
#include "device/operations/conv_network_execution/device/conv_layout.hpp"
#include "device/operations/conv_network_execution/device/conv_profile.hpp"
#include "device/operations/network_execution/device/network_layout.hpp"

// clang-format off
/**
 * @brief The compute kernel of one core of execute_conv_network (conv_layout.hpp): a network of convolutions, max poolings and fully
 *        connected layers in one launch, in pieces that fit the L1 of the core. The same kernel runs on every core of the row.
 *
 * Per layer, for every band of its tile rows:
 *   1. the GATHER: the matrix of windows of the band (`c_act`) from the tile rows of the source the reader has fetched (`c_prev`). A
 *      tile of it is `sum_s G_s @ prev_s` for the selection tiles `G_s` of the band's table (`c_tab`): an int8 matmul whose result, one
 *      input byte per element, goes through the requantizer with the scaler 2^0 (which turns the accumulator into a byte) and is packed.
 *   2. for every chunk of the core's columns: the bias (the pack RISC-V quantizes its floats at the exponent of the accumulator), the
 *      matmul of `c_act` with the weights of the chunk into `c_acc` (the start value of an accumulator: the bias, plus what a skip
 *      connection adds, `c_skip`), and the local scaler of these accumulators, to the writer.
 * Then, with the scaler the row agreed on (`c_gscale`), not for the last layer: the requantization of the accumulators the reader brings
 * back from DRAM (`c_accr`) into `c_own`, band by band and chunk by chunk, the columns that are not padding.
 *
 * The pack RISC-V keeps the exponent of the output of every layer (`scale_of`): a layer reads, and adds, the output of any earlier one.
 *
 * **Compile-time args**: `[0]` selection tiles, `[1]` CAP_PREV, `[2]` CAP_TAB, `[3]` CAP_QW, `[4]` CAP_ACT, `[5]` CAP_BF, `[6]` CAP_SKIP,
 * `[7]` cores.
 * **Runtime args**: conv_layout.hpp, "the compute kernel".
 * @pre fp32_dest_acc_en, HiFi4, `UnpackToDestFp32` for `c_acc`, `c_accr`, `c_gscale`, `c_one` and the bias.
 */
// clang-format on

using namespace zkml::stages;
namespace net = zkml::network;
namespace cv = zkml::network::cv;

constexpr uint32_t G_TILES = get_compile_time_arg_val(0);
constexpr uint32_t CAP_PREV = get_compile_time_arg_val(1);
constexpr uint32_t CAP_TAB = get_compile_time_arg_val(2);
constexpr uint32_t CAP_QW = get_compile_time_arg_val(3);
constexpr uint32_t CAP_ACT = get_compile_time_arg_val(4);
constexpr uint32_t CAP_BF = get_compile_time_arg_val(5);
constexpr uint32_t CAP_SKIP = get_compile_time_arg_val(6);
constexpr uint32_t CAP_BIAS = CAP_BF;
constexpr uint32_t LUT_TILES = get_compile_time_arg_val(8);  // the tables of the table activations (0: none)
constexpr uint32_t MAX_SCALES = 256;  // the host takes at most 250 layers (the data of a RISC-V is 1.7 KB)

#ifdef TRISC_PACK
static int16_t scale_of[MAX_SCALES];  // the exponent of the input of the network ([0]) and of the output of every layer
static uint16_t bias_floats_seen = 0;  // the pages of c_bf this RISC-V has waited for (the reader pushes CAP_BF a chunk)

// Until the reader has pushed the floats of the bias of a chunk. `wait_front` is a wait of the unpack RISC-V alone, and this
// RISC-V, which reads the floats, is not always behind it: when the gather in front is short (a single tile, packed
// straight from the matmul) it was here first and quantized the floats an earlier chunk had left in the buffer (seen on
// the device, 2026-12-19: every column of a layer off by a constant).
inline void wait_bias_floats() {
    volatile tt_l1_ptr uint32_t* received = get_cb_tiles_received_ptr(cv::c_bf);
    while (static_cast<uint16_t>(static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(received))) - bias_floats_seen) < CAP_BF) {
    }
    bias_floats_seen = static_cast<uint16_t>(bias_floats_seen + CAP_BF);
}
#endif
#ifdef TRISC_UNPACK
static volatile uint32_t* table;  // the gather table of the band
static uint32_t piece_rows;       // the tile rows of the band's piece of the source
#endif

// The cycles of the steps of a layer, over the whole program (conv_profile.hpp): of the gather (its wait for the reader, the
// selection matmuls, the bytes, the packing), of the matmul (the wait for the weights and the bias, the start values, the
// products, the largest accumulator, the packing, the local scaler) and of the requantization (the wait for the scaler of
// the row, for the accumulators from DRAM, the requantization, the packing).
ZKML_COUNTER(n_gather);
ZKML_COUNTER(n_matmul);
ZKML_COUNTER(n_g_wait);
ZKML_COUNTER(n_g_mm);
ZKML_COUNTER(n_g_rq);
ZKML_COUNTER(n_g_pack);
ZKML_COUNTER(n_m_wait);
ZKML_COUNTER(n_m_init);
ZKML_COUNTER(n_m_mm);
ZKML_COUNTER(n_m_abs);
ZKML_COUNTER(n_m_pack);
ZKML_COUNTER(n_m_scaler);
ZKML_COUNTER(n_r_scaler);
ZKML_COUNTER(n_r_wait);
ZKML_COUNTER(n_r_rq);
ZKML_COUNTER(n_r_pack);

ALWI void push_padding(uint32_t cb, uint32_t pad) {
    if (pad != 0) {
        CircularBuffer c(cb);
        c.reserve_back(pad);
        c.push_back(pad);
    }
}

// The scaler of a tile of floats (2^k in every element) into LReg7 as the shift of the integer requantizer.
ALWI void shift_from(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    tile_regs_acquire();
    copy_tile(cb, 0, dst_scale);
    MATH(({
        ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>();
        _llk_math_eltwise_unary_sfpu_params_(zkml::sfpu::k_to_shift<7>, dst_scale, VectorMode::RC_custom);
    }));
    tile_regs_commit();
    tile_regs_wait();
    tile_regs_release();
}

// The scaler the cores of the row agreed on, from the writer (execute_network_multi_core.cpp, `load_global_scaler`).
ALWI void load_global_scaler() {
    CircularBuffer g(cv::c_gscale);
    g.wait_front(1);
    shift_from(cv::c_gscale);
    PACK((zkml::act::note_global_scaler(cv::c_gscale)));  // after the release: see note_global_scaler
    g.pop_front(1);
}

// The matrix of windows of a band of `rows` tile rows: `taps * ct` tile columns.
ALWI void gather(uint32_t rows, uint32_t taps, uint32_t ct, uint32_t S) {
    ZKML_COUNT(n_gather);  // (a counter, not a zone: a layer has many bands, and the zones of a large one do not fit the buffer)
    CircularBuffer prev(cv::c_prev), tab(cv::c_tab), act(cv::c_act);
    {
        ZKML_COUNT(n_g_wait);  // the reader: the piece of the source and the table of the band
        prev.wait_front(CAP_PREV);
        tab.wait_front(CAP_TAB);
    }
    UNPACK(({
        invalidate_l1_cache();  // the reader wrote the table
        table = reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(get_local_cb_interface(cv::c_tab).fifo_rd_ptr) << cb_addr_shift);
        piece_rows = table[0];
    }));
#ifdef ZKML_GATHER_SFPU_BYTES
    shift_from(cv::c_one);  // LReg7: the requantizer leaves the bytes as they are
    pack_reconfig_data_format(cv::c_act);
#else
    // The result of the selection matmuls is the selected byte as a sign-magnitude int32, and the packer turns that into
    // the sign-magnitude byte itself (its conversion from INT32 to INT8: the sign and the magnitude, which is at most 127).
    pack_reconfig_int8_view(cv::c_act);
#endif
    const uint32_t total = rows * ct * taps;
    uint32_t tap = 0, t = 0, m = 0;  // of the next tile: tile (m, tap * ct + t)
    for (uint32_t done = 0; done < total;) {
        const uint32_t n = total - done < DST_TILES ? total - done : DST_TILES;
        act.reserve_back(n);
        tile_regs_acquire();
        {
        ZKML_COUNT(n_g_mm);  // the selection matmuls: S per tile of the matrix of windows
        reconfig_int8_view(cv::c_prev, cv::c_g);
        matmul_init(cv::c_g, cv::c_prev);
        for (uint32_t i = 0; i < n; i++) {
            for (uint32_t s = 0; s < S; s++) {
                // (only the unpack RISC-V reads the table: which tiles; the other two only count)
                UNPACK(({
                    const uint32_t e = table[cv::table_first + (tap * rows + m) * S + s];
                    llk_unpack_AB_matmul(cv::c_g, cv::c_prev, cv::entry_g(e), t * piece_rows + cv::entry_src(e));
                }));
                MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(i)));
            }
            if (++m == rows) {
                m = 0;
                if (++t == ct) {
                    t = 0;
                    tap++;
                }
            }
        }
        }
#ifdef ZKML_GATHER_SFPU_BYTES
        {
            ZKML_COUNT(n_g_rq);  // the accumulators back to bytes
            MATH((zkml::sfpu::requant_init<false>()));
            for (uint32_t i = 0; i < n; i++) {
                MATH((zkml::sfpu::requant_tile<false>(i)));
            }
        }
#endif
        tile_regs_commit();
        {
            ZKML_COUNT(n_g_pack);
            tile_regs_wait();
            for (uint32_t i = 0; i < n; i++) {
                pack_tile(i, cv::c_act);
            }
            tile_regs_release();
        }
        act.push_back(n);
        done += n;
    }
    prev.pop_front(CAP_PREV);
    tab.pop_front(CAP_TAB);
    push_padding(cv::c_act, CAP_ACT - total);
}

// x [rows, Kt] (the band) times the columns of a chunk of w [Kt, n], in column-major tile order, into the ring `c_acc`; the start
// value of every accumulator tile is the bias, plus what a skip connection adds.
template <bool relu>
ALWI void matmul_piece(uint32_t rows, uint32_t Kt, uint32_t n_cols, const AccInit& init) {
    const uint32_t cb_a = cv::c_act, cb_b = cv::c_qw, cb_acc = cv::c_acc;
    CircularBuffer acc(cb_acc);
    reconfig_int8_view(cb_b, cb_a);  // srcA = b (w), srcB = a (x)
    pack_reconfig_data_format(cb_acc);
    MATH(zkml::sfpu::absmax_init());
    matmul_init(cb_a, cb_b);
    const uint32_t out_tiles = rows * n_cols;
    for (uint32_t o0 = 0; o0 < out_tiles; o0 += cv::acc_block) {
        const uint32_t n = out_tiles - o0 < cv::acc_block ? out_tiles - o0 : cv::acc_block;
        acc.reserve_back(cv::acc_block);
        tile_regs_acquire();
        const uint32_t n0 = o0 / rows, m0 = o0 - n0 * rows;
        {
            ZKML_COUNT(n_m_init);
            acc_init_block<false>(init, o0, n, [&](uint32_t i) { return (o0 + i) / rows; });
        }
        {
            ZKML_COUNT(n_m_mm);
            reconfig_int8_view(cb_b, cb_a);
            matmul_init(cb_a, cb_b);
            for (uint32_t kt = 0; kt < Kt; kt++) {
                uint32_t m = m0, c = n0;
                for (uint32_t i = 0; i < n; i++) {
                    matmul_tiles(cb_a, cb_b, kt * rows + m, kt * n_cols + c, i);
                    if (++m == rows) {
                        m = 0;
                        c++;
                    }
                }
            }
        }
        {
            ZKML_COUNT(n_m_abs);
            for (uint32_t i = 0; i < n; i++) {
                MATH((zkml::sfpu::acc_absmax_tile<relu>(i)));
            }
        }
        tile_regs_commit();
        {
            ZKML_COUNT(n_m_pack);
            tile_regs_wait();
            for (uint32_t i = 0; i < n; i++) {
                pack_tile(i, cb_acc);
            }
            tile_regs_release();
        }
        acc.push_back(cv::acc_block);  // (whole blocks: the ring stays aligned; the writer leaves the page of an odd block out)
    }
}

// The requantization of `tiles` accumulator tiles from the ring `c_accr` into the ring `c_own`, with the shift in LReg7.
template <bool relu>
ALWI void requant_piece(uint32_t tiles) {
    CircularBuffer in(cv::c_accr), out(cv::c_own);
    for (uint32_t done = 0; done < tiles; done += cv::requant_block) {
        const uint32_t n = tiles - done < cv::requant_block ? tiles - done : cv::requant_block;
        {
            ZKML_COUNT(n_r_wait);  // the reader: the accumulators from DRAM; the writer: room for the bytes
            in.wait_front(cv::requant_block);
            out.reserve_back(cv::requant_block);
        }
        tile_regs_acquire();
        {
            ZKML_COUNT(n_r_rq);
            for (uint32_t i = 0; i < n; i++) {
                copy_tile(cv::c_accr, i, i);
            }
            for (uint32_t i = 0; i < n; i++) {
                MATH((zkml::sfpu::requant_tile<relu>(i)));
            }
        }
        tile_regs_commit();
        ZKML_COUNT(n_r_pack);
        tile_regs_wait();
        for (uint32_t i = 0; i < n; i++) {
            pack_tile(i, cv::c_own);
        }
        tile_regs_release();
        // a table activation: every byte of the block is replaced by its table entry, a third of the block on each of the three
        // RISC-Vs (act_lut.hpp, as in the requantization of execute_network); nothing without a table
        PACK((zkml::act::apply(cv::c_own, n)));
        UNPACK((zkml::act::apply_peer(n, 1)));
        MATH((zkml::act::apply_peer(n, 2)));
        out.push_back(cv::requant_block);
        in.pop_front(cv::requant_block);
    }
}

ALWI void run_layer(uint32_t l, uint32_t args, bool last, uint32_t col, uint32_t lut_base) {
    const uint32_t word = get_arg_val<uint32_t>(args), piece = get_arg_val<uint32_t>(args + 2), window = get_arg_val<uint32_t>(args + 3);
    const uint32_t scales = get_arg_val<uint32_t>(args + 4), real = cv::real_tiles(get_arg_val<uint32_t>(args + 5));
    const uint32_t activation = cv::real_activation(get_arg_val<uint32_t>(args + 5));
    const uint32_t mt = cv::layer_mt(word), Kt = cv::layer_kt(word), nt = cv::layer_nt(word);
    const bool relu = cv::layer_relu(word);
    const uint32_t bm = cv::piece_bm(piece), nc = cv::piece_nc(piece), S = cv::piece_s(piece);
    const bool resident = cv::piece_resident(piece);
    const uint32_t taps = cv::window_taps(window), ct = cv::window_ct(window);
    const uint32_t bands = (mt + bm - 1) / bm, chunks = (nt + nc - 1) / nc;
    const bool skip = cv::scale_skip(scales) != 0;
    {
        const int32_t kw = static_cast<int32_t>(get_arg_val<uint32_t>(args + 1));
        // the exponent of what the layer reads, of its weights, and of what its skip connection adds (act_lut.hpp: `state.e` is the
        // exponent of the input until `select`, `slot_e[0]` that of skip slot a)
        PACK(({
            zkml::act::state.e = scale_of[cv::scale_input(scales)];
            zkml::act::state.kw = kw;
            if (skip) {
                zkml::act::state.slot_e[0] = scale_of[cv::scale_skip(scales) - 1];
            }
        }));
        if (skip) {
            PACK((zkml::act::skip_shift_to_math(net::skip_slot_a)));
            MATH((acc_init_shift = ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)));
        }
    }
    const AccInit init{skip ? net::skip_slot_a : net::skip_none, cv::c_skip, 0, true, net::c_bias, cv::c_bf, CAP_BF};
    for (uint32_t band = 0; band < bands; band++) {
        const uint32_t rows = mt - band * bm < bm ? mt - band * bm : bm;
        gather(rows, taps, ct, S);
        CircularBuffer(cv::c_act).wait_front(CAP_ACT);
        for (uint32_t chunk = 0; chunk < chunks; chunk++) {
            const uint32_t n_cols = nt - chunk * nc < nc ? nt - chunk * nc : nc;
            const bool fresh = !resident || band == 0;  // the weights and the bias of the chunk arrive now
            if (fresh) {
                ZKML_COUNT(n_m_wait);
                CircularBuffer(cv::c_bf).wait_front(CAP_BF);
                PACK((wait_bias_floats()));
                PACK((zkml::act::quantize_bias<true>(cv::c_bf, 0, n_cols, net::c_bias, CAP_BIAS)));
                CircularBuffer(net::c_bias).wait_front(1);  // pushed whole: the floats have been read
                CircularBuffer(cv::c_bf).pop_front(CAP_BF);
                CircularBuffer(cv::c_qw).wait_front(CAP_QW);
            }
            if (skip) {
                CircularBuffer(cv::c_skip).wait_front(CAP_SKIP);
            }
            {
                ZKML_COUNT(n_matmul);
                if (relu) {
                    matmul_piece<true>(rows, Kt, n_cols, init);
                } else {
                    matmul_piece<false>(rows, Kt, n_cols, init);
                }
            }
            // the local scaler of these accumulators, to the writer
            {
                ZKML_COUNT(n_m_scaler);
                pack_requant_scaler_rt<false, true, 7>(cv::c_acc, cv::c_scale_out);
                CircularBuffer(cv::c_scale_out).push_back(1);
            }
            if (skip) {
                CircularBuffer(cv::c_skip).pop_front(CAP_SKIP);
            }
            if (!resident || band + 1 == bands) {
                CircularBuffer(cv::c_qw).pop_front(CAP_QW);
                CircularBuffer(net::c_bias).pop_front(CAP_BIAS);
            }
        }
        CircularBuffer(cv::c_act).pop_front(CAP_ACT);
    }
    {
        DeviceZoneScopedN("REQUANT");
        {
            ZKML_COUNT(n_r_scaler);  // the writer: the scaler the cores of the row agreed on
            load_global_scaler();
        }
        PACK(({
            // the table of the layer's activation at the exponent of its requantized values, and the exponent of its output
            zkml::act::select(
                lut_base, net::activation_tables_of(activation), activation, false, net::lut_e_min, net::no_lut, net::lut_bytes_of(false),
                net::activation_keeps_zero(activation));
            scale_of[1 + l] = static_cast<int16_t>(zkml::act::state.e);
        }));
        if (!last) {
            PACK((zkml::act::apply_begin()));  // the table (or none) to the other two RISC-Vs
            UNPACK((zkml::act::apply_peer_begin()));
            MATH((zkml::act::apply_peer_begin()));
            reconfig_data_format_srca(cv::c_accr);
            MATH((zkml::sfpu::requant_init<true>()));  // (the constants of the ReLU and of the plain requantizer are the same)
            copy_init(cv::c_accr);
            pack_reconfig_data_format(cv::c_own);
            const uint32_t c0 = col * nt;
            for (uint32_t band = 0; band < bands; band++) {
                const uint32_t rows = mt - band * bm < bm ? mt - band * bm : bm;
                for (uint32_t chunk = 0; chunk < chunks; chunk++) {
                    const uint32_t n_cols = nt - chunk * nc < nc ? nt - chunk * nc : nc;
                    const uint32_t first = c0 + chunk * nc, mine = first < real ? (real - first < n_cols ? real - first : n_cols) : 0;
                    if (relu) {
                        requant_piece<true>(mine * rows);
                    } else {
                        requant_piece<false>(mine * rows);
                    }
                }
            }
        }
    }
}

void kernel_main() {
    const uint32_t L = get_arg_val<uint32_t>(0);
    const uint32_t col = get_arg_val<uint32_t>(1);
    zkml::hw_startup(cv::c_prev, cv::c_own);
    PACK(({
        zkml::act::begin(cv::c_lut, LUT_TILES);
        scale_of[0] = static_cast<int16_t>(static_cast<int32_t>(get_arg_val<uint32_t>(2)));
    }));
    CircularBuffer(cv::c_one).wait_front(1);
    if constexpr (G_TILES != 0) {
        CircularBuffer(cv::c_g).wait_front(G_TILES);
    }
    // (where the tables of a layer are in the bank follows from the activations, as in execute_network: `LutCursor`)
    net::LutCursor lut_cursor;
    lut_cursor.reset();
    for (uint32_t l = 0; l < L; l++) {
        const uint32_t args = cv::compute_fixed_args + cv::compute_layer_args * l;
        run_layer(l, args, l + 1 == L, col, lut_cursor.next(cv::real_activation(get_arg_val<uint32_t>(args + 5))));
    }
    ZKML_COUNT_EMIT("N_GATHER", n_gather);
    ZKML_COUNT_EMIT("N_MATMUL", n_matmul);
    ZKML_COUNT_EMIT("N_G_WAIT", n_g_wait);
    ZKML_COUNT_EMIT("N_G_MM", n_g_mm);
    ZKML_COUNT_EMIT("N_G_RQ", n_g_rq);
    ZKML_COUNT_EMIT("N_G_PACK", n_g_pack);
    ZKML_COUNT_EMIT("N_M_WAIT", n_m_wait);
    ZKML_COUNT_EMIT("N_M_INIT", n_m_init);
    ZKML_COUNT_EMIT("N_M_MM", n_m_mm);
    ZKML_COUNT_EMIT("N_M_ABS", n_m_abs);
    ZKML_COUNT_EMIT("N_M_PACK", n_m_pack);
    ZKML_COUNT_EMIT("N_M_SCALER", n_m_scaler);
    ZKML_COUNT_EMIT("N_R_SCALER", n_r_scaler);
    ZKML_COUNT_EMIT("N_R_WAIT", n_r_wait);
    ZKML_COUNT_EMIT("N_R_RQ", n_r_rq);
    ZKML_COUNT_EMIT("N_R_PACK", n_r_pack);
}
