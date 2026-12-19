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
#include "device/operations/conv_view_execution/device/view_layout.hpp"
#include "device/operations/network_execution/device/network_layout.hpp"

// clang-format off
/**
 * @brief The compute kernel of one core of execute_conv_view (view_layout.hpp): a network of convolutions, max poolings and fully
 *        connected layers in one launch; a layer reads its windows in place. The same kernel runs on every core.
 *
 * Per layer, if the core has tile rows and tile columns of it: the bias of its columns (the pack RISC-V quantizes the floats at
 * the exponent of the accumulator), then for every band of its tile rows, every tile row and every tile column ONE output tile:
 *   - its start value, the bias;
 *   - for every tap and tile of channels a matmul of 32 rows of the map (unpacker 1, tileize mode: `view_unpack`) with a tile of
 *     the weights, into the int32 accumulator;
 *   - the largest accumulator of the rows that are outputs (the mask of the tile row) into LReg7;
 *   - the accumulators, to the writer (`c_acc`).
 * Then the local scaler of the core, to the writer. With the scaler all the cores agreed on (`c_gscale`), not for the last
 * layer: the requantization of the accumulators the reader brings back from DRAM (`c_accr`) into `c_own`.
 *
 * A skip connection: the start value of a tile is the tile of the added values the reader made (`c_skip`), shifted to the
 * exponent of the accumulator, plus the bias. A table activation: the requantized bytes are replaced by their table entries, by
 * the three RISC-Vs, as in execute_conv_network.
 *
 * **Compile-time args**: `[0]` the pages of `c_x`, `[1]` the tiles of `c_qw`, `[2]` the tiles of `c_bf` and of the bias, `[3]` the
 * tiles of the tables of the activations.
 * **Runtime args**: view_layout.hpp, "the compute kernel".
 * @pre fp32_dest_acc_en, HiFi4, `UnpackToDestFp32` for `c_acc`, `c_accr`, `c_gscale`, `c_mask` and the bias.
 */
// clang-format on

using namespace zkml::stages;
namespace net = zkml::network;
namespace cv = zkml::network::cv;
namespace vw = zkml::network::vw;

constexpr uint32_t CAP_X = get_compile_time_arg_val(0);
constexpr uint32_t CAP_QW = get_compile_time_arg_val(1);
constexpr uint32_t CAP_NC = get_compile_time_arg_val(2);
constexpr uint32_t LUT_TILES = get_compile_time_arg_val(3);  // the tables of the table activations (0: none)
constexpr uint32_t MAX_SCALES = 256;  // the host takes at most 250 layers (the data of a RISC-V is 1.7 KB)
constexpr uint32_t dst_acc = 0, dst_mask = 1;  // DST: the accumulator tile, the mask of its tile row (the bias: sfpu_bias_tile)

#ifdef TRISC_PACK
static int16_t scale_of[MAX_SCALES];  // the exponent of the input of the network ([0]) and of the output of every layer
static uint16_t bias_floats_seen = 0;  // the pages of c_bf this RISC-V has waited for (the reader pushes CAP_NC a layer)

// Until the reader has pushed the floats of the bias of the layer (`llk_wait_tiles` is the unpack RISC-V's).
inline void wait_bias_floats() {
    volatile tt_l1_ptr uint32_t* received = get_cb_tiles_received_ptr(vw::c_bf);
    while (static_cast<uint16_t>(static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(received))) - bias_floats_seen) < CAP_NC) {
    }
    bias_floats_seen = static_cast<uint16_t>(bias_floats_seen + CAP_NC);
}
#endif

// The cycles of the steps of a layer over the whole program (conv_profile.hpp).
ZKML_COUNTER(n_wait);    // for the reader: the bias, the weights, the rows of the map, the masks
ZKML_COUNTER(n_init);    // the start values and the mask
ZKML_COUNTER(n_mm);      // the products
ZKML_COUNTER(n_abs);     // the largest accumulator
ZKML_COUNTER(n_pack);    // the accumulators to the writer
ZKML_COUNTER(n_scaler);  // the local scaler; the wait for the agreed one
ZKML_COUNTER(n_rq);      // the requantization (with its waits for the reader and the writer)

#ifdef TRISC_UNPACK
using namespace ckernel;
using namespace ckernel::unpacker;

static uint32_t view_saved[2];  // the tile descriptor of unpacker 1 as the program found it
static bool view_is_saved = false;

// Unpacker 1 into its tileize mode: a face is 16 rows of 16 datums, a row every `stride16 * 16` bytes (UNPACR in the ISA
// documentation, `DiscontiguousInputRows`; benchmarks/conv_view).
inline void view_init(uint32_t stride16) {
    if (!view_is_saved) {
        volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
        view_saved[0] = cfg[THCON_SEC1_REG0_TileDescriptor_ADDR32];
        view_saved[1] = cfg[THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1];
        view_is_saved = true;
    }
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);  // the unpackers have finished what was asked of them
    // the tile descriptor: X dim 16 (so Z = 1 is the next 16 datums of a row: the right face), Y dim 1
    cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32, 16, 0xffff0000>(16);
    cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1, 0, 0x0000ffff>(1);
    cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1, 16, 0xffff0000>(4);
    TTI_SETADCXX(p_setadc::UNP_B, 16 * 16 - 1, 0x0);  // 256 datums per UNPACR: a face
    cfg_reg_rmw_tensix<THCON_SEC1_REG2_Tileize_mode_RMW>(1);
    cfg_reg_rmw_tensix<THCON_SEC1_REG2_Shift_amount_cntx0_ADDR32, 16, 0x0fff0000>(stride16);  // 12 bits
    // from the top faces to the bottom ones: 16 rows on, less the 32 datums that Z = 2 adds
    const uint32_t down = stride16 * 16 - 2;
    TT_SETDMAREG(0, LOWER_HALFWORD(down), 0, LO_16(p_gpr_unpack::TMP0));
    TT_SETDMAREG(0, UPPER_HALFWORD(down), 0, HI_16(p_gpr_unpack::TMP0));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TTI_WRCFG(p_gpr_unpack::TMP0, p_cfg::WRCFG_32b, SCRATCH_SEC0_val_ADDR32);
}

// Unpacker 1 as the program found it (the next program configures its unpackers itself; this is so that nothing of the mode is left).
inline void view_done() {
    if (view_is_saved) {
        cfg_reg_rmw_tensix<THCON_SEC1_REG2_Tileize_mode_RMW>(0);
        cfg_reg_rmw_tensix<THCON_SEC1_REG2_Shift_amount_cntx0_ADDR32, 16, 0x0fff0000>(0);
        cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32, 16, 0xffff0000>(view_saved[0] >> 16);
        cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1, 0, 0x0000ffff>(view_saved[1] & 0xffff);
        cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1, 16, 0xffff0000>(view_saved[1] >> 16);
    }
}

// SrcA: the tile of weights at `a` (one UNPACR). SrcB: the rows of the map from `b` on (four faces; `rows`: how many of the
// 32 exist, the others keep what SrcB had). Addresses in units of 16 bytes, as a buffer has them, less 1.
inline void view_unpack(uint32_t a, uint32_t b, uint32_t rows) {
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b1111);
    wait_for_next_context(2);
    if (0 == unp_cfg_context) {
        cfg[THCON_SEC0_REG3_Base_address_ADDR32] = a;
        cfg[THCON_SEC1_REG3_Base_address_ADDR32] = b;
    } else {
        cfg[THCON_SEC0_REG3_Base_cntx1_address_ADDR32] = a;
        cfg[THCON_SEC1_REG3_Base_cntx1_address_ADDR32] = b;
    }
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    if (rows == 32) {
        TTI_UNPACR(SrcB, 0b00010001 /*Ch0.Z+=1, Ch1.Z+=1*/, 0, 0, 0, 1, 0 /*no Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_UNPACR(SrcB, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        if (0 == unp_cfg_context) {
            TTI_CFGSHIFTMASK(1, 0b011, 32 - 1, 0, 0b11, THCON_SEC1_REG3_Base_address_ADDR32);
        } else {
            TTI_CFGSHIFTMASK(1, 0b011, 32 - 1, 0, 0b11, THCON_SEC1_REG3_Base_cntx1_address_ADDR32);
        }
        TTI_NOP;
        TTI_UNPACR(SrcB, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_UNPACR(SrcB, 0b00010001, 0, 0, 0, 1, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    } else {
        // a tile row of which only the first `rows` rows exist: nothing behind them is read
        const uint32_t top = rows < 16 ? rows : 16, bottom = rows - top;
        TT_SETADCXX(p_setadc::UNP_B, top * 16 - 1, 0x0);
        TTI_UNPACR(SrcB, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        if (bottom == 0) {
            TTI_UNPACR(SrcB, 0b00010001, 0, 0, 0, 1, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        } else {
            TTI_UNPACR(SrcB, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            if (0 == unp_cfg_context) {
                TTI_CFGSHIFTMASK(1, 0b011, 32 - 1, 0, 0b11, THCON_SEC1_REG3_Base_address_ADDR32);
            } else {
                TTI_CFGSHIFTMASK(1, 0b011, 32 - 1, 0, 0b11, THCON_SEC1_REG3_Base_cntx1_address_ADDR32);
            }
            TTI_NOP;
            TT_SETADCXX(p_setadc::UNP_B, bottom * 16 - 1, 0x0);
            TTI_UNPACR(SrcB, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            TTI_UNPACR(SrcB, 0b00010001, 0, 0, 0, 1, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        }
        TTI_SETADCXX(p_setadc::UNP_B, 16 * 16 - 1, 0x0);
    }
    TTI_UNPACR(SrcA, 0, 0, 0, 0, 1, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
#endif

#ifdef TRISC_MATH
// The largest magnitude of the accumulators of DST tile `dst_acc` whose row is an output, folded into LReg7: as
// zkml::sfpu::acc_absmax_face, with the mask of the tile row (DST tile `dst_mask`: 0x7fffffff or 0 in every element of a row)
// in the place of the constant that clears the sign.
inline void acc_absmax_masked_face() {
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32_2S_COMP, ADDR_MOD_7, 2 * d);
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::INT32_2S_COMP, ADDR_MOD_7, 64 * (dst_mask - dst_acc) + 2 * d);
        TTI_SFPAND(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPSWAP(0, p_sfpu::LREG0, zkml::sfpu::SCALE_LREG_ID, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);
    }
}
inline void acc_absmax_masked_tile() { _llk_math_eltwise_unary_sfpu_params_(acc_absmax_masked_face, dst_acc, VectorMode::RC); }
#endif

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

// The scaler the cores agreed on, from the writer (execute_network_multi_core.cpp, `load_global_scaler`).
ALWI void load_global_scaler() {
    CircularBuffer g(vw::c_gscale);
    g.wait_front(1);
    shift_from(vw::c_gscale);
    PACK((zkml::act::note_global_scaler(vw::c_gscale)));  // after the release: see note_global_scaler
    g.pop_front(1);
}

// The requantization of `tiles` accumulator tiles from the ring `c_accr` into the ring `c_own`, with the shift in LReg7.
template <bool relu>
ALWI void requant_piece(uint32_t tiles) {
    CircularBuffer in(vw::c_accr), out(vw::c_own);
    for (uint32_t done = 0; done < tiles; done += vw::requant_block) {
        const uint32_t n = tiles - done < vw::requant_block ? tiles - done : vw::requant_block;
        in.wait_front(vw::requant_block);
        out.reserve_back(vw::requant_block);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; i++) {
            copy_tile(vw::c_accr, i, i);
        }
        for (uint32_t i = 0; i < n; i++) {
            MATH((zkml::sfpu::requant_tile<relu>(i)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; i++) {
            pack_tile(i, vw::c_own);
        }
        tile_regs_release();
        // a table activation: every byte of the block is replaced by its table entry, a third of the block on each of the three
        // RISC-Vs (act_lut.hpp); nothing without a table
        PACK((zkml::act::apply(vw::c_own, n)));
        UNPACK((zkml::act::apply_peer(n, 1)));
        MATH((zkml::act::apply_peer(n, 2)));
        out.push_back(vw::requant_block);
        in.pop_front(vw::requant_block);
    }
}

ALWI void run_layer(uint32_t l, uint32_t args, bool last, uint32_t lut_base) {
    const uint32_t geo = get_arg_val<uint32_t>(args), pw = get_arg_val<uint32_t>(args + 2), row = get_arg_val<uint32_t>(args + 3);
    const uint32_t scales = get_arg_val<uint32_t>(args + 4), real = cv::real_tiles(get_arg_val<uint32_t>(args + 5));
    const uint32_t activation = cv::real_activation(get_arg_val<uint32_t>(args + 5));
    const uint32_t rows_w = get_arg_val<uint32_t>(args + 6), cols_w = get_arg_val<uint32_t>(args + 7);
    const uint32_t KW = vw::geo_kw(geo), KH = vw::geo_kh(geo), ct = vw::geo_ct(geo);
    const bool relu = vw::geo_relu(geo);
    const uint32_t cb16 = vw::row_cb16(row), S = vw::row_s(row);
    const uint32_t mt = vw::rows_mt(rows_w), bm = vw::rows_bm(rows_w), last_rows = vw::rows_last(rows_w);
    const uint32_t nc = vw::cols_nc(cols_w), n0 = vw::cols_n0(cols_w), off16 = vw::cols_off16(cols_w);
    const uint32_t taps = KW * KH, chunk = get_arg_val<uint32_t>(args + 8);
    const bool skip = cv::scale_skip(scales) != 0;
    const uint32_t plane_w = get_arg_val<uint32_t>(args + 9);
    const uint32_t planes = vw::plane_count(plane_w), seg16 = vw::plane_seg_pages(plane_w) * 64;  // (a plane of a band, in units of 16 bytes)
    const bool depthwise = vw::plane_depthwise(plane_w);
    const uint32_t inset = vw::plane_inset(plane_w);  // the padding of the map that the layer does not have
    const uint32_t cts = depthwise ? 1 : ct;  // the tiles of channels of a position of the window that give a product
    {
        const int32_t kw = static_cast<int32_t>(get_arg_val<uint32_t>(args + 1));
        // the exponent of what the layer reads and of its weights (act_lut.hpp: `state.e` is the exponent of the input until `select`)
        PACK(({
            zkml::act::state.e = scale_of[cv::scale_input(scales)];
            zkml::act::state.kw = kw;
            if (skip) {
                zkml::act::state.slot_e[0] = scale_of[cv::scale_skip(scales) - 1];
            }
        }));
        if (skip) {
            // the shift of the added values to the exponent of the accumulator, from the pack RISC-V to the math RISC-V
            PACK((zkml::act::skip_shift_to_math(net::skip_slot_a)));
            MATH((acc_init_shift = ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)));
        }
    }
    if (mt != 0 && nc != 0) {
        {
            ZKML_COUNT(n_wait);
            CircularBuffer(vw::c_bf).wait_front(CAP_NC);
            // `wait_front` is a wait of the unpack RISC-V alone; the pack RISC-V, which reads the floats, waits for them
            // itself. (Without: the bias was quantized from the floats an earlier layer had left in the buffer; seen on the
            // device, the first tile of a layer started from the bias of the last layer of the run before.)
            PACK((wait_bias_floats()));
            PACK((zkml::act::quantize_bias<true>(vw::c_bf, 0, nc, net::c_bias, CAP_NC)));
            CircularBuffer(net::c_bias).wait_front(1);  // pushed whole: the floats have been read
            CircularBuffer(vw::c_bf).pop_front(CAP_NC);
        }
        pack_reconfig_data_format(vw::c_acc);
        MATH(zkml::sfpu::absmax_init());
        CircularBuffer acc(vw::c_acc), x(vw::c_x), mask(vw::c_mask);
        for (uint32_t q0 = 0; q0 < nc; q0 += chunk) {
        const uint32_t ncc = nc - q0 < chunk ? nc - q0 : chunk;  // the tile columns of the chunk: their weights are in c_qw
        {
            ZKML_COUNT(n_wait);
            CircularBuffer(vw::c_qw).wait_front(CAP_QW);
        }
        for (uint32_t m0 = 0; m0 < mt; m0 += bm) {
            const uint32_t band = mt - m0 < bm ? mt - m0 : bm;
            {
                ZKML_COUNT(n_wait);
                x.wait_front(CAP_X);
            }
            for (uint32_t m = 0; m < band; m++) {
                const uint32_t rows = m0 + m + 1 == mt ? last_rows : 32;  // of the tile row: those that exist
                {
                    ZKML_COUNT(n_wait);
                    mask.wait_front(1);
                }
                for (uint32_t n = q0; n < q0 + ncc; n++) {
                    acc.reserve_back(1);
                    tile_regs_acquire();
                    {
                        ZKML_COUNT(n_init);
                        // the start value: what a skip connection adds (the tile the reader made for this accumulator tile),
                        // plus the bias of the column (in a DST tile of its own: layer_stages.hpp, `acc_init_block`); and the
                        // mask of the tile row, for the sweep behind the products
                        MATH(({
                            ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>();
                            zkml::sfpu::acc_init_constants<false>();
                        }));
                        if (skip) {
                            constexpr uint32_t i8 = static_cast<uint32_t>(DataFormat::Int8);
                            {
                                ZKML_COUNT(n_wait);
                                CircularBuffer(vw::c_skip).wait_front(1);
                            }
                            reconfig_srca_view(vw::c_skip, i8);
                            copy_init_as(vw::c_skip, i8);
                            copy_tile_as(vw::c_skip, 0, dst_acc, i8);
                        }
                        reconfig_data_format_srca(net::c_bias);
                        copy_init(net::c_bias);
                        copy_tile(vw::c_mask, 0, dst_mask);
                        copy_tile(net::c_bias, n, zkml::sfpu_bias_tile);
                        MATH((zkml::sfpu::acc_init_tile<false>(dst_acc, skip, true, acc_init_shift)));
                        if (skip) {
                            CircularBuffer(vw::c_skip).pop_front(1);
                        }
                    }
                    {
                        ZKML_COUNT(n_mm);
                        reconfig_int8_view(vw::c_qw, vw::c_x);  // srcA = the weights, srcB = the map
                        matmul_init(vw::c_x, vw::c_qw);
                        UNPACK((view_init(S * cb16)));
                        for (uint32_t t = 0; t < taps; t++) {
                            for (uint32_t c = 0; c < cts; c++) {
                                UNPACK(({
                                    const uint32_t a = get_local_cb_interface(vw::c_qw).fifo_rd_ptr - 1 + ((t * cts + c) * ncc + n - q0) * get_local_cb_interface(vw::c_qw).fifo_page_size;
                                    // the row of the band's piece of the plane of the map that has the line of the window
                                    const uint32_t ky = t / KW + inset;
                                    const uint32_t from = 32 * m * S + (ky / planes) * pw + t % KW + inset;
                                    const uint32_t channels = depthwise ? n0 + n : c;  // the tile of channels
                                    const uint32_t b = get_local_cb_interface(vw::c_x).fifo_rd_ptr - 1 + off16 + (ky % planes) * seg16 + from * cb16 + 2 * channels;
                                    view_unpack(a, b, rows);
                                }));
                                MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(dst_acc)));
                            }
                        }
                    }
                    {
                        ZKML_COUNT(n_abs);
                        MATH((acc_absmax_masked_tile()));
                    }
                    tile_regs_commit();
                    {
                        ZKML_COUNT(n_pack);
                        tile_regs_wait();
                        pack_tile(dst_acc, vw::c_acc);
                        tile_regs_release();
                    }
                    acc.push_back(1);
                }
                mask.pop_front(1);
            }
            x.pop_front(CAP_X);
        }
        CircularBuffer(vw::c_qw).pop_front(CAP_QW);
        }
        {
            // the local scaler of these accumulators, to the writer
            ZKML_COUNT(n_scaler);
            pack_requant_scaler_rt<false, true, 7>(vw::c_acc, vw::c_scale_out);
            CircularBuffer(vw::c_scale_out).push_back(1);
        }
        CircularBuffer(net::c_bias).pop_front(CAP_NC);
    }
    {
        {
            ZKML_COUNT(n_scaler);
            load_global_scaler();
        }
        PACK(({
            // the exponent of the output of the layer (and, in execute_conv_network, the table of its activation)
            zkml::act::select(
                lut_base, net::activation_tables_of(activation), activation, false, net::lut_e_min, net::no_lut, net::lut_bytes_of(false),
                net::activation_keeps_zero(activation));
            scale_of[1 + l] = static_cast<int16_t>(zkml::act::state.e);
        }));
        if (!last && mt != 0 && nc != 0) {
            ZKML_COUNT(n_rq);
            PACK((zkml::act::apply_begin()));
            UNPACK((zkml::act::apply_peer_begin()));
            MATH((zkml::act::apply_peer_begin()));
            reconfig_data_format_srca(vw::c_accr);
            MATH((zkml::sfpu::requant_init<true>()));  // (the constants of the ReLU and of the plain requantizer are the same)
            copy_init(vw::c_accr);
            pack_reconfig_data_format(vw::c_own);
            // the columns that are not padding, a tile row after the other
            const uint32_t mine = n0 < real ? (real - n0 < nc ? real - n0 : nc) : 0;
            if (relu) {
                requant_piece<true>(mine * mt);
            } else {
                requant_piece<false>(mine * mt);
            }
        }
    }
}

void kernel_main() {
    const uint32_t L = get_arg_val<uint32_t>(0);
    zkml::hw_startup(vw::c_x, vw::c_own);
    PACK(({
        zkml::act::begin(cv::c_lut, LUT_TILES);
        scale_of[0] = static_cast<int16_t>(static_cast<int32_t>(get_arg_val<uint32_t>(1)));
    }));
    net::LutCursor lut_cursor;
    lut_cursor.reset();
    for (uint32_t l = 0; l < L; l++) {
        const uint32_t args = vw::compute_fixed_args + vw::compute_layer_args * l;
        run_layer(l, args, l + 1 == L, lut_cursor.next(cv::real_activation(get_arg_val<uint32_t>(args + 5))));
    }
    UNPACK((view_done()));
    ZKML_COUNT_EMIT("V_WAIT", n_wait);
    ZKML_COUNT_EMIT("V_INIT", n_init);
    ZKML_COUNT_EMIT("V_MM", n_mm);
    ZKML_COUNT_EMIT("V_ABS", n_abs);
    ZKML_COUNT_EMIT("V_PACK", n_pack);
    ZKML_COUNT_EMIT("V_SCALER", n_scaler);
    ZKML_COUNT_EMIT("V_RQ", n_rq);
}
