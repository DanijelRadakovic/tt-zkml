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
#include "device/operations/network_execution/device/network_layout.hpp"

// clang-format off
/**
 * @brief The compute kernel of one core of execute_conv_network (conv_layout.hpp): a network of convolutions, max poolings and fully
 *        connected layers in one launch. The same kernel runs on every core of the row.
 *
 * Per layer, with the stages of layer_stages.hpp:
 *   1. the input: layer 0 quantizes the floats of `c_x` (the host's matrix of windows) into `c_act`; every other layer GATHERS it from
 *      `c_prev`, the output of the layer in front (all its columns: the writers of the row have sent them). A tile of `c_act` is
 *      `sum_s G_s @ prev_s` for the selection tiles `G_s` of the table of the layer: an int8 matmul whose result, one input byte per
 *      element, goes through the requantizer with the scaler 2^0 (which turns the accumulator into a byte) and is packed.
 *   2. the bias: the pack RISC-V quantizes its floats at the exponent of the accumulator (`quantize_bias`).
 *   3. the matmul of `c_act` with the core's columns of the quantized weights into `c_acc`, the bias its start value.
 *   4. the requantization: the local scaler to the writer, the scaler the row agrees on back from it, the bytes into `c_own` (not for the
 *      last layer: the host requantizes its accumulators).
 *
 * **Compile-time args**: `[0]` tiles of x, `[1]` selection tiles, `[2]` CAP_QW, `[3]` CAP_ACC, `[4]` CAP_ACT, `[5]` CAP_PREV, `[6]` CAP_BF,
 * `[7]` CAP_BIAS, `[8]` CAP_OWN, `[9]` cores.
 * **Runtime args**: conv_layout.hpp, "the compute kernel".
 * @pre fp32_dest_acc_en, HiFi4, `UnpackToDestFp32` for `c_x`, `c_acc`, `c_gscale`, `c_one` and the bias.
 */
// clang-format on

using namespace zkml::stages;
namespace net = zkml::network;
namespace cv = zkml::network::cv;

constexpr uint32_t X_TILES = get_compile_time_arg_val(0);
constexpr uint32_t G_TILES = get_compile_time_arg_val(1);
constexpr uint32_t CAP_QW = get_compile_time_arg_val(2);
constexpr uint32_t CAP_ACC = get_compile_time_arg_val(3);
constexpr uint32_t CAP_ACT = get_compile_time_arg_val(4);
constexpr uint32_t CAP_PREV = get_compile_time_arg_val(5);
constexpr uint32_t CAP_BF = get_compile_time_arg_val(6);
constexpr uint32_t CAP_BIAS = get_compile_time_arg_val(7);
constexpr uint32_t CAP_OWN = get_compile_time_arg_val(8);
constexpr uint32_t C = get_compile_time_arg_val(9);
constexpr bool AGREE = C > 1;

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

// The input of layer l from the output of the layer in front (conv_layout.hpp, the table).
ALWI void gather(uint32_t mt, uint32_t args) {
    DeviceZoneScopedN("GATHER");
    const uint32_t word = get_arg_val<uint32_t>(args + 2);
    const uint32_t mtp = cv::gather_mtp(word), ct = cv::gather_ct(word), taps = cv::gather_taps(word);
    CircularBuffer prev(cv::c_prev), act(cv::c_act);
    prev.wait_front(CAP_PREV);
    shift_from(cv::c_one);  // LReg7: the requantizer leaves the bytes as they are
    pack_reconfig_data_format(cv::c_act);
    const uint32_t total = mt * ct * taps;
    uint32_t cursor = get_arg_val<uint32_t>(args + 3);  // the next entry of the table
    uint32_t tap_start = cursor;                         // the entries of the tile rows of this position of the window
    uint32_t t = 0, m = 0;                               // the channel tile and the tile row of the next tile
    for (uint32_t done = 0; done < total;) {
        const uint32_t n = total - done < DST_TILES ? total - done : DST_TILES;
        act.reserve_back(n);
        tile_regs_acquire();
        reconfig_int8_view(cv::c_prev, cv::c_g);
        matmul_init(cv::c_g, cv::c_prev);
        for (uint32_t i = 0; i < n; i++) {
            for (;;) {
                const uint32_t e = get_arg_val<uint32_t>(cursor++);
                matmul_tiles(cv::c_g, cv::c_prev, cv::entry_g(e), t * mtp + cv::entry_src(e), i);
                if ((e & cv::gather_last) != 0) {
                    break;
                }
            }
            if (++m == mt) {  // the next channel tile reads the same tiles of its own column; the next position has its own entries
                m = 0;
                if (++t == ct) {
                    t = 0;
                    tap_start = cursor;
                } else {
                    cursor = tap_start;
                }
            }
        }
        MATH((zkml::sfpu::requant_init<false>()));
        for (uint32_t i = 0; i < n; i++) {
            MATH((zkml::sfpu::requant_tile<false>(i)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; i++) {
            pack_tile(i, cv::c_act);
        }
        tile_regs_release();
        act.push_back(n);
        done += n;
    }
    prev.pop_front(CAP_PREV);
    push_padding(cv::c_act, CAP_ACT - total);
}

// The matmul of execute_network_multi_core.cpp with the tile rows of the layer: x [mt, Kt] times the core's columns of w [Kt, nt], in
// column-major tile order, the bias the start value of every accumulator tile.
template <bool relu>
ALWI void matmul_stage_cm(uint32_t mt, uint32_t Kt, uint32_t nt, const AccInit& init) {
    const uint32_t cb_a = cv::c_act, cb_b = cv::c_qw, cb_acc = cv::c_acc;
    CircularBuffer a(cb_a), b(cb_b), acc(cb_acc);
    a.wait_front(CAP_ACT);
    b.wait_front(CAP_QW);
    acc_init_begin(init);
    const uint32_t BLOCK = init.block();
    reconfig_int8_view(cb_b, cb_a);  // srcA = b (w), srcB = a (x)
    pack_reconfig_data_format(cb_acc);
    MATH(zkml::sfpu::absmax_init());
    matmul_init(cb_a, cb_b);
    const uint32_t out_tiles = mt * nt;
    for (uint32_t o0 = 0; o0 < out_tiles; o0 += BLOCK) {
        const uint32_t n = out_tiles - o0 < BLOCK ? out_tiles - o0 : BLOCK;
        acc.reserve_back(n);
        tile_regs_acquire();
        const uint32_t n0 = o0 / mt, m0 = o0 - n0 * mt;
        acc_init_block<false>(init, o0, n, [&](uint32_t i) { return (o0 + i) / mt; });
        reconfig_int8_view(cb_b, cb_a);
        matmul_init(cb_a, cb_b);
        for (uint32_t kt = 0; kt < Kt; kt++) {
            uint32_t m = m0, c = n0;
            for (uint32_t i = 0; i < n; i++) {
                matmul_tiles(cb_a, cb_b, kt * mt + m, kt * nt + c, i);
                if (++m == mt) {
                    m = 0;
                    c++;
                }
            }
        }
        for (uint32_t i = 0; i < n; i++) {
            MATH((zkml::sfpu::acc_absmax_tile<relu>(i)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; i++) {
            pack_tile(i, cb_acc);
        }
        tile_regs_release();
        acc.push_back(n);
    }
}

ALWI void run_layer(uint32_t l, uint32_t args, bool last) {
    const uint32_t word = get_arg_val<uint32_t>(args);
    const uint32_t mt = cv::layer_mt(word), Kt = cv::layer_kt(word), nt = cv::layer_nt(word);
    const bool relu = cv::layer_relu(word);
    if (l != 0) {
        gather(mt, args);
    }
    {
        DeviceZoneScopedN("BIAS");
        const int32_t kw = static_cast<int32_t>(get_arg_val<uint32_t>(args + 1));
        PACK((zkml::act::state.kw = kw));
        CircularBuffer(cv::c_bf).wait_front(CAP_BF);
        PACK((zkml::act::quantize_bias<true>(cv::c_bf, 0, nt, net::c_bias, CAP_BIAS)));
    }
    {
        DeviceZoneScopedN("MATMUL");
        const AccInit init{net::skip_none, 0, 0, true, net::c_bias, cv::c_bf, CAP_BF};
        if (relu) {
            matmul_stage_cm<true>(mt, Kt, nt, init);
        } else {
            matmul_stage_cm<false>(mt, Kt, nt, init);
        }
        CircularBuffer(net::c_bias).pop_front(CAP_BIAS);
        push_padding(cv::c_acc, CAP_ACC - mt * nt);
        CircularBuffer(cv::c_qw).pop_front(CAP_QW);
        CircularBuffer(cv::c_act).pop_front(CAP_ACT);
    }
    {
        DeviceZoneScopedN("REQUANT");
        rebase_front(cv::c_acc, l * CAP_ACC);  // the sweep waits for the pages of this layer, not of all layers so far
        pack_requant_scaler_rt<false, true, 7>(cv::c_acc, cv::c_scale_out);
        CircularBuffer(cv::c_scale_out).push_back(1);
        if constexpr (AGREE) {
            load_global_scaler();
        }
        PACK((zkml::act::select(net::no_lut, 0, false, false, 0, net::no_lut, net::lut_bytes_of(false), true)));
        if (!last) {
            if (relu) {
                quant_pass_rt<true, true, false, false, false, false>(cv::c_acc, cv::c_own, mt * nt, CAP_OWN);
            } else {
                quant_pass_rt<true, false, false, false, false, false>(cv::c_acc, cv::c_own, mt * nt, CAP_OWN);
            }
            push_padding(cv::c_own, CAP_OWN - mt * nt);
        }
    }
    CircularBuffer done(cv::c_done);
    done.reserve_back(1);
    done.push_back(1);
}

void kernel_main() {
    const uint32_t L = get_arg_val<uint32_t>(0);
    zkml::hw_startup(cv::c_x, cv::c_own);
    PACK((zkml::act::begin(0, 0)));
    CircularBuffer(cv::c_one).wait_front(1);
    if constexpr (G_TILES != 0) {
        CircularBuffer(cv::c_g).wait_front(G_TILES);
    }
    {
        DeviceZoneScopedN("QUANT_X");
        scale_pass_rt<true, 7>(cv::c_x, cv::c_scale_x, X_TILES);
        PACK((zkml::act::note_input()));
        quant_pass_rt<false, false, true, false, false, false>(cv::c_x, cv::c_act, X_TILES, CAP_ACT);
        push_padding(cv::c_act, CAP_ACT - X_TILES);
    }
    for (uint32_t l = 0; l < L; l++) {
        run_layer(l, cv::compute_fixed_args + cv::compute_layer_args * l, l + 1 == L);
    }
}
