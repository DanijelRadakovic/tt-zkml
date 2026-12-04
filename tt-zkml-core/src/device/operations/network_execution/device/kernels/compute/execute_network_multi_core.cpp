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
#include "device/kernels/compute/layer_stages.hpp"
#include "device/operations/network_execution/device/multi_core_layout.hpp"
#include "device/operations/network_execution/device/network_layout.hpp"

// clang-format off
/**
 * @brief The compute kernel of one core of the MultiCore program of execute_network: the network of kernels/compute/execute_network.cpp on
 *        the core's slice of every tensor. The same kernel runs on every core of the R x C grid.
 *
 * The core holds `mt` tile rows of the batch and, per layer, `Nt / C` tile columns of the weights. The stages are the ones of the
 * single-core kernel (layer_stages.hpp). What differs:
 *
 * - **Scalers.** A per-tensor scaler computed from a slice is only local. After the pass that computes it (and pushes it to the writer), the
 *   kernel waits for the *global* scaler from the writer (`c_gscale`) and loads it into LReg7, which is where the next pass reads it. The
 *   pack RISC-V reads its exponent for the table activations (act_lut.hpp), so the table of a layer is the one a single core would use.
 * - **Exchange.** With a column split the requantized bytes of the slice go to the ring `c_out`; the writer sends them to the cores of the
 *   grid row, and the next activation buffer is pushed by the writer when all slices are there.
 * - **Tile order.** The activations and the accumulator are in column-major tile order (tile (m, k) is tile k * mt + m), so the slice of a
 *   core is one contiguous block of an activation buffer.
 * - **Softmax.** It needs whole rows, which the core has only after the exchange. So a softmax layer requantizes its slice without a table,
 *   the slice goes through the ring and the writer (in a network with a softmax every layer does, also when there is no column split; a
 *   last softmax layer does too), and the pack RISC-V computes the softmax in place on the complete activation buffer: before the matmul of the next layer,
 *   or, for the last layer, before the writer copies the core's slice to DRAM. Every core of a grid row computes the same softmax.
 * - **Requantizer.** Only the float requantizer (K <= 1024); the program is not selected for a wider layer.
 *
 * **Compile-time args**: `[0]` mt, `[1]` fp32 input, `[2]` CAP_W, `[3]` CAP_ACC, `[4]` CAP_ACT (tiles), `[5]` R, `[6]` C, `[7]` tiles of the
 * lookup tables, `[8]` the exponent of the first table of an activation, `[9]` the exponent of the softmax's first table of exp, `[10]` 1 if a layer is a softmax.
 * **Runtime args**: `[0]` layers, then per layer `Kt, Nt (of the whole layer), relu, first table (or no_lut), number of tables, fixed output
 * exponent, softmax`: the arguments of the single-core kernel.
 * @pre fp32_dest_acc_en, HiFi4, `UnpackToDestFp32` for `c_acc`, `c_gscale` and (fp32 input) `c_x`, `c_w`. Kt <= 32, Nt divisible by C.
 */
// clang-format on

using namespace zkml::stages;
namespace net = zkml::network;
namespace mc = zkml::network::mc;

constexpr uint32_t mt = get_compile_time_arg_val(0);
constexpr bool fp32_in = get_compile_time_arg_val(1) == 1;
constexpr uint32_t CAP_W = get_compile_time_arg_val(2);
constexpr uint32_t CAP_ACC = get_compile_time_arg_val(3);
constexpr uint32_t CAP_ACT = get_compile_time_arg_val(4);
constexpr uint32_t R = get_compile_time_arg_val(5);
constexpr uint32_t C = get_compile_time_arg_val(6);
constexpr uint32_t LUT_TILES = get_compile_time_arg_val(7);
constexpr int32_t LUT_E_MIN = static_cast<int32_t>(get_compile_time_arg_val(8));
constexpr int32_t SOFTMAX_E_MIN = static_cast<int32_t>(get_compile_time_arg_val(9));
constexpr bool AGREE_X = R > 1;      // the core sees only its rows of x
constexpr bool AGREE_W = C > 1;      // the core sees only its columns of the weights
constexpr bool AGREE_Q = R * C > 1;  // the core sees only its part of the accumulator
// The output of every layer goes through the ring and the writer: with a column split it is spread over the cores of the grid row; with a
// softmax layer the writer has to push the activation buffer of that layer, and a buffer has one producer for the whole run (the pack
// RISC-V and the writer count the pushed tiles differently, so they cannot take turns).
constexpr bool EXCHANGE = C > 1 || get_compile_time_arg_val(10) == 1;
constexpr uint32_t ARGS_PER_LAYER = 7;

// The page of the ring `c_out` its write pointer is at: the tiles pushed to it so far, modulo its size (the same on the three RISC-Vs).
static uint32_t ring_pos = 0;

ALWI void push_padding(uint32_t cb, uint32_t pad) {
    if (pad != 0) {
        CircularBuffer c(cb);
        c.reserve_back(pad);
        c.push_back(pad);
    }
}

// Waits for the global scaler of the tensor (a tile from the writer) and puts it into LReg7; the pack RISC-V notes its exponent.
ALWI void load_global_scaler() {
    DeviceZoneScopedN("AGREE");
    CircularBuffer g(mc::c_gscale);
    g.wait_front(1);
    reconfig_data_format_srca(mc::c_gscale);
    copy_init(mc::c_gscale);
    tile_regs_acquire();
    copy_tile(mc::c_gscale, 0, dst_scale);
    MATH(({
        ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>();
        _llk_math_eltwise_unary_sfpu_params_(zkml::sfpu::scaler_to_lreg7, dst_scale, VectorMode::RC_custom);
    }));
    tile_regs_commit();
    tile_regs_wait();
    tile_regs_release();
    PACK((zkml::act::note_global_scaler(mc::c_gscale)));  // after the release: see note_global_scaler
    g.pop_front(1);
}

// matmul_stage_rt of layer_stages.hpp with the tiles of the activations and of the accumulator in column-major order: tile (m, k) of the
// activations is tile k * mt + m of `cb_a`, output tile o is column tile o / mt, tile row o % mt. The weights stay row-major (tile (k, n)
// is tile k * nt + n of `cb_b`).
template <bool relu>
ALWI void matmul_stage_cm(uint32_t cb_a, uint32_t cb_b, uint32_t cb_acc, uint32_t Kt, uint32_t nt) {
    CircularBuffer a(cb_a), b(cb_b), acc(cb_acc);
    a.wait_front(mt * Kt);
    b.wait_front(Kt * nt);
    reconfig_int8_view(cb_b, cb_a);  // srcA = b (w), srcB = a (x)
    pack_reconfig_data_format(cb_acc);
    MATH(zkml::sfpu::absmax_init());
    matmul_init(cb_a, cb_b);
    const uint32_t out_tiles = mt * nt;
    for (uint32_t o0 = 0; o0 < out_tiles; o0 += DST_TILES) {
        const uint32_t n = out_tiles - o0 < DST_TILES ? out_tiles - o0 : DST_TILES;
        acc.reserve_back(n);
        tile_regs_acquire();
        const uint32_t n0 = o0 / mt, m0 = o0 - n0 * mt;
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

// The softmax of the activation buffer `cb` (the output of a softmax layer of `Nt` tile columns, complete after the exchange), in place on
// the pack RISC-V. `fills`: how often the buffer has been pushed so far, this output included.
ALWI void softmax_in_place(uint32_t cb, uint32_t fills, uint32_t Nt) {
    DeviceZoneScopedN("SOFTMAX");
    PACK((zkml::act::softmax_resident(cb, fills, CAP_ACT, mt, Nt)));
}

struct Layer {
    uint32_t Kt, Nt, lut_base, lut_count;
    bool relu, lut_fixed, softmax;
};

// Layer `l`: reads `cb_in` (the output of layer l - 1, a softmax layer when `softmax_in`), writes `cb_next` or the ring.
ALWI void run_layer(uint32_t l, uint32_t cb_in, uint32_t cb_next, const Layer& y, bool softmax_in, bool last) {
    const uint32_t nt = y.Nt / C;
    {
        DeviceZoneScopedN("QUANT_W");
        scale_pass_rt<true>(mc::c_w, mc::c_scale_w, y.Kt * nt);
        if constexpr (AGREE_W) {
            load_global_scaler();
        }
        PACK((zkml::act::state.kw = zkml::act::state.last));
        quant_pass_rt<false, false, true>(mc::c_w, mc::c_qw, y.Kt * nt, y.Kt * nt);
        push_padding(mc::c_qw, CAP_W - y.Kt * nt);
        CircularBuffer(mc::c_w).pop_front(CAP_W);
    }
    if (softmax_in) {
        // act_a is filled before layer 0 and by every odd layer, act_b by every even layer
        softmax_in_place(cb_in, (l & 1) ? (l + 1) / 2 : l / 2 + 1, y.Kt);
        CircularBuffer sync(mc::c_sync);  // the unpack RISC-V reads the buffer only when the pack RISC-V is done with it
        sync.reserve_back(1);
        sync.push_back(1);
        sync.wait_front(1);
        sync.pop_front(1);
    }
    {
        DeviceZoneScopedN("MATMUL");
        if (y.relu) {
            matmul_stage_cm<true>(cb_in, mc::c_qw, mc::c_acc, y.Kt, nt);
        } else {
            matmul_stage_cm<false>(cb_in, mc::c_qw, mc::c_acc, y.Kt, nt);
        }
        push_padding(mc::c_acc, CAP_ACC - mt * nt);
        CircularBuffer(mc::c_qw).pop_front(CAP_W);
        CircularBuffer(cb_in).pop_front(CAP_ACT);
    }
    {
        DeviceZoneScopedN("REQUANT");
        rebase_front(mc::c_acc, l * CAP_ACC);  // the sweep waits for the pages of this layer, not of all layers so far
        pack_requant_scaler_rt<true, true>(mc::c_acc, mc::c_scale_out);
        CircularBuffer(mc::c_scale_out).push_back(1);
        if constexpr (AGREE_Q) {
            load_global_scaler();
        }
        PACK((zkml::act::select(
            y.lut_base, y.lut_count, y.lut_fixed, y.softmax, y.softmax ? SOFTMAX_E_MIN : LUT_E_MIN, net::no_lut, net::lut_bytes)));
        const bool ring = EXCHANGE || last;
        const uint32_t cb_out = ring ? mc::c_out : cb_next;
        const uint32_t pages = ring ? mc::out_ring_pages : CAP_ACT;
        // The ring is used by every layer that goes through it and keeps its position from one to the next: when the slices of the layers
        // have different numbers of tiles (layers of different widths), or a number that does not divide the ring, a layer starts in the
        // middle of the ring. The sweep is told where, so that no block runs across the end.
        const uint32_t start = ring ? ring_pos : 0;
        if (y.relu) {
            quant_pass_rt<true, true, true, true>(mc::c_acc, cb_out, mt * nt, pages, start);
        } else {
            quant_pass_rt<true, false, true, true, true>(mc::c_acc, cb_out, mt * nt, pages, start);  // with the table of the layer, if any
        }
        if (ring) {
            ring_pos = (ring_pos + mt * nt) % mc::out_ring_pages;
        }
        if (!ring) {
            push_padding(cb_next, CAP_ACT - mt * nt);
        }
    }
    // the accumulator has been read: the writer may write and pop it
    CircularBuffer done(mc::c_done);
    done.reserve_back(1);
    done.push_back(1);
}

void kernel_main() {
    const uint32_t L = get_arg_val<uint32_t>(0);
    const uint32_t Kt0 = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(mc::c_x, mc::c_out);
    PACK((zkml::act::begin(mc::c_lut, LUT_TILES)));

    {
        DeviceZoneScopedN("QUANT_X");
        scale_pass_rt<true>(mc::c_x, mc::c_scale_x, mt * Kt0);
        if constexpr (AGREE_X) {
            load_global_scaler();
        }
        PACK((zkml::act::state.e = zkml::act::state.last));
        quant_pass_rt<false, false, true>(mc::c_x, mc::c_act_a, mt * Kt0, CAP_ACT);
        push_padding(mc::c_act_a, CAP_ACT - mt * Kt0);
    }
    bool softmax_in = false;
    uint32_t Nt_last = 0;
    for (uint32_t l = 0; l < L; l++) {
        const uint32_t a = 1 + ARGS_PER_LAYER * l;
        const Layer y{
            get_arg_val<uint32_t>(a),
            get_arg_val<uint32_t>(a + 1),
            get_arg_val<uint32_t>(a + 3),
            get_arg_val<uint32_t>(a + 4),
            get_arg_val<uint32_t>(a + 2) != 0,
            get_arg_val<uint32_t>(a + 5) != 0,
            get_arg_val<uint32_t>(a + 6) != 0};
        const bool odd = (l & 1) != 0;
        run_layer(l, odd ? mc::c_act_b : mc::c_act_a, odd ? mc::c_act_a : mc::c_act_b, y, softmax_in, l + 1 == L);
        softmax_in = y.softmax;
        Nt_last = y.Nt;
    }
    if (softmax_in) {
        // the last layer is a softmax: its complete output is in the activation buffer a next layer would read
        const uint32_t cb = (L & 1) ? mc::c_act_b : mc::c_act_a;
        softmax_in_place(cb, (L & 1) ? (L + 1) / 2 : L / 2 + 1, Nt_last);
        CircularBuffer done(mc::c_done);  // the writer may copy the core's slice to DRAM
        done.reserve_back(1);
        done.push_back(1);
        CircularBuffer act(cb);
        act.wait_front(CAP_ACT);
        act.pop_front(CAP_ACT);
    }
}
