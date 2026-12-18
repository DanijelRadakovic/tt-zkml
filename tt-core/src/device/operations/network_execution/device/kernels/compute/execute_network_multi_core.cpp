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
#define ZKML_ACT_WIDE (get_compile_time_arg_val(11) == 10)  // act_lut.hpp: the tables and the values of 10-bit activations
#include "device/kernels/compute/hw_startup.hpp"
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
 * - **Softmax.** It needs whole rows, and the core has a slice of them. A softmax layer requantizes its slice without a table; the slice
 *   goes through the ring and the writer into the core's OWN next activation buffer (in a network with a softmax every layer goes through
 *   the writer, also when there is no column split); there the pack RISC-V computes the softmax of the slice in place, with the largest
 *   value and the sum of every row agreed among the cores of the grid row in two rounds (`softmax_split` in act_lut.hpp;
 *   multi_core_layout.hpp, "The softmax"); then the writer sends the finished slice to the other cores of the row, or to DRAM.
 * - **Requantizer.** The float requantizer (K <= 1024) in a network of 7-bit activations without a bias or a skip connection; the program
 *   is not selected for a wider layer of such a network. Otherwise the integer requantizer, for every layer and any K of the plan.
 *
 * **Compile-time args**: `[0]` mt, `[1]` fp32 input, `[2]` CAP_W, `[3]` CAP_ACC, `[4]` CAP_ACT (tiles), `[5]` R, `[6]` C, `[7]` tiles of the
 * lookup tables, `[8]` the exponent of the first table of an activation, `[9]` the exponent of the softmax's first table of exp, `[10]` 1 if a layer is a softmax, 2 if also `c_smx` has room for the counts of the rows, `[11]` the bits of magnitude of the activations (7, or 10: wide), `[12]`, `[13]` the tiles of the two buffers of saved activations, `[14]` of the bias buffer, `[15]` 1 if the weight buffer holds two layers, `[16]` 1 if a layer has a bias or a skip connection.
 * **Runtime args**: `[0]` layers, then one word per layer (the packed `Kt, Nt (of the whole layer), relu, fixed output exponent, softmax,
 * number of tables` and the first table or no_lut: network_layout.hpp, `layer_arg`): the arguments of the single-core kernel; then the nonce of the launch (the tags of the softmax, as the writer's) and
 * the grid column of the core.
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
constexpr bool EXCHANGE = C > 1 || get_compile_time_arg_val(10) != 0;
constexpr bool HAS_SOFTMAX = get_compile_time_arg_val(10) != 0;  // without one the kernels have no softmax code
constexpr bool SMX_COUNTS = get_compile_time_arg_val(10) == 2;  // `c_smx` has the counts of the rows (multi_core_layout.hpp)
// Wide activations: 10 bits of magnitude in 16-bit tiles, the wide integer requantizer (layer_sfpu.hpp), as on one core.
constexpr bool WIDE = get_compile_time_arg_val(11) == net::act_bits_wide;
constexpr uint32_t ACT_MAG = WIDE ? net::act_bits_wide : net::act_bits_narrow;
// Bias and skip connections (as in the single-core kernel): the tiles of the two buffers of saved activations and of the bias buffer on
// this core; and whether the weight buffer holds two layers (the weights of layer l then start in its middle for odd l).
constexpr uint32_t CAP_SKIP[2] = {get_compile_time_arg_val(12), get_compile_time_arg_val(13)};
constexpr uint32_t CAP_BIAS = get_compile_time_arg_val(14);
constexpr bool W_TWO_LAYERS = get_compile_time_arg_val(15) != 0;
constexpr bool EXTRAS = get_compile_time_arg_val(16) != 0;  // a layer has a bias or a skip connection: without one the kernels have no code for them
constexpr uint32_t ARGS_PER_LAYER = net::compute_args_per_layer;

// A buffer of saved activations holds a copy until the next one is saved in it; `slot_whole`: the copy is the input of the network, all
// its columns (a saved output of a layer is the core's own column slice). The same on the three RISC-Vs.
static bool slot_full[2];
static bool slot_whole[2];

// The page of the ring `c_out` its write pointer is at: the tiles pushed to it so far, modulo its size (the same on the three RISC-Vs).
static uint32_t ring_pos = 0;

ALWI void push_padding(uint32_t cb, uint32_t pad) {
    if (pad != 0) {
        CircularBuffer c(cb);
        c.reserve_back(pad);
        c.push_back(pad);
    }
}

ALWI uint32_t save_begin(uint32_t slot, bool whole) {
    if (slot == 0) {
        return no_save;
    }
    const uint32_t cb = slot == 1 ? net::c_skip_a : net::c_skip_b;
    if (slot_full[slot - 1]) {
        CircularBuffer(cb).pop_front(CAP_SKIP[slot - 1]);
    }
    slot_full[slot - 1] = true;
    slot_whole[slot - 1] = whole;
    return cb;
}
ALWI void save_end(uint32_t slot, uint32_t tiles) {
    if (slot != 0) {
        push_padding(slot == 1 ? net::c_skip_a : net::c_skip_b, CAP_SKIP[slot - 1] - tiles);
    }
}

// Waits for the global scaler of the tensor (a tile from the writer) and puts it into LReg7; the pack RISC-V notes its exponent.
// `shift`: LReg7 gets the shift amount of the integer requantizer (21 + k with 10-bit activations, 24 + k with 7), instead of the scaler 2^k.
template <bool shift = false>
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
        if constexpr (shift) {
            _llk_math_eltwise_unary_sfpu_params_(zkml::sfpu::k_to_shift<static_cast<int>(ACT_MAG)>, dst_scale, VectorMode::RC_custom);
        } else {
            _llk_math_eltwise_unary_sfpu_params_(zkml::sfpu::scaler_to_lreg7, dst_scale, VectorMode::RC_custom);
        }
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
// `init`: the bias and the skip connection of the layer, the start value of the accumulator (layer_stages.hpp, `AccInit`).
template <bool relu>
ALWI void matmul_stage_cm(uint32_t cb_a, uint32_t cb_b, uint32_t cb_acc, uint32_t Kt, uint32_t nt, const AccInit& init) {
    CircularBuffer a(cb_a), b(cb_b), acc(cb_acc);
    a.wait_front(mt * Kt);
    b.wait_front(Kt * nt);
    acc_init_begin(init);
    const uint32_t BLOCK = init.block();
    if constexpr (WIDE) {
        reconfig_wide_view(cb_b, cb_a);  // srcA = b (w), srcB = a (x)
    } else {
        reconfig_int8_view(cb_b, cb_a);
    }
    pack_reconfig_data_format(cb_acc);
    MATH(zkml::sfpu::absmax_init());
    matmul_init(cb_a, cb_b);
    const uint32_t out_tiles = mt * nt;
    for (uint32_t o0 = 0; o0 < out_tiles; o0 += BLOCK) {
        const uint32_t n = out_tiles - o0 < BLOCK ? out_tiles - o0 : BLOCK;
        acc.reserve_back(n);
        tile_regs_acquire();
        const uint32_t n0 = o0 / mt, m0 = o0 - n0 * mt;
        if (init.active()) {
            // the start values (output tile o is column tile o / mt), then the configuration of the matmul again
            acc_init_block<WIDE>(init, o0, n, [&](uint32_t i) { return (o0 + i) / mt; });
            if constexpr (WIDE) {
                reconfig_wide_view(cb_b, cb_a);
            } else {
                reconfig_int8_view(cb_b, cb_a);
            }
            matmul_init(cb_a, cb_b);
        }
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

struct Layer {
    uint32_t Kt, Nt, lut_base, lut_count;
    bool relu;
    uint32_t lut_fixed;  // the activation: what the exponent of the output follows from
    bool softmax;
    bool bias;
    uint32_t skip, save;
    bool keeps_zero;  // the activation maps 0 to 0
};

// Layer `l`: reads `cb_in` (the output of layer l - 1), writes `cb_next` or the ring. `nonce`, `col`: for the softmax of the layer.
ALWI void run_layer(uint32_t l, uint32_t cb_in, uint32_t cb_next, const Layer& y, bool last, uint32_t nonce, uint32_t col) {
    const uint32_t nt = y.Nt / C;
    {
        DeviceZoneScopedN("QUANT_W");
        if (y.bias) {
            // the tile row of the bias is there before the scaler of the weights is packed: the pack RISC-V reads it after that
            CircularBuffer(mc::c_w).wait_front((y.Kt + 1) * nt);
        }
        scale_pass_rt<true>(mc::c_w, mc::c_scale_w, y.Kt * nt);
        if constexpr (AGREE_W) {
            load_global_scaler();
        }
        PACK((zkml::act::state.kw = zkml::act::state.last));
        if (y.bias) {
            // the bias of the core's columns at the exponent of the accumulator (the global scalers), into c_bias: on the pack RISC-V
            PACK((zkml::act::quantize_bias<fp32_in>(mc::c_w, (W_TWO_LAYERS && (l & 1) != 0 ? CAP_W : 0) + y.Kt * nt, nt, net::c_bias, CAP_BIAS)));
        }
        quant_pass_rt<false, false, true>(mc::c_w, mc::c_qw, y.Kt * nt, y.Kt * nt);
        push_padding(mc::c_qw, CAP_W - y.Kt * nt);
        if (!y.bias) {
            CircularBuffer(mc::c_w).pop_front(CAP_W);  // (with a bias: in the matmul stage, when the pack RISC-V has read it)
        }
    }
    {
        DeviceZoneScopedN("MATMUL");
        // The added activations: the layer's own input is the core's column slice of the activation buffer (all columns, column-major),
        // a saved output of a layer is that slice itself, the saved input of the network is all its columns.
        const uint32_t slot = y.skip == net::skip_slot_b ? 1 : 0;
        const bool own = y.skip == net::skip_input;
        const AccInit init{
            y.skip, own ? cb_in : (slot == 0 ? net::c_skip_a : net::c_skip_b), own || (y.skip != net::skip_none && slot_whole[slot]) ? col * nt * mt : 0, y.bias,
            net::c_bias, mc::c_w, CAP_W};
        if (y.relu) {
            matmul_stage_cm<true>(cb_in, mc::c_qw, mc::c_acc, y.Kt, nt, init);
        } else {
            matmul_stage_cm<false>(cb_in, mc::c_qw, mc::c_acc, y.Kt, nt, init);
        }
        if (y.bias) {
            CircularBuffer(net::c_bias).pop_front(CAP_BIAS);
        }
        push_padding(mc::c_acc, CAP_ACC - mt * nt);
        CircularBuffer(mc::c_qw).pop_front(CAP_W);
        CircularBuffer(cb_in).pop_front(CAP_ACT);
    }
    {
        DeviceZoneScopedN("REQUANT");
        rebase_front(mc::c_acc, l * CAP_ACC);  // the sweep waits for the pages of this layer, not of all layers so far
        // The integer requantizer with 10-bit activations, and in a network with a bias or a skip connection (whose sum is not known to
        // be exact in fp32); the float requantizer otherwise.
        // (every layer of a network with a bias or a skip connection: one requantizer in its kernels, not two)
        constexpr bool integer = WIDE || EXTRAS;
        if (integer) {
            pack_requant_scaler_rt<false, true, ACT_MAG>(mc::c_acc, mc::c_scale_out);
        } else {
            pack_requant_scaler_rt<true, true>(mc::c_acc, mc::c_scale_out);
        }
        CircularBuffer(mc::c_scale_out).push_back(1);
        if constexpr (AGREE_Q) {
            if (integer) {
                load_global_scaler<true>();
            } else {
                load_global_scaler<false>();
            }
        }
        PACK((zkml::act::select(
            y.lut_base, y.lut_count, y.lut_fixed, y.softmax, y.softmax ? SOFTMAX_E_MIN : LUT_E_MIN, net::no_lut, net::lut_bytes_of(WIDE), y.keeps_zero)));
        const bool ring = EXCHANGE || last;
        const uint32_t cb_out = ring ? mc::c_out : cb_next;
        const uint32_t pages = ring ? mc::out_ring_pages : CAP_ACT;
        // The ring is used by every layer that goes through it and keeps its position from one to the next: when the slices of the layers
        // have different numbers of tiles (layers of different widths), or a number that does not divide the ring, a layer starts in the
        // middle of the ring. The sweep is told where, so that no block runs across the end.
        const uint32_t start = ring ? ring_pos : 0;
        // (the core's slice of the output saved for a later skip connection: the layer has ReLU or no activation)
        const uint32_t cb_save = save_begin(y.save, false);
        if (integer) {
            if (y.relu) {
                quant_pass_rt<true, true, false, false, false, WIDE>(mc::c_acc, cb_out, mt * nt, pages, start, cb_save);
            } else {
                quant_pass_rt<true, false, false, false, true, WIDE>(mc::c_acc, cb_out, mt * nt, pages, start, cb_save);  // with the table of the layer, if any
            }
        } else if (y.relu) {
            quant_pass_rt<true, true, true, true>(mc::c_acc, cb_out, mt * nt, pages, start, cb_save);
        } else {
            quant_pass_rt<true, false, true, true, true>(mc::c_acc, cb_out, mt * nt, pages, start, cb_save);  // with the table of the layer, if any
        }
        save_end(y.save, mt * nt);
        PACK((zkml::act::note_saved(y.save)));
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
    if constexpr (HAS_SOFTMAX) {
    if (y.softmax) {
        // After the token above: the writer writes the accumulator while the three RISC-Vs compute. The pack RISC-V does nothing else until
        // the softmax of the slice is done (the next thing it is asked for, the scaler of the next weights, waits behind this).
        DeviceZoneScopedN("SOFTMAX");
        const zkml::act::SoftmaxSplit split{cb_next, mc::c_smx_out, mc::c_smx, mt, nt, col * nt, C, col, nonce, l, SMX_COUNTS};
        PACK((zkml::act::softmax_split<C>(split)));
        // the other two RISC-Vs take a third of the rows of every step each; they have issued everything the layer needs from them
        UNPACK((zkml::act::softmax_split_peer<C>(split, 1)));
        MATH((zkml::act::softmax_split_peer<C>(split, 2)));
    }
    }
}

// Where the tables of the next layer are in the bank (network_layout.hpp).
static net::LutCursor lut_cursor;

void kernel_main() {
    const uint32_t L = net::layers_arg_layers(get_arg_val<uint32_t>(0));
    const uint32_t save_x = EXTRAS ? net::layers_arg_save_x(get_arg_val<uint32_t>(0)) : 0;  // the quantized input is saved for a skip connection
    slot_full[0] = slot_full[1] = false;
    slot_whole[0] = slot_whole[1] = false;
    const uint32_t Kt0 = net::layer_arg_kt(get_arg_val<uint32_t>(1));
    zkml::hw_startup(mc::c_x, mc::c_out);
    lut_cursor.reset();
    PACK((zkml::act::begin(mc::c_lut, LUT_TILES)));

    {
        DeviceZoneScopedN("QUANT_X");
        scale_pass_rt<true, ACT_MAG>(mc::c_x, mc::c_scale_x, mt * Kt0);
        if constexpr (AGREE_X) {
            load_global_scaler();
        }
        PACK((zkml::act::note_input()));
        quant_pass_rt<false, false, true, false, false, WIDE>(mc::c_x, mc::c_act_a, mt * Kt0, CAP_ACT, 0, save_begin(save_x, true));
        save_end(save_x, mt * Kt0);
        PACK((zkml::act::note_saved(save_x)));
        push_padding(mc::c_act_a, CAP_ACT - mt * Kt0);
    }
    const uint32_t nonce = get_arg_val<uint32_t>(net::compute_nonce_arg(L));
    const uint32_t col = get_arg_val<uint32_t>(net::compute_nonce_arg(L) + 1);
    for (uint32_t l = 0; l < L; l++) {
        const uint32_t a = 1 + ARGS_PER_LAYER * l;
        const uint32_t w = get_arg_val<uint32_t>(a);  // the packed word of the layer: network_layout.hpp, `layer_arg`
        const Layer y{
            net::layer_arg_kt(w),
            net::layer_arg_nt(w),
            lut_cursor.next(net::layer_arg_activation(w), WIDE),  // the same on the three RISC-Vs; the pack RISC-V uses it
            net::layer_arg_tables(w, WIDE),
            net::layer_arg_relu(w),
            net::layer_arg_activation(w),
            net::layer_arg_softmax(w),
            EXTRAS && net::layer_arg_bias(w),
            EXTRAS ? net::layer_arg_skip(w) : net::skip_none,
            EXTRAS ? net::layer_arg_save(w) : 0,
            net::layer_arg_keeps_zero(w)};
        const bool odd = (l & 1) != 0;
        run_layer(l, odd ? mc::c_act_b : mc::c_act_a, odd ? mc::c_act_a : mc::c_act_b, y, l + 1 == L, nonce, col);
    }
}
