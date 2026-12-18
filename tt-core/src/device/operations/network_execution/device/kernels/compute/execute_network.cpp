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
#include "device/operations/network_execution/device/network_layout.hpp"

// clang-format off
/**
 * @brief A network of quantized layers on one core: one compute kernel with one copy of the layer code, run in a loop over the layers.
 *
 *     x --quantize--> act_a --matmul--> acc_0 --relu?--> requantize --table?--> act_b --matmul--> acc_1 --> ... --> out
 *     w_l --quantize--> q_w (per layer)
 *
 * Only the input of layer 0 and the weights are quantized from fp32 / bf16. The requantized output of layer l *is* the quantized
 * input of layer l + 1: the requantization sweep packs it straight into the other activation buffer, so between the layers the
 * activations stay in L1 as int8 and are never dequantized. The last layer packs into the output ring instead.
 *
 * The two activation buffers are used alternately (ping-pong): layer l reads `act_a` (l even) or `act_b` (l odd) and writes the other.
 * The layers are run-time values (`Kt`, `Nt`, `relu` per layer, runtime args), the circular buffers of a layer are run-time arguments
 * of the stage functions, so the code does not grow with the number of layers.
 *
 * Per layer (all stages are shared with execute_layer, see layer_stages.hpp):
 *   0. (before layer 0) quantize x into act_a
 *   1. quantize the weights of the layer: pass 1 (scaler) and pass 2 (bytes into q_w), then pop `c_1` so the reader can read the
 *      next layer's weights while this layer computes
 *   2. matmul act_in x q_w into the accumulator; pop q_w and the input activation buffer
 *   3. the scaler of the requantization, then the requantization sweep into the other activation buffer (or the output ring); only
 *      then is the scaler pushed, which tells the writer that the accumulator has been read
 *
 * A table activation (sigmoid, tanh, swish, gelu, leaky ReLU: see act_lut.hpp) replaces every requantized byte by its entry in the table of
 * the layer, on the pack RISC-V, before the bytes are pushed. The table depends on the exponent of the layer, `e_in + kw + ko`, which the pack
 * RISC-V tracks by reading the exponents of the scalers back from L1.
 *
 * A softmax layer works on rows of the batch: a band of 32 rows (the `Nt` tiles of one tile row) is requantized completely, the pack RISC-V
 * computes the softmax of each row in place, and the band is pushed as one (the output ring is sized for whole bands).
 *
 * `c_1` (weights), `c_2` (q_w), `c_3` (accumulator) and the two activation buffers are reused for every layer and padded to their
 * capacity (every push and pop is the full capacity), so the pointers are back at the start (see network_layout.hpp).
 *
 * **Compile-time args**: `[0]` Mt, `[1]` fp32 input (1) or bf16 (0), `[2]` pages of the output ring, `[3]` `CAP_W`, `[4]` `CAP_QW`, `[5]`
 * `CAP_ACC`, `[6]` `CAP_ACT` (tiles), `[7]` tiles of the lookup tables (0: none), `[8]` the exponent of the first table of an activation, `[9]`
 * the exponent of the softmax's first table of exp, `[10]` 1 if a layer is a softmax, `[11]` the bits of magnitude of the activations (7, or 10: wide), `[12]`, `[13]` the tiles of the two buffers of saved activations
 * (skip connections), `[14]` of the bias buffer, `[15]` 1 if a layer has a bias or a skip connection.
 * **Runtime args**: `[0]` number of layers, then one word per layer: `Kt, Nt` and the activation packed
 * into one (network_layout.hpp, `layer_arg`), and the first table (or no_lut).
 * @pre  The program enables `fp32_dest_acc_en`, HiFi4. The input buffers use `UnpackToDestFp32` for fp32. Kt <= 2080.
 */
// clang-format on

using namespace zkml::stages;
namespace net = zkml::network;

constexpr uint32_t Mt = get_compile_time_arg_val(0);
constexpr bool fp32_in = get_compile_time_arg_val(1) == 1;
constexpr uint32_t out_pages = get_compile_time_arg_val(2);
constexpr uint32_t CAP_W = get_compile_time_arg_val(3);
constexpr uint32_t CAP_QW = get_compile_time_arg_val(4);
constexpr uint32_t CAP_ACC = get_compile_time_arg_val(5);
constexpr uint32_t CAP_ACT = get_compile_time_arg_val(6);
constexpr uint32_t LUT_TILES = get_compile_time_arg_val(7);
constexpr int32_t LUT_E_MIN = static_cast<int32_t>(get_compile_time_arg_val(8));
constexpr int32_t SOFTMAX_E_MIN = static_cast<int32_t>(get_compile_time_arg_val(9));
constexpr bool HAS_SOFTMAX = get_compile_time_arg_val(10) != 0;  // without a softmax layer the kernels have no softmax code
// Wide activations: 10 bits of magnitude in 16-bit tiles instead of 7 in bytes (layer_sfpu.hpp, "the wide requantizer"). The weights stay
// bytes. Always the integer requantizer; the tables of the table activations are the wide ones (act_lut.hpp).
constexpr bool WIDE = get_compile_time_arg_val(11) == net::act_bits_wide;
constexpr uint32_t ACT_MAG = WIDE ? net::act_bits_wide : net::act_bits_narrow;
// Bias and skip connections: the tiles of the two buffers of saved activations and of the bias buffer (0: the network has none).
constexpr uint32_t CAP_SKIP[2] = {get_compile_time_arg_val(12), get_compile_time_arg_val(13)};
constexpr uint32_t CAP_BIAS = get_compile_time_arg_val(14);
constexpr bool EXTRAS = get_compile_time_arg_val(15) != 0;  // a layer has a bias or a skip connection: without one the kernels have no code for them
constexpr uint32_t ARGS_PER_LAYER = net::compute_args_per_layer;

// A buffer of saved activations holds a copy until the next one is saved in it (the same on the three RISC-Vs).
static bool slot_full[2];

// Pushes `pad` tiles of padding (no data) to cb, so that a buffer reused for the next layer is back at its start.
ALWI void push_padding(uint32_t cb, uint32_t pad) {
    if (pad != 0) {
        CircularBuffer c(cb);
        c.reserve_back(pad);
        c.push_back(pad);
    }
}

// Before the pass that saves the activations in `slot` (1, 2; 0: none): the buffer, emptied of the copy it held.
ALWI uint32_t save_begin(uint32_t slot) {
    if (slot == 0) {
        return no_save;
    }
    const uint32_t cb = slot == 1 ? net::c_skip_a : net::c_skip_b;
    if (slot_full[slot - 1]) {
        CircularBuffer(cb).pop_front(CAP_SKIP[slot - 1]);
    }
    slot_full[slot - 1] = true;
    return cb;
}
// After it: the buffer padded to its capacity (so that it is back at its start), and the exponent of what was saved noted.
ALWI void save_end(uint32_t slot, uint32_t tiles) {
    if (slot != 0) {
        push_padding(slot == 1 ? net::c_skip_a : net::c_skip_b, CAP_SKIP[slot - 1] - tiles);
    }
}

// One layer: Kt x Nt tiles of weights, the input activations in `cb_in` (Mt x Kt tiles), the output into `cb_out` (the next layer's
// activation buffer, or the output ring when `last`).
ALWI void run_layer(
    uint32_t l,
    uint32_t cb_in, uint32_t cb_next, uint32_t Kt, uint32_t Nt, bool relu, uint32_t lut_base, uint32_t lut_count, uint32_t lut_fixed, bool softmax, bool last,
    bool bias, uint32_t skip, uint32_t save, bool keeps_zero) {
#ifdef PROFILE_KERNEL
    {  // profiling only: how long compute waits for the first tile of this layer's weights (the reader is behind)
        DeviceZoneScopedN("WAIT_W");
        CircularBuffer(net::c_w).wait_front(1);
    }
#endif
    // 1. quantize the weights of this layer into q_w, then free the weight buffer for the reader
    {
        DeviceZoneScopedN("QUANT_W");
        if (bias) {
            // the tile row of the bias is there before the scaler of the weights is packed: the pack RISC-V reads it right after that
            CircularBuffer(net::c_w).wait_front((Kt + 1) * Nt);
        }
        {
            DeviceZoneScopedN("QW_SCALE");
            scale_pass_rt<true>(net::c_w, net::c_scale_w, Kt * Nt);
            PACK((zkml::act::state.kw = zkml::act::state.last));
        }
        if (bias) {
            // the bias (the tile row after the weights) at the exponent of the accumulator, into c_bias: on the pack RISC-V
            PACK((zkml::act::quantize_bias<fp32_in>(net::c_w, Kt * Nt, Nt, net::c_bias, CAP_BIAS)));
        }
        {
            DeviceZoneScopedN("QW_QUANT");
            quant_pass_rt<false, false, true>(net::c_w, net::c_qw, Kt * Nt, Kt * Nt);
        }
        push_padding(net::c_qw, CAP_QW - Kt * Nt);
        if (!bias) {
            CircularBuffer(net::c_w).pop_front(CAP_W);
        }
        // (With a bias the weight buffer is popped in the matmul stage, when the quantized bias is there: the pack RISC-V reads the bias
        // out of the weight buffer, and the unpack RISC-V, which pops, runs ahead of it.)
    }
#ifdef PROFILE_KERNEL
    {  // profiling only: how long compute waits for the writer to free the accumulator of the previous layer
        DeviceZoneScopedN("WAIT_ACC");
        CircularBuffer(net::c_acc).reserve_back(1);
    }
#endif
    // 2. matmul into the accumulator; the activation sweep folds the integer absmax into LReg7
    {
        DeviceZoneScopedN("MATMUL");
        // the bias and the skip connection are the start value of the accumulator (the output tiles of the saved activations and of the
        // layer's own input are in the order of the output: K = N for the latter)
        const AccInit init{skip, skip == net::skip_input ? cb_in : (skip == net::skip_slot_a ? net::c_skip_a : net::c_skip_b), 0, bias, net::c_bias, net::c_w, CAP_W};
        if (relu) {
            matmul_stage_rt<true, true, WIDE>(cb_in, net::c_qw, net::c_acc, Mt, Kt, Nt, init);
        } else {
            matmul_stage_rt<false, true, WIDE>(cb_in, net::c_qw, net::c_acc, Mt, Kt, Nt, init);
        }
        if (bias) {
            CircularBuffer(net::c_bias).pop_front(CAP_BIAS);
        }
        push_padding(net::c_acc, CAP_ACC - Mt * Nt);
        CircularBuffer(net::c_qw).pop_front(CAP_QW);
        CircularBuffer(cb_in).pop_front(CAP_ACT);
    }

    // 3. requantize: the scaler, then the sweep into the next layer's activation buffer (or the output ring)
    {
        DeviceZoneScopedN("REQUANT");
        rebase_front(net::c_acc, l * CAP_ACC);  // the sweep waits for the pages of this layer, not of all layers so far
        const uint32_t cb_out = last ? net::c_out : cb_next;
        const uint32_t pages = last ? out_pages : CAP_ACT;
        // (the output saved for a later skip connection: the layer has ReLU or no activation)
        const uint32_t cb_save = save_begin(save);
        if (!WIDE && !EXTRAS && Kt <= net::max_float_requant_kt) {
            // exact in fp32 (K * 127 * 127 <= 2^24): the pipelined float requantizer; the packer applies the ReLU. Not in a network with a
            // bias or a skip connection: their sum can be larger, and with the integer requantizer for every layer the kernels of such a
            // network have one requantizer, not two (the text of the kernels and the arguments of the layers share one buffer).
            pack_requant_scaler_rt<true, true>(net::c_acc, net::c_scale_out);
            PACK((zkml::act::select(lut_base, lut_count, lut_fixed, softmax, softmax ? SOFTMAX_E_MIN : LUT_E_MIN, net::no_lut, net::lut_bytes_of(WIDE), keeps_zero)));
            if (HAS_SOFTMAX && softmax) {
                requant_softmax_pass_rt<true>(net::c_acc, cb_out, Mt, Nt);
            } else if (relu) {
                quant_pass_rt<true, true, true, true>(net::c_acc, cb_out, Mt * Nt, pages, 0, cb_save);
            } else {
                quant_pass_rt<true, false, true, true, true>(net::c_acc, cb_out, Mt * Nt, pages, 0, cb_save);
            }
        } else {
            pack_requant_scaler_rt<false, true, ACT_MAG>(net::c_acc, net::c_scale_out);
            PACK((zkml::act::select(lut_base, lut_count, lut_fixed, softmax, softmax ? SOFTMAX_E_MIN : LUT_E_MIN, net::no_lut, net::lut_bytes_of(WIDE), keeps_zero)));
            if (HAS_SOFTMAX && softmax) {
                requant_softmax_pass_rt<false, WIDE>(net::c_acc, cb_out, Mt, Nt);
            } else if (relu) {
                quant_pass_rt<true, true, false, false, false, WIDE>(net::c_acc, cb_out, Mt * Nt, pages, 0, cb_save);
            } else {
                quant_pass_rt<true, false, false, false, true, WIDE>(net::c_acc, cb_out, Mt * Nt, pages, 0, cb_save);  // with the table of the layer, if any
            }
        }
        save_end(save, Mt * Nt);
        PACK((zkml::act::note_saved(save)));  // (`select` has moved the exponent to the output of the layer)
        if (!last) {
            push_padding(cb_next, CAP_ACT - Mt * Nt);
        }
    }
    CircularBuffer(net::c_scale_out).push_back(1);  // the accumulator has been read: the writer may write and pop it
}

// Where the tables of the next layer are in the bank (network_layout.hpp).
static net::LutCursor lut_cursor;

void kernel_main() {
    const uint32_t L = net::layers_arg_layers(get_arg_val<uint32_t>(0));
    const uint32_t save_x = EXTRAS ? net::layers_arg_save_x(get_arg_val<uint32_t>(0)) : 0;  // the quantized input is saved for a skip connection
    slot_full[0] = slot_full[1] = false;
    const uint32_t Kt0 = net::layer_arg_kt(get_arg_val<uint32_t>(1));
    zkml::hw_startup(net::c_x, net::c_out);
    lut_cursor.reset();
    PACK((zkml::act::begin(net::c_lut, LUT_TILES)));

    // layer 0's input: quantize x into act_a
    {
        DeviceZoneScopedN("QUANT_X");
        scale_pass_rt<true, ACT_MAG>(net::c_x, net::c_scale_x, Mt * Kt0);
        PACK((zkml::act::note_input()));
        quant_pass_rt<false, false, true, false, false, WIDE>(net::c_x, net::c_act_a, Mt * Kt0, CAP_ACT, 0, save_begin(save_x));
        save_end(save_x, Mt * Kt0);
        PACK((zkml::act::note_saved(save_x)));
        push_padding(net::c_act_a, CAP_ACT - Mt * Kt0);
    }
    for (uint32_t l = 0; l < L; l++) {
        const uint32_t a = 1 + ARGS_PER_LAYER * l;
        const uint32_t w = get_arg_val<uint32_t>(a);  // the packed word of the layer: network_layout.hpp, `layer_arg`
        const uint32_t Kt = net::layer_arg_kt(w);
        const uint32_t Nt = net::layer_arg_nt(w);
        const bool relu = net::layer_arg_relu(w);
        const uint32_t lut_base = lut_cursor.next(net::layer_arg_activation(w), WIDE);  // the same on the three RISC-Vs; the pack RISC-V uses it
        const uint32_t lut_count = net::layer_arg_tables(w, WIDE);
        const uint32_t lut_fixed = net::layer_arg_activation(w);  // (the activation: what the exponent of the output follows from)
        const bool softmax = net::layer_arg_softmax(w);
        const bool odd = (l & 1) != 0;
        run_layer(
            l, odd ? net::c_act_b : net::c_act_a, odd ? net::c_act_a : net::c_act_b, Kt, Nt, relu, lut_base, lut_count, lut_fixed, softmax, l + 1 == L,
            EXTRAS && net::layer_arg_bias(w), EXTRAS ? net::layer_arg_skip(w) : net::skip_none, EXTRAS ? net::layer_arg_save(w) : 0,
            net::layer_arg_keeps_zero(w));
    }
}
