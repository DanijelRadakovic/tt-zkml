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
#include "mc_layout.hpp"

// clang-format off
/**
 * @brief Compute kernel of the multi-core network benchmark: the layer loop of execute_network on one core of an R x C grid.
 *
 * The core holds `mt` tile rows of the batch and, per layer, `Nt / C` tile columns of the weights. The stages are the ones of
 * execute_network (layer_stages.hpp). Two things differ:
 *
 * - A per-tensor scaler computed from a slice is only local. After the pass that computes it (and pushes it to the writer), the kernel
 *   waits for the *global* scaler from the writer (`c_gscale`) and loads it into LReg7, which is where the next pass reads it.
 * - With a column split the requantized bytes of the slice go to the ring `c_out`; the writer sends them to the cores of the grid row,
 *   and the next activation buffer is pushed by the writer when all slices are there.
 *
 * **Compile-time args**: `[0]` mt, `[1]` fp32 input, `[2]` CAP_W, `[3]` CAP_ACC, `[4]` CAP_ACT (tiles), `[5]` R, `[6]` C.
 * **Runtime args**: `[0]` layers, then per layer `Kt, Nt (of the whole layer), relu`.
 * @pre fp32_dest_acc_en, HiFi4, `UnpackToDestFp32` for `c_acc`, `c_gscale` and (fp32 input) `c_x`, `c_w`. Kt <= 32, Nt divisible by C.
 */
// clang-format on

using namespace zkml::stages;
namespace mc = zkml::mc;

constexpr uint32_t mt = get_compile_time_arg_val(0);
constexpr bool fp32_in = get_compile_time_arg_val(1) == 1;
constexpr uint32_t CAP_W = get_compile_time_arg_val(2);
constexpr uint32_t CAP_ACC = get_compile_time_arg_val(3);
constexpr uint32_t CAP_ACT = get_compile_time_arg_val(4);
constexpr uint32_t R = get_compile_time_arg_val(5);
constexpr uint32_t C = get_compile_time_arg_val(6);
constexpr bool AGREE_X = R > 1;       // the core sees only its rows of x
constexpr bool AGREE_W = C > 1;       // the core sees only its columns of the weights
constexpr bool AGREE_Q = R * C > 1;   // the core sees only its part of the accumulator
constexpr bool EXCHANGE = C > 1;      // the output of a layer is spread over the cores of the grid row
constexpr uint32_t ARGS_PER_LAYER = 3;

ALWI void push_padding(uint32_t cb, uint32_t pad) {
    if (pad != 0) {
        CircularBuffer c(cb);
        c.reserve_back(pad);
        c.push_back(pad);
    }
}

// Waits for the global scaler of the tensor (a tile from the writer) and puts it into LReg7.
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
    g.pop_front(1);
}

// matmul_stage_rt of layer_stages.hpp with the tiles of the activations and of the accumulator in column-major order: tile (m, k) of the
// activations is tile k * mt + m of `cb_a`, output tile o is column tile o / mt, tile row o % mt. The slice of a core is then one contiguous
// block of the next activation buffer. The weights stay row-major (tile (k, n) is tile k * nt + n of `cb_b`).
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

ALWI void run_layer(uint32_t cb_in, uint32_t cb_next, uint32_t Kt, uint32_t nt, bool relu, bool last) {
    {
        DeviceZoneScopedN("QUANT_W");
        scale_pass_rt(mc::c_w, mc::c_scale_w, Kt * nt);
        if constexpr (AGREE_W) {
            load_global_scaler();
        }
        quant_pass_rt<false, false, true>(mc::c_w, mc::c_qw, Kt * nt, Kt * nt);
        push_padding(mc::c_qw, CAP_W - Kt * nt);
        CircularBuffer(mc::c_w).pop_front(CAP_W);
    }
    {
        DeviceZoneScopedN("MATMUL");
        if (relu) {
            matmul_stage_cm<true>(cb_in, mc::c_qw, mc::c_acc, Kt, nt);
        } else {
            matmul_stage_cm<false>(cb_in, mc::c_qw, mc::c_acc, Kt, nt);
        }
        push_padding(mc::c_acc, CAP_ACC - mt * nt);
        CircularBuffer(mc::c_qw).pop_front(CAP_W);
        CircularBuffer(cb_in).pop_front(CAP_ACT);
    }
    {
        DeviceZoneScopedN("REQUANT");
        pack_requant_scaler_rt<true>(mc::c_acc, mc::c_scale_out);
        CircularBuffer(mc::c_scale_out).push_back(1);
        if constexpr (AGREE_Q) {
            load_global_scaler();
        }
        const bool ring = EXCHANGE || last;
        const uint32_t cb_out = ring ? mc::c_out : cb_next;
        const uint32_t pages = ring ? mc::out_ring_pages : CAP_ACT;
        if (relu) {
            quant_pass_rt<true, true, true, true>(mc::c_acc, cb_out, mt * nt, pages);
        } else {
            quant_pass_rt<true, false, true, true>(mc::c_acc, cb_out, mt * nt, pages);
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

    {
        DeviceZoneScopedN("QUANT_X");
        scale_pass_rt(mc::c_x, mc::c_scale_x, mt * Kt0);
        if constexpr (AGREE_X) {
            load_global_scaler();
        }
        quant_pass_rt<false, false, true>(mc::c_x, mc::c_act_a, mt * Kt0, CAP_ACT);
        push_padding(mc::c_act_a, CAP_ACT - mt * Kt0);
    }
    for (uint32_t l = 0; l < L; l++) {
        const uint32_t a = 1 + ARGS_PER_LAYER * l;
        const uint32_t Kt = get_arg_val<uint32_t>(a);
        const uint32_t nt = get_arg_val<uint32_t>(a + 1) / C;
        const bool relu = get_arg_val<uint32_t>(a + 2) != 0;
        const bool odd = (l & 1) != 0;
        run_layer(odd ? mc::c_act_b : mc::c_act_a, odd ? mc::c_act_a : mc::c_act_b, Kt, nt, relu, l + 1 == L);
    }
}
