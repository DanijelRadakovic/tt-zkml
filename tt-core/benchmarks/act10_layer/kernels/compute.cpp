// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// One layer with TEN-bit activations, every step on the device (an experiment for a 10-bit mode of execute_network; benchmarks/fpu_int10
// showed that the FPU multiplies such values exactly when the host writes them).
//
//   1. x: integers of up to +-1023 (c_0, Int32 tiles, sign-magnitude) -> the vector unit stores them as the FPU's integer type
//      (SFPSTORE in INT8 mode: a sign and 10 bits of magnitude, laid over FP16) -> the packer writes them unchanged as 16-bit tiles (c_2).
//   2. matmul of those tiles (SrcB) with weights of +-127 from ordinary Int8 tiles (c_1, SrcA): the int32 accumulator (c_17).
//   3. requantization of the accumulator to 10 bits, round to nearest even, with a shift the host gives: again stored in INT8 mode and
//      packed as 16-bit tiles (c_16): the activations the next layer would read.
//
// Compile args: MT, KT, NT. Runtime args: 0 the shift amount 21 + k of the requantization (out = RNE(acc * 2^k), k <= 0).
// CBs: c_0 x (Int32), c_1 w (Int8), c_2 the 10-bit activations (Float16), c_16 the output (Float16), c_17 the accumulator (Int32).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "device/kernels/compute/layer_sfpu.hpp"

constexpr uint32_t MT = get_compile_time_arg_val(0), KT = get_compile_time_arg_val(1), NT = get_compile_time_arg_val(2);
constexpr uint32_t c_x = 0, c_w = 1, c_act = 2, c_out = 16, c_acc = 17;
constexpr uint32_t DST = 4;

#ifdef TRISC_MATH
using namespace ckernel;
// A whole tile in DST (sign-magnitude int32) -> the FPU's integer type in the 16-bit view of the same rows.
inline void to_int10_body() {
#pragma GCC unroll 32
    for (int d = 0; d < 32; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 2 * d);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT8, ADDR_MOD_7, 2 * d);
    }
}
inline void to_int10_tile(uint32_t idst) { _llk_math_eltwise_unary_sfpu_params_(to_int10_body, idst, VectorMode::None); }

// The requantization to 10 bits: zkml::sfpu::requant_face with 21 fraction bits instead of 24 (q in bits 21 .. 30), the sign kept in
// bit 31, and the result stored as the FPU's integer type. LReg4 = the sign bit, LReg5 = 2^20 - 1, LReg6 = 1, LReg7 = 21 + k.
inline void requant10_body() {
    constexpr uint32_t SHIFT_REG = 0, SHIFT_IMM = 1, SHIFT_IMM_FROM_C = 1 | 4;
#pragma GCC unroll 32
    for (int d = 0; d < 32; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 2 * d);     // raw sign-magnitude
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPAND(0, p_sfpu::LREG4, p_sfpu::LREG1, 0);                               // the sign
        TTI_SFPSHFT(0, p_sfpu::LREG7, p_sfpu::LREG0, SHIFT_REG);                      // z = mag << (21 + k): the sign shifts out
        TTI_SFPSHFT((-21) & 0xfff, p_sfpu::LREG0, p_sfpu::LREG2, SHIFT_IMM_FROM_C);   // floor(q)
        TTI_SFPAND(0, p_sfpu::LREG6, p_sfpu::LREG2, 0);                               // its lsb
        TTI_SFPIADD(0, p_sfpu::LREG5, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPIADD(0, p_sfpu::LREG2, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPSHFT((-21) & 0xfff, p_sfpu::LREG0, p_sfpu::LREG0, SHIFT_IMM);          // q
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);              // no "minus zero"
        TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPENCC(0, 0, 0, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT8, ADDR_MOD_7, 2 * d);
    }
}
inline void requant10_init(uint32_t k21) {
    ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>();
    ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG4, 0x80000000u);
    ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG5, (1u << 20) - 1);
    ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG6, 1u);
    ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG7, k21);
}
inline void requant10_tile(uint32_t idst) { _llk_math_eltwise_unary_sfpu_params_(requant10_body, idst, VectorMode::None); }
#endif

// The packer writes the 16-bit view of DST unchanged into the 16-bit tiles of `cb`.
ALWI void pack_int10_view(uint32_t cb) {
    constexpr uint32_t f16 = static_cast<uint32_t>(DataFormat::Float16);
    PACK(({
        const uint32_t id = get_output_id(cb);
        _llk_pack_reconfig_data_format_<false>(f16, f16, get_local_cb_interface(id).fifo_page_size, get_output_tile_c_dim(id), get_output_num_faces(id), false);
    }));
}

// `tiles` tiles of the Int32 buffer `cb_in` through `sfpu(tile in DST)` into the 16-bit buffer `cb_out`.
template <typename F>
ALWI void sweep(uint32_t cb_in, uint32_t cb_out, uint32_t tiles, F&& sfpu) {
    CircularBuffer in(cb_in), out(cb_out);
    reconfig_data_format_srca(cb_in);
    copy_init(cb_in);
    pack_int10_view(cb_out);
    in.wait_front(tiles);
    out.reserve_back(tiles);
    for (uint32_t done = 0; done < tiles;) {
        const uint32_t n = tiles - done < DST ? tiles - done : DST;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; i++) {
            copy_tile(cb_in, done + i, i);
        }
        for (uint32_t i = 0; i < n; i++) {
            sfpu(i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; i++) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();
        done += n;
    }
    out.push_back(tiles);
}

void kernel_main() {
    const uint32_t k21 = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(c_x, c_out);

    // 1. x -> 10-bit activations
    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    sweep(c_x, c_act, MT * KT, [](uint32_t i) { MATH((to_int10_tile(i))); });

    // 2. matmul into the accumulator
    {
        CircularBuffer a(c_act), b(c_w), acc(c_acc);
        a.wait_front(MT * KT);
        b.wait_front(KT * NT);
        reconfig_data_format<SrcOrder::Reverse>(c_act, c_w);  // in0 -> SrcB, in1 -> SrcA (Int8: turns the INT8 math on)
        pack_reconfig_data_format(c_acc);
        matmul_init(c_act, c_w);
        acc.reserve_back(MT * NT);
        for (uint32_t o0 = 0; o0 < MT * NT; o0 += DST) {
            const uint32_t n = MT * NT - o0 < DST ? MT * NT - o0 : DST;
            tile_regs_acquire();
            for (uint32_t kt = 0; kt < KT; kt++) {
                for (uint32_t i = 0; i < n; i++) {
                    const uint32_t o = o0 + i, m = o / NT, c = o % NT;
                    matmul_tiles(c_act, c_w, m * KT + kt, kt * NT + c, i);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; i++) {
                pack_tile(i, c_acc);
            }
            tile_regs_release();
        }
        acc.push_back(MT * NT);
    }

    // 3. the accumulator -> 10-bit activations
    MATH((requant10_init(k21)));
    sweep(c_acc, c_out, MT * NT, [](uint32_t i) { MATH((requant10_tile(i))); });
}
