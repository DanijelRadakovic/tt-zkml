// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// An experiment for bias and skip connections in execute_network: can the FPU's int8 matmul accumulate on top of a value that is already
// in the accumulator tile? If so a bias and a skip connection are the START value of the accumulator and cost no sweep of their own.
//
// The layer of benchmarks/act10_layer (10-bit activations made on the device, weights of 7 bits), with the accumulator tile (m, n)
// preloaded before the matmul (K = N):
//   mode 0   nothing (the plain layer)
//   mode 1   init = x[m][n] << S, from the Int32 sign-magnitude tiles of x (c_0): load, shift the magnitude, store
//   mode 2   init = x[m][n] << S, from the 16-bit activation tiles (c_2: the FPU's integer type): copied to DST they arrive as the float
//            2 * (1 + mag / 1024) with the sign (the type is laid over FP16), so the magnitude is its mantissa field >> 13
//   mode 6   init = RNE(x[m][n] / 2^S) (round half to even of the magnitude), from the Int32 sign-magnitude tiles: a skip connection
//            whose source is FINER than the accumulator (a negative shift)
//   mode 7   the same from the 16-bit activation tiles
//   mode 4   no matmul: the tile (m, n) of the weights (c_1, Int8) copied to DST and packed raw (what does an Int8 tile look like there?)
//   mode 5   the same for the 16-bit activation tiles
//
// Compile args: MT, KT, NT. Runtime args: 0 the shift amount 21 + k of the requantization, 1 mode, 2 S.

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

// mode 1: a sign-magnitude int32 tile in DST -> the same with the magnitude shifted left by `s`. LReg4 = the sign bit, LReg5 = the rest.
inline void init_from_int32_body(uint32_t s) {
    constexpr uint32_t SHIFT_IMM = 1;
#pragma GCC unroll 32
    for (int d = 0; d < 32; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 2 * d);
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPAND(0, p_sfpu::LREG4, p_sfpu::LREG1, 0);  // the sign
        TTI_SFPAND(0, p_sfpu::LREG5, p_sfpu::LREG0, 0);  // the magnitude
        TT_SFPSHFT(s & 0xfff, p_sfpu::LREG0, p_sfpu::LREG0, SHIFT_IMM);
        TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 2 * d);
    }
}
// mode 2: the float an activation datum became in DST -> sign-magnitude int32, magnitude << s. The mantissa field is mag << 13.
inline void init_from_act_body(uint32_t s) {
    constexpr uint32_t SHIFT_IMM = 1;
#pragma GCC unroll 32
    for (int d = 0; d < 32; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 2 * d);  // the raw bits of the float
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPAND(0, p_sfpu::LREG4, p_sfpu::LREG1, 0);   // the sign
        TTI_SFPAND(0, p_sfpu::LREG6, p_sfpu::LREG0, 0);   // the mantissa field (23 bits)
        TT_SFPSHFT((s - 13) & 0xfff, p_sfpu::LREG0, p_sfpu::LREG0, SHIFT_IMM);
        TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 2 * d);
    }
}
// modes 6 and 7: the magnitude shifted RIGHT by s with round half to even, q = (m + 2^(s-1) - 1 + (floor(m / 2^s) & 1)) >> s, and the
// sign only if q != 0 (no "minus zero"). 1 <= s <= 12 (the immediate of SFPIADD has 12 bits). `ACT`: the magnitude is the mantissa
// field >> 13 of the float the activation datum became. The lsb of the floor is isolated with two shifts: no register for the constant 1.
template <bool ACT>
inline void init_round_body(uint32_t s) {
    constexpr uint32_t SHIFT_IMM = 1, SHIFT_IMM_FROM_C = 1 | 4;
    const uint32_t down = (0u - s) & 0xfff, half_less_one = ((1u << (s - 1)) - 1) & 0xfff;
#pragma GCC unroll 32
    for (int d = 0; d < 32; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 2 * d);
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPAND(0, p_sfpu::LREG4, p_sfpu::LREG1, 0);  // the sign
        if constexpr (ACT) {
            TTI_SFPAND(0, p_sfpu::LREG6, p_sfpu::LREG0, 0);                              // the mantissa field
            TTI_SFPSHFT((0u - 13) & 0xfff, p_sfpu::LREG0, p_sfpu::LREG0, SHIFT_IMM);    // the magnitude (exact)
        } else {
            TTI_SFPAND(0, p_sfpu::LREG5, p_sfpu::LREG0, 0);  // the magnitude
        }
        TT_SFPSHFT(down, p_sfpu::LREG0, p_sfpu::LREG2, SHIFT_IMM_FROM_C);               // floor(m / 2^s)
        TTI_SFPSHFT(31, p_sfpu::LREG2, p_sfpu::LREG2, SHIFT_IMM);
        TTI_SFPSHFT((0u - 31) & 0xfff, p_sfpu::LREG2, p_sfpu::LREG2, SHIFT_IMM);        // its lsb
        TT_SFPIADD(half_less_one, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPIADD(0, p_sfpu::LREG2, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        TT_SFPSHFT(down, p_sfpu::LREG0, p_sfpu::LREG0, SHIFT_IMM);                      // q
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
        TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPENCC(0, 0, 0, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 2 * d);
    }
}
inline void init_round_tile(uint32_t idst, uint32_t s, bool act) {
    if (act) {
        _llk_math_eltwise_unary_sfpu_params_(init_round_body<true>, idst, VectorMode::None, s);
    } else {
        _llk_math_eltwise_unary_sfpu_params_(init_round_body<false>, idst, VectorMode::None, s);
    }
}
inline void init_consts() {
    ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>();
    ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG4, 0x80000000u);
    ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG5, 0x7fffffffu);
    ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG6, 0x007fffffu);
}
inline void init_from_int32_tile(uint32_t idst, uint32_t s) { _llk_math_eltwise_unary_sfpu_params_(init_from_int32_body, idst, VectorMode::None, s); }
inline void init_from_act_tile(uint32_t idst, uint32_t s) { _llk_math_eltwise_unary_sfpu_params_(init_from_act_body, idst, VectorMode::None, s); }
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
    const uint32_t mode = get_arg_val<uint32_t>(1), S = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup(c_x, c_out);

    // 1. x -> 10-bit activations
    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    sweep(c_x, c_act, MT * KT, [](uint32_t i) { MATH((to_int10_tile(i))); });

    // 2. matmul into the accumulator
    {
        CircularBuffer a(c_act), b(c_w), acc(c_acc);
        a.wait_front(MT * KT);
        b.wait_front(KT * NT);
        pack_reconfig_data_format(c_acc);
        acc.reserve_back(MT * NT);
        for (uint32_t o0 = 0; o0 < MT * NT; o0 += DST) {
            const uint32_t n = MT * NT - o0 < DST ? MT * NT - o0 : DST;
            tile_regs_acquire();
            if (mode != 0) {
                // the start value of the accumulator tiles of the block
                const uint32_t src = (mode == 1 || mode == 6) ? c_x : (mode == 4 ? c_w : c_act);
                reconfig_data_format_srca(src);
                copy_init(src);
                for (uint32_t i = 0; i < n; i++) {
                    copy_tile(src, o0 + i, i);  // K = N: tile (m, n) of x is tile m * KT + n
                }
                if (mode == 6 || mode == 7) {
                    MATH((init_consts()));
                    for (uint32_t i = 0; i < n; i++) {
                        MATH((init_round_tile(i, S, mode == 7)));
                    }
                }
                if (mode == 1 || mode == 2) {
                    MATH((init_consts()));
                    for (uint32_t i = 0; i < n; i++) {
                        if (mode == 1) {
                            MATH((init_from_int32_tile(i, S)));
                        } else {
                            MATH((init_from_act_tile(i, S)));
                        }
                    }
                }
            }
            reconfig_data_format<SrcOrder::Reverse>(c_act, c_w);  // in0 -> SrcB, in1 -> SrcA (Int8: turns the INT8 math on)
            matmul_init(c_act, c_w);
            for (uint32_t kt = 0; kt < ((mode == 4 || mode == 5) ? 0u : KT); kt++) {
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
