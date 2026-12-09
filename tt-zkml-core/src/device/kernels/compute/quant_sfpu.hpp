// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// SFPU quantization of a PoT tensor with the scaler held in an SFPU register (SCALE_LREG = LReg7, see
// pot_scale_sfpu.hpp). absmax_to_scaler() leaves 2^k in every lane of LReg7, and these kernels multiply by it directly:
// no scaler tile in DST, no pack of the scaler to L1 and no copy of it back into DST for every block. Each kernel makes
// one sweep over a DST tile, in place: load x, multiply by 2^k, round half to even, convert to int32.
//
//   quant_small_init<INT8_OUT, SIGN_MAG>(), quant_small_tile<INT8_OUT, SIGN_MAG>(idst)    8 and 16 bits (|x * 2^k| <
//   2^22)
//       n = RNE(x * 2^k). Int32 output: n as a two's complement int32. Int8 output: a byte in [0, 255], which the UInt8
//       packer writes unchanged (it saturates anything outside [0, 255]): (n + 128) ^ 0x80, the two's complement byte
//       of n, or with SIGN_MAG the sign-magnitude byte |n| | (sign << 7), the encoding of the FPU's Int8 format (see
//       benchmarks/sign_mag_fpu_compatibillity). SIGN_MAG costs 3 more instructions per 4 rows x 8 lanes.
//       Hand-written SFPU instructions: SFPLOAD, SFPMAD, SFPNOP, SFPIADD [, SFPXOR], SFPSTORE per 4 rows x 8 lanes.
//       tt-metal's quant_tile / quant_int8_tile need 9 or 10 (a second SFPLOAD for the scale from DST, two SFPSWAPs for
//       a clamp, the replay), and for 16 bits the composed multiply, round, clamp and typecast ops make four passes.
//   quant32_init(), quant32_tile(idst)                              32 bits (|x * 2^k| < 2^31)
//       Same result, for values beyond the reach of the magic-number rounding. SFPI code, see below.
//
// Rounding for |v| < 2^22 (quant_small): m = v + 1.5 * 2^23 rounds to nearest even in the fp32 adder (the spacing of
// fp32 around 1.5 * 2^23 is 1); bits(m) - bits(1.5 * 2^23) is the integer RNE(v). With the multiplication it is one
// SFPMAD, m = x * 2^k + 1.5 * 2^23.
//
// Rounding for 32 bits, with a = |v|: below 2^23 the same trick with 2^23 (bits(a + 2^23) - bits(2^23) = RNE(a), also
// when the sum carries into 2^24); from 2^23 on every fp32 is an integer, and the integer is the 24-bit significand
// shifted left by exponent - 23 (SFPEXMAN, SFPEXEXP, SFPSHFT). The sign is applied last.
//
// There is no clamp. k is the largest exponent with absmax * 2^k <= Q (see absmax_to_scaler), so |x * 2^k| <= Q for
// every finite x of the tensor and the clamp to [-Q, Q] of the composed ops never fires. An Inf or NaN input has no
// meaningful scaler anyway.
//
// LReg7 is read, never changed (the SFPI kernel writes it back unchanged at the end, in case the compiler used it). The
// code in between must not use it: tt-metal's quant kernels do not, but typecast, exp, recip, max/min and reduce do.
// quant_small writes LREG0, 2, 3 and 5. Call through MATH(...).

#pragma once

#include <cstdint>

#include "device/kernels/compute/pot_scale_sfpu.hpp"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "sfpu/ckernel_sfpu_load_config.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "sfpi.h"
#endif

namespace zkml::sfpu {

#ifdef TRISC_MATH

using namespace ckernel;

// The register the multiply reads: SCALE_LREG (pot_scale_sfpu.hpp) as the number the instructions take.
constexpr std::uint32_t SCALE_LREG_ID = p_sfpu::LREG7;
static_assert(static_cast<std::uint32_t>(SCALE_LREG) == 7, "SCALE_LREG must be LReg7");

constexpr std::uint32_t RNE_MAGIC_BITS = 0x4b400000u;  // 1.5 * 2^23 = 12582912.0f
constexpr std::uint32_t INT8_BYTE_SIGN = 0x80u;

template <bool INT8_OUT, bool SIGN_MAG>
inline void quant_small_constants() {
    // ADDR_MOD_6: dest += 2 after each SFPSTORE, so the next of the 8 iterations of a face works on the next 4 rows.
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = sfpi::SFP_DESTREG_STRIDE},
    }
        .set(ADDR_MOD_6);
    ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG5, RNE_MAGIC_BITS);
    // n = bits(m) - bits(magic); the two's complement byte adds 128 here and is XORed with 0x80 afterwards.
    ckernel::sfpu::_sfpu_load_imm32_(
        p_sfpu::LREG2, (INT8_OUT && !SIGN_MAG) ? (0u - RNE_MAGIC_BITS + 128u) : (0u - RNE_MAGIC_BITS));
    if constexpr (INT8_OUT) {  // the XOR mask, or the sign bit of the byte
        ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG3, INT8_BYTE_SIGN);
    }
}

// One tile, 8 iterations of 4 rows x 8 lanes, in place. Called by the binary SFPU wrapper, which sets the DST base
// address of the tile; the offsets are relative to it.
template <bool INT8_OUT, bool SIGN_MAG, int ITERATIONS = 8>
inline void quant_small_face(const uint dst_index_in0, const uint dst_index_in1, const uint dst_index_out) {
    constexpr std::uint32_t dst_tile_size = 64;
    const std::uint32_t in_off = dst_index_in0 * dst_tile_size;
    const std::uint32_t out_off = dst_index_out * dst_tile_size;
    (void)dst_index_in1;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::FP32, ADDR_MOD_7, in_off);
        TTI_SFPMAD(p_sfpu::LREG0, SCALE_LREG_ID, p_sfpu::LREG5, p_sfpu::LREG0, 0);  // m = x * 2^k + magic
        TTI_SFPNOP;  // SFPIADD does not wait for the SFPMAD result (without it LREG0 is still x: tested)
        TTI_SFPIADD(0, p_sfpu::LREG2, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        if constexpr (INT8_OUT && !SIGN_MAG) {
            TTI_SFPXOR(0, p_sfpu::LREG3, p_sfpu::LREG0, 0);  // (n + 128) ^ 0x80
        } else if constexpr (INT8_OUT) {
            // |n| | ((n >>> 24) & 0x80): n >>> 24 is 0xFF for a negative n and 0 otherwise.
            TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPCAST_MOD1_INT32_ABS);  // LREG1 = |n|
            TTI_SFPSHFT((-24) & 0xfff, p_sfpu::LREG0, p_sfpu::LREG0, 1);
            TTI_SFPAND(0, p_sfpu::LREG3, p_sfpu::LREG0, 0);
            TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        }
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32_2S_COMP, ADDR_MOD_6, out_off);
    }
}

// Sign-magnitude int8, for the Int8 packer (which writes sign + 7 magnitude bits of a sign-magnitude int32, exactly the
// format of the FPU's Int8 type): n = RNE(x * 2^k) as above, then SFPCAST to sign-magnitude. 5 instructions per 4 rows
// x 8 lanes (the SFPNOP of quant_small is gone: the SFPMAD of an iteration is followed by the instructions of the
// previous one, software pipelined over LREG0 and LREG1). |n| <= 127 always, as above. fp32 input only (the Int8 packer
// does not build next to a bf16 buffer, see benchmarks/sign_mag_fpu_compatibillity).
inline void quant_sm8_constants() {
    ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG5, RNE_MAGIC_BITS);
    ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG2, 0u - RNE_MAGIC_BITS);
}

template <int ITERATIONS = 8>
inline void quant_sm8_face(const uint dst_index_in0, const uint dst_index_in1, const uint dst_index_out) {
    static_assert(ITERATIONS == 8, "unrolled by hand in pairs");
    constexpr std::uint32_t dst_tile_size = 64;
    const std::uint32_t in_off = dst_index_in0 * dst_tile_size;
    const std::uint32_t out_off = dst_index_out * dst_tile_size;
    (void)dst_index_in1;
    // stage 1 of iteration d: load, multiply-add into R; stage 2 of iteration d - 1: n = bits - magic, SM, store from Q
#define ZKML_QSM8_LOAD(R, d)                                              \
    TT_SFPLOAD(R, InstrModLoadStore::FP32, ADDR_MOD_7, in_off + 2 * (d)); \
    TTI_SFPMAD(R, SCALE_LREG_ID, p_sfpu::LREG5, R, 0)
#define ZKML_QSM8_FINISH(Q, d)                                                                      \
    TTI_SFPIADD(0, p_sfpu::LREG2, Q, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE); \
    TTI_SFPCAST(Q, Q, sfpi::SFPCAST_MOD1_INT32_TO_SM32);                                            \
    TT_SFPSTORE(Q, InstrModLoadStore::INT32_2S_COMP, ADDR_MOD_7, out_off + 2 * (d))
    ZKML_QSM8_LOAD(p_sfpu::LREG0, 0);
    ZKML_QSM8_LOAD(p_sfpu::LREG1, 1);
    ZKML_QSM8_FINISH(p_sfpu::LREG0, 0);
    ZKML_QSM8_LOAD(p_sfpu::LREG0, 2);
    ZKML_QSM8_FINISH(p_sfpu::LREG1, 1);
    ZKML_QSM8_LOAD(p_sfpu::LREG1, 3);
    ZKML_QSM8_FINISH(p_sfpu::LREG0, 2);
    ZKML_QSM8_LOAD(p_sfpu::LREG0, 4);
    ZKML_QSM8_FINISH(p_sfpu::LREG1, 3);
    ZKML_QSM8_LOAD(p_sfpu::LREG1, 5);
    ZKML_QSM8_FINISH(p_sfpu::LREG0, 4);
    ZKML_QSM8_LOAD(p_sfpu::LREG0, 6);
    ZKML_QSM8_FINISH(p_sfpu::LREG1, 5);
    ZKML_QSM8_LOAD(p_sfpu::LREG1, 7);
    ZKML_QSM8_FINISH(p_sfpu::LREG0, 6);
    ZKML_QSM8_FINISH(p_sfpu::LREG1, 7);
#undef ZKML_QSM8_LOAD
#undef ZKML_QSM8_FINISH
}

// quant_sm8 with SFPLOADMACRO: one macro per 4 rows x 8 lanes schedules the SFPMAD (m = x * 2^k + magic, MAD sub-unit),
// the SFPIADD (n = bits(m) - bits(magic), Simple sub-unit) and the SFPSTORE (Store sub-unit) after its load, and the
// one remaining instruction, the SFPCAST to sign-magnitude, is issued normally in the slot between two macros: 2 issue
// slots per 4 rows x 8 lanes instead of 5. Timeline of row r (slot = the instruction issued at that cycle; the macro is
// issued in slot 2r, row r uses LREG(r & 3)):
//   2r     SFPLOADMACRO  load x
//   2r+1   [MAD]         a = x * 2^k + magic          (result at 2r+3)
//   2r+4   [Simple]      a = a + (-magic)             (the 2r+3 slot is taken by the SFPCAST of the previous row)
//   2r+5   SFPCAST       a = sign-magnitude(a)        (issued normally)
//   2r+6   [Store]       Dst = a
// The macro config (SFPCONFIG: the sequence, two instruction templates, the delay kind) is written by
// quant_sm8_lm_init(). The macros hold the sub-unit slots, so no other SFPU code may be issued between the first and
// last row of a tile. Needs LREG4 = magic, LREG5 = -magic, LREG7 = 2^k; LREG0 to LREG3 carry the rows. See
// tt-isa-documentation, SFPLOADMACRO.md.
// `store`: how the result is stored. INT32: the raw sign-magnitude int32 (for the Int8 packer). INT8: the FPU's integer type, a sign and
// 10 bits of magnitude laid over FP16, in the 16-bit view of DST (for 10-bit activations, see layer_sfpu.hpp "wide").
inline void quant_sm8_lm_init(InstrModLoadStore store = InstrModLoadStore::INT32) {
    ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>();
    ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG4, RNE_MAGIC_BITS);
    ckernel::sfpu::_sfpu_load_imm32_(p_sfpu::LREG5, 0u - RNE_MAGIC_BITS);
    // InstructionTemplate[0]: LReg[VD] = LReg[VC] + LReg[VB] with VC = -magic; the macro fills in VB and VD with the
    // row register.
    TTI_SFPIADD(0, p_sfpu::LREG5, 12, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
    // InstructionTemplate[1]: VD = VA * VB + VC with VA = 2^k, VC = magic; the macro fills in VB and VD.
    TTI_SFPMAD(SCALE_LREG_ID, p_sfpu::LREG0, p_sfpu::LREG4, 13, 0);
    // Macro 0. Sub-unit byte: 0x80 = the row register is VB, bits 5:3 = delay, bits 2:0 = 4 + template (3 = store).
    constexpr uint simple_bits = 0x80 | (3 << 3) | 4;  // template 0, executes in slot 2r + 4
    constexpr uint mad_bits = 0x80 | (0 << 3) | 5;     // template 1, executes in slot 2r + 1
    constexpr uint round_bits = 0;
    constexpr uint store_bits = (5 << 3) | 3;  // executes in slot 2r + 6
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
    TTI_SFPCONFIG(0, 4 + 0, 0);
    TTI_SFPNOP;
    // Misc: StoreMod0 = `store`, delays count issued instructions on all four sub-units.
    TT_SFPCONFIG(0xF00 | static_cast<uint>(store), 8, 1);
    TTI_SFPNOP;
}

inline void quant_sm8_lm_body() {
    // SFPLOADMACRO does not stall for an FPU write to Dst: at least 3 unrelated instructions in between; the
    // wrapper's STALLWAIT holds back SFPU instructions only (not Tensix NOPs), so these are SFPNOPs, issued after the
    // stall is released
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
#define ZKML_LM_ROW(d) TT_SFPLOADMACRO((0 << 2) | ((d) & 3), InstrModLoadStore::FP32, ADDR_MOD_7, 2 * (d))
#define ZKML_LM_CAST(d) \
    TT_SFPCAST(p_sfpu::LREG0 + ((d) & 3), p_sfpu::LREG0 + ((d) & 3), sfpi::SFPCAST_MOD1_INT32_TO_SM32)
    ZKML_LM_ROW(0);
    TTI_SFPNOP;
    ZKML_LM_ROW(1);
    TTI_SFPNOP;
#pragma GCC unroll 30
    for (int d = 2; d < 32; d++) {
        // the loop is unrolled, so (d & 3) is a constant per iteration; the macros need it as an immediate
        TT_SFPLOADMACRO((0 << 2) | (d & 3), InstrModLoadStore::FP32, ADDR_MOD_7, 2 * d);
        TT_SFPCAST(p_sfpu::LREG0 + ((d - 2) & 3), p_sfpu::LREG0 + ((d - 2) & 3), sfpi::SFPCAST_MOD1_INT32_TO_SM32);
    }
    // slots 64 .. 70: the casts of rows 30 and 31 and the store of row 31 (slot 68)
    TTI_SFPNOP;
    ZKML_LM_CAST(30);
    TTI_SFPNOP;
    ZKML_LM_CAST(31);
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
#undef ZKML_LM_ROW
#undef ZKML_LM_CAST
}

inline void quant_sm8_lm_tile(uint32_t idst) {
    _llk_math_eltwise_unary_sfpu_params_(quant_sm8_lm_body, idst, VectorMode::None);
}

// One face of a tile: 8 iterations of 4 rows x 8 lanes, SFPI code (the conditionals need the condition codes).
template <int ITERATIONS = 8>
inline void quant32_face() {
    const sfpi::vFloat scale = sfpi::l_reg[SCALE_LREG];
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat v = sfpi::vFloat(sfpi::dst_reg[0]) * scale;  // exact: 2^k
        const sfpi::vFloat a = sfpi::abs(v);
        sfpi::vInt q;
        v_if(a < 8388608.0f) {
            // RNE of a < 2^23 in the adder: 2^23 + RNE(a), also when it carries into 2^24.
            const sfpi::vFloat m = a + 8388608.0f;
            q = sfpi::vInt(m.get()) - 0x4B000000;  // the bits of m
        }
        v_else {
            // An integer already: significand (24 bits, unit bit included) << (exponent - 23), with exponent in [23,
            // 30].
            const sfpi::vUInt significand(sfpi::exman(a, sfpi::MantissaMode::WithUnitBit).get());
            q = sfpi::vInt(sfpi::shft(significand, sfpi::exexp(a) - 23));
        }
        v_endif;
        v_if(v < 0.0f) { q = -q; }
        v_endif;
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = q;
        sfpi::dst_reg++;
    }
    sfpi::l_reg[SCALE_LREG] = scale;  // unchanged; restores it should the compiler have used LReg7 for a temporary
}

#endif  // TRISC_MATH

// ----- Compute API (call through MATH(...)) -----

#ifdef TRISC_MATH

// Once, after absmax_to_scaler() and before the first quant_small_tile().
template <bool INT8_OUT, bool SIGN_MAG = false>
inline void quant_small_init() {
    ckernel::llk_math_eltwise_binary_sfpu_init<SfpuType::quant_int32>(quant_small_constants<INT8_OUT, SIGN_MAG>);
}

template <bool INT8_OUT, bool SIGN_MAG = false>
inline void quant_small_tile(uint32_t idst) {
    ::ckernel::_sfpu_binary_check_<DST_SYNC_MODE>(idst, idst, idst, VectorMode::RC);
    _llk_math_eltwise_binary_sfpu_params_(quant_small_face<INT8_OUT, SIGN_MAG>, idst, idst, idst, VectorMode::RC);
}

// Once, after absmax_to_scaler() and before the first quant_sm8_tile(). The output tile goes to a CB of format Int8.
inline void quant_sm8_init() { ckernel::llk_math_eltwise_binary_sfpu_init<SfpuType::quant_int32>(quant_sm8_constants); }

inline void quant_sm8_tile(uint32_t idst) {
    ::ckernel::_sfpu_binary_check_<DST_SYNC_MODE>(idst, idst, idst, VectorMode::RC);
    _llk_math_eltwise_binary_sfpu_params_(quant_sm8_face<8>, idst, idst, idst, VectorMode::RC);
}

// Once, after absmax_to_scaler() and before the first quant32_tile().
inline void quant32_init() { ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>(); }

inline void quant32_tile(uint32_t idst) { _llk_math_eltwise_unary_sfpu_params_(quant32_face<8>, idst, VectorMode::RC); }

#endif  // TRISC_MATH

}  // namespace zkml::sfpu
