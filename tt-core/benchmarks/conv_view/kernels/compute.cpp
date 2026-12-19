// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// A convolution without a matrix of windows: out (MT x NT tiles) = sum over the taps t of X[rows shifted by d_t] @ W_t.
//
// mode 0 ("gathered"): c_0 holds the matrix of windows as tiles, [MT][T * CT] (what a gather makes), and every product is the
//   int8 matmul of two tiles, as execute_conv_network does it.
// mode 1 ("view"): c_0 holds the feature map itself, ROW-MAJOR: a row per position, `stride` bytes (its channels) per row.
//   The activation tile of (tile row m, tap t, channel tile c) is the 32 rows from `first_row[t] + 32 m` on and the 32
//   bytes from `32 c` on of each: unpacker 1 reads it in place, in its tileize mode (16 datums of a row, then on by
//   `stride` bytes: UNPACR in the ISA documentation, `DiscontiguousInputRows`), a face per UNPACR, as tt-llk's
//   `_llk_unpack_tilize_` does for unpacker 0. The weights are tiles in both modes (unpacker 0, one UNPACR).
//
// Compile args: MT, NT. Runtime args: 0 mode, 1 taps T, 2 CT (channel tiles), 3 stride (bytes of a row, a multiple of 16),
// 4 passes (the whole computation is repeated; for the timing), 5.. the first row of every tap.
// CBs: c_0 = X (Int8 pages of 1024 bytes), c_1 = W (Int8 tiles, [T * CT][NT]), c_16 = the MT * NT output tiles (Int32).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t MT = get_compile_time_arg_val(0), NT = get_compile_time_arg_val(1);
constexpr uint32_t C0 = tt::CBIndex::c_0, C1 = tt::CBIndex::c_1, C16 = tt::CBIndex::c_16;

#ifdef TRISC_UNPACK
using namespace ckernel;
using namespace ckernel::unpacker;

// Unpacker 1 into its tileize mode: a face is 16 rows of 16 datums, a row every `stride` bytes.
inline void view_init(uint32_t stride) {
    const uint32_t units = stride >> 4;  // 16-byte units
    // the tile descriptor of unpacker 1: X dim 16 (so Z = 1 is the next 16 datums of a row: the right face), Y dim 1
    cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32, 16, 0xffff0000>(16);
    cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1, 0, 0x0000ffff>(1);
    cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1, 16, 0xffff0000>(4);
    TTI_SETADCXX(p_setadc::UNP_B, 16 * 16 - 1, 0x0);  // 256 datums per UNPACR: a face
    cfg_reg_rmw_tensix<THCON_SEC1_REG2_Tileize_mode_RMW>(1);
    cfg_reg_rmw_tensix<THCON_SEC1_REG2_Shift_amount_cntx0_ADDR32, 16, 0x0fff0000>(units);  // the row stride, 12 bits
    // from the top faces to the bottom ones: 16 rows on, less the 32 datums that Z = 2 adds
    const uint32_t down = units * 16 - 2;
    TT_SETDMAREG(0, LOWER_HALFWORD(down), 0, LO_16(p_gpr_unpack::TMP0));
    TT_SETDMAREG(0, UPPER_HALFWORD(down), 0, HI_16(p_gpr_unpack::TMP0));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TTI_WRCFG(p_gpr_unpack::TMP0, p_cfg::WRCFG_32b, SCRATCH_SEC0_val_ADDR32);
}

// SrcA: the tile at `a` (one UNPACR). SrcB: the view at `b` (four faces). Addresses in 16-byte units, as a CB has them, less 1.
inline void view_unpack(uint32_t a, uint32_t b) {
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
    TTI_UNPACR(SrcA, 0, 0, 0, 0, 1, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
#endif

void kernel_main() {
    const uint32_t mode = get_arg_val<uint32_t>(0), T = get_arg_val<uint32_t>(1), CT = get_arg_val<uint32_t>(2);
    const uint32_t stride = get_arg_val<uint32_t>(3), passes = get_arg_val<uint32_t>(4);
    CircularBuffer x(C0), w(C1), out(C16);

    compute_kernel_hw_startup<SrcOrder::Reverse>(C0, C1, C16);  // in0 -> SrcB (the activations), in1 -> SrcA (the weights)
    matmul_init(C0, C1);
    x.wait_front(get_arg_val<uint32_t>(5 + T));  // the pages of X
    w.wait_front(T * CT * NT);
    out.reserve_back(MT * NT);
    if (mode == 1) {
        UNPACK((view_init(stride)));
    }
    for (uint32_t pass = 0; pass < passes; pass++) {
        for (uint32_t o = 0; o < MT * NT; o++) {
            const uint32_t m = o / NT, n = o % NT;
            tile_regs_acquire();
            for (uint32_t t = 0; t < T; t++) {
                for (uint32_t c = 0; c < CT; c++) {
                    const uint32_t wt = (t * CT + c) * NT + n;
                    if (mode == 0) {
                        matmul_tiles(C0, C1, m * (T * CT) + t * CT + c, wt, 0);
                    } else {
                        UNPACK(({
                            const uint32_t row = get_arg_val<uint32_t>(5 + t) + 32 * m;
                            const uint32_t a = get_local_cb_interface(C1).fifo_rd_ptr - 1 + wt * get_local_cb_interface(C1).fifo_page_size;
                            const uint32_t b = get_local_cb_interface(C0).fifo_rd_ptr - 1 + ((row * stride + 32 * c) >> 4);
                            view_unpack(a, b);
                        }));
                        MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(0)));
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, C16, o);
            tile_regs_release();
        }
    }
    out.push_back(MT * NT);
}
