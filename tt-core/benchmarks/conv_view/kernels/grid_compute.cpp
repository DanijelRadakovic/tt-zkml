// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// One core of a 3 x 3 convolution (padding 1, stride 1) that reads its windows in place (compute.cpp, mode "view"), on a
// grid of cores: this core has `MT` tile rows of the output (positions) and `NC` tile columns (output channels).
//
// c_0: the rows of the row-major padded map the core needs (from the first row of its first output tile), `stride` bytes a
// row. c_1: the weights of its columns, tiles [9 * CT][NC]. c_16: a ring; an output tile is pushed as soon as it is packed,
// in the order (tile row, tile column).
// Runtime args: 0 CT, 1 stride, 2 MT, 3 NC, 4 the width of the padded image, 5 the pages of c_0.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t C0 = tt::CBIndex::c_0, C1 = tt::CBIndex::c_1, C16 = tt::CBIndex::c_16;

#ifdef TRISC_UNPACK
using namespace ckernel;
using namespace ckernel::unpacker;

inline void view_init(uint32_t stride) {
    const uint32_t units = stride >> 4;
    cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32, 16, 0xffff0000>(16);
    cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1, 0, 0x0000ffff>(1);
    cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1, 16, 0xffff0000>(4);
    TTI_SETADCXX(p_setadc::UNP_B, 16 * 16 - 1, 0x0);
    cfg_reg_rmw_tensix<THCON_SEC1_REG2_Tileize_mode_RMW>(1);
    cfg_reg_rmw_tensix<THCON_SEC1_REG2_Shift_amount_cntx0_ADDR32, 16, 0x0fff0000>(units);
    const uint32_t down = units * 16 - 2;
    TT_SETDMAREG(0, LOWER_HALFWORD(down), 0, LO_16(p_gpr_unpack::TMP0));
    TT_SETDMAREG(0, UPPER_HALFWORD(down), 0, HI_16(p_gpr_unpack::TMP0));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TTI_WRCFG(p_gpr_unpack::TMP0, p_cfg::WRCFG_32b, SCRATCH_SEC0_val_ADDR32);
}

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
    TTI_UNPACR(SrcB, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    TTI_UNPACR(SrcB, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    if (0 == unp_cfg_context) {
        TTI_CFGSHIFTMASK(1, 0b011, 32 - 1, 0, 0b11, THCON_SEC1_REG3_Base_address_ADDR32);
    } else {
        TTI_CFGSHIFTMASK(1, 0b011, 32 - 1, 0, 0b11, THCON_SEC1_REG3_Base_cntx1_address_ADDR32);
    }
    TTI_NOP;
    TTI_UNPACR(SrcB, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    TTI_UNPACR(SrcB, 0b00010001, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    TTI_UNPACR(SrcA, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
#endif

void kernel_main() {
    const uint32_t CT = get_arg_val<uint32_t>(0), stride = get_arg_val<uint32_t>(1), MT = get_arg_val<uint32_t>(2);
    const uint32_t NC = get_arg_val<uint32_t>(3), pw = get_arg_val<uint32_t>(4);
    CircularBuffer x(C0), w(C1), out(C16);
    compute_kernel_hw_startup<SrcOrder::Reverse>(C0, C1, C16);
    matmul_init(C0, C1);
    x.wait_front(get_arg_val<uint32_t>(5));
    w.wait_front(9 * CT * NC);
    UNPACK((view_init(stride)));
    for (uint32_t m = 0; m < MT; m++) {
        for (uint32_t n = 0; n < NC; n++) {
            out.reserve_back(1);
            tile_regs_acquire();
            for (uint32_t t = 0; t < 9; t++) {
                for (uint32_t c = 0; c < CT; c++) {
                    UNPACK(({
                        const uint32_t row = (t / 3) * pw + t % 3 + 32 * m;
                        const uint32_t a = get_local_cb_interface(C1).fifo_rd_ptr - 1 + ((t * CT + c) * NC + n) * get_local_cb_interface(C1).fifo_page_size;
                        const uint32_t b = get_local_cb_interface(C0).fifo_rd_ptr - 1 + ((row * stride + 32 * c) >> 4);
                        view_unpack(a, b);
                    }));
                    MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(0)));
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, C16);
            tile_regs_release();
            out.push_back(1);
        }
    }
}
