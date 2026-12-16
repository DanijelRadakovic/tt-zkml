// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The FPU's integer matmul with operands wider than the unpackers deliver: C (MT x NT tiles) = A (MT x KT) * B (KT x NT).
//
// The FPU's integer type ("integer 8" of the ISA documentation) has a sign and TEN bits of magnitude; it is laid over the FP16 type with a
// fixed raw exponent of 16. An unpacker makes it only from Int8 (+-127) or UInt8 (0 .. 255) tiles. Here the two input buffers are Float16
// buffers whose halves the host has written as sign | exponent 16 | magnitude: the unpackers pass FP16 through unchanged, and with the INT8
// math turned on by hand the FPU reads those datums as integers. c_0 (A, the activations) goes to SrcB, which the documentation says is
// used with all ten bits; c_1 (B, the weights) goes to SrcA, of which it says only the low eight bits of magnitude are used.
//
// Compile args: MT, NT. Runtime args: KT. CBs: c_0 = A, c_1 = B (Float16), c_16 = the MT * NT output tiles (Int32).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t kt = get_arg_val<uint32_t>(0);
    constexpr uint32_t mt = get_compile_time_arg_val(0);
    constexpr uint32_t nt = get_compile_time_arg_val(1);
    constexpr uint32_t C0 = tt::CBIndex::c_0, C1 = tt::CBIndex::c_1, C16 = tt::CBIndex::c_16;
    CircularBuffer cb_a(C0), cb_b(C1), cb_out(C16);

    compute_kernel_hw_startup<SrcOrder::Reverse>(C0, C1, C16);  // in0 -> SrcB, in1 -> SrcA
    // the unpackers stay as they are (FP16 in, FP16 out); the math is told that both operands are integers, which turns the INT8 math on
    MATH((_llk_math_reconfig_data_format_<DST_ACCUM_MODE, false>(static_cast<uint32_t>(DataFormat::Int8), static_cast<uint32_t>(DataFormat::Int8))));
    matmul_init(C0, C1);
    cb_a.wait_front(mt * kt);
    cb_b.wait_front(kt * nt);
    cb_out.reserve_back(mt * nt);
    tile_regs_acquire();
    for (uint32_t k = 0; k < kt; k++) {
        for (uint32_t m = 0; m < mt; m++) {
            for (uint32_t n = 0; n < nt; n++) {
                matmul_tiles(C0, C1, m * kt + k, k * nt + n, m * nt + n);
            }
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < mt * nt; i++) {
        pack_tile<true>(i, C16, i);
    }
    tile_regs_release();
    cb_out.push_back(mt * nt);
}
