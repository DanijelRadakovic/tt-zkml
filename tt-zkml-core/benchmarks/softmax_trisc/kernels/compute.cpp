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
#include "softmax_rows.hpp"

// clang-format off
/**
 * @brief The requantization sweep of a softmax layer of execute_network (`requant_softmax_pass_rt<true>`: the float requantizer, the Int8
 *        packer, a band of 32 rows packed before anything is pushed) with the softmax of the band done in five ways. Benchmark only.
 *
 * The accumulator (`c_0`, Int32 tiles, sign-magnitude) is resident and holds values in [-127, 127]; the scaler in LReg7 is 2^0, so the
 * requantized bytes are those values. Every band is pushed to `c_16`, which the writer sends to DRAM.
 *
 * | Variant | The softmax of a band |
 * |---|---|
 * | 0 none | not computed (what the sweep costs without it) |
 * | 1 pack | the operation's: `zkml::act::softmax` on the pack RISC-V |
 * | 2 split3 | rows 0..10 on the pack RISC-V, 11..21 on the unpack RISC-V, 22..31 on the math RISC-V. The pack RISC-V waits for the packer, sends the address of the band to the other two (hardware mailboxes) and waits for a word from each |
 * | 3 vmax | the largest value of every row from the vector unit: after the requantization of a block (3 tiles at most), a sweep folds the tiles of the block into 8 lanes per row with SFPSWAP and stores them in DST tile 3, which is packed to `c_17`; the pack RISC-V takes the maximum of those 8 bytes per block and does the two remaining passes |
 * | 4 split3 + vmax | both |
 * | 5 pack_copy | variant 1 with the benchmark's copy of the row code (that copy against the original) |
 *
 * **Compile-time args:** 0 Mt, 1 Nt, 2 variant. **Runtime args:** 0 repetitions.
 * **CBs:** `c_0` accumulator (Mt * Nt Int32 tiles), `c_1` the table of exp (one UInt8 page), `c_16` the output ring (Mt * Nt UInt8 tiles),
 * `c_17` the row maxima (one UInt8 page per block of a band), `c_18` the result page.
 * **Result words:** 0/1 cycles on the pack RISC-V from "the accumulator is in L1" to the last push (lo/hi), 2 repetitions.
 */
// clang-format on

using namespace zkml::stages;

constexpr uint32_t Mt = get_compile_time_arg_val(0);
constexpr uint32_t Nt = get_compile_time_arg_val(1);
constexpr uint32_t VARIANT = get_compile_time_arg_val(2);
constexpr bool VMAX = VARIANT == 3 || VARIANT == 4;
constexpr bool SPLIT = VARIANT == 2 || VARIANT == 4;
constexpr uint32_t BLOCK = VMAX ? 3 : DST_TILES;  // DST tile 3 holds the row maxima of a block
constexpr uint32_t BLOCKS = (Nt + BLOCK - 1) / BLOCK;
constexpr uint32_t c_acc = 0, c_lut = 1, c_out = 16, c_max = 17, c_res = 18;
constexpr uint32_t tile_bytes = 1024;
constexpr uint32_t ROWS_PACK = 11, ROWS_UNPACK = 22;  // pack: [0, 11), unpack: [11, 22), math: [22, 32)

#ifdef TRISC_MATH
// The largest value per row of the `n` requantized tiles in DST tiles 0 .. n - 1 (sign-magnitude int32, which SFPSWAP compares as such),
// folded over the columns into 8 lanes per row: per group of 4 rows, the 4 loads of a tile (left and right face, even and odd columns)
// go into the running maximum in LReg1, which is stored in the even columns of the left faces of DST tile 3. A register is loaded at
// least two instructions before the SFPSWAP that reads it (see SFPSWAP.md: its first-cycle reads are not covered by the stalling).
inline void row_max_body(uint32_t n) {
    constexpr auto fmt = InstrModLoadStore::INT32;
#pragma GCC unroll 8
    for (uint32_t g = 0; g < 8; g++) {
        const uint32_t row = (g >= 4 ? 32u : 0u) + 4 * (g & 3);
        TT_SFPLOAD(p_sfpu::LREG1, fmt, ADDR_MOD_7, row);
        for (uint32_t t = 0; t < n; t++) {
            const uint32_t a = t * 64 + row;
            TT_SFPLOAD(p_sfpu::LREG0, fmt, ADDR_MOD_7, a);
            TT_SFPLOAD(p_sfpu::LREG2, fmt, ADDR_MOD_7, a + 2);
            TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);
            TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG1, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);
            TT_SFPLOAD(p_sfpu::LREG0, fmt, ADDR_MOD_7, a + 16);
            TT_SFPLOAD(p_sfpu::LREG2, fmt, ADDR_MOD_7, a + 18);
            TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);
            TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG1, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);
        }
        TTI_SFPNOP;
        TT_SFPSTORE(p_sfpu::LREG1, fmt, ADDR_MOD_7, 3 * 64 + row);
    }
}
inline void row_max_block(uint32_t n) { _llk_math_eltwise_unary_sfpu_params_(row_max_body, 0, VectorMode::RC_custom, n); }
#endif

#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
// what the pack RISC-V sent once: the pages of the row maxima (the table of exp is copied at once)
inline const uint8_t* peer_maxes = nullptr;
inline void peer_begin() {
    const uint32_t table = ckernel::mailbox_read(ckernel::ThreadId::PackThreadId);
    const uint32_t maxes = ckernel::mailbox_read(ckernel::ThreadId::PackThreadId);
    invalidate_l1_cache();
    bench::copy_table(reinterpret_cast<const uint8_t*>(table));
    peer_maxes = reinterpret_cast<const uint8_t*>(maxes);
}
inline void peer_rows(uint32_t r0, uint32_t r1) {
    uint8_t* band = reinterpret_cast<uint8_t*>(ckernel::mailbox_read(ckernel::ThreadId::PackThreadId));  // blocks until the band is in L1
    invalidate_l1_cache();
    bench::rows(band, Nt, tile_bytes, r0, r1, VMAX ? peer_maxes : nullptr, BLOCKS);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, 1);
}
#endif

#ifdef TRISC_PACK
inline uint64_t t0 = 0;
inline void pack_begin() {
    zkml::act::begin(c_lut, 1);  // waits for the table
    zkml::act::state.table = zkml::act::state.bank;
    zkml::act::state.softmax = true;
    if (VARIANT >= 2) {
        bench::copy_table(zkml::act::state.bank);
    }
    if (SPLIT) {
        const uint32_t table = reinterpret_cast<uint32_t>(zkml::act::state.bank);
        const uint32_t maxes = reinterpret_cast<uint32_t>(zkml::act::reserved_bytes(c_max));
        ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, table);
        ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, maxes);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, table);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, maxes);
    }
    // the clock starts when the reader has delivered the accumulator
    volatile tt_l1_ptr uint32_t* received = get_cb_tiles_received_ptr(c_acc);
    while (static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(received))) < Mt * Nt) {
    }
    t0 = get_timestamp();
}
inline void pack_band() {
    if (VARIANT == 1) {
        zkml::act::softmax(c_out, Nt);
        return;
    }
    ckernel::tensix_sync();  // the packer has written the band (and the row maxima)
    invalidate_l1_cache();
    uint8_t* band = zkml::act::reserved_bytes(c_out);
    if (SPLIT) {
        ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, reinterpret_cast<uint32_t>(band));
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, reinterpret_cast<uint32_t>(band));
    }
    bench::rows(band, Nt, tile_bytes, 0, SPLIT ? ROWS_PACK : 32, VMAX ? zkml::act::reserved_bytes(c_max) : nullptr, BLOCKS);
    if (SPLIT) {
        [[maybe_unused]] const uint32_t a = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        [[maybe_unused]] const uint32_t b = ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);
    }
}
inline void pack_end(uint32_t reps) {
    const uint64_t cycles = get_timestamp() - t0;
    llk_wait_for_free_tiles<false, false, false>(c_res, 1);
    volatile uint32_t* r = reinterpret_cast<volatile uint32_t*>(zkml::act::reserved_bytes(c_res));
    r[0] = static_cast<uint32_t>(cycles);
    r[1] = static_cast<uint32_t>(cycles >> 32);
    r[2] = reps;
    invalidate_l1_cache();
    [[maybe_unused]] const uint32_t settled = r[2];
    llk_push_tiles<false, false>(c_res, 1);
}
#endif

void kernel_main() {
    const uint32_t reps = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(c_acc, c_out);
    CircularBuffer in(c_acc), out(c_out);

    reconfig_data_format_srca(c_acc);
    MATH((zkml::sfpu::requant_lm_init()));
    MATH((ckernel::sfpu::_sfpu_load_imm32_(zkml::sfpu::SCALE_LREG_ID, 0x3f800000u)));  // the scaler: 2^0
    copy_init(c_acc);
    pack_reconfig_data_format(c_out);
    pack_reconfig_int8_view(c_out);
    if constexpr (VMAX) {
        CircularBuffer(c_max).reserve_back(BLOCKS);  // never pushed: the pages of every band are the same
    }
    PACK((pack_begin()));
    if constexpr (SPLIT) {
        UNPACK((peer_begin()));
        MATH((peer_begin()));
    }

    for (uint32_t rep = 0; rep < reps; rep++) {
        for (uint32_t mt = 0; mt < Mt; mt++) {
            out.reserve_back(Nt);
            if constexpr (VMAX) {
                PACK((get_local_cb_interface(c_max).fifo_wr_tile_ptr = 0));
            }
            for (uint32_t done = 0; done < Nt;) {
                const uint32_t n = Nt - done < BLOCK ? Nt - done : BLOCK;
                const uint32_t first = mt * Nt + done;
                in.wait_front(first + n);
                tile_regs_acquire();
                for (uint32_t i = 0; i < n; i++) {
                    copy_tile(c_acc, first + i, i);
                }
                for (uint32_t i = 0; i < n; i++) {
                    MATH((zkml::sfpu::requant_lm_tile(i)));
                }
                if constexpr (VMAX) {
                    MATH((row_max_block(n)));
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; i++) {
                    pack_tile(i, c_out);
                }
                if constexpr (VMAX) {
                    pack_tile(3, c_max);
                }
                tile_regs_release();
                done += n;
            }
            if constexpr (VARIANT != 0) {
                PACK((pack_band()));
            }
            if constexpr (SPLIT) {
                UNPACK((peer_rows(ROWS_PACK, ROWS_UNPACK)));
                MATH((peer_rows(ROWS_UNPACK, 32)));
            }
            out.push_back(Nt);
        }
    }
    PACK((pack_end(reps)));
}
