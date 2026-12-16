// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The hardware start-up of the compute kernels of this library: tt-metal's `compute_kernel_hw_startup`, and the state of the Tensix
// coprocessor that it does not set and that the kernels need.
//
// A program launch does not reset the coprocessor: a configuration register that neither the firmware nor the kernel writes keeps the
// value the LAST kernel on that core left, of whatever program (only a reset of the card clears it). One such register matters here:
//
//   DEST_ACCESS_CFG.remap_addrs, .swizzle_32b    tt-metal's untilize (`pack_untilize_init`, so `ttnn.to_layout`, slice, permute,
//       convolution, pooling, ...) sets both to read DST in strides of 16 rows, and nothing clears them afterwards. They change where
//       the 16-bit rows of DST lie relative to the 32-bit ones. Code that uses one view only does not notice; the 10-bit activations
//       use both (16-bit tiles of activations next to 32-bit accumulators), and with the bits set whole tile rows of their results
//       are wrong (rows 0..3 and 16..23). Found on a card on which ttnn had run before (docs/audit.md of tt-zkml, section 23).
//
// So every compute kernel calls `zkml::hw_startup` instead of `compute_kernel_hw_startup`.

#pragma once

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"

namespace zkml {

ALWI void hw_startup(uint32_t icb, uint32_t ocb) {
    compute_kernel_hw_startup(icb, ocb);
#ifndef ARCH_QUASAR
    MATH((llk_math_reconfig_remap(false)));  // linear DST addressing: remap_addrs = 0, swizzle_32b = 0
#endif
}

}  // namespace zkml
