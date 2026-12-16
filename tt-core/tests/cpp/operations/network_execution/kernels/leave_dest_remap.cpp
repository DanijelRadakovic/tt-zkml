// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// What a tt-metal untilize leaves on a core: DEST_ACCESS_CFG.remap_addrs and .swizzle_32b set (`pack_untilize_init` sets them and
// nothing clears them; a program launch does not reset the coprocessor). For the test that the kernels of this library do not depend
// on it (test_execute_network.cpp, `TheDestRemapOfAnEarlierProgram`; hw_startup.hpp).

#include "api/compute/common.h"
#include "api/compute/pack_untilize.h"

void kernel_main() { MATH((llk_math_reconfig_remap(true))); }
