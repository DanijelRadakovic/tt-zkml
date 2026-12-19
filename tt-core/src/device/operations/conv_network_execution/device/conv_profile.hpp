// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"

// Cycle counters for the kernels of execute_conv_network, for tt-metal's device profiler (TT_METAL_DEVICE_PROFILER=1).
//
// A zone of the profiler (`DeviceZoneScopedN`) is two markers in a buffer of 250 per RISC-V and program: enough for a few
// zones per layer, not for the steps inside a band. A counter adds up the cycles of a scope over the whole program
// (`ZKML_COUNT(counter)`) and is written once, at the end of the kernel, as a value of the profiler
// (`ZKML_COUNT_EMIT("NAME", counter)`: a row `TS_DATA` of profile_log_device.csv, the cycles in its `data` column).
// Without the profiler: nothing (no code, no data).
//
// On the three RISC-Vs of the compute kernel a scope measures what THAT RISC-V does in it (the unpacker, the math, the
// packer: each has its own copy of the counters), which includes waiting for the one in front of it.

#if defined(PROFILE_KERNEL) && !defined(DISPATCH_KERNEL)

namespace zkml::prof {

inline __attribute__((always_inline)) uint32_t now() {
    return reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L)[kernel_profiler::WALL_CLOCK_LOW_INDEX];
}

struct Count {
    uint32_t& sum;
    uint32_t start;
    inline __attribute__((always_inline)) explicit Count(uint32_t& s) : sum(s), start(now()) {}
    inline __attribute__((always_inline)) ~Count() { sum += now() - start; }
};

}  // namespace zkml::prof

#define ZKML_COUNTER(name) static uint32_t name = 0
#define ZKML_COUNT_CAT2(a, b) a##b
#define ZKML_COUNT_CAT(a, b) ZKML_COUNT_CAT2(a, b)
#define ZKML_COUNT(counter) zkml::prof::Count ZKML_COUNT_CAT(zkml_count_, __LINE__)(counter)
#define ZKML_COUNT_EMIT(name, counter) DeviceTimestampedData(name, static_cast<uint64_t>(counter))

#else

#define ZKML_COUNTER(name) static_assert(true, "")
#define ZKML_COUNT(counter) (void)0
#define ZKML_COUNT_EMIT(name, counter) (void)0

#endif
