// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// Stress test: may the source of a NoC write be overwritten as soon as `noc_async_writes_flushed()` returns? See kernels/stress.cpp.
//
// Usage:  zkml_noc_flush_stress <mode 0|1|2> <group: far | N> <senders> <bytes> <K> <dram 0|1> <iterations> [risc 0|1 = 1]
//   group far   two cores, the first and the last of the grid; N: the first N worker cores (row by row)
//   senders     the first S cores of the group run the test at the same time; every sender writes to every core of the group
//               (its own included, as the exchange of execute_network does), or to its own 16 pages of a DRAM buffer
// Output: one line per sender and a line `total`.

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <fmt/core.h>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "common/kernel_path.hpp"

using namespace tt::tt_metal;

int main(int argc, char** argv) {
    if (argc < 8) {
        fmt::print(stderr, "usage: {} <mode 0|1|2> <far|N> <senders> <bytes> <K> <dram 0|1> <iterations> [risc]\n", argv[0]);
        return 2;
    }
    const uint32_t mode = std::atoi(argv[1]);
    const std::string group_arg = argv[2];
    const uint32_t S = std::atoi(argv[3]), bytes = std::atoi(argv[4]), K = std::atoi(argv[5]), to_dram = std::atoi(argv[6]);
    const uint32_t iters = std::atoi(argv[7]);
    const int risc = argc > 8 ? std::atoi(argv[8]) : 1;
    constexpr uint32_t PAGE = 4096, RES_WORDS = 64, MAX_SENDERS = 64;
    if (S == 0 || S > MAX_SENDERS || K == 0 || bytes % 64 != 0 || K * bytes > (to_dram ? 16 * PAGE : 16384) || (to_dram && bytes > PAGE)) {
        fmt::print(stderr, "bad arguments (K * bytes <= 16384, to DRAM: bytes <= 4096 and K <= 16; at most {} senders)\n", MAX_SENDERS);
        return 2;
    }

    SetRootDir(ZKML_TT_METAL_HOME);
    auto dev = distributed::MeshDevice::create_unit_mesh(0);
    const auto grid = dev->compute_with_storage_grid_size();
    std::vector<CoreCoord> group;
    if (group_arg == "far") {
        group = {{0, 0}, {grid.x - 1, grid.y - 1}};
    } else {
        const uint32_t N = std::atoi(group_arg.c_str());
        for (uint32_t y = 0; y < grid.y && group.size() < N; y++) {
            for (uint32_t x = 0; x < grid.x && group.size() < N; x++) {
                group.push_back({x, y});
            }
        }
    }
    if (S > group.size()) {
        fmt::print(stderr, "more senders than cores in the group\n");
        return 2;
    }

    const distributed::DeviceLocalBufferConfig dram_cfg{.page_size = PAGE, .buffer_type = BufferType::DRAM};
    const distributed::DeviceLocalBufferConfig res_cfg{.page_size = RES_WORDS * 4, .buffer_type = BufferType::DRAM};
    auto dram_buf = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(MAX_SENDERS) * 16 * PAGE}, dram_cfg, dev.get());
    auto res_buf = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = MAX_SENDERS * RES_WORDS * 4}, res_cfg, dev.get());

    Program program = CreateProgram();
    std::set<CoreRange> ranges;
    for (const auto& c : group) {
        ranges.insert(CoreRange(c));
    }
    const CoreRangeSet cores(ranges);
    const uint32_t sizes[4] = {16 * PAGE, MAX_SENDERS * 16384, 16 * PAGE, RES_WORDS * 4};
    for (uint32_t cb = 0; cb < 4; cb++) {
        CreateCircularBuffer(
            program, cores, CircularBufferConfig(sizes[cb], {{cb, tt::DataFormat::Float32}}).set_page_size(cb, sizes[cb]));
    }
    std::vector<uint32_t> ct_args;
    TensorAccessorArgs(*dram_buf->get_backing_buffer()).append_to(ct_args);
    TensorAccessorArgs(*res_buf->get_backing_buffer()).append_to(ct_args);
    const auto kernel = CreateKernel(
        program,
        zkml::common::kernel_path(__FILE__, "kernels/stress.cpp"),
        cores,
        DataMovementConfig{
            .processor = risc == 0 ? DataMovementProcessor::RISCV_0 : DataMovementProcessor::RISCV_1,
            .noc = risc == 0 ? NOC::RISCV_0_default : NOC::RISCV_1_default,
            .compile_args = ct_args});
    for (uint32_t i = 0; i < group.size(); i++) {
        std::vector<uint32_t> a = {
            mode,
            static_cast<uint32_t>(res_buf->address()),
            i < S ? i : 0u,
            i < S ? iters : 0u,
            bytes,
            K,
            to_dram,
            static_cast<uint32_t>(dram_buf->address()),
            i < S ? i : 0u,
            static_cast<uint32_t>(group.size())};
        for (const auto& c : group) {
            const auto v = dev->worker_core_from_logical_core(c);
            a.insert(a.end(), {static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y)});
        }
        SetRuntimeArgs(program, kernel, group[i], a);
    }

    auto& cq = dev->mesh_command_queue();
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(dev->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);
    std::vector<uint32_t> raw;
    distributed::EnqueueReadMeshBuffer(cq, raw, res_buf, true);

    const char* names[3] = {"none", "flushed", "barrier"};
    uint64_t n = 0, bad_it = 0, bad_w = 0, over = 0, prev = 0, other = 0;
    double us = 0;
    const double mhz = dev->get_clock_rate_mhz();
    for (uint32_t s = 0; s < S; s++) {
        const uint32_t* o = raw.data() + s * RES_WORDS;
        n += o[2], bad_it += o[3], bad_w += o[4], over += o[12], prev += o[13], other += o[14];
        const double t = (o[15] | (static_cast<uint64_t>(o[16]) << 32)) / mhz;
        us = t > us ? t : us;
        if (o[4] != 0) {
            fmt::print(
                "sender {} xy {} {}: wrong iterations {} of {}, wrong words {} (index {}..{}); first: iteration {} destination {} word {} "
                "found {:#x} expected {:#x}\n",
                s, o[0], o[1], o[3], o[2], o[4], o[10], o[11], o[5], o[6], o[7], o[8], o[9]);
        }
    }
    fmt::print(
        "total wait={} risc={} group={} senders={} bytes={} K={} dest={} iterations={} wrong_iterations={} wrong_words={} "
        "(overwrite {} previous {} other {}) us_per_iteration={:.2f}\n",
        names[mode < 3 ? mode : 0], risc, group_arg, S, bytes, K, to_dram ? "dram" : "l1", n, bad_it, bad_w, over, prev, other,
        S ? us / (n / S ? n / S : 1) : 0.0);

    dram_buf.reset();
    res_buf.reset();
    dev->close();
    return bad_w != 0;
}
