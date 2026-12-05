// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The softmax of a layer on a grid of R x C cores: as execute_network does it today (every core of a grid row computes the softmax of the
// complete rows: `full`) against "option B" (every core computes only its slice, and the cores of a grid row agree on the largest value
// and on the sum of every row in two rounds through shared slots in L1: `split`). Two data-movement kernels per core stand for the pack
// RISC-V of the compute kernel (kernels/worker.cpp) and for the writer (kernels/writer.cpp). Not part of the operation.
//
// Usage:  zkml_softmax_split_bench <full|split> <M> <N> <RxC> <gauss|uniform|relu> <e> <iterations>
// Output: one line: the time of one softmax layer (the slowest core, and the mean over the cores), how much of it the cores waited for
// each other, and the comparison of every output byte with `zkml::activation::softmax_row`.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "common/activation.hpp"
#include "common/kernel_path.hpp"

using namespace tt::tt_metal;

int main(int argc, char** argv) {
    if (argc < 8) {
        std::fprintf(stderr, "usage: %s <full|split|splith> <M> <N> <RxC> <gauss|uniform|relu> <e> <iterations>\n", argv[0]);
        return 2;
    }
    const std::string mode_arg = argv[1], dist = argv[5];
    const uint32_t M = std::atoi(argv[2]), N = std::atoi(argv[3]), iters = std::atoi(argv[7]);
    const int e = std::atoi(argv[6]);
    uint32_t R = 0, C = 0;
    if (std::sscanf(argv[4], "%ux%u", &R, &C) != 2 || R == 0 || C == 0 || C > 16 || M % 32 != 0 || N % 32 != 0 || N > 1024 ||
        (M / 32) % R != 0 || (N / 32) % C != 0 || M / 32 / R > 4) {
        std::fprintf(stderr, "bad arguments (R divides M / 32, C <= 16 divides N / 32, at most 4 tile rows per core, N <= 1024)\n");
        return 2;
    }
    const uint32_t mode = mode_arg == "split" ? 1 : (mode_arg == "splith" ? 2 : 0);
    const uint32_t Mt = M / 32, Nt = N / 32, mt = Mt / R;
    const uint32_t e_index = zkml::activation::softmax_exponent_index(e);

    std::vector<int32_t> r(static_cast<size_t>(M) * N);
    uint64_t s = 0x9E3779B97F4A7C15ull;
    auto next = [&] {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>(s >> 11) / static_cast<double>(1ull << 53);
    };
    for (auto& v : r) {
        if (dist == "uniform") {
            v = static_cast<int32_t>(std::floor(next() * 255.0)) - 127;
        } else {
            const double g = std::sqrt(-2.0 * std::log(next() + 1e-300)) * std::cos(6.283185307179586 * next());
            v = std::clamp(static_cast<int32_t>(std::lround(g * 36.0)), -127, 127);
            if (dist == "relu" && v < 0) {
                v = 0;
            }
        }
    }
    std::vector<int32_t> want(r.size());
    for (uint32_t i = 0; i < M; i++) {
        const auto row = zkml::activation::softmax_row(r.data() + static_cast<size_t>(i) * N, N, e_index);
        std::copy(row.begin(), row.end(), want.begin() + static_cast<size_t>(i) * N);
    }
    auto at = [&](uint32_t row, uint32_t col) {
        const uint32_t i = row % 32, j = col % 32;
        return static_cast<size_t>((row / 32) * Nt + col / 32) * 1024 + (i >> 4) * 512 + (j >> 4) * 256 + (i & 15) * 16 + (j & 15);
    };
    std::vector<uint8_t> in_bytes(static_cast<size_t>(1 + Mt * Nt) * 1024, 0);
    std::memcpy(in_bytes.data(), zkml::activation_tables::SOFTMAX_TABLES[e_index], 255 * 2);
    for (uint32_t i = 0; i < M; i++) {
        for (uint32_t j = 0; j < N; j++) {
            const int32_t v = r[static_cast<size_t>(i) * N + j];
            in_bytes[1024 + at(i, j)] = static_cast<uint8_t>(v < 0 ? (0x80 | -v) : v);
        }
    }
    std::vector<uint32_t> in_words(in_bytes.size() / 4);
    std::memcpy(in_words.data(), in_bytes.data(), in_bytes.size());

    SetRootDir(ZKML_TT_METAL_HOME);
    auto dev = distributed::MeshDevice::create_unit_mesh(0);
    const CoreCoord chip = dev->compute_with_storage_grid_size();
    // the placement of the operation: a grid row in whole columns of cores
    const uint32_t w = (C + chip.y - 1) / chip.y, per_col = (C + w - 1) / w;
    if (R * w > chip.x) {
        std::printf("split %s M=%u N=%u grid=%ux%u: n/a (does not fit on the chip)\n", mode_arg.c_str(), M, N, R, C);
        dev->close();
        return 0;
    }
    auto core_of = [&](uint32_t rr, uint32_t c) { return CoreCoord{rr * w + c / per_col, c % per_col}; };

    const distributed::DeviceLocalBufferConfig kb{.page_size = 1024, .buffer_type = BufferType::DRAM};
    const distributed::DeviceLocalBufferConfig res_cfg{.page_size = 256, .buffer_type = BufferType::DRAM};
    auto in_buf = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = in_bytes.size()}, kb, dev.get());
    auto out_buf = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(Mt) * Nt * 1024}, kb, dev.get());
    auto res_buf = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(R) * C * 256}, res_cfg, dev.get());
    auto& cq = dev->mesh_command_queue();
    distributed::EnqueueWriteMeshBuffer(cq, in_buf, in_words, true);

    Program program = CreateProgram();
    std::set<CoreRange> ranges;
    for (uint32_t rr = 0; rr < R; rr++) {
        for (uint32_t c = 0; c < C; c++) {
            ranges.insert(CoreRange(core_of(rr, c)));
        }
    }
    const CoreRangeSet cores(ranges);
    const uint32_t tiles = mt * (mode == 0 ? Nt : Nt / C), rows = 32 * mt;
    const uint32_t slot1 = (16 + rows + 63) & ~63u, slot2 = (16 + 4 * rows + 63) & ~63u;
    const uint32_t sizes[9] = {1024, tiles * 1024, tiles * 1024, 2 * 1024, 2 * 64, C * slot1, C * slot2, 256, rows * 512};
    const uint32_t pages[9] = {1024, tiles * 1024, tiles * 1024, 1024, 64, C * slot1, C * slot2, 256, rows * 512};
    for (uint32_t cb = 0; cb < 9; cb++) {
        CreateCircularBuffer(program, cores, CircularBufferConfig(sizes[cb], {{cb, tt::DataFormat::UInt8}}).set_page_size(cb, pages[cb]));
    }
    std::vector<uint32_t> ct;
    TensorAccessorArgs(*in_buf->get_backing_buffer()).append_to(ct);
    TensorAccessorArgs(*out_buf->get_backing_buffer()).append_to(ct);
    TensorAccessorArgs(*res_buf->get_backing_buffer()).append_to(ct);
    const auto worker = CreateKernel(
        program, zkml::common::kernel_path(__FILE__, "kernels/worker.cpp"), cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = ct});
    const auto writer = CreateKernel(
        program, zkml::common::kernel_path(__FILE__, "kernels/writer.cpp"), cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    for (uint32_t rr = 0; rr < R; rr++) {
        for (uint32_t c = 0; c < C; c++) {
            SetRuntimeArgs(
                program, worker, core_of(rr, c),
                {mode, static_cast<uint32_t>(in_buf->address()), static_cast<uint32_t>(out_buf->address()), static_cast<uint32_t>(res_buf->address()),
                 rr * C + c, mt, Nt, C, rr * mt, c, iters});
            std::vector<uint32_t> wa = {mode != 0 ? iters : 0u, mt, C, c};
            for (uint32_t p = 0; p < C; p++) {
                const auto v = dev->worker_core_from_logical_core(core_of(rr, p));
                wa.insert(wa.end(), {static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y)});
            }
            SetRuntimeArgs(program, writer, core_of(rr, c), wa);
        }
    }
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(dev->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    std::vector<uint32_t> out_words, res;
    distributed::EnqueueReadMeshBuffer(cq, out_words, out_buf, true);
    distributed::EnqueueReadMeshBuffer(cq, res, res_buf, true);
    const uint8_t* out = reinterpret_cast<const uint8_t*>(out_words.data());
    size_t bad = 0;
    for (uint32_t i = 0; i < M; i++) {
        for (uint32_t j = 0; j < N; j++) {
            bad += out[at(i, j)] != static_cast<uint8_t>(want[static_cast<size_t>(i) * N + j]);
        }
    }
    const double mhz = dev->get_clock_rate_mhz();
    double worst = 0, mean = 0, wait = 0;
    for (uint32_t k = 0; k < R * C; k++) {
        const uint32_t* o = res.data() + k * 64;
        const double us = static_cast<double>(o[0] | (static_cast<uint64_t>(o[1]) << 32)) / o[4] / mhz;
        worst = std::max(worst, us);
        mean += us / (R * C);
        wait += static_cast<double>(o[2] | (static_cast<uint64_t>(o[3]) << 32)) / o[4] / mhz / (R * C);
    }
    std::printf(
        "split %s M=%u N=%u grid=%ux%u dist=%s e=%d: layer_us=%.1f mean_us=%.1f waiting_us=%.1f elements_per_core=%u; %zu of %zu bytes differ from "
        "the definition\n",
        mode_arg.c_str(), M, N, R, C, dist.c_str(), e, worst, mean, wait, tiles * 1024, bad, static_cast<size_t>(M) * N);
    in_buf.reset();
    out_buf.reset();
    res_buf.reset();
    dev->close();
    return bad != 0;
}
