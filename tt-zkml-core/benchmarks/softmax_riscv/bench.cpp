// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The integer softmax of execute_network on a baby RISC-V: the loop of the operation against two ways that divide once per distinct value
// of a row instead of once per element (kernels/softmax.cpp). Not part of the operation: the kernel is a data-movement kernel on one core
// that reads the bytes of a layer from DRAM, runs the softmax on them in L1 and writes them back. Every output is compared with
// `zkml::activation::softmax_row`, the definition the circuit proves.
//
// Usage:  zkml_softmax_riscv_bench <variant 0..6|all> <M> <N> <gauss|uniform|relu|flat> <e> <reps>
//   M rows (a multiple of 32), N features (a multiple of 32, at most 1024), e the exponent of the values (the table of exp), -4 .. 21
// Output: one line per variant: time of one softmax of the M x N bytes, ns per element, the distinct values per row, and the comparison.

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
    if (argc < 7) {
        std::fprintf(stderr, "usage: %s <0|1|2|all> <M> <N> <gauss|uniform|relu|flat> <e> <reps>\n", argv[0]);
        return 2;
    }
    const std::string which = argv[1], dist = argv[4];
    const uint32_t M = std::atoi(argv[2]), N = std::atoi(argv[3]), reps = std::atoi(argv[6]);
    const int e = std::atoi(argv[5]);
    if (M == 0 || M % 32 != 0 || N == 0 || N % 32 != 0 || N > zkml::activation::softmax_max_features || M * N > 512 * 1024) {
        std::fprintf(stderr, "M and N: multiples of 32, N <= 1024, M * N <= 512 KB\n");
        return 2;
    }
    const uint32_t mt = M / 32, nt = N / 32, tiles = mt * nt;
    const uint32_t e_index = zkml::activation::softmax_exponent_index(e);

    // the requantized values of a layer, r in [-127, 127]
    std::vector<int32_t> r(static_cast<size_t>(M) * N);
    uint64_t s = 0x9E3779B97F4A7C15ull;
    auto next = [&] {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>(s >> 11) / static_cast<double>(1ull << 53);
    };
    for (auto& v : r) {
        if (dist == "uniform") {
            v = static_cast<int32_t>(std::floor(next() * 255.0)) - 127;
        } else if (dist == "flat") {
            v = 5;
        } else {  // a normal distribution whose largest values reach 127 (what a requantization produces); relu: the negative half is 0
            const double g = std::sqrt(-2.0 * std::log(next() + 1e-300)) * std::cos(6.283185307179586 * next());
            v = std::clamp(static_cast<int32_t>(std::lround(g * 36.0)), -127, 127);
            if (dist == "relu" && v < 0) {
                v = 0;
            }
        }
    }
    // the reference, and the distinct byte values of a row
    std::vector<int32_t> want(r.size());
    double distinct = 0;
    for (uint32_t i = 0; i < M; i++) {
        const auto row = zkml::activation::softmax_row(r.data() + static_cast<size_t>(i) * N, N, e_index);
        std::copy(row.begin(), row.end(), want.begin() + static_cast<size_t>(i) * N);
        distinct += std::set<int32_t>(r.begin() + static_cast<size_t>(i) * N, r.begin() + static_cast<size_t>(i + 1) * N).size();
    }
    distinct /= M;

    // tile (m, k), row i, column j: face (i >> 4) * 2 + (j >> 4), 16 x 16 row-major
    auto at = [&](uint32_t row, uint32_t col) {
        const uint32_t m = row / 32, k = col / 32, i = row % 32, j = col % 32;
        return static_cast<size_t>(m * nt + k) * 1024 + (i >> 4) * 512 + (j >> 4) * 256 + (i & 15) * 16 + (j & 15);
    };
    std::vector<uint8_t> in_bytes(static_cast<size_t>(1 + tiles) * 1024, 0);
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
    const distributed::DeviceLocalBufferConfig kb{.page_size = 1024, .buffer_type = BufferType::DRAM};
    const distributed::DeviceLocalBufferConfig res_cfg{.page_size = 256, .buffer_type = BufferType::DRAM};
    auto in_buf = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = in_bytes.size()}, kb, dev.get());
    auto out_buf = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = static_cast<uint64_t>(tiles) * 1024}, kb, dev.get());
    auto res_buf = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = 256}, res_cfg, dev.get());
    auto& cq = dev->mesh_command_queue();
    distributed::EnqueueWriteMeshBuffer(cq, in_buf, in_words, true);
    const double mhz = dev->get_clock_rate_mhz();

    const char* names[7] = {"loop", "memo", "hist", "hist_words", "memo_words", "recip_words", "hist_recip"};
    int rc = 0;
    for (uint32_t variant = 0; variant < 7; variant++) {
        if (which != "all" && static_cast<uint32_t>(std::atoi(which.c_str())) != variant) {
            continue;
        }
        Program program = CreateProgram();
        const CoreRangeSet core(CoreRange(CoreCoord{0, 0}));
        const uint32_t sizes[4] = {1024, tiles * 1024, tiles * 1024, 256};
        for (uint32_t cb = 0; cb < 4; cb++) {
            CreateCircularBuffer(program, core, CircularBufferConfig(sizes[cb], {{cb, tt::DataFormat::UInt8}}).set_page_size(cb, sizes[cb]));
        }
        std::vector<uint32_t> ct;
        TensorAccessorArgs(*in_buf->get_backing_buffer()).append_to(ct);
        TensorAccessorArgs(*out_buf->get_backing_buffer()).append_to(ct);
        TensorAccessorArgs(*res_buf->get_backing_buffer()).append_to(ct);
        const auto kernel = CreateKernel(
            program,
            zkml::common::kernel_path(__FILE__, "kernels/softmax.cpp"),
            core,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = ct});
        SetRuntimeArgs(
            program, kernel, CoreCoord{0, 0},
            {variant, static_cast<uint32_t>(in_buf->address()), static_cast<uint32_t>(out_buf->address()), static_cast<uint32_t>(res_buf->address()),
             mt, nt, reps});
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
        const double cycles = static_cast<double>(res[0] | (static_cast<uint64_t>(res[1]) << 32)) / res[2];
        const double us = cycles / mhz;
        std::printf(
            "softmax %s M=%u N=%u dist=%s e=%d: us=%.1f ns_per_element=%.2f cycles_per_element=%.1f distinct_per_row=%.0f; %zu of %zu bytes "
            "differ from the definition\n",
            names[variant], M, N, dist.c_str(), e, us, 1000.0 * us / (static_cast<double>(M) * N), cycles / (static_cast<double>(M) * N),
            distinct, bad, static_cast<size_t>(M) * N);
        if (std::getenv("SOFTMAX_ADDR") != nullptr) {
            std::printf("  the counters are at %#x, the tiles at %#x\n", res[3], res[4]);
        }
        rc |= bad != 0;
    }
    in_buf.reset();
    out_buf.reset();
    res_buf.reset();
    dev->close();
    return rc;
}
