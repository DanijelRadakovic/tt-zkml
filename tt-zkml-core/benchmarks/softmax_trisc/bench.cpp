// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The softmax of a layer of execute_network inside its requantization sweep, on one core, in five ways (kernels/compute.cpp): on the pack
// RISC-V as the operation does it, the rows of a band split over the three TRISCs, the largest value of every row from the vector unit, and
// both. Not part of the operation. Every output byte is compared with `zkml::activation::softmax_row`, the definition the circuit proves
// (variant 0, no softmax: with the requantized values themselves).
//
// Usage:  zkml_softmax_trisc_bench <variant 0..5|all> <M> <N> <gauss|uniform|relu|flat|neg> <e> <reps>
//   M rows (a multiple of 32), N features (a multiple of 32, at most 1024), M * N <= 128 * 1024, e the exponent of the values, -4 .. 21
// Output: one line per variant: the time of one sweep of the M x N values, the same less the sweep without the softmax, and the comparison.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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
        std::fprintf(stderr, "usage: %s <0..5|all> <M> <N> <gauss|uniform|relu|flat|neg> <e> <reps>\n", argv[0]);
        return 2;
    }
    const std::string which = argv[1], dist = argv[4];
    const uint32_t M = std::atoi(argv[2]), N = std::atoi(argv[3]), reps = std::atoi(argv[6]);
    const int e = std::atoi(argv[5]);
    if (M == 0 || M % 32 != 0 || N == 0 || N % 32 != 0 || N > zkml::activation::softmax_max_features || M * N > 128 * 1024 || reps == 0) {
        std::fprintf(stderr, "M and N: multiples of 32, N <= 1024, M * N <= 128 * 1024\n");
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
        } else if (dist == "neg") {  // every value negative: the largest of a row is not 0 or more
            v = -1 - static_cast<int32_t>(std::floor(next() * 127.0));
        } else {  // a normal distribution whose largest values reach 127 (what a requantization produces); relu: the negative half is 0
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

    // tile (m, k), row i, column j: face (i >> 4) * 2 + (j >> 4), 16 x 16 row-major
    auto at = [&](uint32_t row, uint32_t col) {
        const uint32_t m = row / 32, k = col / 32, i = row % 32, j = col % 32;
        return static_cast<size_t>(m * nt + k) * 1024 + (i >> 4) * 512 + (j >> 4) * 256 + (i & 15) * 16 + (j & 15);
    };
    // the accumulator: sign-magnitude int32, as the FPU leaves it
    std::vector<uint32_t> acc_words(static_cast<size_t>(tiles) * 1024, 0);
    for (uint32_t i = 0; i < M; i++) {
        for (uint32_t j = 0; j < N; j++) {
            const int32_t v = r[static_cast<size_t>(i) * N + j];
            acc_words[at(i, j)] = v < 0 ? (0x80000000u | static_cast<uint32_t>(-v)) : static_cast<uint32_t>(v);
        }
    }
    std::vector<uint32_t> table_words(256, 0);
    std::memcpy(table_words.data(), zkml::activation_tables::SOFTMAX_TABLES[e_index], 255 * 2);

    SetRootDir(ZKML_TT_METAL_HOME);
    auto dev = distributed::MeshDevice::create_unit_mesh(0);
    auto buffer = [&](uint64_t bytes, uint32_t page) {
        return distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = bytes},
            distributed::DeviceLocalBufferConfig{.page_size = page, .buffer_type = BufferType::DRAM},
            dev.get());
    };
    auto table_buf = buffer(1024, 1024);
    auto acc_buf = buffer(static_cast<uint64_t>(tiles) * 4096, 4096);
    auto out_buf = buffer(static_cast<uint64_t>(tiles) * 1024, 1024);
    auto res_buf = buffer(256, 256);
    auto& cq = dev->mesh_command_queue();
    distributed::EnqueueWriteMeshBuffer(cq, table_buf, table_words, true);
    distributed::EnqueueWriteMeshBuffer(cq, acc_buf, acc_words, true);
    const double mhz = dev->get_clock_rate_mhz();

    const char* names[6] = {"none", "pack", "split3", "vmax", "split3_vmax", "pack_copy"};
    double none_us = -1;
    int rc = 0;
    for (uint32_t variant = 0; variant < 6; variant++) {
        if (which != "all" && static_cast<uint32_t>(std::atoi(which.c_str())) != variant && variant != 0) {  // 0 always: the others are reported against it
            continue;
        }
        const uint32_t block = (variant == 3 || variant == 4) ? 3 : 4, blocks = (nt + block - 1) / block;
        Program program = CreateProgram();
        const CoreCoord core{0, 0};
        auto create_cb = [&](uint32_t index, uint32_t pages, tt::DataFormat format, uint32_t page_bytes) {
            CreateCircularBuffer(program, core, CircularBufferConfig(pages * page_bytes, {{index, format}}).set_page_size(index, page_bytes));
        };
        create_cb(0, tiles, tt::DataFormat::Int32, 4096);
        create_cb(1, 1, tt::DataFormat::UInt8, 1024);
        create_cb(16, tiles, tt::DataFormat::UInt8, 1024);
        create_cb(17, blocks, tt::DataFormat::UInt8, 1024);
        create_cb(18, 1, tt::DataFormat::UInt8, 1024);

        std::vector<uint32_t> reader_ct;
        TensorAccessorArgs(*table_buf->get_backing_buffer()).append_to(reader_ct);
        TensorAccessorArgs(*acc_buf->get_backing_buffer()).append_to(reader_ct);
        const auto reader = CreateKernel(
            program, zkml::common::kernel_path(__FILE__, "kernels/reader.cpp"), core, ReaderDataMovementConfig(reader_ct));
        std::vector<uint32_t> writer_ct = {mt, nt};
        TensorAccessorArgs(*out_buf->get_backing_buffer()).append_to(writer_ct);
        TensorAccessorArgs(*res_buf->get_backing_buffer()).append_to(writer_ct);
        const auto writer = CreateKernel(
            program, zkml::common::kernel_path(__FILE__, "kernels/writer.cpp"), core, WriterDataMovementConfig(writer_ct));
        std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
        unpack_to_dest_mode[0] = UnpackToDestMode::UnpackToDestFp32;
        const auto compute = CreateKernel(
            program,
            zkml::common::kernel_path(__FILE__, "kernels/compute.cpp"),
            core,
            ComputeConfig{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
                .math_approx_mode = false,
                .compile_args = {mt, nt, variant},
                .compiler_include_paths = {zkml::common::kernel_include_dir(), zkml::common::kernel_path(__FILE__, "kernels")},
            });
        SetRuntimeArgs(program, reader, core, {static_cast<uint32_t>(table_buf->address()), static_cast<uint32_t>(acc_buf->address()), tiles});
        SetRuntimeArgs(program, writer, core, {static_cast<uint32_t>(out_buf->address()), static_cast<uint32_t>(res_buf->address()), reps});
        SetRuntimeArgs(program, compute, core, {reps});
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
                const int32_t v = r[static_cast<size_t>(i) * N + j];
                const uint8_t expect = variant == 0 ? static_cast<uint8_t>(v < 0 ? (0x80 | -v) : v) : static_cast<uint8_t>(want[static_cast<size_t>(i) * N + j]);
                bad += out[at(i, j)] != expect;
            }
        }
        const double cycles = static_cast<double>(res[0] | (static_cast<uint64_t>(res[1]) << 32)) / res[2];
        const double us = cycles / mhz;
        if (variant == 0) {
            none_us = us;
        }
        const double smx = us - none_us;
        std::printf(
            "softmax_trisc %s M=%u N=%u dist=%s e=%d: sweep_us=%.1f softmax_us=%.1f ns_per_element=%.2f; %zu of %zu bytes differ from the %s\n",
            names[variant], M, N, dist.c_str(), e, us, smx, 1000.0 * smx / (static_cast<double>(M) * N), bad, static_cast<size_t>(M) * N,
            variant == 0 ? "requantized values" : "definition");
        rc |= bad != 0;
    }
    table_buf.reset();
    acc_buf.reset();
    out_buf.reset();
    res_buf.reset();
    dev->close();
    return rc;
}
