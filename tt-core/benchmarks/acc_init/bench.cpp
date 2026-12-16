// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// Can the FPU's int8 matmul accumulate on top of a preloaded accumulator tile? (kernels/compute.cpp; for bias and skip connections in
// execute_network.) The accumulator of every mode is compared with x @ w + (x << S) on the host; modes 4 and 5 print raw words.
//
// Usage: zkml_acc_init_bench

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "common/kernel_path.hpp"

using namespace tt::tt_metal;

namespace {
size_t at(uint32_t r, uint32_t c, uint32_t ct) {
    return (static_cast<size_t>(r / 32) * ct + c / 32) * 1024 + (((r % 32) / 16) * 2 + (c % 32) / 16) * 256 + (r % 16) * 16 + (c % 16);
}
}  // namespace

int main(int argc, char** argv) {
    std::vector<std::array<uint32_t, 3>> shapes = {{32, 32, 32}, {64, 64, 64}, {128, 128, 128}, {32, 256, 256}};
    if (argc >= 4) {
        shapes.clear();
        for (int i = 1; i + 2 < argc; i += 3) {
            shapes.push_back({uint32_t(std::atoi(argv[i])), uint32_t(std::atoi(argv[i + 1])), uint32_t(std::atoi(argv[i + 2]))});
        }
    }
    SetRootDir(ZKML_TT_METAL_HOME);
    auto dev = distributed::MeshDevice::create_unit_mesh(0);
    auto& cq = dev->mesh_command_queue();
    const CoreCoord core{0, 0};
    std::printf("| M x K x N | values | mode | S | accumulators wrong (of M x N) | largest |acc| |\n|---|---|---|---|---|---|\n");
    int rc = 0;
    for (const auto& [M, K, N] : shapes) {
        for (const char* pattern : {"random", "extremes", "every value"})
        for (const auto& [mode, S] : std::vector<std::pair<uint32_t, uint32_t>>{{0, 0}, {1, 0}, {1, 7}, {1, 16}, {2, 0}, {2, 5}, {2, 13}, {2, 16}, {4, 0}, {5, 0},
                 // a rounded right shift of the start value: every shift the operation uses
                 {6, 1}, {6, 2}, {6, 3}, {6, 4}, {6, 5}, {6, 6}, {6, 7}, {6, 8}, {6, 9}, {6, 10}, {6, 11},
                 {7, 1}, {7, 2}, {7, 3}, {7, 4}, {7, 5}, {7, 6}, {7, 7}, {7, 8}, {7, 9}, {7, 10}, {7, 11}}) {
            // (every value: the start values run through -1023 .. 1023 several times; with the rounded shifts only, on one shape)
            if (!std::strcmp(pattern, "every value") && (mode < 6 || M != 64)) {
                continue;
            }
            if (mode >= 6 && std::strcmp(pattern, "every value") && M != 32) {
                continue;
            }
            if ((mode == 4 || mode == 5) && (M != K || std::strcmp(pattern, "random") || M != 32)) {
                continue;
            }
            const uint32_t mt = M / 32, kt = K / 32, nt = N / 32;
            std::mt19937 rng(99 + M + K + N);
            std::uniform_int_distribution<int32_t> dx(-1023, 1023), dw(-127, 127), coin(0, 1);
            std::vector<int32_t> X(size_t(M) * K), W(size_t(K) * N);
            size_t at_x = 0;
            for (auto& v : X) {
                v = !std::strcmp(pattern, "extremes") ? (coin(rng) ? 1023 : -1023) : !std::strcmp(pattern, "every value") ? int32_t(at_x++ % 2047) - 1023 : dx(rng);
                if (!std::strcmp(pattern, "relu")) {
                    v = std::max(v, 0);
                }
            }
            for (auto& v : W) {
                v = !std::strcmp(pattern, "extremes") ? (coin(rng) ? 127 : -127) : dw(rng);
            }
            std::vector<int64_t> acc(size_t(M) * N, 0);
            int64_t amax = 0;
            for (uint32_t i = 0; i < M; i++) {
                for (uint32_t k = 0; k < K; k++) {
                    for (uint32_t j = 0; j < N; j++) {
                        acc[size_t(i) * N + j] += int64_t(X[size_t(i) * K + k]) * W[size_t(k) * N + j];
                    }
                }
            }
            if (mode == 1 || mode == 2) {
                for (uint32_t i = 0; i < M; i++) {
                    for (uint32_t j = 0; j < N; j++) {
                        acc[size_t(i) * N + j] += int64_t(X[size_t(i) * K + j]) * (int64_t(1) << S);  // K = N
                    }
                }
            }
            if (mode == 6 || mode == 7) {
                // round half to even of the magnitude, the sign kept
                for (uint32_t i = 0; i < M; i++) {
                    for (uint32_t j = 0; j < N; j++) {
                        const int64_t x = X[size_t(i) * K + j], mag = std::llabs(x), half = int64_t(1) << (S - 1);
                        int64_t q = mag >> S;
                        const int64_t rem = mag & ((int64_t(1) << S) - 1);
                        q += (rem > half || (rem == half && (q & 1))) ? 1 : 0;
                        acc[size_t(i) * N + j] += x < 0 ? -q : q;
                    }
                }
            }
            for (auto v : acc) {
                amax = std::max<int64_t>(amax, std::llabs(v));
            }
            // the largest k with amax * 2^k <= 1023 (k <= 0 here), and out = RNE(acc * 2^k)
            int k = 0;
            while ((amax >> -k) > 1023 || ((amax >> -k) == 1023 && (amax & ((1ll << -k) - 1)) != 0)) {
                k--;
            }
            auto requant = [&](int64_t a) {
                const int64_t mag = std::llabs(a), sh = -k;
                if (sh == 0) {
                    return a;
                }
                int64_t q = mag >> sh;
                const int64_t rem = mag & ((1ll << sh) - 1), half = 1ll << (sh - 1);
                q += (rem > half || (rem == half && (q & 1))) ? 1 : 0;
                return a < 0 ? -q : q;
            };

            std::vector<uint32_t> xw(size_t(mt) * kt * 1024), ww((size_t(kt) * nt * 1024 + 3) / 4);
            std::vector<uint8_t> wb(size_t(kt) * nt * 1024);
            for (uint32_t r = 0; r < M; r++) {
                for (uint32_t c = 0; c < K; c++) {
                    const int32_t v = X[size_t(r) * K + c];
                    xw[at(r, c, kt)] = v < 0 ? (0x80000000u | uint32_t(-v)) : uint32_t(v);
                }
            }
            for (uint32_t r = 0; r < K; r++) {
                for (uint32_t c = 0; c < N; c++) {
                    const int32_t v = W[size_t(r) * N + c];
                    wb[at(r, c, nt)] = v < 0 ? uint8_t(0x80 | -v) : uint8_t(v);
                }
            }
            std::memcpy(ww.data(), wb.data(), wb.size());

            auto buffer = [&](uint64_t bytes, uint32_t page) {
                return distributed::MeshBuffer::create(
                    distributed::ReplicatedBufferConfig{.size = bytes}, distributed::DeviceLocalBufferConfig{.page_size = page, .buffer_type = BufferType::DRAM}, dev.get());
            };
            auto bx = buffer(uint64_t(mt) * kt * 4096, 4096), bw = buffer(uint64_t(kt) * nt * 1024, 1024);
            auto bo = buffer(uint64_t(mt) * nt * 2048, 2048), ba = buffer(uint64_t(mt) * nt * 4096, 4096);
            distributed::EnqueueWriteMeshBuffer(cq, bx, xw, true);
            distributed::EnqueueWriteMeshBuffer(cq, bw, ww, true);

            Program program = CreateProgram();
            auto cb = [&](uint32_t index, uint32_t tiles, uint32_t bytes, tt::DataFormat f) {
                CreateCircularBuffer(program, core, CircularBufferConfig(tiles * bytes, {{index, f}}).set_page_size(index, bytes));
            };
            cb(0, mt * kt, 4096, tt::DataFormat::Int32);
            cb(1, kt * nt, 1024, tt::DataFormat::Int8);
            cb(2, mt * kt, 2048, tt::DataFormat::Float16);
            cb(16, mt * nt, 2048, tt::DataFormat::Float16);
            cb(17, mt * nt, 4096, tt::DataFormat::Int32);
            std::vector<uint32_t> rct, wct;
            TensorAccessorArgs(*bx->get_backing_buffer()).append_to(rct);
            TensorAccessorArgs(*bw->get_backing_buffer()).append_to(rct);
            TensorAccessorArgs(*bo->get_backing_buffer()).append_to(wct);
            TensorAccessorArgs(*ba->get_backing_buffer()).append_to(wct);
            auto reader = CreateKernel(program, zkml::common::kernel_path(__FILE__, "../fpu_int8_vs_bf16/kernels/reader.cpp"), core, ReaderDataMovementConfig(rct));
            auto writer = CreateKernel(program, zkml::common::kernel_path(__FILE__, "kernels/writer.cpp"), core, WriterDataMovementConfig(wct));
            std::vector<UnpackToDestMode> to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            to_dest[0] = to_dest[17] = UnpackToDestMode::UnpackToDestFp32;
            auto compute = CreateKernel(
                program,
                zkml::common::kernel_path(__FILE__, "kernels/compute.cpp"),
                core,
                ComputeConfig{
                    .math_fidelity = MathFidelity::HiFi4,
                    .fp32_dest_acc_en = true,
                    .unpack_to_dest_mode = std::move(to_dest),
                    .compile_args = {mt, kt, nt},
                    .compiler_include_paths = {zkml::common::kernel_include_dir()}});
            SetRuntimeArgs(program, reader, core, {uint32_t(bx->address()), uint32_t(bw->address()), mt * kt, kt * nt});
            SetRuntimeArgs(program, writer, core, {uint32_t(bo->address()), uint32_t(ba->address()), mt * nt});
            SetRuntimeArgs(program, compute, core, {uint32_t(std::max(21 + k, 1)), mode, S});
            distributed::MeshWorkload wl;
            wl.add_program(distributed::MeshCoordinateRange(dev->shape()), std::move(program));
            distributed::EnqueueMeshWorkload(cq, wl, false);
            distributed::Finish(cq);

            std::vector<uint32_t> ro, ra;
            distributed::EnqueueReadMeshBuffer(cq, ro, bo, true);
            distributed::EnqueueReadMeshBuffer(cq, ra, ba, true);
            if (mode == 4 || mode == 5) {
                std::printf("mode %u raw words of tile (0, 0), with the value the tile holds:\n", mode);
                for (uint32_t c = 0; c < 12; c++) {
                    std::printf("  %s[0][%u] = %5d -> 0x%08x\n", mode == 4 ? "w" : "x", c, mode == 4 ? W[c] : X[c], ra[at(0, c, nt)]);
                }
                continue;
            }
            uint64_t bad_acc = 0;
            for (uint32_t r = 0; r < M; r++) {
                for (uint32_t c = 0; c < N; c++) {
                    const uint32_t w = ra[at(r, c, nt)];
                    const int64_t got_acc = (w >> 31) ? -int64_t(w & 0x7fffffffu) : int64_t(w & 0x7fffffffu);
                    bad_acc += got_acc != acc[size_t(r) * N + c];
                }
            }
            std::printf("| %u x %u x %u | %s | %u | %u | %llu (of %u) | %lld |\n", M, K, N, pattern, mode, S, (unsigned long long)bad_acc, M * N, (long long)amax);
            std::fflush(stdout);
            (void)requant;
            rc |= bad_acc != 0;
        }
    }
    dev->close();
    return rc;
}
