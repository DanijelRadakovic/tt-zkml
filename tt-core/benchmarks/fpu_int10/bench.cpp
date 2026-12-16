// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// Does the FPU multiply integers of more than 8 bits exactly? The ISA documentation says its integer type has 10 bits of magnitude, all of
// which are used on the SrcB side of a matmul and the low 8 on the SrcA side. tt-zkml uses +-127 on both. This runs the int8 matmul of the
// operation (HiFi4, int32 accumulator) with activations (SrcB) of up to +-1023 and weights (SrcA) of up to +-255, written to L1 in a form
// the unpackers pass through unchanged (kernels/compute.cpp), and compares every output with the integer product computed on the host.
//
// Usage: zkml_fpu_int10_bench [--kt 1,4,16,64]
// Output: one line per (range of the activations, range of the weights, K, pattern): wrong outputs of 4096 and the largest error.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "common/kernel_path.hpp"

using namespace tt::tt_metal;

namespace {

constexpr uint32_t MT = 2, NT = 2;

// The integer v as the FP16 datum the FPU reads as its integer type: sign, raw exponent 16, 10 bits of magnitude (zero: all bits zero).
uint16_t as_int_fp16(int32_t v) {
    const uint32_t mag = static_cast<uint32_t>(v < 0 ? -v : v);
    return mag == 0 ? 0 : static_cast<uint16_t>((v < 0 ? 0x8000u : 0u) | (16u << 10) | (mag & 0x3ffu));
}

// rows x cols values -> tiles of four 16 x 16 faces, 2 bytes per element
std::vector<uint32_t> tilize(const std::vector<int32_t>& m, uint32_t rows, uint32_t cols) {
    const uint32_t ct = cols / 32;
    std::vector<uint16_t> halves(static_cast<size_t>(rows) * cols);
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t c = 0; c < cols; c++) {
            const size_t tile = static_cast<size_t>(r / 32) * ct + c / 32;
            const size_t face = ((r % 32) / 16) * 2 + (c % 32) / 16;
            halves[tile * 1024 + face * 256 + (r % 16) * 16 + (c % 16)] = as_int_fp16(m[static_cast<size_t>(r) * cols + c]);
        }
    }
    std::vector<uint32_t> words(halves.size() / 2);
    std::memcpy(words.data(), halves.data(), halves.size() * 2);
    return words;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<uint32_t> kts = {1, 4, 16, 64};
    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--kt") && i + 1 < argc) {
            kts.clear();
            for (char* t = std::strtok(argv[++i], ","); t; t = std::strtok(nullptr, ",")) {
                kts.push_back(std::stoul(t));
            }
        }
    }
    SetRootDir(ZKML_TT_METAL_HOME);
    auto dev = distributed::MeshDevice::create_unit_mesh(0);
    auto& cq = dev->mesh_command_queue();
    const CoreCoord core{0, 0};
    const uint32_t in_bytes = tt::tile_size(tt::DataFormat::Float16), out_bytes = tt::tile_size(tt::DataFormat::Int32);

    // (range of the activations = SrcB, range of the weights = SrcA); the last two are beyond what the documentation promises
    const std::pair<int32_t, int32_t> ranges[] = {{127, 127}, {255, 127}, {511, 127}, {1023, 127}, {255, 255}, {1023, 255}, {1023, 511}, {1023, 1023}};
    std::printf("| activations (SrcB) | weights (SrcA) | K | pattern | wrong outputs (of 4096) | largest error | largest exact value |\n|---|---|---|---|---|---|---|\n");
    int rc = 0;
    for (const auto& [lim_a, lim_b] : ranges) {
        for (uint32_t kt : kts) {
            const uint32_t K = 32 * kt, M = 32 * MT, N = 32 * NT;
            if (static_cast<int64_t>(lim_a) * lim_b * K >= (1ll << 31)) {
                continue;  // the int32 accumulator would overflow
            }
            for (const char* pattern : {"random", "extremes", "positive"}) {
                std::vector<int32_t> A(static_cast<size_t>(M) * K), B(static_cast<size_t>(K) * N);
                std::mt19937 rng(4321 + kt + lim_a);
                std::uniform_int_distribution<int32_t> da(-lim_a, lim_a), db(-lim_b, lim_b), coin(0, 1);
                for (auto& v : A) {
                    v = !std::strcmp(pattern, "random") ? da(rng) : !std::strcmp(pattern, "extremes") ? (coin(rng) ? lim_a : -lim_a) : lim_a - (rng() % 3);
                }
                for (auto& v : B) {
                    v = !std::strcmp(pattern, "random") ? db(rng) : !std::strcmp(pattern, "extremes") ? (coin(rng) ? lim_b : -lim_b) : lim_b - (rng() % 3);
                }
                std::vector<int64_t> exact(static_cast<size_t>(M) * N, 0);
                for (uint32_t i = 0; i < M; i++) {
                    for (uint32_t k = 0; k < K; k++) {
                        const int64_t a = A[static_cast<size_t>(i) * K + k];
                        for (uint32_t j = 0; j < N; j++) {
                            exact[static_cast<size_t>(i) * N + j] += a * B[static_cast<size_t>(k) * N + j];
                        }
                    }
                }
                auto make_buffer = [&](uint32_t tiles, uint32_t page) {
                    return distributed::MeshBuffer::create(
                        distributed::ReplicatedBufferConfig{.size = uint64_t(tiles) * page},
                        distributed::DeviceLocalBufferConfig{.page_size = page, .buffer_type = BufferType::DRAM},
                        dev.get());
                };
                const uint32_t tiles_a = MT * kt, tiles_b = kt * NT, tiles_out = MT * NT;
                auto buf_a = make_buffer(tiles_a, in_bytes), buf_b = make_buffer(tiles_b, in_bytes), buf_out = make_buffer(tiles_out, out_bytes);
                distributed::EnqueueWriteMeshBuffer(cq, buf_a, tilize(A, M, K), true);
                distributed::EnqueueWriteMeshBuffer(cq, buf_b, tilize(B, K, N), true);

                Program program = CreateProgram();
                auto cb = [&](uint32_t index, uint32_t tiles, uint32_t bytes, tt::DataFormat f) {
                    CreateCircularBuffer(program, core, CircularBufferConfig(tiles * bytes, {{index, f}}).set_page_size(index, bytes));
                };
                cb(0, tiles_a, in_bytes, tt::DataFormat::Float16);
                cb(1, tiles_b, in_bytes, tt::DataFormat::Float16);
                cb(16, tiles_out, out_bytes, tt::DataFormat::Int32);
                std::vector<uint32_t> rct, wct;
                TensorAccessorArgs(*buf_a->get_backing_buffer()).append_to(rct);
                TensorAccessorArgs(*buf_b->get_backing_buffer()).append_to(rct);
                TensorAccessorArgs(*buf_out->get_backing_buffer()).append_to(wct);
                // the reader and the writer of the int8 matmul benchmark: tiles in, tiles out
                auto reader = CreateKernel(
                    program, zkml::common::kernel_path(__FILE__, "../fpu_int8_vs_bf16/kernels/reader.cpp"), core, ReaderDataMovementConfig(rct));
                auto writer = CreateKernel(
                    program, zkml::common::kernel_path(__FILE__, "../fpu_int8_vs_bf16/kernels/writer.cpp"), core, WriterDataMovementConfig(wct));
                auto compute = CreateKernel(
                    program,
                    zkml::common::kernel_path(__FILE__, "kernels/compute.cpp"),
                    core,
                    ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .compile_args = {MT, NT}});
                SetRuntimeArgs(program, reader, core, {uint32_t(buf_a->address()), uint32_t(buf_b->address()), tiles_a, tiles_b});
                SetRuntimeArgs(program, writer, core, {uint32_t(buf_out->address()), tiles_out});
                SetRuntimeArgs(program, compute, core, {kt});
                distributed::MeshWorkload wl;
                wl.add_program(distributed::MeshCoordinateRange(dev->shape()), std::move(program));
                distributed::EnqueueMeshWorkload(cq, wl, false);
                distributed::Finish(cq);

                std::vector<uint32_t> raw;
                distributed::EnqueueReadMeshBuffer(cq, raw, buf_out, true);
                uint64_t wrong = 0;
                int64_t worst = 0, largest = 0;
                for (uint32_t r = 0; r < M; r++) {
                    for (uint32_t c = 0; c < N; c++) {
                        const size_t tile = static_cast<size_t>(r / 32) * NT + c / 32;
                        const size_t face = ((r % 32) / 16) * 2 + (c % 32) / 16;
                        const uint32_t w = raw[tile * 1024 + face * 256 + (r % 16) * 16 + (c % 16)];
                        const int64_t mag = w & 0x7FFFFFFFu, got = (w >> 31) ? -mag : mag;  // the accumulator is sign-magnitude
                        const int64_t want = exact[static_cast<size_t>(r) * N + c];
                        wrong += got != want;
                        worst = std::max<int64_t>(worst, std::llabs(got - want));
                        largest = std::max<int64_t>(largest, std::llabs(want));
                    }
                }
                std::printf(
                    "| +-%d | +-%d | %u | %s | %llu | %lld | %lld |\n", lim_a, lim_b, K, pattern, (unsigned long long)wrong, (long long)worst,
                    (long long)largest);
                std::fflush(stdout);
                const bool documented = lim_a <= 1023 && lim_b <= 255;
                rc |= documented && wrong != 0;
            }
        }
    }
    dev->close();
    return rc;
}
