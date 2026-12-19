// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// Can a convolution read its windows in place? execute_conv_network builds, for every band of a layer, the matrix of windows
// (a gather: selection matmuls, a conversion to bytes, a packing), which is about 88 % of its time on the device. A 3 x 3
// window at one tap is the feature map shifted by a constant number of rows (positions), so with the map stored row-major,
// padding included, the activations of a tap are rows of the map itself. This runs
//     out = sum over the taps t of X[first_row[t] .. + M] @ W_t
// on one core in two ways (kernels/compute.cpp): from a matrix of windows made on the host ("gathered", the products the
// operation does today, without its gather), and from the row-major map with unpacker 1 in its tileize mode ("view"). Both
// are compared with the integers of the host, and timed (the whole computation repeated in the kernel).
//
// Usage: zkml_conv_view_bench [--passes 200]

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "common/kernel_path.hpp"

using namespace tt::tt_metal;

namespace {

uint8_t sm(int32_t v) { return static_cast<uint8_t>(v < 0 ? 0x80 | static_cast<uint32_t>(-v) : static_cast<uint32_t>(v)); }

// rows x cols values -> tiles ([rows / 32][cols / 32], row-major) of four 16 x 16 faces of sign-magnitude bytes
std::vector<uint8_t> tilize(const std::vector<int32_t>& m, uint32_t rows, uint32_t cols) {
    const uint32_t ct = cols / 32;
    std::vector<uint8_t> out(static_cast<size_t>(rows) * cols);
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t c = 0; c < cols; c++) {
            const size_t tile = static_cast<size_t>(r / 32) * ct + c / 32, face = ((r % 32) / 16) * 2 + (c % 32) / 16;
            out[tile * 1024 + face * 256 + (r % 16) * 16 + (c % 16)] = sm(m[static_cast<size_t>(r) * cols + c]);
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t passes = 200;
    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--passes") && i + 1 < argc) {
            passes = std::stoul(argv[++i]);
        }
    }
    SetRootDir(ZKML_TT_METAL_HOME);
    auto dev = distributed::MeshDevice::create_unit_mesh(0);
    auto& cq = dev->mesh_command_queue();
    const CoreCoord core{0, 0};

    struct Case {
        uint32_t side, C, MT, NT;  // a 3 x 3 convolution with padding 1 on a side x side map of C channels; MT tile rows from position 0
    };
    const Case cases[] = {{6, 32, 1, 1}, {14, 64, 2, 2}, {30, 128, 2, 2}, {30, 256, 2, 2}, {14, 512, 1, 2}, {62, 64, 4, 2}};
    std::printf("| map (padded rows x channels) | out tiles | products per pass | mode | wrong outputs | ns per product | ns per pass |\n|---|---|---|---|---|---|---|\n");
    int rc = 0;
    for (const auto& k : cases) {
        const uint32_t T = 9, pw = k.side + 2, C = k.C, CT = C / 32, M = 32 * k.MT, N = 32 * k.NT;
        // the padded map, a row per position (y, x) of the padded image, in raster order: the positions of the padding are zeros.
        // Output row i is the window whose top left corner is padded position i; tap (ky, kx) reads position i + ky * pw + kx.
        const uint32_t P = ((M + 2 * pw + 2 + 31) / 32 + 1) * 32;
        std::mt19937 rng(99 + k.side + C);
        std::uniform_int_distribution<int32_t> d(-127, 127);
        std::vector<int32_t> X(static_cast<size_t>(P) * C, 0), W(static_cast<size_t>(T) * C * N);
        for (uint32_t p = 0; p < P; p++) {
            const uint32_t y = p / pw, xx = p % pw;
            if (y >= 1 && y <= k.side && xx >= 1 && xx <= k.side) {
                for (uint32_t c = 0; c < C; c++) {
                    X[static_cast<size_t>(p) * C + c] = d(rng);
                }
            }
        }
        for (auto& v : W) {
            v = d(rng);
        }
        std::vector<uint32_t> first(T);
        for (uint32_t t = 0; t < T; t++) {
            first[t] = (t / 3) * pw + t % 3;
        }
        std::vector<int64_t> exact(static_cast<size_t>(M) * N, 0);
        std::vector<int32_t> windows(static_cast<size_t>(M) * T * C);  // [M][T * C]: the matrix of windows
        for (uint32_t i = 0; i < M; i++) {
            for (uint32_t t = 0; t < T; t++) {
                for (uint32_t c = 0; c < C; c++) {
                    const int64_t a = X[static_cast<size_t>(first[t] + i) * C + c];
                    windows[static_cast<size_t>(i) * T * C + t * C + c] = static_cast<int32_t>(a);
                    for (uint32_t j = 0; j < N; j++) {
                        exact[static_cast<size_t>(i) * N + j] += a * W[(static_cast<size_t>(t) * C + c) * N + j];
                    }
                }
            }
        }
        // the weights as tiles [T * C][N]
        const std::vector<uint8_t> w_tiles = tilize(W, T * C, N);
        std::vector<uint8_t> x_rows(X.size());
        for (size_t i = 0; i < X.size(); i++) {
            x_rows[i] = sm(X[i]);
        }
        const std::vector<uint8_t> x_tiles = tilize(windows, M, T * C);

        for (uint32_t mode = 0; mode < 2; mode++) {
            const std::vector<uint8_t>& xs = mode == 0 ? x_tiles : x_rows;
            const uint32_t x_pages = static_cast<uint32_t>((xs.size() + 1023) / 1024), w_pages = T * CT * k.NT, out_pages = k.MT * k.NT;
            auto make_buffer = [&](uint32_t pages, uint32_t page) {
                return distributed::MeshBuffer::create(
                    distributed::ReplicatedBufferConfig{.size = uint64_t(pages) * page},
                    distributed::DeviceLocalBufferConfig{.page_size = page, .buffer_type = BufferType::DRAM},
                    dev.get());
            };
            auto buf_x = make_buffer(x_pages, 1024), buf_w = make_buffer(w_pages, 1024), buf_out = make_buffer(out_pages, 4096);
            std::vector<uint8_t> padded(static_cast<size_t>(x_pages) * 1024, 0);
            std::copy(xs.begin(), xs.end(), padded.begin());
            distributed::EnqueueWriteMeshBuffer(cq, buf_x, padded, true);
            std::vector<uint8_t> w_copy = w_tiles;
            distributed::EnqueueWriteMeshBuffer(cq, buf_w, w_copy, true);
            double ms[2] = {0, 0};
            uint64_t wrong = 0;
            const uint32_t counts[2] = {1, passes};
            for (int run = 0; run < 2; run++) {
                Program program = CreateProgram();
                auto cb = [&](uint32_t index, uint32_t pages, uint32_t bytes, tt::DataFormat f) {
                    CreateCircularBuffer(program, core, CircularBufferConfig(pages * bytes, {{index, f}}).set_page_size(index, bytes));
                };
                cb(0, x_pages, 1024, tt::DataFormat::Int8);
                cb(1, w_pages, 1024, tt::DataFormat::Int8);
                cb(16, out_pages, 4096, tt::DataFormat::Int32);
                std::vector<uint32_t> rct, wct;
                TensorAccessorArgs(*buf_x->get_backing_buffer()).append_to(rct);
                TensorAccessorArgs(*buf_w->get_backing_buffer()).append_to(rct);
                TensorAccessorArgs(*buf_out->get_backing_buffer()).append_to(wct);
                auto reader = CreateKernel(
                    program, zkml::common::kernel_path(__FILE__, "../fpu_int8_vs_bf16/kernels/reader.cpp"), core, ReaderDataMovementConfig(rct));
                auto writer = CreateKernel(
                    program, zkml::common::kernel_path(__FILE__, "../fpu_int8_vs_bf16/kernels/writer.cpp"), core, WriterDataMovementConfig(wct));
                auto compute = CreateKernel(
                    program,
                    zkml::common::kernel_path(__FILE__, "kernels/compute.cpp"),
                    core,
                    ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .compile_args = {k.MT, k.NT}});
                SetRuntimeArgs(program, reader, core, {uint32_t(buf_x->address()), uint32_t(buf_w->address()), x_pages, w_pages});
                SetRuntimeArgs(program, writer, core, {uint32_t(buf_out->address()), out_pages});
                std::vector<uint32_t> args = {mode, T, CT, C, counts[run]};
                args.insert(args.end(), first.begin(), first.end());
                args.push_back(x_pages);
                SetRuntimeArgs(program, compute, core, args);
                distributed::MeshWorkload wl;
                wl.add_program(distributed::MeshCoordinateRange(dev->shape()), std::move(program));
                // (twice: the first compiles the kernels)
                for (int rep = 0; rep < 2; rep++) {
                    const auto t0 = std::chrono::steady_clock::now();
                    distributed::EnqueueMeshWorkload(cq, wl, false);
                    distributed::Finish(cq);
                    ms[run] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                }
                std::vector<uint32_t> raw;
                distributed::EnqueueReadMeshBuffer(cq, raw, buf_out, true);
                wrong = 0;
                for (uint32_t r = 0; r < M; r++) {
                    for (uint32_t c = 0; c < N; c++) {
                        const size_t tile = static_cast<size_t>(r / 32) * k.NT + c / 32, face = ((r % 32) / 16) * 2 + (c % 32) / 16;
                        const uint32_t v = raw[tile * 1024 + face * 256 + (r % 16) * 16 + (c % 16)];
                        const int64_t mag = v & 0x7FFFFFFFu, got = (v >> 31) ? -mag : mag;
                        wrong += got != exact[static_cast<size_t>(r) * N + c];
                    }
                }
            }
            const uint32_t products = k.MT * k.NT * T * CT;
            const double pass_ns = (ms[1] - ms[0]) * 1e6 / (passes - 1);
            std::printf(
                "| %u x %u | %u x %u | %u | %s | %llu of %u | %.1f | %.0f |\n", P, C, k.MT, k.NT, products, mode == 0 ? "gathered" : "view",
                (unsigned long long)wrong, M * N, pass_ns / products, pass_ns);
            std::fflush(stdout);
            rc |= wrong != 0;
        }
    }
    dev->close();
    return rc;
}
