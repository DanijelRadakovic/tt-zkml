// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// How does a convolution that reads its windows in place (bench.cpp) scale over the cores of a card? One 3 x 3 layer
// (padding 1, stride 1) on a grid of R x C cores: a grid row has a slice of the output rows (positions), a grid column a
// slice of the output channels. Every core fetches its rows of the row-major padded map and the weights of its columns
// from DRAM, multiplies, and writes its accumulator tiles to DRAM. All outputs are compared with the integers of the host.
//
// Not in it: what a whole network needs between layers (the scaler of a layer agreed by the cores, the requantization,
// the store of the next map), and no piece is larger than the memory of a core (a split that does not fit is skipped).
//
// Usage: zkml_conv_view_grid_bench [--runs 7]

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "common/kernel_path.hpp"

using namespace tt::tt_metal;

namespace {
uint8_t sm(int32_t v) { return static_cast<uint8_t>(v < 0 ? 0x80 | static_cast<uint32_t>(-v) : static_cast<uint32_t>(v)); }
}  // namespace

int main(int argc, char** argv) {
    uint32_t runs = 7;
    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--runs") && i + 1 < argc) {
            runs = std::stoul(argv[++i]);
        }
    }
    SetRootDir(ZKML_TT_METAL_HOME);
    auto dev = distributed::MeshDevice::create_unit_mesh(0);
    auto& cq = dev->mesh_command_queue();
    const auto grid = dev->compute_with_storage_grid_size();
    const uint32_t all = grid.x * grid.y;
    std::printf("the card has %u worker cores (%u x %u)\n", all, (unsigned)grid.x, (unsigned)grid.y);

    struct Layer {
        const char* name;
        uint32_t side, C, N;
    };
    // layers of VGG16 at an image of 160 x 160 (the largest the operation runs today), and its widest
    const Layer layers[] = {
        {"160 x 160, 64 -> 64", 160, 64, 64},
        {"80 x 80, 128 -> 128", 80, 128, 128},
        {"40 x 40, 256 -> 256", 40, 256, 256},
        {"20 x 20, 512 -> 512", 20, 512, 512},
        {"10 x 10, 512 -> 512", 10, 512, 512},
    };
    std::printf("| layer | multiply-adds | grid (rows x columns) | cores | ms | G multiply-adds / s | per core | wrong |\n|---|---|---|---|---|---|---|---|\n");
    int rc = 0;
    for (const auto& l : layers) {
        const uint32_t pw = l.side + 2, C = l.C, CT = C / 32, N = l.N, NT = N / 32, KT = 9 * CT;
        // output row i: the window whose top left corner is padded position i; rows 0 .. side * pw - 1 hold every real output
        const uint32_t M = l.side * pw, Mt = (M + 31) / 32;
        const uint32_t P = 2 * Mt * 32 + 2 * pw + 2 + 64;  // rows of the stored map (zeros behind the image; the last core of a split reads whole pieces)
        std::mt19937 rng(7 + l.side + C);
        std::uniform_int_distribution<int32_t> d(-127, 127);
        std::vector<int8_t> X(static_cast<size_t>(P) * C, 0), W(static_cast<size_t>(9) * C * N);
        for (uint32_t p = 0; p < (l.side + 2) * pw; p++) {
            const uint32_t y = p / pw, xx = p % pw;
            if (y >= 1 && y <= l.side && xx >= 1 && xx <= l.side) {
                for (uint32_t c = 0; c < C; c++) {
                    X[static_cast<size_t>(p) * C + c] = static_cast<int8_t>(d(rng));
                }
            }
        }
        for (auto& v : W) {
            v = static_cast<int8_t>(d(rng));
        }
        // the host: every accumulator (threads over the rows)
        std::vector<int32_t> exact(static_cast<size_t>(Mt) * 32 * N, 0);
        {
            const uint32_t threads = std::max(1u, std::thread::hardware_concurrency());
            std::vector<std::thread> pool;
            for (uint32_t th = 0; th < threads; th++) {
                pool.emplace_back([&, th] {
                    std::vector<int32_t> acc(N);
                    for (uint32_t i = th; i < Mt * 32; i += threads) {
                        std::fill(acc.begin(), acc.end(), 0);
                        for (uint32_t t = 0; t < 9; t++) {
                            const int8_t* row = X.data() + static_cast<size_t>(i + (t / 3) * pw + t % 3) * C;
                            for (uint32_t c = 0; c < C; c++) {
                                const int32_t a = row[c];
                                if (a != 0) {
                                    const int8_t* wr = W.data() + (static_cast<size_t>(t) * C + c) * N;
                                    for (uint32_t j = 0; j < N; j++) {
                                        acc[j] += a * wr[j];
                                    }
                                }
                            }
                        }
                        std::copy(acc.begin(), acc.end(), exact.begin() + static_cast<size_t>(i) * N);
                    }
                });
            }
            for (auto& t : pool) {
                t.join();
            }
        }
        const double macs = static_cast<double>(l.side) * l.side * 9 * C * N;  // of the real outputs

        // the buffers in DRAM: the map row-major (pages of 1024 bytes), the weights as tiles [9 * C][N], the output [Mt][NT]
        auto make_buffer = [&](uint64_t pages, uint32_t page) {
            return distributed::MeshBuffer::create(
                distributed::ReplicatedBufferConfig{.size = pages * page},
                distributed::DeviceLocalBufferConfig{.page_size = page, .buffer_type = BufferType::DRAM},
                dev.get());
        };
        const uint64_t x_pages_all = (static_cast<uint64_t>(P) * C + 1023) / 1024;
        std::vector<uint8_t> xb(x_pages_all * 1024, 0), wb(static_cast<size_t>(KT) * NT * 1024);
        for (size_t i = 0; i < X.size(); i++) {
            xb[i] = sm(X[i]);
        }
        for (uint32_t r = 0; r < 9 * C; r++) {
            for (uint32_t c = 0; c < N; c++) {
                const size_t tile = static_cast<size_t>(r / 32) * NT + c / 32, face = ((r % 32) / 16) * 2 + (c % 32) / 16;
                wb[tile * 1024 + face * 256 + (r % 16) * 16 + (c % 16)] = sm(W[static_cast<size_t>(r) * N + c]);
            }
        }
        auto buf_x = make_buffer(x_pages_all, 1024), buf_w = make_buffer(static_cast<uint64_t>(KT) * NT, 1024);
        auto buf_out = make_buffer(static_cast<uint64_t>(Mt) * NT, 4096);
        distributed::EnqueueWriteMeshBuffer(cq, buf_x, xb, true);
        distributed::EnqueueWriteMeshBuffer(cq, buf_w, wb, true);

        // the splits: the columns over 1, 2, 4, ... cores (at most a tile column each), the rows over what is left of the card
        std::vector<std::pair<uint32_t, uint32_t>> splits;
        for (uint32_t cc = 1; cc <= NT; cc *= 2) {
            for (uint32_t rr : {1u, 2u, 4u, 8u, 16u, 32u, 64u, all}) {
                rr = std::min({rr, all / cc, Mt});
                if (rr >= 1 && std::find(splits.begin(), splits.end(), std::make_pair(rr, cc)) == splits.end()) {
                    splits.emplace_back(rr, cc);
                }
            }
        }
        for (const auto& [R, Cc] : splits) {
            const uint32_t mt = (Mt + R - 1) / R, nc = (NT + Cc - 1) / Cc;
            const uint32_t rows_used = (Mt + mt - 1) / mt, cols_used = (NT + nc - 1) / nc, cores = rows_used * cols_used;
            // the memory of a core: its rows of the map, the weights of its columns, the ring of the output
            const uint32_t x_pages = (mt * 32 + 2 * pw + 2) * C / 1024 + 1;
            const uint64_t l1 = static_cast<uint64_t>(x_pages) * 1024 + static_cast<uint64_t>(KT) * nc * 1024 + 8 * 4096;
            if (l1 > 1'300'000) {
                continue;
            }
            Program program = CreateProgram();
            std::vector<CoreCoord> used;
            std::set<CoreRange> ranges;
            for (uint32_t i = 0; i < cores; i++) {
                used.push_back(CoreCoord{i % grid.x, i / grid.x});
                ranges.insert(CoreRange(used.back()));
            }
            const CoreRangeSet set(ranges);
            auto cb = [&](uint32_t index, uint32_t pages, uint32_t bytes, tt::DataFormat f) {
                CreateCircularBuffer(program, set, CircularBufferConfig(pages * bytes, {{index, f}}).set_page_size(index, bytes));
            };
            cb(0, x_pages, 1024, tt::DataFormat::Int8);
            cb(1, KT * nc, 1024, tt::DataFormat::Int8);
            cb(16, 8, 4096, tt::DataFormat::Int32);
            std::vector<uint32_t> rct, wct;
            TensorAccessorArgs(*buf_x->get_backing_buffer()).append_to(rct);
            TensorAccessorArgs(*buf_w->get_backing_buffer()).append_to(rct);
            TensorAccessorArgs(*buf_out->get_backing_buffer()).append_to(wct);
            auto reader = CreateKernel(program, zkml::common::kernel_path(__FILE__, "kernels/grid_reader.cpp"), set, ReaderDataMovementConfig(rct));
            auto writer = CreateKernel(program, zkml::common::kernel_path(__FILE__, "kernels/grid_writer.cpp"), set, WriterDataMovementConfig(wct));
            auto compute = CreateKernel(
                program,
                zkml::common::kernel_path(__FILE__, "kernels/grid_compute.cpp"),
                set,
                ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true});
            for (uint32_t i = 0; i < cores; i++) {
                const uint32_t r = i / cols_used, c = i % cols_used;
                const uint32_t m0 = r * mt, my_mt = std::min(mt, Mt - m0), n0 = c * nc, my_nc = std::min(nc, NT - n0);
                const uint32_t page0 = m0 * 32 * C / 1024;
                SetRuntimeArgs(program, reader, used[i], {uint32_t(buf_x->address()), page0, x_pages, uint32_t(buf_w->address()), KT, NT, n0, my_nc});
                SetRuntimeArgs(program, writer, used[i], {uint32_t(buf_out->address()), NT, m0, my_mt, n0, my_nc});
                SetRuntimeArgs(program, compute, used[i], {CT, C, my_mt, my_nc, pw, x_pages});
            }
            distributed::MeshWorkload wl;
            wl.add_program(distributed::MeshCoordinateRange(dev->shape()), std::move(program));
            std::vector<double> ms;
            for (uint32_t rep = 0; rep < runs + 1; rep++) {
                const auto t0 = std::chrono::steady_clock::now();
                distributed::EnqueueMeshWorkload(cq, wl, false);
                distributed::Finish(cq);
                if (rep != 0) {  // (the first compiles the kernels)
                    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                }
            }
            std::sort(ms.begin(), ms.end());
            const double t = ms[ms.size() / 2];
            std::vector<uint32_t> raw;
            distributed::EnqueueReadMeshBuffer(cq, raw, buf_out, true);
            uint64_t wrong = 0;
            for (uint32_t r = 0; r < Mt * 32; r++) {
                for (uint32_t c = 0; c < N; c++) {
                    const size_t tile = static_cast<size_t>(r / 32) * NT + c / 32, face = ((r % 32) / 16) * 2 + (c % 32) / 16;
                    const uint32_t v = raw[tile * 1024 + face * 256 + (r % 16) * 16 + (c % 16)];
                    const int64_t mag = v & 0x7FFFFFFFu, got = (v >> 31) ? -mag : mag;
                    wrong += got != exact[static_cast<size_t>(r) * N + c];
                }
            }
            std::printf(
                "| %s | %.2f G | %u x %u | %u | %.2f | %.0f | %.0f | %llu |\n", l.name, macs / 1e9, rows_used, cols_used, cores, t, macs / 1e9 / (t / 1e3),
                macs / 1e9 / (t / 1e3) / cores, (unsigned long long)wrong);
            std::fflush(stdout);
            rc |= wrong != 0;
        }
    }
    dev->close();
    return rc;
}
