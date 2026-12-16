// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// Host side of the multi-core network benchmark program: the network of execute_network (ReLU or no activation, bf16 or fp32 input) on a
// grid of R x C Tensix cores. The grid row selects a slice of the batch, the grid column a slice of the output columns of every layer:
//   R = 1, C > 1   column split        R > 1, C = 1   batch split        R > 1, C > 1   both        R = C = 1   one core
// See kernels/mc_layout.hpp and the three kernels. The outputs have the layout of execute_network's (out, scalers, acc); the scalers
// tensor has one more tile, with the run time of the first core in cycles.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "common/kernel_path.hpp"
#include "kernels/mc_layout.hpp"

namespace zkml::mc {

using namespace tt::tt_metal;
using tt::DataFormat;

class Network {
public:
    ttnn::Tensor out, scalers, acc;
    uint32_t R, C, L, M;
    std::vector<uint32_t> widths;
    uint64_t l1_bytes = 0;  // circular buffers of one core
    uint32_t w_layers_ahead = 1;  // layers of weights the weight buffer holds

    /// Throws std::runtime_error when the shapes cannot be split this way or the buffers of a core do not fit in L1.
    Network(ttnn::MeshDevice* dev, const ttnn::Tensor& x, const std::vector<ttnn::Tensor>& weights, uint32_t rows, uint32_t cols)
        : R(rows), C(cols), L(static_cast<uint32_t>(weights.size())), M(x.logical_shape()[0]), dev_(dev) {
        const bool fp32 = x.dtype() == DataType::FLOAT32;
        const uint32_t Mt = M / 32;
        auto fail = [&](const std::string& why) { throw std::runtime_error(fmt::format("{} x {} cores: {}", R, C, why)); };
        if (R > max_group || C > max_group || Mt % R != 0) {
            fail(fmt::format("{} tile rows cannot be split over {} grid rows", Mt, R));
        }
        const uint32_t mt = Mt / R;
        std::vector<uint32_t> Kt, Nt, nt_off;
        uint32_t total_nt = 0, cap_w = 0, cap_acc = 0, cap_act = 0;
        for (uint32_t l = 0; l < L; l++) {
            Kt.push_back(weights[l].logical_shape()[0] / 32);
            Nt.push_back(weights[l].logical_shape()[1] / 32);
            widths.push_back(Nt[l] * 32);
            if (Nt[l] % C != 0) {
                fail(fmt::format("layer {} has {} tile columns", l, Nt[l]));
            }
            if (Kt[l] > max_kt) {
                fail(fmt::format("layer {} has K = {}, at most {}", l, Kt[l] * 32, max_kt * 32));
            }
            nt_off.push_back(total_nt);
            total_nt += Nt[l];
            cap_w = std::max(cap_w, Kt[l] * Nt[l] / C);
            cap_acc = std::max(cap_acc, mt * Nt[l] / C);
            cap_act = std::max(cap_act, mt * Kt[l]);
        }

        // Placement: the cores of a grid row are one column of cores (or, for 16, two columns of 8 next to each other), so they are a
        // rectangle and one multicast write reaches all of them. The virtual x of the logical columns 6 and 7 are not adjacent, so a pair
        // of columns never spans them.
        const auto grid = dev->compute_with_storage_grid_size();
        const bool two = C > grid.y;
        const uint32_t per_col = two ? 8 : C;
        const std::vector<uint32_t> pair_base = {0, 2, 4, 7, 9};
        if ((two && (C != 16 || R > pair_base.size())) || (!two && R > grid.x)) {
            fail("no placement for this grid on the chip");
        }
        auto core_of = [&](uint32_t r, uint32_t c) { return CoreCoord{(two ? pair_base[r] : r) + c / per_col, c % per_col}; };
        std::set<CoreRange> ranges;
        for (uint32_t r = 0; r < R; r++) {
            for (uint32_t c = 0; c < C; c++) {
                ranges.insert(CoreRange(core_of(r, c)));
            }
        }
        const CoreRangeSet cores(ranges);

        const DataFormat in_format = fp32 ? DataFormat::Float32 : DataFormat::Float16_b;
        struct Cb {
            uint32_t index, pages;
            DataFormat format;
        };
        std::vector<Cb> cbs = {
            {c_x, mt * Kt[0], in_format},
            {c_w, 2 * cap_w, in_format},  // two layers, so that the reader is a whole layer ahead of compute (one layer if L1 is short)
            {c_qw, cap_w, DataFormat::UInt8},
            {c_acc, cap_acc, DataFormat::Int32},
            {c_act_a, cap_act, DataFormat::UInt8},
            {c_act_b, cap_act, DataFormat::UInt8},
            {c_gscale, scaler_pages, DataFormat::Float32},
            {c_done, 2, DataFormat::UInt8},
            {c_out, out_ring_pages, DataFormat::UInt8},
            {c_scale_x, scaler_pages, DataFormat::Float32},
            {c_scale_w, scaler_pages, DataFormat::Float32},
            {c_scale_out, scaler_pages, DataFormat::Float32},
            {c_mail, 1, DataFormat::Float32},
        };
        const auto& allocator = dev->allocator();
        const uint64_t l1_free = allocator->get_bank_size(BufferType::L1);
        auto total = [&] {
            uint64_t b = 0;
            for (const auto& cb : cbs) {
                b += static_cast<uint64_t>(cb.pages) * (cb.index == c_mail ? mail_bytes : tt::tile_size(cb.format));
            }
            return b;
        };
        if (total() + 64 * cbs.size() > l1_free) {
            cbs[1].pages = cap_w;
        }
        w_layers_ahead = cbs[1].pages / cap_w;
        l1_bytes = total();
        if (l1_bytes + 64 * cbs.size() > l1_free) {
            fail(fmt::format("the buffers of a core need {} KB of L1, {} KB are free", l1_bytes / 1024, l1_free / 1024));
        }

        const tt::tt_metal::PageConfig tile_page(ttnn::Layout::TILE);
        auto make = [&](uint32_t h, uint32_t w, DataType type) {
            return ttnn::create_device_tensor(
                TensorSpec(ttnn::Shape({h, w}), TensorLayout(type, tile_page, ttnn::MemoryConfig{})), dev);
        };
        out = make(M, widths.back(), DataType::UINT8);
        scalers = make(32 * (2 + 2 * L), 32, DataType::FLOAT32);
        acc = make(M, total_nt * 32, DataType::UINT32);

        Program program = CreateProgram();
        for (const auto& cb : cbs) {
            const uint32_t page = cb.index == c_mail ? mail_bytes : tt::tile_size(cb.format);
            CreateCircularBuffer(
                program, cores, CircularBufferConfig(cb.pages * page, {{cb.index, cb.format}}).set_page_size(cb.index, page));
        }
        const std::string dir = zkml::common::kernel_path(__FILE__, "kernels");
        const std::vector<std::filesystem::path> includes = {zkml::common::kernel_include_dir(), dir};

        std::vector<uint32_t> reader_ct = {16, L, cap_w, C, mt};
        TensorAccessorArgs(*x.buffer()).append_to(reader_ct);
        TensorAccessorArgs(*weights.front().buffer()).append_to(reader_ct);
        auto reader_config = ReaderDataMovementConfig(reader_ct);
        reader_config.compiler_include_paths = includes;
        const auto reader = CreateKernel(program, dir + "/mc_reader.cpp", cores, reader_config);

        std::vector<uint32_t> writer_ct = {L, cap_acc, cap_act, R, C, mt, std::getenv("MC_SEND") ? static_cast<uint32_t>(std::atoi(std::getenv("MC_SEND"))) : 0u};
        TensorAccessorArgs(*out.buffer()).append_to(writer_ct);
        TensorAccessorArgs(*scalers.buffer()).append_to(writer_ct);
        TensorAccessorArgs(*acc.buffer()).append_to(writer_ct);
        auto writer_config = WriterDataMovementConfig(writer_ct);
        writer_config.compiler_include_paths = includes;
        const auto writer = CreateKernel(program, dir + "/mc_writer.cpp", cores, writer_config);

        std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
        unpack_to_dest_mode[c_acc] = UnpackToDestMode::UnpackToDestFp32;
        unpack_to_dest_mode[c_gscale] = UnpackToDestMode::UnpackToDestFp32;
        if (fp32) {
            unpack_to_dest_mode[c_x] = UnpackToDestMode::UnpackToDestFp32;
            unpack_to_dest_mode[c_w] = UnpackToDestMode::UnpackToDestFp32;
        }
        const auto compute = CreateKernel(
            program,
            dir + "/mc_compute.cpp",
            cores,
            ComputeConfig{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
                .math_approx_mode = false,
                .compile_args = {mt, fp32 ? 1u : 0u, cap_w, cap_acc, cap_act, R, C},
                .compiler_include_paths = includes,
            });

        std::vector<uint32_t> compute_args = {L};
        for (uint32_t l = 0; l < L; l++) {
            compute_args.insert(compute_args.end(), {Kt[l], Nt[l], l + 1 < L ? 1u : 0u});  // ReLU on every layer but the last
        }
        for (uint32_t r = 0; r < R; r++) {
            for (uint32_t c = 0; c < C; c++) {
                const CoreCoord core = core_of(r, c);
                SetRuntimeArgs(program, compute, core, compute_args);

                std::vector<uint32_t> ra = {x.buffer()->address(), r * mt, c};
                for (uint32_t l = 0; l < L; l++) {
                    ra.insert(ra.end(), {weights[l].buffer()->address(), Kt[l], Nt[l]});
                }
                SetRuntimeArgs(program, reader, core, ra);

                const auto v0 = dev->worker_core_from_logical_core(core_of(r, 0)), v1 = dev->worker_core_from_logical_core(core_of(r, C - 1));
                std::vector<uint32_t> wa = {out.buffer()->address(), scalers.buffer()->address(), acc.buffer()->address(), r, c, total_nt,
                                            static_cast<uint32_t>(v0.x), static_cast<uint32_t>(v0.y), static_cast<uint32_t>(v1.x),
                                            static_cast<uint32_t>(v1.y)};
                for (uint32_t l = 0; l < L; l++) {
                    wa.insert(wa.end(), {Nt[l], nt_off[l]});
                }
                for (uint32_t p = 0; p < R; p++) {  // the cores of this grid column
                    const auto v = dev->worker_core_from_logical_core(core_of(p, c));
                    wa.insert(wa.end(), {static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y)});
                }
                for (uint32_t p = 0; p < C; p++) {  // the cores of this grid row
                    const auto v = dev->worker_core_from_logical_core(core_of(r, p));
                    wa.insert(wa.end(), {static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y)});
                }
                SetRuntimeArgs(program, writer, core, wa);
            }
        }
        workload_.add_program(distributed::MeshCoordinateRange(dev->shape()), std::move(program));
    }

    /// One run of the network; returns when the device is done.
    void run() {
        auto& cq = dev_->mesh_command_queue();
        distributed::EnqueueMeshWorkload(cq, workload_, false);
        distributed::Finish(cq);
    }

    /// The scalers (x, the weights of every layer, the requantization of every layer) and the run time of the first core in cycles.
    struct Scalers {
        float x;
        std::vector<float> w, out;
        uint64_t cycles;
    };
    Scalers read_scalers() const {
        const auto v = scalers.to_vector<float>();
        auto word = [&](uint32_t tile, uint32_t i) {
            uint32_t u;
            std::memcpy(&u, &v[static_cast<size_t>(tile) * 32 * 32 + i], 4);
            return u;
        };
        auto f = [&](uint32_t tile) { return v[static_cast<size_t>(tile) * 32 * 32]; };
        Scalers s;
        s.x = f(0);
        for (uint32_t l = 0; l < L; l++) {
            s.w.push_back(f(1 + l));
            s.out.push_back(f(1 + L + l));
        }
        s.cycles = word(1 + 2 * L, 0) | (static_cast<uint64_t>(word(1 + 2 * L, 1)) << 32);
        return s;
    }

    /// The accumulator of layer l as signed integers, [M, N_l] row-major.
    std::vector<int32_t> acc_values(uint32_t l, const std::vector<uint32_t>& all) const {
        uint32_t total = 0, off = 0;
        for (uint32_t i = 0; i < L; i++) {
            off += i < l ? widths[i] : 0;
            total += widths[i];
        }
        std::vector<int32_t> r(static_cast<size_t>(M) * widths[l]);
        for (uint32_t m = 0; m < M; m++) {
            for (uint32_t n = 0; n < widths[l]; n++) {
                const uint32_t u = all[static_cast<size_t>(m) * total + off + n];
                const int32_t mag = static_cast<int32_t>(u & 0x7FFFFFFFu);
                r[static_cast<size_t>(m) * widths[l] + n] = (u >> 31) ? -mag : mag;
            }
        }
        return r;
    }

private:
    ttnn::MeshDevice* dev_;
    distributed::MeshWorkload workload_;
};

}  // namespace zkml::mc
