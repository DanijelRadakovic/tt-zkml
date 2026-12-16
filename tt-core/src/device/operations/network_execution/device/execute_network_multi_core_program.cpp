// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The MultiCore program of execute_network: the network on a grid of R x C cores (multi_core_plan.hpp), the same three kernels on every
// core. A core's place in the grid is in the run-time arguments of its reader and writer.

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "common/kernel_path.hpp"
#include "execute_network_device_operation.hpp"
#include "multi_core_plan.hpp"
#include "network_plan.hpp"

using namespace tt;
using namespace tt::tt_metal;
using namespace tt::constants;
using zkml::common::kernel_include_dir;
using zkml::common::kernel_path;
namespace n = zkml::network;
namespace mc = zkml::network::mc;

namespace zkml::operations::network_execution {

namespace {

constexpr uint32_t writer_nonce_arg = 6;

// The nonce of a launch for the tags of the mailbox (multi_core_layout.hpp): never 0, different from launch to launch (a random start per
// process, then a counter), the same on every core of the launch.
uint32_t next_mail_nonce() {
    static std::atomic<uint32_t> counter{std::random_device{}()};
    return counter.fetch_add(1, std::memory_order_relaxed) % ((1u << zkml::network::mc::mail_nonce_bits) - 1) + 1;
}

}  // namespace

namespace {
constexpr uint32_t reader_args_fixed = 4;  // x address, first tile row, grid column, address of the lookup tables
}

ExecuteNetworkOperation::MultiCore::cached_program_t ExecuteNetworkOperation::MultiCore::create(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args, tensor_return_value_t& outputs) {
    const auto& x = tensor_args.x;
    const auto& weights = tensor_args.weights;
    auto* device = x.device();
    const NetworkPlan plan = NetworkPlan::make(x, weights, attributes.activations, tensor_args.lut, true, attributes.activation_bits, attributes.bias, attributes.skip_from);
    const auto [R, C] = ExecuteNetworkOperation::grid_of(attributes, tensor_args);
    std::string why;
    const auto made = MultiCorePlan::make(plan, R, C, device, &why);
    TT_FATAL(made.has_value(), "execute_network on {} x {} cores: {}", R, C, why);
    const MultiCorePlan& grid = *made;
    const uint32_t L = plan.layers;
    const uint32_t lut_tiles = plan.lut_tiles();
    const uint32_t mt = grid.mt;

    std::vector<CoreCoord> cores;
    std::set<CoreRange> ranges;
    for (uint32_t r = 0; r < R; r++) {
        for (uint32_t c = 0; c < C; c++) {
            cores.push_back(grid.core(r, c));
            ranges.insert(CoreRange(cores.back()));
        }
    }
    const CoreRangeSet all(ranges);

    Program program{};
    const DataFormat in_format = plan.fp32_in ? DataFormat::Float32 : DataFormat::Float16_b;
    auto format_of = [&](uint32_t index) {
        switch (index) {
            case mc::c_x:
            case mc::c_w: return in_format;
            case mc::c_acc:
            case n::c_bias: return DataFormat::Int32;
            case n::c_skip_a:
            case n::c_skip_b: return plan.act_format();
            case mc::c_act_a:
            case mc::c_act_b:
            case mc::c_out: return plan.act_format();
            case mc::c_gscale:
            case mc::c_scale_x:
            case mc::c_scale_w:
            case mc::c_scale_out:
            case mc::c_mail: return DataFormat::Float32;
            default: return DataFormat::UInt8;
        }
    };
    for (const auto& cb : grid.cbs) {
        CreateCircularBuffer(
            program,
            all,
            CircularBufferConfig(cb.num_pages * cb.page_bytes, {{cb.index, format_of(cb.index)}}).set_page_size(cb.index, cb.page_bytes));
    }

    // ---- reader ----
    std::vector<uint32_t> reader_ct = {16, L, grid.cap_w, C, mt, lut_tiles};
    TensorAccessorArgs(*x.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*weights.front().buffer()).append_to(reader_ct);
    TensorAccessorArgs(lut_tiles != 0 ? *tensor_args.lut->buffer() : *x.buffer()).append_to(reader_ct);
    auto reader_config = ReaderDataMovementConfig(reader_ct);
    reader_config.compiler_include_paths = {kernel_include_dir()};
    const KernelHandle reader_id =
        CreateKernel(program, kernel_path(__FILE__, "kernels/dataflow/multi_core_reader.cpp"), all, reader_config);

    // ---- writer ----
    const uint32_t has_softmax = grid.has_softmax ? 1u : 0u;  // one predicate for the buffers (the plan) and for both kernels
    std::vector<uint32_t> writer_ct = {L, grid.cap_acc, grid.cap_act, R, C, mt, has_softmax | (plan.wide() ? 2u : 0u)};
    TensorAccessorArgs(*outputs[ExecuteNetworkOperation::out_index()].buffer()).append_to(writer_ct);
    TensorAccessorArgs(*outputs[ExecuteNetworkOperation::scalers_index()].buffer()).append_to(writer_ct);
    TensorAccessorArgs(*outputs[ExecuteNetworkOperation::acc_index()].buffer()).append_to(writer_ct);
    auto writer_config = WriterDataMovementConfig(writer_ct);
    writer_config.compiler_include_paths = {kernel_include_dir()};
    const KernelHandle writer_id =
        CreateKernel(program, kernel_path(__FILE__, "kernels/dataflow/multi_core_writer.cpp"), all, writer_config);

    // ---- compute ----
    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest_mode[mc::c_acc] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest_mode[mc::c_gscale] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest_mode[n::c_bias] = UnpackToDestMode::UnpackToDestFp32;
    if (plan.fp32_in) {
        unpack_to_dest_mode[mc::c_x] = UnpackToDestMode::UnpackToDestFp32;
        unpack_to_dest_mode[mc::c_w] = UnpackToDestMode::UnpackToDestFp32;
    }
    const KernelHandle compute_id = CreateKernel(
        program,
        kernel_path(__FILE__, "kernels/compute/execute_network_multi_core.cpp"),
        all,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .fp32_dest_acc_en = true,
            .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
            .math_approx_mode = false,
            .compile_args =
                {mt,
                 plan.fp32_in ? 1u : 0u,
                 grid.cap_w,
                 grid.cap_acc,
                 grid.cap_act,
                 R,
                 C,
                 lut_tiles,
                 static_cast<uint32_t>(plan.wide() ? zkml::activation_tables::wide::E_MIN : zkml::activation_tables::E_MIN),
                 static_cast<uint32_t>(plan.wide() ? zkml::activation_tables::wide::SOFTMAX_E_MIN : zkml::activation_tables::SOFTMAX_E_MIN),
                 has_softmax + (grid.smx_counts ? 1u : 0u),  // 0: no softmax; 1: a softmax; 2: and `c_smx` has the counts of the rows
                 plan.act_bits,
                 grid.cap_skip[0],
                 grid.cap_skip[1],
                 grid.cap_bias,
                 grid.w_pages == 2 * grid.cap_w ? 1u : 0u,  // the weight buffer holds two layers: a layer's weights start at its start or in its middle
                 plan.has_extras() ? 1u : 0u},
            .compiler_include_paths = {kernel_include_dir()},
        });

    // ---- runtime args ----
    const std::vector<uint32_t> compute_args = plan.compute_args();
    auto noc_of = [&](uint32_t r, uint32_t c) { return device->worker_core_from_logical_core(grid.core(r, c)); };
    const uint32_t nonce = next_mail_nonce();  // one for the launch: every core tags its messages with it
    for (uint32_t r = 0; r < R; r++) {
        for (uint32_t c = 0; c < C; c++) {
            const CoreCoord core = grid.core(r, c);
            std::vector<uint32_t> ca = compute_args;
            ca.insert(ca.end(), {nonce, c});  // for the softmax of a layer: the tags of its slots, and the core's slice
            SetRuntimeArgs(program, compute_id, core, ca);

            std::vector<uint32_t> ra = {x.buffer()->address(), r * mt, c, lut_tiles != 0 ? tensor_args.lut->buffer()->address() : 0u};
            for (uint32_t l = 0; l < L; l++) {
                // (bit 31: the layer has a bias, whose tile row the reader loads after the weights)
                ra.insert(ra.end(), {weights[l].buffer()->address(), plan.Kt[l] | (plan.Nt[l] << 12) | (plan.bias[l] << 31)});  // at most 4095 each: compute_args
            }
            SetRuntimeArgs(program, reader_id, core, ra);

            std::vector<uint32_t> wa = {
                outputs[ExecuteNetworkOperation::out_index()].buffer()->address(),
                outputs[ExecuteNetworkOperation::scalers_index()].buffer()->address(),
                outputs[ExecuteNetworkOperation::acc_index()].buffer()->address(),
                r,
                c,
                plan.total_nt,
                nonce};
            for (uint32_t l = 0; l < L; l++) {
                wa.push_back(plan.Nt[l] | (plan.lut.softmax[l] != 0 ? 0x80000000u : 0u));  // one word per layer: see the writer
            }
            for (uint32_t p = 0; p < R; p++) {  // the cores of this grid column
                const auto v = noc_of(p, c);
                wa.insert(wa.end(), {static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y)});
            }
            for (uint32_t p = 0; p < C; p++) {  // the cores of this grid row
                const auto v = noc_of(r, p);
                wa.insert(wa.end(), {static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y)});
            }
            SetRuntimeArgs(program, writer_id, core, wa);
        }
    }
    return {std::move(program), {reader_id, writer_id, compute_id, L, std::move(cores)}};
}

void ExecuteNetworkOperation::MultiCore::override_runtime_arguments(
    cached_program_t& cached_program,
    const operation_attributes_t&,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& outputs) {
    auto& program = cached_program.program;
    const auto& shared = cached_program.shared_variables;
    // Shapes, dtypes and the grid (execute_network resolves it into the attributes) are part of the cache key; the addresses move, and
    // every launch has its own mailbox nonce.
    const uint32_t nonce = next_mail_nonce();
    for (const auto& core : shared.cores) {
        auto& reader_args = GetRuntimeArgs(program, shared.reader_id, core);
        reader_args[0] = tensor_args.x.buffer()->address();
        if (tensor_args.lut.has_value()) {
            reader_args[3] = tensor_args.lut->buffer()->address();
        }
        for (uint32_t l = 0; l < shared.layers; l++) {
            reader_args[reader_args_fixed + 2 * l] = tensor_args.weights[l].buffer()->address();
        }
        auto& writer_args = GetRuntimeArgs(program, shared.writer_id, core);
        writer_args[0] = outputs[ExecuteNetworkOperation::out_index()].buffer()->address();
        writer_args[1] = outputs[ExecuteNetworkOperation::scalers_index()].buffer()->address();
        writer_args[2] = outputs[ExecuteNetworkOperation::acc_index()].buffer()->address();
        writer_args[writer_nonce_arg] = nonce;
        GetRuntimeArgs(program, shared.compute_id, core)[zkml::network::compute_nonce_arg(shared.layers)] = nonce;
    }
}

}  // namespace zkml::operations::network_execution
