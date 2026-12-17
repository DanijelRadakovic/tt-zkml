// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include "execute_conv_network_device_operation.hpp"

#include <atomic>
#include <random>
#include <set>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "common/kernel_path.hpp"
#include "common/l1_check.hpp"
#include "conv_layout.hpp"
#include "device/operations/network_execution/device/multi_core_layout.hpp"
#include "device/operations/network_execution/device/network_layout.hpp"

using namespace tt;
using namespace tt::tt_metal;
using zkml::common::kernel_include_dir;
using zkml::common::kernel_path;
namespace cv = zkml::network::cv;
namespace mc = zkml::network::mc;
namespace n = zkml::network;

namespace zkml::operations::conv_network_execution {

namespace {
constexpr uint32_t writer_nonce_arg = 3;

uint32_t next_mail_nonce() {
    static std::atomic<uint32_t> counter{std::random_device{}()};
    return counter.fetch_add(1, std::memory_order_relaxed) % ((1u << mc::mail_nonce_bits) - 1) + 1;
}

DataFormat format_of(uint32_t index) {
    switch (index) {
        case cv::c_x:
        case cv::c_bf:
        case cv::c_gscale:
        case cv::c_one:
        case cv::c_scale_x:
        case cv::c_scale_out:
        case mc::c_mail: return DataFormat::Float32;
        case cv::c_acc:
        case n::c_bias: return DataFormat::Int32;
        default: return DataFormat::UInt8;
    }
}
}  // namespace

std::vector<std::array<uint32_t, 3>> ExecuteConvNetworkOperation::circular_buffers(const std::vector<uint32_t>& s) {
    constexpr uint32_t f32 = 4096, i32 = 4096, u8 = 1024;
    std::vector<std::array<uint32_t, 3>> cbs = {
        {cv::c_x, s[mt0] * s[kt0], f32},
        {cv::c_g, std::max<uint32_t>(s[g_tiles], 1), u8},
        {cv::c_qw, s[cap_qw], u8},
        {cv::c_acc, s[cap_acc], i32},
        {cv::c_act, s[cap_act], u8},
        {cv::c_prev, std::max<uint32_t>(s[cap_prev], 1), u8},
        {cv::c_bf, s[cap_bf], f32},
        {cv::c_gscale, 1, f32},
        {cv::c_done, 2, 64},
        {cv::c_one, 1, f32},
        {n::c_bias, s[cap_bf], i32},
        {cv::c_own, std::max<uint32_t>(s[cap_own], 1), u8},
        {cv::c_scale_x, n::scaler_pages, f32},
        {cv::c_scale_out, n::scaler_pages, f32},
        {mc::c_mail, 1, mc::mail_bytes(s[layers])},
        {cv::c_pool, std::max<uint32_t>(s[cap_pool], 1), u8},
    };
    return cbs;
}

CoreCoord ExecuteConvNetworkOperation::core_of(IDevice* device, uint32_t cores, uint32_t c) {
    // (as a grid row of execute_network: columns of the worker grid, filled from the top)
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t cols = (cores + grid.y - 1) / grid.y;
    const uint32_t per_col = (cores + cols - 1) / cols;
    return CoreCoord{c / per_col, c % per_col};
}

void ExecuteConvNetworkOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    TT_FATAL(a.size.size() == sizes, "execute_conv_network: {} sizes", a.size.size());
    const uint32_t L = a.size[layers], C = a.size[cores];
    TT_FATAL(L >= 1 && C >= 1 && C <= cv::max_cores, "execute_conv_network: {} layers on {} cores", L, C);
    TT_FATAL(t.weights.size() == L && t.biases.size() == L, "execute_conv_network: {} weights and {} biases for {} layers", t.weights.size(), t.biases.size(), L);
    TT_FATAL(a.writer_args.size() == L * cv::writer_layer_args && a.reader_words.size() == L, "execute_conv_network: the arguments of the layers");
    TT_FATAL(a.compute_args.size() >= cv::compute_fixed_args + L * cv::compute_layer_args && a.compute_args.size() <= n::max_kernel_args,
        "execute_conv_network: {} arguments of the compute kernel (at most {})", a.compute_args.size(), n::max_kernel_args);
    const auto grid = t.x.device()->compute_with_storage_grid_size();
    TT_FATAL(C <= grid.x * grid.y, "execute_conv_network: {} cores", C);
    TT_FATAL(!a.output_memory_config.is_sharded(), "execute_conv_network: sharded output is not supported");
}

ExecuteConvNetworkOperation::spec_return_value_t ExecuteConvNetworkOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t&) {
    const PageConfig tile_page(ttnn::Layout::TILE);
    auto spec = [&](uint32_t tiles, DataType type) {
        return TensorSpec(ttnn::Shape({constants::TILE_HEIGHT * tiles, constants::TILE_WIDTH}), TensorLayout(type, tile_page, a.output_memory_config));
    };
    return {spec(1 + a.size[layers], DataType::FLOAT32), spec(a.size[acc_tiles], DataType::UINT32)};
}

ExecuteConvNetworkOperation::tensor_return_value_t ExecuteConvNetworkOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    tensor_return_value_t outputs;
    for (const auto& spec : compute_output_specs(a, t)) {
        outputs.push_back(ttnn::create_device_tensor(spec, t.x.device()));
    }
    return outputs;
}

ExecuteConvNetworkOperation::Program::cached_program_t ExecuteConvNetworkOperation::Program::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& outputs) {
    auto* device = t.x.device();
    const auto& s = a.size;
    const uint32_t L = s[layers], C = s[cores];

    std::vector<CoreCoord> cores_of_row;
    std::set<CoreRange> ranges;
    for (uint32_t c = 0; c < C; c++) {
        cores_of_row.push_back(core_of(device, C, c));
        ranges.insert(CoreRange(cores_of_row.back()));
    }
    const CoreRangeSet all(ranges);

    tt::tt_metal::Program program{};
    std::vector<zkml::common::CbSpec> specs;
    for (const auto& cb : circular_buffers(s)) {
        specs.push_back({cb[0], cb[1], cb[2]});
    }
    zkml::common::check_if_cbs_can_fit_in_l1(device, specs, "execute_conv_network: the network does not fit the memory of a core.");
    for (const auto& cb : specs) {
        CreateCircularBuffer(
            program, all, CircularBufferConfig(cb.num_pages * cb.page_bytes, {{cb.index, format_of(cb.index)}}).set_page_size(cb.index, cb.page_bytes));
    }

    std::vector<uint32_t> reader_ct = {L, s[mt0], s[kt0], s[g_tiles], s[cap_qw], s[cap_bf]};
    TensorAccessorArgs(*t.x.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.g.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.weights.front().buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.biases.front().buffer()).append_to(reader_ct);
    auto reader_config = ReaderDataMovementConfig(reader_ct);
    reader_config.compiler_include_paths = {kernel_include_dir()};
    const KernelHandle reader_id = CreateKernel(program, kernel_path(__FILE__, "kernels/dataflow/conv_reader.cpp"), all, reader_config);

    std::vector<uint32_t> writer_ct = {L, C, s[cap_acc], std::max<uint32_t>(s[cap_prev], 1), std::max<uint32_t>(s[cap_own], 1)};
    TensorAccessorArgs(*outputs[0].buffer()).append_to(writer_ct);
    TensorAccessorArgs(*outputs[1].buffer()).append_to(writer_ct);
    auto writer_config = WriterDataMovementConfig(writer_ct);
    writer_config.compiler_include_paths = {kernel_include_dir()};
    const KernelHandle writer_id = CreateKernel(program, kernel_path(__FILE__, "kernels/dataflow/conv_writer.cpp"), all, writer_config);

    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (const uint32_t cb : {cv::c_x, cv::c_acc, cv::c_gscale, cv::c_one, n::c_bias}) {
        unpack_to_dest_mode[cb] = UnpackToDestMode::UnpackToDestFp32;
    }
    const KernelHandle compute_id = CreateKernel(
        program,
        kernel_path(__FILE__, "kernels/compute/execute_conv_network.cpp"),
        all,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .fp32_dest_acc_en = true,
            .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
            .math_approx_mode = false,
            .compile_args =
                {s[mt0] * s[kt0],
                 s[g_tiles],
                 s[cap_qw],
                 s[cap_acc],
                 s[cap_act],
                 std::max<uint32_t>(s[cap_prev], 1),
                 s[cap_bf],
                 s[cap_bf],
                 std::max<uint32_t>(s[cap_own], 1),
                 C},
            .compiler_include_paths = {kernel_include_dir()},
        });

    const uint32_t nonce = next_mail_nonce();
    for (uint32_t c = 0; c < C; c++) {
        const CoreCoord core = cores_of_row[c];
        SetRuntimeArgs(program, compute_id, core, a.compute_args);

        std::vector<uint32_t> ra = {t.x.buffer()->address(), t.g.buffer()->address(), c};
        for (uint32_t l = 0; l < L; l++) {
            ra.insert(ra.end(), {t.weights[l].buffer()->address(), t.biases[l].buffer()->address(), a.reader_words[l]});
        }
        SetRuntimeArgs(program, reader_id, core, ra);

        std::vector<uint32_t> wa = {outputs[0].buffer()->address(), outputs[1].buffer()->address(), c, nonce};
        wa.insert(wa.end(), a.writer_args.begin(), a.writer_args.end());
        for (uint32_t p = 0; p < C; p++) {
            const auto v = device->worker_core_from_logical_core(cores_of_row[p]);
            wa.insert(wa.end(), {static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y)});
        }
        SetRuntimeArgs(program, writer_id, core, wa);
    }
    return {std::move(program), {reader_id, writer_id, L, std::move(cores_of_row)}};
}

void ExecuteConvNetworkOperation::Program::override_runtime_arguments(
    cached_program_t& cached, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& outputs) {
    auto& program = cached.program;
    const auto& shared = cached.shared_variables;
    const uint32_t nonce = next_mail_nonce();
    for (const auto& core : shared.cores) {
        auto& ra = GetRuntimeArgs(program, shared.reader_id, core);
        ra[0] = t.x.buffer()->address();
        ra[1] = t.g.buffer()->address();
        for (uint32_t l = 0; l < shared.layers; l++) {
            ra[cv::reader_fixed_args + cv::reader_layer_args * l] = t.weights[l].buffer()->address();
            ra[cv::reader_fixed_args + cv::reader_layer_args * l + 1] = t.biases[l].buffer()->address();
        }
        auto& wa = GetRuntimeArgs(program, shared.writer_id, core);
        wa[0] = outputs[0].buffer()->address();
        wa[1] = outputs[1].buffer()->address();
        wa[writer_nonce_arg] = nonce;
    }
}

}  // namespace zkml::operations::conv_network_execution
