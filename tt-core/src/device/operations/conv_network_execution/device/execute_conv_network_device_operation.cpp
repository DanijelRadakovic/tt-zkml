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

#include "ttnn/operation.hpp"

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
constexpr uint32_t writer_nonce_arg = 4;

uint32_t next_mail_nonce() {
    static std::atomic<uint32_t> counter{std::random_device{}()};
    return counter.fetch_add(1, std::memory_order_relaxed) % ((1u << mc::mail_nonce_bits) - 1) + 1;
}

DataFormat format_of(uint32_t index) {
    switch (index) {
        case cv::c_bf:
        case cv::c_gscale:
        case cv::c_one:
        case cv::c_scale_out:
        case cv::c_tab:
        case cv::c_hdr:
        case mc::c_mail: return DataFormat::Float32;
        case cv::c_acc:
        case cv::c_accr:
        case n::c_bias: return DataFormat::Int32;
        default: return DataFormat::UInt8;
    }
}
}  // namespace

std::vector<std::array<uint32_t, 3>> ExecuteConvNetworkOperation::circular_buffers(const std::vector<uint32_t>& s) {
    constexpr uint32_t f32 = 4096, i32 = 4096, u8 = 1024;
    std::vector<std::array<uint32_t, 3>> cbs = {
        {cv::c_prev, s[cap_prev], u8},
        {cv::c_g, std::max<uint32_t>(s[g_tiles], 1), u8},
        {cv::c_qw, s[cap_qw], u8},
        {cv::c_acc, cv::ring_pages, i32},
        {cv::c_act, s[cap_act], u8},
        {cv::c_tab, s[cap_tab], f32},
        {cv::c_bf, s[cap_bf], f32},
        {cv::c_gscale, 1, f32},
        {cv::c_one, 1, f32},
        {cv::c_accr, cv::ring_pages, i32},
        {n::c_bias, s[cap_bf], i32},
        {cv::c_go, 4, 64},
        {cv::c_own, cv::ring_pages, u8},
        {cv::c_scale_out, n::scaler_pages, f32},
        {mc::c_mail, 1, mc::mail_bytes(s[layers])},
        {cv::c_pin, std::max<uint32_t>(s[cap_pool], 1), u8},
        {cv::c_pout, 1, u8},
        {cv::c_hdr, 1, f32},
    };
    if (s[cap_skip] != 0) {
        cbs.push_back({cv::c_skip, s[cap_skip], u8});
    }
    if (s[lut_tiles] != 0) {
        cbs.push_back({cv::c_lut, s[lut_tiles], u8});
    }
    return cbs;
}

CoreCoord ExecuteConvNetworkOperation::core_of(IDevice* device, uint32_t cores, uint32_t c) {
    // (as a grid row of execute_network: columns of the worker grid, filled from the top)
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t cols = (cores + grid.y - 1) / grid.y;
    const uint32_t per_col = (cores + cols - 1) / cols;
    return CoreCoord{c / per_col, c % per_col};
}

ttsl::hash::hash_t ExecuteConvNetworkOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t&) {
    // the plan, which fixes every tensor's size; not the exponent of the input
    return operation::hash_operation<ExecuteConvNetworkOperation>(a.size, a.compute_args, a.writer_args, a.reader_args);
}

void ExecuteConvNetworkOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    TT_FATAL(a.size.size() == sizes, "execute_conv_network: {} sizes", a.size.size());
    const uint32_t L = a.size[layers], C = a.size[cores];
    TT_FATAL(L >= 1 && C >= 1 && C <= cv::max_cores, "execute_conv_network: {} layers on {} cores", L, C);
    TT_FATAL(t.weights.size() == L && t.biases.size() == L, "execute_conv_network: {} weights and {} biases for {} layers", t.weights.size(), t.biases.size(), L);
    TT_FATAL(a.writer_args.size() == L * cv::writer_layer_args && a.reader_args.size() == L * cv::reader_layer_args, "execute_conv_network: the arguments of the layers");
    TT_FATAL(a.compute_args.size() == cv::compute_fixed_args + L * cv::compute_layer_args && a.compute_args.size() <= n::max_kernel_args,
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

    std::vector<uint32_t> reader_ct = {L, s[g_tiles], s[cap_prev], s[cap_tab], s[cap_qw], s[cap_bf], s[cap_skip], s[lut_tiles]};
    TensorAccessorArgs(*t.store.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.g.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.tables.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.weights.front().buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.biases.front().buffer()).append_to(reader_ct);
    TensorAccessorArgs(*outputs[1].buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.lut.buffer()).append_to(reader_ct);
    auto reader_config = ReaderDataMovementConfig(reader_ct);
    reader_config.compiler_include_paths = {kernel_include_dir()};
    const KernelHandle reader_id = CreateKernel(program, kernel_path(__FILE__, "kernels/dataflow/conv_reader.cpp"), all, reader_config);

    std::vector<uint32_t> writer_ct = {L, C};
    TensorAccessorArgs(*outputs[0].buffer()).append_to(writer_ct);
    TensorAccessorArgs(*outputs[1].buffer()).append_to(writer_ct);
    TensorAccessorArgs(*t.store.buffer()).append_to(writer_ct);
    auto writer_config = WriterDataMovementConfig(writer_ct);
    writer_config.compiler_include_paths = {kernel_include_dir()};
    const KernelHandle writer_id = CreateKernel(program, kernel_path(__FILE__, "kernels/dataflow/conv_writer.cpp"), all, writer_config);

    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (const uint32_t cb : {cv::c_acc, cv::c_accr, cv::c_gscale, cv::c_one, n::c_bias}) {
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
            .compile_args = {s[g_tiles], s[cap_prev], s[cap_tab], s[cap_qw], s[cap_act], s[cap_bf], std::max<uint32_t>(s[cap_skip], 1), C, s[lut_tiles]},
            .compiler_include_paths = {kernel_include_dir()},
        });

    const uint32_t nonce = next_mail_nonce();
    for (uint32_t c = 0; c < C; c++) {
        const CoreCoord core = cores_of_row[c];
        std::vector<uint32_t> ca = a.compute_args;
        ca[1] = c;
        ca[2] = static_cast<uint32_t>(a.input_exponent);
        SetRuntimeArgs(program, compute_id, core, ca);

        std::vector<uint32_t> ra = {t.x.buffer()->address(), t.store.buffer()->address(), t.g.buffer()->address(), t.tables.buffer()->address(), outputs[1].buffer()->address(), c, t.lut.buffer()->address()};
        ra.insert(ra.end(), a.reader_args.begin(), a.reader_args.end());
        for (uint32_t l = 0; l < L; l++) {
            const uint32_t at = cv::reader_fixed_args + cv::reader_layer_args * l;
            ra[at] = t.weights[l].buffer()->address();
            ra[at + 1] = t.biases[l].buffer()->address();
            ra[at + 7] = a.reader_args[cv::reader_layer_args * l + 7] == 0 ? t.x.buffer()->address() : t.store.buffer()->address();  // (0: the layer reads x)
        }
        SetRuntimeArgs(program, reader_id, core, ra);

        std::vector<uint32_t> wa = {outputs[0].buffer()->address(), outputs[1].buffer()->address(), t.store.buffer()->address(), c, nonce};
        wa.insert(wa.end(), a.writer_args.begin(), a.writer_args.end());
        for (uint32_t p = 0; p < C; p++) {
            const auto v = device->worker_core_from_logical_core(cores_of_row[p]);
            wa.insert(wa.end(), {static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y)});
        }
        SetRuntimeArgs(program, writer_id, core, wa);
    }
    std::vector<bool> reads_x;
    for (uint32_t l = 0; l < L; l++) {
        reads_x.push_back(a.reader_args[cv::reader_layer_args * l + 7] == 0);
    }
    return {std::move(program), {reader_id, writer_id, compute_id, L, std::move(cores_of_row), std::move(reads_x)}};
}

void ExecuteConvNetworkOperation::Program::override_runtime_arguments(
    cached_program_t& cached, const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& outputs) {
    auto& program = cached.program;
    const auto& shared = cached.shared_variables;
    const uint32_t nonce = next_mail_nonce();
    for (const auto& core : shared.cores) {
        auto& ra = GetRuntimeArgs(program, shared.reader_id, core);
        // (the source of a layer: x where it was x, which the program marked by the address it had then)
        const uint32_t old_x = ra[0];
        ra[0] = t.x.buffer()->address();
        ra[1] = t.store.buffer()->address();
        ra[2] = t.g.buffer()->address();
        ra[3] = t.tables.buffer()->address();
        ra[4] = outputs[1].buffer()->address();
        ra[6] = t.lut.buffer()->address();
        for (uint32_t l = 0; l < shared.layers; l++) {
            const uint32_t at = cv::reader_fixed_args + cv::reader_layer_args * l;
            const bool reads_x = shared.reads_x[l];
            (void)old_x;
            ra[at] = t.weights[l].buffer()->address();
            ra[at + 1] = t.biases[l].buffer()->address();
            ra[at + 7] = reads_x ? t.x.buffer()->address() : t.store.buffer()->address();
        }
        auto& wa = GetRuntimeArgs(program, shared.writer_id, core);
        wa[0] = outputs[0].buffer()->address();
        wa[1] = outputs[1].buffer()->address();
        wa[2] = t.store.buffer()->address();
        wa[writer_nonce_arg] = nonce;
        GetRuntimeArgs(program, shared.compute_id, core)[2] = static_cast<uint32_t>(a.input_exponent);
    }
}

}  // namespace zkml::operations::conv_network_execution
