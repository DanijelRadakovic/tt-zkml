// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include "execute_conv_view_device_operation.hpp"

#include <atomic>
#include <random>
#include <set>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "ttnn/operation.hpp"

#include "common/kernel_path.hpp"
#include "common/l1_check.hpp"
#include "device/operations/network_execution/device/multi_core_layout.hpp"
#include "device/operations/network_execution/device/network_layout.hpp"
#include "device/operations/conv_network_execution/device/conv_layout.hpp"
#include "view_layout.hpp"

using namespace tt;
using namespace tt::tt_metal;
using zkml::common::kernel_include_dir;
using zkml::common::kernel_path;
namespace vw = zkml::network::vw;
namespace mc = zkml::network::mc;
namespace n = zkml::network;

namespace zkml::operations::conv_view_execution {

namespace {
constexpr uint32_t writer_nonce_arg = 4;

uint32_t next_mail_nonce() {
    static std::atomic<uint32_t> counter{std::random_device{}()};
    return counter.fetch_add(1, std::memory_order_relaxed) % ((1u << mc::mail_nonce_bits) - 1) + 1;
}

DataFormat format_of(uint32_t index) {
    switch (index) {
        case vw::c_bf:
        case vw::c_gscale:
        case vw::c_scale_out:
        case mc::c_mail: return DataFormat::Float32;
        case vw::c_acc:
        case vw::c_accr:
        case vw::c_mask:
        case n::c_bias: return DataFormat::Int32;
        default: return DataFormat::UInt8;
    }
}
}  // namespace

std::vector<std::array<uint32_t, 3>> ExecuteConvViewOperation::circular_buffers(const std::vector<uint32_t>& s) {
    constexpr uint32_t f32 = 4096, i32 = 4096, u8 = 1024;
    std::vector<std::array<uint32_t, 3>> cbs = {
        {vw::c_x, s[cap_x], u8},
        {vw::c_qw, s[cap_qw], u8},
        {vw::c_acc, vw::ring_pages, i32},
        {vw::c_mask, vw::ring_pages, i32},
        {vw::c_bf, s[cap_nc], f32},
        {vw::c_gscale, 1, f32},
        {vw::c_accr, vw::ring_pages, i32},
        {n::c_bias, s[cap_nc], i32},
        {vw::c_go, 4, 64},
        {vw::c_own, vw::ring_pages, u8},
        {vw::c_scale_out, n::scaler_pages, f32},
        {mc::c_mail, 1, mc::mail_bytes(s[layers])},
        {vw::c_stage, 1, vw::stage_bytes},
        {vw::c_pin, 1, std::max<uint32_t>(s[cap_pin], 64)},
    };
    if (s[cap_sx] != 0) {
        cbs.push_back({vw::c_skx, s[cap_sx], u8});
        cbs.push_back({vw::c_skip, vw::ring_pages, u8});
    }
    if (s[lut_tiles] != 0) {
        cbs.push_back({zkml::network::cv::c_lut, s[lut_tiles], u8});
    }
    return cbs;
}

std::array<uint32_t, 4> ExecuteConvViewOperation::piece_of(const uint32_t* sp, uint32_t k) {
    const uint32_t R = sp[grid_rows], C = sp[grid_cols], Mt = sp[tile_rows], Nt = sp[tile_cols];
    if (k >= R * C) {
        return {0, 0, 0, 0};
    }
    const uint32_t r = k / C, c = k % C, mt = (Mt + R - 1) / R, nc = (Nt + C - 1) / C;
    const uint32_t m0 = r * mt, n0 = c * nc;
    if (m0 >= Mt || n0 >= Nt) {
        return {0, 0, 0, 0};
    }
    return {m0, std::min(mt, Mt - m0), n0, std::min(nc, Nt - n0)};
}

ttsl::hash::hash_t ExecuteConvViewOperation::compute_program_hash(const operation_attributes_t& a, const tensor_args_t&) {
    // the plan, which fixes every tensor's size; not the exponent of the input
    return operation::hash_operation<ExecuteConvViewOperation>(a.size, a.split, a.compute_args, a.writer_args, a.reader_args);
}

void ExecuteConvViewOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    TT_FATAL(a.size.size() == sizes, "execute_conv_view: {} sizes", a.size.size());
    const uint32_t L = a.size[layers], N = a.size[cores], GC = a.size[mail_cols];
    TT_FATAL(L >= 1 && N >= 1 && GC >= 1 && N % GC == 0 && GC <= vw::max_mail_group && N / GC <= vw::max_mail_group, "execute_conv_view: {} layers on {} cores", L, N);
    TT_FATAL(t.weights.size() == L && t.biases.size() == L, "execute_conv_view: {} weights and {} biases for {} layers", t.weights.size(), t.biases.size(), L);
    TT_FATAL(
        a.split.size() == L * split_words && a.writer_args.size() == L * vw::writer_layer_args && a.reader_args.size() == L * vw::reader_layer_args &&
            a.compute_args.size() == L * vw::compute_layer_args,
        "execute_conv_view: the arguments of the layers");
    TT_FATAL(vw::compute_fixed_args + a.compute_args.size() <= n::max_kernel_args && vw::writer_fixed_args + a.writer_args.size() + 2 * N <= n::max_kernel_args, "execute_conv_view: too many layers");
    const auto grid = t.x.device()->compute_with_storage_grid_size();
    TT_FATAL(N <= grid.x * grid.y, "execute_conv_view: {} cores", N);
    TT_FATAL(!a.output_memory_config.is_sharded(), "execute_conv_view: sharded output is not supported");
}

ExecuteConvViewOperation::spec_return_value_t ExecuteConvViewOperation::compute_output_specs(const operation_attributes_t& a, const tensor_args_t&) {
    const PageConfig tile_page(ttnn::Layout::TILE);
    auto spec = [&](uint32_t tiles, DataType type) {
        return TensorSpec(ttnn::Shape({constants::TILE_HEIGHT * tiles, constants::TILE_WIDTH}), TensorLayout(type, tile_page, a.output_memory_config));
    };
    return {spec(1 + a.size[layers], DataType::FLOAT32), spec(a.size[acc_tiles], DataType::UINT32)};
}

ExecuteConvViewOperation::tensor_return_value_t ExecuteConvViewOperation::create_output_tensors(const operation_attributes_t& a, const tensor_args_t& t) {
    tensor_return_value_t outputs;
    for (const auto& spec : compute_output_specs(a, t)) {
        outputs.push_back(ttnn::create_device_tensor(spec, t.x.device()));
    }
    return outputs;
}

ExecuteConvViewOperation::Program::cached_program_t ExecuteConvViewOperation::Program::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& outputs) {
    auto* device = t.x.device();
    const auto& s = a.size;
    const uint32_t L = s[layers], N = s[cores];
    const auto grid = device->compute_with_storage_grid_size();

    std::vector<CoreCoord> cores_of;
    std::set<CoreRange> ranges;
    for (uint32_t k = 0; k < N; k++) {
        cores_of.push_back(CoreCoord{k % grid.x, k / grid.x});
        ranges.insert(CoreRange(cores_of.back()));
    }
    const CoreRangeSet all(ranges);

    tt::tt_metal::Program program{};
    std::vector<zkml::common::CbSpec> specs;
    for (const auto& cb : circular_buffers(s)) {
        specs.push_back({cb[0], cb[1], cb[2]});
    }
    zkml::common::check_if_cbs_can_fit_in_l1(device, specs, "execute_conv_view: the network does not fit the memory of a core.");
    for (const auto& cb : specs) {
        CreateCircularBuffer(
            program, all, CircularBufferConfig(cb.num_pages * cb.page_bytes, {{cb.index, format_of(cb.index)}}).set_page_size(cb.index, cb.page_bytes));
    }

    std::vector<uint32_t> reader_ct = {L, s[cap_x], s[cap_qw], s[cap_nc], s[cap_sx], s[lut_tiles]};
    TensorAccessorArgs(*t.store.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.masks.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.weights.front().buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.biases.front().buffer()).append_to(reader_ct);
    TensorAccessorArgs(*outputs[1].buffer()).append_to(reader_ct);
    TensorAccessorArgs(*t.lut.buffer()).append_to(reader_ct);
    auto reader_config = ReaderDataMovementConfig(reader_ct);
    reader_config.compiler_include_paths = {kernel_include_dir()};
    const KernelHandle reader_id = CreateKernel(program, kernel_path(__FILE__, "kernels/dataflow/view_reader.cpp"), all, reader_config);

    std::vector<uint32_t> writer_ct = {L, N};
    TensorAccessorArgs(*outputs[0].buffer()).append_to(writer_ct);
    TensorAccessorArgs(*outputs[1].buffer()).append_to(writer_ct);
    TensorAccessorArgs(*t.store.buffer()).append_to(writer_ct);
    auto writer_config = WriterDataMovementConfig(writer_ct);
    writer_config.compiler_include_paths = {kernel_include_dir()};
    const KernelHandle writer_id = CreateKernel(program, kernel_path(__FILE__, "kernels/dataflow/view_writer.cpp"), all, writer_config);

    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (const uint32_t cb : {vw::c_acc, vw::c_accr, vw::c_gscale, vw::c_mask, n::c_bias}) {
        unpack_to_dest_mode[cb] = UnpackToDestMode::UnpackToDestFp32;
    }
    const KernelHandle compute_id = CreateKernel(
        program,
        kernel_path(__FILE__, "kernels/compute/execute_conv_view.cpp"),
        all,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .fp32_dest_acc_en = true,
            .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
            .math_approx_mode = false,
            .compile_args = {s[cap_x], s[cap_qw], s[cap_nc], s[lut_tiles]},
            .compiler_include_paths = {kernel_include_dir()},
        });

    const uint32_t nonce = next_mail_nonce();
    for (uint32_t k = 0; k < N; k++) {
        const CoreCoord core = cores_of[k];
        std::vector<uint32_t> ca = {L, static_cast<uint32_t>(a.input_exponent)};
        ca.insert(ca.end(), a.compute_args.begin(), a.compute_args.end());
        std::vector<uint32_t> ra = {t.x.buffer()->address(), t.store.buffer()->address(), t.masks.buffer()->address(), outputs[1].buffer()->address(), t.lut.buffer()->address()};
        ra.insert(ra.end(), a.reader_args.begin(), a.reader_args.end());
        std::vector<uint32_t> wa = {outputs[0].buffer()->address(), outputs[1].buffer()->address(), t.store.buffer()->address(), k, nonce, s[mail_cols]};
        wa.insert(wa.end(), a.writer_args.begin(), a.writer_args.end());
        for (uint32_t l = 0; l < L; l++) {
            const uint32_t* sp = a.split.data() + l * split_words;
            const auto [m0, mt, n0, nc] = piece_of(sp, k);
            const uint32_t last = mt != 0 && m0 + mt == sp[tile_rows] ? sp[last_rows] : 32;
            const uint32_t c_at = vw::compute_fixed_args + vw::compute_layer_args * l;
            ca[c_at + 6] = vw::rows_word(mt, sp[band], last);
            ca[c_at + 7] = vw::cols_word(nc, n0, sp[first_offset]);
            const uint32_t r_at = vw::reader_fixed_args + vw::reader_layer_args * l;
            ra[r_at] = t.weights[l].buffer()->address();
            ra[r_at + 1] = t.biases[l].buffer()->address();
            ra[r_at + 3] = n0 | (nc << 16);
            ra[r_at + 4] = m0 | (mt << 16);
            ra[r_at + 7] = a.reader_args[vw::reader_layer_args * l + 7] == 0 ? t.x.buffer()->address() : t.store.buffer()->address();  // (0: the layer reads x)
            const uint32_t w_at = vw::writer_fixed_args + vw::writer_layer_args * l;
            wa[w_at + 2] = m0 | (mt << 16);
            wa[w_at + 3] = n0 | (nc << 16);
            // the lines of the pooled map: an equal share for every core
            const uint64_t lines = sp[pooled_lines];
            const uint32_t line0 = static_cast<uint32_t>(lines * k / N), line1 = static_cast<uint32_t>(lines * (k + 1) / N);
            wa[w_at + 15] = line0 | ((line1 - line0) << 16);
        }
        SetRuntimeArgs(program, compute_id, core, ca);
        SetRuntimeArgs(program, reader_id, core, ra);
        for (uint32_t p = 0; p < N; p++) {
            const auto v = device->worker_core_from_logical_core(cores_of[p]);
            wa.insert(wa.end(), {static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y)});
        }
        SetRuntimeArgs(program, writer_id, core, wa);
    }
    std::vector<bool> reads_x;
    for (uint32_t l = 0; l < L; l++) {
        reads_x.push_back(a.reader_args[vw::reader_layer_args * l + 7] == 0);
    }
    return {std::move(program), {reader_id, writer_id, compute_id, L, std::move(cores_of), std::move(reads_x)}};
}

void ExecuteConvViewOperation::Program::override_runtime_arguments(
    cached_program_t& cached, const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& outputs) {
    auto& program = cached.program;
    const auto& shared = cached.shared_variables;
    const uint32_t nonce = next_mail_nonce();
    for (const auto& core : shared.cores) {
        auto& ra = GetRuntimeArgs(program, shared.reader_id, core);
        ra[0] = t.x.buffer()->address();
        ra[1] = t.store.buffer()->address();
        ra[2] = t.masks.buffer()->address();
        ra[3] = outputs[1].buffer()->address();
        ra[4] = t.lut.buffer()->address();
        for (uint32_t l = 0; l < shared.layers; l++) {
            const uint32_t at = vw::reader_fixed_args + vw::reader_layer_args * l;
            ra[at] = t.weights[l].buffer()->address();
            ra[at + 1] = t.biases[l].buffer()->address();
            ra[at + 7] = shared.reads_x[l] ? t.x.buffer()->address() : t.store.buffer()->address();
        }
        auto& wa = GetRuntimeArgs(program, shared.writer_id, core);
        wa[0] = outputs[0].buffer()->address();
        wa[1] = outputs[1].buffer()->address();
        wa[2] = t.store.buffer()->address();
        wa[writer_nonce_arg] = nonce;
        GetRuntimeArgs(program, shared.compute_id, core)[1] = static_cast<uint32_t>(a.input_exponent);
    }
}

}  // namespace zkml::operations::conv_view_execution
