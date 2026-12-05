// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// Where the cores of a grid are on the chip: does it matter, and can the grids that execute_network refuses be placed another way?
//
// The operation puts a grid row into whole columns of cores of the chip (`rect`), so a grid needs R * ceil(C / 10) <= 11 columns on a
// Blackhole p100a: 16 x 4 (64 cores) or 6 x 16 (96 cores) are refused although the chip has 110 cores. The kernels do not depend on the
// placement (a core gets the NoC coordinates of its peers as run-time arguments), so this benchmark builds the MultiCore program itself,
// with the kernels of the operation as they are, and puts the cores where it is told:
//
//   rect      as the operation: grid row r in the chip columns [r * w, (r + 1) * w), w = ceil(C / 10)
//   linear    core (r, c) is number r * C + c, counted down the chip columns: any grid with R * C <= 110
//   lineart   core (r, c) is number c * R + r: the cores of a grid COLUMN next to each other
//   opt3      rect where it fits, linear otherwise ("option 3" of the discussion)
//
// Usage:  zkml_nn_placement_bench <M> <widths> <L> <relu|none> <RxC> <rect|linear|lineart|opt3> <reps>
// Output: one line `place ...` with the median and the minimum of the wall time of a run (enqueue until the device has finished) and the
// comparison with execute_network itself (on the grid it chooses): output bytes, accumulators, scalers.
//
// Nothing of this is in the operation. ReLU / no activation only (no lookup tables).

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

#include "common/activation_tables.hpp"
#include "common/kernel_path.hpp"
#include "device/operations/network_execution/device/execute_network_device_operation.hpp"
#include "device/operations/network_execution/device/multi_core_layout.hpp"
#include "device/operations/network_execution/device/multi_core_plan.hpp"
#include "device/operations/network_execution/device/network_plan.hpp"
#include "device/operations/network_execution/execute_network.hpp"

using namespace tt;
using namespace tt::tt_metal;
using Clock = std::chrono::steady_clock;
using zkml::operations::network_execution::MultiCorePlan;
using zkml::operations::network_execution::NetworkPlan;
using zkml::prim::Activation;
namespace mc = zkml::network::mc;

namespace {

std::vector<float> uniform(size_t n, uint64_t seed, float lo, float hi) {
    std::vector<float> v(n);
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
    for (auto& e : v) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        e = lo + static_cast<float>((s >> 40)) * (1.0f / 16777216.0f) * (hi - lo);
    }
    return v;
}

// The buffers of one core of an R x C grid: MultiCorePlan::make without the test "does the rectangle fit on the chip" (compared with it
// below whenever it accepts the grid).
std::optional<MultiCorePlan> plan_buffers(const NetworkPlan& p, uint32_t R, uint32_t C, IDevice* device, std::string& why) {
    if (R == 0 || C == 0 || R > mc::max_group || C > mc::max_group || p.Mt % R != 0) {
        why = "R or C out of range, or R does not divide the tile rows of the batch";
        return std::nullopt;
    }
    for (uint32_t l = 0; l < p.layers; l++) {
        if (p.Nt[l] % C != 0 || p.Kt[l] > zkml::network::max_float_requant_kt) {
            why = "C does not divide the tile columns of a layer, or K > 1024";
            return std::nullopt;
        }
    }
    MultiCorePlan g;
    g.R = R;
    g.C = C;
    g.mt = p.Mt / R;
    for (uint32_t l = 0; l < p.layers; l++) {
        g.cap_w = std::max(g.cap_w, p.Kt[l] * p.Nt[l] / C);
        g.cap_acc = std::max(g.cap_acc, g.mt * p.Nt[l] / C);
        g.cap_act = std::max(g.cap_act, g.mt * p.Kt[l]);
    }
    const uint32_t in_bytes = tt::tile_size(p.fp32_in ? DataFormat::Float32 : DataFormat::Float16_b);
    const uint32_t u8 = tt::tile_size(DataFormat::UInt8), i32 = tt::tile_size(DataFormat::Int32), f32 = tt::tile_size(DataFormat::Float32);
    auto buffers = [&](uint32_t w_pages) {
        return std::vector<zkml::common::CbSpec>{
            {mc::c_x, g.mt * p.Kt[0], in_bytes},
            {mc::c_w, w_pages, in_bytes},
            {mc::c_qw, g.cap_w, u8},
            {mc::c_acc, g.cap_acc, i32},
            {mc::c_act_a, g.cap_act, u8},
            {mc::c_act_b, g.cap_act, u8},
            {mc::c_gscale, 1, f32},
            {mc::c_done, 2, u8},
            {mc::c_out, mc::out_ring_pages, u8},
            {mc::c_scale_x, zkml::network::scaler_pages, f32},
            {mc::c_scale_w, zkml::network::scaler_pages, f32},
            {mc::c_scale_out, zkml::network::scaler_pages, f32},
            {mc::c_mail, 1, mc::mail_bytes(p.layers)},
        };
    };
    g.w_pages = 2 * g.cap_w;
    g.cbs = buffers(g.w_pages);
    if (!zkml::operations::network_execution::cbs_fit_in_l1(device, g.cbs)) {
        g.w_pages = g.cap_w;
        g.cbs = buffers(g.w_pages);
        if (!zkml::operations::network_execution::cbs_fit_in_l1(device, g.cbs)) {
            why = "the buffers of one core do not fit in L1";
            return std::nullopt;
        }
    }
    return g;
}

// The logical core of grid position (r, c), or nothing if the placement cannot hold the grid.
std::optional<CoreCoord> place(const std::string& how, uint32_t r, uint32_t c, uint32_t R, uint32_t C, const CoreCoord& chip) {
    if (how == "rect") {
        const uint32_t w = (C + chip.y - 1) / chip.y, per_col = (C + w - 1) / w;
        if (R * w > chip.x) {
            return std::nullopt;
        }
        return CoreCoord{r * w + c / per_col, c % per_col};
    }
    if (R * C > chip.x * chip.y) {
        return std::nullopt;
    }
    const uint32_t i = how == "lineart" ? c * R + r : r * C + c;
    return CoreCoord{i / chip.y, i % chip.y};
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 8) {
        std::fprintf(stderr, "usage: %s <M> <widths> <L> <relu|none> <RxC> <rect|linear|lineart|opt3> <reps>\n", argv[0]);
        return 2;
    }
    const uint32_t M = std::atoi(argv[1]);
    const std::string widths = argv[2];
    const uint32_t L = std::atoi(argv[3]);
    const std::string act = argv[4], grid_arg = argv[5];
    std::string how = argv[6];
    const int reps = std::atoi(argv[7]);
    uint32_t R = 0, C = 0;
    if (std::sscanf(grid_arg.c_str(), "%ux%u", &R, &C) != 2 || (act != "relu" && act != "none")) {
        std::fprintf(stderr, "bad grid or activation\n");
        return 2;
    }
    std::vector<uint32_t> cycle, dims;
    for (size_t at = 0; at < widths.size();) {
        const size_t comma = std::min(widths.find(',', at), widths.size());
        cycle.push_back(std::stoul(widths.substr(at, comma - at)));
        at = comma + 1;
    }
    for (uint32_t l = 0; l <= L; l++) {
        dims.push_back(cycle[l % cycle.size()]);
    }
    const std::vector<Activation> acts(L, act == "relu" ? Activation::ReLU : Activation::None);

    SetRootDir(ZKML_TT_METAL_HOME);
    auto dev = ttnn::open_mesh_device(0, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE);
    auto spec = [&](uint32_t h, uint32_t w, DataType type) {
        return TensorSpec(ttnn::Shape({h, w}), TensorLayout(type, PageConfig(ttnn::Layout::TILE), ttnn::MemoryConfig{}));
    };
    const ttnn::Tensor x = ttnn::Tensor::from_vector(uniform(static_cast<size_t>(M) * dims[0], 7, -2.f, 2.f), spec(M, dims[0], DataType::BFLOAT16), dev.get());
    std::vector<ttnn::Tensor> weights;
    uint32_t total_n = 0;
    for (uint32_t l = 0; l < L; l++) {
        weights.push_back(ttnn::Tensor::from_vector(
            uniform(static_cast<size_t>(dims[l]) * dims[l + 1], 100 + l, -2.f, 2.f), spec(dims[l], dims[l + 1], DataType::BFLOAT16), dev.get()));
        total_n += dims[l + 1];
    }
    char tag[200];
    std::snprintf(tag, sizeof tag, "grid=%ux%u cores=%u M=%u widths=%s L=%u act=%s", R, C, R * C, M, widths.c_str(), L, act.c_str());

    auto* device = x.device();
    const NetworkPlan plan = NetworkPlan::make(x, weights, acts, std::nullopt, false);
    std::string why;
    const auto made = plan_buffers(plan, R, C, device, why);
    const CoreCoord chip = device->compute_with_storage_grid_size();
    if (how == "opt3") {
        how = place("rect", 0, 0, R, C, chip).has_value() ? "rect" : "linear";
    }
    if (!made.has_value() || !place(how, 0, 0, R, C, chip).has_value()) {
        std::printf("place %s placement=%s: n/a (%s)\n", tag, how.c_str(), made.has_value() ? "does not fit on the chip" : why.c_str());
        dev->close();
        return 0;
    }
    const MultiCorePlan& grid = *made;
    if (const auto op = MultiCorePlan::make(plan, R, C, device); op.has_value()) {  // the same buffers as the operation
        bool same = op->cbs.size() == grid.cbs.size() && op->w_pages == grid.w_pages;
        for (size_t i = 0; same && i < grid.cbs.size(); i++) {
            same = op->cbs[i].index == grid.cbs[i].index && op->cbs[i].bytes() == grid.cbs[i].bytes();
        }
        if (!same) {
            std::printf("place %s: the buffers of the benchmark are not those of the operation\n", tag);
            dev->close();
            return 1;
        }
    }
    const uint32_t mt = grid.mt;
    auto core_of = [&](uint32_t r, uint32_t c) { return *place(how, r, c, R, C, chip); };

    const ttnn::Tensor out = ttnn::create_device_tensor(spec(M, dims[L], DataType::UINT8), dev.get());
    const ttnn::Tensor scalers = ttnn::create_device_tensor(
        spec(constants::TILE_HEIGHT * (1 + 2 * L), constants::TILE_WIDTH, DataType::FLOAT32), dev.get());
    const ttnn::Tensor acc = ttnn::create_device_tensor(spec(M, total_n, DataType::UINT32), dev.get());

    // ---- the program: execute_network_multi_core_program.cpp, with `core_of` for the placement ----
    Program program{};
    std::set<CoreRange> ranges;
    for (uint32_t r = 0; r < R; r++) {
        for (uint32_t c = 0; c < C; c++) {
            ranges.insert(CoreRange(core_of(r, c)));
        }
    }
    const CoreRangeSet all(ranges);
    auto format_of = [&](uint32_t index) {
        switch (index) {
            case mc::c_x:
            case mc::c_w: return DataFormat::Float16_b;
            case mc::c_acc: return DataFormat::Int32;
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
            program, all, CircularBufferConfig(cb.num_pages * cb.page_bytes, {{cb.index, format_of(cb.index)}}).set_page_size(cb.index, cb.page_bytes));
    }
    const std::string include_dir = zkml::common::kernel_include_dir();
    const char* kdir = "../../src/device/operations/network_execution/device/kernels/";
    auto kernel = [&](const char* name) { return zkml::common::kernel_path(__FILE__, (std::string(kdir) + name).c_str()); };

    std::vector<uint32_t> reader_ct = {16, L, grid.cap_w, C, mt, 0};
    TensorAccessorArgs(*x.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*weights.front().buffer()).append_to(reader_ct);
    TensorAccessorArgs(*x.buffer()).append_to(reader_ct);
    auto reader_config = ReaderDataMovementConfig(reader_ct);
    reader_config.compiler_include_paths = {include_dir};
    const KernelHandle reader_id = CreateKernel(program, kernel("dataflow/multi_core_reader.cpp"), all, reader_config);

    std::vector<uint32_t> writer_ct = {L, grid.cap_acc, grid.cap_act, R, C, mt, 0};
    TensorAccessorArgs(*out.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*scalers.buffer()).append_to(writer_ct);
    TensorAccessorArgs(*acc.buffer()).append_to(writer_ct);
    auto writer_config = WriterDataMovementConfig(writer_ct);
    writer_config.compiler_include_paths = {include_dir};
    const KernelHandle writer_id = CreateKernel(program, kernel("dataflow/multi_core_writer.cpp"), all, writer_config);

    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest_mode[mc::c_acc] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest_mode[mc::c_gscale] = UnpackToDestMode::UnpackToDestFp32;
    const KernelHandle compute_id = CreateKernel(
        program,
        kernel("compute/execute_network_multi_core.cpp"),
        all,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .fp32_dest_acc_en = true,
            .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
            .math_approx_mode = false,
            .compile_args =
                {mt, 0u, grid.cap_w, grid.cap_acc, grid.cap_act, R, C, 0u, static_cast<uint32_t>(zkml::activation_tables::E_MIN),
                 static_cast<uint32_t>(zkml::activation_tables::SOFTMAX_E_MIN), 0u},
            .compiler_include_paths = {include_dir},
        });

    std::vector<uint32_t> compute_args = {L};
    for (uint32_t l = 0; l < L; l++) {
        compute_args.insert(
            compute_args.end(),
            {plan.Kt[l], plan.Nt[l], plan.relu[l], plan.lut.base[l], plan.lut.count[l], plan.lut.fixed[l], plan.lut.softmax[l]});
    }
    auto noc_of = [&](uint32_t r, uint32_t c) { return device->worker_core_from_logical_core(core_of(r, c)); };
    uint64_t hops_row = 0, hops_col = 0;  // sum of the |dx| + |dy| between the cores of a grid row / of a grid column
    for (uint32_t r = 0; r < R; r++) {
        for (uint32_t c = 0; c < C; c++) {
            const CoreCoord core = core_of(r, c);
            std::vector<uint32_t> ca = compute_args;
            ca.insert(ca.end(), {0x2A5A5u, c});
            SetRuntimeArgs(program, compute_id, core, ca);
            std::vector<uint32_t> ra = {x.buffer()->address(), r * mt, c, 0u};
            for (uint32_t l = 0; l < L; l++) {
                ra.insert(ra.end(), {weights[l].buffer()->address(), plan.Kt[l], plan.Nt[l]});
            }
            SetRuntimeArgs(program, reader_id, core, ra);
            std::vector<uint32_t> wa = {out.buffer()->address(), scalers.buffer()->address(), acc.buffer()->address(), r, c, plan.total_nt, 0x2A5A5u};
            for (uint32_t l = 0; l < L; l++) {
                wa.push_back(plan.Nt[l]);
            }
            const auto me = noc_of(r, c);
            auto dist = [&](const CoreCoord& v) {
                return static_cast<uint64_t>(std::abs(static_cast<int>(v.x) - static_cast<int>(me.x)) + std::abs(static_cast<int>(v.y) - static_cast<int>(me.y)));
            };
            for (uint32_t p = 0; p < R; p++) {
                const auto v = noc_of(p, c);
                hops_col += dist(v);
                wa.insert(wa.end(), {static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y)});
            }
            for (uint32_t p = 0; p < C; p++) {
                const auto v = noc_of(r, p);
                hops_row += dist(v);
                wa.insert(wa.end(), {static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y)});
            }
            SetRuntimeArgs(program, writer_id, core, wa);
        }
    }

    auto& cq = dev->mesh_command_queue();
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(dev->shape()), std::move(program));
    auto run = [&] {
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);
    };
    run();  // compile
    run();
    std::vector<double> t;
    double total = 0;
    for (int i = 0; i < reps && (i < 3 || total < 20e6); i++) {
        const auto t0 = Clock::now();
        run();
        t.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        total += t.back();
    }
    std::sort(t.begin(), t.end());

    // ---- the same network by the operation, on the grid it chooses: bit for bit ----
    std::string check;
    size_t bad = 0;
    try {
        const auto ref = zkml::prim::execute_network(x, weights, acts);
        const auto used = zkml::prim::network_grid(x, weights, acts);
        const auto o1 = out.to_vector<uint8_t>(), o2 = ref.out.to_vector<uint8_t>();
        const auto a1 = acc.to_vector<uint32_t>(), a2 = ref.acc.to_vector<uint32_t>();
        const auto s1 = scalers.to_vector<float>(), s2 = ref.scalers.to_vector<float>();
        size_t bo = 0, ba = 0, bs = 0, nonzero = 0;
        for (size_t i = 0; i < o1.size(); i++) {
            bo += o1[i] != o2[i];
            nonzero += (o1[i] & 0x7f) != 0;
        }
        for (size_t i = 0; i < a1.size(); i++) {
            ba += a1[i] != a2[i];
        }
        for (size_t tile = 0; tile < 1 + 2 * static_cast<size_t>(L); tile++) {
            bs += s1[tile * 1024] != s2[tile * 1024];
        }
        bad = bo + ba + bs;
        char buf[200];
        std::snprintf(
            buf, sizeof buf, "check vs operation on %ux%u: %zu differences (%zu output, %zu acc, %zu scalers), %.0f%% of the output not zero",
            used.rows, used.cols, bad, bo, ba, bs, 100.0 * nonzero / o1.size());
        check = buf;
    } catch (const std::exception& e) {
        check = "check: n/a (the operation could not run the reference)";
    }
    std::printf(
        "place %s placement=%s: net_us=%.1f layer_us=%.2f min_us=%.1f reps=%zu row_hops=%.1f col_hops=%.1f; %s\n", tag, how.c_str(),
        t[t.size() / 2], t[t.size() / 2] / L, t.front(), t.size(), C > 1 ? static_cast<double>(hops_row) / (R * C * (C - 1)) : 0.0,
        R > 1 ? static_cast<double>(hops_col) / (R * C * (R - 1)) : 0.0, check.c_str());
    dev->close();
    return bad ? 1 : 0;
}
