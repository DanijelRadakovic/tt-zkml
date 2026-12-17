// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// How execute_network spreads a network over the Tensix cores: the plan of a grid of R x C cores (what one core holds, where the cores
// are), whether a grid is possible, an estimate of its run time, and the choice between one core and a grid.
//
// The grid row is a slice of the batch (tile rows of x), the grid column a slice of the output columns of every layer (tile columns of
// the weights): see docs/multicore.pdf.

#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/host_api.hpp>

#include "common/l1_check.hpp"
#include "device/operations/network_execution/device/multi_core_layout.hpp"
#include "device/operations/network_execution/device/network_plan.hpp"

namespace zkml::operations::network_execution {

/// True if the circular buffers fit in the L1 of a core: the arithmetic of `check_if_cbs_can_fit_in_l1`, without throwing.
inline bool cbs_fit_in_l1(tt::tt_metal::IDevice* device, const std::vector<zkml::common::CbSpec>& cbs) {
    const auto& allocator = device->allocator();
    const uint64_t alignment = allocator->get_alignment(tt::tt_metal::BufferType::DRAM);
    const uint64_t base = allocator->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    const uint64_t limit = std::min<uint64_t>(
        device->lowest_occupied_compute_l1_address().value_or(device->l1_size_per_core()),
        base + allocator->get_bank_size(tt::tt_metal::BufferType::L1));
    uint64_t end = base;
    for (const auto& cb : cbs) {
        end = (end + alignment - 1) / alignment * alignment + cb.bytes();
    }
    return end <= limit;
}

/// The plan of a network on a grid of R x C cores.
struct MultiCorePlan {
    uint32_t R = 1, C = 1;
    uint32_t mt = 0;           // tile rows of the batch on one core
    uint32_t cap_w = 0;        // tiles of one layer of weights on one core (the largest layer)
    uint32_t w_pages = 0;      // pages of the weight buffer: two layers when L1 allows, so that the reader is a layer ahead
    uint32_t cap_acc = 0;      // tiles of the accumulator buffer
    uint32_t cap_act = 0;      // tiles of each activation buffer: the core's rows, all columns
    uint32_t cols_per_row = 1; // columns of cores one grid row takes on the chip
    uint32_t per_col = 1;      // cores of a grid row in one column of cores
    bool has_softmax = false;  // a layer is a softmax: `c_smx_out` and `c_smx` exist, and every layer goes through the writer
    bool smx_counts = false;   // `c_smx` has room for the counts of the rows (multi_core_layout.hpp): wide slices use the table of results
    uint32_t cap_skip[2] = {0, 0};  // tiles of the two buffers of saved activations on one core (skip connections; 0: none)
    uint32_t cap_bias = 0;          // tiles of the bias buffer on one core
    std::vector<zkml::common::CbSpec> cbs;  // in the order the program creates them

    tt::tt_metal::CoreCoord core(uint32_t r, uint32_t c) const { return {r * cols_per_row + c / per_col, c % per_col}; }

    /// The plan, or nothing with the reason in `why` (if given) when the network cannot run on this grid.
    static std::optional<MultiCorePlan> make(
        const NetworkPlan& p, uint32_t R, uint32_t C, tt::tt_metal::IDevice* device, std::string* why = nullptr) {
        namespace mc = zkml::network::mc;
        auto no = [&](std::string reason) -> std::optional<MultiCorePlan> {
            if (why != nullptr) {
                *why = std::move(reason);
            }
            return std::nullopt;
        };
        if (R == 0 || C == 0 || R > mc::max_group || C > mc::max_group) {
            return no(fmt::format("a grid has 1 to {} rows and columns", mc::max_group));
        }
        if (p.Mt % R != 0) {
            return no(fmt::format("the {} tile rows of the batch do not divide over {} grid rows", p.Mt, R));
        }
        for (uint32_t l = 0; l < p.layers; l++) {
            if (p.Nt[l] % C != 0) {
                return no(fmt::format("the {} tile columns of layer {} do not divide over {} grid columns", p.Nt[l], l, C));
            }
            // (7 bits without a bias or a skip connection: only the float requantizer, exact up to K = 1024. With one, and with 10
            // bits, the kernels have the integer requantizer for every layer, whose limit is the plan's)
            if (!p.wide() && !p.has_extras() && p.Kt[l] > zkml::network::max_float_requant_kt) {
                return no(fmt::format("layer {} has K = {}; several cores support at most 1024 in a network without a bias or a skip connection", l, p.Kt[l] * 32));
            }
        }
        MultiCorePlan g;
        g.R = R;
        g.C = C;
        g.mt = p.Mt / R;
        const auto grid = device->compute_with_storage_grid_size();
        g.cols_per_row = (C + grid.y - 1) / grid.y;
        g.per_col = (C + g.cols_per_row - 1) / g.cols_per_row;
        if (R * g.cols_per_row > grid.x) {
            return no(fmt::format("{} x {} cores do not fit on the {} x {} worker cores", R, C, grid.x, grid.y));
        }
        for (uint32_t l = 0; l < p.layers; l++) {
            g.cap_w = std::max(g.cap_w, (p.Kt[l] + p.bias[l]) * p.Nt[l] / C);  // (with the tile row of the bias)
            g.cap_acc = std::max(g.cap_acc, g.mt * p.Nt[l] / C);
            g.cap_act = std::max(g.cap_act, g.mt * p.Kt[l]);
        }
        if (p.lut.softmax.back() != 0) {
            g.cap_act = std::max(g.cap_act, g.mt * p.Nt.back());  // the last softmax works in an activation buffer
        }
        const uint32_t in_bytes = tt::tile_size(p.fp32_in ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b);
        const uint32_t u8 = tt::tile_size(tt::DataFormat::UInt8), i32 = tt::tile_size(tt::DataFormat::Int32);
        const uint32_t f32 = tt::tile_size(tt::DataFormat::Float32);
        const uint32_t act = tt::tile_size(p.act_format());  // the activations: bytes, or 16-bit tiles (wide)
        // bias and skip connections: a core saves its own column slice of a layer's output, and all the columns of the input of the network
        g.cap_bias = p.cap_bias / C;
        for (uint32_t slot = 0; slot < 2; slot++) {
            g.cap_skip[slot] = g.mt * std::max(p.cap_skip_layers[slot] / C, p.save_x == slot + 1 ? p.Kt[0] : 0u);
        }
        const bool has_softmax = std::any_of(p.lut.softmax.begin(), p.lut.softmax.end(), [](uint32_t s) { return s != 0; });
        g.has_softmax = has_softmax;
        // the counts of the rows of a softmax: wanted when a softmax layer has slices of `smx_counts_tiles` tiles or more
        bool want_counts = false;
        for (uint32_t l = 0; l < p.layers; l++) {
            // (not with 10-bit activations: 2047 values instead of 256, the slices are always done with three passes)
            want_counts = want_counts || (!p.wide() && C > 1 && p.lut.softmax[l] != 0 && p.Nt[l] / C >= mc::smx_counts_tiles);
        }
        g.smx_counts = want_counts;
        auto buffers = [&](uint32_t w_pages) {
            std::vector<zkml::common::CbSpec> cbs = {
                {mc::c_x, g.mt * p.Kt[0], in_bytes},
                {mc::c_w, w_pages, in_bytes},
                {mc::c_qw, g.cap_w, u8},
                {mc::c_acc, g.cap_acc, i32},
                {mc::c_act_a, g.cap_act, act},
                {mc::c_act_b, g.cap_act, act},
            };
            if (p.lut.tables != 0) {
                cbs.push_back({mc::c_lut, p.lut.tiles(), u8});
            }
            for (uint32_t slot = 0; slot < 2; slot++) {
                if (g.cap_skip[slot] != 0) {
                    cbs.push_back({slot == 0 ? zkml::network::c_skip_a : zkml::network::c_skip_b, g.cap_skip[slot], act});
                }
            }
            if (g.cap_bias != 0) {
                cbs.push_back({zkml::network::c_bias, g.cap_bias, i32});
            }
            cbs.push_back({mc::c_gscale, 1, f32});  // one page: the pack RISC-V reads the tile at the start of the buffer
            cbs.push_back({mc::c_done, 2, u8});
            if (has_softmax) {
                cbs.push_back({mc::c_smx_out, 2, mc::smx_out_page(g.mt)});
            }
            cbs.push_back({mc::c_out, mc::out_ring_pages, act});
            cbs.push_back({mc::c_scale_x, zkml::network::scaler_pages, f32});
            cbs.push_back({mc::c_scale_w, zkml::network::scaler_pages, f32});
            cbs.push_back({mc::c_scale_out, zkml::network::scaler_pages, f32});
            cbs.push_back({mc::c_mail, 1, mc::mail_bytes(p.layers)});
            if (has_softmax) {
                cbs.push_back({mc::c_smx, 1, mc::smx_bytes(g.mt, C, g.smx_counts)});
            }
            return cbs;
        };
        g.w_pages = 2 * g.cap_w;
        g.cbs = buffers(g.w_pages);
        if (!cbs_fit_in_l1(device, g.cbs)) {
            g.w_pages = g.cap_w;
            g.cbs = buffers(g.w_pages);
            if (!cbs_fit_in_l1(device, g.cbs) && g.smx_counts) {
                g.smx_counts = false;  // without the counts: the softmax of a wide slice is then three passes, slower but the same result
                g.cbs = buffers(g.w_pages);
            }
            if (!cbs_fit_in_l1(device, g.cbs)) {
                return no(fmt::format("the buffers of one of {} x {} cores do not fit in L1", R, C));
            }
        }
        return g;
    }
};

/// Estimated run time of the network on R x C cores, in microseconds. The coefficients are fitted to the measurements of
/// benchmarks/nn_network_multicore (Blackhole, bf16; results/op_fit.txt and op_fit2.txt): what the stages cost per tile on one core, what
/// the agreements and the exchange add per layer, and what the host pays per core to start the program. It only has to rank the grids;
/// against the measurements it is within about 20 %.
inline double estimate_us(const NetworkPlan& p, uint32_t R, uint32_t C) {
    constexpr double quant_tile = 0.175;    // quantize one tile of x or of the weights (two passes)
    constexpr double matmul_tile = 0.0501;  // one tile multiply
    constexpr double requant_tile = 0.346;  // absmax sweep, requantize and pack one accumulator tile, write it to DRAM
    constexpr double table_tile = 8.0;      // a table activation on the pack RISC-V
    // The softmax on the pack RISC-V, per band (32 rows of the batch, all Nt tile columns). Below 128 features three passes over the bytes; from
    // 128 on two passes and, per row, the scans of the 256 counts of byte values (act_lut.hpp), which is the fixed part. Fitted on one core,
    // M = 128, 2026-12-04: 170 / 330 / 476 us for 32 / 64 / 96 features, 687 / 889 / 1262 us for 128 / 256 / 512.
    constexpr double softmax_narrow_tile = 41.5;
    constexpr double softmax_wide_tile = 11.7;
    constexpr double softmax_wide_band = 128.5;
    const double mt = static_cast<double>(p.Mt) / R;
    double us = quant_tile * mt * p.Kt[0];
    for (uint32_t l = 0; l < p.layers; l++) {
        const double nt = static_cast<double>(p.Nt[l]) / C;
        us += quant_tile * p.Kt[l] * nt + matmul_tile * mt * p.Kt[l] * nt + requant_tile * mt * nt;
        // (A softmax network without a column split still sends every layer through the ring and the writer; that detour is not in the
        // estimate: measured on 4 x 1, 128 x 512, it is within the noise of the softmax itself.)
        if (p.lut.softmax[l] != 0 && C > 1) {
            // Every core the softmax of its slice, and two rounds among the cores of the grid row: three passes per row, or, for a slice
            // of `smx_counts_tiles` tiles and more, the table of results per row from counts kept in L1 (assumed to fit). The second
            // fitted on 2026-12-05, per band: 290 us for 8 tiles (4 x 2 at 512 features, 4 x 4 at 1024), 402 us for 16 (4 x 2 at 1024).
            us += (p.wide() || nt < zkml::network::mc::smx_counts_tiles ? softmax_narrow_tile * mt * nt : mt * (14.0 * nt + 178.0)) + 3.0;
        } else if (p.lut.softmax[l] != 0) {
            // (10-bit activations: always the three passes)
            us += mt * (p.wide() || p.Nt[l] < 4 ? softmax_narrow_tile * p.Nt[l] : softmax_wide_tile * p.Nt[l] + softmax_wide_band);
        } else if (p.lut.base[l] != zkml::network::no_lut) {
            us += table_tile * mt * nt;
        }
        if (C > 1) {
            // two agreements in the grid row, and the slices: every core receives mt * (Nt - nt) tiles over links the row shares
            us += 2.0 + 0.16 * C + 0.005 * C * mt * (p.Nt[l] - nt);
        }
        if (R > 1) {
            us += C > 1 ? 0.45 * R : 2.5 + 0.25 * R;  // the agreement along the grid column
        }
    }
    if (R * C > 1) {
        us += 10.0 + 0.8 * R * C;  // the host starts and collects more cores
    }
    return us;
}

/// The grid execute_network uses: the fastest by `estimate_us` among one core and the grids that are possible. One core if nothing else
/// fits (the SingleCore program then reports why it cannot run either).
inline std::pair<uint32_t, uint32_t> choose_grid(const NetworkPlan& p, tt::tt_metal::IDevice* device) {
    namespace mc = zkml::network::mc;
    struct Candidate {
        double us;
        uint32_t R, C;
    };
    std::vector<Candidate> candidates;
    uint32_t common = p.Nt[0];
    bool narrow = true;
    for (uint32_t l = 0; l < p.layers; l++) {
        common = std::gcd(common, p.Nt[l]);
        narrow = narrow && (p.wide() || p.has_extras() || p.Kt[l] <= zkml::network::max_float_requant_kt);
    }
    if (narrow) {
        for (uint32_t R = 1; R <= std::min(p.Mt, mc::max_group); R++) {
            if (p.Mt % R != 0) {
                continue;
            }
            for (uint32_t C = 1; C <= std::min(common, mc::max_group); C++) {
                if (common % C == 0 && R * C > 1) {
                    candidates.push_back({estimate_us(p, R, C), R, C});
                }
            }
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) { return a.us < b.us; });
    const double single = cbs_fit_in_l1(device, p.cbs) ? estimate_us(p, 1, 1) : 1e300;
    for (const auto& c : candidates) {
        if (c.us >= single) {
            break;
        }
        if (MultiCorePlan::make(p, c.R, c.C, device).has_value()) {
            return {c.R, c.C};
        }
    }
    return {1, 1};
}

}  // namespace zkml::operations::network_execution
