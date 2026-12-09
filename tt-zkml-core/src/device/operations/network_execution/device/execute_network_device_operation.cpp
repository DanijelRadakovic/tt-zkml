// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include "execute_network_device_operation.hpp"

#include <cstdio>
#include <cstdlib>

#include <tt-metalium/constants.hpp>

#include "multi_core_plan.hpp"
#include "network_plan.hpp"

using tt::tt_metal::DataType;

namespace zkml::operations::network_execution {

std::pair<uint32_t, uint32_t> ExecuteNetworkOperation::grid_of(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    if (attributes.grid_rows != 0 || attributes.grid_cols != 0) {
        return {attributes.grid_rows, attributes.grid_cols};
    }
    // (the lookup tables themselves are not needed to plan: `network_grid` asks without them)
    const NetworkPlan plan =
        NetworkPlan::make(tensor_args.x, tensor_args.weights, attributes.activations, tensor_args.lut, false, attributes.activation_bits, attributes.bias, attributes.skip_from);
    // For tests and benchmarks: ZKML_NETWORK_GRID=RxC is the grid of every call that does not name one, where that grid is possible.
    if (const char* env = std::getenv("ZKML_NETWORK_GRID")) {
        uint32_t rows = 0, cols = 0;
        const uint32_t most = zkml::network::mc::max_group;
        if (std::sscanf(env, "%ux%u", &rows, &cols) == 2 && rows >= 1 && rows <= most && cols >= 1 && cols <= most) {
            if ((rows == 1 && cols == 1) || MultiCorePlan::make(plan, rows, cols, tensor_args.x.device()).has_value()) {
                return {rows, cols};
            }
        }
    }
    return choose_grid(plan, tensor_args.x.device());
}

ExecuteNetworkOperation::program_factory_t ExecuteNetworkOperation::select_program_factory(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    const auto [rows, cols] = grid_of(attributes, tensor_args);
    if (rows == 1 && cols == 1) {
        return SingleCore{};
    }
    return MultiCore{};
}

void ExecuteNetworkOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    TT_FATAL(!attributes.output_memory_config.is_sharded(), "execute_network: sharded output is not supported");
    // Checks the tensors, the dimensions of the chain, the activations and the number of layers.
    const NetworkPlan plan =
        NetworkPlan::make(tensor_args.x, tensor_args.weights, attributes.activations, tensor_args.lut, true, attributes.activation_bits, attributes.bias, attributes.skip_from);
    // 0 x 0 lets the operation choose; anything else is 1 .. 16 rows and columns (checked each on its own: a product of two 32-bit
    // numbers can be anything)
    const uint32_t rows = attributes.grid_rows, cols = attributes.grid_cols, most = zkml::network::mc::max_group;
    TT_FATAL(
        (rows == 0 && cols == 0) || (rows >= 1 && rows <= most && cols >= 1 && cols <= most),
        "execute_network: a grid of {} x {} cores (1 to {} rows and columns)",
        rows,
        cols,
        most);
    if (rows * cols > 1) {  // a grid the caller asked for has to be possible
        std::string why;
        TT_FATAL(
            MultiCorePlan::make(plan, attributes.grid_rows, attributes.grid_cols, tensor_args.x.device(), &why).has_value(),
            "execute_network on {} x {} cores: {}",
            attributes.grid_rows,
            attributes.grid_cols,
            why);
    } else {
        TT_FATAL(
            attributes.grid_rows == attributes.grid_cols,
            "execute_network: a grid of {} x {} cores",
            attributes.grid_rows,
            attributes.grid_cols);
    }
}

ExecuteNetworkOperation::spec_return_value_t ExecuteNetworkOperation::compute_output_specs(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    const auto& weights = tensor_args.weights;
    const uint32_t layers = static_cast<uint32_t>(weights.size());
    const uint32_t m = tensor_args.x.logical_shape()[0];
    const tt::tt_metal::PageConfig tile_page(ttnn::Layout::TILE);
    auto spec = [&](ttnn::Shape shape, DataType type) {
        return tt::tt_metal::TensorSpec(
            std::move(shape), tt::tt_metal::TensorLayout(type, tile_page, attributes.output_memory_config));
    };
    uint32_t total_n = 0;
    for (const auto& w : weights) {
        total_n += w.logical_shape()[1];
    }
    spec_return_value_t specs;
    specs.reserve(3);
    specs.push_back(spec(
        ttnn::Shape({m, weights.back().logical_shape()[1]}),
        attributes.activation_bits == zkml::network::act_bits_wide ? DataType::UINT16 : DataType::UINT8));  // out
    specs.push_back(spec(
        ttnn::Shape({tt::constants::TILE_HEIGHT * scaler_tiles(layers), tt::constants::TILE_WIDTH}),
        DataType::FLOAT32));                                                                       // scalers
    specs.push_back(spec(ttnn::Shape({m, total_n}), DataType::UINT32));                           // acc
    return specs;
}

ExecuteNetworkOperation::tensor_return_value_t ExecuteNetworkOperation::create_output_tensors(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    auto* device = tensor_args.x.device();
    tensor_return_value_t outputs;
    for (const auto& spec : compute_output_specs(attributes, tensor_args)) {
        outputs.push_back(ttnn::create_device_tensor(spec, device));
    }
    return outputs;
}

}  // namespace zkml::operations::network_execution
