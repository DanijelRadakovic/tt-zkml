// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#pragma once

#include <vector>

#include "device/operations/conv_network_execution/execute_conv_network.hpp"
#include "device/operations/conv_view_execution/device/execute_conv_view_device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace zkml::prim {

/// A network of convolutions, max poolings and fully connected layers whose layers read their windows in place, on a grid
/// of cores (device/view_layout.hpp). The scalers and the accumulators, as execute_conv_network gives them.
ConvNetworkResult execute_conv_view(
    const zkml::operations::conv_view_execution::ExecuteConvViewOperation::operation_attributes_t& attributes,
    const ttnn::Tensor& x,
    const ttnn::Tensor& store,
    const ttnn::Tensor& masks,
    const std::vector<ttnn::Tensor>& weights,
    const std::vector<ttnn::Tensor>& biases,
    const ttnn::Tensor& lut);

}  // namespace zkml::prim
