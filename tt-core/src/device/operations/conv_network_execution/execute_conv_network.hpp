// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#pragma once

#include <vector>

#include "device/operations/conv_network_execution/device/execute_conv_network_device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace zkml::prim {

/// What execute_conv_network leaves on the device: FLOAT32 `[32 (1 + L), 32]`, tile 0 the scaler of the input and tile `1 + l` the scaler
/// of the requantization of layer l, in their first element; UINT32 `[32 T, 32]`, the accumulators of every layer tile by tile (the
/// tile columns of a layer that are not padding, in column-major order).
struct ConvNetworkResult {
    ttnn::Tensor scalers;
    ttnn::Tensor acc;
};

/// Runs a planned network of convolutions, max poolings and fully connected layers as one program on a row of cores
/// (device/conv_layout.hpp). The plan (`attributes`) and the tensors are made by `zkml::ConvModel` (api/conv_model.cpp).
ConvNetworkResult execute_conv_network(
    const zkml::operations::conv_network_execution::ExecuteConvNetworkOperation::operation_attributes_t& attributes,
    const ttnn::Tensor& x,
    const ttnn::Tensor& store,
    const ttnn::Tensor& g,
    const ttnn::Tensor& tables,
    const std::vector<ttnn::Tensor>& weights,
    const std::vector<ttnn::Tensor>& biases,
    const ttnn::Tensor& lut);

}  // namespace zkml::prim
