// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include "execute_conv_network.hpp"

#include "ttnn/device_operation.hpp"

namespace zkml::prim {

ConvNetworkResult execute_conv_network(
    const zkml::operations::conv_network_execution::ExecuteConvNetworkOperation::operation_attributes_t& attributes,
    const ttnn::Tensor& x,
    const ttnn::Tensor& store,
    const ttnn::Tensor& g,
    const ttnn::Tensor& tables,
    const std::vector<ttnn::Tensor>& weights,
    const std::vector<ttnn::Tensor>& biases,
    const ttnn::Tensor& lut) {
    using Op = zkml::operations::conv_network_execution::ExecuteConvNetworkOperation;
    const Op::tensor_args_t tensor_args{x, store, g, tables, weights, biases, lut};
    auto outputs = ttnn::device_operation::launch<Op>(attributes, tensor_args);
    return {std::move(outputs[0]), std::move(outputs[1])};
}

}  // namespace zkml::prim
