// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The device operation of execute_conv_network: one program on a row of cores (device/conv_layout.hpp). The host has planned
// everything (api/conv_model.cpp): the attributes ARE the plan, so they are also what a cached program is found by.

#pragma once

#include <cstdint>
#include <vector>

#include <tt-metalium/host_api.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace zkml::operations::conv_network_execution {

struct ExecuteConvNetworkOperation {
    /// The sizes of the program, in tiles.
    enum Size : uint32_t {
        cores,
        layers,
        mt0,       // tile rows of x
        kt0,       // tile columns of x
        g_tiles,   // selection tiles
        cap_qw,    // the core's columns of the widest weights
        cap_acc,   // ... of the largest accumulator
        cap_act,   // the largest input of a layer
        cap_prev,  // the largest output a layer reads
        cap_bf,    // the core's columns of a bias
        cap_own,   // the core's columns of the largest output that is sent
        cap_pool,  // ... of the largest pooled output
        acc_tiles, // tiles of the tensor of the accumulators
        sizes,
    };

    struct operation_attributes_t {
        std::vector<uint32_t> size;          // `Size`
        std::vector<uint32_t> compute_args;  // the run-time arguments of the compute kernel (the same on every core)
        std::vector<uint32_t> writer_args;   // per layer, `writer_layer_args` words
        std::vector<uint32_t> reader_words;  // per layer, `reader_word`
        tt::tt_metal::MemoryConfig output_memory_config;
    };

    struct tensor_args_t {
        const ttnn::Tensor& x;                    // FLOAT32 [32 mt0, 32 kt0]
        const ttnn::Tensor& g;                    // UINT8 [32 g_tiles, 32]: the selection tiles (a dummy of one tile if there are none)
        const std::vector<ttnn::Tensor>& weights; // UINT8, per layer [32 Kt, 32 C nt]: quantized, sign-magnitude
        const std::vector<ttnn::Tensor>& biases;  // FLOAT32, per layer [32, 32 C nt]
    };

    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::vector<ttnn::Tensor>;  // the scalers, the accumulators

    struct Program {
        struct shared_variables_t {
            tt::tt_metal::KernelHandle reader_id;
            tt::tt_metal::KernelHandle writer_id;
            uint32_t layers;
            std::vector<tt::tt_metal::CoreCoord> cores;
        };
        using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

        static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
        static void override_runtime_arguments(cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
    };

    using program_factory_t = std::variant<Program>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) { return Program{}; }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);

    /// The circular buffers of a core, in the order the program creates them (for the check of the L1 of a core).
    static std::vector<std::array<uint32_t, 3>> circular_buffers(const std::vector<uint32_t>& size);
    /// The core of column `c` of a row of `cores` on the worker grid of the device.
    static tt::tt_metal::CoreCoord core_of(tt::tt_metal::IDevice* device, uint32_t cores, uint32_t c);
};

}  // namespace zkml::operations::conv_network_execution
