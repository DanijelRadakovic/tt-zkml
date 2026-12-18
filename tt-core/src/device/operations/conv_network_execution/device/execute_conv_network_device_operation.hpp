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
        g_tiles,    // selection tiles
        cap_prev,   // the largest piece of a source a band reads
        cap_tab,    // the largest gather table of a band
        cap_qw,     // the weights of the largest chunk
        cap_act,    // the largest matrix of windows of a band
        cap_bf,     // the columns of the largest chunk
        cap_skip,   // the tiles a skip connection adds to the largest band and chunk (0: no skip connection)
        cap_pool,   // the most tiles a pooled tile is made from (0: no pooling)
        acc_tiles,  // tiles of the tensor of the accumulators
        lut_tiles,  // tiles of the tables of the table activations (0: none)
        sizes,
    };

    struct operation_attributes_t {
        std::vector<uint32_t> size;          // `Size`
        std::vector<uint32_t> compute_args;  // of the compute kernel, without the core ([1]) and the exponent of the input ([2])
        /// The exponent of the scaler of the input of this run: an argument of the compute kernel, NOT part of what a cached
        /// program is found by (`compute_program_hash`): it changes from input to input, the program does not.
        int32_t input_exponent = 0;
        std::vector<uint32_t> writer_args;   // per layer, `writer_layer_args` words
        std::vector<uint32_t> reader_args;   // per layer, `reader_layer_args` words; the addresses are filled in by the program
        tt::tt_metal::MemoryConfig output_memory_config;
    };

    struct tensor_args_t {
        const ttnn::Tensor& x;                    // UINT8: the quantized matrix of windows of the first layer, in tiles
        const ttnn::Tensor& store;                // UINT8: the outputs of the layers, written by the program
        const ttnn::Tensor& g;                    // UINT8: the selection tiles
        const ttnn::Tensor& tables;               // UINT32: the band headers and the gather tables
        const std::vector<ttnn::Tensor>& weights; // UINT8, per layer [32 Kt, 32 C nt]: quantized, sign-magnitude
        const std::vector<ttnn::Tensor>& biases;  // FLOAT32, per layer [32, 32 C nt]
        const ttnn::Tensor& lut;                  // UINT8: the tables of the activations (any tensor if there are none)
    };

    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::vector<ttnn::Tensor>;  // the scalers, the accumulators

    struct Program {
        struct shared_variables_t {
            tt::tt_metal::KernelHandle reader_id;
            tt::tt_metal::KernelHandle writer_id;
            tt::tt_metal::KernelHandle compute_id;
            uint32_t layers;
            std::vector<tt::tt_metal::CoreCoord> cores;
            std::vector<bool> reads_x;  // per layer: its source is x (not the store)
        };
        using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

        static cached_program_t create(const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
        static void override_runtime_arguments(cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
    };

    using program_factory_t = std::variant<Program>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) { return Program{}; }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);

    /// The circular buffers of a core, in the order the program creates them (for the check of the L1 of a core).
    static std::vector<std::array<uint32_t, 3>> circular_buffers(const std::vector<uint32_t>& size);
    /// The core of column `c` of a row of `cores` on the worker grid of the device.
    static tt::tt_metal::CoreCoord core_of(tt::tt_metal::IDevice* device, uint32_t cores, uint32_t c);
};

}  // namespace zkml::operations::conv_network_execution
