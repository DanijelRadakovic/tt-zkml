// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// A network of quantized layers (see execute_network.hpp) in one program: on one core (SingleCore: one compute kernel that loops over the
// layers, one reader, one writer) or on a grid of cores (MultiCore: the same three kernels on every core). The operation chooses.

#pragma once

#include <cstdint>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/host_api.hpp>

#include "device/operations/layer_execution/execute_layer.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace zkml::operations::network_execution {

struct ExecuteNetworkOperation {
    struct operation_attributes_t {
        std::vector<zkml::prim::Activation> activations;
        tt::tt_metal::MemoryConfig output_memory_config;
        /// The grid of cores: 0 x 0 lets the operation choose, 1 x 1 is one core.
        uint32_t grid_rows = 0;
        uint32_t grid_cols = 0;
        /// The bits of magnitude of the activations: 7 (bytes), or 10 (16-bit tiles; the output is then UINT16 and holds the FPU's integer
        /// type: bit 15 the sign, bits 0..9 the magnitude). The weights have 7 bits in both cases.
        uint32_t activation_bits = 7;
        /// Per layer: 1 if its weight tensor has a bias row; the layer whose output it adds (`no_skip`: none). Empty: none.
        std::vector<uint32_t> bias;
        std::vector<int32_t> skip_from;
    };

    struct tensor_args_t {
        const ttnn::Tensor& x;
        const std::vector<ttnn::Tensor>& weights;
        /// The lookup tables of the table activations (`make_activation_bank`); none if no layer has one.
        std::optional<ttnn::Tensor> lut;
    };

    // Three outputs, however many layers: allocating an output tensor costs the host about 3.6 us, so the intermediate results are packed.
    //   [0] out      UINT8   [M, N_last]      the quantized output of the last layer (UINT16 with 10-bit activations)
    //   [1] scalers  FLOAT32 [32 * S, 32]     S tiles, tile i holds the scaler 2^k in its first element (one core: in every element): scaler_x, then scaler_w of every
    //                                         layer, then scaler_out of every layer
    //   [2] acc      UINT32  [M, sum N_l]     the raw sign-magnitude accumulators of the layers side by side: layer l is the columns
    //                                         [sum_{j<l} N_j, sum_{j<=l} N_j)
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::vector<ttnn::Tensor>;

    static constexpr uint32_t out_index() { return 0; }
    static constexpr uint32_t scalers_index() { return 1; }
    static constexpr uint32_t acc_index() { return 2; }
    /// Tiles of the scalers tensor.
    static constexpr uint32_t scaler_x_tile() { return 0; }
    static constexpr uint32_t scaler_w_tile(uint32_t l) { return 1 + l; }
    static constexpr uint32_t scaler_out_tile(uint32_t layers, uint32_t l) { return 1 + layers + l; }
    static constexpr uint32_t scaler_tiles(uint32_t layers) { return 1 + 2 * layers; }

    struct SingleCore {
        struct shared_variables_t {
            tt::tt_metal::KernelHandle reader_id;
            tt::tt_metal::KernelHandle writer_id;
            uint32_t layers;
        };
        using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

        static cached_program_t create(
            const operation_attributes_t& attributes, const tensor_args_t& tensor_args, tensor_return_value_t& outputs);

        static void override_runtime_arguments(
            cached_program_t& cached_program,
            const operation_attributes_t& attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& outputs);
    };

    /// The network on a grid of R x C cores (multi_core_plan.hpp).
    struct MultiCore {
        struct shared_variables_t {
            tt::tt_metal::KernelHandle reader_id;
            tt::tt_metal::KernelHandle writer_id;
            tt::tt_metal::KernelHandle compute_id;
            uint32_t layers;
            std::vector<tt::tt_metal::CoreCoord> cores;
        };
        using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

        static cached_program_t create(
            const operation_attributes_t& attributes, const tensor_args_t& tensor_args, tensor_return_value_t& outputs);

        static void override_runtime_arguments(
            cached_program_t& cached_program,
            const operation_attributes_t& attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& outputs);
    };

    using program_factory_t = std::variant<SingleCore, MultiCore>;

    /// The grid `(rows, columns)` the network runs on: the one of the attributes, or the fastest by estimate (`choose_grid`); 1 x 1 is one core.
    static std::pair<uint32_t, uint32_t> grid_of(const operation_attributes_t&, const tensor_args_t&);

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace zkml::operations::network_execution
