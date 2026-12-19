// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The device operation of execute_conv_view: one program on a set of cores (device/view_layout.hpp). The host has planned
// everything (api/conv_model.cpp): the attributes ARE the plan, so they are also what a cached program is found by.

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/host_api.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace zkml::operations::conv_view_execution {

struct ExecuteConvViewOperation {
    /// The sizes of the program.
    enum Size : uint32_t {
        cores,
        mail_cols,  // the columns of the grid the cores are for the mailbox (cores = rows x columns, both at most 16)
        layers,
        cap_x,      // pages of 1024 bytes: the largest piece of a map a band reads
        cap_qw,     // tiles: the weights of the most columns a core has
        cap_nc,     // the most tile columns a core has
        cap_pin,    // bytes: two lines of the widest map that is pooled, with their alignment (0: no pooling)
        cap_sx,     // pages of 1024 bytes: the largest piece of a map a skip connection adds to a band (0: no skip connection)
        lut_tiles,  // tiles of the tables of the table activations (0: none)
        acc_tiles,  // tiles of the tensor of the accumulators
        sizes,
    };
    /// Per layer, in `split`: how its tile rows and columns are given to the cores.
    enum Split : uint32_t {
        grid_rows,
        grid_cols,
        tile_rows,
        tile_cols,
        band,          // the tile rows of a band
        last_rows,     // the rows of its last tile row that exist (32: all)
        first_offset,  // where the first row a band reads is in its first page, in units of 16 bytes
        pooled_lines,  // the lines of the map of the pooling behind it (0: none)
        chunk_cols,    // the tile columns of a chunk
        split_words,
    };

    struct operation_attributes_t {
        std::vector<uint32_t> size;          // `Size`
        std::vector<uint32_t> split;         // per layer, `Split`
        std::vector<uint32_t> compute_args;  // per layer, `compute_layer_args` words; those of a core are filled in by the program
        /// The exponent of the scaler of the input of this run: an argument of the compute kernel, NOT part of what a cached
        /// program is found by (`compute_program_hash`): it changes from input to input, the program does not.
        int32_t input_exponent = 0;
        std::vector<uint32_t> writer_args;   // per layer, `writer_layer_args` words
        std::vector<uint32_t> reader_args;   // per layer, `reader_layer_args` words; the addresses are filled in by the program
        tt::tt_metal::MemoryConfig output_memory_config;
    };

    struct tensor_args_t {
        const ttnn::Tensor& x;                    // UINT8: the map of the input, pages of 1024 bytes
        const ttnn::Tensor& store;                // UINT8: the maps of the layers, written by the program
        const ttnn::Tensor& masks;                // UINT32: per layer, a tile per tile row
        const std::vector<ttnn::Tensor>& weights; // UINT8, per layer [32 Kt, 32 Nt]: quantized, sign-magnitude
        const std::vector<ttnn::Tensor>& biases;  // FLOAT32, per layer [32, 32 Nt]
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
            std::vector<bool> reads_x;  // per layer: its map is x (not in the store)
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

    /// The circular buffers of a core, in the order the program creates them: index, pages, bytes of a page.
    static std::vector<std::array<uint32_t, 3>> circular_buffers(const std::vector<uint32_t>& size);
    /// What core `k` of `cores` has of a layer: its first tile row, its tile rows, its first tile column, its tile columns.
    static std::array<uint32_t, 4> piece_of(const uint32_t* split, uint32_t k);
};

}  // namespace zkml::operations::conv_view_execution
