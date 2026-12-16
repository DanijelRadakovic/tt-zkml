// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include <emmintrin.h>
#include <cstring>
#include "ttnn/tensor/host_buffer/functions.hpp"
#include "execute_network.hpp"

#include <algorithm>
#include <numeric>

#include "activation_bank.hpp"
#include "device/execute_network_device_operation.hpp"
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/device_operation.hpp"

namespace zkml::prim {

namespace {
// Tile i of the scalers tensor holds the scaler in its first element (on a grid only there): row-major [32 * S, 32] -> index i * 32 * 32.
float scaler_tile(const ttnn::Tensor& scalers, uint32_t tile) {
    return scalers.to_vector<float>().at(static_cast<size_t>(tile) * 32 * 32);
}
}  // namespace

float NetworkResult::scaler_x() const { return scaler_tile(scalers, 0); }
float NetworkResult::scaler_w(uint32_t l) const { return scaler_tile(scalers, 1 + l); }
float NetworkResult::scaler_out(uint32_t l) const { return scaler_tile(scalers, 1 + layers() + l); }
std::vector<uint32_t> NetworkResult::acc_raw(uint32_t l) const {
    const auto all = acc.to_vector<uint32_t>();
    const size_t total = std::accumulate(widths.begin(), widths.end(), size_t{0});
    const size_t off = std::accumulate(widths.begin(), widths.begin() + l, size_t{0});
    const size_t m = all.size() / total;
    std::vector<uint32_t> v(m * widths.at(l));
    for (size_t i = 0; i < m; i++) {
        std::copy_n(&all[i * total + off], widths[l], &v[i * widths[l]]);
    }
    return v;
}
std::vector<float> NetworkResult::scaler_values() const {
    const auto all = scalers.to_vector<float>();
    std::vector<float> v(1 + 2 * static_cast<size_t>(layers()));
    for (size_t i = 0; i < v.size(); i++) {
        v[i] = all.at(i * 32 * 32);
    }
    return v;
}
namespace {
// 16 values (one cache line) to `out`: past the cache when the line is aligned (the destination is as large as the trace, and is not
// read again by this thread), an ordinary copy otherwise.
inline void put_line(uint32_t* out, const uint32_t* in, bool stream) {
    if (stream) {
        for (int k = 0; k < 4; k++) {
            _mm_stream_si128(reinterpret_cast<__m128i*>(out + 4 * k), _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + 4 * k)));
        }
    } else {
        std::memcpy(out, in, 16 * sizeof(uint32_t));
    }
}
}  // namespace

void NetworkResult::acc_raw_into(const std::vector<uint32_t*>& dst) const {
    // The accumulators of all layers are one tensor of 32 x 32 tiles on the device, [batch, sum of the widths]. They are read a piece
    // at a time into a buffer small enough to stay in the cache of the core, and every piece is written once, where the caller wants
    // the rows of its layer. The memory of the host then sees every value of the trace once. (Through `Tensor::cpu` and `to_layout`
    // the trace went through three buffers of its own size, two of them allocated anew every pass. With several cards at once the
    // memory of the host was what limited them: benchmarks/multi_card.)
    // A tile in the device's memory is four faces of 16 x 16, row-major, one after another: the rows 0..15 of the columns 0..15, of
    // the columns 16..31, then the rows 16..31 of the same.
    const size_t total = std::accumulate(widths.begin(), widths.end(), size_t{0});
    const size_t m = acc.logical_shape()[0];
    TT_FATAL(m % 32 == 0 && total % 32 == 0, "acc_raw_into: the accumulators are whole tiles ({} x {})", m, total);
    TT_FATAL(dst.size() == widths.size(), "acc_raw_into: one destination per layer");
    constexpr size_t tile_bytes = 1024 * sizeof(uint32_t);
    // 768 KiB: about the second-level cache of a core. Measured on four cards (128 x 512, 32 layers): pieces of 128 KiB cost a
    // fifth of the passes of one card (a read has a fixed cost), one piece for the whole trace a third of those of four cards.
    constexpr size_t piece_tiles = 192;
    thread_local std::vector<uint32_t> piece(piece_tiles * 1024);
    const size_t tiles_per_row = total / 32, tiles = (m / 32) * tiles_per_row;
    // (the queue takes a shared pointer; the tensor owns the buffer for the whole of these blocking reads)
    const std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> buffer(
        const_cast<tt::tt_metal::distributed::MeshBuffer*>(&acc.mesh_buffer()), [](tt::tt_metal::distributed::MeshBuffer*) {});
    TT_FATAL(buffer->size() == tiles * tile_bytes, "acc_raw_into: the buffer of the accumulators has another size");
    TT_FATAL(buffer->page_size() == tile_bytes, "acc_raw_into: a page of the accumulators is not a tile");
    auto& queue = acc.device()->mesh_command_queue();
    const auto coord = tt::tt_metal::distributed::MeshCoordinate::zero_coordinate(acc.device()->shape().dims());
    // the layer and the first column in it of every column of tiles
    std::vector<std::pair<uint32_t, uint32_t>> where(tiles_per_row);
    bool stream = true;
    {
        size_t tc = 0;
        for (size_t l = 0; l < widths.size(); l++) {
            TT_FATAL(widths[l] % 32 == 0, "acc_raw_into: the width of layer {} is not whole tiles", l);
            stream = stream && reinterpret_cast<uintptr_t>(dst[l]) % 64 == 0;
            for (uint32_t c = 0; c < widths[l]; c += 32) {
                where[tc++] = {static_cast<uint32_t>(l), c};
            }
        }
    }
    for (size_t first = 0; first < tiles; first += piece_tiles) {
        const size_t count = std::min(piece_tiles, tiles - first);
        queue.enqueue_read_shards(
            {tt::tt_metal::distributed::ShardDataTransfer{coord}.host_data(piece.data()).region(
                tt::tt_metal::BufferRegion(first * tile_bytes, count * tile_bytes))},
            buffer,
            /*blocking=*/true);
        const uint32_t* tile = piece.data();
        for (size_t t = first; t < first + count; t++, tile += 1024) {
            const auto [l, c] = where[t % tiles_per_row];
            const size_t n = widths[l];
            uint32_t* out = dst[l] + ((t / tiles_per_row) * 32) * n + c;
            for (size_t r = 0; r < 16; r++, out += n) {
                put_line(out, tile + r * 16, stream);
                put_line(out + 16, tile + 256 + r * 16, stream);
            }
            for (size_t r = 0; r < 16; r++, out += n) {
                put_line(out, tile + 512 + r * 16, stream);
                put_line(out + 16, tile + 768 + r * 16, stream);
            }
        }
    }
    if (stream) {
        _mm_sfence();
    }
}
std::vector<std::vector<uint32_t>> NetworkResult::acc_raw_all() const {
    const size_t m = out.logical_shape()[0];
    std::vector<std::vector<uint32_t>> v;
    std::vector<uint32_t*> dst;
    for (const uint32_t n : widths) {
        v.emplace_back(m * n);
        dst.push_back(v.back().data());
    }
    acc_raw_into(dst);
    return v;
}
std::vector<int32_t> NetworkResult::output_values() const {
    const ttnn::Tensor host = out.cpu(/*blocking=*/true).to_layout(ttnn::Layout::ROW_MAJOR);
    std::vector<int32_t> v;
    if (activation_bits == zkml::network::act_bits_wide) {
        // the FPU's integer type as the packer wrote it: bit 15 the sign, bits 0..9 the magnitude
        const auto halves = tt::tt_metal::host_buffer::get_as<uint16_t>(host);
        v.reserve(halves.size());
        for (const uint16_t h : halves) {
            v.push_back((h >> 15) ? -static_cast<int32_t>(h & 0x3ff) : static_cast<int32_t>(h & 0x3ff));
        }
    } else {
        const auto bytes = tt::tt_metal::host_buffer::get_as<uint8_t>(host);
        v.reserve(bytes.size());
        for (const uint8_t b : bytes) {
            v.push_back((b & 0x80) ? -static_cast<int32_t>(b & 0x7f) : static_cast<int32_t>(b));
        }
    }
    return v;
}
std::vector<int32_t> NetworkResult::acc_values(uint32_t l) const {
    const auto raw = acc_raw(l);
    std::vector<int32_t> v(raw.size());
    for (size_t i = 0; i < raw.size(); i++) {
        v[i] = (raw[i] >> 31) ? -static_cast<int32_t>(raw[i] & 0x7FFFFFFFu) : static_cast<int32_t>(raw[i]);
    }
    return v;
}

std::optional<ActivationBank> make_activation_bank(
    tt::tt_metal::distributed::MeshDevice* device,
    const std::vector<Activation>& activations,
    const std::vector<float>& leaky_slopes,
    uint32_t activation_bits) {
    TT_FATAL(
        activation_bits == zkml::network::act_bits_narrow || activation_bits == zkml::network::act_bits_wide,
        "make_activation_bank: the activations have 7 or 10 bits of magnitude, got {}",
        activation_bits);
    const bool wide = activation_bits == zkml::network::act_bits_wide;
    const LutLayout layout = LutLayout::make(activations, wide);
    if (layout.tables == 0) {
        return std::nullopt;
    }
    const auto spec = tt::tt_metal::TensorSpec(
        ttnn::Shape({32 * layout.tiles(), 32}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::UINT8, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    TT_FATAL(device != nullptr, "make_activation_bank: no device");
    return ActivationBank{
        ttnn::Tensor::from_vector(activation_bank_values(activations, leaky_slopes, wide), spec, device),
        activations,
        ActivationBank::bits_of(activations, leaky_slopes),
        activation_bits};
}

NetworkGrid network_grid(const ttnn::Tensor& x, const std::vector<ttnn::Tensor>& weights, const std::vector<Activation>& activations) {
    using Op = zkml::operations::network_execution::ExecuteNetworkOperation;
    // the lookup tables do not change the choice of the grid, only the size of their buffer, which follows from the activations: none is
    // needed to ask (and nothing is allocated or written on the device)
    const auto [rows, cols] = Op::grid_of(
        Op::operation_attributes_t{.activations = activations, .output_memory_config = x.memory_config()}, Op::tensor_args_t{x, weights, std::nullopt});
    return {rows, cols};
}

NetworkResult execute_network(
    const ttnn::Tensor& x,
    const std::vector<ttnn::Tensor>& weights,
    const std::vector<Activation>& activations,
    const std::optional<tt::tt_metal::MemoryConfig>& output_memory_config,
    const std::vector<float>& leaky_slopes,
    const std::optional<ActivationBank>& lut_bank,
    const std::optional<NetworkGrid>& grid,
    uint32_t activation_bits,
    const std::vector<uint32_t>& bias,
    const std::vector<int32_t>& skip_from) {
    using Op = zkml::operations::network_execution::ExecuteNetworkOperation;
    // Checked here: the output specs are computed before the device operation validates its arguments.
    TT_FATAL(!weights.empty(), "execute_network: at least one layer is needed");
    TT_FATAL(
        activations.size() == weights.size(),
        "execute_network: {} activations for {} layers",
        activations.size(),
        weights.size());
    auto attributes = Op::operation_attributes_t{
        .activations = activations,
        .output_memory_config = output_memory_config.value_or(x.memory_config()),
        .grid_rows = grid.has_value() ? grid->rows : 0u,
        .grid_cols = grid.has_value() ? grid->cols : 0u,
        .activation_bits = activation_bits,
        .bias = bias,
        .skip_from = skip_from,
    };
    TT_FATAL(x.storage_type() == ttnn::StorageType::DEVICE, "execute_network: x must be on device");
    // A bank made by the caller must be the one of these activations and slopes: its contents are not visible to the program.
    TT_FATAL(
        !lut_bank.has_value() || lut_bank->matches(activations, leaky_slopes, activation_bits),
        "execute_network: the lookup tables were made for other activations, slopes or bits of the activations");
    // A bank made here lives until the end of this call only; the commands of the device are executed in the order they are queued, so the
    // program has read it before its memory can be written again (the same holds for any temporary input tensor).
    const std::optional<ActivationBank> bank = lut_bank.has_value() ? lut_bank : make_activation_bank(x.device(), activations, leaky_slopes, activation_bits);
    const std::optional<ttnn::Tensor> lut = bank.has_value() ? std::optional<ttnn::Tensor>(bank->tensor) : std::nullopt;
    const Op::tensor_args_t tensor_args{x, weights, lut};
    // The grid is resolved here and goes into the attributes, which are the key of the program cache: the grid the operation chooses (from
    // the shapes, the free L1 and, for tests, ZKML_NETWORK_GRID) is then part of the key like a grid the caller names. Chosen inside the
    // device operation it was not, and the first choice for a shape was reused whatever a later call would have chosen (audit round 7).
    if (!grid.has_value()) {
        const auto [rows, cols] = Op::grid_of(attributes, tensor_args);
        attributes.grid_rows = rows;
        attributes.grid_cols = cols;
    }
    auto outputs = ttnn::device_operation::launch<Op>(attributes, tensor_args);

    NetworkResult result;
    result.out = outputs[Op::out_index()];
    result.scalers = outputs[Op::scalers_index()];
    result.acc = outputs[Op::acc_index()];
    result.activation_bits = activation_bits;
    for (const auto& w : weights) {
        result.widths.push_back(w.logical_shape()[1]);
    }
    return result;
}

NetworkResult execute_network(
    const ttnn::Tensor& x,
    const std::vector<ttnn::Tensor>& weights,
    Activation activation,
    const std::optional<tt::tt_metal::MemoryConfig>& output_memory_config) {
    std::vector<Activation> activations(weights.size(), activation);
    if (!activations.empty()) {
        activations.back() = Activation::None;
    }
    return execute_network(x, weights, activations, output_memory_config);
}

}  // namespace zkml::prim
