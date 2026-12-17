// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include "api/conv_model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <string>

#include <tt-metalium/host_api.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

#include "device/operations/conv_network_execution/device/conv_layout.hpp"
#include "device/operations/conv_network_execution/execute_conv_network.hpp"
#include "device/operations/network_execution/device/network_layout.hpp"

namespace zkml {

namespace cv = zkml::network::cv;
namespace net = zkml::network;
using Op = zkml::operations::conv_network_execution::ExecuteConvNetworkOperation;
using Kind = ConvLayerSpec::Kind;

namespace {

uint32_t tiles(uint32_t n) { return (n + 31) / 32; }

tt::tt_metal::TensorSpec tile_spec(uint32_t rows, uint32_t cols, tt::tt_metal::DataType t) {
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({rows, cols}), tt::tt_metal::TensorLayout(t, tt::tt_metal::PageConfig(ttnn::Layout::TILE), ttnn::MemoryConfig{}));
}

uint32_t bits_of(float f) {
    uint32_t v;
    std::memcpy(&v, &f, sizeof v);
    return v;
}

uint32_t sign_magnitude(int32_t v) { return v < 0 ? 0x80000000u | static_cast<uint32_t>(-static_cast<int64_t>(v)) : static_cast<uint32_t>(v); }

}  // namespace

// A layer of the device: a layer of the model that is not a pooling, as a convolution of the feature map in front of it (a fully
// connected layer: a 1 x 1 window on a 1 x 1 map whose channels are its features; one on a feature map: a window of the whole map).
struct ConvModel::Stage {
    uint32_t layer = 0;                      // of the model
    uint32_t h = 0, w = 0, c = 0;            // the map it reads, per image (behind the pooling in front of it, if any)
    uint32_t kh = 1, kw = 1, stride = 1, pad = 0;
    uint32_t oh = 1, ow = 1, n = 0;          // its output map
    bool relu = false, pool_after = false;
    uint32_t k_tiles = 0;                    // tile columns of its input on the device
    uint32_t nt = 1;                         // tile columns of a core
    int32_t kexp = 0;                        // the exponent of the scaler of its weights
    std::vector<uint32_t> bias_bits;         // of its bias, as the device has it
    ttnn::Tensor weights, bias;
};

struct ConvModel::Plan {
    Op::operation_attributes_t attributes;
    ttnn::Tensor g;
    std::vector<uint32_t> mt;        // per stage: its tile rows
    std::vector<uint32_t> acc_base;  // per stage: its first tile in the tensor of the accumulators
    uint32_t x_rows = 0, x_cols = 0; // of the input of stage 0 (the host's matrix of windows), in elements
};

ConvModel::~ConvModel() = default;

ConvModel::ConvModel(Device& device, std::vector<ConvLayerSpec> layers, DataType dtype) : mesh_(device.mesh()), layers_(std::move(layers)) {
    if (dtype != DataType::Float32) {
        throw ConvUnsupported("a model with convolutions runs as one program in f32 only");
    }
    if (layers_.empty()) {
        throw std::invalid_argument("a model needs at least one layer");
    }
    uint32_t h = 0, w = 0, c = 0;  // the map behind the layers so far
    bool first = true;
    for (uint32_t l = 0; l < layers_.size(); l++) {
        const auto& s = layers_[l];
        const auto chain = [&](bool ok) {
            if (!ok) {
                throw std::invalid_argument("layer " + std::to_string(l) + " does not read what the layer in front of it gives");
            }
        };
        if (s.kind == Kind::MaxPool) {
            if (first || stages_.empty() || stages_.back().pool_after || l + 1 == layers_.size()) {
                throw ConvUnsupported("a max pooling follows a layer and is followed by one");
            }
            if (!stages_.back().relu) {
                throw ConvUnsupported("a max pooling follows a ReLU layer");  // (the cores pool values without a sign)
            }
            chain(s.h == h && s.w == w && s.c == c && h >= 2 && w >= 2);
            stages_.back().pool_after = true;
            h /= 2;
            w /= 2;
            continue;
        }
        Stage st;
        st.layer = l;
        st.relu = s.relu;
        st.n = s.out_features;
        if (s.kind == Kind::Conv) {
            if (!first) {
                chain(s.h == h && s.w == w && s.c == c);
            }
            st.h = s.h, st.w = s.w, st.c = s.c, st.kh = s.kh, st.kw = s.kw, st.stride = s.stride, st.pad = s.pad;
        } else if (s.kind == Kind::Flat) {
            if (!first) {
                chain(s.h == h && s.w == w && s.c == c);
            }
            st.h = s.h, st.w = s.w, st.c = s.c, st.kh = s.h, st.kw = s.w;
        } else {
            if (!first) {
                chain(h == 1 && w == 1 && c == s.in_features);
            }
            st.h = 1, st.w = 1, st.c = s.in_features;
        }
        if (st.stride == 0 || st.kh == 0 || st.kw == 0 || st.c == 0 || st.n == 0 || st.pad >= st.kh || st.pad >= st.kw || st.kh > st.h + 2 * st.pad ||
            st.kw > st.w + 2 * st.pad || s.in_features != st.c * st.kh * st.kw) {
            throw std::invalid_argument("layer " + std::to_string(l) + ": not a layer");
        }
        if (st.kh * st.kw > 255) {
            throw ConvUnsupported("a window of more than 255 positions");
        }
        st.oh = (st.h + 2 * st.pad - st.kh) / st.stride + 1;
        st.ow = (st.w + 2 * st.pad - st.kw) / st.stride + 1;
        // the first layer reads the host's matrix of windows (its features in the order of the model); every other one has a block of
        // whole tiles of channels per position of its window
        st.k_tiles = first ? tiles(s.in_features) : st.kh * st.kw * tiles(st.c);
        h = st.oh, w = st.ow, c = st.n;
        cores_ = std::max(cores_, tiles(st.n));
        stages_.push_back(std::move(st));
        first = false;
    }
    const auto grid = mesh_->compute_with_storage_grid_size();
    cores_ = std::min<uint32_t>({cores_, cv::max_cores, static_cast<uint32_t>(grid.x * grid.y)});
    for (auto& st : stages_) {
        st.nt = (tiles(st.n) + cores_ - 1) / cores_;
        if (st.nt > 63 || st.k_tiles > 4095) {
            throw ConvUnsupported("a layer too wide for the arguments of the kernels");
        }
    }
}

void ConvModel::load_parameters(const std::vector<std::vector<float>>& weights, const std::vector<std::vector<float>>& biases) {
    if (weights.size() != layers_.size() || (!biases.empty() && biases.size() != layers_.size())) {
        throw std::invalid_argument("load_parameters: a weight tensor (and a bias, or none at all) per layer");
    }
    for (uint32_t l = 0; l < layers_.size(); l++) {
        const auto& s = layers_[l];
        const size_t expect = s.kind == Kind::MaxPool ? 0 : static_cast<size_t>(s.in_features) * s.out_features;
        const size_t given = biases.empty() ? 0 : biases[l].size();
        if (weights[l].size() != expect || given != (s.bias ? s.out_features : 0u)) {
            throw std::invalid_argument("load_parameters: layer " + std::to_string(l) + " expects " + std::to_string(expect) + " weights and " + std::to_string(s.bias ? s.out_features : 0u) + " bias values");
        }
    }
    for (uint32_t d = 0; d < stages_.size(); d++) {
        auto& st = stages_[d];
        const auto& s = layers_[st.layer];
        const auto& w = weights[st.layer];
        const uint32_t k = s.in_features, n = st.n, taps = st.kh * st.kw, ct = tiles(st.c);
        const uint32_t cols = cores_ * st.nt * 32;
        // the scaler of the weights, as the device chooses it for a tensor: the largest 2^k with absmax * 2^k <= 127
        uint32_t max_weight = 0;
        for (const float v : w) {
            if (!std::isfinite(v)) {
                throw std::invalid_argument("load_parameters: layer " + std::to_string(st.layer) + " has a weight that is not finite");
            }
            max_weight = std::max(max_weight, bits_of(v) & 0x7fffffffu);
        }
        if (max_weight == 0) {
            throw ConvUnsupported("a layer whose weights are all zero");
        }
        float absmax;
        std::memcpy(&absmax, &max_weight, sizeof absmax);
        int32_t kexp = net::zero_tensor_exponent;
        while (std::ldexp(static_cast<double>(absmax), kexp) > 127.0) {
            kexp--;
        }
        st.kexp = kexp;
        // the quantized weights, sign-magnitude bytes, in the order of the device's input (see the constructor)
        std::vector<uint8_t> q(static_cast<size_t>(st.k_tiles) * 32 * cols, 0);
        for (uint32_t i = 0; i < k; i++) {
            uint32_t row = i;
            if (d != 0) {
                const uint32_t ci = i / taps, tap = i % taps;  // feature (ci * kh + ky) * kw + kx
                row = tap * ct * 32 + ci;
            }
            for (uint32_t j = 0; j < n; j++) {
                const int32_t v = net::quantize_float_bits(bits_of(w[static_cast<size_t>(i) * n + j]), kexp);
                q[static_cast<size_t>(row) * cols + j] = static_cast<uint8_t>(v < 0 ? 0x80 | static_cast<uint32_t>(-v) : static_cast<uint32_t>(v));
            }
        }
        st.weights = ttnn::Tensor::from_vector(q, tile_spec(st.k_tiles * 32, cols, tt::tt_metal::DataType::UINT8), mesh_.get());
        // the bias: row 0 its floats, row 1 the exponent an all-zero input of the layer counts as (model.cpp, `load_parameters`)
        std::vector<float> b(static_cast<size_t>(32) * cols, 0.0f);
        st.bias_bits.clear();
        uint32_t max_bias = 0;
        for (uint32_t j = 0; s.bias && j < n; j++) {
            const float v = biases[st.layer][j];
            if (!std::isfinite(v)) {
                throw std::invalid_argument("load_parameters: layer " + std::to_string(st.layer) + " has a bias that is not finite");
            }
            b[j] = v;
            st.bias_bits.push_back(bits_of(v));
            max_bias = std::max(max_bias, bits_of(v) & 0x7fffffffu);
        }
        const float mark = std::ldexp(1.0f, net::zero_input_exponent(s.bias, max_bias, net::chain_exponent(kexp), 7));
        std::fill_n(b.begin() + cols, cols, mark);
        st.bias = ttnn::Tensor::from_vector(b, tile_spec(32, cols, tt::tt_metal::DataType::FLOAT32), mesh_.get());
    }
    plans_.clear();
}

const ConvModel::Plan& ConvModel::plan(uint32_t images) {
    if (const auto it = plans_.find(images); it != plans_.end()) {
        return *it->second;
    }
    if (images == 0 || images > 255) {
        throw ConvUnsupported("1 to 255 images in one program");
    }
    auto p = std::make_unique<Plan>();
    const uint32_t L = static_cast<uint32_t>(stages_.size());
    std::vector<uint32_t> size(Op::sizes, 0);
    size[Op::cores] = cores_;
    size[Op::layers] = L;
    std::vector<uint32_t> head = {L}, table;
    std::map<std::array<uint8_t, 1024>, uint32_t> bank;  // the selection tiles, by their content
    std::vector<uint8_t> bank_bytes;
    uint32_t acc_tiles = 0;
    for (uint32_t d = 0; d < L; d++) {
        const auto& st = stages_[d];
        const uint32_t rows = images * st.oh * st.ow, mt = tiles(rows), real = tiles(st.n);
        if (mt > 4095) {
            throw ConvUnsupported("too many output positions");
        }
        p->mt.push_back(mt);
        p->acc_base.push_back(acc_tiles);
        acc_tiles += mt * real;
        size[Op::cap_qw] = std::max(size[Op::cap_qw], st.k_tiles * st.nt);
        size[Op::cap_acc] = std::max(size[Op::cap_acc], mt * st.nt);
        size[Op::cap_act] = std::max(size[Op::cap_act], mt * st.k_tiles);
        size[Op::cap_bf] = std::max(size[Op::cap_bf], st.nt);
        // what the layer sends to the row: its output, pooled if a pooling follows
        const uint32_t sent = tiles(st.pool_after ? images * (st.oh / 2) * (st.ow / 2) : rows);
        if (d + 1 != L) {
            size[Op::cap_own] = std::max(size[Op::cap_own], mt * st.nt);
            if (st.pool_after) {
                size[Op::cap_pool] = std::max(size[Op::cap_pool], sent * st.nt);
            }
        }
        p->attributes.reader_words.push_back(cv::reader_word(st.k_tiles, st.nt, cores_ * st.nt));
        p->attributes.writer_args.insert(
            p->attributes.writer_args.end(), {cv::writer_word(mt, st.nt, real, st.pool_after), p->acc_base.back(), cv::pool_word(st.oh, st.ow, images), sent});
        head.push_back(cv::layer_word(mt, st.k_tiles, st.nt, st.relu));
        head.push_back(static_cast<uint32_t>(st.kexp));
        if (d == 0) {
            size[Op::mt0] = mt;
            size[Op::kt0] = st.k_tiles;
            p->x_rows = mt * 32;
            p->x_cols = st.k_tiles * 32;
            head.insert(head.end(), {0u, 0u});
            continue;
        }
        // The gather: row r of the input is the window of output position r (the rows that fill up the last tile: of position 0, so
        // that they change no maximum); its value at the position (ky, kx) of the window and channel ci is row q of `c_prev`, the
        // position of the map the window covers there, or 0 in the padding.
        const uint32_t in_rows = images * st.h * st.w, mtp = tiles(in_rows), ct = tiles(st.c), taps = st.kh * st.kw;
        size[Op::cap_prev] = std::max(size[Op::cap_prev], mtp * tiles(stages_[d - 1].n));
        head.push_back(cv::gather_word(mtp, ct, taps));
        head.push_back(static_cast<uint32_t>(table.size()));  // (relative; made absolute below)
        for (uint32_t tap = 0; tap < taps; tap++) {
            const uint32_t ky = tap / st.kw, kx = tap % st.kw;
            for (uint32_t m = 0; m < mt; m++) {
                std::map<uint32_t, std::array<uint8_t, 1024>> sel;  // by the tile row of c_prev
                for (uint32_t i = 0; i < 32; i++) {
                    const uint32_t r = m * 32 + i < rows ? m * 32 + i : 0;
                    const uint32_t b = r / (st.oh * st.ow), oy = r / st.ow % st.oh, ox = r % st.ow;
                    const uint32_t y = oy * st.stride + ky, x = ox * st.stride + kx;
                    if (y < st.pad || y >= st.h + st.pad || x < st.pad || x >= st.w + st.pad) {
                        continue;
                    }
                    const uint32_t q = (b * st.h + y - st.pad) * st.w + x - st.pad;
                    auto [it, fresh] = sel.try_emplace(q / 32);
                    if (fresh) {
                        it->second.fill(0);
                    }
                    it->second[i * 32 + q % 32] = 1;
                }
                if (sel.empty()) {
                    // The window is in the padding for every row of the tile: the tile is `0 @ (any tile)`, with the selection tile of
                    // zeros. (Not "no matmul": the matrix unit marks a tile it has not written as empty, it does not clear it, and
                    // the requantizer that follows would read what an earlier block left there. Seen on the device: the first and
                    // the last row of a 32 x 32 map were wrong.)
                    sel[0].fill(0);
                }
                uint32_t left = static_cast<uint32_t>(sel.size());
                for (const auto& [src, tile] : sel) {
                    auto [it, fresh] = bank.try_emplace(tile, static_cast<uint32_t>(bank.size()));
                    if (fresh) {
                        bank_bytes.insert(bank_bytes.end(), tile.begin(), tile.end());
                    }
                    table.push_back(cv::gather_entry(src, it->second, --left == 0));
                }
            }
        }
    }
    if (bank.size() > 0xffff) {
        throw ConvUnsupported("too many selection tiles");
    }
    // the tables behind the words of the layers
    const uint32_t tables_at = static_cast<uint32_t>(head.size());
    for (uint32_t d = 1; d < L; d++) {
        head[cv::compute_fixed_args + cv::compute_layer_args * d + 3] += tables_at;
    }
    head.insert(head.end(), table.begin(), table.end());
    if (head.size() > net::max_kernel_args) {
        throw ConvUnsupported("the tables of the gather need " + std::to_string(head.size()) + " arguments of the compute kernel (at most " + std::to_string(net::max_kernel_args) + "): fewer images");
    }
    size[Op::g_tiles] = static_cast<uint32_t>(bank.size());
    size[Op::acc_tiles] = acc_tiles;
    // the memory of a core (with what the allocator rounds up, and room for what is not a buffer of the program)
    uint64_t bytes = 0;
    for (const auto& cb : Op::circular_buffers(size)) {
        bytes += (static_cast<uint64_t>(cb[1]) * cb[2] + 63) / 64 * 64;
    }
    if (bytes > 1'400'000) {
        throw ConvUnsupported("the network needs " + std::to_string(bytes) + " B of the memory of a core for " + std::to_string(images) + " images");
    }
    p->attributes.size = std::move(size);
    p->attributes.compute_args = std::move(head);
    if (bank_bytes.empty()) {
        bank_bytes.assign(1024, 0);
    }
    p->g = ttnn::Tensor::from_vector(
        bank_bytes, tile_spec(static_cast<uint32_t>(bank_bytes.size() / 32), 32, tt::tt_metal::DataType::UINT8), mesh_.get());
    return *plans_.emplace(images, std::move(p)).first->second;
}

Trace ConvModel::forward(const std::vector<float>& x, uint32_t images) {
    if (stages_.front().weights.storage_type() != ttnn::StorageType::DEVICE) {
        throw std::logic_error("forward: call load_parameters first");
    }
    const auto& first = stages_.front();
    const auto& l0 = layers_.front();
    const size_t per_image = l0.kind == Kind::Dense ? l0.in_features : static_cast<size_t>(first.h) * first.w * first.c;
    if (images == 0 || x.size() != per_image * images) {
        throw std::invalid_argument("forward: x must have " + std::to_string(per_image) + " values per image");
    }
    const Plan& p = plan(images);
    const uint32_t L = static_cast<uint32_t>(stages_.size());

    // the input of the first layer: the windows of its convolution, a row per output position (the rows that fill up the last tile
    // are copies of row 0)
    std::vector<float> xw(static_cast<size_t>(p.x_rows) * p.x_cols, 0.0f);
    {
        const uint32_t rows = images * first.oh * first.ow, k = l0.in_features;
        for (uint32_t i = 0; i < p.x_rows; i++) {
            const uint32_t r = i < rows ? i : 0;
            const uint32_t b = r / (first.oh * first.ow), oy = r / first.ow % first.oh, ox = r % first.ow;
            float* row = xw.data() + static_cast<size_t>(i) * p.x_cols;
            for (uint32_t ky = 0; ky < first.kh; ky++) {
                const uint32_t y = oy * first.stride + ky;
                if (y < first.pad || y >= first.h + first.pad) {
                    continue;
                }
                for (uint32_t kx = 0; kx < first.kw; kx++) {
                    const uint32_t xx = ox * first.stride + kx;
                    if (xx < first.pad || xx >= first.w + first.pad) {
                        continue;
                    }
                    const float* px = x.data() + ((static_cast<size_t>(b) * first.h + y - first.pad) * first.w + xx - first.pad) * first.c;
                    for (uint32_t ci = 0; ci < first.c; ci++) {
                        row[(ci * first.kh + ky) * first.kw + kx] = px[ci];
                    }
                }
            }
            (void)k;
        }
    }
    const ttnn::Tensor tx = ttnn::Tensor::from_vector(xw, tile_spec(p.x_rows, p.x_cols, tt::tt_metal::DataType::FLOAT32), mesh_.get());
    std::vector<ttnn::Tensor> weights, biases;
    for (const auto& st : stages_) {
        weights.push_back(st.weights);
        biases.push_back(st.bias);
    }
    const auto result = zkml::prim::execute_conv_network(p.attributes, tx, p.g, weights, biases);
    const std::vector<float> scalers = result.scalers.to_vector<float>();
    // The accumulators as the device has them: tiles of four faces of 16 x 16 words (the rows 0..15 of the columns 0..15, of the
    // columns 16..31, then the rows 16..31 of the same). One read into a buffer this thread keeps, and from there straight into
    // the trace: no tensor on the host, no second copy.
    thread_local std::vector<uint32_t> raw;
    {
        const size_t tiles_all = p.attributes.size[Op::acc_tiles];
        if (raw.size() < tiles_all * 1024) {
            raw.resize(tiles_all * 1024);
        }
        const std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> buffer(
            const_cast<tt::tt_metal::distributed::MeshBuffer*>(&result.acc.mesh_buffer()), [](tt::tt_metal::distributed::MeshBuffer*) {});
        if (buffer->size() != tiles_all * 4096 || buffer->page_size() != 4096) {
            throw std::runtime_error("forward: the buffer of the accumulators is not " + std::to_string(tiles_all) + " tiles");
        }
        const auto coord = tt::tt_metal::distributed::MeshCoordinate::zero_coordinate(result.acc.device()->shape().dims());
        result.acc.device()->mesh_command_queue().enqueue_read_shards(
            {tt::tt_metal::distributed::ShardDataTransfer{coord}.host_data(raw.data()).region(tt::tt_metal::BufferRegion(0, tiles_all * 4096))},
            buffer,
            /*blocking=*/true);
    }

    const auto exponent = [](float scaler, const char* what, uint32_t l) {
        const int k = std::ilogb(scaler);
        if (!(scaler > 0.0f) || std::ldexp(1.0f, k) != scaler || std::abs(k) >= 100) {
            throw std::runtime_error(std::string("forward: ") + what + " of layer " + std::to_string(l) + " is " + std::to_string(scaler) + " (an all-zero tensor is not supported in a model with convolutions)");
        }
        return k;
    };
    Trace t;
    t.batch = images;
    t.in_features = l0.in_features;
    t.activation_bits = 7;
    t.scaler_x = scalers.at(0);
    t.widths.reserve(layers_.size());
    t.acc.reserve(layers_.size());
    int64_t e = exponent(t.scaler_x, "the scaler of the input", 0);
    // the requantized output of the layer in front, a row per position: only where something on the host reads it (a pooling, or
    // the output of the network)
    thread_local std::vector<int32_t> out;
    uint32_t d = 0;
    for (uint32_t l = 0; l < layers_.size(); l++) {
        const auto& s = layers_[l];
        t.widths.push_back(s.out_features);
        if (s.kind == Kind::MaxPool) {
            // the pooling of the host, from the output of the layer in front (what the cores did before they sent it on): in the
            // trace its output is where a layer has its accumulators. (Behind a ReLU: no negative values.)
            const uint32_t c = s.c, ph = s.h / 2, pw = s.w / 2;
            std::vector<uint32_t> pooled;
            pooled.reserve(static_cast<size_t>(images) * ph * pw * c);
            for (uint32_t b = 0; b < images; b++) {
                for (uint32_t py = 0; py < ph; py++) {
                    const int32_t* top = out.data() + (static_cast<size_t>(b) * s.h + 2 * py) * s.w * c;
                    const int32_t* bottom = top + static_cast<size_t>(s.w) * c;
                    for (uint32_t px = 0; px < pw; px++) {
                        const int32_t *a0 = top + 2 * px * c, *a1 = a0 + c, *a2 = bottom + 2 * px * c, *a3 = a2 + c;
                        for (uint32_t ch = 0; ch < c; ch++) {
                            pooled.push_back(sign_magnitude(std::max(std::max(a0[ch], a1[ch]), std::max(a2[ch], a3[ch]))));
                        }
                    }
                }
            }
            t.scaler_w.push_back(1.0f);
            t.scaler_out.push_back(1.0f);
            t.acc.push_back(std::move(pooled));
            continue;
        }
        const auto& st = stages_[d];
        const uint32_t rows = images * st.oh * st.ow, n = st.n, mt = p.mt[d];
        t.scaler_w.push_back(std::ldexp(1.0f, st.kexp));
        t.scaler_out.push_back(scalers.at(static_cast<size_t>(1 + d) * 1024));
        const int32_t ko = exponent(t.scaler_out.back(), "the scaler of the requantization", l);
        const int64_t e_acc = e + st.kexp;
        for (const uint32_t b : st.bias_bits) {
            if (std::llabs(static_cast<int64_t>(net::quantize_float_bits(b, static_cast<int32_t>(std::clamp<int64_t>(e_acc, -1000, 1000))))) >= (int64_t{1} << net::bias_magnitude_bits)) {
                throw std::runtime_error("forward: the bias of layer " + std::to_string(l) + " is too large for this input: at the scale of the layer's accumulator it must stay below 2^23");
            }
        }
        if (ko < -net::max_requant_shift(7)) {
            throw std::runtime_error("forward: the accumulators of layer " + std::to_string(l) + " are too large for this input (a requantization shift of " + std::to_string(-ko) + " bits)");
        }
        // The accumulators of the layer, row by row out of the tiles (16 values of a row are 16 consecutive words of a face).
        std::vector<uint32_t> a;
        a.reserve(static_cast<size_t>(rows) * n);
        const uint32_t* layer_tiles = raw.data() + static_cast<size_t>(p.acc_base[d]) * 1024;
        for (uint32_t r = 0; r < rows; r++) {
            const size_t in_tile = (r % 32 / 16) * 512 + (r % 16) * 16;  // the row in the left face; the right one is 256 words on
            for (uint32_t j = 0; j < n; j += 32) {
                const uint32_t* left = layer_tiles + (static_cast<size_t>(j / 32) * mt + r / 32) * 1024 + in_tile;
                const uint32_t count = std::min<uint32_t>(32, n - j);
                a.insert(a.end(), left, left + std::min<uint32_t>(16, count));
                if (count > 16) {
                    a.insert(a.end(), left + 256, left + 256 + (count - 16));
                }
            }
        }
        // Their requantization, for a pooling or for the output of the network: the ReLU, then round(acc * 2^ko) with ties to even,
        // on the sign-magnitude words as they are.
        const bool read_on_host = l + 1 == layers_.size() || layers_[l + 1].kind == Kind::MaxPool;
        if (read_on_host) {
            out.resize(a.size());
            const uint32_t sh = ko < 0 ? static_cast<uint32_t>(-ko) : 0, up = ko > 0 ? static_cast<uint32_t>(ko) : 0;
            const uint32_t round = sh != 0 ? (1u << (sh - 1)) - 1 : 0;
            const bool relu = st.relu;
            for (size_t i = 0; i < a.size(); i++) {
                const uint32_t v = a[i], mag = v & 0x7fffffffu;
                const uint32_t q = sh != 0 ? (mag + round + ((mag >> sh) & 1)) >> sh : mag << up;
                out[i] = (v >> 31) != 0 ? (relu ? 0 : -static_cast<int32_t>(q)) : static_cast<int32_t>(q);
            }
        }
        t.acc.push_back(std::move(a));
        e = e_acc + ko;
        d++;
    }
    (void)L;
    t.output.resize(out.size());
    std::transform(out.begin(), out.end(), t.output.begin(), [](int32_t v) { return static_cast<uint8_t>(v < 0 ? 0x80 | static_cast<uint32_t>(-v) : static_cast<uint32_t>(v)); });
    t.output_exponent = static_cast<int32_t>(e);
    return t;
}

}  // namespace zkml
