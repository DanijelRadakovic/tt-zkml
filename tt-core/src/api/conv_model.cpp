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
#include "common/activation.hpp"
#include "device/operations/conv_network_execution/execute_conv_network.hpp"
#include "device/operations/network_execution/activation_bank.hpp"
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

// A float as a bf16 device has it: rounded to the 16 upper bits, half to even (the model and the input of a bf16 model).
float round_bf16(float v) {
    const uint32_t b = bits_of(v);
    const uint32_t r = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
    float out;
    std::memcpy(&out, &r, sizeof out);
    return out;
}

zkml::prim::Activation to_prim(Activation a) { return static_cast<zkml::prim::Activation>(static_cast<uint32_t>(a)); }

uint32_t sign_magnitude(int32_t v) { return v < 0 ? 0x80000000u | static_cast<uint32_t>(-static_cast<int64_t>(v)) : static_cast<uint32_t>(v); }

// The largest k with absmax * 2^k <= 127: the exponent of the scaler the device chooses for a tensor (`bits`: of its absmax, not 0).
int32_t scaler_exponent(uint32_t absmax_bits) {
    float absmax;
    std::memcpy(&absmax, &absmax_bits, sizeof absmax);
    int32_t k = net::zero_tensor_exponent;
    while (std::ldexp(static_cast<double>(absmax), k) > 127.0) {
        k--;
    }
    return k;
}

uint8_t quantized_byte(float v, int32_t k) {
    const int32_t q = net::quantize_float_bits(bits_of(v), k);
    return static_cast<uint8_t>(q < 0 ? 0x80 | static_cast<uint32_t>(-q) : static_cast<uint32_t>(q));
}

// Words as a tile of the device has them (four faces of 16 x 16: the rows 0..15 of the columns 0..15, of the columns 16..31, then
// the rows 16..31) into the row-major tensor `[32 tiles, 32]` that `from_vector` takes: word `i` of tile `tile`.
void put_word(std::vector<uint32_t>& rows, size_t tile, uint32_t i, uint32_t v) {
    const uint32_t face = i / 256, r = (i % 256) / 16, c = i % 16;
    rows[(tile * 32 + (face / 2) * 16 + r) * 32 + (face % 2) * 16 + c] = v;
}

}  // namespace

// A layer of the device: a layer of the model that is not a pooling, as a convolution of the feature map it reads (a fully
// connected layer: a 1 x 1 window on a 1 x 1 map whose channels are its features; one on a feature map: a window of the whole map).
struct ConvModel::Stage {
    uint32_t layer = 0;                      // of the model
    int32_t src = -1;                        // the layer of the model whose output it reads (-1: the input of the network)
    int32_t skip = -1;                       // the layer of the model whose output it adds (-1: none)
    uint32_t h = 0, w = 0, c = 0;            // the map it reads, per image
    uint32_t kh = 1, kw = 1, stride = 1, pad = 0;
    uint32_t oh = 1, ow = 1, n = 0;          // its output map
    bool relu = false, pool_after = false, depthwise = false;
    Activation activation = Activation::None;  // of the layer; `relu`: it is the ReLU (exact, on the accumulators)
    float slope = 0.0f;
    uint32_t k_tiles = 0;                    // tile columns of its input on the device
    uint32_t nt = 1;                         // tile columns of a core
    int32_t kexp = 0;                        // the exponent of the scaler of its weights
    std::vector<uint32_t> bias_bits;         // of its bias, as the device has it
    ttnn::Tensor weights, bias;
};

struct ConvModel::Plan {
    Op::operation_attributes_t attributes;
    ttnn::Tensor g, tables, store;
    std::vector<uint32_t> mt;        // per stage: its tile rows
    std::vector<uint32_t> acc_base;  // per stage: its first tile in the tensor of the accumulators
    uint32_t x_rows = 0, x_cols = 0; // of the input of stage 0 (the host's matrix of windows), in elements
};

ConvModel::~ConvModel() = default;

ConvModel::ConvModel(Device& device, std::vector<ConvLayerSpec> layers, DataType dtype) : mesh_(device.mesh()), layers_(std::move(layers)) {
    // (a bf16 model: its floats are rounded to bf16 on the host, where the weights and the input are quantized anyway)
    bf16_ = dtype != DataType::Float32;
    if (layers_.empty() || layers_.size() > net::max_layers || layers_.size() > 250) {
        throw ConvUnsupported("1 to 250 layers");
    }
    for (uint32_t l = 0; l < layers_.size(); l++) {
        const auto& s = layers_[l];
        const auto bad = [&](const char* what) { throw std::invalid_argument("layer " + std::to_string(l) + ": " + what); };
        int32_t src = static_cast<int32_t>(l) - 1;
        if (s.input_from != no_skip) {
            if (s.input_from < 0 || s.input_from + 1 >= static_cast<int32_t>(l)) {
                bad("it reads the output of an earlier layer that is not the one in front of it");
            }
            src = s.input_from;
        }
        const std::array<uint32_t, 3> in = src < 0 ? std::array<uint32_t, 3>{s.h, s.w, s.c} : dims_[src];
        if (s.kind == Kind::MaxPool) {
            // (the writer of a core pools the output of the layer of the device in front, values without a sign)
            if (l == 0 || s.input_from != no_skip || l + 1 == layers_.size() || layers_[l - 1].kind == Kind::MaxPool) {
                throw ConvUnsupported("a max pooling follows a layer that is not a pooling and is followed by a layer");
            }
            if (s.h != in[0] || s.w != in[1] || s.c != in[2] || s.h < 2 || s.w < 2 || s.skip_from != no_skip) {
                bad("a max pooling of the map the layer in front gives");
            }
            stages_.back().pool_after = true;
            dims_.push_back({s.h / 2, s.w / 2, s.c});
            scale_.push_back(scale_[l - 1]);
            continue;
        }
        Stage st;
        st.layer = l;
        st.src = src;
        if (static_cast<uint32_t>(s.activation) > static_cast<uint32_t>(Activation::Pow5)) {
            bad("unknown activation");
        }
        if (s.activation == Activation::LeakyReLU && !zkml::activation::valid_slope(s.leaky_slope)) {
            bad("the slope of a leaky ReLU must be in [0, 1]");
        }
        if (s.activation == Activation::Softmax && (l + 1 != layers_.size() || s.out_features > zkml::activation::softmax_max_features)) {
            throw ConvUnsupported("a softmax is the activation of the last layer, of at most 1024 features");
        }
        st.activation = s.activation;
        st.slope = s.leaky_slope;
        st.relu = s.activation == Activation::ReLU;
        st.n = s.out_features;
        if (s.kind == Kind::Conv) {
            st.h = s.h, st.w = s.w, st.c = s.c, st.kh = s.kh, st.kw = s.kw, st.stride = s.stride, st.pad = s.pad;
            st.depthwise = s.depthwise;
            if (st.depthwise && src < 0) {
                throw ConvUnsupported("a depthwise convolution as the first layer");
            }
        } else if (s.kind == Kind::Flat) {
            st.h = s.h, st.w = s.w, st.c = s.c, st.kh = s.h, st.kw = s.w;
        } else {
            st.h = 1, st.w = 1, st.c = s.in_features;
        }
        if (src >= 0 && (st.h != in[0] || st.w != in[1] || st.c != in[2])) {
            bad("it does not read what its source gives");
        }
        if (st.stride == 0 || st.kh == 0 || st.kw == 0 || st.c == 0 || st.n == 0 || st.pad >= st.kh || st.pad >= st.kw || st.kh > st.h + 2 * st.pad ||
            st.kw > st.w + 2 * st.pad || s.in_features != (st.depthwise ? 1 : st.c) * st.kh * st.kw || (st.depthwise && st.n != st.c)) {
            bad("not a layer");
        }
        if (st.kh * st.kw > 255) {
            throw ConvUnsupported("a window of more than 255 positions");
        }
        st.oh = (st.h + 2 * st.pad - st.kh) / st.stride + 1;
        st.ow = (st.w + 2 * st.pad - st.kw) / st.stride + 1;
        if (s.skip_from != no_skip) {
            if (s.kind == Kind::Flat || s.skip_from < 0 || s.skip_from >= static_cast<int32_t>(l)) {
                bad("a skip connection of a convolution or a fully connected layer comes from an earlier layer");
            }
            if (dims_[s.skip_from] != std::array<uint32_t, 3>{st.oh, st.ow, st.n}) {
                bad("its skip connection adds a tensor of other positions or channels");
            }
            st.skip = s.skip_from;
        }
        // a layer that reads the input of the network reads the host's matrix of windows (its features in the order of the model);
        // every other one has a block of whole tiles of channels per position of its window
        st.k_tiles = src < 0 ? tiles(s.in_features) : st.kh * st.kw * tiles(st.c);
        dims_.push_back({st.oh, st.ow, st.n});
        scale_.push_back(1 + static_cast<uint32_t>(stages_.size()));
        cores_ = std::max(cores_, tiles(st.n));
        stages_.push_back(std::move(st));
    }
    // The tables of the table activations, as execute_network has them (activation_bank.hpp), for the layers the cores activate:
    // every one but the last, whose output the host computes from its accumulators.
    {
        std::vector<zkml::prim::Activation> acts;
        std::vector<float> slopes;
        for (uint32_t d = 0; d < stages_.size(); d++) {
            acts.push_back(d + 1 == stages_.size() ? zkml::prim::Activation::None : to_prim(stages_[d].activation));
            slopes.push_back(stages_[d].slope);
        }
        lut_tiles_ = zkml::prim::LutLayout::make(acts).tiles();
        if (lut_tiles_ != 0) {
            lut_ = std::make_shared<ttnn::Tensor>(ttnn::Tensor::from_vector(
                zkml::prim::activation_bank_values(acts, slopes), tile_spec(lut_tiles_ * 32, 32, tt::tt_metal::DataType::UINT8), mesh_.get()));
        }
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

void ConvModel::load_parameters(const std::vector<std::vector<float>>& given_weights, const std::vector<std::vector<float>>& given_biases) {
    // (a bf16 model: the floats as a bf16 device has them)
    std::vector<std::vector<float>> rounded_weights, rounded_biases;
    if (bf16_) {
        rounded_weights = given_weights;
        rounded_biases = given_biases;
        for (auto* tensors : {&rounded_weights, &rounded_biases}) {
            for (auto& t : *tensors) {
                std::transform(t.begin(), t.end(), t.begin(), round_bf16);
            }
        }
    }
    const auto& weights = bf16_ ? rounded_weights : given_weights;
    const auto& biases = bf16_ ? rounded_biases : given_biases;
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
            if (st.depthwise) {
                // feature i is a position of the window; output channel j reads it in its own channel only
                for (uint32_t j = 0; j < n; j++) {
                    const int32_t v = net::quantize_float_bits(bits_of(w[static_cast<size_t>(i) * n + j]), kexp);
                    q[static_cast<size_t>(i * ct * 32 + j) * cols + j] = static_cast<uint8_t>(v < 0 ? 0x80 | static_cast<uint32_t>(-v) : static_cast<uint32_t>(v));
                }
                continue;
            }
            uint32_t row = i;
            if (st.src >= 0) {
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
    if (images == 0) {
        throw std::invalid_argument("forward: no images");
    }
    auto p = std::make_unique<Plan>();
    const uint32_t L = static_cast<uint32_t>(stages_.size());
    // ---- the store: the output of every layer of the model but the last, a tile per 32 rows and 32 channels, column-major ----
    std::vector<uint32_t> store_first(layers_.size(), 0), store_mt(layers_.size(), 0);
    uint64_t store_tiles = 0;
    for (uint32_t l = 0; l + 1 < layers_.size(); l++) {
        const uint64_t rows = static_cast<uint64_t>(images) * dims_[l][0] * dims_[l][1];
        if (rows > 4095ull * 32) {
            throw ConvUnsupported("more than 131,040 positions in a layer");
        }
        store_first[l] = static_cast<uint32_t>(store_tiles);
        store_mt[l] = tiles(static_cast<uint32_t>(rows));
        store_tiles += static_cast<uint64_t>(store_mt[l]) * tiles(dims_[l][2]);
    }
    if (store_tiles > (1u << 22)) {
        throw ConvUnsupported("more than 4 GB of outputs");
    }
    // ---- per stage: what every tile row of its input reads ----
    std::map<std::array<uint8_t, 1024>, uint32_t> bank;  // the selection tiles, by their content
    std::vector<uint8_t> bank_bytes;
    const auto selection = [&](const std::array<uint8_t, 1024>& tile) {
        auto [it, fresh] = bank.try_emplace(tile, static_cast<uint32_t>(bank.size()));
        if (fresh) {
            bank_bytes.insert(bank_bytes.end(), tile.begin(), tile.end());
        }
        return it->second;
    };
    std::array<uint8_t, 1024> zeros{}, identity{};
    for (uint32_t i = 0; i < 32; i++) {
        identity[i * 32 + i] = 1;
    }
    struct Gather {
        uint32_t mt = 0, taps = 1, ct = 0, S = 1, src_mt = 0;
        // for (position of the window, tile row): the source tile rows it reads, with their selection tiles
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> reads;
        uint32_t bm = 0, nc = 0;  // the tile rows of a band, the tile columns of a chunk
        uint32_t window(uint32_t m0, uint32_t rows, uint32_t* first = nullptr) const {
            uint32_t lo = UINT32_MAX, hi = 0;
            for (uint32_t tap = 0; tap < taps; tap++) {
                for (uint32_t m = m0; m < m0 + rows; m++) {
                    for (const auto& [s, g] : reads[tap * mt + m]) {
                        lo = std::min(lo, s);
                        hi = std::max(hi, s);
                    }
                }
            }
            if (first != nullptr) {
                *first = lo;
            }
            return hi - lo + 1;
        }
    };
    std::vector<Gather> gathers(L);
    uint32_t acc_tiles = 0;
    for (uint32_t d = 0; d < L; d++) {
        const auto& st = stages_[d];
        auto& ga = gathers[d];
        const uint32_t rows = images * st.oh * st.ow;
        ga.mt = tiles(rows);
        p->mt.push_back(ga.mt);
        p->acc_base.push_back(acc_tiles);
        acc_tiles += ga.mt * tiles(st.n);
        const uint32_t zero_tile = selection(zeros);
        if (st.src < 0) {
            // the host's matrix of windows: tile row m of the input is tile row m of x
            ga.taps = 1;
            ga.ct = st.k_tiles;
            ga.src_mt = ga.mt;
            const uint32_t same = selection(identity);
            for (uint32_t m = 0; m < ga.mt; m++) {
                ga.reads.push_back({{m, same}});
            }
        } else {
            // Row r of the input is the window of output position r (the rows that fill up the last tile: of the last position,
            // so that they change no maximum and read what the last band reads anyway); its value at the position (ky, kx) of
            // the window and channel ci is row q of the source, the position of the map the window covers there, or 0 in the
            // padding.
            ga.taps = st.kh * st.kw;
            ga.ct = tiles(st.c);
            ga.src_mt = store_mt[st.src];
            ga.reads.resize(static_cast<size_t>(ga.taps) * ga.mt);
            for (uint32_t tap = 0; tap < ga.taps; tap++) {
                const uint32_t ky = tap / st.kw, kx = tap % st.kw;
                for (uint32_t m = 0; m < ga.mt; m++) {
                    std::map<uint32_t, std::array<uint8_t, 1024>> sel;  // by the tile row of the source
                    for (uint32_t i = 0; i < 32; i++) {
                        const uint32_t r = std::min(m * 32 + i, rows - 1);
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
                    auto& list = ga.reads[tap * ga.mt + m];
                    for (const auto& [src, tile] : sel) {
                        list.emplace_back(src, selection(tile));
                    }
                    ga.S = std::max<uint32_t>(ga.S, static_cast<uint32_t>(list.size()));
                }
            }
            // A tile whose windows are all in the padding is `0 @ (a tile it may read)`: the matrix unit marks a tile it has not
            // written as empty, it does not clear it. The tile row it names is one its neighbours read, so the piece of the
            // source a band fetches does not grow.
            for (uint32_t tap = 0; tap < ga.taps; tap++) {
                for (uint32_t m = 0; m < ga.mt; m++) {
                    auto& list = ga.reads[tap * ga.mt + m];
                    if (list.empty()) {
                        uint32_t near = 0;
                        for (uint32_t other = 0; other < ga.taps; other++) {
                            if (!ga.reads[other * ga.mt + m].empty() && ga.reads[other * ga.mt + m].front().second != zero_tile) {
                                near = ga.reads[other * ga.mt + m].front().first;
                                break;
                            }
                        }
                        list.emplace_back(near, zero_tile);
                    }
                }
            }
        }
        if (ga.S > 15 || ga.src_mt > 0xffff) {
            throw ConvUnsupported("a window that reads more than 15 tile rows of its source");
        }
        ga.bm = ga.mt;
        ga.nc = st.nt;
    }
    if (bank.size() > 0xfffff) {
        throw ConvUnsupported("too many selection tiles");
    }
    // ---- the pieces: bands of tile rows and chunks of tile columns that fit the L1 of a core ----
    std::vector<uint32_t> size(Op::sizes, 0);
    const auto table_pages = [&](const Gather& ga) { return (cv::table_first + ga.taps * ga.bm * ga.S + 1023) / 1024; };
    const auto prev_tiles = [&](const Gather& ga) {
        uint32_t most = 0;
        for (uint32_t m0 = 0; m0 < ga.mt; m0 += ga.bm) {
            most = std::max(most, ga.window(m0, std::min(ga.bm, ga.mt - m0)) * ga.ct);
        }
        return most;
    };
    for (;;) {
        std::fill(size.begin(), size.end(), 0);
        size[Op::cores] = cores_;
        size[Op::layers] = L;
        size[Op::g_tiles] = static_cast<uint32_t>(bank.size());
        size[Op::acc_tiles] = acc_tiles;
        size[Op::lut_tiles] = lut_tiles_;
        uint32_t worst = 0;
        uint64_t worst_load = 0;
        for (uint32_t d = 0; d < L; d++) {
            const auto& st = stages_[d];
            const auto& ga = gathers[d];
            const uint32_t prev = prev_tiles(ga), act = ga.bm * st.k_tiles, qw = st.k_tiles * ga.nc, skip = st.skip >= 0 ? ga.bm * ga.nc : 0;
            size[Op::cap_prev] = std::max(size[Op::cap_prev], prev);
            size[Op::cap_tab] = std::max(size[Op::cap_tab], table_pages(ga));
            size[Op::cap_qw] = std::max(size[Op::cap_qw], qw);
            size[Op::cap_act] = std::max(size[Op::cap_act], act);
            size[Op::cap_bf] = std::max(size[Op::cap_bf], ga.nc);
            size[Op::cap_skip] = std::max(size[Op::cap_skip], skip);
            // (what the stage could give up: the piece that can still be halved and holds the most)
            const uint64_t by_rows = ga.bm > 1 ? prev + act + skip + 4ull * table_pages(ga) : 0, by_cols = ga.nc > 1 ? qw + skip + 8ull * ga.nc : 0;
            if (std::max(by_rows, by_cols) > worst_load) {
                worst_load = std::max(by_rows, by_cols);
                worst = d;
            }
            if (st.pool_after) {
                // the tile rows of the map that the positions of a pooled tile are made from
                const uint32_t h = st.oh, w = st.ow, ph = h / 2, pw = w / 2, positions = images * ph * pw;
                const auto row_of = [&](uint32_t q, bool end) {
                    const uint32_t b = q / (ph * pw), py = q / pw % ph, px = q % pw;
                    return (b * h + 2 * py + (end ? 1 : 0)) * w + 2 * px + (end ? 1 : 0);
                };
                for (uint32_t q0 = 0; q0 < positions; q0 += 32) {
                    size[Op::cap_pool] = std::max(size[Op::cap_pool], row_of(std::min(q0 + 32, positions) - 1, true) / 32 - row_of(q0, false) / 32 + 1);
                }
            }
        }
        uint64_t bytes = 0;
        for (const auto& cb : Op::circular_buffers(size)) {
            bytes += (static_cast<uint64_t>(cb[1]) * cb[2] + 63) / 64 * 64;
        }
        if (bytes <= 1'350'000) {
            break;
        }
        if (worst_load == 0) {
            throw ConvUnsupported("a layer does not fit the memory of a core in its smallest pieces (" + std::to_string(bytes) + " B)");
        }
        // halve the piece of the stage that holds the most: its bands, or its chunks
        auto& ga = gathers[worst];
        const auto& st = stages_[worst];
        const uint64_t by_rows = ga.bm > 1 ? prev_tiles(ga) + ga.bm * st.k_tiles : 0, by_cols = ga.nc > 1 ? static_cast<uint64_t>(st.k_tiles) * ga.nc : 0;
        if (by_rows >= by_cols) {
            ga.bm = (ga.bm + 1) / 2;
        } else {
            ga.nc = (ga.nc + 1) / 2;
        }
    }
    // ---- the tables: per stage the headers of its bands, then the table of every band ----
    std::vector<std::vector<uint32_t>> table_tiles;  // tiles of 1024 words
    const auto new_tiles = [&](uint32_t n) {
        const uint32_t first = static_cast<uint32_t>(table_tiles.size());
        table_tiles.resize(table_tiles.size() + n, std::vector<uint32_t>(1024, 0));
        return first;
    };
    std::vector<uint32_t> header_first(L);
    for (uint32_t d = 0; d < L; d++) {
        const auto& ga = gathers[d];
        const uint32_t bands = (ga.mt + ga.bm - 1) / ga.bm;
        header_first[d] = new_tiles((bands + cv::headers_per_tile - 1) / cv::headers_per_tile);
        for (uint32_t band = 0; band < bands; band++) {
            const uint32_t m0 = band * ga.bm, rows = std::min(ga.bm, ga.mt - m0);
            uint32_t s0 = 0;
            const uint32_t s_rows = ga.window(m0, rows, &s0);
            const uint32_t words = cv::table_first + ga.taps * rows * ga.S, pages = (words + 1023) / 1024;
            const uint32_t first = new_tiles(pages);
            const auto put = [&](uint32_t i, uint32_t v) { table_tiles[first + i / 1024][i % 1024] = v; };
            put(0, s_rows);
            for (uint32_t tap = 0; tap < ga.taps; tap++) {
                for (uint32_t m = 0; m < rows; m++) {
                    const auto& list = ga.reads[tap * ga.mt + m0 + m];
                    for (uint32_t s = 0; s < ga.S; s++) {
                        // (fewer than S: the rest are the selection tile of zeros, at a tile row the band has)
                        const auto [src, g] = s < list.size() ? list[s] : std::pair<uint32_t, uint32_t>{list.front().first, selection(zeros)};
                        put(cv::table_first + (tap * rows + m) * ga.S + s, cv::table_entry(src - s0, g));
                    }
                }
            }
            auto& header = table_tiles[header_first[d] + band / cv::headers_per_tile];
            const uint32_t at = (band % cv::headers_per_tile) * cv::header_words;
            header[at] = s0, header[at + 1] = s_rows, header[at + 2] = first, header[at + 3] = pages;
        }
    }
    // ---- the arguments of the kernels ----
    auto& a = p->attributes;
    a.compute_args = {L, 0u, 0u};
    for (uint32_t d = 0; d < L; d++) {
        const auto& st = stages_[d];
        const auto& ga = gathers[d];
        const uint32_t real = tiles(st.n), piece = cv::piece_word(ga.bm, ga.nc, ga.S, ga.nc == st.nt);
        a.compute_args.insert(
            a.compute_args.end(),
            {cv::layer_word(ga.mt, st.k_tiles, st.nt, st.relu), static_cast<uint32_t>(st.kexp), piece, cv::window_word(ga.taps, ga.ct),
             cv::scale_word(st.src < 0 ? 0 : scale_[st.src], st.skip < 0 ? 0 : 1 + scale_[st.skip]),
             // (the activation the cores apply: none for the last layer, whose output the host computes)
             cv::real_word(real, d + 1 == L ? 0u : static_cast<uint32_t>(st.activation))});
        const uint32_t out = st.layer + 1 < layers_.size() ? store_first[st.layer] : 0;
        const uint32_t pool = st.pool_after ? st.layer + 1 : 0;
        a.writer_args.insert(
            a.writer_args.end(),
            {cv::writer_word(ga.mt, st.nt, real, st.pool_after), p->acc_base[d], piece, out, st.oh | (st.ow << 16), images,
             st.pool_after ? store_first[pool] : 0, (st.pool_after ? store_mt[pool] : 0) | (size[Op::cap_pool] << 16)});
        a.reader_args.insert(
            a.reader_args.end(),
            {0u, 0u, cv::reader_word(st.k_tiles, st.nt, cores_ * st.nt), piece, ga.mt, real, p->acc_base[d], st.src < 0 ? 0u : 1u,
             st.src < 0 ? 0u : store_first[st.src], ga.src_mt | (ga.ct << 16), header_first[d], st.skip < 0 ? 0u : 1 + store_first[st.skip]});
    }
    a.size = std::move(size);
    // ---- the tensors of the plan ----
    if (bank_bytes.empty()) {
        bank_bytes.assign(1024, 0);
    }
    p->g = ttnn::Tensor::from_vector(
        bank_bytes, tile_spec(static_cast<uint32_t>(bank_bytes.size() / 32), 32, tt::tt_metal::DataType::UINT8), mesh_.get());
    std::vector<uint32_t> words(table_tiles.size() * 1024);
    for (size_t t = 0; t < table_tiles.size(); t++) {
        for (uint32_t i = 0; i < 1024; i++) {
            put_word(words, t, i, table_tiles[t][i]);
        }
    }
    p->tables = ttnn::Tensor::from_vector(words, tile_spec(static_cast<uint32_t>(table_tiles.size() * 32), 32, tt::tt_metal::DataType::UINT32), mesh_.get());
    p->store = ttnn::create_device_tensor(tile_spec(static_cast<uint32_t>(std::max<uint64_t>(store_tiles, 1) * 32), 32, tt::tt_metal::DataType::UINT8), mesh_.get());
    p->x_rows = gathers[0].mt * 32;
    p->x_cols = stages_[0].k_tiles * 32;
    return *plans_.emplace(images, std::move(p)).first->second;
}

Trace ConvModel::forward(const std::vector<float>& given_x, uint32_t images) {
    std::vector<float> rounded_x;
    if (bf16_) {
        rounded_x.resize(given_x.size());
        std::transform(given_x.begin(), given_x.end(), rounded_x.begin(), round_bf16);
    }
    const std::vector<float>& x = bf16_ ? rounded_x : given_x;
    if (stages_.front().weights.storage_type() != ttnn::StorageType::DEVICE) {
        throw std::logic_error("forward: call load_parameters first");
    }
    const auto& first = stages_.front();
    const auto& l0 = layers_.front();
    const size_t per_image = static_cast<size_t>(first.h) * first.w * first.c;
    if (images == 0 || x.size() != per_image * images) {
        throw std::invalid_argument("forward: x must have " + std::to_string(per_image) + " values per image");
    }
    const Plan& p = plan(images);
    const uint32_t L = static_cast<uint32_t>(stages_.size());

    // The input, quantized as the device quantizes a tensor (the largest scaler 2^kx with absmax * 2^kx <= 127, round half to
    // even), and laid out as the windows of the first layer: a row per output position (the rows that fill up the last tile are
    // copies of the last one).
    uint32_t max_bits = 0;
    for (const float v : x) {
        if (!std::isfinite(v)) {
            throw std::invalid_argument("forward: the input has a value that is not finite");
        }
        max_bits = std::max(max_bits, bits_of(v) & 0x7fffffffu);
    }
    if (max_bits == 0) {
        throw std::runtime_error("forward: the input is all zero (not supported in a model with convolutions)");
    }
    const int32_t kx = scaler_exponent(max_bits);
    // (in DRAM as every output is in the store: a tile per 32 rows and 32 features, column-major, so the tensor is a column of tiles
    // and feature j of row i is element (i % 32, j % 32) of tile (j / 32) * tile rows + i / 32)
    const uint32_t x_mt = p.x_rows / 32;
    std::vector<uint8_t> xw(static_cast<size_t>(p.x_rows) * p.x_cols, 0);
    const auto at = [&](uint32_t i, uint32_t j) -> uint8_t& { return xw[((static_cast<size_t>(j / 32) * x_mt + i / 32) * 32 + i % 32) * 32 + j % 32]; };
    {
        const uint32_t rows = images * first.oh * first.ow;
        for (uint32_t i = 0; i < p.x_rows; i++) {
            const uint32_t r = std::min(i, rows - 1);
            const uint32_t b = r / (first.oh * first.ow), oy = r / first.ow % first.oh, ox = r % first.ow;
            for (uint32_t ky = 0; ky < first.kh; ky++) {
                const uint32_t y = oy * first.stride + ky;
                if (y < first.pad || y >= first.h + first.pad) {
                    continue;
                }
                for (uint32_t kx_ = 0; kx_ < first.kw; kx_++) {
                    const uint32_t xx = ox * first.stride + kx_;
                    if (xx < first.pad || xx >= first.w + first.pad) {
                        continue;
                    }
                    const float* px = x.data() + ((static_cast<size_t>(b) * first.h + y - first.pad) * first.w + xx - first.pad) * first.c;
                    for (uint32_t ci = 0; ci < first.c; ci++) {
                        at(i, (ci * first.kh + ky) * first.kw + kx_) = quantized_byte(px[ci], kx);
                    }
                }
            }
        }
    }
    const ttnn::Tensor tx = ttnn::Tensor::from_vector(xw, tile_spec(static_cast<uint32_t>(xw.size() / 32), 32, tt::tt_metal::DataType::UINT8), mesh_.get());
    std::vector<ttnn::Tensor> weights, biases;
    for (const auto& st : stages_) {
        weights.push_back(st.weights);
        biases.push_back(st.bias);
    }
    auto attributes = p.attributes;
    attributes.input_exponent = kx;
    const auto result = zkml::prim::execute_conv_network(attributes, tx, p.store, p.g, p.tables, weights, biases, lut_tiles_ != 0 ? *lut_ : p.g);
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
    t.scaler_x = std::ldexp(1.0f, kx);
    t.widths.reserve(layers_.size());
    t.acc.reserve(layers_.size());
    int64_t e = kx;
    // the requantized output of the layer in front, a row per position: only where something on the host reads it (a pooling, or
    // the output of the network)
    thread_local std::vector<int32_t> out;
    std::vector<int64_t> scale_e = {e};  // the exponent of the input, then of the output of every stage
    uint32_t d = 0;
    for (uint32_t l = 0; l < layers_.size(); l++) {
        const auto& s = layers_[l];
        t.widths.push_back(s.out_features);
        if (s.kind == Kind::MaxPool) {
            // the pooling of the host, from the output of the layer in front (what the cores did before they sent it on): in the
            // trace its output is where a layer has its accumulators.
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
        // (the layer reads the output of its source, at the scale of that output)
        const int64_t e_acc = scale_e[st.src < 0 ? 0 : scale_[st.src]] + st.kexp;
        for (const uint32_t b : st.bias_bits) {
            if (std::llabs(static_cast<int64_t>(net::quantize_float_bits(b, static_cast<int32_t>(std::clamp<int64_t>(e_acc, -1000, 1000))))) >= (int64_t{1} << net::bias_magnitude_bits)) {
                throw std::runtime_error("forward: the bias of layer " + std::to_string(l) + " is too large for this input: at the scale of the layer's accumulator it must stay below 2^23");
            }
        }
        if (st.skip >= 0 && e_acc - scale_e[scale_[st.skip]] > net::max_skip_shift) {
            throw std::runtime_error("forward: the skip connection of layer " + std::to_string(l) + " is not supported for this input: the added values have the exponent " + std::to_string(scale_e[scale_[st.skip]]) + ", the accumulator " + std::to_string(e_acc) + " (the difference must be at most " + std::to_string(net::max_skip_shift) + ")");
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
            // the activation of the layer on its requantized values, as the cores apply it: the table of the exponent, or the
            // softmax of every row
            const int32_t e_r = static_cast<int32_t>(std::clamp<int64_t>(e_acc + ko, -100000, 100000));
            if (st.activation == Activation::Softmax) {
                for (uint32_t r = 0; r < rows; r++) {
                    const auto o = zkml::activation::softmax_row(&out[static_cast<size_t>(r) * n], n, zkml::activation::softmax_exponent_index(e_r));
                    std::copy(o.begin(), o.end(), out.begin() + static_cast<size_t>(r) * n);
                }
            } else if (const auto lut = zkml::prim::lut_of(to_prim(st.activation))) {
                const uint32_t code = static_cast<uint32_t>(st.activation);
                const uint32_t index = net::activation_table_index(code, e_r, zkml::activation::tables_of(*lut), zkml::activation_tables::E_MIN, false);
                const float param = *lut == zkml::activation::Lut::Pow ? static_cast<float>(zkml::prim::power_of(to_prim(st.activation))) : st.slope;
                const auto table = zkml::activation::table(*lut, index, param);
                for (auto& v : out) {
                    v = table[v + 127];
                }
            }
        }
        t.acc.push_back(std::move(a));
        // the exponent of the output: of the requantized values, or what the activation makes of it
        e = net::activation_output_exponent(static_cast<uint32_t>(st.activation), static_cast<int32_t>(std::clamp<int64_t>(e_acc + ko, -100000, 100000)), false);
        scale_e.push_back(e);
        d++;
    }
    (void)L;
    t.output.resize(out.size());
    std::transform(out.begin(), out.end(), t.output.begin(), [](int32_t v) { return static_cast<uint8_t>(v < 0 ? 0x80 | static_cast<uint32_t>(-v) : static_cast<uint32_t>(v)); });
    t.output_exponent = static_cast<int32_t>(e);
    return t;
}

}  // namespace zkml
