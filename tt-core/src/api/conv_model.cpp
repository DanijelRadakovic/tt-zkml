// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include "api/conv_model.hpp"

#include <thread>
#include <immintrin.h>
#include <sys/resource.h>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <functional>
#include <numeric>
#include <chrono>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <string>

#include <tt-metalium/experimental/pinned_memory.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

#include "device/operations/conv_network_execution/device/conv_layout.hpp"
#include "common/activation.hpp"
#include "device/operations/conv_network_execution/execute_conv_network.hpp"
#include "device/operations/conv_view_execution/device/view_layout.hpp"
#include "device/operations/conv_view_execution/execute_conv_view.hpp"
#include "device/operations/network_execution/activation_bank.hpp"
#include "device/operations/network_execution/device/network_layout.hpp"

namespace zkml {

namespace cv = zkml::network::cv;
namespace net = zkml::network;
using Op = zkml::operations::conv_network_execution::ExecuteConvNetworkOperation;
using VOp = zkml::operations::conv_view_execution::ExecuteConvViewOperation;
namespace vw = zkml::network::vw;
using Kind = ConvLayerSpec::Kind;

namespace {

uint32_t tiles(uint32_t n) { return (n + 31) / 32; }

// Threads that stay: starting 16 threads costs about a millisecond, a pass of a small network is one. `run(n, job)` runs
// `job` on the caller and on `n - 1` of them and returns when all have finished. They only move memory of the host (the
// device is used by the thread that called). One `run` at a time: a second caller at the same moment starts threads of its own.
class Workers {
public:
    static constexpr size_t most = 16;
    static Workers& get() {
        static Workers w;
        return w;
    }
    void run(size_t n, const std::function<void()>& job) {
        std::unique_lock<std::mutex> one(busy_, std::try_to_lock);
        if (!one.owns_lock()) {
            std::vector<std::thread> own;
            for (size_t t = 1; t < n; t++) {
                own.emplace_back(job);
            }
            job();
            for (auto& t : own) {
                t.join();
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lock(m_);
            if (threads_.empty()) {
                const size_t count = std::min<size_t>(most, std::max(1u, std::thread::hardware_concurrency())) - 1;
                for (size_t t = 0; t < count; t++) {
                    threads_.emplace_back([this, t] { work(t); });
                }
            }
            job_ = &job;
            wanted_ = std::min(n - 1, threads_.size());
            pending_ = wanted_;
            generation_++;
        }
        wake_.notify_all();
        job();
        std::unique_lock<std::mutex> lock(m_);
        done_.wait(lock, [this] { return pending_ == 0; });
        job_ = nullptr;
    }
    ~Workers() {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto& t : threads_) {
            t.join();
        }
    }

private:
    void work(size_t index) {
        uint64_t seen = 0;
        for (;;) {
            const std::function<void()>* job = nullptr;
            {
                std::unique_lock<std::mutex> lock(m_);
                wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
                if (stop_) {
                    return;
                }
                seen = generation_;
                if (index >= wanted_) {
                    continue;
                }
                job = job_;
            }
            (*job)();
            {
                std::lock_guard<std::mutex> lock(m_);
                pending_--;
            }
            done_.notify_all();
        }
    }
    std::mutex busy_, m_;
    std::condition_variable wake_, done_;
    std::vector<std::thread> threads_;
    const std::function<void()>* job_ = nullptr;
    size_t wanted_ = 0, pending_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
};

// `f(i)` for every task `i`, on up to 16 threads (the copies of a trace: tens of megabytes of memory that is touched for the
// first time; the poolings and the layout of the input of the host).
template <typename F>
void parallel_tasks(size_t tasks, F&& f, bool worth_threads = true) {
    const size_t threads = worth_threads ? std::min<size_t>({Workers::most, std::max(1u, std::thread::hardware_concurrency()), tasks}) : 1;
    if (threads <= 1) {
        for (size_t i = 0; i < tasks; i++) {
            f(i);
        }
        return;
    }
    std::atomic<size_t> next{0};
    Workers::get().run(threads, [&] {
        for (size_t i = next.fetch_add(1); i < tasks; i = next.fetch_add(1)) {
            f(i);
        }
    });
}

// The rows `row0 .. row1` of the accumulators of a layer, out of the tiles the device has them in, to `to`: every row is its
// 16 words of every face it crosses, one after the other.
struct RowsOfTiles {
    const uint32_t* tiles;  // of the layer: tile (column j, tile row m) is tile `j * mt + m`
    uint32_t mt, n;
    bool view;              // execute_conv_view: output (b, oy, ox) is row `b * raster_rows + oy * raster_width + ox` of the tiles
    uint32_t per, ow, raster_rows, raster_width;
    uint32_t row(uint32_t r0) const {
        if (!view) {
            return r0;
        }
        const uint32_t b = r0 / per, at = r0 % per;
        return b * raster_rows + (at / ow) * raster_width + at % ow;
    }
};

// ... with stores that do not read the destination first (an ordinary store to memory that is not in the cache reads the
// cache line it writes: a third of the traffic of a copy; benchmarked on this machine: 339 MiB on 16 threads in 7.2 ms
// against 10.1). Such a store writes a whole cache line at an address that is a multiple of 64, and the destination is where
// it is: a line is the end of one piece of 16 words and the start of the next. `n` is a multiple of 16.
__attribute__((target("avx512f"))) void stream_rows(const RowsOfTiles& t, uint32_t row0, uint32_t row1, uint32_t* to) {
    if (row0 >= row1) {
        return;
    }
    // the words in front of the first whole line (0: the destination starts on one)
    const uint32_t head = static_cast<uint32_t>((64 - reinterpret_cast<uintptr_t>(to) % 64) % 64 / 4);
    // a line: the words `head ..` of the piece before, then the words `.. head` of this one
    alignas(64) int32_t pick[16];
    for (int32_t i = 0; i < 16; i++) {
        pick[i] = static_cast<int32_t>(head) + i;
    }
    const __m512i index = _mm512_load_si512(pick);
    const __mmask16 first = static_cast<__mmask16>((1u << head) - 1);
    __m512i carry = _mm512_setzero_si512();
    bool started = false;
    const uint32_t n = t.n, mt = t.mt;
    for (uint32_t r0 = row0; r0 < row1; r0++) {
        const uint32_t r = t.row(r0);
        const size_t in_tile = (r % 32 / 16) * 512 + (r % 16) * 16;
        const uint32_t* base = t.tiles + static_cast<size_t>(r / 32) * 1024 + in_tile;
        for (uint32_t j = 0; j < n; j += 16) {
            // (the left faces of the tile of the columns, then the right ones: 256 words on)
            const __m512i piece = _mm512_loadu_si512(base + static_cast<size_t>(j / 32) * mt * 1024 + (j % 32 / 16) * 256);
            if (head == 0) {
                _mm512_stream_si512(reinterpret_cast<__m512i*>(to), piece);
                to += 16;
                continue;
            }
            if (!started) {
                _mm512_mask_storeu_epi32(to, first, piece);
                to += head;
                started = true;
            } else {
                _mm512_stream_si512(reinterpret_cast<__m512i*>(to), _mm512_permutex2var_epi32(carry, index, piece));
                to += 16;
            }
            carry = piece;
        }
    }
    if (head != 0) {
        // the end of the last piece: the words `head ..` of it
        _mm512_mask_storeu_epi32(to, static_cast<__mmask16>((1u << (16 - head)) - 1), _mm512_permutex2var_epi32(carry, index, carry));
    }
    _mm_sfence();
}

long minor_faults() {
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    return u.ru_minflt;
}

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
    // execute_conv_view (`view_`): its attributes, the masks, the map of the input, and per stage the raster of its output
    // rows (the rows of an image and the width: output (b, oy, ox) is row `b * rows + oy * width + ox`)
    VOp::operation_attributes_t view;
    ttnn::Tensor masks;
    std::function<uint64_t(uint32_t, uint32_t, uint32_t)> x_map;  // the byte of the map of the input that position (b, y, x) starts at
    uint32_t x_pages = 0;
    std::vector<std::array<uint32_t, 2>> raster;
    ttnn::Tensor g, tables, store;
    std::vector<uint32_t> mt;        // per stage: its tile rows
    std::vector<uint32_t> acc_base;  // per stage: its first tile in the tensor of the accumulators
    uint32_t x_rows = 0, x_cols = 0; // of the input of stage 0 (the host's matrix of windows), in elements
    // Where the accumulators of a pass are read to: memory of the plan (the size is the plan's) that stays, pinned and mapped
    // to the NoC if the system can do that. The dispatch core of the device then writes the pages into it itself; without, they
    // come through the completion queue of tt-metal and are copied (a third of the speed: benchmarks/device_read).
    struct Landing {
        uint32_t* words = nullptr;
        size_t bytes = 0;
        std::shared_ptr<tt::tt_metal::experimental::PinnedMemory> pin;
        ~Landing() {
            pin.reset();  // (before the memory it maps)
            std::free(words);
        }
    };
    mutable Landing landing;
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
    view_ = view_supported();
    if (const char* given = std::getenv("ZKML_CONV_CORES"); view_ && given != nullptr) {
        view_given_cores_ = static_cast<uint32_t>(std::max(1, std::atoi(given)));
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

// Whether execute_conv_view runs the model: convolutions of any stride, depthwise or not, that read any earlier layer
// (branches), with or without a skip connection, max poolings behind convolutions, fully connected layers; any activation.
// The other models run as execute_conv_network. ZKML_CONV_OLD: that one always.
bool ConvModel::view_supported() const {
    if (std::getenv("ZKML_CONV_OLD") != nullptr) {
        return false;
    }
    for (uint32_t d = 0; d < stages_.size(); d++) {
        const auto& st = stages_[d];
        const auto& s = layers_[st.layer];
        if (st.stride > 255) {
            return false;
        }
        // (the map a skip connection adds is one of the store: every layer but the last writes one)
        if (st.skip >= 0 && static_cast<uint32_t>(st.skip) + 1 >= layers_.size()) {
            return false;
        }
        if (st.pool_after && s.kind != Kind::Conv) {
            return false;
        }
        const uint32_t cb = 32 * tiles(st.c), kt = st.kh * st.kw * (st.depthwise ? 1 : tiles(st.c));
        // (a fully connected layer reads an image as one row: the bytes from one image to the next are the stride of the unpacker)
        const uint64_t stride = s.kind == Kind::Conv ? static_cast<uint64_t>(st.stride) * cb : static_cast<uint64_t>(st.h) * st.w * cb;
        if (stride > 65520 || kt > 800 || tiles(st.c) > 4095 || tiles(st.n) > 2047) {
            return false;
        }
    }
    return true;
}

// The plan of execute_conv_view for `images` images (view_layout.hpp): the maps, the number of cores, the grid of every layer,
// the pieces that fit the memory of a core, the masks, the arguments of the kernels.
//
// The cores are chosen here, for this model and this number of images: every number of cores the card has that is a grid for
// the mailbox (rows x columns, both at most 16) is laid out, its time is estimated from the tiles and the products the busiest
// core of every layer has, and the fewest cores within 3 % of the best estimate are taken (ZKML_CONV_CORES: that many, at
// most). The constants of the estimate are measured ones (benchmarks/results/vgg16_cpu_vs_device.md).
void ConvModel::plan_view(uint32_t images, Plan& p) {
    // A map (view_layout.hpp): `s` planes (the stride of the convolution that reads it), `rpi` the rows of an image in a plane,
    // `plane` the rows of a plane (s > 1), `rows` all its rows.
    struct Map {
        uint32_t h = 0, w = 0, pad = 0, pw = 0, rpi = 0, cb = 0, first = 0, s = 1, plane = 0;
        uint64_t rows = 0;
        uint64_t row(uint32_t b, uint32_t Y, uint32_t X) const { return s == 1 ? static_cast<uint64_t>(b) * rpi + Y * pw + X : static_cast<uint64_t>(Y % s) * plane + static_cast<uint64_t>(b) * rpi + (Y / s) * pw + X; }
    };
    const uint32_t L = static_cast<uint32_t>(stages_.size()), B = images;
    // The map of h x w positions of c channels that the layers `readers` read (view_layout.hpp, "branches"): the padding of the
    // convolution among them that has the most; in planes if all of them are convolutions with one stride > 1 (`plain`: something
    // else reads it too, a pooling or a skip connection); else one plane, the lines of an image a multiple of their strides.
    const auto make = [&](uint32_t h, uint32_t w, uint32_t c, const std::vector<uint32_t>& readers, bool plain) {
        Map m;
        m.h = h, m.w = w, m.cb = 32 * tiles(c);
        uint32_t stride = 0, lines = 1;  // (stride: the one all have; 1: not all the same, or not all convolutions)
        for (const uint32_t r : readers) {
            const auto& y = layers_[r];
            const bool conv = y.kind == Kind::Conv;
            m.pad = std::max(m.pad, conv ? y.pad : 0u);
            stride = !conv || plain || (stride != 0 && stride != y.stride) ? 1 : y.stride;
            lines = conv ? std::lcm(lines, y.stride) : lines;
            plain = plain || stride == 1;
        }
        m.s = std::max<uint32_t>(stride, 1);
        if (m.s > 1) {
            m.pw = (w + 2 * m.pad + m.s - 1) / m.s * m.s;
            m.rpi = (h + 2 * m.pad + m.s - 1) / m.s * m.pw;
        } else {
            m.pw = w + 2 * m.pad;
            m.rpi = (h + 2 * m.pad + lines - 1) / lines * lines * m.pw;
        }
        const uint64_t plane = (static_cast<uint64_t>(B) * m.rpi + 31) / 32 * 32;
        m.rows = m.s == 1 ? static_cast<uint64_t>(B) * m.rpi : m.s * plane;
        if (m.rows * m.cb >= (1ull << 31)) {
            throw ConvUnsupported("a layer with too many positions for the arguments of the kernels");
        }
        m.plane = m.s == 1 ? 0u : static_cast<uint32_t>(plane);
        return m;
    };
    // its pages, with the rows of zeros behind it that the windows of its last positions read
    const auto pages_of = [&](const Map& m, const std::vector<uint32_t>& readers) {
        uint32_t slack = 0;
        for (const uint32_t r : readers) {
            if (const auto& y = layers_[r]; y.kind == Kind::Conv) {
                const uint32_t inset = m.pad - y.pad;
                slack = std::max(slack, ((y.kh - 1 + inset) / m.s) * m.pw + y.kw + inset);
            }
        }
        return static_cast<uint32_t>((m.rows + slack) * m.cb / 1024 + 2);
    };
    // what reads the output of a layer: the layer behind it unless that one reads another, and the layers that name it
    std::vector<std::vector<uint32_t>> readers(layers_.size());
    std::vector<bool> plain(layers_.size(), false);
    for (uint32_t l = 0; l < layers_.size(); l++) {
        const auto& y = layers_[l];
        if (y.kind == Kind::MaxPool) {
            plain[l - 1] = true;
        } else if (y.input_from != no_skip) {
            readers[y.input_from].push_back(l);
        } else if (l > 0) {
            readers[l - 1].push_back(l);
        }
        if (y.skip_from != no_skip) {
            plain[y.skip_from] = true;
        }
    }
    const auto& st0 = stages_.front();
    Map input = make(st0.h, st0.w, st0.c, {0u}, false);
    p.x_map = [input](uint32_t b, uint32_t y, uint32_t xx) { return input.row(b, y + input.pad, xx + input.pad) * input.cb; };
    p.x_pages = pages_of(input, {0u});
    std::vector<Map> maps(layers_.size());
    uint32_t store_pages = 0;
    for (uint32_t l = 0; l + 1 < layers_.size(); l++) {
        maps[l] = make(dims_[l][0], dims_[l][1], dims_[l][2], readers[l], plain[l]);
        maps[l].first = store_pages;
        store_pages += pages_of(maps[l], readers[l]);
    }
    store_pages = std::max<uint32_t>(store_pages, 1);

    struct Geo {
        const Map* map = nullptr;
        uint32_t S = 1, base = 0, rows = 0, Mt = 0, last_rows = 32, Nt = 0, ct = 0, Kt = 0, R = 1, C = 1, nc = 1, chunk = 1, bm = 1, s_cb = 0, tail = 0, off = 0;
        uint32_t seg = 1;    // the pages of a plane in a band
        uint32_t inset = 0;  // the padding of the map that the layer does not have
    };
    std::vector<Geo> base_geo(L);
    p.raster.assign(L, {1, 1});
    p.mt.assign(L, 0);
    p.acc_base.assign(L, 0);
    std::vector<uint32_t> mask_first(L, 0);
    uint64_t acc_tiles = 0, mask_tiles = 0;
    for (uint32_t d = 0; d < L; d++) {
        const auto& st = stages_[d];
        const bool conv = layers_[st.layer].kind == Kind::Conv;
        Geo& g = base_geo[d];
        g.map = st.src < 0 ? &input : &maps[st.src];
        const Map& m = *g.map;
        // (a convolution: output row j reads from row s * j of the map, or of a plane, on; its raster has pw / s rows a line
        // if the map is in planes, pw otherwise)
        g.inset = conv ? m.pad - st.pad : 0u;
        g.S = conv ? st.stride : m.rpi;
        if (g.inset > 127) {
            throw ConvUnsupported("a map with far more padding than a layer that reads it");
        }
        g.base = conv ? 0 : m.pad * m.pw + m.pad;
        g.rows = conv ? B * (m.rpi / st.stride) : B;
        if (conv) {
            p.raster[d] = {m.rpi / st.stride, m.pw / m.s};
        }
        g.Mt = tiles(g.rows);
        g.last_rows = g.rows - 32 * (g.Mt - 1);
        g.Nt = tiles(st.n);
        g.ct = m.cb / 32;
        g.Kt = st.kh * st.kw * (st.depthwise ? 1 : g.ct);
        g.s_cb = g.S * m.cb;
        g.tail = (((st.kh - 1 + g.inset) / m.s) * m.pw + st.kw + g.inset) * m.cb;
        g.off = static_cast<uint32_t>(static_cast<uint64_t>(g.base) * m.cb % 1024);
        if (g.Mt > 65535 || g.Kt > 65535 || static_cast<uint64_t>(g.rows) * g.S * m.cb >= (1ull << 32)) {
            throw ConvUnsupported("a layer with too many positions for the arguments of the kernels");
        }
        p.mt[d] = g.Mt;
        p.acc_base[d] = static_cast<uint32_t>(acc_tiles);
        acc_tiles += static_cast<uint64_t>(g.Mt) * g.Nt;
        mask_first[d] = static_cast<uint32_t>(mask_tiles);
        mask_tiles += g.Mt;
    }
    if (acc_tiles >= (1ull << 31) || mask_tiles >= (1ull << 31)) {
        throw ConvUnsupported("too many accumulators");
    }
    // The raster of the output rows of a layer with a skip connection, and the row of the map it adds that an output row adds
    // (view_reader.cpp, `skip_row`): the first output at or behind a row, the last one at or in front of it.
    struct Raster {
        uint32_t pw = 1, rpi = 1, oh = 1, ow = 1, images = 0;
        const Map* skip = nullptr;
        uint64_t row_of(uint64_t b, uint32_t oy, uint32_t ox) const { return b * skip->rpi + (oy + skip->pad) * skip->pw + ox + skip->pad; }
        uint64_t first_from(uint64_t i) const {  // (~0: none)
            uint64_t b = i / rpi;
            uint32_t oy = static_cast<uint32_t>(i % rpi) / pw, ox = static_cast<uint32_t>(i % rpi) % pw;
            if (ox >= ow) {
                oy++, ox = 0;
            }
            if (oy >= oh) {
                b++, oy = 0, ox = 0;
            }
            return b < images ? row_of(b, oy, ox) : ~0ull;
        }
        uint64_t last_to(uint64_t i) const {
            const uint64_t b = std::min<uint64_t>(i / rpi, images - 1);
            uint32_t oy = static_cast<uint32_t>(i % rpi) / pw, ox = static_cast<uint32_t>(i % rpi) % pw;
            if (b < i / rpi || oy >= oh) {
                oy = oh - 1, ox = ow - 1;
            } else if (ox >= ow) {
                ox = ow - 1;
            }
            return row_of(b, oy, ox);
        }
    };
    std::vector<Raster> raster_of(L);
    for (uint32_t d = 0; d < L; d++) {
        const auto& st = stages_[d];
        raster_of[d] = {p.raster[d][1], p.raster[d][0], st.oh, st.ow, B, st.skip < 0 ? nullptr : &maps[st.skip]};
    }

    // ---- the layout for `N` cores: the grid of every layer, its chunks, its bands, the sizes of the buffers ----
    struct Layout {
        std::vector<Geo> geo;
        std::vector<uint32_t> size;
        double estimate = 0;  // seconds
    };
    const auto lay = [&](uint32_t N, uint32_t mail_cols) {
        Layout y;
        y.geo = base_geo;
        auto& geo = y.geo;
        for (uint32_t d = 0; d < L; d++) {
            Geo& g = geo[d];
            // the grid: the split of the rows and the columns over the cores that leaves a core the fewest tiles (the fewest
            // columns of cores among those: a row of the map is then written in fewer pieces); at most 32 tile columns a core
            uint64_t best = ~0ull;
            for (uint32_t C = 1; C <= std::min(g.Nt, N); C++) {
                const uint32_t R = std::max<uint32_t>(1, std::min(g.Mt, N / C)), nc = (g.Nt + C - 1) / C;
                const uint64_t work = static_cast<uint64_t>((g.Mt + R - 1) / R) * nc;
                if (nc <= 32 && work < best) {
                    best = work, g.R = R, g.C = C, g.nc = nc;
                }
            }
            if (best == ~0ull) {
                throw ConvUnsupported("a layer with more output channels than the cores can take");
            }
            g.chunk = std::max<uint32_t>(1, std::min<uint32_t>(g.nc, 800 / g.Kt));
            // the time of the layer: that of its busiest core, a cost per accumulator tile (the start value, the sweep, the
            // packing, the trip to DRAM and back, the requantization) and one per product of two tiles, and what a layer
            // costs on any number of cores (the two rounds of the mailbox, the barriers, the parameters)
            const double tiles_core = static_cast<double>(best);
            y.estimate += tiles_core * (view_tile_seconds + g.Kt * view_product_seconds) + view_layer_seconds;
        }
        // the bands: the largest pieces of the maps that leave room for everything else in the L1 of a core
        auto& size = y.size;
        size.assign(VOp::sizes, 0);
        size[VOp::cores] = N;
        size[VOp::mail_cols] = mail_cols;
        size[VOp::layers] = L;
        size[VOp::acc_tiles] = static_cast<uint32_t>(acc_tiles);
        size[VOp::lut_tiles] = lut_tiles_;
        for (uint32_t d = 0; d < L; d++) {
            const auto& st = stages_[d];
            size[VOp::cap_qw] = std::max(size[VOp::cap_qw], geo[d].Kt * geo[d].chunk);
            size[VOp::cap_nc] = std::max(size[VOp::cap_nc], geo[d].nc);
            if (st.pool_after) {
                const uint32_t line = 2 * (st.ow / 2) * 32 * tiles(st.n);
                size[VOp::cap_pin] = std::max(size[VOp::cap_pin], 2 * ((line + 64 + 63) / 64 * 64));
            }
        }
        bool fits = false;
        for (uint32_t budget = 384; budget >= 1 && !fits; budget /= 2) {
            size[VOp::cap_x] = 1;
            size[VOp::cap_sx] = 0;
            for (uint32_t d = 0; d < L; d++) {
                Geo& g = geo[d];
                // (the rows of a band that exist: a layer of fewer than 32 rows reads no more of its map than they need)
                const auto pages = [&](uint32_t bm) { return static_cast<uint32_t>((g.off + static_cast<uint64_t>(std::min(32 * bm, g.rows) - 1) * g.s_cb + g.tail + 1023) / 1024); };
                // a skip connection: the pages of the map it adds between the rows the first and the last output of a band add,
                // the most over the bands of the cores
                const auto skip_pages = [&](uint32_t bm) {
                    const Raster& r = raster_of[d];
                    const uint32_t mtc = (g.Mt + g.R - 1) / g.R;
                    uint64_t most = 1;
                    for (uint32_t m0 = 0; m0 < g.Mt; m0 += mtc) {
                        const uint32_t mt = std::min(mtc, g.Mt - m0);
                        for (uint32_t ma = 0; ma < mt; ma += bm) {
                            const uint64_t i0 = 32ull * (m0 + ma), i1 = std::min<uint64_t>(i0 + 32ull * std::min(bm, mt - ma), g.rows) - 1;
                            const uint64_t lo = r.first_from(i0), hi = r.last_to(i1);
                            if (lo != ~0ull && hi >= lo) {
                                most = std::max(most, ((hi + 1) * r.skip->cb - 1) / 1024 - lo * r.skip->cb / 1024 + 1);
                            }
                        }
                    }
                    return static_cast<uint32_t>(std::min<uint64_t>(most, 1u << 30));
                };
                const bool skip = raster_of[d].skip != nullptr;
                const uint32_t planes = g.map->s;
                g.bm = (g.Mt + g.R - 1) / g.R;
                while (g.bm > 1 && planes * pages(g.bm) + (skip ? skip_pages(g.bm) : 0u) > budget) {
                    g.bm = (g.bm + 1) / 2;
                }
                g.seg = pages(g.bm);
                size[VOp::cap_x] = std::max(size[VOp::cap_x], planes * g.seg);
                if (skip) {
                    size[VOp::cap_sx] = std::max(size[VOp::cap_sx], skip_pages(g.bm));
                }
            }
            uint64_t bytes = 0;
            for (const auto& cb : VOp::circular_buffers(size)) {
                bytes += (static_cast<uint64_t>(cb[1]) * cb[2] + 63) / 64 * 64;
            }
            fits = bytes <= 1'380'000;
        }
        if (!fits) {
            throw ConvUnsupported("a layer does not fit the memory of a core in its smallest pieces");
        }
        if (vw::writer_fixed_args + L * vw::writer_layer_args + 2 * N > net::max_kernel_args || vw::reader_fixed_args + L * vw::reader_layer_args > net::max_kernel_args) {
            throw ConvUnsupported("too many layers for the arguments of the kernels");
        }
        return y;
    };

    // ---- the cores: every grid the card has, laid out and estimated ----
    Layout chosen;
    {
        const auto grid = mesh_->compute_with_storage_grid_size();
        const uint32_t most = std::min<uint32_t>(static_cast<uint32_t>(grid.x * grid.y), view_given_cores_ != 0 ? view_given_cores_ : ~0u);
        // per number of cores, the mail grid nearest to a square (the two rounds of the mailbox are then the shortest)
        std::map<uint32_t, uint32_t> mail_cols_of;
        for (uint32_t gc = 1; gc <= vw::max_mail_group; gc++) {
            for (uint32_t gr = gc; gr <= vw::max_mail_group && gr * gc <= most; gr++) {
                mail_cols_of[gr * gc] = gc;  // (gc ascending: the last one written is the nearest to a square)
            }
        }
        std::vector<Layout> made;
        std::string why = "no cores";
        for (const auto& [n_cores, mail_cols] : mail_cols_of) {
            try {
                made.push_back(lay(n_cores, mail_cols));
            } catch (const ConvUnsupported& e) {
                why = e.what();
            }
        }
        if (made.empty()) {
            throw ConvUnsupported(why);
        }
        if (view_given_cores_ != 0) {
            chosen = made.back();  // the most cores of at most the given number
        } else {
            double best = made.front().estimate;
            for (const auto& y : made) {
                best = std::min(best, y.estimate);
            }
            // (ascending cores: the first within 3 % of the best)
            chosen = *std::find_if(made.begin(), made.end(), [&](const Layout& y) { return y.estimate <= best * 1.03; });
        }
        if (std::getenv("ZKML_CONV_PROFILE") != nullptr) {
            for (const auto& y : made) {
                std::fprintf(stderr, "[conv] plan %u images: %3u cores, estimate %8.3f ms%s\n", B, y.size[VOp::cores], y.estimate * 1e3,
                             y.size[VOp::cores] == chosen.size[VOp::cores] ? "  <- chosen" : "");
            }
        }
    }
    const auto& geo = chosen.geo;
    const auto& size = chosen.size;

    // ---- the masks: per layer and tile row a tile whose rows are 0x7fffffff where the row is an output, 0 elsewhere ----
    {
        std::vector<uint32_t> rows(static_cast<size_t>(mask_tiles) * 1024, 0);
        for (uint32_t d = 0; d < L; d++) {
            const auto& st = stages_[d];
            const bool conv = layers_[st.layer].kind == Kind::Conv;
            for (uint32_t i = 0; i < geo[d].rows; i++) {
                const uint32_t q = i % p.raster[d][0];
                if (!conv || (q / p.raster[d][1] < st.oh && q % p.raster[d][1] < st.ow)) {
                    std::fill_n(rows.begin() + (static_cast<size_t>(mask_first[d]) * 32 + i) * 32, 32, 0x7fffffffu);
                }
            }
        }
        p.masks = ttnn::Tensor::from_vector(rows, tile_spec(static_cast<uint32_t>(mask_tiles) * 32, 32, tt::tt_metal::DataType::UINT32), mesh_.get());
    }
    // ---- the store: the maps, zeros (the program writes the rows that are outputs; the padding stays what it is here) ----
    p.store = ttnn::Tensor::from_vector(std::vector<uint8_t>(static_cast<size_t>(store_pages) * 1024, 0), tile_spec(store_pages * 32, 32, tt::tt_metal::DataType::UINT8), mesh_.get());

    // ---- the arguments ----
    auto& a = p.view;
    a.size = size;
    for (uint32_t d = 0; d < L; d++) {
        const auto& st = stages_[d];
        const Geo& g = geo[d];
        const Map& m = *g.map;
        const bool conv = layers_[st.layer].kind == Kind::Conv, last = d + 1 == L;
        const uint32_t activation = last ? 0u : static_cast<uint32_t>(st.activation);
        a.split.insert(a.split.end(), {g.R, g.C, g.Mt, g.Nt, g.bm, g.last_rows, g.off / 16, st.pool_after ? B * (st.oh / 2) : 0u, g.chunk});
        a.compute_args.insert(
            a.compute_args.end(),
            {vw::geo_word(st.kw, st.kh, g.ct, st.relu), static_cast<uint32_t>(st.kexp), m.pw, vw::row_word(m.cb / 16, g.S),
             cv::scale_word(st.src < 0 ? 0u : scale_[st.src], st.skip < 0 ? 0u : 1 + scale_[st.skip]), cv::real_word(g.Nt, activation), 0u, 0u, g.chunk,
             vw::plane_word(m.s, st.depthwise, g.seg, g.inset)});
        const Map sk = st.skip < 0 ? Map{} : maps[st.skip];
        a.reader_args.insert(
            a.reader_args.end(),
            {0u, 0u, g.Kt | (g.Nt << 16), 0u, 0u, g.bm | (g.chunk << 16), p.acc_base[d], st.src < 0 ? 0u : 1u, st.src < 0 ? 0u : m.first,
             static_cast<uint32_t>(static_cast<uint64_t>(g.base) * m.cb), 32 * g.s_cb, g.tail, mask_first[d], g.Mt, g.last_rows, g.s_cb,
             st.skip < 0 ? 0u : 1 + sk.first, sk.cb, sk.rpi, sk.pw | (sk.pad << 16),
             p.raster[d][1] | (st.oh << 16), p.raster[d][0], st.ow | (B << 16),
             static_cast<uint32_t>(static_cast<uint64_t>(m.plane) * m.cb), m.s | (g.seg << 16)});
        const bool stored = st.layer + 1 < layers_.size();
        const Map out = stored ? maps[st.layer] : Map{};
        const Map pooled = st.pool_after ? maps[st.layer + 1] : Map{};
        a.writer_args.insert(
            a.writer_args.end(),
            {g.Mt | (g.Nt << 16), p.acc_base[d], 0u, 0u, (stored ? vw::flag_store : 0u) | (st.pool_after ? vw::flag_pool : 0u) | (g.chunk << 8),
             p.raster[d][1] | (st.oh << 16), p.raster[d][0], st.ow | (B << 16),
             out.first, out.pw | (out.pad << 16) | (out.s << 24), out.rpi, out.cb,
             pooled.first, pooled.pw | (pooled.pad << 16) | (pooled.s << 24), pooled.rpi, 0u, (st.oh / 2) | ((st.ow / 2) << 16), out.plane, pooled.plane});
    }
    if (B > 65535) {
        throw ConvUnsupported("too many images");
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
        // (execute_conv_view: the tile columns of the layer, and a block of whole tiles of channels per position of the
        // window also for the layer that reads the input)
        const uint32_t cols = view_ ? tiles(n) * 32 : cores_ * st.nt * 32;
        const uint32_t k_tiles = view_ ? taps * (st.depthwise ? 1 : ct) : st.k_tiles;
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
        std::vector<uint8_t> q(static_cast<size_t>(k_tiles) * 32 * cols, 0);
        for (uint32_t i = 0; i < k; i++) {
            if (st.depthwise) {
                // feature i is a position of the window; output channel j reads it in its own channel only
                for (uint32_t j = 0; j < n; j++) {
                    const int32_t v = net::quantize_float_bits(bits_of(w[static_cast<size_t>(i) * n + j]), kexp);
                    // (execute_conv_view: one tile per position and tile column, the weights of its 32 channels on the diagonal)
                    q[static_cast<size_t>(view_ ? i * 32 + j % 32 : i * ct * 32 + j) * cols + j] = static_cast<uint8_t>(v < 0 ? 0x80 | static_cast<uint32_t>(-v) : static_cast<uint32_t>(v));
                }
                continue;
            }
            uint32_t row = i;
            if (st.src >= 0 || view_) {
                const uint32_t ci = i / taps, tap = i % taps;  // feature (ci * kh + ky) * kw + kx
                row = tap * ct * 32 + ci;
            }
            for (uint32_t j = 0; j < n; j++) {
                const int32_t v = net::quantize_float_bits(bits_of(w[static_cast<size_t>(i) * n + j]), kexp);
                q[static_cast<size_t>(row) * cols + j] = static_cast<uint8_t>(v < 0 ? 0x80 | static_cast<uint32_t>(-v) : static_cast<uint32_t>(v));
            }
        }
        st.weights = ttnn::Tensor::from_vector(q, tile_spec(k_tiles * 32, cols, tt::tt_metal::DataType::UINT8), mesh_.get());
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
    if (view_) {
        plan_view(images, *p);
        return *(plans_[images] = std::move(p));
    }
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

std::vector<size_t> ConvModel::trace_sizes(uint32_t images) const {
    std::vector<size_t> sizes;
    for (const auto& d : dims_) {
        sizes.push_back(static_cast<size_t>(images) * d[0] * d[1] * d[2]);
    }
    return sizes;
}

Trace ConvModel::forward(const std::vector<float>& given_x, uint32_t images, const std::vector<uint32_t*>* into) {
    if (into != nullptr && into->size() != layers_.size()) {
        throw std::invalid_argument("forward: a buffer for the accumulators of every layer");
    }
    // ZKML_CONV_PROFILE=1: the time of every step of this call on the host, a line on stderr.
    static const bool profile = std::getenv("ZKML_CONV_PROFILE") != nullptr;
    std::vector<std::pair<const char*, double>> steps;
    auto clock = std::chrono::steady_clock::now();
    // (always: a clock reading per step; `last_timing` has their sums)
    const auto step = [&](const char* name) {
        const auto now = std::chrono::steady_clock::now();
        steps.emplace_back(name, std::chrono::duration<double, std::milli>(now - clock).count());
        clock = now;
    };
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
    // (pieces of the input on the threads, if it is large; a value that is not finite has all the bits of its exponent set)
    const bool large_input = x.size() >= (1u << 17);
    const size_t scan_pieces = large_input ? 64 : 1;
    std::vector<uint32_t> piece_max(scan_pieces, 0);
    parallel_tasks(scan_pieces, [&](size_t i) {
        uint32_t most = 0;
        for (size_t k = x.size() * i / scan_pieces; k < x.size() * (i + 1) / scan_pieces; k++) {
            most = std::max(most, bits_of(x[k]) & 0x7fffffffu);
        }
        piece_max[i] = most;
    }, large_input);
    const uint32_t max_bits = *std::max_element(piece_max.begin(), piece_max.end());
    if (max_bits >= 0x7f800000u) {
        throw std::invalid_argument("forward: the input has a value that is not finite");
    }
    if (max_bits == 0) {
        throw std::runtime_error("forward: the input is all zero (not supported in a model with convolutions)");
    }
    const int32_t kx = scaler_exponent(max_bits);
    std::vector<ttnn::Tensor> weights, biases;
    for (const auto& st : stages_) {
        weights.push_back(st.weights);
        biases.push_back(st.bias);
    }
    // execute_conv_network: the input as the matrix of windows of the first layer
    const auto run_windows = [&]() -> zkml::prim::ConvNetworkResult {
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
        step("input_windows");
        const ttnn::Tensor tx = ttnn::Tensor::from_vector(xw, tile_spec(static_cast<uint32_t>(xw.size() / 32), 32, tt::tt_metal::DataType::UINT8), mesh_.get());
        step("input_upload");
        auto attributes = p.attributes;
        attributes.input_exponent = kx;
        return zkml::prim::execute_conv_network(attributes, tx, p.store, p.g, p.tables, weights, biases, lut_tiles_ != 0 ? *lut_ : p.g);
    };
    // execute_conv_view: the input as its map, a row per position of the padded image and its channels in a row. The bytes
    // of the device are the map itself, in pages of 1024; `from_vector` takes the tiles they are as rows of 32 values (a tile
    // on the device is four faces of 16 x 16).
    const auto run_view = [&]() -> zkml::prim::ConvNetworkResult {
        std::vector<uint8_t> logical(static_cast<size_t>(p.x_pages) * 1024, 0);
        const auto at = [&](size_t byte) -> uint8_t& {
            const size_t tile = byte / 1024, o = byte % 1024, face = o / 256, r = (o % 256) / 16, c = o % 16;
            return logical[(tile * 32 + (face / 2) * 16 + r) * 32 + (face % 2) * 16 + c];
        };
        // (a line of an image is bytes of its own: the lines on the threads)
        parallel_tasks(static_cast<size_t>(images) * first.h, [&](size_t line) {
            const uint32_t b = static_cast<uint32_t>(line / first.h), y = static_cast<uint32_t>(line % first.h);
            for (uint32_t xx = 0; xx < first.w; xx++) {
                const float* px = x.data() + ((static_cast<size_t>(b) * first.h + y) * first.w + xx) * first.c;
                const size_t byte = p.x_map(b, y, xx);
                for (uint32_t ci = 0; ci < first.c; ci++) {
                    at(byte + ci) = quantized_byte(px[ci], kx);
                }
            }
        }, large_input);
        step("input_windows");
        const ttnn::Tensor tx = ttnn::Tensor::from_vector(logical, tile_spec(p.x_pages * 32, 32, tt::tt_metal::DataType::UINT8), mesh_.get());
        step("input_upload");
        auto attributes = p.view;
        attributes.input_exponent = kx;
        return zkml::prim::execute_conv_view(attributes, tx, p.store, p.masks, weights, biases, lut_tiles_ != 0 ? *lut_ : p.masks);
    };
    const auto result = view_ ? run_view() : run_windows();
    step("program_launch");
    const std::vector<float> scalers = result.scalers.to_vector<float>();
    step("program_wait_and_scalers");
    // The accumulators as the device has them: tiles of four faces of 16 x 16 words (the rows 0..15 of the columns 0..15, of the
    // columns 16..31, then the rows 16..31 of the same). One read into a buffer this thread keeps, and from there straight into
    // the trace: no tensor on the host, no second copy.
    {
        const size_t tiles_all = view_ ? p.view.size[VOp::acc_tiles] : p.attributes.size[Op::acc_tiles];
        const auto coord = tt::tt_metal::distributed::MeshCoordinate::zero_coordinate(result.acc.device()->shape().dims());
        auto& landing = p.landing;
        if (landing.words == nullptr) {
            // (once per plan: pinning 48 MiB takes about 2.5 ms. ZKML_CONV_NO_PIN: the ordinary read)
            landing.bytes = tiles_all * 4096;
            landing.words = static_cast<uint32_t*>(std::aligned_alloc(4096, std::max<size_t>(landing.bytes, 4096)));
            if (landing.words == nullptr) {
                throw std::bad_alloc();
            }
            if (std::getenv("ZKML_CONV_NO_PIN") == nullptr && tt::tt_metal::experimental::GetMemoryPinningParameters(*mesh_).can_map_to_noc) {
                try {
                    // (the buffer is the plan's, which outlives the pin: nothing for the host buffer to keep alive)
                    tt::tt_metal::HostBuffer host(ttsl::Span<uint32_t>(landing.words, landing.bytes / 4), tt::tt_metal::MemoryPin(std::make_shared<int>(0)));
                    landing.pin = tt::tt_metal::experimental::PinnedMemory::Create(
                        *mesh_, tt::tt_metal::distributed::MeshCoordinateRangeSet(tt::tt_metal::distributed::MeshCoordinateRange(coord, coord)), host, /*map_to_noc=*/true);
                } catch (const std::exception&) {
                    landing.pin.reset();  // (no pin: the ordinary read)
                }
            }
        }
        const std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> buffer(
            const_cast<tt::tt_metal::distributed::MeshBuffer*>(&result.acc.mesh_buffer()), [](tt::tt_metal::distributed::MeshBuffer*) {});
        if (buffer->size() != tiles_all * 4096 || buffer->page_size() != 4096) {
            throw std::runtime_error("forward: the buffer of the accumulators is not " + std::to_string(tiles_all) + " tiles");
        }
        auto transfer = tt::tt_metal::distributed::ShardDataTransfer{coord}.host_data(landing.words).region(tt::tt_metal::BufferRegion(0, tiles_all * 4096));
        if (landing.pin != nullptr) {
            tt::tt_metal::experimental::ShardDataTransferSetPinnedMemory(transfer, landing.pin);
        }
        result.acc.device()->mesh_command_queue().enqueue_read_shards({transfer}, buffer, /*blocking=*/true);
    }

    step("read_accumulators");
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
    size_t out_size = 0;  // the values of `out` that are the output of the layer in front
    std::vector<int64_t> scale_e = {e};  // the exponent of the input, then of the output of every stage
    // The accumulators of every stage, row by row out of the tiles (16 values of a row are 16 consecutive words of a face):
    // pieces of rows of all the stages, on several threads.
    std::vector<std::vector<uint32_t>> stage_acc(stages_.size());
    const long faults_before = profile ? minor_faults() : 0;  // (the pages the copy touches for the first time)
    std::vector<uint32_t*> stage_to(stages_.size(), nullptr);  // where the accumulators of a stage are: its vector, or the caller's buffer
    size_t trace_words = 0;
    {
        struct Piece {
            uint32_t stage, row0, row1;
        };
        std::vector<Piece> pieces;
        size_t words = 0;
        for (const auto& st : stages_) {
            words += static_cast<size_t>(images) * st.oh * st.ow * st.n;
        }
        const bool large = words >= (1u << 20);  // (threads cost about a millisecond to start: for the trace of a small network, none)
        // (the vectors are made on the threads as well: a vector touches its memory for the first time when it is made)
        // (not if the caller gave the memory: the rows go there)
        if (into == nullptr) {
            parallel_tasks(stages_.size(), [&](size_t sd) { stage_acc[sd].resize(static_cast<size_t>(images) * stages_[sd].oh * stages_[sd].ow * stages_[sd].n); }, large);
        }
        for (uint32_t sd = 0; sd < stages_.size(); sd++) {
            stage_to[sd] = into != nullptr ? (*into)[stages_[sd].layer] : stage_acc[sd].data();
        }
        step("trace_allocate");
        trace_words = words;
        for (uint32_t sd = 0; sd < stages_.size(); sd++) {
            const auto& st = stages_[sd];
            const uint32_t rows = images * st.oh * st.ow;
            const uint32_t step = std::max<uint32_t>(1, (1u << 18) / st.n);  // about a megabyte a piece
            for (uint32_t r = 0; r < rows; r += step) {
                pieces.push_back({sd, r, std::min(rows, r + step)});
            }
        }
        const uint32_t* tiles_read = p.landing.words;
        // (ZKML_CONV_NO_STREAM: the plain copy)
        static const bool stream = __builtin_cpu_supports("avx512f") && std::getenv("ZKML_CONV_NO_STREAM") == nullptr;
        parallel_tasks(pieces.size(), [&, tiles_read](size_t i) {
            const auto& pc = pieces[i];
            const auto& st = stages_[pc.stage];
            const uint32_t n = st.n, mt = p.mt[pc.stage];
            const uint32_t* layer_tiles = tiles_read + static_cast<size_t>(p.acc_base[pc.stage]) * 1024;
            uint32_t* to = stage_to[pc.stage] + static_cast<size_t>(pc.row0) * n;
            if (stream && large && n % 16 == 0) {
                const RowsOfTiles rows{layer_tiles, mt, n, view_, st.oh * st.ow, st.ow, p.raster[pc.stage][0], p.raster[pc.stage][1]};
                stream_rows(rows, pc.row0, pc.row1, to);
                return;
            }
            for (uint32_t r0 = pc.row0; r0 < pc.row1; r0++) {
                // (execute_conv_view: output (b, oy, ox) is a row of the raster the layer computed, which has rows that are no output)
                uint32_t r = r0;
                if (view_) {
                    const uint32_t per = st.oh * st.ow, b = r0 / per, at = r0 % per;
                    r = b * p.raster[pc.stage][0] + (at / st.ow) * p.raster[pc.stage][1] + at % st.ow;
                }
                const size_t in_tile = (r % 32 / 16) * 512 + (r % 16) * 16;  // the row in the left face; the right one is 256 words on
                for (uint32_t j = 0; j < n; j += 32) {
                    const uint32_t* left = layer_tiles + (static_cast<size_t>(j / 32) * mt + r / 32) * 1024 + in_tile;
                    const uint32_t count = std::min<uint32_t>(32, n - j);
                    std::copy(left, left + std::min<uint32_t>(16, count), to);
                    to += std::min<uint32_t>(16, count);
                    if (count > 16) {
                        std::copy(left + 256, left + 256 + (count - 16), to);
                        to += count - 16;
                    }
                }
            }
        }, large);
    }
    step("trace_copy");
    const long faults_copy = profile ? minor_faults() - faults_before : 0;
    // (the parts of the next step, summed over the layers)
    double pool_ms = 0, requant_ms = 0;
    const auto timed = [&](double& sum, auto&& work) {
        if (!profile) {
            work();
            return;
        }
        const auto from = std::chrono::steady_clock::now();
        work();
        sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
    };
    uint32_t d = 0;
    for (uint32_t l = 0; l < layers_.size(); l++) {
        const auto& s = layers_[l];
        t.widths.push_back(s.out_features);
        if (s.kind == Kind::MaxPool) {
            // the pooling of the host, from the output of the layer in front (what the cores did before they sent it on): in the
            // trace its output is where a layer has its accumulators.
            const uint32_t c = s.c, ph = s.h / 2, pw = s.w / 2;
            std::vector<uint32_t> pooled;
            if (into == nullptr) {
                pooled.resize(static_cast<size_t>(images) * ph * pw * c);
            }
            uint32_t* pooled_to = into != nullptr ? (*into)[l] : pooled.data();
            // (a line of the pooled map on a thread; `out` is this thread's buffer: the others get the pointer)
            const int32_t* from = out.data();
            timed(pool_ms, [&] {
            const uint32_t in_h = s.h, in_w = s.w;
            parallel_tasks(static_cast<size_t>(images) * ph, [from, pooled_to, ph, pw, c, in_h, in_w](size_t line) {
                const uint32_t b = static_cast<uint32_t>(line / ph), py = static_cast<uint32_t>(line % ph);
                const int32_t* top = from + (static_cast<size_t>(b) * in_h + 2 * py) * in_w * c;
                const int32_t* bottom = top + static_cast<size_t>(in_w) * c;
                uint32_t* to = pooled_to + line * pw * c;
                for (uint32_t px = 0; px < pw; px++) {
                    const int32_t *a0 = top + 2 * px * c, *a1 = a0 + c, *a2 = bottom + 2 * px * c, *a3 = a2 + c;
                    for (uint32_t ch = 0; ch < c; ch++) {
                        *to++ = sign_magnitude(std::max(std::max(a0[ch], a1[ch]), std::max(a2[ch], a3[ch])));
                    }
                }
            }, static_cast<size_t>(images) * ph * pw * c >= (1u << 18));
            });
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
        const uint32_t* a = stage_to[d];
        const size_t a_size = static_cast<size_t>(rows) * n;
        (void)mt;
        // Their requantization, for a pooling or for the output of the network: the ReLU, then round(acc * 2^ko) with ties to even,
        // on the sign-magnitude words as they are.
        const bool read_on_host = l + 1 == layers_.size() || layers_[l + 1].kind == Kind::MaxPool;
        if (read_on_host) {
            // (the buffer only grows, and stays: making it larger zeroes the new part, megabytes on one thread)
            if (out.size() < a_size) {
                out.resize(a_size);
            }
            out_size = a_size;
            const uint32_t sh = ko < 0 ? static_cast<uint32_t>(-ko) : 0, up = ko > 0 ? static_cast<uint32_t>(ko) : 0;
            const uint32_t round = sh != 0 ? (1u << (sh - 1)) - 1 : 0;
            const bool relu = st.relu;
            int32_t* requantized = out.data();  // (`out` is this thread's buffer)
            const size_t requant_pieces = a_size >= (1u << 18) ? 64 : 1;
            timed(requant_ms, [&] {
            // (everything the loop reads is a copy of its own: through references the compiler has to read it again after every
            // value it writes, and the loop is no vector code then)
            parallel_tasks(requant_pieces, [a, a_size, requant_pieces, sh, up, round, relu, requantized](size_t piece) {
                const size_t end = a_size * (piece + 1) / requant_pieces;
                for (size_t i = a_size * piece / requant_pieces; i < end; i++) {
                    const uint32_t v = a[i], mag = v & 0x7fffffffu;
                    const uint32_t q = sh != 0 ? (mag + round + ((mag >> sh) & 1)) >> sh : mag << up;
                    requantized[i] = (v >> 31) != 0 ? (relu ? 0 : -static_cast<int32_t>(q)) : static_cast<int32_t>(q);
                }
            }, requant_pieces > 1);
            });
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
                for (size_t i = 0; i < out_size; i++) {
                    out[i] = table[out[i] + 127];
                }
            }
        }
        t.acc.push_back(std::move(stage_acc[d]));  // (empty if the caller has them)
        // the exponent of the output: of the requantized values, or what the activation makes of it
        e = net::activation_output_exponent(static_cast<uint32_t>(st.activation), static_cast<int32_t>(std::clamp<int64_t>(e_acc + ko, -100000, 100000)), false);
        scale_e.push_back(e);
        d++;
    }
    (void)L;
    t.output.resize(out_size);
    std::transform(out.begin(), out.begin() + out_size, t.output.begin(), [](int32_t v) { return static_cast<uint8_t>(v < 0 ? 0x80 | static_cast<uint32_t>(-v) : static_cast<uint32_t>(v)); });
    t.output_exponent = static_cast<int32_t>(e);
    step("trace_from_tiles");
    {
        Timing timing;
        for (const auto& [name, ms] : steps) {
            const std::string_view n(name);
            (n.starts_with("input") ? timing.input_ms : n.starts_with("program") ? timing.program_ms : n == "read_accumulators" ? timing.read_ms
             : n == "trace_allocate" || n == "trace_copy" ? timing.copy_ms : timing.host_ms) += ms;
        }
        timing.cores = view_ ? p.view.size[VOp::cores] : cores_;
        last_timing_ = timing;
    }
    if (profile) {
        std::string line = "zkml_conv_profile";
        line += " read_mib=" + std::to_string((view_ ? p.view.size[VOp::acc_tiles] : p.attributes.size[Op::acc_tiles]) * 4096.0 / (1 << 20));
        line += " of_which_pool=" + std::to_string(pool_ms) + " of_which_requant=" + std::to_string(requant_ms);
        line += " copy_page_faults=" + std::to_string(faults_copy);
        line += " trace_mib=" + std::to_string(trace_words * 4.0 / (1 << 20));
        for (const auto& [name, ms] : steps) {
            line += " " + std::string(name) + "=" + std::to_string(ms);
        }
        std::fprintf(stderr, "%s\n", line.c_str());
    }
    return t;
}

}  // namespace zkml
