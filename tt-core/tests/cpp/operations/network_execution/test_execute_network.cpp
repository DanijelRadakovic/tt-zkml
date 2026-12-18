// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// execute_network against a host model of the chain: the input x and every weight tensor are quantized per tensor to 8
// bits, each layer is an exact integer matmul, the activation on the accumulator and the per-tensor requantization to 8
// bits, and the requantized output of a layer is the quantized input of the next one. Every scaler, every accumulator
// and the final output bytes must match exactly.
//
// The table activations (sigmoid, tanh, swish, gelu, leaky ReLU) are a lookup on the requantized value; the host model takes the table from
// common/activation.hpp, and the tables themselves are checked against an independent evaluation in long double (ActivationTables).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

#include "common/kernel_path.hpp"

#include "common/activation.hpp"
#include "common/pot_reference.hpp"
#include "device/operations/network_execution/activation_bank.hpp"
#include "device/operations/layer_execution/execute_layer.hpp"
#include "device/operations/network_execution/device/network_layout.hpp"
#include "device/operations/network_execution/execute_network.hpp"

using namespace ttnn;
using tt::tt_metal::DataType;
using zkml::prim::Activation;

namespace {

struct LayerModel {
    float scaler_w, scaler_out;
    std::vector<int32_t> acc_raw;  // the matmul, before the activation
    std::vector<uint8_t> out;      // sign-magnitude bytes
};
struct NetModel {
    float scaler_x;
    std::vector<LayerModel> layers;
    std::vector<int64_t> exponents;  // per layer: the exponent its table activation is looked up at (e_in + kw + ko)
};

int32_t decode_byte(uint8_t b) { return (b & 0x80) ? -static_cast<int32_t>(b & 0x7F) : static_cast<int32_t>(b); }

NetModel host_model(
    const std::vector<float>& x,
    const std::vector<std::vector<float>>& ws,
    uint32_t M,
    uint32_t K0,
    const std::vector<uint32_t>& Ns,
    const std::vector<Activation>& acts,
    const std::vector<float>& slopes = {}) {
    NetModel net;
    const int32_t kx = zkml::reference::pot_k(zkml::reference::absmax(x), 8);
    // (in the chain of exponents an all-zero tensor, whose scaler is 2^127, counts as 0: zkml::network::chain_exponent)
    const auto chain = [](int32_t k) { return static_cast<int64_t>(zkml::network::chain_exponent(k)); };
    // the exponent of the activations (an all-zero input of a layer without a bias: the bits of the activations)
    int64_t e = kx >= zkml::network::zero_tensor_exponent ? 7 : kx;
    net.scaler_x = std::ldexp(1.0f, kx);
    std::vector<int32_t> qx = zkml::reference::pot_quantize(x, kx, 8);
    uint32_t K = K0;
    for (size_t l = 0; l < ws.size(); l++) {
        const uint32_t N = Ns[l];
        LayerModel lm;
        const int32_t kw = zkml::reference::pot_k(zkml::reference::absmax(ws[l]), 8);
        lm.scaler_w = std::ldexp(1.0f, kw);
        const auto qw = zkml::reference::pot_quantize(ws[l], kw, 8);
        std::vector<int32_t> acc(static_cast<size_t>(M) * N);
        lm.acc_raw.assign(acc.size(), 0);
        for (uint32_t i = 0; i < M; i++) {
            for (uint32_t j = 0; j < N; j++) {
                int64_t sum = 0;
                for (uint32_t k = 0; k < K; k++) {
                    sum += static_cast<int64_t>(qx[i * K + k]) * qw[k * N + j];
                }
                lm.acc_raw[i * N + j] = static_cast<int32_t>(sum);
                acc[i * N + j] = static_cast<int32_t>(acts[l] == Activation::ReLU ? std::max<int64_t>(sum, 0) : sum);
            }
        }
        // The requantization in integers: k = the largest with A * 2^k <= 127, round half to even. A is the largest magnitude of the RAW
        // accumulators, also for a ReLU layer (the proof of an execution defines the scaler that way for every activation).
        int64_t A = 0;
        for (int32_t v : lm.acc_raw) {
            A = std::max<int64_t>(A, std::llabs(v));
        }
        int32_t ko = 127;
        if (A != 0) {
            int t = 0;
            while ((A >> t) != 0) {
                t++;
            }
            ko = 7 - t;
            if (ko < 0 && A > (int64_t{127} << -ko)) {
                ko--;
            }
        }
        lm.scaler_out = std::ldexp(1.0f, ko);
        lm.out.resize(acc.size());
        for (size_t i = 0; i < acc.size(); i++) {
            const int64_t mag = std::llabs(acc[i]);
            int64_t q;
            if (ko >= 0) {
                q = ko > 40 ? 0 : mag << ko;
            } else {
                const int s = -ko;
                q = (mag + (int64_t{1} << (s - 1)) - 1 + ((mag >> s) & 1)) >> s;
            }
            lm.out[i] = (acc[i] < 0 && q != 0) ? static_cast<uint8_t>(0x80 | q) : static_cast<uint8_t>(q);
        }
        // A table activation: every requantized value r becomes T[r], the table of the exponent e = e_in + kw + ko of the layer.
        e = zkml::network::layer_exponent(e + chain(kw), ko, 7);
        net.exponents.push_back(e);
        if (acts[l] == Activation::Softmax) {
            // row by row: the table of exp of the exponent, the integer sum and the division (common/activation.hpp)
            std::vector<int32_t> r(N);
            for (uint32_t i = 0; i < M; i++) {
                for (uint32_t j = 0; j < N; j++) {
                    r[j] = decode_byte(lm.out[i * N + j]);
                }
                const auto o = zkml::activation::softmax_row(r.data(), N, zkml::activation::softmax_exponent_index(e));
                for (uint32_t j = 0; j < N; j++) {
                    lm.out[i * N + j] = static_cast<uint8_t>(o[j]);
                }
            }
            e = zkml::activation::fixed_output_exponent;
        } else if (const auto lut = zkml::prim::lut_of(acts[l])) {
            // (the table of the exponent, or of its parity for a root; the parameter of a table: a slope, or the exponent of a power)
            const uint32_t code = static_cast<uint32_t>(acts[l]);
            const uint32_t index = zkml::network::activation_table_index(code, static_cast<int32_t>(e), zkml::activation::tables_of(*lut), zkml::activation_tables::E_MIN, false);
            const float param = *lut == zkml::activation::Lut::Pow ? static_cast<float>(zkml::prim::power_of(acts[l])) : (l < slopes.size() ? slopes[l] : 0.0f);
            const auto t = zkml::activation::table(*lut, index, param);
            for (auto& b : lm.out) {
                const int32_t v = t[decode_byte(b) + 127];
                b = static_cast<uint8_t>(v < 0 ? (0x80 | -v) : v);
            }
            e = zkml::network::activation_output_exponent(code, static_cast<int32_t>(e), false);
        }
        // The requantized output is the quantized input of the next layer.
        qx.resize(lm.out.size());
        for (size_t i = 0; i < lm.out.size(); i++) {
            qx[i] = decode_byte(lm.out[i]);
        }
        net.layers.push_back(std::move(lm));
        K = N;
    }
    return net;
}

std::vector<float> uniform(size_t n, uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& e : v) {
        e = d(rng);
    }
    return v;
}

std::vector<float> round_bf16(std::vector<float> v) {
    for (auto& f : v) {
        uint32_t b;
        std::memcpy(&b, &f, 4);
        b += 0x7FFF + ((b >> 16) & 1);
        b &= 0xFFFF0000u;
        std::memcpy(&f, &b, 4);
    }
    return v;
}

class ExecuteNetwork : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        tt::tt_metal::SetRootDir(ZKML_TT_METAL_HOME);
        device_ = open_mesh_device(0, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE);
    }
    static void TearDownTestSuite() {
        device_->close();
        device_.reset();
    }
    static MeshDevice* dev() { return device_.get(); }
    static inline std::shared_ptr<MeshDevice> device_;
    static inline DataType dtype_ = DataType::FLOAT32;

    static Tensor to_device(const std::vector<float>& v, uint32_t h, uint32_t w) {
        const std::vector<float> data = dtype_ == DataType::BFLOAT16 ? round_bf16(v) : v;
        return Tensor::from_vector(
            data,
            tt::tt_metal::TensorSpec(
                Shape({h, w}),
                tt::tt_metal::TensorLayout(dtype_, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{})),
            dev());
    }

    // Weights [K_l, N_l] for the chain K0 -> Ns[0] -> Ns[1] ...; random data, one seed per layer.
    static std::vector<std::vector<float>> make_weights(uint32_t K0, const std::vector<uint32_t>& Ns, uint32_t seed) {
        std::vector<std::vector<float>> ws;
        uint32_t K = K0;
        for (size_t l = 0; l < Ns.size(); l++) {
            ws.push_back(uniform(static_cast<size_t>(K) * Ns[l], seed + 7 * static_cast<uint32_t>(l), -1.f, 1.f));
            K = Ns[l];
        }
        return ws;
    }

    // Runs the network and compares everything with the host model. Returns the number of differences.
    static size_t run(
        const std::string& label,
        const std::vector<float>& x_in,
        const std::vector<std::vector<float>>& ws_in,
        uint32_t M,
        uint32_t K0,
        const std::vector<uint32_t>& Ns,
        const std::vector<Activation>& acts,
        const std::vector<float>& slopes = {},
        std::vector<int64_t>* exponents = nullptr) {
        const bool bf16 = dtype_ == DataType::BFLOAT16;
        const std::vector<float> x = bf16 ? round_bf16(x_in) : x_in;
        std::vector<std::vector<float>> ws;
        for (const auto& w : ws_in) {
            ws.push_back(bf16 ? round_bf16(w) : w);
        }
        Tensor tx = to_device(x, M, K0);
        std::vector<Tensor> tws;
        uint32_t K = K0;
        for (size_t l = 0; l < ws.size(); l++) {
            tws.push_back(to_device(ws[l], K, Ns[l]));
            K = Ns[l];
        }
        const auto r = zkml::prim::execute_network(tx, tws, acts, std::nullopt, slopes);
        const NetModel m = host_model(x, ws, M, K0, Ns, acts, slopes);
        if (exponents != nullptr) {
            *exponents = m.exponents;
        }

        size_t bad = 0;
        auto expect_scaler = [&](float got, float want, const std::string& what) {
            if (got != want) {
                std::printf("  [%s] %s: got %g want %g\n", label.c_str(), what.c_str(), got, want);
                bad++;
            }
        };
        expect_scaler(r.scaler_x(), m.scaler_x, "scaler_x");
        EXPECT_EQ(r.layers(), ws.size());
        for (size_t l = 0; l < ws.size(); l++) {
            expect_scaler(r.scaler_w(l), m.layers[l].scaler_w, "scaler_w " + std::to_string(l));
            expect_scaler(r.scaler_out(l), m.layers[l].scaler_out, "scaler_out " + std::to_string(l));
            const auto got_acc = r.acc_raw(l);
            size_t acc_bad = 0;
            for (size_t i = 0; i < got_acc.size() && i < m.layers[l].acc_raw.size(); i++) {
                const int32_t v = (got_acc[i] >> 31) ? -static_cast<int32_t>(got_acc[i] & 0x7FFFFFFF)
                                                     : static_cast<int32_t>(got_acc[i]);
                if (v != m.layers[l].acc_raw[i]) {
                    if (acc_bad < 3) {
                        std::printf(
                            "  [%s] layer %zu acc i=%zu got=%d want=%d\n",
                            label.c_str(),
                            l,
                            i,
                            v,
                            m.layers[l].acc_raw[i]);
                    }
                    acc_bad++;
                }
            }
            if (got_acc.size() != m.layers[l].acc_raw.size()) {
                acc_bad++;
            }
            bad += acc_bad;
        }
        const auto got = r.out.to_vector<uint8_t>();
        const auto& want = m.layers.back().out;
        size_t out_bad = got.size() != want.size() ? 1 : 0;
        for (size_t i = 0; i < std::min(got.size(), want.size()); i++) {
            if (got[i] != want[i]) {
                if (out_bad < 3) {
                    std::printf("  [%s] out i=%zu got=0x%02x want=0x%02x\n", label.c_str(), i, got[i], want[i]);
                }
                out_bad++;
            }
        }
        bad += out_bad;
        std::printf(
            "%-4s %-34s M=%u K0=%u layers=%zu: %zu differences\n",
            bad == 0 ? "ok" : "FAIL",
            label.c_str(),
            M,
            K0,
            ws.size(),
            bad);
        EXPECT_EQ(bad, 0u) << label;
        return bad;
    }
};

class ExecuteNetworkBf16 : public ExecuteNetwork {
protected:
    void SetUp() override { dtype_ = DataType::BFLOAT16; }
    void TearDown() override { dtype_ = DataType::FLOAT32; }
};

}  // namespace

TEST_F(ExecuteNetwork, OneLayerEqualsExecuteLayer) {
    const uint32_t M = 64, K = 64, N = 96;
    const auto x = uniform(static_cast<size_t>(M) * K, 1, -2.f, 2.f);
    const auto ws = make_weights(K, {N}, 100);
    run("one layer, relu", x, ws, M, K, {N}, {Activation::ReLU});
    // The same layer through execute_layer: identical bytes and scalers.
    Tensor tx = to_device(x, M, K), tw = to_device(ws[0], K, N);
    auto [out, acc, sx, sw, so] = zkml::prim::execute_layer(tx, tw, Activation::ReLU);
    const auto net = zkml::prim::execute_network(tx, {tw}, std::vector<Activation>{Activation::ReLU});
    EXPECT_EQ(net.out.to_vector<uint8_t>(), out.to_vector<uint8_t>());
    EXPECT_EQ(net.acc_raw(0), acc.to_vector<uint32_t>());
    EXPECT_EQ(net.scaler_x(), sx.to_vector<float>().at(0));
    EXPECT_EQ(net.scaler_w(0), sw.to_vector<float>().at(0));
    EXPECT_EQ(net.scaler_out(0), so.to_vector<float>().at(0));
}

TEST_F(ExecuteNetwork, OneLayerNoRelu) {
    for (uint32_t d : {32u, 64u}) {
        const auto x = uniform(static_cast<size_t>(d) * d, 1, -2.f, 2.f);
        run("one layer, none", x, make_weights(d, {d}, 100), d, d, {d}, {Activation::None});
    }
}

TEST_F(ExecuteNetwork, TwoLayers) {
    const uint32_t M = 32, K = 32;
    const std::vector<uint32_t> Ns = {32, 32};
    for (auto acts :
         {std::vector<Activation>{Activation::ReLU, Activation::None},
          std::vector<Activation>{Activation::None, Activation::None},
          std::vector<Activation>{Activation::ReLU, Activation::ReLU}}) {
        run("2 layers 32", uniform(M * K, 2, -2.f, 2.f), make_weights(K, Ns, 200), M, K, Ns, acts);
    }
}

TEST_F(ExecuteNetwork, DifferentWidths) {
    // The widths change from layer to layer: the reused buffers (weights, accumulator) are sized for the largest layer.
    const uint32_t M = 64, K = 64;
    const std::vector<uint32_t> Ns = {160, 32, 96, 64};
    run("4 layers, widths 160 32 96 64",
        uniform(static_cast<size_t>(M) * K, 3, -2.f, 2.f),
        make_weights(K, Ns, 300),
        M,
        K,
        Ns,
        {Activation::ReLU, Activation::ReLU, Activation::None, Activation::ReLU});
}

TEST_F(ExecuteNetwork, Wide) {
    // The widest layer first and last, larger batch.
    const uint32_t M = 128, K = 128;
    const std::vector<uint32_t> Ns = {256, 64, 256};
    run("3 layers 256 64 256",
        uniform(static_cast<size_t>(M) * K, 4, -3.f, 3.f),
        make_weights(K, Ns, 400),
        M,
        K,
        Ns,
        {Activation::ReLU, Activation::ReLU, Activation::None});
}

TEST_F(ExecuteNetwork, SingleActivationOverload) {
    // One activation for the network: every layer but the last.
    const uint32_t M = 32, K = 64;
    const std::vector<uint32_t> Ns = {64, 64, 32};
    const auto x = uniform(static_cast<size_t>(M) * K, 5, -2.f, 2.f);
    const auto ws = make_weights(K, Ns, 500);
    Tensor tx = to_device(x, M, K);
    std::vector<Tensor> tws;
    uint32_t k = K;
    for (size_t l = 0; l < ws.size(); l++) {
        tws.push_back(to_device(ws[l], k, Ns[l]));
        k = Ns[l];
    }
    const auto a = zkml::prim::execute_network(tx, tws, Activation::ReLU);
    const auto b = zkml::prim::execute_network(tx, tws, {Activation::ReLU, Activation::ReLU, Activation::None});
    EXPECT_EQ(a.out.to_vector<uint8_t>(), b.out.to_vector<uint8_t>());
    run("single activation", x, ws, M, K, Ns, {Activation::ReLU, Activation::ReLU, Activation::None});
}

TEST_F(ExecuteNetwork, ManyLayers) {
    // Deep networks: the two activation buffers are used alternately, so an even and an odd number of layers end in different ones.
    const uint32_t M = 32, K = 32;
    for (uint32_t layers : {6u, 7u, 16u, 31u, 32u}) {
        const std::vector<uint32_t> Ns(layers, 32);
        std::vector<Activation> acts(layers, Activation::ReLU);
        acts.back() = Activation::None;
        run("many layers", uniform(M * K, 6, -2.f, 2.f), make_weights(K, Ns, 600), M, K, Ns, acts);
    }
}

TEST_F(ExecuteNetwork, DeepWithChangingWidths) {
    // The activation buffers are sized for the largest layer input; the layers use less of them, with padding.
    const uint32_t M = 64, K = 32;
    const std::vector<uint32_t> Ns = {96, 32, 160, 64, 32, 128, 64, 32, 96, 32, 64};
    std::vector<Activation> acts;
    for (size_t l = 0; l < Ns.size(); l++) {
        acts.push_back(l % 3 == 2 ? Activation::None : Activation::ReLU);
    }
    run("11 layers, changing widths", uniform(static_cast<size_t>(M) * K, 61, -2.f, 2.f), make_weights(K, Ns, 650), M, K, Ns, acts);
}

TEST_F(ExecuteNetwork, TooManyLayers) {
    const uint32_t M = 32, K = 32;
    Tensor tx = to_device(uniform(M * K, 9, -1.f, 1.f), M, K);
    std::vector<Tensor> ws;
    for (uint32_t l = 0; l < zkml::network::max_layers + 1; l++) {
        ws.push_back(to_device(uniform(K * K, 10 + l, -1.f, 1.f), K, K));
    }
    EXPECT_ANY_THROW(zkml::prim::execute_network(tx, ws, Activation::ReLU));
}

// The 10-bit option: activations in [-1023, 1023] (16-bit tiles on the device), weights in [-127, 127] as always. A reference of its own,
// the same arithmetic in 64-bit integers: quantize x to Q = 1023 and every weight tensor to Q = 127 with the largest power-of-two scale,
// acc = qx @ qw exactly, then (ReLU and) requantize with the largest k with max |raw acc| * 2^k <= 1023, round half to even. Compared:
// every scaler, every accumulator of every layer, every output.
// `bits`: 7 or 10, the bits of magnitude of the activations. `bias`: per layer, 1 for a bias (uniform in +-`bias_range`; the other 31 rows
// of its tile row are filled with other numbers, which must be ignored); `skip_from`: per layer, the layer whose output is added.
// Returns the number of differences; `unsupported` (if given) is set when a bias or a skip connection is outside the supported range
// (then nothing is compared).
struct NetExtras {
    std::vector<uint32_t> bias;
    std::vector<int32_t> skip_from;
    float bias_range = 1.0f;
    bool* unsupported = nullptr;
    /// per layer: not 0 makes the weights of the layer all zero (their scaler is then the mark 2^127)
    std::vector<uint32_t> zero_weights = {};
    /// per layer: a factor for its weights (large weights make the accumulator coarser than what a skip connection adds)
    std::vector<float> weight_scale = {};
    /// set if a skip connection of the run has a negative shift (its added values are rounded)
    bool* rounded = nullptr;
};
// The exponent an all-zero tensor of activations counts as for the layer that reads it (zkml::network::zero_input_exponent), from the
// layer's bias (empty: none) and weights as the device has them.
static int32_t zero_exponent_of(const std::vector<float>& bias, const std::vector<float>& weights, uint32_t bits) {
    uint32_t max_bias = 0;
    for (const float b : bias) {
        uint32_t v;
        std::memcpy(&v, &b, 4);
        max_bias = std::max(max_bias, v & 0x7FFFFFFFu);
    }
    const int32_t kw = zkml::reference::pot_k(zkml::reference::absmax(weights), 8);
    return zkml::network::zero_input_exponent(!bias.empty(), max_bias, zkml::network::chain_exponent(kw), bits);
}

static size_t run_net(
    uint32_t bits, MeshDevice* dev, DataType dtype, uint32_t M, uint32_t K0, const std::vector<uint32_t>& Ns, const std::vector<Activation>& acts, uint32_t seed,
    float lo = -1.f, float hi = 1.f, std::optional<zkml::prim::NetworkGrid> grid = std::nullopt, const std::vector<float>& slopes = {}, const NetExtras& extras = {});
static size_t run_wide(
    MeshDevice* dev, DataType dtype, uint32_t M, uint32_t K0, const std::vector<uint32_t>& Ns, const std::vector<Activation>& acts, uint32_t seed, float lo = -1.f,
    float hi = 1.f, std::optional<zkml::prim::NetworkGrid> grid = std::nullopt, const std::vector<float>& slopes = {}) {
    return run_net(10, dev, dtype, M, K0, Ns, acts, seed, lo, hi, grid, slopes);
}
static size_t run_net(
    uint32_t bits, MeshDevice* dev, DataType dtype, uint32_t M, uint32_t K0, const std::vector<uint32_t>& Ns, const std::vector<Activation>& acts, uint32_t seed,
    float lo, float hi, std::optional<zkml::prim::NetworkGrid> grid, const std::vector<float>& slopes, const NetExtras& extras) {
    const bool wide = bits == 10;
    const int64_t Q = (int64_t{1} << bits) - 1;
    auto has_bias = [&](size_t l) { return l < extras.bias.size() && extras.bias[l] != 0; };
    auto skip_of = [&](size_t l) { return l < extras.skip_from.size() ? extras.skip_from[l] : zkml::prim::no_skip; };
    std::vector<std::vector<float>> biases(Ns.size());
    auto to_dev = [&](const std::vector<float>& v, uint32_t h, uint32_t w) {
        return Tensor::from_vector(v, tt::tt_metal::TensorSpec(Shape({h, w}), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{})), dev);
    };
    auto fmt = [&](std::vector<float> v) { return dtype == DataType::BFLOAT16 ? round_bf16(v) : v; };
    const std::vector<float> x = fmt(uniform(static_cast<size_t>(M) * K0, seed, lo, hi));
    std::vector<std::vector<float>> ws;
    std::vector<Tensor> tws;
    uint32_t K = K0;
    for (size_t l = 0; l < Ns.size(); l++) {
        ws.push_back(fmt(uniform(static_cast<size_t>(K) * Ns[l], seed + 11 * static_cast<uint32_t>(l + 1), -1.f, 1.f)));
        if (l < extras.zero_weights.size() && extras.zero_weights[l] != 0) {
            std::fill(ws.back().begin(), ws.back().end(), 0.f);
        }
        if (l < extras.weight_scale.size() && extras.weight_scale[l] != 1.f) {
            for (auto& v : ws.back()) {
                v *= extras.weight_scale[l];
            }
            ws.back() = fmt(ws.back());
        }
        if (has_bias(l)) {
            // [K + 32, N]: the weights, the bias, a row of 2^z (z: the exponent an all-zero input of the layer counts as), and 30 rows
            // the operation must not read
            biases[l] = fmt(uniform(Ns[l], seed + 1000 + static_cast<uint32_t>(l), -extras.bias_range, extras.bias_range));
            std::vector<float> with = ws.back();
            with.insert(with.end(), biases[l].begin(), biases[l].end());
            with.insert(with.end(), Ns[l], std::ldexp(1.0f, zero_exponent_of(biases[l], ws.back(), bits)));
            const auto junk = fmt(uniform(30 * static_cast<size_t>(Ns[l]), seed + 2000 + static_cast<uint32_t>(l), -100.f, 100.f));
            with.insert(with.end(), junk.begin(), junk.end());
            tws.push_back(to_dev(with, K + 32, Ns[l]));
        } else {
            tws.push_back(to_dev(ws.back(), K, Ns[l]));
        }
        K = Ns[l];
    }
    const auto r = zkml::prim::execute_network(
        to_dev(x, M, K0), tws, acts, std::nullopt, slopes, std::nullopt, grid.value_or(zkml::prim::NetworkGrid{1, 1}), bits, extras.bias, extras.skip_from);
    EXPECT_EQ(r.activation_bits, bits);
    EXPECT_EQ(r.out.dtype(), wide ? DataType::UINT16 : DataType::UINT8);

    size_t bad = 0;
    const std::vector<float> scalers = r.scaler_values();
    const auto accs = r.acc_raw_all();
    const int32_t kx = zkml::reference::pot_k(zkml::reference::absmax(x), bits + 1);
    bad += scalers[0] != std::ldexp(1.0f, kx);
    std::vector<int32_t> q = zkml::reference::pot_quantize(x, kx, bits + 1);
    // (in the chain of exponents an all-zero tensor, whose scaler is 2^127, counts as 0: zkml::network::chain_exponent)
    const auto chain = [](int32_t k) { return static_cast<int64_t>(zkml::network::chain_exponent(k)); };
    // the exponent of the activations: selects the table of a table activation. An all-zero tensor of activations has the exponent the
    // layer that reads it gives it (zkml::network::zero_input_exponent: from its bias and the exponent of its weights).
    int64_t e = kx;
    bool zero = kx >= zkml::network::zero_tensor_exponent;
    // the outputs of the layers and their exponents, for the skip connections (index 0: the input of the network)
    std::vector<std::vector<int32_t>> outs = {q};
    std::vector<int64_t> out_e = {e};
    // (a source that the run marks as all zero is added with any shift: source_is_zero of spec.rs)
    std::vector<bool> zero_out = {kx >= zkml::network::zero_tensor_exponent};
    if (extras.unsupported != nullptr) {
        *extras.unsupported = false;
    }
    K = K0;
    for (size_t l = 0; l < Ns.size(); l++) {
        const uint32_t N = Ns[l];
        const int32_t kw = zkml::reference::pot_k(zkml::reference::absmax(ws[l]), 8);
        if (zero) {
            e = zero_exponent_of(has_bias(l) ? biases[l] : std::vector<float>{}, ws[l], bits);
        }
        const auto qw = zkml::reference::pot_quantize(ws[l], kw, 8);
        bad += scalers[1 + l] != std::ldexp(1.0f, kw);
        std::vector<int64_t> acc(static_cast<size_t>(M) * N, 0);
        for (uint32_t i = 0; i < M; i++) {
            for (uint32_t k = 0; k < K; k++) {
                const int64_t a = q[i * K + k];
                for (uint32_t j = 0; j < N; j++) {
                    acc[i * N + j] += a * qw[k * N + j];
                }
            }
        }
        // the bias and the skip connection: the start value of the accumulator, at its exponent e + kw
        if (has_bias(l)) {
            for (uint32_t j = 0; j < N; j++) {
                uint32_t fbits;
                std::memcpy(&fbits, &biases[l][j], 4);
                const int64_t bq = zkml::network::quantize_float_bits(fbits, static_cast<int32_t>(e + chain(kw)));
                if (std::llabs(bq) >= (int64_t{1} << zkml::network::bias_magnitude_bits) && extras.unsupported != nullptr) {
                    *extras.unsupported = true;
                }
                for (uint32_t i = 0; i < M; i++) {
                    acc[i * N + j] += bq;
                }
            }
        }
        if (skip_of(l) != zkml::prim::no_skip) {
            const auto& src = outs[skip_of(l) + 1];
            const int64_t d = e + chain(kw) - out_e[skip_of(l) + 1];
            if (!zero_out[skip_of(l) + 1] && d > zkml::network::max_skip_shift && extras.unsupported != nullptr) {
                *extras.unsupported = true;
            }
            if (extras.rounded != nullptr && d < 0 && !zero_out[skip_of(l) + 1]) {
                *extras.rounded = true;
            }
            for (size_t i = 0; i < acc.size(); i++) {
                // (a source finer than the accumulator is rounded to it)
                acc[i] += d < 0 ? zkml::network::skip_round(src[i], static_cast<uint32_t>(std::min<int64_t>(-d, zkml::network::max_skip_round)))
                                : static_cast<int64_t>(src[i]) * (int64_t{1} << std::min<int64_t>(d, zkml::network::max_skip_shift));
            }
        }
        if (extras.unsupported != nullptr && *extras.unsupported) {
            return 0;
        }
        int64_t A = 0;
        size_t bad_acc = 0;
        for (size_t i = 0; i < acc.size(); i++) {
            A = std::max<int64_t>(A, std::llabs(acc[i]));
            const uint32_t w = accs[l][i];
            const int64_t got = (w >> 31) ? -static_cast<int64_t>(w & 0x7FFFFFFFu) : static_cast<int64_t>(w);
            if (got != acc[i] && bad_acc++ < 4 && std::getenv("NET_DEBUG") != nullptr) {
                std::printf("DBG layer %zu acc[%zu] (row %zu col %zu): device %lld, reference %lld, difference %lld, e %lld kw %d, added value %d, d %lld\n", l, i, i / N, i % N, (long long)got,
                            (long long)acc[i], (long long)(got - acc[i]), (long long)e, kw, skip_of(l) != zkml::prim::no_skip ? outs[skip_of(l) + 1][i] : 0,
                            skip_of(l) != zkml::prim::no_skip ? (long long)(e + chain(kw) - out_e[skip_of(l) + 1]) : -1ll);
            }
        }
        if (std::getenv("NET_DEBUG") != nullptr) {
            std::printf("DBG layer %zu: %zu of %zu accumulators differ\n", l, bad_acc, acc.size());
            if (bad_acc != 0 && has_bias(l) && l == 0) {
                // the bias the device used (row 0) against the quantized biases: which column's bias is it?
                for (uint32_t j = 0; j < N; j++) {
                    const uint32_t w = accs[l][j];
                    const int64_t got = (w >> 31) ? -static_cast<int64_t>(w & 0x7FFFFFFFu) : static_cast<int64_t>(w);
                    uint32_t fb;
                    std::memcpy(&fb, &biases[l][j], 4);
                    const int64_t bq = zkml::network::quantize_float_bits(fb, static_cast<int32_t>(e + kw));
                    const int64_t used = got - (acc[j] - bq);
                    int match = -1;
                    for (uint32_t c = 0; c < N; c++) {
                        std::memcpy(&fb, &biases[l][c], 4);
                        if (zkml::network::quantize_float_bits(fb, static_cast<int32_t>(e + kw)) == used) {
                            match = static_cast<int>(c);
                        }
                    }
                    std::printf("DBGB col %u: bias %lld (float %g), device used %lld = the bias of column %d\n", j, (long long)bq, biases[l][j], (long long)used, match);
                }
            }
        }
        bad += bad_acc;
        int32_t ko = 127;
        if (A != 0) {
            ko = 0;
            while (ko > -40 && (A >> -ko) > Q) {  // floor(A * 2^ko) <= Q ...
                ko--;
            }
            while (ko < 0 && ((A >> -ko) == Q) && (A & ((int64_t{1} << -ko) - 1)) != 0) {  // ... and not a fraction above it
                ko--;
            }
            while (ko >= 0 && (A << (ko + 1)) <= Q) {
                ko++;
            }
        }
        bad += scalers[1 + Ns.size() + l] != std::ldexp(1.0f, ko);
        q.assign(acc.size(), 0);
        for (size_t i = 0; i < acc.size(); i++) {
            const int64_t v = acts[l] == Activation::ReLU ? std::max<int64_t>(acc[i], 0) : acc[i];
            const int64_t mag = std::llabs(v);
            int64_t m;
            if (ko >= 0) {
                m = mag << ko;
            } else {
                const int s = -ko;
                m = (mag + (int64_t{1} << (s - 1)) - 1 + ((mag >> s) & 1)) >> s;
            }
            q[i] = static_cast<int32_t>(v < 0 ? -m : m);
        }
        e = zkml::network::layer_exponent(e + chain(kw), ko, bits);
        if (const auto lut = zkml::prim::lut_of(acts[l]); lut && *lut != zkml::activation::Lut::Softmax) {
            const float slope = *lut == zkml::activation::Lut::Pow ? static_cast<float>(zkml::prim::power_of(acts[l])) : (l < slopes.size() ? slopes[l] : 0.f);
            const uint32_t code = static_cast<uint32_t>(acts[l]);
            const uint32_t count = wide ? zkml::activation::tables_of_wide(*lut) : zkml::activation::tables_of(*lut);
            const uint32_t index = zkml::network::activation_table_index(code, static_cast<int32_t>(e), count, zkml::activation_tables::E_MIN, wide);
            if (wide) {
                const auto t = zkml::activation::table_wide(*lut, index, slope);
                for (auto& v : q) {
                    v = t[v + 1023];
                }
            } else {
                const auto t = zkml::activation::table(*lut, index, slope);
                for (auto& v : q) {
                    v = t[v + 127];
                }
            }
            e = zkml::network::activation_output_exponent(code, static_cast<int32_t>(e), wide);
        } else if (acts[l] == Activation::Softmax) {
            for (uint32_t i = 0; i < M; i++) {
                const auto o = wide ? zkml::activation::softmax_row_wide(&q[i * N], N, zkml::activation::softmax_exponent_index_wide(e))
                                    : zkml::activation::softmax_row(&q[i * N], N, zkml::activation::softmax_exponent_index(e));
                std::copy(o.begin(), o.end(), q.begin() + i * N);
            }
            e = bits;
        }
        outs.push_back(q);
        out_e.push_back(e);
        zero = ko >= zkml::network::zero_tensor_exponent && acts[l] != Activation::Sigmoid && acts[l] != Activation::Softmax;
        zero_out.push_back(zero);
        K = N;
    }
    const auto out = r.output_values();
    EXPECT_EQ(out.size(), q.size());
    int32_t largest = 0;
    size_t bad_out = 0;
    for (size_t i = 0; i < out.size() && i < q.size(); i++) {
        if (out[i] != q[i] && bad_out++ < 12 && std::getenv("NET_DEBUG") != nullptr) {
            std::printf("DBGO out[%zu] (row %zu col %zu): device %d, reference %d\n", i, i / Ns.back(), i % Ns.back(), out[i], q[i]);
        }
        largest = std::max(largest, std::abs(q[i]));
    }
    if (std::getenv("NET_DEBUG") != nullptr && bad_out != 0) {
        std::set<size_t> rows;
        for (size_t i = 0; i < out.size() && i < q.size(); i++) {
            if (out[i] != q[i]) {
                rows.insert(i / Ns.back());
            }
        }
        std::printf("DBGO %zu outputs differ, in rows:", bad_out);
        for (const size_t r : rows) {
            std::printf(" %zu", r);
        }
        std::printf("\n");
    }
    bad += bad_out;
    EXPECT_LE(largest, Q);
    return bad;
}

// Runs a program on every worker core of the device that leaves DEST_ACCESS_CFG.remap_addrs and .swizzle_32b set, as any tt-metal
// untilize does (a `ttnn.to_layout` to row-major, a slice, a convolution: kernels/leave_dest_remap.cpp).
static void leave_dest_remap(MeshDevice* dev) {
    namespace tm = tt::tt_metal;
    tm::Program program = tm::CreateProgram();
    const auto grid = dev->compute_with_storage_grid_size();
    const CoreRangeSet cores(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    tm::CreateKernel(program, zkml::common::kernel_path(__FILE__, "kernels/leave_dest_remap.cpp"), cores, tm::ComputeConfig{});
    auto& cq = dev->mesh_command_queue();
    tm::distributed::MeshWorkload workload;
    workload.add_program(tm::distributed::MeshCoordinateRange(dev->shape()), std::move(program));
    tm::distributed::EnqueueMeshWorkload(cq, workload, true);
    tm::distributed::Finish(cq);
}

// The state of the coprocessor that an earlier program left must not change a result. A program launch does not reset the Tensix
// coprocessor, and tt-metal's untilize leaves the address remap of DST on (two bits of DEST_ACCESS_CFG), which moves the 16-bit rows
// of DST relative to the 32-bit ones: the 10-bit activations use both views, and with the bits set whole tile rows of their results
// were wrong, on a card on which ttnn had run before (rows 0..3 and 16..23; docs/audit.md of tt-zkml, section 23). Every compute
// kernel of this library clears them at its start (hw_startup.hpp). Here: the bits are set on every core, then 10-bit networks on
// one core and on grids, with a table activation and a softmax, and a 7-bit one. Without `zkml::hw_startup` the 10-bit runs fail.
TEST_F(ExecuteNetwork, TheDestRemapOfAnEarlierProgram) {
    using A = Activation;
    using G = zkml::prim::NetworkGrid;
    for (int round = 0; round < 2; round++) {
        SCOPED_TRACE("round " + std::to_string(round));
        leave_dest_remap(dev());
        // one tile on one core: the smallest network that showed it
        EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 32, {32}, {A::None}, 901), 0u);
        leave_dest_remap(dev());
        EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 32, {64}, {A::Softmax}, 902), 0u);
        leave_dest_remap(dev());
        EXPECT_EQ(run_net(10, dev(), DataType::FLOAT32, 64, 64, {64, 64}, {A::ReLU, A::None}, 903, -1.f, 1.f, G{2, 2}), 0u);
        leave_dest_remap(dev());
        EXPECT_EQ(run_net(10, dev(), DataType::BFLOAT16, 256, 256, {256, 256}, {A::Gelu, A::Softmax}, 904, -1.f, 1.f, G{4, 8}), 0u);
        leave_dest_remap(dev());
        EXPECT_EQ(run_net(7, dev(), DataType::FLOAT32, 64, 64, {64, 64}, {A::ReLU, A::None}, 905, -1.f, 1.f, G{2, 2}), 0u);
    }
}

TEST_F(ExecuteNetwork, WideActivations) {
    using A = Activation;
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 32, {32}, {A::None}, 1), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 64, {64}, {A::ReLU}, 2), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 64, 64, {128, 64, 32}, {A::ReLU, A::ReLU, A::None}, 3), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 96, {160, 32, 64, 96}, {A::None, A::ReLU, A::None, A::ReLU}, 4), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 128, 256, {256, 32}, {A::ReLU, A::None}, 5), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 2048, {32, 32}, {A::ReLU, A::None}, 6), 0u);     // a wide layer
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 32, {32, 32}, {A::ReLU, A::None}, 7, 0.f, 1e-3f), 0u);  // small values: large scales
    std::vector<Activation> deep(40, A::ReLU);
    deep.back() = A::None;
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 64, std::vector<uint32_t>(40, 64), deep, 8), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::BFLOAT16, 64, 64, {128, 64, 32}, {A::ReLU, A::ReLU, A::None}, 9), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::BFLOAT16, 32, 512, {64, 32}, {A::None, A::ReLU}, 10), 0u);
}

// Bias: a layer's accumulator starts at its bias, quantized at the accumulator's exponent. One and several layers, both widths of the
// activations, fp32 and bf16, with ReLU, without, with table activations and a softmax, layers wider than one tile, small and large biases.
TEST_F(ExecuteNetwork, Bias) {
    using A = Activation;
    for (const uint32_t bits : {7u, 10u}) {
        SCOPED_TRACE("bits " + std::to_string(bits));
        EXPECT_EQ(run_net(bits, dev(), DataType::FLOAT32, 32, 32, {32}, {A::None}, 301, -1.f, 1.f, std::nullopt, {}, {{1}, {}}), 0u);
        EXPECT_EQ(run_net(bits, dev(), DataType::FLOAT32, 64, 64, {96, 64, 32}, {A::ReLU, A::ReLU, A::None}, 302, -1.f, 1.f, std::nullopt, {}, {{1, 1, 1}, {}}), 0u);
        EXPECT_EQ(run_net(bits, dev(), DataType::FLOAT32, 32, 64, {160, 32, 64}, {A::None, A::ReLU, A::None}, 303, -1.f, 1.f, std::nullopt, {}, {{0, 1, 0}, {}}), 0u);
        EXPECT_EQ(run_net(bits, dev(), DataType::BFLOAT16, 96, 128, {256, 128}, {A::ReLU, A::None}, 304, -2.f, 2.f, std::nullopt, {}, {{1, 1}, {}, 4.0f}), 0u);
        EXPECT_EQ(run_net(bits, dev(), DataType::FLOAT32, 32, 64, {64, 64}, {A::ReLU, A::None}, 305, -1.f, 1.f, std::nullopt, {}, {{1, 1}, {}, 1e-4f}), 0u);
        EXPECT_EQ(run_net(bits, dev(), DataType::FLOAT32, 32, 64, {64, 64}, {A::ReLU, A::None}, 306, -1.f, 1.f, std::nullopt, {}, {{1, 1}, {}, 30.0f}), 0u);
        EXPECT_EQ(
            run_net(bits, dev(), DataType::FLOAT32, 32, 64, {64, 96, 32, 64}, {A::Gelu, A::Tanh, A::LeakyReLU, A::Softmax}, 307, -1.f, 1.f, std::nullopt, {0, 0, 0.2f},
                    {{1, 1, 1, 1}, {}}),
            0u);
        EXPECT_EQ(run_net(bits, dev(), DataType::FLOAT32, 32, 1088, {64, 32}, {A::ReLU, A::None}, 308, -1.f, 1.f, std::nullopt, {}, {{1, 1}, {}}), 0u);
        std::vector<Activation> deep(24, A::ReLU);
        deep.back() = A::None;
        EXPECT_EQ(run_net(bits, dev(), DataType::FLOAT32, 32, 64, std::vector<uint32_t>(24, 64), deep, 309, -1.f, 1.f, std::nullopt, {}, {std::vector<uint32_t>(24, 1), {}}), 0u);
    }
}

// Skip connections: a layer adds the output of an earlier layer (or the input of the network) to its accumulator, shifted to the
// accumulator's exponent. The layer's own input (no saved copy), an earlier layer (a saved copy, two alive at a time), the input of the
// network; with and without a bias; residual blocks in the style of ResNet (the sum goes through a ReLU) and of ResMLP (it does not).
static size_t run_skip(
    uint32_t bits, MeshDevice* dev, DataType dtype, uint32_t M, uint32_t K0, const std::vector<uint32_t>& Ns, const std::vector<Activation>& acts, uint32_t seed,
    const std::vector<uint32_t>& bias, const std::vector<int32_t>& skip, std::optional<zkml::prim::NetworkGrid> grid = std::nullopt, const std::vector<float>& slopes = {}) {
    bool unsupported = false;
    const size_t bad = run_net(bits, dev, dtype, M, K0, Ns, acts, seed, -1.f, 1.f, grid, slopes, {bias, skip, 1.0f, &unsupported});
    EXPECT_FALSE(unsupported) << "the test data is outside the supported range: nothing was compared";
    return bad;
}

TEST_F(ExecuteNetwork, SkipConnections) {
    using A = Activation;
    const int32_t no = zkml::prim::no_skip;
    for (const uint32_t bits : {7u, 10u}) {
        SCOPED_TRACE("bits " + std::to_string(bits));
        // a layer adds its own input (layer 0: the input of the network)
        EXPECT_EQ(run_skip(bits, dev(), DataType::FLOAT32, 32, 64, {64}, {A::None}, 401, {}, {-1}), 0u);
        EXPECT_EQ(run_skip(bits, dev(), DataType::FLOAT32, 64, 96, {96, 96, 32}, {A::ReLU, A::ReLU, A::None}, 402, {}, {no, 0, no}), 0u);
        // two residual blocks, ReLU after the sum (ResNet): layers 2 and 4 add the outputs of layers 0 and 2
        EXPECT_EQ(
            run_skip(bits, dev(), DataType::FLOAT32, 32, 64, {64, 64, 64, 64, 64, 32}, {A::ReLU, A::ReLU, A::ReLU, A::ReLU, A::ReLU, A::None}, 403, {},
                     {no, no, 0, no, 2, no}),
            0u);
        // the same with a bias on every layer, bf16, three tile rows
        EXPECT_EQ(
            run_skip(bits, dev(), DataType::BFLOAT16, 96, 64, {128, 128, 128, 128, 128, 32}, {A::ReLU, A::ReLU, A::ReLU, A::ReLU, A::ReLU, A::None}, 404,
                     {1, 1, 1, 1, 1, 1}, {no, no, 0, no, 2, no}),
            0u);
        // no activation after the sum (ResMLP), a gelu inside the block, the input of the network as a source, a softmax at the end
        EXPECT_EQ(
            run_skip(bits, dev(), DataType::FLOAT32, 32, 64, {64, 64, 128, 64, 64}, {A::None, A::None, A::Gelu, A::None, A::Softmax}, 405, {1, 1, 1, 1, 1},
                     {no, -1, no, 1, no}),
            0u);
        // a source that two layers add, and two saved copies alive at once
        EXPECT_EQ(
            run_skip(bits, dev(), DataType::FLOAT32, 32, 32, {32, 32, 32, 32, 32}, {A::ReLU, A::None, A::ReLU, A::None, A::None}, 406, {0, 1, 0, 1, 0},
                     {no, no, 0, 1, 0}),
            0u);
        // a layer wider than one DST block, more tile rows
        EXPECT_EQ(run_skip(bits, dev(), DataType::FLOAT32, 128, 256, {256, 256, 256}, {A::ReLU, A::None, A::ReLU}, 407, {1, 0, 1}, {-1, no, 0}), 0u);
    }
}

// An all-zero input, and layers whose output is all zero, in front of a bias or a skip connection. The scaler of an all-zero tensor is
// the mark 2^127, which counts as the exponent 0 in the chain of exponents (`zkml::network::chain_exponent`): before that the chain was
// 127 off after such a tensor, no bias could be quantized there and no skip connection shifted, and these runs were refused.
TEST_F(ExecuteNetwork, ZeroTensorsBeforeABiasOrASkipConnection) {
    using A = Activation;
    using G = zkml::prim::NetworkGrid;
    const int32_t no = zkml::prim::no_skip;
    const auto zero_input = [&](uint32_t bits, DataType dtype, uint32_t M, uint32_t K0, const std::vector<uint32_t>& Ns, const std::vector<Activation>& acts, uint32_t seed,
                                const std::vector<uint32_t>& bias, const std::vector<int32_t>& skip, std::optional<G> grid = std::nullopt) {
        bool unsupported = false;
        const size_t bad = run_net(bits, dev(), dtype, M, K0, Ns, acts, seed, 0.f, 0.f, grid, {}, {bias, skip, 1.0f, &unsupported});
        EXPECT_FALSE(unsupported) << "an all-zero input must be a supported run";
        return bad;
    };
    for (const uint32_t bits : {7u, 10u}) {
        SCOPED_TRACE("bits " + std::to_string(bits));
        // a bias on the first layer (the output is the bias), and on every layer
        EXPECT_EQ(zero_input(bits, DataType::FLOAT32, 32, 64, {32}, {A::None}, 601, {1}, {}), 0u);
        EXPECT_EQ(zero_input(bits, DataType::FLOAT32, 32, 64, {64, 96, 32}, {A::ReLU, A::ReLU, A::None}, 602, {1, 1, 1}, {}), 0u);
        EXPECT_EQ(zero_input(bits, DataType::BFLOAT16, 64, 64, {64, 32}, {A::ReLU, A::None}, 603, {1, 1}, {}), 0u);
        // the bias only on the last layer: the two layers before it are all zero too
        EXPECT_EQ(zero_input(bits, DataType::FLOAT32, 32, 64, {64, 64, 32}, {A::ReLU, A::None, A::None}, 604, {0, 0, 1}, {}), 0u);
        // skip connections without any bias (everything stays zero, but the run is a supported one): from the input, and over two layers
        EXPECT_EQ(zero_input(bits, DataType::FLOAT32, 32, 64, {64}, {A::None}, 605, {}, {-1}), 0u);
        EXPECT_EQ(zero_input(bits, DataType::FLOAT32, 32, 64, {64, 64, 64}, {A::ReLU, A::ReLU, A::None}, 606, {}, {no, no, 0}), 0u);
        // a bias and skip connections, table activations and a softmax
        EXPECT_EQ(zero_input(bits, DataType::FLOAT32, 32, 64, {64, 64, 64, 64}, {A::Gelu, A::None, A::Tanh, A::Softmax}, 607, {1, 0, 1, 1}, {no, -1, 1, no}), 0u);
        EXPECT_EQ(zero_input(bits, DataType::FLOAT32, 32, 64, {64, 64, 64}, {A::ReLU, A::ReLU, A::None}, 608, {0, 1, 0}, {-1, no, 0}), 0u);
        // on a grid of cores
        EXPECT_EQ(zero_input(bits, DataType::FLOAT32, 64, 64, {64, 64, 64}, {A::ReLU, A::ReLU, A::None}, 609, {1, 1, 1}, {no, no, 0}, G{2, 2}), 0u);
        // on a grid, the bias only on the last layer: the layers before it are all zero (the mark of a requantization on a grid)
        EXPECT_EQ(zero_input(bits, DataType::FLOAT32, 64, 64, {64, 64, 64}, {A::ReLU, A::None, A::None}, 610, {0, 0, 1}, {no, no, no}, G{2, 2}), 0u);
        // Large biases under an all-zero input: at the bits of the activations they would not fit (|b_q| < 2^23), so the tensor of zeros
        // counts as the largest exponent below them at which they do (zero_input_exponent, which the host writes next to the bias:
        // here about 4, -4 and -14). On the first layer, behind two all-zero layers, in bf16, on a grid.
        for (const float range : {4000.f, 1.0e6f, 1.0e9f}) {
            SCOPED_TRACE("biases up to " + std::to_string(range));
            const auto large = [&](DataType dtype, uint32_t M, const std::vector<uint32_t>& Ns, const std::vector<Activation>& acts, uint32_t seed,
                                   const std::vector<uint32_t>& bias, std::optional<G> grid = std::nullopt) {
                bool unsupported = false;
                const size_t bad = run_net(bits, dev(), dtype, M, 64, Ns, acts, seed, 0.f, 0.f, grid, {}, {bias, {}, range, &unsupported});
                EXPECT_FALSE(unsupported) << "an all-zero input must be a supported run, whatever the bias";
                return bad;
            };
            EXPECT_EQ(large(DataType::FLOAT32, 32, {32}, {A::None}, 631, {1}), 0u);
            EXPECT_EQ(large(DataType::BFLOAT16, 32, {64, 32}, {A::ReLU, A::None}, 632, {1, 1}), 0u);
            EXPECT_EQ(large(DataType::FLOAT32, 32, {64, 64, 32}, {A::ReLU, A::Tanh, A::None}, 633, {0, 0, 1}), 0u);
            EXPECT_EQ(large(DataType::FLOAT32, 64, {64, 64}, {A::ReLU, A::None}, 634, {1, 1}, G{2, 2}), 0u);
            EXPECT_EQ(large(DataType::FLOAT32, 64, {64, 64, 64}, {A::None, A::ReLU, A::None}, 635, {0, 0, 1}, G{2, 2}), 0u);
        }
        // All-zero WEIGHTS of a layer (the mark of the weights), with an input that is not zero: the layer's output is its bias, at the
        // exponent of its input. The first layer, a later one, with a skip connection, with a table activation behind it; on a grid.
        const auto zero_weights = [&](uint32_t M, const std::vector<uint32_t>& Ns, const std::vector<Activation>& acts, uint32_t seed, const std::vector<uint32_t>& bias,
                                      const std::vector<int32_t>& skip, const std::vector<uint32_t>& zw, std::optional<G> grid = std::nullopt) {
            bool unsupported = false;
            const size_t bad = run_net(bits, dev(), DataType::FLOAT32, M, 64, Ns, acts, seed, -1.f, 1.f, grid, {}, {bias, skip, 1.0f, &unsupported, zw});
            EXPECT_FALSE(unsupported) << "all-zero weights must be a supported run";
            return bad;
        };
        EXPECT_EQ(zero_weights(32, {64, 32}, {A::ReLU, A::None}, 611, {1, 1}, {}, {1, 0}), 0u);
        EXPECT_EQ(zero_weights(32, {64, 64, 32}, {A::ReLU, A::None, A::None}, 612, {1, 1, 1}, {}, {0, 1, 0}), 0u);
        EXPECT_EQ(zero_weights(32, {64, 64, 64}, {A::ReLU, A::ReLU, A::None}, 613, {0, 1, 0}, {no, 0, no}, {0, 1, 0}), 0u);  // (it adds its own input: the shift is 0)
        EXPECT_EQ(zero_weights(32, {64, 64, 64}, {A::None, A::Gelu, A::Softmax}, 614, {1, 1, 1}, {}, {1, 0, 0}), 0u);
        EXPECT_EQ(zero_weights(32, {64, 64, 32}, {A::ReLU, A::None, A::None}, 615, {0, 0, 0}, {}, {0, 1, 0}), 0u);  // (no bias: everything after it is zero)
        EXPECT_EQ(zero_weights(64, {64, 64, 64}, {A::ReLU, A::ReLU, A::None}, 616, {1, 1, 1}, {no, 0, no}, {0, 1, 0}, G{2, 2}), 0u);
    }
}

// A skip connection whose source is FINER than the accumulator (a negative shift: large weights make the accumulator coarse): the added
// values are rounded to the accumulator's exponent, RNE(a / 2^s), s up to 11 bits (beyond which every activation rounds to 0). Until
// round 13 such a run was refused. Weights scaled by 2^8 to 2^22 give shifts from about -1 to far below -11; the layer's own input, a
// saved earlier layer and the input of the network as the source; with a bias; 7 and 10 bits, f32 and bf16, one core and a grid.
TEST_F(ExecuteNetwork, SkipConnectionsFinerThanTheAccumulator) {
    using A = Activation;
    using G = zkml::prim::NetworkGrid;
    const int32_t no = zkml::prim::no_skip;
    const auto run = [&](uint32_t bits, DataType dtype, uint32_t M, uint32_t K0, const std::vector<uint32_t>& Ns, const std::vector<Activation>& acts, uint32_t seed,
                         const std::vector<uint32_t>& bias, const std::vector<int32_t>& skip, const std::vector<float>& scale, std::optional<G> grid = std::nullopt) {
        bool unsupported = false, rounded = false;
        const size_t bad = run_net(bits, dev(), dtype, M, K0, Ns, acts, seed, -1.f, 1.f, grid, {}, {bias, skip, 1.0f, &unsupported, {}, scale, &rounded});
        EXPECT_FALSE(unsupported) << "a negative shift must be a supported run";
        EXPECT_TRUE(rounded) << "the test data has no negative shift: nothing was rounded";
        return bad;
    };
    for (const uint32_t bits : {7u, 10u}) {
        SCOPED_TRACE("bits " + std::to_string(bits));
        // layer 0 adds the input of the network, for every size of the shift
        for (const float scale : {256.f, 512.f, 1024.f, 4096.f, 16384.f, 65536.f, 262144.f, 4194304.f}) {
            SCOPED_TRACE("weights times " + std::to_string(scale));
            EXPECT_EQ(run(bits, DataType::FLOAT32, 32, 64, {64}, {A::None}, 701, {}, {-1}, {scale}), 0u);
            EXPECT_EQ(run(bits, DataType::FLOAT32, 32, 64, {64}, {A::ReLU}, 702, {1}, {-1}, {scale}), 0u);
        }
        // a later layer adds a saved earlier layer, and the input of the network; with a bias; bf16
        EXPECT_EQ(run(bits, DataType::FLOAT32, 32, 64, {64, 64, 64}, {A::ReLU, A::ReLU, A::None}, 703, {}, {no, no, 0}, {1.f, 1.f, 2048.f}), 0u);
        EXPECT_EQ(run(bits, DataType::FLOAT32, 64, 64, {64, 64, 64, 32}, {A::ReLU, A::None, A::ReLU, A::None}, 704, {1, 1, 1, 1}, {no, -1, 1, no}, {1.f, 1024.f, 512.f, 1.f}), 0u);
        EXPECT_EQ(run(bits, DataType::BFLOAT16, 32, 64, {64, 64}, {A::ReLU, A::None}, 705, {1, 1}, {no, 0}, {1.f, 4096.f}), 0u);
        // one layer with a negative shift and one with a positive one; a table activation and a softmax around them
        EXPECT_EQ(run(bits, DataType::FLOAT32, 32, 64, {64, 64, 64, 64}, {A::None, A::Gelu, A::None, A::Softmax}, 706, {1, 0, 1, 1}, {-1, no, 1, no}, {1024.f, 1.f, 1.f, 1.f}), 0u);
        // wider than one block of the matmul, more tile rows
        EXPECT_EQ(run(bits, DataType::FLOAT32, 96, 256, {256, 256}, {A::ReLU, A::None}, 707, {1, 0}, {-1, 0}, {2048.f, 512.f}), 0u);
        // on grids of cores
        EXPECT_EQ(run(bits, DataType::FLOAT32, 64, 64, {64, 64, 64}, {A::ReLU, A::ReLU, A::None}, 708, {1, 1, 1}, {-1, no, 0}, {1024.f, 1.f, 4096.f}, G{2, 2}), 0u);
        EXPECT_EQ(run(bits, DataType::FLOAT32, 64, 128, {128, 128}, {A::ReLU, A::None}, 709, {}, {-1, 0}, {512.f, 16384.f}, G{2, 4}), 0u);
    }
}

// Bias and skip connections on grids of cores: the same results as the reference (which is what one core gives).
TEST_F(ExecuteNetwork, BiasAndSkipConnectionsOnAGrid) {
    using A = Activation;
    using G = zkml::prim::NetworkGrid;
    const int32_t no = zkml::prim::no_skip;
    for (const uint32_t bits : {7u, 10u}) {
        SCOPED_TRACE("bits " + std::to_string(bits));
        EXPECT_EQ(run_skip(bits, dev(), DataType::FLOAT32, 64, 64, {64}, {A::None}, 501, {1}, {}, G{2, 1}), 0u);
        EXPECT_EQ(run_skip(bits, dev(), DataType::FLOAT32, 32, 64, {64}, {A::ReLU}, 502, {1}, {-1}, G{1, 2}), 0u);
        EXPECT_EQ(run_skip(bits, dev(), DataType::FLOAT32, 64, 128, {128, 64, 128}, {A::ReLU, A::ReLU, A::None}, 503, {1, 1, 1}, {}, G{2, 2}), 0u);
        // residual blocks: batch split, column split, both
        const std::vector<uint32_t> Ns = {128, 128, 128, 128, 128, 64};
        const std::vector<A> acts = {A::ReLU, A::ReLU, A::ReLU, A::ReLU, A::ReLU, A::None};
        const std::vector<int32_t> skip = {no, no, 0, no, 2, no};
        EXPECT_EQ(run_skip(bits, dev(), DataType::FLOAT32, 128, 128, Ns, acts, 504, {}, skip, G{4, 1}), 0u);
        EXPECT_EQ(run_skip(bits, dev(), DataType::FLOAT32, 32, 128, Ns, acts, 505, {1, 1, 1, 1, 1, 1}, skip, G{1, 2}), 0u);
        EXPECT_EQ(run_skip(bits, dev(), DataType::BFLOAT16, 128, 128, Ns, acts, 506, {1, 1, 1, 1, 1, 1}, skip, G{4, 2}), 0u);
        // the input of the network as a source, a layer's own input, a gelu inside, a softmax at the end; three tiles per slice
        EXPECT_EQ(
            run_skip(bits, dev(), DataType::FLOAT32, 96, 96, {96, 96, 192, 96, 96}, {A::None, A::None, A::Gelu, A::None, A::Softmax}, 507, {1, 1, 1, 1, 1},
                     {no, -1, no, 1, 3}, G{3, 1}),
            0u);
        EXPECT_EQ(
            run_skip(bits, dev(), DataType::FLOAT32, 64, 128, {128, 128, 256, 128, 128}, {A::None, A::None, A::Gelu, A::None, A::None}, 508, {1, 0, 1, 1, 0},
                     {no, -1, no, 1, 3}, G{2, 4}),
            0u);
        // a deep chain of residual blocks with biases
        std::vector<uint32_t> deepN(24, 64);
        std::vector<A> deepA(24, A::ReLU);
        std::vector<int32_t> deepS(24, no);
        for (int l = 2; l < 24; l += 2) {
            deepS[l] = l - 2;
        }
        deepA.back() = A::None;
        EXPECT_EQ(run_skip(bits, dev(), DataType::FLOAT32, 64, 64, deepN, deepA, 509, std::vector<uint32_t>(24, 1), deepS, G{2, 2}), 0u);
        EXPECT_EQ(run_skip(bits, dev(), DataType::FLOAT32, 64, 64, deepN, deepA, 509, std::vector<uint32_t>(24, 1), deepS, G{1, 1}), 0u);
    }
}

// What a skip connection cannot be is refused.
TEST_F(ExecuteNetwork, SkipConnectionLimits) {
    using A = Activation;
    const int32_t no = zkml::prim::no_skip;
    const uint32_t M = 32;
    Tensor tx = to_device(uniform(M * 64, 9, -1.f, 1.f), M, 64);
    auto w = [&](uint32_t k, uint32_t n, uint32_t seed) { return to_device(uniform(k * n, seed, -1.f, 1.f), k, n); };
    auto run = [&](const std::vector<Tensor>& ws, const std::vector<A>& acts, const std::vector<int32_t>& skip) {
        return zkml::prim::execute_network(tx, ws, acts, std::nullopt, {}, std::nullopt, zkml::prim::NetworkGrid{1, 1}, 7, {}, skip);
    };
    const std::vector<Tensor> same = {w(64, 64, 1), w(64, 64, 2), w(64, 64, 3), w(64, 64, 4)};
    EXPECT_NO_THROW(run(same, {A::ReLU, A::ReLU, A::ReLU, A::None}, {no, no, 0, 1}));
    EXPECT_ANY_THROW(run(same, {A::ReLU, A::ReLU, A::ReLU, A::None}, {no, 1, no, no}));    // itself
    EXPECT_ANY_THROW(run(same, {A::ReLU, A::ReLU, A::ReLU, A::None}, {no, 2, no, no}));    // a later layer
    EXPECT_ANY_THROW(run(same, {A::ReLU, A::ReLU, A::ReLU, A::None}, {no, -3, no, no}));   // not a layer
    EXPECT_ANY_THROW(run(same, {A::ReLU, A::ReLU, A::ReLU, A::None}, {no, no, 0}));        // one entry per layer
    EXPECT_ANY_THROW(run(same, {A::Gelu, A::ReLU, A::ReLU, A::None}, {no, no, 0, no}));    // a saved source with a table activation
    EXPECT_NO_THROW(run(same, {A::Gelu, A::ReLU, A::ReLU, A::None}, {no, 0, no, no}));     // (the layer's own input may have one)
    const std::vector<Tensor> widths = {w(64, 32, 5), w(32, 64, 6)};
    EXPECT_ANY_THROW(run(widths, {A::ReLU, A::None}, {no, 0}));                            // 32 features added to 64
    EXPECT_NO_THROW(run(widths, {A::ReLU, A::None}, {no, -1}));                            // the input has 64
    // three saved copies alive at once
    const std::vector<Tensor> deep = {w(64, 64, 1), w(64, 64, 2), w(64, 64, 3), w(64, 64, 4), w(64, 64, 5), w(64, 64, 6)};
    EXPECT_ANY_THROW(run(deep, std::vector<A>(6, A::None), {no, no, no, 0, 1, -1}));
    // a bias: the weight tensor has its tile row
    EXPECT_ANY_THROW(zkml::prim::execute_network(tx, {w(64, 64, 1)}, {A::None}, std::nullopt, {}, std::nullopt, zkml::prim::NetworkGrid{1, 1}, 7, {1}, {}));
    EXPECT_NO_THROW(zkml::prim::execute_network(tx, {w(96, 64, 1)}, {A::None}, std::nullopt, {}, std::nullopt, zkml::prim::NetworkGrid{1, 1}, 7, {1}, {}));
    EXPECT_ANY_THROW(zkml::prim::execute_network(tx, {w(96, 64, 1)}, {A::None}, std::nullopt, {}, std::nullopt, zkml::prim::NetworkGrid{1, 1}, 7, {1, 0}, {}));
}

// The same on grids of cores: batch splits, column splits, both, layers of different widths, a layer wider than 1024 (which a grid of 7-bit
// activations cannot run: there only the float requantizer), fp32 and bf16.
TEST_F(ExecuteNetwork, WideActivationsOnAGrid) {
    using A = Activation;
    using G = zkml::prim::NetworkGrid;
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 64, 64, {64}, {A::None}, 21, -1.f, 1.f, G{2, 1}), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 64, {64}, {A::ReLU}, 22, -1.f, 1.f, G{1, 2}), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 64, 64, {128, 64, 64}, {A::ReLU, A::ReLU, A::None}, 23, -1.f, 1.f, G{2, 2}), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 128, 256, {256, 128, 384, 128}, {A::None, A::ReLU, A::None, A::ReLU}, 24, -1.f, 1.f, G{4, 4}), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 96, 96, {96, 192, 96}, {A::ReLU, A::None, A::ReLU}, 25, -1.f, 1.f, G{3, 3}), 0u);  // 3 tiles per slice: the ring wraps
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 64, 2048, {64, 64}, {A::ReLU, A::None}, 26, -1.f, 1.f, G{2, 2}), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 64, 64, {64, 64}, {A::ReLU, A::None}, 27, 0.f, 1e-3f, G{2, 2}), 0u);
    std::vector<Activation> deep(40, A::ReLU);
    deep.back() = A::None;
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 64, 64, std::vector<uint32_t>(40, 64), deep, 28, -1.f, 1.f, G{2, 2}), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::BFLOAT16, 128, 512, {512, 256, 64}, {A::ReLU, A::ReLU, A::None}, 29, -1.f, 1.f, G{4, 2}), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::BFLOAT16, 256, 128, {128, 128}, {A::None, A::ReLU}, 30, -1.f, 1.f, G{8, 4}), 0u);
}

// The table activations with 10-bit activations: every one, alone and between layers, over the exponents, on one core and on grids.
TEST(ActivationTables, WideChecksumsAndShape) {
    EXPECT_EQ(zkml::activation::checksum_wide(), zkml::activation_tables::wide::CHECKSUM);
    EXPECT_EQ(zkml::activation::softmax_checksum_wide(), zkml::activation_tables::wide::SOFTMAX_CHECKSUM);
    // the definitions in double precision (the tables are exact: a difference of one is a rounding of the double near a tie)
    using zkml::activation::Lut;
    size_t far = 0;
    for (int32_t e = zkml::activation_tables::wide::E_MIN; e <= zkml::activation_tables::wide::E_MAX; e++) {
        const uint32_t idx = zkml::activation::exponent_index_wide(e);
        const auto sg = zkml::activation::table_wide(Lut::Sigmoid, idx, 0), th = zkml::activation::table_wide(Lut::Tanh, idx, 0);
        const auto sw = zkml::activation::table_wide(Lut::Swish, idx, 0), ge = zkml::activation::table_wide(Lut::Gelu, idx, 0);
        for (int32_t r = -1023; r <= 1023; r++) {
            const double x = std::ldexp(static_cast<double>(r), -e), s = 1.0 / (1.0 + std::exp(-x));
            far += std::abs(sg[r + 1023] - std::min(1023.0, std::nearbyint(1024.0 * s))) > 1.0;
            far += std::abs(th[r + 1023] - std::clamp(std::nearbyint(1024.0 * std::tanh(x)), -1023.0, 1023.0)) > 1.0;
            far += std::abs(sw[r + 1023] - std::nearbyint(r * s)) > 1.0;
            far += std::abs(ge[r + 1023] - std::nearbyint(r * (1.0 + std::tanh(0.7978845608 * x * (1.0 + 0.044715 * x * x))) / 2.0)) > 1.0;
        }
    }
    EXPECT_EQ(far, 0u);
    const auto leaky = zkml::activation::table_wide(Lut::Leaky, 0, 0.25f);
    EXPECT_EQ(leaky[1023 + 1000], 1000);
    EXPECT_EQ(leaky[1023 - 1000], -250);
    EXPECT_EQ(leaky[1023 - 2], 0);   // 0.5 rounds to even
    EXPECT_EQ(leaky[1023 - 6], -2);  // 1.5 rounds to even
    const auto dev_table = zkml::activation::device_table_wide(leaky);
    EXPECT_EQ(dev_table[zkml::activation::wide_index(zkml::activation::wide_datum(-1000))], zkml::activation::wide_datum(-250));
    EXPECT_EQ(zkml::activation::wide_datum(0), 0u);
    EXPECT_EQ(zkml::activation::wide_datum(-1023), 0xC3FFu);
}

TEST_F(ExecuteNetwork, WideTableActivations) {
    using A = Activation;
    for (const A a : {A::Sigmoid, A::Tanh, A::Swish, A::Gelu, A::LeakyReLU, A::ReLU6, A::Sqrt, A::Rsqrt, A::Pow2, A::Pow3}) {
        std::printf("wide table activation %d\n", static_cast<int>(a));
        std::fflush(stdout);
        EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 64, {32}, {a}, 31, -1.f, 1.f, std::nullopt, {0.1f}), 0u) << "activation " << static_cast<int>(a);
        EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 64, 64, {96, 64, 32}, {a, a, a}, 32, -1.f, 1.f, std::nullopt, {0.3f, 0.01f, 1.0f}), 0u) << "activation " << static_cast<int>(a);
        EXPECT_EQ(run_wide(dev(), DataType::BFLOAT16, 32, 96, {64, 160}, {a, A::None}, 33, -2.f, 2.f, std::nullopt, {0.2f}), 0u) << "activation " << static_cast<int>(a);
    }
    EXPECT_EQ(
        run_wide(dev(), DataType::FLOAT32, 64, 64, {64, 96, 32, 64, 64, 32, 32}, {A::Gelu, A::ReLU, A::Sigmoid, A::LeakyReLU, A::Tanh, A::Swish, A::None}, 34, -1.f, 1.f,
                 std::nullopt, {0, 0, 0, 0.125f}),
        0u);
    // over the exponents: inputs from tiny to large move the exponent of the first layer through the range of the tables and past both ends
    for (int p = -24; p <= 10; p += 2) {
        const float s = std::ldexp(1.0f, p);
        EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 32, {32, 32}, {A::Gelu, A::Tanh}, 40 + p, -s, s), 0u) << "scale 2^" << p;
        EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 32, {32, 32}, {A::Sigmoid, A::Swish}, 80 + p, -s, s), 0u) << "scale 2^" << p;
    }
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 32, {32, 32}, {A::Tanh, A::Gelu}, 35, 0.f, 0.f), 0u);  // zeros
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 2048, {64, 32}, {A::Gelu, A::Sigmoid}, 36), 0u);         // a wide layer
}

TEST_F(ExecuteNetwork, WideTableActivationsOnAGrid) {
    using A = Activation;
    using G = zkml::prim::NetworkGrid;
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 64, 64, {64, 64}, {A::Gelu, A::None}, 51, -1.f, 1.f, G{2, 2}), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 128, 128, {256, 128, 128, 64}, {A::Tanh, A::Swish, A::LeakyReLU, A::Sigmoid}, 52, -1.f, 1.f, G{4, 2}, {0, 0, 0.2f}), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::BFLOAT16, 96, 96, {96, 192, 96}, {A::Gelu, A::ReLU, A::Gelu}, 53, -1.f, 1.f, G{3, 3}), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 64, 128, {128, 128}, {A::Sigmoid, A::Gelu}, 54, -1.f, 1.f, G{1, 4}), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 128, 64, {64, 64}, {A::Swish, A::Tanh}, 55, -1.f, 1.f, G{4, 1}), 0u);
}

// The softmax with 10-bit activations: as an output and between layers, narrow and wide rows (up to the 1024 features), over the exponents,
// on one core and on grids (where a row is spread over the cores of a grid row).
TEST(ActivationTables, WideSoftmaxRows) {
    const std::vector<int32_t> lone = {-1023, 1023, -1023, 0};
    EXPECT_EQ(zkml::activation::softmax_row_wide(lone.data(), 4, zkml::activation::softmax_exponent_index_wide(0)), (std::vector<int32_t>{0, 1023, 0, 0}));
    const std::vector<int32_t> flat = {5, 5, 5, 5};
    EXPECT_EQ(zkml::activation::softmax_row_wide(flat.data(), 4, 3), (std::vector<int32_t>{256, 256, 256, 256}));
    // against the definition in double precision, on random rows at every exponent (the table is exact, the division is in integers)
    std::vector<int32_t> r(96);
    uint32_t s = 12345;
    size_t far = 0;
    for (int32_t e = zkml::activation_tables::wide::SOFTMAX_E_MIN - 1; e <= zkml::activation_tables::wide::SOFTMAX_E_MAX + 1; e++) {
        for (auto& v : r) {
            s = s * 1664525u + 1013904223u;
            v = static_cast<int32_t>((s >> 8) % 2047) - 1023;
        }
        const auto out = zkml::activation::softmax_row_wide(r.data(), r.size(), zkml::activation::softmax_exponent_index_wide(e));
        const int32_t m = *std::max_element(r.begin(), r.end());
        double sum = 0;
        for (const int32_t v : r) {
            sum += std::exp(std::ldexp(static_cast<double>(v - m), -e));
        }
        for (size_t j = 0; j < r.size(); j++) {
            far += std::abs(out[j] - std::min(1023.0, 1024.0 * std::exp(std::ldexp(static_cast<double>(r[j] - m), -e)) / sum)) > 1.0;
        }
    }
    EXPECT_EQ(far, 0u);
}

TEST_F(ExecuteNetwork, WideSoftmax) {
    using A = Activation;
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 64, {32}, {A::Softmax}, 61), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 64, 64, {64, 96}, {A::ReLU, A::Softmax}, 62), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 64, 64, {64, 32, 64}, {A::Softmax, A::ReLU, A::Softmax}, 63), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::BFLOAT16, 32, 128, {128, 256, 32}, {A::Gelu, A::Softmax, A::None}, 64), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 64, {1024}, {A::Softmax}, 65), 0u);  // the widest
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 32, {160}, {A::Softmax}, 66), 0u);
    for (int p = -26; p <= 8; p += 2) {
        const float s = std::ldexp(1.0f, p);
        EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 32, {64}, {A::Softmax}, 100 + p, -s, s), 0u) << "scale 2^" << p;
    }
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 32, {32, 32}, {A::Softmax, A::Softmax}, 67, 0.f, 0.f), 0u);  // zeros: a flat row
    EXPECT_ANY_THROW(run_wide(dev(), DataType::FLOAT32, 32, 32, {1056}, {A::Softmax}, 68));  // more than 1024 features
}

TEST_F(ExecuteNetwork, WideSoftmaxOnAGrid) {
    using A = Activation;
    using G = zkml::prim::NetworkGrid;
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 64, 64, {64}, {A::Softmax}, 71, -1.f, 1.f, G{2, 1}), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 64, {64}, {A::Softmax}, 72, -1.f, 1.f, G{1, 2}), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 64, 64, {128, 64, 64}, {A::ReLU, A::Softmax, A::Softmax}, 73, -1.f, 1.f, G{2, 2}), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::BFLOAT16, 128, 128, {256, 512, 128}, {A::Softmax, A::Gelu, A::Softmax}, 74, -1.f, 1.f, G{4, 4}), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 96, 96, {96, 192}, {A::Softmax, A::Softmax}, 75, -1.f, 1.f, G{3, 3}), 0u);
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 64, 64, {1024}, {A::Softmax}, 76, -1.f, 1.f, G{2, 4}), 0u);  // slices of 8 tiles
    EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 32, 64, {512, 512}, {A::Softmax, A::None}, 77, -1.f, 1.f, G{1, 16}), 0u);
}

// What the 10-bit option does not do is refused, with an error, not computed wrongly.
TEST_F(ExecuteNetwork, WideActivationsLimits) {
    const uint32_t M = 32, K = 32;
    Tensor tx = to_device(uniform(M * K, 9, -1.f, 1.f), M, K);
    std::vector<Tensor> ws = {to_device(uniform(K * K, 10, -1.f, 1.f), K, K)};
    using A = Activation;
    // a bank of tables made for the other width is refused
    const auto narrow_bank = zkml::prim::make_activation_bank(dev(), {A::Gelu});
    EXPECT_ANY_THROW(zkml::prim::execute_network(tx, ws, std::vector<A>{A::Gelu}, std::nullopt, {}, narrow_bank, std::nullopt, 10));
    const auto wide_bank = zkml::prim::make_activation_bank(dev(), {A::Gelu}, {}, 10);
    EXPECT_ANY_THROW(zkml::prim::execute_network(tx, ws, std::vector<A>{A::Gelu}, std::nullopt, {}, wide_bank, std::nullopt, 7));
    EXPECT_NO_THROW(zkml::prim::execute_network(tx, ws, std::vector<A>{A::Gelu}, std::nullopt, {}, wide_bank, std::nullopt, 10));
    EXPECT_ANY_THROW(zkml::prim::execute_network(tx, ws, std::vector<A>{A::ReLU}, std::nullopt, {}, std::nullopt, std::nullopt, 9));  // 7 or 10
    EXPECT_NO_THROW(zkml::prim::execute_network(tx, ws, std::vector<A>{A::ReLU}, std::nullopt, {}, std::nullopt, std::nullopt, 10));
    // K above 2048, the limit of the proof (fine with 7 bits)
    const uint32_t big = 2080;
    Tensor bx = to_device(uniform(M * big, 11, -1.f, 1.f), M, big);
    std::vector<Tensor> bw = {to_device(uniform(big * 32, 12, -1.f, 1.f), big, 32)};
    EXPECT_ANY_THROW(zkml::prim::execute_network(bx, bw, std::vector<A>{A::ReLU}, std::nullopt, {}, std::nullopt, std::nullopt, 10));
    EXPECT_NO_THROW(zkml::prim::execute_network(bx, bw, std::vector<A>{A::ReLU}, std::nullopt, {}, std::nullopt, std::nullopt, 7));
}

TEST_F(ExecuteNetwork, ProgramCache) {
    const uint32_t M = 32, K = 64;
    const std::vector<uint32_t> Ns = {64, 32};
    const std::vector<Activation> acts = {Activation::ReLU, Activation::None};
    run("first call", uniform(M * K, 7, -2.f, 2.f), make_weights(K, Ns, 700), M, K, Ns, acts);
    const size_t entries = dev()->num_program_cache_entries();
    run("cache hit, new data", uniform(M * K, 8, -1.f, 1.f), make_weights(K, Ns, 800), M, K, Ns, acts);
    EXPECT_EQ(dev()->num_program_cache_entries(), entries);
}

TEST_F(ExecuteNetwork, Rejected) {
    const uint32_t M = 32, K = 32;
    Tensor tx = to_device(uniform(M * K, 9, -1.f, 1.f), M, K);
    Tensor w_ok = to_device(uniform(K * 32, 10, -1.f, 1.f), K, 32);
    Tensor w_bad = to_device(uniform(64 * 32, 11, -1.f, 1.f), 64, 32);  // K = 64 but the previous layer has 32 outputs
    EXPECT_ANY_THROW(zkml::prim::execute_network(tx, {w_ok, w_bad}, Activation::ReLU));
    EXPECT_ANY_THROW(zkml::prim::execute_network(tx, {}, Activation::ReLU));
    EXPECT_ANY_THROW(
        zkml::prim::execute_network(tx, {w_ok}, std::vector<Activation>{Activation::ReLU, Activation::None}));
}

TEST_F(ExecuteNetworkBf16, ThreeLayers) {
    const uint32_t M = 64, K = 64;
    const std::vector<uint32_t> Ns = {128, 64, 32};
    run("bf16, 3 layers",
        uniform(static_cast<size_t>(M) * K, 12, -2.f, 2.f),
        make_weights(K, Ns, 900),
        M,
        K,
        Ns,
        {Activation::ReLU, Activation::ReLU, Activation::None});
}

// ---- the table activations ----

namespace {

const std::vector<Activation> table_activations = {
    Activation::Sigmoid, Activation::Tanh, Activation::Swish, Activation::Gelu, Activation::LeakyReLU, Activation::ReLU6,
    // (the exponent of their output follows from that of their input; exp, which needs small values, has a test of its own)
    Activation::Sqrt, Activation::Rsqrt, Activation::Pow2, Activation::Pow3, Activation::Pow5};

const char* name_of(Activation a) {
    switch (a) {
        case Activation::None: return "none";
        case Activation::ReLU: return "relu";
        case Activation::Sigmoid: return "sigmoid";
        case Activation::Tanh: return "tanh";
        case Activation::Swish: return "swish";
        case Activation::Gelu: return "gelu";
        case Activation::LeakyReLU: return "leaky_relu";
        case Activation::Softmax: return "softmax";
        case Activation::ReLU6: return "relu6";
        case Activation::Sqrt: return "sqrt";
        case Activation::Rsqrt: return "rsqrt";
        case Activation::Exp: return "exp";
        case Activation::Pow2: return "pow2";
        case Activation::Pow3: return "pow3";
        case Activation::Pow4: return "pow4";
        case Activation::Pow5: return "pow5";
    }
    return "?";
}

long double rne(long double v) { return std::nearbyintl(v); }

}  // namespace

// Host only: the generated tables against the formulas, evaluated independently in long double. The generator works with 400 digits; here an
// entry is compared whenever the long double value is not within 1e-9 of a rounding tie (which must be nearly all of them).
TEST(ActivationTables, MatchTheFormulas) {
    namespace at = zkml::activation_tables;
    EXPECT_EQ(zkml::activation::checksum(), at::CHECKSUM);
    size_t compared = 0, skipped = 0;
    for (uint32_t kind = 0; kind < at::N_KINDS; kind++) {
        for (int32_t e = at::E_MIN; e <= at::E_MAX; e++) {
            for (int32_t r = -127; r <= 127; r++) {
                const long double x = std::ldexp(static_cast<long double>(r), -e);
                const long double sig = 1.0L / (1.0L + std::exp(-x));
                long double v = 0;
                switch (static_cast<zkml::activation::Lut>(kind)) {
                    case zkml::activation::Lut::Sigmoid: v = 128.0L * sig; break;
                    case zkml::activation::Lut::Tanh: v = 128.0L * std::tanh(x); break;
                    case zkml::activation::Lut::Swish: v = r * sig; break;
                    default: v = r * (1.0L + std::tanh(0.7978845608L * x * (1.0L + 0.044715L * x * x))) / 2.0L; break;
                }
                if (std::fabs(v - std::floor(v) - 0.5L) < 1e-9L) {
                    skipped++;
                    continue;
                }
                const long double want = std::clamp(rne(v), -127.0L, 127.0L);
                ASSERT_EQ(static_cast<long double>(at::TABLES[kind][e - at::E_MIN][r + 127]), want) << "kind " << kind << " e " << e << " r " << r;
                compared++;
            }
        }
    }
    std::printf("activation tables: %zu entries compared, %zu too close to a tie for long double\n", compared, skipped);
    EXPECT_LT(skipped, 200u);  // f(0) of the swish / gelu rows are exact, a few r * 0.5 ties at the largest exponents
    // the exponent is clamped to the generated range
    EXPECT_EQ(zkml::activation::exponent_index(-1000), 0u);
    EXPECT_EQ(zkml::activation::exponent_index(at::E_MIN), 0u);
    EXPECT_EQ(zkml::activation::exponent_index(at::E_MAX + 500), at::N_E - 1);
}

// Host only: the ReLU6 against its definition in long double, for every exponent of the tables and both widths: the value 6 in units of
// 2^-e, rounded half to even, is the level; below it a positive value is itself.
TEST(ActivationTables, Relu6) {
    namespace at = zkml::activation_tables;
    using zkml::activation::Lut;
    ASSERT_EQ(zkml::activation::tables_of(Lut::Relu6), at::N_E);
    ASSERT_EQ(zkml::activation::tables_of_wide(Lut::Relu6), at::wide::N_E);
    for (const bool wide : {false, true}) {
        const int32_t q = wide ? 1023 : 127, e_min = wide ? at::wide::E_MIN : at::E_MIN, e_max = wide ? at::wide::E_MAX : at::E_MAX;
        for (int32_t e = e_min; e <= e_max; e++) {
            const long double six = std::ldexp(6.0L, e);  // 0.75, 1.5, 3, 6, 12, ...: 1.5 is the only tie (rounds to 2)
            const long double level = std::nearbyintl(six);
            std::vector<int32_t> t;
            if (wide) {
                for (const int16_t v : zkml::activation::table_wide(Lut::Relu6, e - e_min, 0.0f)) {
                    t.push_back(v);
                }
            } else {
                for (const int8_t v : zkml::activation::table(Lut::Relu6, e - e_min, 0.0f)) {
                    t.push_back(v);
                }
            }
            ASSERT_EQ(t.size(), static_cast<size_t>(2 * q + 1));
            for (int32_t r = -q; r <= q; r++) {
                const long double want = r <= 0 ? 0.0L : std::min(static_cast<long double>(r), level);
                ASSERT_EQ(static_cast<long double>(t[r + q]), want) << (wide ? "wide" : "narrow") << " e " << e << " r " << r;
            }
        }
    }
    // the levels: 6 is 96 at the exponent 4 (the last one that cuts 7-bit values) and 768 at 7 (the last one for 10 bits)
    EXPECT_EQ(zkml::activation::table(Lut::Relu6, 4 - at::E_MIN, 0.0f)[127 + 127], 96);
    EXPECT_EQ(zkml::activation::table(Lut::Relu6, 5 - at::E_MIN, 0.0f)[127 + 127], 127);
    EXPECT_EQ(zkml::activation::table_wide(Lut::Relu6, 7 - at::wide::E_MIN, 0.0f)[1023 + 1023], 768);
    EXPECT_EQ(zkml::activation::table_wide(Lut::Relu6, 8 - at::wide::E_MIN, 0.0f)[1023 + 1023], 1023);
    EXPECT_EQ(zkml::activation::table(Lut::Relu6, 0, 0.0f)[127 + 1], 1);    // e = -3: RNE(0.75) = 1
    EXPECT_EQ(zkml::activation::table(Lut::Relu6, 1, 0.0f)[127 + 5], 2);    // e = -2: RNE(1.5) = 2
    EXPECT_EQ(zkml::activation::table(Lut::Relu6, 0, 0.0f)[127 - 9], 0);
}

// Host only: the leaky ReLU in integers against the definition, and the device's view of a table (sign-magnitude bytes).
TEST(ActivationTables, LeakyAndSignMagnitude) {
    for (const float slope : {0.0f, 0.01f, 0.2f, 0.25f, 0.3f, 0.5f, 1.0f, 1e-30f, 0.99999994f}) {
        const auto t = zkml::activation::table(zkml::activation::Lut::Leaky, 0, slope);
        for (int32_t r = -127; r <= 127; r++) {
            // exact in double: |r| * slope is a 31-bit integer times a power of two; nearbyint rounds half to even
            const int32_t want = r >= 0 ? r : -static_cast<int32_t>(std::nearbyint(static_cast<double>(-r) * static_cast<double>(slope)));
            ASSERT_EQ(t[r + 127], want) << "slope " << slope << " r " << r;
        }
        const auto sm = zkml::activation::sign_magnitude_table(t);
        EXPECT_EQ(sm[0x80], sm[0x00]);  // -0 is 0
        for (uint32_t b = 0; b < 256; b++) {
            EXPECT_EQ(decode_byte(sm[b]), t[decode_byte(static_cast<uint8_t>(b)) + 127]);
            EXPECT_NE(sm[b], 0x80);
        }
    }
    EXPECT_ANY_THROW(zkml::activation::table(zkml::activation::Lut::Leaky, 0, 1.5f));
    EXPECT_ANY_THROW(zkml::activation::table(zkml::activation::Lut::Leaky, 0, -0.1f));
    EXPECT_ANY_THROW(zkml::activation::table(zkml::activation::Lut::Leaky, 0, std::nanf("")));
    // the layout of the bank: an exponent-dependent activation is shared, every leaky layer has its own table
    const auto layout = zkml::prim::LutLayout::make(
        {Activation::Tanh, Activation::ReLU, Activation::LeakyReLU, Activation::Tanh, Activation::LeakyReLU, Activation::Gelu});
    const uint32_t ne = zkml::activation_tables::N_E;
    EXPECT_EQ(layout.base, (std::vector<uint32_t>{0, zkml::network::no_lut, ne, 0, ne + 1, ne + 2}));
    EXPECT_EQ(layout.tables, 2 * ne + 2);
    EXPECT_EQ(layout.fixed, (std::vector<uint32_t>{1, 0, 0, 1, 0, 0}));
}

TEST_F(ExecuteNetwork, EachTableActivationOneLayer) {
    // One layer, the activation on the output of the network; several sizes.
    for (const Activation a : table_activations) {
        for (const auto& [M, K, N] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{{32, 32, 32}, {64, 96, 160}, {96, 64, 32}}) {
            run(std::string("one layer ") + name_of(a),
                uniform(static_cast<size_t>(M) * K, 20, -2.f, 2.f),
                make_weights(K, {N}, 2000),
                M,
                K,
                {N},
                {a},
                {0.1f});
        }
    }
}

TEST_F(ExecuteNetwork, ExpActivation) {
    // exp is for small values (of a value of 10 or more its output leaves the exponents a later layer can have): small inputs, on the
    // output of the network and between layers, 7 and 10 bits.
    for (const float scale : {0.01f, 0.03f, 0.1f}) {
        run("one layer exp", uniform(64 * 64, 25, -scale, scale), make_weights(64, {96}, 2100), 64, 64, {96}, {Activation::Exp}, {});
        run("exp between layers", uniform(64 * 64, 26, -scale, scale), make_weights(64, {64, 32}, 2101), 64, 64, {64, 32}, {Activation::Exp, Activation::None}, {});
        EXPECT_EQ(run_wide(dev(), DataType::FLOAT32, 64, 64, {64, 32}, {Activation::Exp, Activation::None}, 27, -scale, scale), 0u);
    }
}

TEST_F(ExecuteNetwork, EachTableActivationBetweenLayers) {
    // The activation between the layers: its output is the quantized input of the next layer (with the exponent 7 after a sigmoid or a tanh).
    const uint32_t M = 64, K = 64;
    const std::vector<uint32_t> Ns = {128, 96, 32};
    for (const Activation a : table_activations) {
        run(std::string("3 layers ") + name_of(a),
            uniform(static_cast<size_t>(M) * K, 21, -2.f, 2.f),
            make_weights(K, Ns, 2100),
            M,
            K,
            Ns,
            {a, a, Activation::None},
            {0.01f, 0.3f, 0.0f});
    }
}

TEST_F(ExecuteNetwork, MixedActivations) {
    // Every activation in one network, changing widths, an even and an odd number of layers (the ping-pong buffers).
    const uint32_t M = 64, K = 32;
    const std::vector<Activation> acts = {
        Activation::ReLU, Activation::Sigmoid, Activation::Swish, Activation::LeakyReLU, Activation::Tanh, Activation::Gelu,
        Activation::LeakyReLU, Activation::None, Activation::Gelu};
    const std::vector<float> slopes = {0, 0, 0, 0.2f, 0, 0, 0.05f, 0, 0};
    const std::vector<uint32_t> Ns = {96, 32, 160, 64, 32, 128, 64, 96, 32};
    run("9 layers, mixed", uniform(static_cast<size_t>(M) * K, 22, -2.f, 2.f), make_weights(K, Ns, 2200), M, K, Ns, acts, slopes);
    const std::vector<Activation> acts8(acts.begin(), acts.begin() + 8);
    const std::vector<uint32_t> Ns8(Ns.begin(), Ns.begin() + 8);
    run("8 layers, mixed", uniform(static_cast<size_t>(M) * K, 23, -1.f, 1.f), make_weights(K, Ns8, 2300), M, K, Ns8, acts8, slopes);
}

TEST_F(ExecuteNetwork, TableActivationsOverTheExponents) {
    // The table depends on the exponent of the layer, which follows the magnitudes of the input and of the weights: scale them over many
    // orders of magnitude, so that every table of the range (and the clamping below and above it) is used.
    const uint32_t M = 32, K = 32;
    const std::vector<uint32_t> Ns = {64, 32};
    std::vector<bool> seen(zkml::activation_tables::N_E, false);
    bool below = false, above = false;
    for (int p = -22; p <= 14; p++) {
        auto x = uniform(static_cast<size_t>(M) * K, 30 + p, -1.f, 1.f);
        for (auto& v : x) {
            v = std::ldexp(v, p);
        }
        for (const Activation a : {Activation::Sigmoid, Activation::Tanh, Activation::Swish, Activation::Gelu}) {
            std::vector<int64_t> exps;
            run(std::string("scale 2^") + std::to_string(p) + " " + name_of(a), x, make_weights(K, Ns, 2400), M, K, Ns, {a, a}, {}, &exps);
            const int64_t e = exps[0];
            below = below || e < zkml::activation_tables::E_MIN;
            above = above || e > zkml::activation_tables::E_MAX;
            seen[zkml::activation::exponent_index(e)] = true;
        }
    }
    EXPECT_TRUE(below && above) << "the exponents of the test do not leave the generated range on both sides";
    EXPECT_TRUE(std::all_of(seen.begin(), seen.end(), [](bool b) { return b; })) << "not every table was used";
}

TEST_F(ExecuteNetwork, TableActivationsOnZeros) {
    // All-zero accumulators (zero input, or zero weights): the requantized values are 0 and the output is T[0] (64 for the sigmoid).
    const uint32_t M = 32, K = 32;
    const std::vector<uint32_t> Ns = {32, 32};
    const std::vector<float> zeros(static_cast<size_t>(M) * K, 0.0f);
    for (const Activation a : table_activations) {
        run(std::string("zero input ") + name_of(a), zeros, make_weights(K, Ns, 2500), M, K, Ns, {a, a}, {0.1f, 0.1f});
        auto ws = make_weights(K, Ns, 2600);
        std::fill(ws[0].begin(), ws[0].end(), 0.0f);
        run(std::string("zero weights ") + name_of(a), uniform(static_cast<size_t>(M) * K, 26, -2.f, 2.f), ws, M, K, Ns, {a, Activation::None}, {0.1f});
    }
}

TEST_F(ExecuteNetwork, TableActivationsWideLayer) {
    // K > 1024: the integer requantizer (the float one needs K * 127 * 127 <= 2^24), whose bytes go through the UInt8 packer.
    const uint32_t M = 32, K = 1088;
    const std::vector<uint32_t> Ns = {32, 32};
    for (const Activation a : {Activation::Tanh, Activation::Swish, Activation::LeakyReLU}) {
        run(std::string("K = 1088 ") + name_of(a),
            uniform(static_cast<size_t>(M) * K, 27, -2.f, 2.f),
            make_weights(K, Ns, 2700),
            M,
            K,
            Ns,
            {a, a},
            {0.25f, 0.25f});
    }
}

TEST_F(ExecuteNetwork, TableActivationsProgramCacheAndBank) {
    // The program depends on the activations, not on the slopes or the data: another slope is a cache hit with other tables.
    const uint32_t M = 32, K = 64;
    const std::vector<uint32_t> Ns = {64, 32};
    const std::vector<Activation> acts = {Activation::LeakyReLU, Activation::Sigmoid};
    run("leaky 0.1", uniform(M * K, 28, -2.f, 2.f), make_weights(K, Ns, 2800), M, K, Ns, acts, {0.1f});
    const size_t entries = dev()->num_program_cache_entries();
    run("leaky 0.4, cache hit", uniform(M * K, 29, -1.f, 1.f), make_weights(K, Ns, 2900), M, K, Ns, acts, {0.4f});
    EXPECT_EQ(dev()->num_program_cache_entries(), entries);
    // a bank made once is reused; a missing slope and a bank of the wrong size are refused
    const auto x = uniform(M * K, 28, -2.f, 2.f);
    const auto ws = make_weights(K, Ns, 2800);
    Tensor tx = to_device(x, M, K);
    std::vector<Tensor> tws = {to_device(ws[0], K, 64), to_device(ws[1], 64, 32)};
    const auto bank = zkml::prim::make_activation_bank(dev(), acts, {0.1f});
    ASSERT_TRUE(bank.has_value());
    const auto a = zkml::prim::execute_network(tx, tws, acts, std::nullopt, {0.1f}, bank);
    const auto b = zkml::prim::execute_network(tx, tws, acts, std::nullopt, {0.1f});
    EXPECT_EQ(a.out.to_vector<uint8_t>(), b.out.to_vector<uint8_t>());
    EXPECT_FALSE(zkml::prim::make_activation_bank(dev(), {Activation::ReLU, Activation::None}).has_value());
    EXPECT_ANY_THROW(zkml::prim::execute_network(tx, tws, acts));  // no slope
    EXPECT_ANY_THROW(zkml::prim::execute_network(tx, tws, acts, std::nullopt, {2.0f}));
    const auto small = zkml::prim::make_activation_bank(dev(), {Activation::LeakyReLU}, {0.1f});
    EXPECT_ANY_THROW(zkml::prim::execute_network(tx, tws, acts, std::nullopt, {0.1f}, small));
    // a bank of the right shape made for another slope, or for another activation with as many tables, is refused too (audit round 5)
    const auto other_slope = zkml::prim::make_activation_bank(dev(), acts, {0.2f});
    EXPECT_ANY_THROW(zkml::prim::execute_network(tx, tws, acts, std::nullopt, {0.1f}, other_slope));
    const auto other_kind = zkml::prim::make_activation_bank(dev(), {Activation::LeakyReLU, Activation::Tanh}, {0.1f});
    EXPECT_ANY_THROW(zkml::prim::execute_network(tx, tws, acts, std::nullopt, {0.1f}, other_kind));
}

TEST_F(ExecuteNetworkBf16, TableActivations) {
    const uint32_t M = 64, K = 64;
    const std::vector<uint32_t> Ns = {128, 64, 96, 32, 32};
    run("bf16, 5 layers, mixed",
        uniform(static_cast<size_t>(M) * K, 31, -2.f, 2.f),
        make_weights(K, Ns, 3100),
        M,
        K,
        Ns,
        {Activation::Gelu, Activation::Tanh, Activation::LeakyReLU, Activation::Swish, Activation::Sigmoid},
        {0, 0, 0.125f, 0, 0});
}

// ---- the softmax ----

// Host only: the table of exp against the formula in long double, the checksum, and the integer softmax of a row against the real one.
TEST(ActivationTables, Softmax) {
    namespace at = zkml::activation_tables;
    EXPECT_EQ(zkml::activation::softmax_checksum(), at::SOFTMAX_CHECKSUM);
    size_t compared = 0;
    for (int32_t e = at::SOFTMAX_E_MIN; e <= at::SOFTMAX_E_MAX; e++) {
        for (int32_t d = 0; d < 255; d++) {
            const long double v = 4096.0L * std::exp(-std::ldexp(static_cast<long double>(d), -e));
            if (std::fabs(v - std::floor(v) - 0.5L) < 1e-9L) {
                continue;
            }
            ASSERT_EQ(static_cast<long double>(at::SOFTMAX_TABLES[e - at::SOFTMAX_E_MIN][d]), std::nearbyintl(v)) << "e " << e << " d " << d;
            compared++;
        }
    }
    EXPECT_GT(compared, 6600u);
    EXPECT_EQ(zkml::activation::softmax_exponent_index(-100), 0u);
    EXPECT_EQ(zkml::activation::softmax_exponent_index(1000), at::SOFTMAX_N_E - 1);
    // rows: the result is within 1.5/128 of the real softmax of the values the bytes stand for, sums to about 128, and is 127 for a lone maximum
    std::mt19937 rng(5);
    for (const int32_t e : {-6, -2, 0, 3, 5, 9, 14, 25}) {
        for (const size_t n : {1u, 2u, 7u, 32u, 96u, 1024u}) {
            std::vector<int32_t> r(n);
            for (auto& v : r) {
                v = static_cast<int32_t>(rng() % 255) - 127;
            }
            const auto out = zkml::activation::softmax_row(r.data(), n, zkml::activation::softmax_exponent_index(e));
            long double z = 0;
            for (const int32_t v : r) {
                z += std::exp(std::ldexp(static_cast<long double>(v), -e));
            }
            for (size_t j = 0; j < n; j++) {
                const long double want = 128.0L * std::exp(std::ldexp(static_cast<long double>(r[j]), -e)) / z;
                ASSERT_GE(out[j], 0);
                ASSERT_LE(out[j], 127);
                ASSERT_LE(std::fabs(out[j] - std::min(want, 127.0L)), 1.5L) << "e " << e << " n " << n << " j " << j;
            }
        }
    }
    const std::vector<int32_t> lone = {-127, 127, -127, -127};
    EXPECT_EQ(zkml::activation::softmax_row(lone.data(), 4, zkml::activation::softmax_exponent_index(0)), (std::vector<int32_t>{0, 127, 0, 0}));
    const std::vector<int32_t> flat(4, 9);
    EXPECT_EQ(zkml::activation::softmax_row(flat.data(), 4, 3), (std::vector<int32_t>{32, 32, 32, 32}));
}

TEST_F(ExecuteNetwork, SoftmaxOutput) {
    // The softmax as the output of the network, for several numbers of classes and batch sizes: one tile, several tiles of a row, several bands
    // of the batch (the output ring holds whole bands), the widest layer, and after other activations.
    for (const auto& [M, K, N] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{
             {32, 32, 32}, {64, 64, 32}, {32, 64, 96}, {96, 64, 160}, {160, 32, 64}, {64, 32, 1024}, {32, 64, 288}}) {
        run("softmax, one layer", uniform(static_cast<size_t>(M) * K, 50, -2.f, 2.f), make_weights(K, {N}, 5000), M, K, {N}, {Activation::Softmax});
    }
    const uint32_t M = 64, K = 64;
    const std::vector<uint32_t> Ns = {128, 96, 64};
    for (const Activation a : {Activation::ReLU, Activation::Tanh, Activation::Gelu, Activation::LeakyReLU}) {
        run(std::string("softmax after ") + name_of(a),
            uniform(static_cast<size_t>(M) * K, 51, -2.f, 2.f),
            make_weights(K, Ns, 5100),
            M,
            K,
            Ns,
            {a, a, Activation::Softmax},
            {0.1f, 0.1f});
    }
}

TEST_F(ExecuteNetwork, SoftmaxBetweenLayers) {
    // A softmax inside the network: its output (probabilities in units of 1/128) is the quantized input of the next layer; an even and an odd
    // position (the two activation buffers), twice in one network, and with the integer requantizer (K > 1024).
    const uint32_t M = 64, K = 32;
    run("softmax, layer 0 of 2", uniform(M * K, 52, -2.f, 2.f), make_weights(K, {96, 32}, 5200), M, K, {96, 32}, {Activation::Softmax, Activation::None});
    run("softmax, layer 1 of 3",
        uniform(M * K, 53, -2.f, 2.f),
        make_weights(K, {64, 160, 32}, 5300),
        M,
        K,
        {64, 160, 32},
        {Activation::ReLU, Activation::Softmax, Activation::Sigmoid});
    run("softmax twice",
        uniform(M * K, 54, -2.f, 2.f),
        make_weights(K, {64, 96, 64, 32}, 5400),
        M,
        K,
        {64, 96, 64, 32},
        {Activation::Softmax, Activation::Swish, Activation::Softmax, Activation::Softmax});
    run("softmax, K = 1088", uniform(32 * 1088, 55, -2.f, 2.f), make_weights(1088, {64, 32}, 5500), 32, 1088, {64, 32}, {Activation::Softmax, Activation::Softmax});
}

TEST_F(ExecuteNetwork, SoftmaxOverTheExponents) {
    // The table of exp depends on the exponent of the layer: scale the input so that every table (and the clamping on both sides) is used.
    const uint32_t M = 32, K = 32;
    std::vector<bool> seen(zkml::activation_tables::SOFTMAX_N_E, false);
    bool below = false, above = false;
    for (int p = -28; p <= 12; p++) {
        auto x = uniform(static_cast<size_t>(M) * K, 56, -1.f, 1.f);
        for (auto& v : x) {
            v = std::ldexp(v, p);
        }
        std::vector<int64_t> exps;
        run(std::string("softmax, scale 2^") + std::to_string(p), x, make_weights(K, {64}, 5600), M, K, {64}, {Activation::Softmax}, {}, &exps);
        below = below || exps[0] < zkml::activation_tables::SOFTMAX_E_MIN;
        above = above || exps[0] > zkml::activation_tables::SOFTMAX_E_MAX;
        seen[zkml::activation::softmax_exponent_index(exps[0])] = true;
    }
    EXPECT_TRUE(below && above);
    EXPECT_TRUE(std::all_of(seen.begin(), seen.end(), [](bool b) { return b; })) << "not every table of exp was used";
}

TEST_F(ExecuteNetwork, SoftmaxEdges) {
    const uint32_t M = 32, K = 32;
    // all-zero accumulators: every element of a row is the largest, the result is 128 / N everywhere
    const std::vector<float> zeros(static_cast<size_t>(M) * K, 0.0f);
    run("softmax of zeros", zeros, make_weights(K, {64}, 5700), M, K, {64}, {Activation::Softmax});
    // a second run of the cached program with other data; bf16 is in the Bf16 fixture
    run("softmax, cache hit", uniform(M * K, 57, -3.f, 3.f), make_weights(K, {64}, 5800), M, K, {64}, {Activation::Softmax});
    // more than 1024 features is refused
    Tensor tx = to_device(uniform(M * K, 58, -1.f, 1.f), M, K);
    Tensor w = to_device(uniform(K * 1056, 59, -1.f, 1.f), K, 1056);
    EXPECT_ANY_THROW(zkml::prim::execute_network(tx, {w}, std::vector<Activation>{Activation::Softmax}));
}

TEST_F(ExecuteNetworkBf16, Softmax) {
    const uint32_t M = 64, K = 64;
    const std::vector<uint32_t> Ns = {128, 64, 96};
    run("bf16, softmax", uniform(static_cast<size_t>(M) * K, 60, -2.f, 2.f), make_weights(K, Ns, 6000), M, K, Ns, {Activation::Tanh, Activation::Softmax, Activation::Softmax});
}

// Cases the review of the softmax (audit round 6) ran with its own reference and found missing here.
TEST_F(ExecuteNetwork, SoftmaxReviewCases) {
    const uint32_t M = 32, K = 32;
    // adversarial rows: a dominant element, a row whose largest value is negative, rows at the edges of a band, a constant row
    auto x = uniform(static_cast<size_t>(M) * K, 70, -1.f, 1.f);
    for (uint32_t k = 0; k < K; k++) {
        x[0 * K + k] = k == 3 ? 2.0f : 0.0f;    // one input: the row of the weights, scaled
        x[1 * K + k] = k == 3 ? -2.0f : 0.0f;   // the same row negated
        x[15 * K + k] = 0.0f;                   // a zero row (all classes equal) at the edge of a face
        x[16 * K + k] = 1.0f;
        x[31 * K + k] = -1.0f;
    }
    for (const uint32_t N : {32u, 96u, 288u, 1024u}) {
        run("softmax, adversarial rows", x, make_weights(K, {N}, 7000 + N), M, K, {N}, {Activation::Softmax});
    }
    // the softmax's tables behind leaky ReLU tables (an odd position in the bank), in a deep network, and with several softmax layers sharing them
    run("softmax after leaky tables",
        uniform(M * K, 71, -2.f, 2.f),
        make_weights(K, {64, 64, 32}, 7100),
        M,
        K,
        {64, 64, 32},
        {Activation::LeakyReLU, Activation::Softmax, Activation::Softmax},
        {0.3f});
    const std::vector<uint32_t> deep(32, 32);
    std::vector<Activation> acts(32, Activation::Softmax);
    run("32 softmax layers", uniform(M * K, 72, -2.f, 2.f), make_weights(K, deep, 7200), M, K, deep, acts);
    // one tile per band and many bands: the output ring (8 pages) wraps several times
    run("softmax, 13 bands of one tile", uniform(416 * K, 73, -2.f, 2.f), make_weights(K, {32}, 7300), 416, K, {32}, {Activation::Softmax});
    // alternating two cached programs that differ in the position of the softmax only
    for (int round = 0; round < 3; round++) {
        run("softmax last", uniform(M * K, 74 + round, -2.f, 2.f), make_weights(K, {64, 64}, 7400), M, K, {64, 64}, {Activation::ReLU, Activation::Softmax});
        run("softmax first", uniform(M * K, 74 + round, -2.f, 2.f), make_weights(K, {64, 64}, 7400), M, K, {64, 64}, {Activation::Softmax, Activation::ReLU});
    }
}

// ---- several cores ----

// The operation on a grid of cores gives what it gives on one core, bit for bit: the output, the accumulators and the scalers. The layers have
// different widths, every kind of activation, a softmax between the layers and one at the end.
TEST_F(ExecuteNetwork, GridMatchesOneCore) {
    using zkml::prim::NetworkGrid;
    const uint32_t M = 128, K = 128;
    const std::vector<uint32_t> Ns = {128, 256, 128, 128, 64};
    const std::vector<Activation> acts = {
        Activation::ReLU, Activation::Sigmoid, Activation::Softmax, Activation::LeakyReLU, Activation::Softmax};
    const std::vector<float> slopes = {0, 0, 0, 0.125f, 0};
    const auto ws = make_weights(K, Ns, 4200);
    Tensor tx = to_device(uniform(static_cast<size_t>(M) * K, 42, -2.f, 2.f), M, K);
    std::vector<Tensor> tws;
    uint32_t k = K;
    for (size_t l = 0; l < Ns.size(); l++) {
        tws.push_back(to_device(ws[l], k, Ns[l]));
        k = Ns[l];
    }
    const auto bank = zkml::prim::make_activation_bank(dev(), acts, slopes);
    const auto one = zkml::prim::execute_network(tx, tws, acts, std::nullopt, slopes, bank, NetworkGrid{1, 1});
    const auto out = one.out.to_vector<uint8_t>();
    const auto acc = one.acc.to_vector<uint32_t>();
    for (const NetworkGrid grid : {NetworkGrid{2, 1}, NetworkGrid{4, 1}, NetworkGrid{1, 2}, NetworkGrid{2, 2}, NetworkGrid{4, 2}}) {
        SCOPED_TRACE(std::to_string(grid.rows) + " x " + std::to_string(grid.cols) + " cores");
        const auto got = zkml::prim::execute_network(tx, tws, acts, std::nullopt, slopes, bank, grid);
        EXPECT_EQ(got.out.to_vector<uint8_t>(), out);
        EXPECT_EQ(got.acc.to_vector<uint32_t>(), acc);
        EXPECT_EQ(got.scaler_x(), one.scaler_x());
        for (uint32_t l = 0; l < Ns.size(); l++) {
            EXPECT_EQ(got.scaler_w(l), one.scaler_w(l));
            EXPECT_EQ(got.scaler_out(l), one.scaler_out(l));
        }
    }
    // the same grid again is a cache hit
    const size_t entries = dev()->num_program_cache_entries();
    const auto again = zkml::prim::execute_network(tx, tws, acts, std::nullopt, slopes, bank, NetworkGrid{2, 2});
    EXPECT_EQ(dev()->num_program_cache_entries(), entries);
    EXPECT_EQ(again.out.to_vector<uint8_t>(), out);
    // a grid that does not divide the tensors is refused: 4 tile rows over 3 grid rows, 2 tile columns of the last layer over 4 grid columns
    EXPECT_ANY_THROW(zkml::prim::execute_network(tx, tws, acts, std::nullopt, slopes, bank, NetworkGrid{3, 1}));
    EXPECT_ANY_THROW(zkml::prim::execute_network(tx, tws, acts, std::nullopt, slopes, bank, NetworkGrid{1, 4}));
    // the grid the operation chooses is one it can run on, and the result is the same
    const NetworkGrid chosen = zkml::prim::network_grid(tx, tws, acts);
    EXPECT_EQ(128u / 32 % chosen.rows, 0u);
    EXPECT_EQ(64u / 32 % chosen.cols, 0u);
    const auto automatic = zkml::prim::execute_network(tx, tws, acts, std::nullopt, slopes, bank);
    EXPECT_EQ(automatic.out.to_vector<uint8_t>(), out);
}

// The softmax on a grid: every core computes the softmax of its slice of the rows, and the cores of a grid row agree on the largest value and
// on the sum of every row in two rounds (multi_core_layout.hpp, "The softmax"). Softmax layers first, one after another, in the middle and
// last; slices of one and of several tiles, cores with one and with two tile rows; every grid twice (the second run is a cache hit with a
// new nonce), with another softmax network on a grid in between, whose slots are at other addresses.
TEST_F(ExecuteNetworkBf16, SoftmaxOnAGridMatchesOneCore) {
    using zkml::prim::NetworkGrid;
    const uint32_t M = 256, K = 128;
    const std::vector<uint32_t> Ns = {256, 128, 512, 256};
    const std::vector<Activation> acts = {Activation::Softmax, Activation::Softmax, Activation::ReLU, Activation::Softmax};
    const auto ws = make_weights(K, Ns, 5100);
    Tensor tx = to_device(uniform(static_cast<size_t>(M) * K, 51, -2.f, 2.f), M, K);
    std::vector<Tensor> tws;
    uint32_t k = K;
    for (size_t l = 0; l < Ns.size(); l++) {
        tws.push_back(to_device(ws[l], k, Ns[l]));
        k = Ns[l];
    }
    const auto bank = zkml::prim::make_activation_bank(dev(), acts, {});
    // the other network: 64 rows, layers of 128 and 64, softmax on both
    const std::vector<Activation> other_acts = {Activation::Softmax, Activation::Softmax};
    const auto other_ws = make_weights(64, {128, 64}, 5200);
    Tensor other_x = to_device(uniform(64 * 64, 52, -2.f, 2.f), 64, 64);
    const std::vector<Tensor> other_tws = {to_device(other_ws[0], 64, 128), to_device(other_ws[1], 128, 64)};
    const auto other_bank = zkml::prim::make_activation_bank(dev(), other_acts, {});
    const auto other_one =
        zkml::prim::execute_network(other_x, other_tws, other_acts, std::nullopt, {}, other_bank, NetworkGrid{1, 1}).out.to_vector<uint8_t>();

    const auto one = zkml::prim::execute_network(tx, tws, acts, std::nullopt, {}, bank, NetworkGrid{1, 1});
    const auto out = one.out.to_vector<uint8_t>();
    const auto acc = one.acc.to_vector<uint32_t>();
    for (const NetworkGrid grid : {NetworkGrid{1, 4}, NetworkGrid{4, 4}, NetworkGrid{8, 2}, NetworkGrid{4, 1}, NetworkGrid{2, 4}}) {
        for (int run = 0; run < 2; run++) {
            SCOPED_TRACE(std::to_string(grid.rows) + " x " + std::to_string(grid.cols) + " cores, run " + std::to_string(run));
            const auto got = zkml::prim::execute_network(tx, tws, acts, std::nullopt, {}, bank, grid);
            EXPECT_EQ(got.out.to_vector<uint8_t>(), out);
            EXPECT_EQ(got.acc.to_vector<uint32_t>(), acc);
            EXPECT_EQ(got.scaler_values(), one.scaler_values());
            EXPECT_EQ(
                zkml::prim::execute_network(other_x, other_tws, other_acts, std::nullopt, {}, other_bank, NetworkGrid{2, 2}).out.to_vector<uint8_t>(),
                other_one);
        }
    }
}

// The slots of the softmax on a grid are L1 memory that other cores write, recognised by a tag, like the mailbox: what an earlier program
// left at the same address must not be taken for a value of this run. The pairs are the ones the device reviewer of audit round 8
// constructed from the buffer layout: the tag word of a slot of B is where A left the tag of a page it handed to its writer. With the
// nonce taken out of the softmax tags (a constant in `softmax_split` and in the writer's "landed" tag) B is wrong or hangs in a part of
// the runs; with it, never.
TEST_F(ExecuteNetworkBf16, AnEarlierSoftmaxGridRunDoesNotLeakIntoTheNext) {
    using zkml::prim::NetworkGrid;
    struct Net {
        uint32_t M, K, N;
        NetworkGrid grid;
    };
    const std::vector<std::pair<Net, Net>> pairs = {
        {{64, 32, 768, {1, 8}}, {32, 96, 256, {1, 2}}},
        {{32, 192, 256, {1, 2}}, {128, 160, 64, {1, 2}}},
        {{128, 224, 256, {1, 8}}, {64, 96, 384, {1, 4}}},
    };
    const std::vector<Activation> acts = {Activation::Softmax};
    const auto bank = zkml::prim::make_activation_bank(dev(), acts, {});
    uint32_t seed = 6100;
    for (const auto& [na, nb] : pairs) {
        auto tensors = [&](const Net& n) {
            seed += 10;
            return std::pair<Tensor, Tensor>{
                to_device(uniform(static_cast<size_t>(n.M) * n.K, seed, -2.f, 2.f), n.M, n.K),
                to_device(uniform(static_cast<size_t>(n.K) * n.N, seed + 1, -1.f, 1.f), n.K, n.N)};
        };
        const auto [xa, wa] = tensors(na);
        const auto [xb, wb] = tensors(nb);
        auto run = [&](const Tensor& x, const Tensor& w, NetworkGrid g) {
            return zkml::prim::execute_network(x, {w}, acts, std::nullopt, {}, bank, g).out.to_vector<uint8_t>();
        };
        const auto want_a = run(xa, wa, NetworkGrid{1, 1}), want_b = run(xb, wb, NetworkGrid{1, 1});
        uint32_t wrong = 0;
        for (int i = 0; i < 25; i++) {
            wrong += run(xa, wa, na.grid) != want_a;
            wrong += run(xb, wb, nb.grid) != want_b;
        }
        EXPECT_EQ(wrong, 0u) << "of 50 runs, a softmax of " << na.M << " x " << na.N << " and one of " << nb.M << " x " << nb.N << " in turn";
    }
}

// Shapes of the softmax on a grid that the other tests do not reach (audit round 8): a slice whose rows are all negative while the row's
// largest value is in another slice (the row maximum travels as a signed byte); slices of 3 and 6 tiles and three grid columns, fp32
// input, softmax on every layer; 32 tile rows on one core (a slot of 4 KB); a grid row of 16 cores, a one-layer network and a last softmax
// wider than every other layer; slices of 256, 384 and 512 features (the softmax of a wide slice is computed another way than that of a
// narrow one); the second run of a grid is a cache hit.
TEST_F(ExecuteNetwork, SoftmaxOnAGridEdgeShapes) {
    using zkml::prim::NetworkGrid;
    struct Case {
        uint32_t M, K;
        std::vector<uint32_t> Ns;
        std::vector<NetworkGrid> grids;
        int data;  // 0: uniform; 1: x >= 0 and the first half of the weight columns negative; 2: x = 0
    };
    const std::vector<Case> cases = {
        {64, 64, {128, 64}, {{1, 2}, {2, 2}}, 1},
        {64, 64, {128}, {{1, 4}, {2, 4}}, 1},
        {64, 64, {128, 64}, {{1, 2}, {2, 1}}, 2},
        {96, 96, {96, 192, 96}, {{1, 3}, {3, 3}, {3, 1}}, 0},
        {1024, 64, {128, 64}, {{1, 2}}, 0},
        {64, 64, {512}, {{1, 16}, {2, 16}}, 0},
        // slices of 256 features and more: the table of results per row from the counts kept in L1 (and a slice of one tile in between)
        {64, 64, {512, 64, 512}, {{1, 2}, {2, 2}}, 0},
        {64, 64, {1024, 64}, {{1, 2}, {2, 2}}, 0},
        {64, 64, {512, 256}, {{1, 2}, {2, 2}}, 1},
        {128, 64, {768, 96, 768}, {{2, 3}, {4, 1}}, 0},
    };
    uint32_t seed = 7100;
    for (const auto& c : cases) {
        seed += 10;
        const std::vector<Activation> acts(c.Ns.size(), Activation::Softmax);
        auto x = c.data == 2 ? std::vector<float>(static_cast<size_t>(c.M) * c.K, 0.f)
                             : uniform(static_cast<size_t>(c.M) * c.K, seed, c.data == 1 ? 0.f : -2.f, 2.f);
        Tensor tx = to_device(x, c.M, c.K);
        std::vector<Tensor> tws;
        uint32_t k = c.K;
        for (size_t l = 0; l < c.Ns.size(); l++) {
            auto w = uniform(static_cast<size_t>(k) * c.Ns[l], seed + 1 + l, -1.f, 1.f);
            if (c.data == 1) {
                for (uint32_t i = 0; i < k; i++) {
                    for (uint32_t j = 0; j < c.Ns[l] / 2; j++) {
                        w[static_cast<size_t>(i) * c.Ns[l] + j] = -std::abs(w[static_cast<size_t>(i) * c.Ns[l] + j]) - 0.01f;
                    }
                }
            }
            tws.push_back(to_device(w, k, c.Ns[l]));
            k = c.Ns[l];
        }
        const auto bank = zkml::prim::make_activation_bank(dev(), acts, {});
        const auto one = zkml::prim::execute_network(tx, tws, acts, std::nullopt, {}, bank, NetworkGrid{1, 1});
        const auto out = one.out.to_vector<uint8_t>();
        const auto acc = one.acc.to_vector<uint32_t>();
        for (const NetworkGrid grid : c.grids) {
            SCOPED_TRACE(
                std::to_string(c.M) + " x " + std::to_string(c.Ns.back()) + ", data " + std::to_string(c.data) + ", " + std::to_string(grid.rows) +
                " x " + std::to_string(grid.cols) + " cores");
            const auto got = zkml::prim::execute_network(tx, tws, acts, std::nullopt, {}, bank, grid);
            EXPECT_EQ(got.out.to_vector<uint8_t>(), out);
            EXPECT_EQ(got.acc.to_vector<uint32_t>(), acc);
            EXPECT_EQ(got.scaler_values(), one.scaler_values());
            const size_t entries = dev()->num_program_cache_entries();
            EXPECT_EQ(zkml::prim::execute_network(tx, tws, acts, std::nullopt, {}, bank, grid).out.to_vector<uint8_t>(), out);
            EXPECT_EQ(dev()->num_program_cache_entries(), entries) << "the second run of a grid is a cache hit";
        }
    }
}

// The output ring of a core keeps its position from layer to layer. With a column split every layer goes through it, and when the slices of
// the layers have different numbers of tiles (layers of different widths: 1, 2, 1, 2, ... tiles here), or a number that does not divide the
// ring (3 tiles), a layer starts in the middle of the ring and a later one reaches its end with a block that must be cut there. Square
// networks with 1, 2, 4 or 8 tiles per slice never do, which is why this was wrong at first: the output of the layer after the wrap was
// garbage (found by benchmarks/nn_network_deep, whose CPU network is compared with the device bit for bit). Also more than 32 layers.
TEST_F(ExecuteNetwork, GridWithChangingWidthsMatchesOneCore) {
    using zkml::prim::NetworkGrid;
    struct Case {
        uint32_t M, K;
        std::vector<uint32_t> cycle;
        uint32_t layers;
        std::vector<NetworkGrid> grids;
    };
    const std::vector<Case> cases = {
        {128, 256, {128, 256}, 9, {NetworkGrid{4, 4}, NetworkGrid{2, 4}, NetworkGrid{4, 2}, NetworkGrid{1, 4}}},  // 1, 2, 1, 2 tiles on 4 x 4
        {96, 96, {96}, 9, {NetworkGrid{1, 3}, NetworkGrid{3, 1}}},                                                 // 3 tiles per slice on 1 x 3
        {96, 192, {96, 288, 192}, 10, {NetworkGrid{3, 3}}},
        {64, 64, {128, 64}, 40, {NetworkGrid{2, 2}, NetworkGrid{1, 2}}},                                           // 40 layers
    };
    const std::vector<Activation> cycle_acts = {
        Activation::ReLU, Activation::Sigmoid, Activation::None, Activation::Swish, Activation::LeakyReLU, Activation::Tanh, Activation::Gelu};
    for (const auto& c : cases) {
        std::vector<uint32_t> Ns;
        std::vector<Activation> acts;
        for (uint32_t l = 0; l < c.layers; l++) {
            Ns.push_back(c.cycle[l % c.cycle.size()]);
            acts.push_back(cycle_acts[l % cycle_acts.size()]);
        }
        const std::vector<float> slopes(c.layers, 0.125f);
        const auto ws = make_weights(c.K, Ns, 8800);
        Tensor tx = to_device(uniform(static_cast<size_t>(c.M) * c.K, 88, -2.f, 2.f), c.M, c.K);
        std::vector<Tensor> tws;
        uint32_t k = c.K;
        for (size_t l = 0; l < Ns.size(); l++) {
            tws.push_back(to_device(ws[l], k, Ns[l]));
            k = Ns[l];
        }
        const auto bank = zkml::prim::make_activation_bank(dev(), acts, slopes);
        const auto one = zkml::prim::execute_network(tx, tws, acts, std::nullopt, slopes, bank, NetworkGrid{1, 1});
        const auto out = one.out.to_vector<uint8_t>();
        const auto acc = one.acc.to_vector<uint32_t>();
        for (const NetworkGrid grid : c.grids) {
            SCOPED_TRACE(
                std::to_string(c.M) + " x " + std::to_string(c.K) + ", " + std::to_string(c.layers) + " layers on " + std::to_string(grid.rows) +
                " x " + std::to_string(grid.cols) + " cores");
            const auto got = zkml::prim::execute_network(tx, tws, acts, std::nullopt, slopes, bank, grid);
            EXPECT_EQ(got.out.to_vector<uint8_t>(), out);
            EXPECT_EQ(got.acc.to_vector<uint32_t>(), acc);
            for (uint32_t l = 0; l < c.layers; l++) {
                EXPECT_EQ(got.scaler_w(l), one.scaler_w(l));
                EXPECT_EQ(got.scaler_out(l), one.scaler_out(l));
            }
        }
    }
}

// ---- audit round 7: the multi-core program ----

// A mailbox word an earlier multi-core program left in L1 must not be taken for a message of this run. L1 is not cleared between programs,
// and where the mailbox of a program is depends on the sizes of its buffers: with these two networks a slot of B's mailbox is where A kept
// its last message, and B's second core requantized with A's scaler (wrong output in most runs, nondeterministic; found on the device by
// the audit). Every launch now has its own nonce in the tags.
TEST_F(ExecuteNetworkBf16, AnEarlierGridRunDoesNotLeakIntoTheNext) {
    using zkml::prim::NetworkGrid;
    struct Net {
        uint32_t M, K, N;
        NetworkGrid grid;
        float tail;  // the second half of the weight columns is scaled by this, so that the cores have different local scalers
        float gain = 1.f;  // all weights are scaled by this
    };
    // {A, B}. The first pair is the one for the mailbox as it is now: the buffers of B are 8192 bytes more than those of A, so the slot
    // [weights][round 0][core 0] of B is where A keeps the weight scaler it sent in its only layer, and A's weights are larger (a smaller
    // scaler, which wins the minimum): without the nonce the second core of B quantizes its weights with A's scaler (checked by switching
    // the nonce off: 25 of 25 runs wrong). The other two are the pairs the audit found for the earlier layout of the mailbox (row and
    // column agreement of the requantization).
    const std::vector<std::pair<Net, Net>> pairs = {
        {{32, 32, 768, {1, 2}, 1.f, 4.f}, {32, 64, 512, {1, 2}, 1.f / 32}},
        {{32, 32, 384, {1, 2}, 1.f / 64}, {32, 64, 256, {1, 2}, 1.f / 32}},
        {{64, 64, 128, {2, 1}, 1.f}, {64, 32, 224, {2, 1}, 1.f}},
    };
    for (const auto& [a, b] : pairs) {
        auto tensors = [&](const Net& n, uint32_t seed) {
            auto x = uniform(static_cast<size_t>(n.M) * n.K, seed, -2.f, 2.f);
            auto w = uniform(static_cast<size_t>(n.K) * n.N, seed + 1, -n.gain, n.gain);
            for (uint32_t k = 0; k < n.K; k++) {
                for (uint32_t j = n.N / 2; j < n.N; j++) {
                    w[k * n.N + j] *= n.tail;
                }
            }
            if (n.grid.rows > 1) {  // the lower half of the batch much smaller: the grid rows have different local scalers
                for (size_t i = x.size() / 2; i < x.size(); i++) {
                    x[i] /= 64;
                }
            }
            return std::make_pair(to_device(x, n.M, n.K), std::vector<Tensor>{to_device(w, n.K, n.N)});
        };
        const auto [ax, aw] = tensors(a, 900);
        const auto [bx, bw] = tensors(b, 910);
        const std::vector<Activation> none = {Activation::None};
        const auto want = zkml::prim::execute_network(bx, bw, none, std::nullopt, {}, std::nullopt, NetworkGrid{1, 1}).out.to_vector<uint8_t>();
        size_t wrong = 0;
        for (int i = 0; i < 25; i++) {
            (void)zkml::prim::execute_network(ax, aw, none, std::nullopt, {}, std::nullopt, a.grid);
            wrong += zkml::prim::execute_network(bx, bw, none, std::nullopt, {}, std::nullopt, b.grid).out.to_vector<uint8_t>() != want;
        }
        EXPECT_EQ(wrong, 0u) << "of 25 runs after another grid program, on " << b.grid.rows << " x " << b.grid.cols << " cores";
    }
}

// The requantization waits for the pages of the accumulator buffer, which the writer pops, not the compute kernel: its count of popped pages
// stayed 0 and the wait compared against every page ever pushed, a 16-bit count. With an accumulator buffer of 256 pages the count is 0
// again at layer 256, and the kernel waited for ever (a hang; found by the audit from the source). One core and a grid.
TEST_F(ExecuteNetworkBf16, TwoHundredFiftySixLayersWithAWideLastLayer) {
    using zkml::prim::NetworkGrid;
    for (const auto& [M, grid] : std::vector<std::pair<uint32_t, NetworkGrid>>{{256, {1, 1}}, {512, {2, 1}}}) {
        const uint32_t K = 32, L = 256;
        std::vector<uint32_t> Ns(L, 32);
        Ns.back() = 1024;  // the accumulator buffer: 8 tile rows x 32 tile columns = 256 pages per core
        std::vector<Activation> acts(L, Activation::ReLU);
        acts.back() = Activation::None;
        const auto ws = make_weights(K, Ns, 9300);
        Tensor tx = to_device(uniform(static_cast<size_t>(M) * K, 93, -2.f, 2.f), M, K);
        std::vector<Tensor> tws;
        for (uint32_t l = 0; l < L; l++) {
            tws.push_back(to_device(ws[l], K, Ns[l]));
        }
        const auto r = zkml::prim::execute_network(tx, tws, acts, std::nullopt, {}, std::nullopt, grid);
        // 255 layers, then the last one alone on its input: the same output as the network of 256 (the last layer is not wrong either)
        const auto out = r.out.to_vector<uint8_t>();
        EXPECT_EQ(out.size(), static_cast<size_t>(M) * 1024);
        EXPECT_GT(std::count_if(out.begin(), out.end(), [](uint8_t b) { return (b & 0x7f) != 0; }), static_cast<long>(out.size() / 2));
        if (grid.rows * grid.cols > 1) {
            // the first half of the batch on one core (it fits there) gives the same accumulators for those rows only if the scalers
            // agree, which they need not: compare the grid with itself on a second run instead (deterministic), and the shapes
            EXPECT_EQ(zkml::prim::execute_network(tx, tws, acts, std::nullopt, {}, std::nullopt, grid).out.to_vector<uint8_t>(), out);
        }
        EXPECT_EQ(r.scaler_values().size(), 1 + 2 * static_cast<size_t>(L));
    }
}

// The grid the operation chooses is part of the key of the program cache (it is resolved before the operation is launched): a call that
// would choose another grid gets another program, and `network_grid` says which grid runs. A grid outside 1 .. 16 is refused, whatever its
// product is in 32 bits. One read of the scalers and of the accumulators gives what the per-layer accessors give.
TEST_F(ExecuteNetwork, TheChosenGridIsPartOfTheCacheKey) {
    using zkml::prim::NetworkGrid;
    const uint32_t M = 128, K = 128;
    const std::vector<uint32_t> Ns = {128, 128, 64};
    const std::vector<Activation> acts = {Activation::ReLU, Activation::Tanh, Activation::None};
    const auto ws = make_weights(K, Ns, 9400);
    Tensor tx = to_device(uniform(static_cast<size_t>(M) * K, 94, -2.f, 2.f), M, K);
    std::vector<Tensor> tws;
    uint32_t k = K;
    for (size_t l = 0; l < Ns.size(); l++) {
        tws.push_back(to_device(ws[l], k, Ns[l]));
        k = Ns[l];
    }
    const char* before = std::getenv("ZKML_NETWORK_GRID");
    const std::string saved = before ? before : "";
    setenv("ZKML_NETWORK_GRID", "1x1", 1);
    EXPECT_EQ(zkml::prim::network_grid(tx, tws, acts).cores(), 1u);
    const auto one = zkml::prim::execute_network(tx, tws, acts);
    const size_t entries = dev()->num_program_cache_entries();
    setenv("ZKML_NETWORK_GRID", "2x2", 1);
    const NetworkGrid chosen = zkml::prim::network_grid(tx, tws, acts);
    EXPECT_EQ(chosen.rows, 2u);
    EXPECT_EQ(chosen.cols, 2u);
    const auto grid = zkml::prim::execute_network(tx, tws, acts);
    EXPECT_EQ(dev()->num_program_cache_entries(), entries + 1) << "the second call must not reuse the one-core program";
    EXPECT_EQ(grid.out.to_vector<uint8_t>(), one.out.to_vector<uint8_t>());
    // the grid named by the caller is the same program as the same grid chosen
    (void)zkml::prim::execute_network(tx, tws, acts, std::nullopt, {}, std::nullopt, NetworkGrid{2, 2});
    EXPECT_EQ(dev()->num_program_cache_entries(), entries + 1);
    // junk in the variable falls back to the automatic choice
    for (const char* junk : {"-1x-1", "0x4", "65536x65536", "3x2863311531", "abc"}) {
        setenv("ZKML_NETWORK_GRID", junk, 1);
        EXPECT_EQ(zkml::prim::execute_network(tx, tws, acts).out.to_vector<uint8_t>(), one.out.to_vector<uint8_t>()) << junk;
    }
    if (before) {
        setenv("ZKML_NETWORK_GRID", saved.c_str(), 1);
    } else {
        unsetenv("ZKML_NETWORK_GRID");
    }
    for (const NetworkGrid bad : {NetworkGrid{65536, 65536}, NetworkGrid{0xFFFFFFFFu, 0xFFFFFFFFu}, NetworkGrid{0, 3}, NetworkGrid{2, 0}, NetworkGrid{17, 1}}) {
        EXPECT_ANY_THROW(zkml::prim::execute_network(tx, tws, acts, std::nullopt, {}, std::nullopt, bad)) << bad.rows << " x " << bad.cols;
    }
    // one read of everything
    const auto scalers = grid.scaler_values();
    const auto accs = grid.acc_raw_all();
    ASSERT_EQ(scalers.size(), 7u);
    EXPECT_EQ(scalers[0], grid.scaler_x());
    for (uint32_t l = 0; l < 3; l++) {
        EXPECT_EQ(scalers[1 + l], grid.scaler_w(l));
        EXPECT_EQ(scalers[4 + l], grid.scaler_out(l));
        EXPECT_EQ(accs[l], grid.acc_raw(l));
    }
}
