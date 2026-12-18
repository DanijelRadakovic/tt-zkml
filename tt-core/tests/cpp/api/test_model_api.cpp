// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The public C++ API (src/api): zkml::Model::forward must give the trace of zkml::prim::execute_network on the same tensors, and reject what it
// cannot run.

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "api/tt_zkml.hpp"

namespace {

std::vector<float> uniform(size_t n, uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& e : v) {
        e = d(rng);
    }
    return v;
}

// One device for all the tests of the file (opening it is slow), on the thread that runs them.
class ModelApi : public ::testing::Test {
protected:
    static void SetUpTestSuite() { device_ = std::make_unique<zkml::Device>(0); }
    static void TearDownTestSuite() { device_.reset(); }
    static inline std::unique_ptr<zkml::Device> device_;
};

}  // namespace

TEST_F(ModelApi, DeviceCount) { EXPECT_GE(zkml::Device::count(), 1u); }

TEST_F(ModelApi, ForwardEqualsExecuteNetwork) {
    const uint32_t M = 64;
    const std::vector<zkml::LayerSpec> layers = {{64, 128, zkml::Activation::ReLU}, {128, 64, zkml::Activation::ReLU}, {64, 32}};
    for (auto dtype : {zkml::DataType::Float32, zkml::DataType::BFloat16}) {
        zkml::Model model(*device_, layers, dtype);
        std::vector<std::vector<float>> ws;
        for (size_t l = 0; l < layers.size(); l++) {
            ws.push_back(uniform(static_cast<size_t>(layers[l].in_features) * layers[l].out_features, 10 + l, -1.f, 1.f));
        }
        const auto x = uniform(static_cast<size_t>(M) * 64, 1, -2.f, 2.f);
        model.load_parameters(ws);
        const zkml::Trace t = model.forward(x, M);

        // the same through the operation directly
        const auto tt_dtype = dtype == zkml::DataType::Float32 ? tt::tt_metal::DataType::FLOAT32 : tt::tt_metal::DataType::BFLOAT16;
        auto make = [&](const std::vector<float>& v, uint32_t h, uint32_t w) {
            return ttnn::Tensor::from_vector(
                v,
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({h, w}), tt::tt_metal::TensorLayout(tt_dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), ttnn::MemoryConfig{})),
                device_->mesh().get());
        };
        std::vector<ttnn::Tensor> tws;
        for (size_t l = 0; l < layers.size(); l++) {
            tws.push_back(make(ws[l], layers[l].in_features, layers[l].out_features));
        }
        const auto r = zkml::prim::execute_network(
            make(x, M, 64), tws, std::vector<zkml::prim::Activation>{zkml::prim::Activation::ReLU, zkml::prim::Activation::ReLU, zkml::prim::Activation::None});

        EXPECT_EQ(t.batch, M);
        EXPECT_EQ(t.layers(), 3u);
        EXPECT_EQ(t.output, r.out.to_vector<uint8_t>());
        EXPECT_EQ(t.output.size(), static_cast<size_t>(M) * 32);
        EXPECT_EQ(t.scaler_x, r.scaler_x());
        for (uint32_t l = 0; l < 3; l++) {
            EXPECT_EQ(t.scaler_w[l], r.scaler_w(l));
            EXPECT_EQ(t.scaler_out[l], r.scaler_out(l));
            EXPECT_EQ(t.acc[l], r.acc_raw(l));
            EXPECT_EQ(t.acc[l].size(), static_cast<size_t>(M) * layers[l].out_features);
        }
    }
}

TEST_F(ModelApi, Rejected) {
    EXPECT_THROW(zkml::Model(*device_, {}), std::invalid_argument);
    EXPECT_THROW(zkml::Model(*device_, {{33, 64}}), std::invalid_argument);           // not a multiple of 32
    EXPECT_THROW(zkml::Model(*device_, {{32, 64}, {32, 32}}), std::invalid_argument);  // 64 outputs into 32 inputs
    zkml::Model model(*device_, {{32, 32}});
    EXPECT_THROW(model.forward(std::vector<float>(32 * 32), 32), std::logic_error);  // no parameters loaded
    EXPECT_THROW(model.load_parameters({}), std::invalid_argument);
    EXPECT_THROW(model.load_parameters({std::vector<float>(10)}), std::invalid_argument);
    model.load_parameters({uniform(32 * 32, 1, -1.f, 1.f)});
    EXPECT_THROW(model.forward(std::vector<float>(32 * 32), 16), std::invalid_argument);  // batch not a multiple of 32
    EXPECT_THROW(model.forward(std::vector<float>(10), 32), std::invalid_argument);       // wrong size
    EXPECT_NO_THROW(model.forward(uniform(32 * 32, 2, -1.f, 1.f), 32));
}

// Skip connections: a model that would need a third saved output at a time is refused when it is made, with a message that names the
// outputs (it used to reach an internal assertion of the operation at the first forward pass). Two saved outputs are fine.
TEST_F(ModelApi, SkipConnectionsNeedAtMostTwoSavedOutputs) {
    const auto net = [](const std::vector<int32_t>& skips) {
        std::vector<zkml::LayerSpec> layers;
        for (const int32_t s : skips) {
            zkml::LayerSpec l{32, 32, zkml::Activation::ReLU};
            l.skip_from = s;
            layers.push_back(l);
        }
        return layers;
    };
    const int32_t no = zkml::no_skip;
    // the input and the outputs of layers 0 and 1 are all three still to be added when layer 3 runs
    try {
        zkml::Model model(*device_, net({no, no, no, -1, 0, 1}));
        FAIL() << "a model that needs three saved outputs was accepted";
    } catch (const std::invalid_argument& e) {
        const std::string what = e.what();
        EXPECT_NE(what.find("more than two saved outputs"), std::string::npos) << what;
        EXPECT_NE(what.find("the output of layer 1"), std::string::npos) << what;
        EXPECT_NE(what.find("the input of the network"), std::string::npos) << what;
    }
    // two at a time, one after the other, and a layer that adds its own input (no copy): accepted
    EXPECT_NO_THROW(zkml::Model(*device_, net({no, no, -1, 0, 3, 2, 4})));
    EXPECT_NO_THROW(zkml::Model(*device_, net({-1, 0, 1, 2, 3})));
}

TEST_F(ModelApi, TableActivations) {
    // The model builds the lookup tables once; its trace is the one of the operation, and the exponent of the output follows the activations.
    const uint32_t M = 32;
    const std::vector<zkml::LayerSpec> layers = {
        {64, 96, zkml::Activation::Swish}, {96, 64, zkml::Activation::LeakyReLU, 0.2f}, {64, 32, zkml::Activation::Tanh}, {32, 32, zkml::Activation::Gelu}};
    std::vector<zkml::prim::Activation> acts;
    std::vector<float> slopes;
    for (const auto& l : layers) {
        acts.push_back(static_cast<zkml::prim::Activation>(static_cast<uint32_t>(l.activation)));
        slopes.push_back(l.leaky_slope);
    }
    zkml::Model model(*device_, layers, zkml::DataType::Float32);
    std::vector<std::vector<float>> ws;
    std::vector<ttnn::Tensor> tws;
    auto make = [&](const std::vector<float>& v, uint32_t h, uint32_t w) {
        return ttnn::Tensor::from_vector(
            v,
            tt::tt_metal::TensorSpec(
                ttnn::Shape({h, w}),
                tt::tt_metal::TensorLayout(tt::tt_metal::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), ttnn::MemoryConfig{})),
            device_->mesh().get());
    };
    for (size_t l = 0; l < layers.size(); l++) {
        ws.push_back(uniform(static_cast<size_t>(layers[l].in_features) * layers[l].out_features, 40 + l, -1.f, 1.f));
        tws.push_back(make(ws[l], layers[l].in_features, layers[l].out_features));
    }
    model.load_parameters(ws);
    for (uint32_t seed : {1u, 2u}) {  // twice: the tables are reused
        const auto x = uniform(static_cast<size_t>(M) * 64, seed, -2.f, 2.f);
        const zkml::Trace t = model.forward(x, M);
        const auto r = zkml::prim::execute_network(make(x, M, 64), tws, acts, std::nullopt, slopes);
        EXPECT_EQ(t.output, r.out.to_vector<uint8_t>());
        // tanh restarts the exponent at 7; the gelu layer adds its own kw + ko
        EXPECT_EQ(t.output_exponent, 7 + std::ilogb(t.scaler_w[3]) + std::ilogb(t.scaler_out[3]));
    }
    EXPECT_THROW(zkml::Model(*device_, {{32, 32, zkml::Activation::LeakyReLU, 1.5f}}), std::invalid_argument);
    EXPECT_THROW(zkml::Model(*device_, {{32, 32, static_cast<zkml::Activation>(16)}}), std::invalid_argument);
    EXPECT_THROW(zkml::Model(*device_, {{32, 1056, zkml::Activation::Softmax}}), std::invalid_argument);  // at most 1024 classes
    // a softmax output: probabilities in units of 1/128
    zkml::Model softmax(*device_, {{64, 64, zkml::Activation::ReLU}, {64, 96, zkml::Activation::Softmax}}, zkml::DataType::Float32);
    softmax.load_parameters({uniform(64 * 64, 50, -1.f, 1.f), uniform(64 * 96, 51, -1.f, 1.f)});
    const zkml::Trace probs = softmax.forward(uniform(static_cast<size_t>(M) * 64, 52, -2.f, 2.f), M);
    EXPECT_EQ(probs.output_exponent, 7);
    for (uint32_t i = 0; i < M; i++) {
        int sum = 0;
        for (uint32_t j = 0; j < 96; j++) {
            EXPECT_LT(probs.output[i * 96 + j], 0x80);
            sum += probs.output[i * 96 + j];
        }
        EXPECT_NEAR(sum, 128, 48);
    }
}
