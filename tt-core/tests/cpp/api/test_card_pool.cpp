// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// `zkml::CardPool`: every card of the machine, a worker process each. A trace of the pool is the trace `Model::forward` gives for the
// same model and input on one card in this process. (A card belongs to one process: every test has its pools first, and opens a
// device itself only when they are gone.)

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "api/card_pool.hpp"
#include "api/model.hpp"

namespace {

std::vector<float> uniform(size_t n, uint64_t seed, float lo, float hi) {
    std::vector<float> v(n);
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
    for (auto& e : v) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        e = lo + static_cast<float>((s >> 40)) * (1.0f / 16777216.0f) * (hi - lo);
    }
    return v;
}

struct Net {
    std::string name;
    std::vector<zkml::LayerSpec> layers;
    zkml::DataType dtype = zkml::DataType::Float32;
    uint32_t bits = 7;
    uint32_t batch = 32;
    std::vector<std::vector<float>> weights, biases;
    std::vector<std::vector<float>> inputs;
    std::vector<zkml::Trace> traces;  // of the pool, in the order of the inputs

    void fill(uint64_t seed, size_t n_inputs) {
        bool any_bias = false;
        for (size_t l = 0; l < layers.size(); l++) {
            weights.push_back(uniform(static_cast<size_t>(layers[l].in_features) * layers[l].out_features, seed + l, -1.f, 1.f));
            biases.push_back(layers[l].bias ? uniform(layers[l].out_features, seed + 100 + l, -0.5f, 0.5f) : std::vector<float>{});
            any_bias = any_bias || layers[l].bias;
        }
        if (!any_bias) {
            biases.clear();
        }
        for (size_t i = 0; i < n_inputs; i++) {
            inputs.push_back(uniform(static_cast<size_t>(batch) * layers.front().in_features, seed + 1000 + i, -2.f, 2.f));
        }
    }
};

void expect_same(const zkml::Trace& a, const zkml::Trace& b, const std::string& what) {
    EXPECT_EQ(a.batch, b.batch) << what;
    EXPECT_EQ(a.in_features, b.in_features) << what;
    EXPECT_EQ(a.widths, b.widths) << what;
    EXPECT_EQ(a.activation_bits, b.activation_bits) << what;
    EXPECT_EQ(a.output, b.output) << what;
    EXPECT_EQ(a.output16, b.output16) << what;
    EXPECT_EQ(a.scaler_x, b.scaler_x) << what;
    EXPECT_EQ(a.scaler_w, b.scaler_w) << what;
    EXPECT_EQ(a.scaler_out, b.scaler_out) << what;
    EXPECT_EQ(a.output_exponent, b.output_exponent) << what;
    EXPECT_EQ(a.acc, b.acc) << what;
}

using zkml::Activation;

}  // namespace

// (The order matters: a process that has opened a device itself keeps the lock of the chip until it ends, also after the device is
// closed, and a worker started after that waits for it for ever. So the test that opens a device is the last one.)
TEST(CardPool, ErrorsAreReportedAndThePoolGoesOn) {
    const std::vector<zkml::LayerSpec> layers = {{64, 64, Activation::ReLU, 0.01f, true}, {64, 32, Activation::None}};
    EXPECT_THROW(zkml::CardPool({}, zkml::DataType::Float32), std::invalid_argument);
    EXPECT_THROW(zkml::CardPool(layers, zkml::DataType::Float32, {}, 8), std::invalid_argument);
    zkml::CardPool pool(layers, zkml::DataType::Float32, {0});
    ASSERT_EQ(pool.cards(), 1u);
    const auto w0 = uniform(64 * 64, 1, -1.f, 1.f), w1 = uniform(64 * 32, 2, -1.f, 1.f);
    const auto b0 = uniform(64, 3, -0.5f, 0.5f);
    const auto x = uniform(32 * 64, 4, -1.f, 1.f);
    // the parameters must fit the layers
    EXPECT_THROW(pool.load_parameters({w0}), std::invalid_argument);
    EXPECT_THROW(pool.load_parameters({w0, w1}), std::invalid_argument);            // the bias of layer 0 is missing
    EXPECT_THROW(pool.load_parameters({w0, w1}, {b0, b0}), std::invalid_argument);  // layer 1 has none
    pool.load_parameters({w0, w1}, {b0, {}});
    // a card takes one batch at a time
    EXPECT_THROW(pool.wait(0), std::logic_error);
    EXPECT_THROW(pool.submit(0, std::vector<float>(10), 32), std::invalid_argument);
    EXPECT_THROW(pool.submit(1, x, 32), std::out_of_range);
    pool.submit(0, x, 32);
    EXPECT_THROW(pool.submit(0, x, 32), std::logic_error);
    const auto good = pool.wait(0).copy();
    // a run that the device's host refuses (a bias far beyond the accumulator): the error comes back from the worker with its
    // message, and the next pass on the card is the good one again
    pool.load_parameters({w0, w1}, {std::vector<float>(64, 3.0e9f), {}});
    pool.submit(0, x, 32);
    try {
        pool.wait(0);
        ADD_FAILURE() << "a bias of 3e9 ran";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("bias"), std::string::npos) << e.what();
    }
    pool.load_parameters({w0, w1}, {b0, {}});
    pool.submit(0, x, 32);
    expect_same(pool.wait(0).copy(), good, "after a refused run");
}

TEST(CardPool, TheTracesOfEveryCardAreThoseOfOneDevice) {
    std::vector<Net> nets(4);
    nets[0].name = "ReLU, f32";
    nets[0].layers = {{64, 64, Activation::ReLU}, {64, 128, Activation::ReLU}, {128, 32, Activation::None}};
    nets[1].name = "bias and a skip connection, bf16";
    nets[1].dtype = zkml::DataType::BFloat16;
    nets[1].layers = {
        {64, 64, Activation::ReLU, 0.01f, true},
        {64, 64, Activation::ReLU, 0.01f, false},
        {64, 64, Activation::ReLU, 0.01f, true, 0},
        {64, 32, Activation::None, 0.01f, true}};
    nets[2].name = "10-bit activations, table activations and a softmax";
    nets[2].bits = 10;
    nets[2].layers = {{64, 64, Activation::Gelu}, {64, 96, Activation::Sigmoid}, {96, 32, Activation::Softmax}};
    nets[3].name = "a batch of 128, wide layers (a trace of several pieces)";
    nets[3].batch = 128;
    nets[3].layers = {{256, 512, Activation::ReLU}, {512, 512, Activation::ReLU}, {512, 256, Activation::ReLU}, {256, 64, Activation::None}};

    size_t cards = 0;
    for (size_t n = 0; n < nets.size(); n++) {
        auto& net = nets[n];
        zkml::CardPool pool(net.layers, net.dtype, {}, net.bits);
        cards = pool.cards();
        ASSERT_GE(cards, 1u);
        EXPECT_EQ(pool.activation_bits(), net.bits);
        // two rounds and one input more: every card runs, some of them three times
        net.fill(17 + 31 * n, 2 * cards + 1);
        pool.load_parameters(net.weights, net.biases);
        for (size_t first = 0; first < net.inputs.size(); first += cards) {
            const size_t m = std::min(cards, net.inputs.size() - first);
            for (size_t i = 0; i < m; i++) {
                pool.submit(i, net.inputs[first + i], net.batch);
            }
            for (size_t i = 0; i < m; i++) {
                net.traces.push_back(pool.wait(i).copy());
            }
        }
        // `forward` is the same loop. One round of it: the views of a card are valid until its next pass, so with more inputs than
        // cards (on a machine with one card: with two inputs) the first views would already be those of the later inputs.
        const std::vector<std::vector<float>> round(net.inputs.begin(), net.inputs.begin() + cards);
        const auto again = pool.forward(round, net.batch);
        ASSERT_EQ(again.size(), cards);
        for (size_t i = 0; i < cards; i++) {
            expect_same(again[i].copy(), net.traces[i], net.name + ": forward, input " + std::to_string(i));
        }
    }
    // the pools are gone: the same on one device, in this process
    zkml::Device device(0);
    for (const auto& net : nets) {
        zkml::Model model(device, net.layers, net.dtype, net.bits);
        model.load_parameters(net.weights, net.biases);
        ASSERT_EQ(net.traces.size(), net.inputs.size());
        for (size_t i = 0; i < net.inputs.size(); i++) {
            expect_same(net.traces[i], model.forward(net.inputs[i], net.batch), net.name + ": input " + std::to_string(i) + " (card " + std::to_string(i % cards) + ")");
        }
    }
    std::printf("%zu cards\n", cards);
    // this process has a device open: a pool started now cannot get its cards, and says so (after the time limit) instead of waiting
    // for ever. The same holds after the device is closed.
    setenv("ZKML_CARD_OPEN_TIMEOUT", "20", 1);
    try {
        zkml::CardPool late(nets[0].layers, nets[0].dtype, {0});
        ADD_FAILURE() << "a pool got a card of a process that has a device open";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("did not open its card"), std::string::npos) << e.what();
    }
    unsetenv("ZKML_CARD_OPEN_TIMEOUT");
}
