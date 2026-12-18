// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The C ABI (include/tt_zkml/tt_zkml.h): versions, errors, the host function, and a forward pass checked against a host reference.

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "tt_zkml/tt_zkml.h"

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

// One layer of the quantized network on the host (the definition the device implements), no activation.
struct HostLayer {
    float sx, sw, so;
    std::vector<int32_t> acc;
    std::vector<uint8_t> out;
    std::vector<int32_t> values;  // the outputs as integers
};

// `bits`: the bits of magnitude of the activations (the input and the output), 7 or 10; the weights have 7.
HostLayer host_layer(const std::vector<float>& x, const std::vector<float>& w, size_t M, size_t K, size_t N, uint32_t bits = 7) {
    auto scale = [](const std::vector<float>& v, uint32_t b) {
        float m = 0.f;
        for (float e : v) {
            m = std::max(m, std::fabs(e));
        }
        int32_t k = 0;
        EXPECT_EQ(ttzk_pot_k(m, b + 1, &k), TTZK_OK);
        return std::ldexp(1.0f, k);
    };
    const int64_t qmax = (int64_t{1} << bits) - 1;
    HostLayer r;
    r.sx = scale(x, bits);
    r.sw = scale(w, 7);
    std::vector<int32_t> qx(M * K), qw(K * N);
    for (size_t i = 0; i < qx.size(); i++) {
        qx[i] = static_cast<int32_t>(std::nearbyintf(x[i] * r.sx));
    }
    for (size_t i = 0; i < qw.size(); i++) {
        qw[i] = static_cast<int32_t>(std::nearbyintf(w[i] * r.sw));
    }
    r.acc.assign(M * N, 0);
    int32_t amax = 0;
    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < N; j++) {
            int64_t s = 0;
            for (size_t k = 0; k < K; k++) {
                s += static_cast<int64_t>(qx[i * K + k]) * qw[k * N + j];
            }
            r.acc[i * N + j] = static_cast<int32_t>(s);
            amax = std::max(amax, std::abs(r.acc[i * N + j]));
        }
    }
    // the requantization: k = the largest with amax * 2^k <= 127, round half to even, in integers
    int32_t ko = 127;
    if (amax != 0) {
        int t = 0;
        while ((static_cast<int64_t>(amax) >> t) != 0) {
            t++;
        }
        ko = static_cast<int32_t>(bits) - t;
        if (ko < 0 && static_cast<int64_t>(amax) > (qmax << -ko)) {
            ko--;
        }
    }
    r.so = std::ldexp(1.0f, ko);
    r.out.resize(M * N);
    for (size_t i = 0; i < M * N; i++) {
        const int32_t a = r.acc[i];
        const int64_t mag = a < 0 ? -static_cast<int64_t>(a) : a;
        int64_t q;
        if (ko >= 0) {
            q = ko > 40 ? 0 : mag << ko;
        } else {
            const int sh = -ko;
            q = (mag + (int64_t{1} << (sh - 1)) - 1 + ((mag >> sh) & 1)) >> sh;
        }
        r.out[i] = static_cast<uint8_t>((a < 0 && q != 0) ? (0x80 | q) : q);
        r.values.push_back(static_cast<int32_t>(a < 0 ? -q : q));
    }
    return r;
}

}  // namespace

TEST(Abi, Versions) {
    EXPECT_EQ(ttzk_abi_version(), TTZK_ABI_VERSION);
    EXPECT_GT(std::strlen(ttzk_version()), 0u);
}

TEST(Abi, PotK) {
    int32_t k = 0;
    ASSERT_EQ(ttzk_pot_k(1.0f, 8, &k), TTZK_OK);
    EXPECT_EQ(k, 6);
    ASSERT_EQ(ttzk_pot_k(127.0f, 8, &k), TTZK_OK);
    EXPECT_EQ(k, 0);
    ASSERT_EQ(ttzk_pot_k(128.0f, 8, &k), TTZK_OK);
    EXPECT_EQ(k, -1);
    ASSERT_EQ(ttzk_pot_k(0.0f, 8, &k), TTZK_OK);
    EXPECT_EQ(k, 127);
    ASSERT_EQ(ttzk_pot_k(1.0f, 16, &k), TTZK_OK);
    EXPECT_EQ(k, 14);
    // the 10-bit activations: Q = 1023
    ASSERT_EQ(ttzk_pot_k(1.0f, 11, &k), TTZK_OK);
    EXPECT_EQ(k, 9);
    ASSERT_EQ(ttzk_pot_k(1023.0f, 11, &k), TTZK_OK);
    EXPECT_EQ(k, 0);
    ASSERT_EQ(ttzk_pot_k(1024.0f, 11, &k), TTZK_OK);
    EXPECT_EQ(k, -1);
    EXPECT_EQ(ttzk_pot_k(1.0f, 10, &k), TTZK_ERR_INVALID_ARGUMENT);
}

TEST(Abi, Errors) {
    int32_t k = 0;
    EXPECT_EQ(ttzk_pot_k(1.0f, 12, &k), TTZK_ERR_INVALID_ARGUMENT);
    EXPECT_GT(std::strlen(ttzk_last_error()), 0u);
    EXPECT_EQ(ttzk_pot_k(1.0f, 8, nullptr), TTZK_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(ttzk_pot_k(-1.0f, 8, &k), TTZK_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(ttzk_num_devices(nullptr), TTZK_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(ttzk_device_open(0, nullptr), TTZK_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(ttzk_model_create(nullptr, nullptr, 0, TTZK_FLOAT32, nullptr), TTZK_ERR_INVALID_ARGUMENT);
    ttzk_device_close(nullptr);  // allowed
    ttzk_model_destroy(nullptr);
    ttzk_trace_destroy(nullptr);
    ASSERT_EQ(ttzk_pot_k(1.0f, 8, &k), TTZK_OK);  // a success clears the error
    EXPECT_STREQ(ttzk_last_error(), "");
}

TEST(Abi, DeviceCount) {
    uint32_t n = 99;
    ASSERT_EQ(ttzk_num_devices(&n), TTZK_OK) << ttzk_last_error();
    EXPECT_LT(n, 99u);
}

// The whole path with a device: open, create a model, load parameters, forward, read the trace, release. One layer, compared with the host
// reference bit for bit; then two layers for the shapes and for rejected arguments.
// A pool of cards through the ABI: the traces of two cards (or of the one there is) against `ttzk_model_forward` on device 0, opened
// after the pool is gone. Before `ForwardOnDevice`: a process that has opened a device cannot start a pool any more.
TEST(Abi, PoolOfCards) {
    uint32_t devices = 0;
    ASSERT_EQ(ttzk_num_devices(&devices), TTZK_OK) << ttzk_last_error();
    ASSERT_GE(devices, 1u);
    const uint32_t ids[2] = {0, devices > 1 ? 1u : 0u};
    const size_t n_ids = devices > 1 ? 2 : 1;
    const uint32_t M = 32;
    const ttzk_layer layers[2] = {{64, 64, TTZK_ACT_RELU, 0.0f}, {64, 32, TTZK_ACT_NONE, 0.0f}};
    const ttzk_layer_options options[2] = {{1, TTZK_NO_SKIP}, {0, TTZK_NO_SKIP}};
    // weights of layer 0, its bias, weights of layer 1
    const auto params = uniform(64 * 64 + 64 + 64 * 32, 21, -1.f, 1.f);
    std::vector<std::vector<float>> xs;
    for (uint32_t i = 0; i < 3; i++) {
        xs.push_back(uniform(static_cast<size_t>(M) * 64, 30 + i, -2.f, 2.f));
    }

    struct Kept {
        float scaler_x;
        int32_t exponent;
        std::vector<float> sw, so;
        std::vector<uint8_t> out;
        std::vector<std::vector<uint32_t>> acc;
    };
    std::vector<Kept> kept;
    for (const uint32_t bits : {7u, 10u}) {
        ttzk_pool* pool = nullptr;
        EXPECT_EQ(ttzk_pool_create(layers, options, 2, TTZK_FLOAT32, 9, ids, n_ids, &pool), TTZK_ERR_INVALID_ARGUMENT);
        EXPECT_EQ(ttzk_pool_create(nullptr, options, 2, TTZK_FLOAT32, bits, ids, n_ids, &pool), TTZK_ERR_INVALID_ARGUMENT);
        ASSERT_EQ(ttzk_pool_create(layers, options, 2, TTZK_FLOAT32, bits, ids, n_ids, &pool), TTZK_OK) << ttzk_last_error();
        uint32_t cards = 0;
        ASSERT_EQ(ttzk_pool_cards(pool, &cards), TTZK_OK);
        ASSERT_EQ(cards, n_ids);
        ttzk_pool_trace t{};
        EXPECT_EQ(ttzk_pool_wait(pool, 0, &t), TTZK_ERR_INVALID_ARGUMENT);  // nothing was submitted
        EXPECT_EQ(ttzk_pool_load_parameters(pool, params.data(), params.size() - 1), TTZK_ERR_INVALID_ARGUMENT);
        ASSERT_EQ(ttzk_pool_load_parameters(pool, params.data(), params.size()), TTZK_OK) << ttzk_last_error();
        EXPECT_EQ(ttzk_pool_submit(pool, cards, xs[0].data(), xs[0].size(), M), TTZK_ERR_INVALID_ARGUMENT);  // no such card
        EXPECT_EQ(ttzk_pool_submit(pool, 0, xs[0].data(), xs[0].size(), 16), TTZK_ERR_INVALID_ARGUMENT);     // not a multiple of 32
        for (size_t i = 0; i < xs.size(); i += cards) {
            const size_t m = std::min<size_t>(cards, xs.size() - i);
            for (size_t c = 0; c < m; c++) {
                ASSERT_EQ(ttzk_pool_submit(pool, static_cast<uint32_t>(c), xs[i + c].data(), xs[i + c].size(), M), TTZK_OK) << ttzk_last_error();
            }
            for (size_t c = 0; c < m; c++) {
                ASSERT_EQ(ttzk_pool_wait(pool, static_cast<uint32_t>(c), &t), TTZK_OK) << ttzk_last_error();
                EXPECT_EQ(t.batch, M);
                EXPECT_EQ(t.in_features, 64u);
                ASSERT_EQ(t.layers, 2u);
                EXPECT_EQ(t.activation_bits, bits);
                EXPECT_EQ(t.widths[0], 64u);
                EXPECT_EQ(t.widths[1], 32u);
                EXPECT_EQ(bits == 7 ? t.output_len : t.output16_len, static_cast<size_t>(M) * 32);
                EXPECT_EQ(bits == 7 ? t.output16_len : t.output_len, 0u);
                if (bits == 7) {
                    Kept k{t.scaler_x, t.output_exponent, {t.scaler_w, t.scaler_w + 2}, {t.scaler_out, t.scaler_out + 2}, {t.output, t.output + t.output_len}, {}};
                    k.acc.emplace_back(t.acc[0], t.acc[0] + M * 64);
                    k.acc.emplace_back(t.acc[1], t.acc[1] + M * 32);
                    kept.push_back(std::move(k));
                } else {
                    for (size_t e = 0; e < t.output16_len; e++) {
                        ASSERT_EQ(t.output16[e] & 0x7c00u, 0u) << "a 10-bit output has a sign and 10 bits";
                    }
                }
            }
        }
        ttzk_pool_destroy(pool);
    }
    ttzk_pool_destroy(nullptr);
    ASSERT_EQ(kept.size(), xs.size());

    ttzk_device* dev = nullptr;
    ASSERT_EQ(ttzk_device_open(0, &dev), TTZK_OK) << ttzk_last_error();
    ttzk_model* model = nullptr;
    ASSERT_EQ(ttzk_model_create_with(dev, layers, options, 2, TTZK_FLOAT32, 7, &model), TTZK_OK) << ttzk_last_error();
    ASSERT_EQ(ttzk_model_load_parameters(model, params.data(), params.size()), TTZK_OK) << ttzk_last_error();
    for (size_t i = 0; i < xs.size(); i++) {
        ttzk_trace* trace = nullptr;
        ASSERT_EQ(ttzk_model_forward(model, xs[i].data(), xs[i].size(), M, &trace), TTZK_OK) << ttzk_last_error();
        ttzk_trace_info info{};
        ASSERT_EQ(ttzk_trace_get_info(trace, &info), TTZK_OK);
        EXPECT_EQ(info.scaler_x, kept[i].scaler_x);
        EXPECT_EQ(info.output_exponent, kept[i].exponent);
        for (uint32_t l = 0; l < 2; l++) {
            ttzk_trace_layer tl{};
            ASSERT_EQ(ttzk_trace_get_layer(trace, l, &tl), TTZK_OK);
            EXPECT_EQ(tl.scaler_w, kept[i].sw[l]);
            EXPECT_EQ(tl.scaler_out, kept[i].so[l]);
            ASSERT_EQ(tl.acc_len, kept[i].acc[l].size());
            EXPECT_EQ(std::memcmp(tl.acc, kept[i].acc[l].data(), tl.acc_len * 4), 0) << "input " << i << ", the accumulators of layer " << l;
        }
        const uint8_t* out = nullptr;
        size_t out_len = 0;
        ASSERT_EQ(ttzk_trace_get_output(trace, &out, &out_len), TTZK_OK);
        ASSERT_EQ(out_len, kept[i].out.size());
        EXPECT_EQ(std::memcmp(out, kept[i].out.data(), out_len), 0) << "input " << i << ", the output";
        ttzk_trace_destroy(trace);
    }
    ttzk_model_destroy(model);
    ttzk_device_close(dev);
}

TEST(Abi, ForwardOnDevice) {
    const uint32_t M = 32, K = 64, N = 32;
    ttzk_device* dev = nullptr;
    ASSERT_EQ(ttzk_device_open(0, &dev), TTZK_OK) << ttzk_last_error();

    {  // one layer, fp32, no activation
        const ttzk_layer layer = {K, N, TTZK_ACT_NONE, 0.0f};
        ttzk_model* model = nullptr;
        ASSERT_EQ(ttzk_model_create(dev, &layer, 1, TTZK_FLOAT32, &model), TTZK_OK) << ttzk_last_error();
        const auto x = uniform(static_cast<size_t>(M) * K, 1, -2.f, 2.f);
        const auto w = uniform(static_cast<size_t>(K) * N, 2, -1.f, 1.f);
        ttzk_trace* trace = nullptr;
        EXPECT_EQ(ttzk_model_forward(model, x.data(), x.size(), M, &trace), TTZK_ERR_INVALID_ARGUMENT);  // no parameters yet
        EXPECT_EQ(ttzk_model_load_parameters(model, w.data(), w.size() - 1), TTZK_ERR_INVALID_ARGUMENT);  // wrong count
        ASSERT_EQ(ttzk_model_load_parameters(model, w.data(), w.size()), TTZK_OK) << ttzk_last_error();
        EXPECT_EQ(ttzk_model_forward(model, x.data(), x.size(), 16, &trace), TTZK_ERR_INVALID_ARGUMENT);  // batch not a multiple of 32
        ASSERT_EQ(ttzk_model_forward(model, x.data(), x.size(), M, &trace), TTZK_OK) << ttzk_last_error();

        ttzk_trace_info info{};
        ASSERT_EQ(ttzk_trace_get_info(trace, &info), TTZK_OK);
        EXPECT_EQ(info.batch, M);
        EXPECT_EQ(info.in_features, K);
        EXPECT_EQ(info.layers, 1u);
        ttzk_trace_layer l0{};
        ASSERT_EQ(ttzk_trace_get_layer(trace, 0, &l0), TTZK_OK);
        EXPECT_EQ(ttzk_trace_get_layer(trace, 1, &l0), TTZK_ERR_INVALID_ARGUMENT);
        ASSERT_EQ(ttzk_trace_get_layer(trace, 0, &l0), TTZK_OK);
        const uint8_t* out = nullptr;
        size_t out_len = 0;
        ASSERT_EQ(ttzk_trace_get_output(trace, &out, &out_len), TTZK_OK);

        const HostLayer ref = host_layer(x, w, M, K, N);
        EXPECT_EQ(info.scaler_x, ref.sx);
        EXPECT_EQ(l0.scaler_w, ref.sw);
        EXPECT_EQ(l0.scaler_out, ref.so);
        ASSERT_EQ(l0.acc_len, ref.acc.size());
        size_t bad = 0;
        for (size_t i = 0; i < ref.acc.size(); i++) {
            const uint32_t raw = l0.acc[i];
            const int32_t v = (raw >> 31) ? -static_cast<int32_t>(raw & 0x7FFFFFFFu) : static_cast<int32_t>(raw);
            bad += v != ref.acc[i];
        }
        EXPECT_EQ(bad, 0u) << "accumulator differences";
        ASSERT_EQ(out_len, ref.out.size());
        EXPECT_EQ(std::memcmp(out, ref.out.data(), out_len), 0);
        ttzk_trace_destroy(trace);
        ttzk_model_destroy(model);
    }
    {  // the table activations: accepted, with the exponent of the output; an unknown activation and a bad slope are refused
        const ttzk_layer layers[3] = {{64, 64, TTZK_ACT_SWISH, 0.0f}, {64, 32, TTZK_ACT_LEAKY_RELU, 0.25f}, {32, 32, TTZK_ACT_SIGMOID, 0.0f}};
        ttzk_model* model = nullptr;
        ASSERT_EQ(ttzk_model_create(dev, layers, 3, TTZK_FLOAT32, &model), TTZK_OK) << ttzk_last_error();
        const auto w = uniform(64 * 64 + 64 * 32 + 32 * 32, 5, -1.f, 1.f);
        ASSERT_EQ(ttzk_model_load_parameters(model, w.data(), w.size()), TTZK_OK) << ttzk_last_error();
        const auto x = uniform(32 * 64, 6, -2.f, 2.f);
        ttzk_trace* trace = nullptr;
        ASSERT_EQ(ttzk_model_forward(model, x.data(), x.size(), 32, &trace), TTZK_OK) << ttzk_last_error();
        ttzk_trace_info info{};
        ASSERT_EQ(ttzk_trace_get_info(trace, &info), TTZK_OK);
        EXPECT_EQ(info.output_exponent, 7);  // a sigmoid output is in units of 1/128
        const uint8_t* out = nullptr;
        size_t out_len = 0;
        ASSERT_EQ(ttzk_trace_get_output(trace, &out, &out_len), TTZK_OK);
        ASSERT_EQ(out_len, 32u * 32u);
        for (size_t i = 0; i < out_len; i++) {
            EXPECT_LT(out[i], 0x80) << "a sigmoid output is not negative";
        }
        ttzk_trace_destroy(trace);
        ttzk_model_destroy(model);
        ttzk_model* none = nullptr;
        const ttzk_layer unknown = {32, 32, 16, 0.0f};  // (15 is the fifth power, the last one)
        EXPECT_EQ(ttzk_model_create(dev, &unknown, 1, TTZK_FLOAT32, &none), TTZK_ERR_INVALID_ARGUMENT);
        // a softmax output: accepted, probabilities in units of 1/128; more than 1024 features is refused
        const ttzk_layer sm[2] = {{64, 64, TTZK_ACT_RELU, 0.0f}, {64, 96, TTZK_ACT_SOFTMAX, 0.0f}};
        ttzk_model* smodel = nullptr;
        ASSERT_EQ(ttzk_model_create(dev, sm, 2, TTZK_BFLOAT16, &smodel), TTZK_OK) << ttzk_last_error();
        const auto sw = uniform(64 * 64 + 64 * 96, 7, -1.f, 1.f);
        ASSERT_EQ(ttzk_model_load_parameters(smodel, sw.data(), sw.size()), TTZK_OK) << ttzk_last_error();
        ttzk_trace* strace = nullptr;
        ASSERT_EQ(ttzk_model_forward(smodel, x.data(), x.size(), 32, &strace), TTZK_OK) << ttzk_last_error();
        ttzk_trace_info sinfo{};
        ASSERT_EQ(ttzk_trace_get_info(strace, &sinfo), TTZK_OK);
        EXPECT_EQ(sinfo.output_exponent, 7);
        ttzk_trace_destroy(strace);
        ttzk_model_destroy(smodel);
        const ttzk_layer wide = {32, 1056, TTZK_ACT_SOFTMAX, 0.0f};
        EXPECT_EQ(ttzk_model_create(dev, &wide, 1, TTZK_FLOAT32, &none), TTZK_ERR_INVALID_ARGUMENT);
        const ttzk_layer steep = {32, 32, TTZK_ACT_LEAKY_RELU, 1.5f};
        EXPECT_EQ(ttzk_model_create(dev, &steep, 1, TTZK_FLOAT32, &none), TTZK_ERR_INVALID_ARGUMENT);
        EXPECT_EQ(none, nullptr);
    }
    {  // 10-bit activations: one layer against the host, the 16-bit output, and what the option refuses
        const ttzk_layer layer = {K, N, TTZK_ACT_NONE, 0.0f};
        ttzk_model* model = nullptr;
        ASSERT_EQ(ttzk_model_create_ex(dev, &layer, 1, TTZK_FLOAT32, 10, &model), TTZK_OK) << ttzk_last_error();
        const auto x = uniform(static_cast<size_t>(M) * K, 11, -2.f, 2.f);
        const auto w = uniform(static_cast<size_t>(K) * N, 12, -1.f, 1.f);
        ASSERT_EQ(ttzk_model_load_parameters(model, w.data(), w.size()), TTZK_OK) << ttzk_last_error();
        ttzk_trace* trace = nullptr;
        ASSERT_EQ(ttzk_model_forward(model, x.data(), x.size(), M, &trace), TTZK_OK) << ttzk_last_error();
        uint32_t bits = 0;
        ASSERT_EQ(ttzk_trace_get_activation_bits(trace, &bits), TTZK_OK);
        EXPECT_EQ(bits, 10u);
        ttzk_trace_info info{};
        ASSERT_EQ(ttzk_trace_get_info(trace, &info), TTZK_OK);
        ttzk_trace_layer l0{};
        ASSERT_EQ(ttzk_trace_get_layer(trace, 0, &l0), TTZK_OK);
        const HostLayer ref = host_layer(x, w, M, K, N, 10);
        EXPECT_EQ(info.scaler_x, ref.sx);
        EXPECT_EQ(l0.scaler_w, ref.sw);
        EXPECT_EQ(l0.scaler_out, ref.so);
        ASSERT_EQ(l0.acc_len, ref.acc.size());
        size_t bad = 0, large = 0;
        for (size_t i = 0; i < ref.acc.size(); i++) {
            const uint32_t raw = l0.acc[i];
            bad += ((raw >> 31) ? -static_cast<int32_t>(raw & 0x7FFFFFFFu) : static_cast<int32_t>(raw)) != ref.acc[i];
        }
        EXPECT_EQ(bad, 0u) << "accumulator differences";
        const uint8_t* out8 = nullptr;
        const uint16_t* out16 = nullptr;
        size_t len8 = 1, len16 = 0;
        ASSERT_EQ(ttzk_trace_get_output(trace, &out8, &len8), TTZK_OK);
        EXPECT_EQ(len8, 0u);  // the bytes are for 7 bits
        ASSERT_EQ(ttzk_trace_get_output16(trace, &out16, &len16), TTZK_OK);
        ASSERT_EQ(len16, ref.values.size());
        bad = 0;
        for (size_t i = 0; i < len16; i++) {
            const int32_t v = (out16[i] & 0x8000) ? -static_cast<int32_t>(out16[i] & 0x3FF) : static_cast<int32_t>(out16[i] & 0x3FF);
            bad += v != ref.values[i];
            large += std::abs(v) > 127;
        }
        EXPECT_EQ(bad, 0u) << "output differences";
        EXPECT_GT(large, 0u) << "no output uses more than 7 bits";
        ttzk_trace_destroy(trace);
        ttzk_model_destroy(model);
        // a 7-bit model made by the extended call is the plain one
        ASSERT_EQ(ttzk_model_create_ex(dev, &layer, 1, TTZK_FLOAT32, 7, &model), TTZK_OK) << ttzk_last_error();
        ASSERT_EQ(ttzk_model_load_parameters(model, w.data(), w.size()), TTZK_OK);
        ASSERT_EQ(ttzk_model_forward(model, x.data(), x.size(), M, &trace), TTZK_OK) << ttzk_last_error();
        ASSERT_EQ(ttzk_trace_get_activation_bits(trace, &bits), TTZK_OK);
        EXPECT_EQ(bits, 7u);
        ASSERT_EQ(ttzk_trace_get_output(trace, &out8, &len8), TTZK_OK);
        const HostLayer narrow = host_layer(x, w, M, K, N);
        ASSERT_EQ(len8, narrow.out.size());
        EXPECT_EQ(std::memcmp(out8, narrow.out.data(), len8), 0);
        ASSERT_EQ(ttzk_trace_get_output16(trace, &out16, &len16), TTZK_OK);
        EXPECT_EQ(len16, 0u);
        ttzk_trace_destroy(trace);
        ttzk_model_destroy(model);
        // the table activations and the softmax with 10 bits: the exponent of the output is 10 (units of 1/1024)
        const ttzk_layer tables[2] = {{K, 64, TTZK_ACT_GELU, 0.0f}, {64, N, TTZK_ACT_SOFTMAX, 0.0f}};
        ASSERT_EQ(ttzk_model_create_ex(dev, tables, 2, TTZK_FLOAT32, 10, &model), TTZK_OK) << ttzk_last_error();
        const auto tw = uniform(static_cast<size_t>(K) * 64 + 64 * N, 13, -1.f, 1.f);
        ASSERT_EQ(ttzk_model_load_parameters(model, tw.data(), tw.size()), TTZK_OK) << ttzk_last_error();
        ASSERT_EQ(ttzk_model_forward(model, x.data(), x.size(), M, &trace), TTZK_OK) << ttzk_last_error();
        ASSERT_EQ(ttzk_trace_get_info(trace, &info), TTZK_OK);
        EXPECT_EQ(info.output_exponent, 10);
        ASSERT_EQ(ttzk_trace_get_output16(trace, &out16, &len16), TTZK_OK);
        ASSERT_EQ(len16, static_cast<size_t>(M) * N);
        for (size_t i = 0; i < M; i++) {
            int32_t sum = 0;
            for (size_t j = 0; j < N; j++) {
                EXPECT_EQ(out16[i * N + j] & 0x8000, 0) << "a probability is not negative";
                sum += out16[i * N + j] & 0x3FF;
            }
            EXPECT_NEAR(sum, 1024, N / 2 + 1) << "row " << i;
        }
        ttzk_trace_destroy(trace);
        ttzk_model_destroy(model);
        // refused: another width, more than 2048 inputs
        ttzk_model* none = nullptr;
        EXPECT_EQ(ttzk_model_create_ex(dev, &layer, 1, TTZK_FLOAT32, 8, &none), TTZK_ERR_INVALID_ARGUMENT);
        const ttzk_layer big = {2080, 32, TTZK_ACT_RELU, 0.0f};
        EXPECT_EQ(ttzk_model_create_ex(dev, &big, 1, TTZK_FLOAT32, 10, &none), TTZK_ERR_INVALID_ARGUMENT);
        EXPECT_EQ(none, nullptr);
        EXPECT_EQ(ttzk_trace_get_activation_bits(nullptr, &bits), TTZK_ERR_INVALID_ARGUMENT);
    }
    {  // a bias and a skip connection: the parameters hold the bias after the weights; the result is not the one without them
        const ttzk_layer layers[2] = {{K, K, TTZK_ACT_RELU, 0.0f}, {K, N, TTZK_ACT_NONE, 0.0f}};
        const ttzk_layer_options options[2] = {{1, -1}, {1, TTZK_NO_SKIP}};  // layer 0: a bias, and it adds the input of the network
        ttzk_model* model = nullptr;
        ASSERT_EQ(ttzk_model_create_with(dev, layers, options, 2, TTZK_FLOAT32, 7, &model), TTZK_OK) << ttzk_last_error();
        const size_t plain = static_cast<size_t>(K) * K + static_cast<size_t>(K) * N;
        const auto p = uniform(plain + K + N, 21, -0.5f, 0.5f);
        EXPECT_EQ(ttzk_model_load_parameters(model, p.data(), plain), TTZK_ERR_INVALID_ARGUMENT);  // without the biases
        ASSERT_EQ(ttzk_model_load_parameters(model, p.data(), p.size()), TTZK_OK) << ttzk_last_error();
        const auto x = uniform(static_cast<size_t>(M) * K, 22, -1.f, 1.f);
        ttzk_trace* trace = nullptr;
        ASSERT_EQ(ttzk_model_forward(model, x.data(), x.size(), M, &trace), TTZK_OK) << ttzk_last_error();
        const uint8_t* out = nullptr;
        size_t len = 0;
        ASSERT_EQ(ttzk_trace_get_output(trace, &out, &len), TTZK_OK);
        ASSERT_EQ(len, static_cast<size_t>(M) * N);
        const std::vector<uint8_t> with(out, out + len);
        ttzk_trace_destroy(trace);
        ttzk_model_destroy(model);
        // the same weights without the options
        ASSERT_EQ(ttzk_model_create_with(dev, layers, nullptr, 2, TTZK_FLOAT32, 7, &model), TTZK_OK) << ttzk_last_error();
        std::vector<float> w(p.begin(), p.begin() + K * K);
        w.insert(w.end(), p.begin() + K * K + K, p.begin() + K * K + K + K * N);
        ASSERT_EQ(ttzk_model_load_parameters(model, w.data(), w.size()), TTZK_OK) << ttzk_last_error();
        ASSERT_EQ(ttzk_model_forward(model, x.data(), x.size(), M, &trace), TTZK_OK) << ttzk_last_error();
        ASSERT_EQ(ttzk_trace_get_output(trace, &out, &len), TTZK_OK);
        EXPECT_NE(std::memcmp(out, with.data(), len), 0);
        ttzk_trace_destroy(trace);
        ttzk_model_destroy(model);
        // refused: a skip from a layer of another width, from a later layer
        const ttzk_layer_options wide_skip[2] = {{0, TTZK_NO_SKIP}, {0, 0}};
        ttzk_model* none = nullptr;
        EXPECT_EQ(ttzk_model_create_with(dev, layers, wide_skip, 2, TTZK_FLOAT32, 7, &none), TTZK_ERR_INVALID_ARGUMENT);  // 64 features added to 32
        const ttzk_layer_options later[2] = {{0, 1}, {0, TTZK_NO_SKIP}};
        EXPECT_EQ(ttzk_model_create_with(dev, layers, later, 2, TTZK_FLOAT32, 7, &none), TTZK_ERR_INVALID_ARGUMENT);
        EXPECT_EQ(none, nullptr);
    }
    {  // two layers, bf16: the shapes of the trace
        const ttzk_layer layers[2] = {{64, 128, TTZK_ACT_RELU, 0.0f}, {128, 32, TTZK_ACT_NONE, 0.0f}};
        ttzk_model* model = nullptr;
        ASSERT_EQ(ttzk_model_create(dev, layers, 2, TTZK_BFLOAT16, &model), TTZK_OK) << ttzk_last_error();
        const ttzk_layer bad_chain[2] = {{64, 128, TTZK_ACT_RELU, 0.0f}, {64, 32, TTZK_ACT_NONE, 0.0f}};
        ttzk_model* none = nullptr;
        EXPECT_EQ(ttzk_model_create(dev, bad_chain, 2, TTZK_BFLOAT16, &none), TTZK_ERR_INVALID_ARGUMENT);
        EXPECT_EQ(none, nullptr);
        const auto w = uniform(64 * 128 + 128 * 32, 3, -1.f, 1.f);
        ASSERT_EQ(ttzk_model_load_parameters(model, w.data(), w.size()), TTZK_OK) << ttzk_last_error();
        const auto x = uniform(64 * 64, 4, -2.f, 2.f);
        ttzk_trace* trace = nullptr;
        ASSERT_EQ(ttzk_model_forward(model, x.data(), x.size(), 64, &trace), TTZK_OK) << ttzk_last_error();
        ttzk_trace_layer a{}, b{};
        ASSERT_EQ(ttzk_trace_get_layer(trace, 0, &a), TTZK_OK);
        ASSERT_EQ(ttzk_trace_get_layer(trace, 1, &b), TTZK_OK);
        EXPECT_EQ(a.out_features, 128u);
        EXPECT_EQ(b.out_features, 32u);
        EXPECT_EQ(a.acc_len, 64u * 128u);
        EXPECT_EQ(b.acc_len, 64u * 32u);
        const uint8_t* out = nullptr;
        size_t out_len = 0;
        ASSERT_EQ(ttzk_trace_get_output(trace, &out, &out_len), TTZK_OK);
        EXPECT_EQ(out_len, 64u * 32u);
        ttzk_trace_destroy(trace);
        ttzk_model_destroy(model);
    }
    ttzk_device_close(dev);
}
