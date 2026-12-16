// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// `zkml::CardPool`: one worker process per card, the traces handed back through shared memory.
//
// Usage:  zkml_cards_pool_bench <M> <widths> <L> <relu|none> <inputs> <reps>
// Output:
//   pool n=..    forward passes per second on the first n cards (n inputs submitted, then waited for), the traces not touched by the
//                caller, and with the caller reading every byte of every trace on one thread (`read`)
//   pool check   every trace of the pool against `Model::forward` on device 0 in this process (after the pool is gone), and one input
//                on every card

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "api/card_pool.hpp"
#include "api/model.hpp"

using Clock = std::chrono::steady_clock;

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

bool same(const zkml::Trace& a, const zkml::Trace& b) {
    return a.output == b.output && a.acc == b.acc && a.scaler_x == b.scaler_x && a.scaler_w == b.scaler_w && a.scaler_out == b.scaler_out &&
           a.output_exponent == b.output_exponent && a.widths == b.widths && a.batch == b.batch;
}

uint64_t read_all(const zkml::TraceView& t) {
    uint64_t s = 0;
    for (const uint8_t b : t.output) {
        s += b;
    }
    for (const auto& a : t.acc) {
        for (const uint32_t v : a) {
            s += v;
        }
    }
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 7) {
        std::fprintf(stderr, "usage: %s <M> <widths> <L> <relu|none> <inputs> <reps>\n", argv[0]);
        return 2;
    }
    const uint32_t M = std::atoi(argv[1]);
    const std::string widths = argv[2], act = argv[4];
    const uint32_t L = std::atoi(argv[3]), K = std::atoi(argv[5]);
    const int reps = std::atoi(argv[6]);
    std::vector<uint32_t> cycle, dims;
    for (size_t at = 0; at < widths.size();) {
        const size_t comma = std::min(widths.find(',', at), widths.size());
        cycle.push_back(std::stoul(widths.substr(at, comma - at)));
        at = comma + 1;
    }
    for (uint32_t l = 0; l <= L; l++) {
        dims.push_back(cycle[l % cycle.size()]);
    }
    std::vector<zkml::LayerSpec> layers;
    std::vector<std::vector<float>> weights;
    for (uint32_t l = 0; l < L; l++) {
        layers.push_back({dims[l], dims[l + 1], act == "relu" && l + 1 < L ? zkml::Activation::ReLU : zkml::Activation::None});
        weights.push_back(uniform(static_cast<size_t>(dims[l]) * dims[l + 1], 100 + l, -2.f, 2.f));
    }
    std::vector<std::vector<float>> inputs;
    for (uint32_t i = 0; i < K; i++) {
        inputs.push_back(uniform(static_cast<size_t>(M) * dims[0], 7 + i, -2.f, 2.f));
    }
    char tag[160];
    std::snprintf(tag, sizeof tag, "M=%u widths=%s L=%u act=%s inputs=%u", M, widths.c_str(), L, act.c_str(), K);

    std::vector<zkml::Trace> kept;      // input i from the pool (on card i % N)
    std::vector<zkml::Trace> one_input; // input 0 on every card
    size_t N = 0;
    {
        const auto t0 = Clock::now();
        zkml::CardPool pool(layers);
        N = pool.cards();
        pool.load_parameters(weights);
        std::printf("pool start %s cards=%zu: %.1f s to start the workers, open the cards and load the model\n", tag, N,
                    std::chrono::duration<double>(Clock::now() - t0).count());
        for (size_t first = 0; first < K; first += N) {  // a round at a time: a view is valid until the card's next pass
            const size_t m = std::min<size_t>(N, K - first);
            for (size_t i = 0; i < m; i++) {
                pool.submit(i, inputs[first + i], M);
            }
            for (size_t i = 0; i < m; i++) {
                kept.push_back(pool.wait(i).copy());
            }
        }
        for (size_t i = 0; i < N; i++) {
            pool.submit(i, inputs[0], M);
        }
        for (size_t i = 0; i < N; i++) {
            one_input.push_back(pool.wait(i).copy());
        }
        for (int touch = 0; touch < 2; touch++) {
            for (size_t n = 1; n <= N; n++) {
                std::vector<double> total;
                uint64_t sink = 0;
                double worker_us = 0;
                for (int r = 0; r < reps + 1; r++) {
                    const auto a = Clock::now();
                    for (size_t first = 0; first < K; first += n) {
                        const size_t m = std::min<size_t>(n, K - first);
                        for (size_t i = 0; i < m; i++) {
                            pool.submit(i, inputs[first + i], M);
                        }
                        for (size_t i = 0; i < m; i++) {
                            const auto t = pool.wait(i);
                            worker_us += r > 0 ? t.worker_us : 0;
                            if (touch) {
                                sink += read_all(t);
                            }
                        }
                    }
                    if (r > 0) {
                        total.push_back(std::chrono::duration<double, std::micro>(Clock::now() - a).count());
                    }
                }
                std::sort(total.begin(), total.end());
                const double t = total[total.size() / 2];
                std::printf(
                    "pool n=%zu %s%s: per_pass_us=%.1f passes_per_s=%.0f rows_per_s=%.0f worker_us_per_pass=%.0f%s\n", n, touch ? "read " : "", tag,
                    t / K, K * 1e6 / t, static_cast<double>(K) * M * 1e6 / t, worker_us / (static_cast<double>(K) * reps), sink == 1 ? "!" : "");
            }
        }
    }  // the workers stop here and give their cards back

    size_t bad = 0;
    {
        zkml::Device device(0);
        zkml::Model model(device, layers);
        model.load_parameters(weights);
        for (uint32_t i = 0; i < K; i++) {
            bad += !same(kept[i], model.forward(inputs[i], M));
        }
        for (size_t d = 0; d < N; d++) {
            bad += !same(one_input[d], kept[0]);
        }
    }
    std::printf("pool check %s cards=%zu: %zu traces differ\n", tag, N, bad);
    return bad != 0;
}
