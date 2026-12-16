// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// Independent batches on several cards (`zkml::Devices`, `zkml::ModelGroup`): the same model on every device, each device running whole
// forward passes of its own, all at the same time.
//
// Usage:  zkml_cards_bench <M> <widths> <L> <relu|none> <inputs> <reps>
//   M rows per batch, widths comma separated and cycled (as benchmarks/nn_network_deep), L layers, `inputs` batches per measurement
// Output:
//   check   every input run by the group gives the trace `Model::forward` gives for it on device 0 (output, scalers, accumulators), and
//           one input gives the same trace on every device
//   cards n the wall time of `inputs` forward passes on the first n devices (started together, n at a time), per pass and passes per second,
//           split into the time to start the runs (copy x, enqueue the program) and to finish them (wait, read the trace)
//   device  the same without reading the trace: only the device time and the enqueue (what the cards do in parallel)

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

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
           a.output_exponent == b.output_exponent;
}

double us_since(Clock::time_point t0) { return std::chrono::duration<double, std::micro>(Clock::now() - t0).count(); }

}  // namespace

int main(int argc, char** argv) {
    if (argc < 7) {
        std::fprintf(stderr, "usage: %s <M> <widths> <L> <relu|none> <inputs> <reps> [devices, e.g. 0,2]\n", argv[0]);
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

    // optional 7th argument: the devices to open, comma separated (default: all)
    std::vector<uint32_t> ids;
    if (argc > 7) {
        const std::string list = argv[7];
        for (size_t at = 0; at < list.size();) {
            const size_t comma = std::min(list.find(',', at), list.size());
            ids.push_back(std::stoul(list.substr(at, comma - at)));
            at = comma + 1;
        }
    }
    zkml::Devices devices(ids);
    const size_t N = devices.size();
    zkml::ModelGroup group(devices, layers);
    group.load_parameters(weights);
    char tag[160];
    std::snprintf(tag, sizeof tag, "M=%u widths=%s L=%u act=%s inputs=%u", M, widths.c_str(), L, act.c_str(), K);

    // ---- check ----
    size_t bad = 0;
    {
        const auto traces = group.forward(inputs, M);
        for (uint32_t i = 0; i < K; i++) {
            bad += !same(traces[i], group.model(0).forward(inputs[i], M));
        }
        const std::vector<std::vector<float>> one(N, inputs[0]);
        const auto again = group.forward(one, M);
        for (size_t d = 1; d < N; d++) {
            bad += !same(again[d], again[0]);
        }
    }
    std::printf("cards check %s devices=%zu: %zu traces differ\n", tag, N, bad);

    // ---- several processes at the same time: CARDS_WINDOW="<start, seconds since the epoch>,<seconds>" ----
    // Every process waits for the same start and counts the passes it finishes on its device 0 in the window: the sum over the processes
    // is what the cards do together (the rates the processes measure for themselves say nothing about whether they ran at the same time).
    if (const char* win = std::getenv("CARDS_WINDOW")) {
        double start_at = 0, seconds = 0;
        std::sscanf(win, "%lf,%lf", &start_at, &seconds);
        auto now = [] { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); };
        (void)group.model(0).forward(inputs[0], M);
        if (now() > start_at) {
            std::printf("cards window %s: late by %.1f s (not counted)\n", tag, now() - start_at);
            return 3;
        }
        while (now() < start_at) {
        }
        size_t passes = 0;
        while (now() < start_at + seconds) {
            (void)group.model(0).forward(inputs[passes % K], M);
            passes++;
        }
        std::printf("cards window %s: passes=%zu in %.1f s\n", tag, passes, seconds);
        return bad != 0;
    }

    // ---- time ----
    for (int threads = 0; threads < 2; threads++)
    for (size_t n = threads ? 2 : 1; n <= N; n++) {
        std::vector<double> total, start, finish;
        for (int r = 0; r < reps + 1; r++) {
            double t_start = 0, t_finish = 0;
            const auto t0 = Clock::now();
            for (size_t first = 0; first < K; first += n) {
                const size_t m = std::min<size_t>(n, K - first);
                std::vector<zkml::Model::Run> runs;
                const auto a = Clock::now();
                for (size_t i = 0; i < m; i++) {
                    runs.push_back(group.model(i).start(inputs[first + i], M));
                }
                t_start += us_since(a);
                const auto b = Clock::now();
                if (threads) {  // as ModelGroup::forward: one reader per device
                    std::vector<std::thread> readers;
                    for (size_t i = 1; i < m; i++) {
                        readers.emplace_back([&, i] { (void)group.model(i).finish(std::move(runs[i])); });
                    }
                    (void)group.model(0).finish(std::move(runs[0]));
                    for (auto& t : readers) {
                        t.join();
                    }
                } else {
                    for (size_t i = 0; i < m; i++) {
                        (void)group.model(i).finish(std::move(runs[i]));
                    }
                }
                t_finish += us_since(b);
            }
            if (r > 0) {  // the first is the warm-up
                total.push_back(us_since(t0));
                start.push_back(t_start);
                finish.push_back(t_finish);
            }
        }
        auto median = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const double t = median(total);
        std::printf(
            "cards n=%zu readers=%s %s: total_us=%.0f per_pass_us=%.1f passes_per_s=%.0f rows_per_s=%.0f (start %.1f us, finish %.1f us per pass)\n", n, threads ? "threads" : "one", tag, t,
            t / K, K * 1e6 / t, static_cast<double>(K) * M * 1e6 / t, median(start) / K, median(finish) / K);
    }
    return bad != 0;
}
