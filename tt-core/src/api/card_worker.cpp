// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The worker of a `zkml::CardPool`: one process that opens one card, keeps a model on it, and runs the forward passes its pool asks for
// (api/card_protocol.hpp). Started by the pool:  zkml_card_worker <device id> <shm name> <read fd> <write fd>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "api/card_protocol.hpp"
#include "api/model.hpp"

namespace {

using zkml::card::Msg;

bool read_all(int fd, void* p, size_t n) {
    auto* c = static_cast<char*>(p);
    while (n != 0) {
        const ssize_t r = ::read(fd, c, n);
        if (r <= 0) {
            return false;
        }
        c += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}
bool write_all(int fd, const void* p, size_t n) {
    const auto* c = static_cast<const char*>(p);
    while (n != 0) {
        const ssize_t r = ::write(fd, c, n);
        if (r <= 0) {
            return false;
        }
        c += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "zkml_card_worker is started by zkml::CardPool\n");
        return 2;
    }
    const uint32_t device_id = static_cast<uint32_t>(std::atoi(argv[1]));
    const int in = std::atoi(argv[3]), out = std::atoi(argv[4]);
    const int shm = ::shm_open(argv[2], O_RDWR, 0);
    if (shm < 0) {
        return 3;
    }
    uint8_t* region = nullptr;
    size_t region_size = 0;
    auto map = [&](size_t size) {
        if (size == region_size) {
            return;
        }
        if (region != nullptr) {
            ::munmap(region, region_size);
        }
        region = static_cast<uint8_t*>(::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, shm, 0));
        if (region == MAP_FAILED) {
            throw std::runtime_error("the worker could not map the shared memory");
        }
        region_size = size;
    };
    uint64_t spent_us = 0;  // of the command just done: reported with its reply
    auto reply = [&](const std::string& error) {
        Msg m;
        m.status = error.empty() ? 0 : 1;
        m.a = error.size();
        m.b = spent_us;
        return write_all(out, &m, sizeof m) && (error.empty() || write_all(out, error.data(), error.size()));
    };

    std::unique_ptr<zkml::Device> device;
    std::unique_ptr<zkml::Model> model;
    std::vector<zkml::LayerSpec> layers;
    uint32_t activation_bits = 7;
    try {
        (void)device_id;  // the pool made this card the only one the process sees (TT_VISIBLE_DEVICES): it is device 0 here
        device = std::make_unique<zkml::Device>(0);
    } catch (const std::exception& e) {
        reply(std::string("device ") + argv[1] + ": " + e.what());
        return 4;
    }
    if (!reply("")) {  // "the card is open"
        return 5;
    }
    Msg m;
    while (read_all(in, &m, sizeof m) && m.cmd != zkml::card::quit) {
        std::string error;
        const auto began = std::chrono::steady_clock::now();
        try {
            map(m.a);
            if (m.cmd == zkml::card::init) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(region);
                const uint32_t n = p[0];
                const auto dtype = static_cast<zkml::DataType>(p[1]);
                activation_bits = p[2];
                layers.clear();
                for (uint32_t l = 0; l < n; l++) {
                    const uint32_t* q = p + zkml::card::init_head + zkml::card::init_per_layer * l;
                    zkml::LayerSpec s;
                    s.in_features = q[0];
                    s.out_features = q[1];
                    s.activation = static_cast<zkml::Activation>(q[2]);
                    std::memcpy(&s.leaky_slope, &q[3], 4);
                    s.bias = q[4] != 0;
                    std::memcpy(&s.skip_from, &q[5], 4);
                    layers.push_back(s);
                }
                model.reset();
                model = std::make_unique<zkml::Model>(*device, layers, dtype, activation_bits);
            } else if (m.cmd == zkml::card::load) {
                if (!model) {
                    throw std::logic_error("no model");
                }
                std::vector<std::vector<float>> weights;
                const float* w = reinterpret_cast<const float*>(region);
                for (const auto& s : layers) {
                    const size_t n = static_cast<size_t>(s.in_features) * s.out_features;
                    weights.emplace_back(w, w + n);
                    w += n;
                }
                std::vector<std::vector<float>> biases(layers.size());
                for (size_t l = 0; l < layers.size(); l++) {
                    if (layers[l].bias) {
                        biases[l].assign(w, w + layers[l].out_features);
                        w += layers[l].out_features;
                    }
                }
                model->load_parameters(weights, biases);
            } else if (m.cmd == zkml::card::forward) {
                if (!model) {
                    throw std::logic_error("no model");
                }
                const uint32_t batch = static_cast<uint32_t>(m.b);
                const uint32_t in_features = layers.front().in_features;
                const float* x = reinterpret_cast<const float*>(region);
                std::vector<uint32_t> widths;
                for (const auto& s : layers) {
                    widths.push_back(s.out_features);
                }
                const zkml::card::TraceLayout at(batch, in_features, widths, activation_bits);
                if (at.end > region_size) {
                    throw std::logic_error("the shared memory is too small for the trace");
                }
                const size_t L = widths.size();
                // the input is copied out of the region (the device takes it from a vector); the trace is written straight into it
                auto run = model->start(std::vector<float>(x, x + static_cast<size_t>(batch) * in_features), batch);
                zkml::Model::TraceDest dest;
                if (activation_bits == 10) {
                    dest.output16 = reinterpret_cast<uint16_t*>(region + at.output);
                } else {
                    dest.output = region + at.output;
                }
                dest.scaler_w = reinterpret_cast<float*>(region + at.head + 8);
                dest.scaler_out = reinterpret_cast<float*>(region + at.head + 8 + 4 * L);
                for (size_t l = 0; l < L; l++) {
                    dest.acc.push_back(reinterpret_cast<uint32_t*>(region + at.acc[l]));
                }
                model->finish_into(std::move(run), dest);
                std::memcpy(region + at.head, &dest.output_exponent, 4);
                std::memcpy(region + at.head + 4, &dest.scaler_x, 4);
            } else {
                throw std::logic_error("unknown command");
            }
        } catch (const std::exception& e) {
            error = e.what();
            if (error.empty()) {
                error = "error";
            }
        }
        spent_us = static_cast<uint64_t>(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - began).count());
        if (!reply(error)) {
            break;
        }
    }
    // the model and the device are closed here, on the thread that opened them, before the process exits
    model.reset();
    device.reset();
    return 0;
}
