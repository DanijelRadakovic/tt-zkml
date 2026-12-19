// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The C ABI (include/tt_zkml/tt_zkml.h) on top of the public C++ API of tt-core (zkml::Device, zkml::Model, zkml::Trace).
// Every function catches all exceptions: nothing C++ crosses the boundary.

#include "tt_zkml/tt_zkml.h"

#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>

#include <span>

#include "api/card_pool.hpp"
#include "api/tt_zkml.hpp"

#ifndef TTZK_VERSION_STRING
#define TTZK_VERSION_STRING "0.1.0"
#endif

struct ttzk_device {
    std::unique_ptr<zkml::Device> device;
};
struct ttzk_model {
    zkml::Model model;
};
struct ttzk_trace {
    zkml::Trace trace;
};
struct ttzk_conv_model {
    zkml::ConvModel model;
};

namespace {

thread_local std::string g_last_error;

ttzk_status fail(ttzk_status status, std::string message) {
    g_last_error = std::move(message);
    return status;
}

// Runs `f`, turns its exceptions into a status and a message.
template <typename F>
ttzk_status guarded(F&& f, ttzk_status on_runtime_error = TTZK_ERR_INTERNAL) {
    try {
        g_last_error.clear();
        return f();
    } catch (const zkml::ConvUnsupported& e) {
        return fail(TTZK_ERR_UNSUPPORTED, e.what());
    } catch (const std::invalid_argument& e) {
        return fail(TTZK_ERR_INVALID_ARGUMENT, e.what());
    } catch (const std::logic_error& e) {
        return fail(TTZK_ERR_INVALID_ARGUMENT, e.what());
    } catch (const std::exception& e) {
        return fail(on_runtime_error, e.what());
    } catch (...) {
        return fail(TTZK_ERR_INTERNAL, "unknown exception");
    }
}

ttzk_status null_arg(const char* name) { return fail(TTZK_ERR_INVALID_ARGUMENT, std::string(name) + " is null"); }

}  // namespace

extern "C" {

uint32_t ttzk_abi_version(void) { return TTZK_ABI_VERSION; }

const char* ttzk_version(void) { return TTZK_VERSION_STRING; }

const char* ttzk_last_error(void) { return g_last_error.c_str(); }

ttzk_status ttzk_num_devices(uint32_t* out_count) {
    if (out_count == nullptr) {
        return null_arg("out_count");
    }
    return guarded(
        [&] {
            // Counts the PCIe devices without creating the tt-metal context (see the note on threads in the header).
            *out_count = zkml::Device::count();
            return TTZK_OK;
        },
        TTZK_ERR_DEVICE);
}

ttzk_status ttzk_device_open(uint32_t id, ttzk_device** out_device) {
    if (out_device == nullptr) {
        return null_arg("out_device");
    }
    *out_device = nullptr;
    return guarded(
        [&] {
            auto d = std::make_unique<ttzk_device>();
            // The tt-metal runtime writes a directory `generated/` (fabric mapping, inspector and watcher logs) into its logs directory,
            // by default the working directory of the process. For a device opened through the ABI (C, Rust) it is this project's
            // directory, `tt-abi/generated` (in its .gitignore), wherever the program is started; unless TT_METAL_LOGS_PATH is set, or the
            // library runs away from its sources (then the default of the C++ API applies, see zkml::Device).
            {
                const char* set = std::getenv("TT_METAL_LOGS_PATH");
                std::error_code ec;
                if ((set == nullptr || *set == '\0') && std::filesystem::is_directory(TTZK_ABI_SOURCE_DIR, ec)) {
                    setenv("TT_METAL_LOGS_PATH", TTZK_ABI_SOURCE_DIR, 0);
                }
            }
            d->device = std::make_unique<zkml::Device>(id);
            *out_device = d.release();
            return TTZK_OK;
        },
        TTZK_ERR_DEVICE);
}

void ttzk_device_close(ttzk_device* device) {
    try {
        delete device;
    } catch (const std::exception& e) {
        g_last_error = e.what();
    } catch (...) {
        g_last_error = "unknown exception while closing the device";
    }
}

ttzk_status ttzk_model_create(ttzk_device* device, const ttzk_layer* layers, size_t n_layers, ttzk_dtype dtype, ttzk_model** out_model) {
    return ttzk_model_create_ex(device, layers, n_layers, dtype, 7, out_model);
}

ttzk_status ttzk_model_create_ex(
    ttzk_device* device, const ttzk_layer* layers, size_t n_layers, ttzk_dtype dtype, uint32_t activation_bits, ttzk_model** out_model) {
    return ttzk_model_create_with(device, layers, nullptr, n_layers, dtype, activation_bits, out_model);
}

ttzk_status ttzk_model_create_with(
    ttzk_device* device,
    const ttzk_layer* layers,
    const ttzk_layer_options* options,
    size_t n_layers,
    ttzk_dtype dtype,
    uint32_t activation_bits,
    ttzk_model** out_model) {
    static_assert(TTZK_NO_SKIP == zkml::no_skip);
    if (out_model == nullptr) {
        return null_arg("out_model");
    }
    *out_model = nullptr;
    if (device == nullptr) {
        return null_arg("device");
    }
    if (layers == nullptr || n_layers == 0) {
        return fail(TTZK_ERR_INVALID_ARGUMENT, "layers is null or empty");
    }
    if (dtype != TTZK_FLOAT32 && dtype != TTZK_BFLOAT16) {
        return fail(TTZK_ERR_INVALID_ARGUMENT, "unknown dtype");
    }
    if (activation_bits != 7 && activation_bits != 10) {
        return fail(TTZK_ERR_INVALID_ARGUMENT, "activation_bits must be 7 or 10");
    }
    return guarded([&] {
        std::vector<zkml::LayerSpec> specs;
        for (size_t l = 0; l < n_layers; l++) {
            if (layers[l].activation > TTZK_ACT_POW5) {
                throw std::invalid_argument("layer " + std::to_string(l) + ": unknown activation");
            }
            specs.push_back(
                {layers[l].in_features,
                 layers[l].out_features,
                 static_cast<zkml::Activation>(layers[l].activation),
                 layers[l].leaky_slope,
                 options != nullptr && options[l].bias != 0,
                 options != nullptr ? options[l].skip_from : zkml::no_skip});
        }
        auto m = std::unique_ptr<ttzk_model>(
            new ttzk_model{zkml::Model(
                *device->device, std::move(specs), dtype == TTZK_FLOAT32 ? zkml::DataType::Float32 : zkml::DataType::BFloat16, activation_bits)});
        *out_model = m.release();
        return TTZK_OK;
    });
}

void ttzk_model_destroy(ttzk_model* model) { delete model; }

ttzk_status ttzk_model_load_parameters(ttzk_model* model, const float* weights, size_t count) {
    if (model == nullptr) {
        return null_arg("model");
    }
    if (weights == nullptr) {
        return null_arg("weights");
    }
    return guarded([&] {
        // per layer: its weights, then its bias if it has one
        size_t expected = 0;
        bool any_bias = false;
        for (const auto& l : model->model.layers()) {
            expected += static_cast<size_t>(l.in_features) * l.out_features + (l.bias ? l.out_features : 0u);
            any_bias = any_bias || l.bias;
        }
        if (count != expected) {
            throw std::invalid_argument("load_parameters: expected " + std::to_string(expected) + " floats, got " + std::to_string(count));
        }
        std::vector<std::vector<float>> per_layer, biases;
        size_t off = 0;
        for (const auto& l : model->model.layers()) {
            const size_t n = static_cast<size_t>(l.in_features) * l.out_features;
            per_layer.emplace_back(weights + off, weights + off + n);
            off += n;
            biases.emplace_back(weights + off, weights + off + (l.bias ? l.out_features : 0u));
            off += l.bias ? l.out_features : 0u;
        }
        model->model.load_parameters(per_layer, any_bias ? biases : std::vector<std::vector<float>>{});
        return TTZK_OK;
    });
}

ttzk_status ttzk_model_forward(ttzk_model* model, const float* x, size_t count, uint32_t batch, ttzk_trace** out_trace) {
    if (out_trace == nullptr) {
        return null_arg("out_trace");
    }
    *out_trace = nullptr;
    if (model == nullptr) {
        return null_arg("model");
    }
    if (x == nullptr) {
        return null_arg("x");
    }
    return guarded([&] {
        auto t = std::make_unique<ttzk_trace>();
        t->trace = model->model.forward(std::vector<float>(x, x + count), batch);
        *out_trace = t.release();
        return TTZK_OK;
    });
}

ttzk_status ttzk_model_forward_accumulators(ttzk_model* model, const float* x, size_t count, uint32_t batch, ttzk_trace** out_trace) {
    if (out_trace == nullptr) {
        return null_arg("out_trace");
    }
    *out_trace = nullptr;
    if (model == nullptr) {
        return null_arg("model");
    }
    if (x == nullptr) {
        return null_arg("x");
    }
    return guarded([&] {
        auto t = std::make_unique<ttzk_trace>();
        t->trace = model->model.forward_accumulators(std::vector<float>(x, x + count), batch);
        *out_trace = t.release();
        return TTZK_OK;
    });
}

ttzk_status ttzk_conv_model_create(ttzk_device* device, const ttzk_conv_layer* layers, size_t n_layers, ttzk_dtype dtype, ttzk_conv_model** out_model) {
    if (out_model == nullptr) {
        return null_arg("out_model");
    }
    *out_model = nullptr;
    if (device == nullptr || layers == nullptr) {
        return null_arg("device / layers");
    }
    return guarded([&] {
        std::vector<zkml::ConvLayerSpec> specs;
        for (size_t l = 0; l < n_layers; l++) {
            const auto& y = layers[l];
            if (y.kind > TTZK_LAYER_MAX_POOL) {
                throw std::invalid_argument("layer " + std::to_string(l) + ": kind " + std::to_string(y.kind));
            }
            specs.push_back({static_cast<zkml::ConvLayerSpec::Kind>(y.kind), y.in_features, y.out_features, static_cast<zkml::Activation>(y.activation), y.bias != 0, y.h, y.w, y.c, y.kh, y.kw, y.stride, y.pad, y.skip_from, y.input_from, y.depthwise != 0, y.leaky_slope});
        }
        *out_model = new ttzk_conv_model{zkml::ConvModel(*device->device, std::move(specs), dtype == TTZK_FLOAT32 ? zkml::DataType::Float32 : zkml::DataType::BFloat16)};
        return TTZK_OK;
    });
}

void ttzk_conv_model_destroy(ttzk_conv_model* model) { delete model; }

ttzk_status ttzk_conv_model_load_parameters(ttzk_conv_model* model, const float* weights, size_t count) {
    if (model == nullptr || weights == nullptr) {
        return null_arg("model / weights");
    }
    return guarded([&] {
        const auto size_of = [](const zkml::ConvLayerSpec& l) {
            return l.kind == zkml::ConvLayerSpec::Kind::MaxPool ? size_t{0} : static_cast<size_t>(l.in_features) * l.out_features;
        };
        size_t expected = 0;
        for (const auto& l : model->model.layers()) {
            expected += size_of(l) + (l.bias ? l.out_features : 0u);
        }
        if (count != expected) {
            throw std::invalid_argument("load_parameters: expected " + std::to_string(expected) + " floats, got " + std::to_string(count));
        }
        std::vector<std::vector<float>> per_layer, biases;
        size_t off = 0;
        for (const auto& l : model->model.layers()) {
            per_layer.emplace_back(weights + off, weights + off + size_of(l));
            off += size_of(l);
            biases.emplace_back(weights + off, weights + off + (l.bias ? l.out_features : 0u));
            off += l.bias ? l.out_features : 0u;
        }
        model->model.load_parameters(per_layer, biases);
        return TTZK_OK;
    });
}

ttzk_status ttzk_conv_model_forward(ttzk_conv_model* model, const float* x, size_t count, uint32_t images, ttzk_trace** out_trace) {
    if (out_trace == nullptr) {
        return null_arg("out_trace");
    }
    *out_trace = nullptr;
    if (model == nullptr || x == nullptr) {
        return null_arg("model / x");
    }
    return guarded([&] {
        auto t = std::make_unique<ttzk_trace>();
        t->trace = model->model.forward(std::vector<float>(x, x + count), images);
        *out_trace = t.release();
        return TTZK_OK;
    });
}

ttzk_status ttzk_conv_model_last_timing(const ttzk_conv_model* model, ttzk_conv_timing* out_timing) {
    if (model == nullptr || out_timing == nullptr) {
        return null_arg("model / out_timing");
    }
    const auto& t = model->model.last_timing();
    *out_timing = ttzk_conv_timing{t.input_ms, t.program_ms, t.read_ms, t.copy_ms, t.host_ms, t.cores};
    return TTZK_OK;
}

ttzk_status ttzk_conv_model_trace_sizes(ttzk_conv_model* model, uint32_t images, size_t* out_words, size_t layers) {
    if (model == nullptr || out_words == nullptr) {
        return null_arg("model / out_words");
    }
    return guarded([&] {
        const auto sizes = model->model.trace_sizes(images);
        if (sizes.size() != layers) {
            return fail(TTZK_ERR_INVALID_ARGUMENT, "the model has " + std::to_string(sizes.size()) + " layers, not " + std::to_string(layers));
        }
        std::copy(sizes.begin(), sizes.end(), out_words);
        return TTZK_OK;
    });
}

ttzk_status ttzk_conv_model_forward_into(
    ttzk_conv_model* model, const float* x, size_t count, uint32_t images, uint32_t* const* acc, const size_t* acc_words, size_t layers, ttzk_trace** out_trace) {
    if (out_trace == nullptr) {
        return null_arg("out_trace");
    }
    *out_trace = nullptr;
    if (model == nullptr || x == nullptr || acc == nullptr || acc_words == nullptr) {
        return null_arg("model / x / acc / acc_words");
    }
    return guarded([&] {
        const auto sizes = model->model.trace_sizes(images);
        if (sizes.size() != layers) {
            return fail(TTZK_ERR_INVALID_ARGUMENT, "the model has " + std::to_string(sizes.size()) + " layers, not " + std::to_string(layers));
        }
        std::vector<uint32_t*> into(layers);
        for (size_t l = 0; l < layers; l++) {
            if (acc_words[l] != sizes[l] || (acc[l] == nullptr && sizes[l] != 0)) {
                return fail(TTZK_ERR_INVALID_ARGUMENT, "layer " + std::to_string(l) + ": a buffer of " + std::to_string(sizes[l]) + " words for its accumulators");
            }
            into[l] = acc[l];
        }
        auto t = std::make_unique<ttzk_trace>();
        t->trace = model->model.forward(std::vector<float>(x, x + count), images, &into);
        *out_trace = t.release();
        return TTZK_OK;
    });
}

ttzk_status ttzk_trace_get_info(const ttzk_trace* trace, ttzk_trace_info* out_info) {
    if (trace == nullptr) {
        return null_arg("trace");
    }
    if (out_info == nullptr) {
        return null_arg("out_info");
    }
    out_info->batch = trace->trace.batch;
    out_info->in_features = trace->trace.in_features;
    out_info->layers = trace->trace.layers();
    out_info->scaler_x = trace->trace.scaler_x;
    out_info->output_exponent = trace->trace.output_exponent;
    return TTZK_OK;
}

ttzk_status ttzk_trace_get_layer(const ttzk_trace* trace, uint32_t layer, ttzk_trace_layer* out_layer) {
    if (trace == nullptr) {
        return null_arg("trace");
    }
    if (out_layer == nullptr) {
        return null_arg("out_layer");
    }
    const auto& t = trace->trace;
    if (layer >= t.layers()) {
        return fail(TTZK_ERR_INVALID_ARGUMENT, "layer " + std::to_string(layer) + " out of range (" + std::to_string(t.layers()) + " layers)");
    }
    out_layer->out_features = t.widths[layer];
    out_layer->scaler_w = t.scaler_w[layer];
    out_layer->scaler_out = t.scaler_out[layer];
    out_layer->acc = t.acc[layer].data();
    out_layer->acc_len = t.acc[layer].size();
    return TTZK_OK;
}

ttzk_status ttzk_trace_get_output(const ttzk_trace* trace, const uint8_t** out_data, size_t* out_len) {
    if (trace == nullptr) {
        return null_arg("trace");
    }
    if (out_data == nullptr || out_len == nullptr) {
        return null_arg("out_data / out_len");
    }
    *out_data = trace->trace.output.data();
    *out_len = trace->trace.output.size();
    return TTZK_OK;
}

ttzk_status ttzk_trace_get_activation_bits(const ttzk_trace* trace, uint32_t* out_bits) {
    if (trace == nullptr) {
        return null_arg("trace");
    }
    if (out_bits == nullptr) {
        return null_arg("out_bits");
    }
    *out_bits = trace->trace.activation_bits;
    return TTZK_OK;
}

ttzk_status ttzk_trace_get_output16(const ttzk_trace* trace, const uint16_t** out_data, size_t* out_len) {
    if (trace == nullptr) {
        return null_arg("trace");
    }
    if (out_data == nullptr || out_len == nullptr) {
        return null_arg("out_data / out_len");
    }
    *out_data = trace->trace.output16.data();
    *out_len = trace->trace.output16.size();
    return TTZK_OK;
}

void ttzk_trace_destroy(ttzk_trace* trace) { delete trace; }

ttzk_status ttzk_pot_k(float absmax, uint32_t bits, int32_t* out_k) {
    if (out_k == nullptr) {
        return null_arg("out_k");
    }
    if (bits != 8 && bits != 11 && bits != 16 && bits != 32) {
        return fail(TTZK_ERR_INVALID_ARGUMENT, "bits must be 8, 11, 16 or 32");
    }
    if (!std::isfinite(absmax) || absmax < 0.0f) {
        return fail(TTZK_ERR_INVALID_ARGUMENT, "absmax must be finite and not negative");
    }
    return guarded([&] {
        const double q = std::ldexp(1.0, static_cast<int>(bits) - 1) - 1.0;
        int32_t k = 127;  // an all-zero input gets the largest exponent
        while (std::ldexp(static_cast<double>(absmax), k) > q) {
            k--;
        }
        *out_k = k;
        return TTZK_OK;
    });
}

struct ttzk_pool {
    std::unique_ptr<zkml::CardPool> pool;
    // per card: the views of its last pass, and the arrays `ttzk_pool_trace` points to
    struct Last {
        zkml::TraceView view;
        std::vector<const uint32_t*> acc;
    };
    std::vector<Last> last;
};

ttzk_status ttzk_pool_create(
    const ttzk_layer* layers,
    const ttzk_layer_options* options,
    size_t n_layers,
    ttzk_dtype dtype,
    uint32_t activation_bits,
    const uint32_t* device_ids,
    size_t n_device_ids,
    ttzk_pool** out_pool) {
    if (out_pool == nullptr) {
        return null_arg("out_pool");
    }
    *out_pool = nullptr;
    if (layers == nullptr || n_layers == 0) {
        return fail(TTZK_ERR_INVALID_ARGUMENT, "layers is null or empty");
    }
    if (dtype != TTZK_FLOAT32 && dtype != TTZK_BFLOAT16) {
        return fail(TTZK_ERR_INVALID_ARGUMENT, "unknown dtype");
    }
    if (activation_bits != 7 && activation_bits != 10) {
        return fail(TTZK_ERR_INVALID_ARGUMENT, "activation_bits must be 7 or 10");
    }
    if (device_ids == nullptr && n_device_ids != 0) {
        return null_arg("device_ids");
    }
    return guarded(
        [&] {
            std::vector<zkml::LayerSpec> specs;
            for (size_t l = 0; l < n_layers; l++) {
                if (layers[l].activation > TTZK_ACT_POW5) {
                    throw std::invalid_argument("layer " + std::to_string(l) + ": unknown activation");
                }
                specs.push_back(
                    {layers[l].in_features,
                     layers[l].out_features,
                     static_cast<zkml::Activation>(layers[l].activation),
                     layers[l].leaky_slope,
                     options != nullptr && options[l].bias != 0,
                     options != nullptr ? options[l].skip_from : zkml::no_skip});
            }
            auto p = std::make_unique<ttzk_pool>();
            p->pool = std::make_unique<zkml::CardPool>(
                std::move(specs),
                dtype == TTZK_FLOAT32 ? zkml::DataType::Float32 : zkml::DataType::BFloat16,
                std::vector<uint32_t>(device_ids, device_ids + n_device_ids),
                activation_bits);
            p->last.resize(p->pool->cards());
            *out_pool = p.release();
            return TTZK_OK;
        },
        TTZK_ERR_DEVICE);
}

void ttzk_pool_destroy(ttzk_pool* pool) {
    try {
        delete pool;
    } catch (const std::exception& e) {
        g_last_error = e.what();
    } catch (...) {
        g_last_error = "unknown exception while stopping the pool";
    }
}

ttzk_status ttzk_pool_cards(const ttzk_pool* pool, uint32_t* out_cards) {
    if (pool == nullptr) {
        return null_arg("pool");
    }
    if (out_cards == nullptr) {
        return null_arg("out_cards");
    }
    *out_cards = static_cast<uint32_t>(pool->pool->cards());
    return TTZK_OK;
}

ttzk_status ttzk_pool_load_parameters(ttzk_pool* pool, const float* weights, size_t count) {
    if (pool == nullptr) {
        return null_arg("pool");
    }
    if (weights == nullptr) {
        return null_arg("weights");
    }
    return guarded([&] {
        // per layer: its weights, then its bias if it has one (as ttzk_model_load_parameters)
        size_t expected = 0;
        bool any_bias = false;
        for (const auto& l : pool->pool->layers()) {
            expected += static_cast<size_t>(l.in_features) * l.out_features + (l.bias ? l.out_features : 0u);
            any_bias = any_bias || l.bias;
        }
        if (count != expected) {
            throw std::invalid_argument("load_parameters: expected " + std::to_string(expected) + " floats, got " + std::to_string(count));
        }
        std::vector<std::vector<float>> per_layer, biases;
        size_t off = 0;
        for (const auto& l : pool->pool->layers()) {
            const size_t n = static_cast<size_t>(l.in_features) * l.out_features;
            per_layer.emplace_back(weights + off, weights + off + n);
            off += n;
            biases.emplace_back(weights + off, weights + off + (l.bias ? l.out_features : 0u));
            off += l.bias ? l.out_features : 0u;
        }
        pool->pool->load_parameters(per_layer, any_bias ? biases : std::vector<std::vector<float>>{});
        return TTZK_OK;
    });
}

ttzk_status ttzk_pool_submit(ttzk_pool* pool, uint32_t card, const float* x, size_t count, uint32_t batch) {
    if (pool == nullptr) {
        return null_arg("pool");
    }
    if (x == nullptr) {
        return null_arg("x");
    }
    if (card >= pool->pool->cards()) {
        return fail(TTZK_ERR_INVALID_ARGUMENT, "the pool has no such card");
    }
    return guarded([&] {
        pool->pool->submit(card, std::span<const float>(x, count), batch);
        return TTZK_OK;
    });
}

ttzk_status ttzk_pool_wait(ttzk_pool* pool, uint32_t card, ttzk_pool_trace* out_trace) {
    if (pool == nullptr) {
        return null_arg("pool");
    }
    if (out_trace == nullptr) {
        return null_arg("out_trace");
    }
    if (card >= pool->pool->cards()) {
        return fail(TTZK_ERR_INVALID_ARGUMENT, "the pool has no such card");
    }
    return guarded([&] {
        auto& last = pool->last[card];
        last.view = pool->pool->wait(card);
        const auto& v = last.view;
        last.acc.clear();
        for (const auto& a : v.acc) {
            last.acc.push_back(a.data());
        }
        out_trace->batch = v.batch;
        out_trace->in_features = v.in_features;
        out_trace->layers = v.layers();
        out_trace->activation_bits = v.activation_bits;
        out_trace->scaler_x = v.scaler_x;
        out_trace->output_exponent = v.output_exponent;
        out_trace->widths = v.widths.data();
        out_trace->scaler_w = v.scaler_w.data();
        out_trace->scaler_out = v.scaler_out.data();
        out_trace->output = v.output.data();
        out_trace->output_len = v.output.size();
        out_trace->output16 = v.output16.data();
        out_trace->output16_len = v.output16.size();
        out_trace->acc = last.acc.data();
        out_trace->worker_us = v.worker_us;
        return TTZK_OK;
    });
}

}  // extern "C"
