// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "api/model.hpp"
#include "api/trace.hpp"

namespace zkml {

/// The trace of one forward pass, as views into the memory a worker of a `CardPool` shares with the caller: nothing is copied. The fields
/// are those of `Trace`. A view is valid until the next forward pass on the same card (and until the pool is destroyed).
struct TraceView {
    uint32_t batch = 0;
    uint32_t in_features = 0;
    std::vector<uint32_t> widths;
    /// 7, or 10: then the output is in `output16` (as in `Trace`) and `output` is empty.
    uint32_t activation_bits = 7;
    std::span<const uint8_t> output;
    std::span<const uint16_t> output16;
    float scaler_x = 0.f;
    std::span<const float> scaler_w;
    std::span<const float> scaler_out;
    int32_t output_exponent = 0;
    std::vector<std::span<const uint32_t>> acc;
    /// What the worker spent on this pass (copy the input to the card, run, read the trace into the shared memory), in microseconds.
    double worker_us = 0;

    uint32_t layers() const { return static_cast<uint32_t>(widths.size()); }
    /// A `Trace` that owns its data.
    Trace copy() const;
};

/// Independent batches on several cards, one WORKER PROCESS per card.
///
/// Every card runs whole forward passes of its own (a batch has its own scalers and is its own statement, as on one card). The cards
/// compute at the same time in any case; what one process cannot do in parallel is the host's part of a pass, reading the trace back,
/// which is most of it (benchmarks/multi_card). So every card has a process of its own (`zkml_card_worker`, started here), which opens
/// the card once and stays; the input goes to it and the trace comes back through memory shared with the caller (POSIX shared memory:
/// RAM, no file on a disk), without a copy on the caller's side.
///
/// The caller does not open the cards itself (a card belongs to one process), and must not have opened one EARLIER either: tt-metal
/// keeps the lock of a chip until the process ends, also after its `Device` is closed, and a worker would wait for it for ever. A pool
/// first and a `Device` after it is fine. One thread uses a pool. The destructor stops the workers.
class CardPool {
public:
    /// Starts a worker for each of `device_ids` (every device on the PCIe bus if none is named) and creates the model on it. Returns when
    /// every worker has its card open. Throws if a worker cannot be started or reports an error.
    /// `activation_bits` is 7 or 10, as for `Model`.
    CardPool(std::vector<LayerSpec> layers, DataType dtype = DataType::BFloat16, std::vector<uint32_t> device_ids = {}, uint32_t activation_bits = 7);
    ~CardPool();
    CardPool(const CardPool&) = delete;
    CardPool& operator=(const CardPool&) = delete;

    size_t cards() const;
    uint32_t device_id(size_t card) const;
    const std::vector<LayerSpec>& layers() const;
    uint32_t activation_bits() const;

    /// Copies the weights to every card (`weights[l]` is `[in_features, out_features]` row-major), and the bias of every layer that has
    /// one (`biases[l]`, `out_features` values; empty for a layer without; `biases` may be left out if no layer has one).
    void load_parameters(const std::vector<std::vector<float>>& weights, const std::vector<std::vector<float>>& biases = {});

    /// One forward pass per input (`[batch, in_features]` row-major each), input i on card `i % cards()`, `cards()` at a time. The views
    /// of a card are valid until its next pass, so with more inputs than cards only the last round's are (use `submit` / `wait`, or copy).
    std::vector<TraceView> forward(const std::vector<std::vector<float>>& inputs, uint32_t batch);

    /// The two steps of a pass on one card: `submit` gives the worker its input and returns at once, `wait` returns the trace when the
    /// worker is done. Between them the caller submits to other cards, or works on the traces it has.
    void submit(size_t card, std::span<const float> x, uint32_t batch);
    TraceView wait(size_t card);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace zkml
