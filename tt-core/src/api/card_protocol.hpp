// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// What a `CardPool` and its workers (`zkml_card_worker`) say to each other. Commands and replies are `Msg` structs on a pair of pipes;
// everything large is in a shared memory region (POSIX shm, one per worker), whose layout both sides compute from the model.
//
//   INIT     region: u32 layers, u32 dtype, u32 activation bits (7 or 10), then per layer
//              {u32 in, u32 out, u32 activation, f32 slope, u32 bias (0 or 1), i32 skip_from}
//   LOAD     region: the weights of every layer, one after another, f32; then the bias of every layer that has one, f32
//   FORWARD  b = batch; region: x (f32) at 0, and the worker writes the trace at `trace_at(...)`:
//              i32 output_exponent, f32 scaler_x, f32 scaler_w[L], f32 scaler_out[L]      (at a 64-byte boundary)
//              u8 output[batch * N_last], or u16 with 10-bit activations                  (64-byte boundary)
//              u32 acc of layer 0, 1, ...                                                 (each at a 64-byte boundary)
//   QUIT
//
// `a` of a command is the size of the region: the caller grows it (never shrinks) before a command that needs more, and the worker maps
// it again when the size has changed. A reply has status 0, or 1 and `a` bytes of an error message after it on the pipe.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace zkml::card {

enum Cmd : uint32_t { init = 1, load = 2, forward = 3, quit = 4 };

struct Msg {
    uint32_t cmd = 0;
    uint32_t status = 0;
    uint64_t a = 0, b = 0;
};

constexpr size_t align64(size_t n) { return (n + 63) & ~size_t{63}; }

/// The u32 words of INIT: 3, then 6 per layer.
constexpr size_t init_head = 3, init_per_layer = 6;

/// Where the parts of a trace are in the region, for a batch of a model with these output widths (`activation_bits` 10: an output
/// value has 16 bits).
struct TraceLayout {
    size_t head = 0, output = 0, end = 0;
    std::vector<size_t> acc;
    TraceLayout(uint32_t batch, uint32_t in_features, const std::vector<uint32_t>& widths, uint32_t activation_bits = 7) {
        const size_t L = widths.size();
        head = align64(static_cast<size_t>(batch) * in_features * 4);
        output = align64(head + 8 + 8 * L);
        size_t at = align64(output + static_cast<size_t>(batch) * widths.back() * (activation_bits == 10 ? 2 : 1));
        for (size_t l = 0; l < L; l++) {
            acc.push_back(at);
            at = align64(at + static_cast<size_t>(batch) * widths[l] * 4);
        }
        end = at;
    }
};

}  // namespace zkml::card
