// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// What a `CardPool` and its workers (`zkml_card_worker`) say to each other. Commands and replies are `Msg` structs on a pair of pipes;
// everything large is in a shared memory region (POSIX shm, one per worker), whose layout both sides compute from the model.
//
//   INIT     region: u32 layers, u32 dtype, then per layer {u32 in, u32 out, u32 activation, f32 slope}
//   LOAD     region: the weights of every layer, one after another, f32
//   FORWARD  b = batch; region: x (f32) at 0, and the worker writes the trace at `trace_at(...)`:
//              i32 output_exponent, f32 scaler_x, f32 scaler_w[L], f32 scaler_out[L]      (at a 64-byte boundary)
//              u8 output[batch * N_last]                                                  (64-byte boundary)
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

/// Where the parts of a trace are in the region, for a batch of a model with these output widths.
struct TraceLayout {
    size_t head = 0, output = 0, end = 0;
    std::vector<size_t> acc;
    TraceLayout(uint32_t batch, uint32_t in_features, const std::vector<uint32_t>& widths) {
        const size_t L = widths.size();
        head = align64(static_cast<size_t>(batch) * in_features * 4);
        output = align64(head + 8 + 8 * L);
        size_t at = align64(output + static_cast<size_t>(batch) * widths.back());
        for (size_t l = 0; l < L; l++) {
            acc.push_back(at);
            at = align64(at + static_cast<size_t>(batch) * widths[l] * 4);
        }
        end = at;
    }
};

}  // namespace zkml::card
