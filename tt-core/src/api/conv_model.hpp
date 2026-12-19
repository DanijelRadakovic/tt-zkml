// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// A network of convolutions, 2 x 2 max poolings and fully connected layers on the device, with any activation, as ONE program
// (`zkml::prim::execute_conv_network`): the cores build the windows of every convolution and pool between the layers themselves.
// The output of every layer is kept in DRAM and a layer is run in pieces that fit a core, so the sizes of the tensors and the
// number of images do not matter, and a layer can read or add the output of any earlier layer (branches, skip connections).
// The trace is the one of the model: per layer its scalers and its accumulators, a row per output position of every image.

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

#include "api/model.hpp"
#include "api/trace.hpp"

namespace zkml {

/// One layer of a `ConvModel`. The feature map a layer reads is `[images, h, w, c]`, a row per position and a column per channel.
struct ConvLayerSpec {
    enum class Kind : uint32_t {
        Dense = 0,    ///< fully connected, on the `in_features` values of every image
        Conv = 1,     ///< `kh x kw` windows, `stride`, `pad` zeros around the map; weight row `(ci * kh + ky) * kw + kx`
        Flat = 2,     ///< fully connected on a feature map: feature `ci * h * w + position`
        MaxPool = 3,  ///< 2 x 2, stride 2; no weights
    };
    Kind kind = Kind::Dense;
    uint32_t in_features = 0;   ///< `c * kh * kw`, `h * w * c`, or the features of a fully connected layer
    uint32_t out_features = 0;  ///< output channels (a pooling: `c`)
    /// Any activation of a model (api/model.hpp). A table activation is applied by the cores to the requantized bytes of the
    /// layer, as in a fully connected model; a softmax can only be the activation of the last layer (the host computes the
    /// output of the network from its accumulators).
    Activation activation = Activation::None;
    bool bias = false;
    uint32_t h = 0, w = 0, c = 0, kh = 0, kw = 0, stride = 1, pad = 0;
    /// A skip connection: the output of this earlier layer (after its activation) is added to the accumulator, before the
    /// activation: `relu(conv(conv(x)) + x)`. It has the rows (output positions) and the channels of this layer. `no_skip`: none.
    int32_t skip_from = no_skip;
    /// The earlier layer whose output this layer READS, if it is not the layer in front of it (a branch: the projection of a
    /// residual block reads what the block's first convolution reads). `no_skip`: the layer in front.
    int32_t input_from = no_skip;
    /// A convolution whose output channel j reads input channel j only (`out_features` is `c`, `in_features` is `kh * kw`,
    /// weight row `ky * kw + kx`): an average pooling is one, with the weights 1 / (kh * kw).
    bool depthwise = false;
    /// The slope of a leaky ReLU, in [0, 1].
    float leaky_slope = 0.01f;
};

/// A model, a batch or a run that this program does not take: a layer kind or an order of layers it does not have, or sizes
/// that do not fit the memory of a core or the arguments of a kernel. (Until 2026-12-19 such a model was run layer by layer by
/// the caller; that way of running a model is gone, and this is an error of the model.)
struct ConvUnsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class ConvModel {
public:
    /// Throws `ConvUnsupported` for a model the program does not take; `std::invalid_argument` for layers that do not chain.
    ConvModel(Device& device, std::vector<ConvLayerSpec> layers, DataType dtype);
    ~ConvModel();

    const std::vector<ConvLayerSpec>& layers() const { return layers_; }

    /// `weights[l]`: `[in_features, out_features]` row-major (empty for a pooling); `biases[l]`: `out_features` values or empty.
    void load_parameters(const std::vector<std::vector<float>>& weights, const std::vector<std::vector<float>>& biases);

    /// `x`: `[images, h, w, c]` row-major (`[images, in_features]` if the first layer is fully connected). The trace has a layer per
    /// layer of the model: its accumulators `[images * positions, out_features]`; a pooling has the scalers 1 and its output where a
    /// layer has its accumulators. Throws `ConvUnsupported` if this number of images does not fit.
    /// `into`: per layer of the model, where its accumulators are written (`trace_sizes` words each; a buffer of the caller,
    /// e.g. the memory of its own trace). The trace that is returned has no accumulators then: they are copied out of the
    /// tiles of the device once, to where they stay.
    Trace forward(const std::vector<float>& x, uint32_t images, const std::vector<uint32_t*>* into = nullptr);
    /// Where the time of the last `forward` went, in milliseconds: the input (quantized, laid out, sent to the device), the
    /// program (started, and waited for), the accumulators read from the device, their copy out of the tiles into the trace,
    /// and what the host computes itself (the poolings, the output); and the cores of the card the program ran on.
    struct Timing {
        double input_ms = 0, program_ms = 0, read_ms = 0, copy_ms = 0, host_ms = 0;
        uint32_t cores = 0;  // the cores of the card the program ran on (0: not known for this program)
    };
    const Timing& last_timing() const { return last_timing_; }
    /// The words of the accumulators of every layer in the trace of `images` images (a pooling: of its output).
    std::vector<size_t> trace_sizes(uint32_t images) const;

private:
    struct Stage;
    struct Plan;
    const Plan& plan(uint32_t images);

    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> mesh_;
    std::vector<ConvLayerSpec> layers_;
    std::vector<Stage> stages_;  // the layers the device runs (every layer but the poolings)
    uint32_t cores_ = 1;
    // The layers read their windows in place, on a grid of cores (execute_conv_view); false: execute_conv_network. Decided
    // by the layers: `view_supported`.
    bool view_ = false;
    // the estimate of the time of a plan (`plan_view`): seconds per accumulator tile of a core, per product of two tiles, per layer
    static constexpr double view_tile_seconds = 12e-6, view_product_seconds = 50e-9, view_layer_seconds = 40e-6;
    uint32_t view_given_cores_ = 0;  // ZKML_CONV_CORES: the cores of the program (0: chosen per plan, `plan_view`)
    bool view_supported() const;
    void plan_view(uint32_t images, Plan& p);
    std::vector<std::array<uint32_t, 3>> dims_;        // per layer: the map behind it (h, w, c)
    std::vector<uint32_t> scale_;                      // per layer: whose scale its output has (1 + stage; a pooling: of its source)
    bool bf16_ = false;                                // the floats of the model and of an input are rounded to bf16 first
    std::shared_ptr<ttnn::Tensor> lut_;                // the tables of the table activations of the layers the cores activate
    uint32_t lut_tiles_ = 0;
    Timing last_timing_;
    std::map<uint32_t, std::unique_ptr<Plan>> plans_;  // by the number of images
};

}  // namespace zkml
