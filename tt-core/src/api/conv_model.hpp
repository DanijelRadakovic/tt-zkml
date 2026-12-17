// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// A network of convolutions, 2 x 2 max poolings and fully connected layers on the device, as ONE program
// (`zkml::prim::execute_conv_network`): the cores build the windows of every convolution and pool between the layers themselves.
// The trace is the one of the model: per layer its scalers and its accumulators, a row per output position of every image.

#pragma once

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
    bool relu = false;
    bool bias = false;
    uint32_t h = 0, w = 0, c = 0, kh = 0, kw = 0, stride = 1, pad = 0;
};

/// A model, a batch or a run that this program does not take (the caller runs it layer by layer instead): the float type, a layer
/// kind, or sizes that do not fit the memory of a core or the arguments of a kernel.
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
    Trace forward(const std::vector<float>& x, uint32_t images);

private:
    struct Stage;
    struct Plan;
    const Plan& plan(uint32_t images);

    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> mesh_;
    std::vector<ConvLayerSpec> layers_;
    std::vector<Stage> stages_;  // the layers the device runs (every layer but the poolings)
    uint32_t cores_ = 1;
    std::map<uint32_t, std::unique_ptr<Plan>> plans_;  // by the number of images
};

}  // namespace zkml
