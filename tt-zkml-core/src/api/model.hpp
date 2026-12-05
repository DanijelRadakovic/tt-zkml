// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "api/trace.hpp"

namespace ttnn {
class Tensor;
}
namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace zkml {

/// A Tenstorrent device. Opening it creates tt-metal's context, which is thread-affine: create, use and destroy a Device (and the Models on
/// it) on one thread, and destroy them before the process exits.
class Device {
public:
    /// Opens device `id`.
    explicit Device(uint32_t id = 0);
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    /// Number of Tenstorrent devices on the PCIe bus (does not open one).
    static uint32_t count();

    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> mesh() const { return mesh_; }

private:
    friend class Devices;
    explicit Device(std::shared_ptr<tt::tt_metal::distributed::MeshDevice> mesh);  // one of several devices opened together
    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> mesh_;
};

/// Several devices (cards, or the chips of a card with more than one), opened together: tt-metal opens the devices of a process in one
/// call. Each is a `Device` of its own, with its own cores, L1 and DRAM; nothing is shared between them and they do not talk to each
/// other. The thread rule of `Device` holds for the whole set.
class Devices {
public:
    /// Opens the devices `ids`, or every device on the PCIe bus if none is named.
    explicit Devices(std::vector<uint32_t> ids = {});
    ~Devices();
    Devices(const Devices&) = delete;
    Devices& operator=(const Devices&) = delete;

    size_t size() const { return devices_.size(); }
    Device& operator[](size_t i) { return *devices_.at(i); }
    /// The id of device `i` (as on the PCIe bus).
    uint32_t id(size_t i) const { return ids_.at(i); }

private:
    std::vector<uint32_t> ids_;
    std::vector<std::unique_ptr<Device>> devices_;
};

/// The type of the floats on the device (the input and the weights; the arithmetic is int8 either way).
enum class DataType { Float32, BFloat16 };

/// The activation of a layer. ReLU is exact on the integer accumulator; the others are lookup tables on the requantized int8 output of the layer
/// (`out = T[requantize(acc)]`, see common/activation.hpp for the definitions and the exponent of their result).
enum class Activation : uint32_t {
    None = 0,
    ReLU = 1,
    Sigmoid = 2,
    Tanh = 3,
    Swish = 4,  ///< `x * sigmoid(x)` (SiLU)
    Gelu = 5,   ///< the tanh approximation
    LeakyReLU = 6,
    /// `exp(x_j) / sum_k exp(x_k)` over the output features of every row of the batch: a table of exp, an integer sum and a division per row.
    /// At most 1024 output features; the result is in units of 1/128.
    Softmax = 7,
};

/// One fully connected layer `y = activation(x @ W)`, `W` of shape `[in_features, out_features]`.
struct LayerSpec {
    uint32_t in_features = 0;
    uint32_t out_features = 0;
    Activation activation = Activation::None;
    /// The slope of a leaky ReLU, in [0, 1]; ignored for the other activations.
    float leaky_slope = 0.01f;
};

/// A chain of quantized fully connected layers executed as one device program (`zkml::prim::execute_network`).
class Model {
public:
    /// The layers must chain (`in_features` of a layer is `out_features` of the previous one); all sizes are multiples of 32.
    Model(Device& device, std::vector<LayerSpec> layers, DataType dtype = DataType::BFloat16);
    ~Model();
    Model(Model&&) noexcept;
    Model& operator=(Model&&) noexcept;

    const std::vector<LayerSpec>& layers() const { return layers_; }
    DataType dtype() const { return dtype_; }

    /// Copies the weights to the device: `weights[l]` is `[in_features, out_features]` row-major, for every layer.
    void load_parameters(const std::vector<std::vector<float>>& weights);

    /// Runs the network on `x` (`[batch, in_features]` row-major, `batch` a multiple of 32) and returns the trace. The exponent of the output
    /// (`Trace::output_exponent`) follows from the scalers and the activations.
    Trace forward(const std::vector<float>& x, uint32_t batch) const;

    /// A forward pass in two steps, for several devices at once: `start` copies `x` to the device and starts the program without waiting
    /// for it; `finish` waits and reads the trace. `forward` is `finish(start(x, batch))`. Between the two the caller can start runs on
    /// other devices (`ModelGroup` does).
    class Run {
    public:
        Run() = default;

    private:
        friend class Model;
        std::shared_ptr<void> state_;
    };
    Run start(const std::vector<float>& x, uint32_t batch) const;
    Trace finish(Run run) const;

    /// `finish` into memory of the caller (a `CardPool` worker writes the trace straight into the memory it shares): `output` has room
    /// for `[batch, N_last]` bytes, `acc[l]` for `[batch, N_l]` words, `scaler_w` and `scaler_out` for one float per layer.
    struct TraceDest {
        uint8_t* output = nullptr;
        std::vector<uint32_t*> acc;
        float* scaler_w = nullptr;
        float* scaler_out = nullptr;
        float scaler_x = 0.f;         ///< written by `finish_into`
        int32_t output_exponent = 0;  ///< written by `finish_into`
    };
    void finish_into(Run run, TraceDest& dest) const;

private:
    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> mesh_;
    std::vector<LayerSpec> layers_;
    DataType dtype_;
    std::vector<ttnn::Tensor> weights_;
    std::vector<ttnn::Tensor> lut_;  // the lookup tables of the table activations: empty, or one tensor
};

/// The same model on several devices, for independent batches: every device has its own copy of the parameters and runs whole forward
/// passes of its own, all devices at the same time. Nothing is split: the trace of an input is exactly the trace `Model::forward` gives
/// for that input on one device (its own scalers, its own statement to prove).
///
/// What it gains: the devices compute at the same time, but one host thread copies the inputs to them and reads the traces back, and
/// reading a trace (the accumulators of every layer) takes several times longer than the device computes. Measured on four Blackhole
/// chips, 128 x 512, 32 layers: 310 passes per second on one device, 250 to 370 on four. `CardPool` (api/card_pool.hpp) gives every device
/// a process of its own, which is what scales (benchmarks/multi_card).
class ModelGroup {
public:
    ModelGroup(Devices& devices, std::vector<LayerSpec> layers, DataType dtype = DataType::BFloat16);

    size_t devices() const { return models_.size(); }
    const std::vector<LayerSpec>& layers() const { return models_.front().layers(); }

    /// Copies the weights to every device.
    void load_parameters(const std::vector<std::vector<float>>& weights);

    /// One forward pass per input (`[batch, in_features]` row-major each, the same `batch` for all): input i runs on device
    /// `i % devices()`, `devices()` inputs at a time. Returns the traces in the order of the inputs.
    std::vector<Trace> forward(const std::vector<std::vector<float>>& inputs, uint32_t batch) const;

    /// The model of device `i`, to drive it by hand (`Model::start` / `Model::finish`).
    const Model& model(size_t i) const { return models_.at(i); }

private:
    std::vector<Model> models_;
};

}  // namespace zkml
