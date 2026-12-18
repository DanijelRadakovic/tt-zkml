// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include "api/model.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

#include <tt-metalium/host_api.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/host_buffer/functions.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>
#include <tt-umd/pcie/pci_device.hpp>

#include "common/activation.hpp"
#include "device/operations/network_execution/activation_bank.hpp"
#include "device/operations/network_execution/execute_network.hpp"

namespace zkml {

namespace {

tt::tt_metal::DataType to_tt(DataType t) { return t == DataType::Float32 ? tt::tt_metal::DataType::FLOAT32 : tt::tt_metal::DataType::BFLOAT16; }

// The two enums have the same values (the public header does not include the operation's): checked here, converted by value.
#define ZKML_SAME_ACTIVATION(name) \
    static_assert(static_cast<uint32_t>(Activation::name) == static_cast<uint32_t>(zkml::prim::Activation::name), "activation ids differ")
ZKML_SAME_ACTIVATION(None);
ZKML_SAME_ACTIVATION(ReLU);
ZKML_SAME_ACTIVATION(Sigmoid);
ZKML_SAME_ACTIVATION(Tanh);
ZKML_SAME_ACTIVATION(Swish);
ZKML_SAME_ACTIVATION(Gelu);
ZKML_SAME_ACTIVATION(LeakyReLU);
ZKML_SAME_ACTIVATION(Softmax);
ZKML_SAME_ACTIVATION(ReLU6);
ZKML_SAME_ACTIVATION(Sqrt);
ZKML_SAME_ACTIVATION(Rsqrt);
ZKML_SAME_ACTIVATION(Exp);
ZKML_SAME_ACTIVATION(Pow2);
ZKML_SAME_ACTIVATION(Pow5);
#undef ZKML_SAME_ACTIVATION

zkml::prim::Activation to_prim(Activation a) { return static_cast<zkml::prim::Activation>(static_cast<uint32_t>(a)); }

std::vector<zkml::prim::Activation> activations_of(const std::vector<LayerSpec>& layers) {
    std::vector<zkml::prim::Activation> acts;
    for (const auto& s : layers) {
        acts.push_back(to_prim(s.activation));
    }
    return acts;
}

std::vector<uint32_t> bias_flags_of(const std::vector<LayerSpec>& layers) {
    std::vector<uint32_t> v;
    for (const auto& l : layers) {
        v.push_back(l.bias ? 1u : 0u);
    }
    return std::any_of(v.begin(), v.end(), [](uint32_t b) { return b != 0; }) ? v : std::vector<uint32_t>{};
}

std::vector<int32_t> skips_of(const std::vector<LayerSpec>& layers) {
    std::vector<int32_t> v;
    for (const auto& l : layers) {
        v.push_back(l.skip_from);
    }
    return std::any_of(v.begin(), v.end(), [](int32_t s) { return s != no_skip; }) ? v : std::vector<int32_t>{};
}

std::vector<float> slopes_of(const std::vector<LayerSpec>& layers) {
    std::vector<float> slopes;
    for (const auto& s : layers) {
        slopes.push_back(s.leaky_slope);
    }
    return slopes;
}

tt::tt_metal::TensorSpec matrix_spec(uint32_t rows, uint32_t cols, DataType t) {
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({rows, cols}),
        tt::tt_metal::TensorLayout(to_tt(t), tt::tt_metal::PageConfig(ttnn::Layout::TILE), ttnn::MemoryConfig{}));
}

// The tt-metal runtime writes a directory `generated/` (fabric mapping, inspector and watcher logs) into its logs directory, which is the
// working directory of the process unless TT_METAL_LOGS_PATH says otherwise: a program that uses this library would leave one wherever it is
// started. Unless the user has chosen a place, it goes next to tt-metal's kernel cache: $XDG_CACHE_HOME/tt-zkml or ~/.cache/tt-zkml (the
// system's temporary directory without a home). Called before the device is opened, which is when tt-metal reads its options.
void default_logs_dir() {
    const char* set = std::getenv("TT_METAL_LOGS_PATH");
    if (set != nullptr && *set != '\0') {
        return;
    }
    std::error_code ec;
    std::filesystem::path dir;
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    const char* home = std::getenv("HOME");
    if (xdg != nullptr && *xdg != '\0') {
        dir = std::filesystem::path(xdg) / "tt-zkml";
    } else if (home != nullptr && *home != '\0') {
        dir = std::filesystem::path(home) / ".cache" / "tt-zkml";
    } else {
        dir = std::filesystem::temp_directory_path(ec) / "tt-zkml";
    }
    std::filesystem::create_directories(dir, ec);
    if (!ec) {
        setenv("TT_METAL_LOGS_PATH", dir.c_str(), 0);  // (if it cannot be made, tt-metal's default stays)
    }
}

}  // namespace

Device::Device(uint32_t id) {
    default_logs_dir();
    // Where tt-metal finds its runtime files (kernels' headers, firmware): the environment variable if set, else the tt-metal this library was built against.
    const char* root = std::getenv("TT_METAL_RUNTIME_ROOT");
    if (root == nullptr || *root == '\0') {
        tt::tt_metal::SetRootDir(ZKML_TT_METAL_HOME);
    }
    mesh_ = ttnn::open_mesh_device(static_cast<int>(id), DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE);
}

Device::~Device() {
    if (mesh_) {
        mesh_->close();
        mesh_.reset();
    }
}

Device::Device(std::shared_ptr<tt::tt_metal::distributed::MeshDevice> mesh) : mesh_(std::move(mesh)) {}

Devices::Devices(std::vector<uint32_t> ids) : ids_(std::move(ids)) {
    default_logs_dir();
    const char* root = std::getenv("TT_METAL_RUNTIME_ROOT");
    if (root == nullptr || *root == '\0') {
        tt::tt_metal::SetRootDir(ZKML_TT_METAL_HOME);
    }
    if (ids_.empty()) {
        for (uint32_t i = 0; i < Device::count(); i++) {
            ids_.push_back(i);
        }
    }
    if (ids_.empty()) {
        throw std::runtime_error("no Tenstorrent device found");
    }
    std::vector<int> wanted(ids_.begin(), ids_.end());
    // one unit mesh per device: each has its own command queue, so a program started on one does not wait for another
    auto meshes = tt::tt_metal::distributed::MeshDevice::create_unit_meshes(wanted, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE);
    for (const uint32_t id : ids_) {
        auto it = meshes.find(static_cast<int>(id));
        if (it == meshes.end()) {
            throw std::runtime_error("device " + std::to_string(id) + " could not be opened");
        }
        it->second->enable_program_cache();
        devices_.push_back(std::unique_ptr<Device>(new Device(it->second)));
    }
}

Devices::~Devices() = default;

uint32_t Device::count() { return static_cast<uint32_t>(tt::umd::PCIDevice::enumerate_devices().size()); }

Model::Model(Device& device, std::vector<LayerSpec> layers, DataType dtype, uint32_t activation_bits) :
    mesh_(device.mesh()), layers_(std::move(layers)), dtype_(dtype), activation_bits_(activation_bits) {
    if (layers_.empty()) {
        throw std::invalid_argument("a model needs at least one layer");
    }
    if (activation_bits != 7 && activation_bits != 10) {
        throw std::invalid_argument("the activations have 7 or 10 bits of magnitude");
    }
    if (activation_bits == 10) {
        for (size_t l = 0; l < layers_.size(); l++) {
            if (layers_[l].in_features > 2048) {
                throw std::invalid_argument("layer " + std::to_string(l) + ": with 10-bit activations a layer has at most 2048 input features");
            }
        }
    }
    static_assert(no_skip == zkml::prim::no_skip);
    for (size_t l = 0; l < layers_.size(); l++) {
        const int32_t s = layers_[l].skip_from;
        if (s == no_skip) {
            continue;
        }
        if (s < -1 || s >= static_cast<int32_t>(l)) {
            throw std::invalid_argument("layer " + std::to_string(l) + ": skip_from must be an earlier layer (or -1, the input of the network)");
        }
        const uint32_t width = s < 0 ? layers_.front().in_features : layers_[s].out_features;
        if (width != layers_[l].out_features) {
            throw std::invalid_argument(
                "layer " + std::to_string(l) + ": the skip connection adds " + std::to_string(width) + " features to " + std::to_string(layers_[l].out_features));
        }
        if (s >= 0 && s + 1 != static_cast<int32_t>(l) && layers_[s].activation != Activation::None && layers_[s].activation != Activation::ReLU) {
            throw std::invalid_argument(
                "layer " + std::to_string(l) + ": the output of layer " + std::to_string(s) + " is added by a later layer, so it may have ReLU or no activation only");
        }
    }
    // The outputs that later layers add are kept on the device until their last reader, and it has room for two at a time (a layer that
    // adds its own input needs no copy). The slots are given in the order of the sources, as the operation gives them
    // (`NetworkPlan::make`), which would stop a model that needs a third with an internal error.
    {
        const int32_t count = static_cast<int32_t>(layers_.size());
        std::vector<int32_t> last_use(layers_.size() + 1, -1);  // index s + 1: the last layer that adds the output of layer s (-1: the input)
        for (int32_t l = 0; l < count; l++) {
            const int32_t s = layers_[l].skip_from;
            if (s != no_skip && s != l - 1) {
                last_use[s + 1] = l;
            }
        }
        int32_t busy_until[2] = {-1, -1}, held[2] = {-2, -2};
        for (int32_t s = -1; s < count; s++) {
            if (last_use[s + 1] < 0) {
                continue;
            }
            const int slot = busy_until[0] <= s ? 0 : (busy_until[1] <= s ? 1 : 2);
            if (slot == 2) {
                const auto name = [](int32_t src) { return src < 0 ? std::string("the input of the network") : "the output of layer " + std::to_string(src); };
                throw std::invalid_argument(
                    "the skip connections need more than two saved outputs at a time: " + name(s) + " (added by layer " + std::to_string(last_use[s + 1]) +
                    ") would be the third, while " + name(held[0]) + " and " + name(held[1]) + " are still to be added (until layers " +
                    std::to_string(busy_until[0]) + " and " + std::to_string(busy_until[1]) + ")");
            }
            busy_until[slot] = last_use[s + 1];
            held[slot] = s;
        }
    }
    for (size_t l = 0; l < layers_.size(); l++) {
        const auto& s = layers_[l];
        if (s.in_features == 0 || s.out_features == 0 || s.in_features % 32 != 0 || s.out_features % 32 != 0) {
            throw std::invalid_argument("layer " + std::to_string(l) + ": the features must be non-zero multiples of 32");
        }
        if (l > 0 && layers_[l - 1].out_features != s.in_features) {
            throw std::invalid_argument("layer " + std::to_string(l) + ": in_features does not match out_features of the previous layer");
        }
        if (static_cast<uint32_t>(s.activation) > static_cast<uint32_t>(Activation::Pow5)) {
            throw std::invalid_argument("layer " + std::to_string(l) + ": unknown activation");
        }
        if (s.activation == Activation::Softmax && s.out_features > zkml::activation::softmax_max_features) {
            throw std::invalid_argument("layer " + std::to_string(l) + ": a softmax layer has at most 1024 output features");
        }
        if (s.activation == Activation::LeakyReLU && !zkml::activation::valid_slope(s.leaky_slope)) {
            throw std::invalid_argument("layer " + std::to_string(l) + ": the slope of a leaky ReLU must be in [0, 1]");
        }
    }
    // the lookup tables of the table activations go to the device once
    if (auto bank = zkml::prim::make_activation_bank(mesh_.get(), activations_of(layers_), slopes_of(layers_), activation_bits_)) {
        lut_.push_back(std::move(bank->tensor));
    }
}

Model::~Model() = default;
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;

void Model::load_parameters(const std::vector<std::vector<float>>& weights, const std::vector<std::vector<float>>& biases) {
    if (weights.size() != layers_.size()) {
        throw std::invalid_argument("load_parameters: " + std::to_string(weights.size()) + " weight tensors for " + std::to_string(layers_.size()) + " layers");
    }
    if (!biases.empty() && biases.size() != layers_.size()) {
        throw std::invalid_argument("load_parameters: " + std::to_string(biases.size()) + " biases for " + std::to_string(layers_.size()) + " layers");
    }
    std::vector<ttnn::Tensor> loaded;
    std::vector<std::vector<uint32_t>> bits(layers_.size());
    std::vector<int32_t> zero_in(layers_.size(), static_cast<int32_t>(activation_bits_));
    // a float as the device has it: rounded to bf16 (to nearest, ties to even) in a bf16 model
    const auto device_bits = [this](float f) {
        uint32_t v;
        std::memcpy(&v, &f, sizeof v);
        if (dtype_ == DataType::BFloat16) {
            v += 0x7FFF + ((v >> 16) & 1);
            v &= 0xFFFF0000u;
        }
        return v;
    };
    for (size_t l = 0; l < weights.size(); l++) {
        const auto& s = layers_[l];
        if (weights[l].size() != static_cast<size_t>(s.in_features) * s.out_features) {
            throw std::invalid_argument("load_parameters: layer " + std::to_string(l) + " expects " + std::to_string(static_cast<size_t>(s.in_features) * s.out_features) + " values");
        }
        const size_t given = biases.empty() ? 0 : biases[l].size();
        if (given != (s.bias ? s.out_features : 0u)) {
            throw std::invalid_argument(
                "load_parameters: layer " + std::to_string(l) + (s.bias ? " has a bias of " + std::to_string(s.out_features) + " values" : " has no bias") + ", got " +
                std::to_string(given));
        }
        if (!s.bias) {
            loaded.push_back(ttnn::Tensor::from_vector(weights[l], matrix_spec(s.in_features, s.out_features, dtype_), mesh_.get()));
            continue;
        }
        // The operation takes the bias as one more tile row of the weight tensor: [in + 32, out], the bias in the first row after the
        // weights, and in the second one the exponent of an all-zero input (below). The other 30 rows are not read.
        std::vector<float> with = weights[l];
        with.insert(with.end(), biases[l].begin(), biases[l].end());
        with.resize(static_cast<size_t>(s.in_features + 32) * s.out_features, 0.0f);
        uint32_t max_bias = 0;
        for (const float b : biases[l]) {
            if (!std::isfinite(b)) {
                throw std::invalid_argument("load_parameters: layer " + std::to_string(l) + " has a bias that is not finite");
            }
            bits[l].push_back(device_bits(b));
            max_bias = std::max(max_bias, bits[l].back() & 0x7FFFFFFFu);
        }
        // The exponent an all-zero input of this layer counts as (`zero_input_exponent`: the bits of the activations, or the largest
        // below them at which the bias fits), from the bias and the exponent of the weights, as the device will see them. Written as
        // 2^z into the second row after the weights, where the pack RISC-V of every core reads it.
        uint32_t max_weight = 0;
        for (const float w : weights[l]) {
            max_weight = std::max(max_weight, device_bits(w) & 0x7FFFFFFFu);
        }
        float absmax;
        std::memcpy(&absmax, &max_weight, sizeof absmax);
        int32_t kw = zkml::network::zero_tensor_exponent;  // all-zero weights: the mark
        if (absmax != 0.0f) {
            while (std::ldexp(static_cast<double>(absmax), kw) > 127.0) {
                kw--;
            }
        }
        zero_in[l] = zkml::network::zero_input_exponent(true, max_bias, zkml::network::chain_exponent(kw), activation_bits_);
        const float mark = std::ldexp(1.0f, zero_in[l]);
        std::fill_n(with.begin() + static_cast<size_t>(s.in_features + 1) * s.out_features, s.out_features, mark);
        loaded.push_back(ttnn::Tensor::from_vector(with, matrix_spec(s.in_features + 32, s.out_features, dtype_), mesh_.get()));
    }
    weights_ = std::move(loaded);
    bias_bits_ = std::move(bits);
    zero_in_ = std::move(zero_in);
}

namespace {
// what `start` leaves for `finish`: the device tensors of the run
struct RunState {
    zkml::prim::NetworkResult result;
    uint32_t batch = 0;
};
}  // namespace

Trace Model::forward(const std::vector<float>& x, uint32_t batch) const { return finish(start(x, batch)); }

Trace Model::forward_accumulators(const std::vector<float>& x, uint32_t batch) const { return finish(start(x, batch), /*with_output=*/false); }

Model::Run Model::start(const std::vector<float>& x, uint32_t batch) const {
    if (weights_.empty()) {
        throw std::logic_error("forward: call load_parameters first");
    }
    if (batch == 0 || batch % 32 != 0) {
        throw std::invalid_argument("forward: batch must be a non-zero multiple of 32");
    }
    const uint32_t in = layers_.front().in_features;
    if (x.size() != static_cast<size_t>(batch) * in) {
        throw std::invalid_argument("forward: x must have batch * in_features = " + std::to_string(static_cast<size_t>(batch) * in) + " values");
    }
    ttnn::Tensor tx = ttnn::Tensor::from_vector(x, matrix_spec(batch, in, dtype_), mesh_.get());
    auto state = std::make_shared<RunState>();
    state->batch = batch;
    state->result = zkml::prim::execute_network(
        tx,
        weights_,
        activations_of(layers_),
        std::nullopt,
        slopes_of(layers_),
        lut_.empty() ? std::nullopt
                     : std::optional<zkml::prim::ActivationBank>(zkml::prim::ActivationBank{
                           lut_.front(),
                           activations_of(layers_),
                           zkml::prim::ActivationBank::bits_of(activations_of(layers_), slopes_of(layers_)),
                           activation_bits_}),
        std::nullopt,
        activation_bits_,
        bias_flags_of(layers_),
        skips_of(layers_));
    Run run;
    run.state_ = std::move(state);
    return run;
}

Trace Model::finish(Run run, bool with_output) const {
    if (!run.state_) {
        throw std::logic_error("finish: the run was not started (or was finished before)");
    }
    const auto state = std::static_pointer_cast<RunState>(run.state_);
    Trace t;
    t.batch = state->batch;
    t.in_features = layers_.front().in_features;
    t.widths = state->result.widths;
    const size_t L = t.widths.size();
    t.activation_bits = activation_bits_;
    TraceDest dest;
    if (activation_bits_ == 10) {
        t.output16.resize(static_cast<size_t>(t.batch) * t.widths.back());
        dest.output16 = t.output16.data();
    } else if (with_output) {
        t.output.resize(static_cast<size_t>(t.batch) * t.widths.back());
        dest.output = t.output.data();
    }
    t.scaler_w.resize(L);
    t.scaler_out.resize(L);
    dest.scaler_w = t.scaler_w.data();
    dest.scaler_out = t.scaler_out.data();
    for (size_t l = 0; l < L; l++) {
        t.acc.emplace_back(static_cast<size_t>(t.batch) * t.widths[l]);
        dest.acc.push_back(t.acc.back().data());
    }
    finish_into(std::move(run), dest);
    t.scaler_x = dest.scaler_x;
    t.output_exponent = dest.output_exponent;
    return t;
}

void Model::finish_into(Run run, TraceDest& dest) const {
    if (!run.state_) {
        throw std::logic_error("finish: the run was not started (or was finished before)");
    }
    const auto state = std::static_pointer_cast<RunState>(run.state_);
    const auto& r = state->result;
    // (no room for the output of a model with 7-bit activations: it is not read from the device, `forward_accumulators`)
    if (activation_bits_ == 10 || dest.output != nullptr) {
        const ttnn::Tensor host = r.out.cpu(/*blocking=*/true).to_layout(ttnn::Layout::ROW_MAJOR);
        if (activation_bits_ == 10) {
            // the device's 16-bit tiles hold the FPU's integer type (bit 15 the sign, bits 0..9 the magnitude, an exponent field between):
            // the trace has the sign and the magnitude only
            if (dest.output16 == nullptr) {
                throw std::logic_error("finish: a model with 10-bit activations needs room for the 16-bit output");
            }
            const auto halves = tt::tt_metal::host_buffer::get_as<uint16_t>(host);
            std::transform(halves.begin(), halves.end(), dest.output16, [](uint16_t h) { return static_cast<uint16_t>(h & 0x83ffu); });
        } else {
            const auto bytes = tt::tt_metal::host_buffer::get_as<uint8_t>(host);
            std::copy(bytes.begin(), bytes.end(), dest.output);
        }
    }
    // one read of the scalers and one of the accumulators, whatever the number of layers
    const auto scalers = r.scaler_values();
    r.acc_raw_into(dest.acc);
    dest.scaler_x = scalers.at(0);
    // (the chain of exponents: the scaler 2^127 of an all-zero tensor counts as 0, as on the device)
    const auto chain = [](float scaler) { return static_cast<int64_t>(zkml::network::chain_exponent(std::ilogb(scaler))); };
    // (an all-zero tensor of activations has the exponent the layer that reads it gives it: `zero_input_exponent`, `zero_in_`)
    int64_t e = std::ilogb(dest.scaler_x);
    bool zero = e >= zkml::network::zero_tensor_exponent;
    std::vector<int64_t> out_e = {e};  // the exponents of the outputs (index 0: the input of the network), for the skip connections
    // Which of them the run marks as all zero (the scaler 2^127): such a source is added with any shift (`source_is_zero` of spec.rs)
    const auto marked = [](float scaler) { return std::ilogb(scaler) >= zkml::network::zero_tensor_exponent; };
    std::vector<bool> zero_out = {marked(dest.scaler_x)};
    for (uint32_t l = 0; l < r.layers(); l++) {
        dest.scaler_w[l] = scalers.at(1 + l);
        dest.scaler_out[l] = scalers.at(1 + r.layers() + l);
        // A bias and a skip connection are added at the exponent of the accumulator, which this run has now: the device computes with
        // any numbers, but only inside these ranges is the result the defined one (and can be proven).
        if (zero) {
            e = zero_in_.at(l);
        }
        const int64_t e_acc = e + chain(dest.scaler_w[l]);
        if (layers_[l].bias) {
            for (const uint32_t b : bias_bits_.at(l)) {
                const int64_t q = zkml::network::quantize_float_bits(b, static_cast<int32_t>(std::clamp<int64_t>(e_acc, -1000, 1000)));
                if (std::llabs(q) >= (int64_t{1} << zkml::network::bias_magnitude_bits)) {
                    throw std::runtime_error(
                        "forward: the bias of layer " + std::to_string(l) + " is too large for this input: at the scale of the layer's accumulator (2^-" +
                        std::to_string(e_acc) + ") it must stay below 2^23");
                }
            }
        }
        if (layers_[l].skip_from != no_skip) {
            const int64_t d = e_acc - out_e.at(layers_[l].skip_from + 1);
            // (a negative difference is supported: the added values are then finer than the accumulator and are rounded to it)
            if (!zero_out.at(layers_[l].skip_from + 1) && d > zkml::network::max_skip_shift_of(activation_bits_)) {
                throw std::runtime_error(
                    "forward: the skip connection of layer " + std::to_string(l) + " is not supported for this input: the added values have the exponent " +
                    std::to_string(out_e.at(layers_[l].skip_from + 1)) + ", the accumulator " + std::to_string(e_acc) + " (the difference must be at most " +
                    std::to_string(zkml::network::max_skip_shift_of(activation_bits_)) + ")");
            }
        }
        // The requantization: its right shift has a largest value in the proofs. (Without this check the run came back without a word and
        // only the prover refused it: audit round 11, R11-D1.)
        if (const int64_t ko = std::ilogb(dest.scaler_out[l]); ko < -zkml::network::max_requant_shift(activation_bits_)) {
            throw std::runtime_error(
                "forward: the accumulators of layer " + std::to_string(l) + " are too large for this input: they need a requantization shift of " +
                std::to_string(-ko) + " bits, the largest supported is " + std::to_string(zkml::network::max_requant_shift(activation_bits_)) +
                " (a bias or a skip connection far above the layer's own values)");
        }
        // (all zero by the mark: zero accumulators, and an activation that maps 0 to 0, which the sigmoid and the softmax do not)
        zero = marked(dest.scaler_out[l]) && zkml::network::activation_keeps_zero(static_cast<uint32_t>(layers_[l].activation));
        zero_out.push_back(zero);
        // the exponent of the requantized values, then what the activation makes of it (the bits of the activations after a sigmoid,
        // a tanh or a softmax; half of it after a square root; ...)
        e = zkml::network::layer_exponent(e + chain(dest.scaler_w[l]), std::ilogb(dest.scaler_out[l]), activation_bits_);
        e = zkml::network::activation_output_exponent(static_cast<uint32_t>(layers_[l].activation), static_cast<int32_t>(std::clamp<int64_t>(e, -100000, 100000)), activation_bits_ == 10);
        out_e.push_back(e);
    }
    dest.output_exponent = static_cast<int32_t>(std::clamp<int64_t>(e, INT32_MIN, INT32_MAX));
}

ModelGroup::ModelGroup(Devices& devices, std::vector<LayerSpec> layers, DataType dtype) {
    if (devices.size() == 0) {
        throw std::invalid_argument("a model group needs at least one device");
    }
    for (size_t i = 0; i < devices.size(); i++) {
        models_.emplace_back(devices[i], layers, dtype);
    }
}

void ModelGroup::load_parameters(const std::vector<std::vector<float>>& weights, const std::vector<std::vector<float>>& biases) {
    for (auto& m : models_) {
        m.load_parameters(weights, biases);
    }
}

std::vector<Trace> ModelGroup::forward(const std::vector<std::vector<float>>& inputs, uint32_t batch) const {
    std::vector<Trace> traces;
    traces.reserve(inputs.size());
    for (size_t first = 0; first < inputs.size(); first += models_.size()) {
        const size_t n = std::min(models_.size(), inputs.size() - first);
        // start one run on every device, then collect them: the devices compute at the same time
        std::vector<Model::Run> runs;
        for (size_t i = 0; i < n; i++) {
            runs.push_back(models_[i].start(inputs[first + i], batch));
        }
        // (Reading the traces from one thread per device was measured and is not faster: see benchmarks/multi_card/README.md.)
        for (size_t i = 0; i < n; i++) {
            traces.push_back(models_[i].finish(std::move(runs[i])));
        }
    }
    return traces;
}

}  // namespace zkml
