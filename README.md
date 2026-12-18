# tt-zkml

Zero-knowledge proofs of quantized neural-network inference executed on Tenstorrent hardware: the network runs on a Tenstorrent device, the
execution trace is exported, and a stwo proof of it is generated in Rust.

Modules (each one is self-contained, with its own build and README, and can move to its own repository):

- [`tt-core/`](tt-core/README.md): C++. Everything that touches the Tenstorrent device: kernels, device operations, the quantized network
  execution, benchmarks and docs. Its public C++ API (`src/api`) runs a model and returns the execution trace.
- [`tt-abi/`](tt-abi/README.md): the C ABI of the core (`libtt_zkml_abi.so`). It exists for the Rust crates: the one interface through which they reach the device code.
- [`tt-zkml/`](tt-zkml/README.md): Rust workspace. `lib/tt-zkml-sys` (raw bindings to the C ABI), `lib/tt-zkml` (safe API, model files,
  AIR constraints, stwo prover) and `bin/tt-zkml` (the `tt-zkml` CLI: load a model, run the forward pass, generate the output and the proof).

## Example

Needs a built tt-metal and a Tenstorrent device. Build the C ABI first (the Rust side links it), then use either the CLI or the Rust library.

```bash
export TT_METAL_HOME=/path/to/tt-metal TT_METAL_RUNTIME_ROOT=$TT_METAL_HOME
(cd abi && cmake --preset default && cmake --build .build/default --target tt_zkml_abi)
cd tt-zkml                       # the Rust workspace (nightly toolchain, pinned by rust-toolchain.toml)
```

### CLI

```bash
# 1. a random example model (model.json + weights) and an input; layers 64 -> 128 (ReLU) -> 32, batch 32, bf16 on the device
cargo run --release --bin tt-zkml -- example --out /tmp/demo --dims 64,128,32 --batch 32 --dtype bf16

# 2. run it on the device and print the execution trace (optionally write it with --trace-dir)
cargo run --release --bin tt-zkml -- run --model /tmp/demo --input /tmp/demo/input.f32

# 3. commit to the model: done once, by whoever holds the weights. The commitment (the architecture and a 32-byte root) is all a verifier needs
cargo run --release --bin tt-zkml -- commit --model /tmp/demo --out /tmp/demo/model.commitment
#   model commitment (id 5d4a91cc...1f9a3a97; 2 layers, bf16) written to /tmp/demo/model.commitment

# 4. run it, generate the proof of the execution and verify it
cargo run --release --bin tt-zkml -- prove --model /tmp/demo --input /tmp/demo/input.f32 --proof /tmp/demo/proof.bin
#   output [32 x 32], first row: [8, -25, 18, -18, -6, 14, 1, 7, ...]
#   proof generated in 0.15 s (617 KiB)
#   proof verified in 0.01 s

# 5. verify it later, elsewhere, without a device and without the weights: the proof, the model's commitment and the input
cargo run --release --bin tt-zkml -- verify --proof /tmp/demo/proof.bin --commitment /tmp/demo/model.commitment --input /tmp/demo/input.f32
#   proof valid (2 layers, output 1024 values), verified in 0.01 s      (exit code 1 and a message if it is not valid)
```

A model is a directory with `model.json` (`{"dtype": "bf16", "layers": [{"in": 64, "out": 128, "activation": "relu", "weights": "w0.f32"}, ...]}`) and the weights
as little-endian f32 (`[in, out]` row-major); the input is a little-endian f32 file (`[batch, in]` row-major). All sizes are multiples of 32.

Activations of a layer: `"none"`, `"relu"`, `"relu6"`, `"sigmoid"`, `"tanh"`, `"swish"`, `"gelu"`, `{"leaky_relu": 0.01}`, `"softmax"`, and the
element-wise functions `"sqrt"`, `"rsqrt"`, `"exp"` and `{"pow": 2}` (an integer power, 2 to 5). The device applies every one of them itself, in the
program of a fully connected model (7 or 10 bits) and in the one program of a model with convolutions (7 bits; a softmax there on the last layer only). The ReLU is exact on
the integer accumulator. The next five are lookup tables on the requantized int8 output of the layer, the same tables on the device (a pass over
the output bytes in the kernel) and in the circuit (a lookup argument), so they are proven like everything else. The softmax works on each row of
the batch (at most 1024 classes): a table of exp, an integer sum and a division, again the same integers on the device and in the circuit; its
output is a probability in units of 1/128 (so anything below 1/256 is 0: a flat row over more than 256 classes is all zeros).

```bash
# an example with other activations (one per layer), proven and verified the same way
cargo run --release --bin tt-zkml -- example --out /tmp/demo2 --dims 64,128,64,32 --activation gelu,leaky_relu,softmax --leaky-slope 0.2
# a bias on every layer, skip connections (layer:source, -1 is the input) and 10-bit activations
cargo run --release --bin tt-zkml -- example --out /tmp/demo3 --dims 64,64,64,64 --bias --skip 1:-1,2:0 --activation-bits 10
```

### Notes

- **Bias and skip connections.** A layer can have a bias and can add the output of an earlier layer (or the quantized input of the
  network) to its accumulator before its own activation: `acc = b_q + a_s * 2^d + x @ w`. Every tensor has its own power-of-two
  scale, so the added activations `a_s` are first brought to the scale of the accumulator: `d` is the exponent of the accumulator
  minus the exponent of `a_s`.
  - A source finer than the accumulator (`d < 0`) is rounded to it, round half to even. Any negative `d` is supported.
  - A source coarser than the accumulator (`d > 0`) is shifted left by `d` bits:

    | Activations | `d` that always works | `d` that can be refused | Refused always |
    |---|---|---|---|
    | 7 bits | up to 20 | - | above 20 |
    | 10 bits | up to 19 | - | above 19 |

    "Always" is for every input and every layer the operation runs (up to 8192 inputs per layer with 7 bits, which is the limit of a layer with a skip connection, 2048 with 10, with a
    bias). The accumulator of such a layer is brought back to the width of an activation by a right shift, which the proof supports
    up to 22 bits with 7-bit activations and up to 20 with 10 bits: that is what the largest accumulator needs. With 10 bits
    `d = 20` is refused for every input (since 2026-12-18): its accumulators can pass what the proof's field of 31 bits tells apart
    from negative numbers. Until then such a run was accepted while its accumulators stayed small, and that left room for a false
    proof (audit, section 32). A refused run names the layer in its message.
  - How likely the largest shifts are: `d` near 19 means that the source of the skip connection is about a million times coarser
    than the layer it is added to (2^19 to 2^20). That is unusual for a residual network, whose skip connection joins tensors of
    similar size: there `d` is a few bits.
  - A bias is quantized at the scale of the accumulator, `b_q = RNE(b * 2^e)`, and is supported while `|b_q| < 2^23`: a larger one
    is refused by the device's host and has no proof. Every bias in that range runs and is proven, also on a layer whose inputs
    and weights are all at their largest.
  - A layer whose output is added by a layer other than the next one may have ReLU or no activation only, and at most two such
    saved outputs are alive at a time.

- **The output of a proof is the floats.** `proof.output` is the output of the network as `f32` values, and the proof shows that
  each one is exactly the integer of the last layer times the power of two of all the scalers. A value that is not that float, even
  by one unit in the last place, does not verify.
  - The output must be a tensor of ordinary floats: the exponent of the output has to be in -121 ..= 126 with 7-bit activations
    (-118 ..= 126 with 10 bits), which is every network whose outputs are between about 1e-36 and 1e38 in size. A network whose
    values grow or shrink beyond that (a few hundred layers of unnormalized random weights do) runs on the device, but has no
    proof: the prover refuses it with a message.
  - A zero is `+0.0`. The integers are still available (`proof.quantized_output()`), derived from the floats.

- **Convolutions.** A layer can be a convolution (stride 1, no padding), a 2 x 2 average pooling, or a fully connected layer on
  a feature map: enough for the LeNet family (`Layer::conv2d`, `Layer::avg_pool2d`, `Layer::flat`; the weights of an average pooling, 1/4 each, are filled in: its tensor in a model is left empty and a model directory has no file for it). A 2 x 2 max pooling is a layer
  too (`Layer::max_pool2d`), and a convolution can have zero padding (`.with_padding(1)`): the layers of LeNet and of VGG.
  Such a model runs on the device like any other (`Model::new`, `Model::forward`), and its trace, that of the whole model, is
  proven and verified like any other. A model of convolutions (also depthwise ones: an average pooling), max poolings and
  fully connected layers is ONE program of the device, whatever its size: a row of up to 16 cores, each with a slice of the
  output channels. The output of every layer is kept in DRAM, and a layer is run in pieces that fit the L1 of a core (bands of
  its rows, chunks of its columns), so neither the size of a tensor nor the number of images matters. A layer builds the windows
  of its convolution from the output of the layer it reads (the matrix unit multiplies tiles of it by 0/1 selection tiles the
  host has prepared): the layer in front, or an earlier one, which makes a branch (`Layer::with_input`: the projection shortcut
  of a residual block); and it can add the output of an earlier layer (`Layer::with_skip`). VGG11 to VGG19 on a CIFAR-10 image
  take 1.8 to 3.2 ms that way, ResNet-18 3.8 ms (`tt-zkml/lib/tt-zkml/examples/vgg_device.rs`, `resnet_device.rs`). A fully
  connected model whose tensors do not fit the cores of the ordinary program runs as this program too (`Model::forward` goes
  there by itself; `examples/modulus_large.rs`). The cores apply every activation themselves (a softmax on the last layer
  only), in f32 and bf16, and a max pooling can follow any layer. What the program does not take is an error (10-bit
  activations with a convolution; a pooling as the first or last layer; sizes beyond the arguments of its kernels): there is
  no execution layer by layer any more. `NetworkWitness::simulate_model` executes any model on the CPU, with the same integers.

- **A batch that is all zero.** Every tensor gets its scale from its largest value, and a tensor of zeros has none. So that the
  layers after it still have a scale (a bias is quantized at it), an all-zero input is treated like an ordinary input of the range
  [-1, 1): it counts as the scale 2^7 with 7-bit activations and 2^10 with 10 bits. The same holds for a layer whose results are all
  zero. All-zero weights add nothing to the scale.
  - If the bias of the layer that reads such a tensor would be too large at that scale (`|b_q| < 2^23`), the tensor counts as the
    largest scale below it at which the bias fits. So a blank batch is not refused for a bias that runs with ordinary batches: a
    model fed inputs up to 255, or with biases in the thousands, proves a blank batch like any other, with the bias at the best
    precision the limit allows.
  - That scale depends on the model only (the bias and the scale of the weights of the layer). The commitment of a model carries
    it (`zero_exponents`, written only where it differs from the default), and a verifier takes it from there.
  - Only a batch that is zero as a whole is concerned: a blank image among others in a batch changes nothing.

### Rust library

The same flow as a program, `tt-zkml/lib/tt-zkml/examples/quickstart.rs` (`cargo run --release --example quickstart`):

```rust
use tt_zkml::modelfile::ModelFile;
use tt_zkml::proof::{ModelCommitment, VerifyingKey};
use tt_zkml::witness::PublicInputs;
use tt_zkml::{device, proof, Activation, Device, Dtype, Layer, Model};

// A model: float weights `[in, out]` row-major per layer, and a float input `[batch, in]`.
let layers = vec![Layer::new(64, 128, Activation::Relu), Layer::new(128, 32, Activation::None)];   // or Relu6, Sigmoid, Tanh, Swish, Gelu, LeakyRelu(0.01), Softmax
let model_file = ModelFile { dtype: Dtype::Bf16, layers, weights };   // weights: Vec<Vec<f32>>, input: Vec<f32> (batch 32)

// 1. Run it on the device: the trace holds the output, and the int32 accumulators and the scalers of every layer.
device::check_abi()?;
let device = Device::open(0)?;
let mut model = Model::new(&device, &model_file.layers, model_file.dtype)?;
model.load_parameters(&model_file.weights)?;
let trace = model.forward(&input, 32)?;
let floats: Vec<f32> = trace.dequantized_output();   // the network output as floats, [32, 32]: ~ what the unquantized network computes
let ints: Vec<i32> = trace.output_values();          // the integers behind them (floats = ints * 2^-trace.output_exponent, exactly)

// 2. Prove it: the CPU rebuilds the quantized tensors from the floats and the trace, converts them to M31 and proves the constraints.
let proof = proof::prove(&model_file, &input, &trace)?;

// 3. Verify it: no device and no weights. The verifier holds the model's commitment (computed once by whoever holds the weights: the architecture
//    and a 32-byte root) and the float input; the output is part of the proof, as floats (proof.output == floats). The step from the integers
//    of the last layer to these floats is proven too (a component of the proof): a verifier derives nothing and trusts no conversion.
let commitment = ModelCommitment::new(&model_file)?;
proof::verify(&proof, &PublicInputs { model: commitment.clone(), input: input.clone() })?;

// Many proofs of one model and batch size: prepare a key once, then a verification costs nothing proportional to the model.
let key = VerifyingKey::new(&commitment, 32)?;
proof::verify_with_key(&proof, &key, &input)?;

// The proof is compact binary data (proof.to_bytes() / Proof::from_bytes) and so is easy to store or send.
```


The device context is thread-affine: open the device, create and run models and drop them on one thread (the `main` thread in the CLI and the tests).

