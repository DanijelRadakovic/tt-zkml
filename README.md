# tt-zkml

Zero-knowledge proofs of quantized neural-network inference executed on Tenstorrent hardware: the network runs on a Tenstorrent device, the
execution trace is exported, and a stwo proof of it is generated in Rust.

Modules (each one is self-contained, with its own build and README, and can move to its own repository):

- [`tt-zkml-core/`](tt-zkml-core/README.md): C++. Everything that touches the Tenstorrent device: kernels, device operations, the quantized network
  execution, benchmarks and docs. Its public C++ API (`src/api`) runs a model and returns the execution trace.
- [`abi/`](abi/README.md): the C ABI of the core (`libtt_zkml_abi.so`) and its Python bindings. The one interface other languages use to reach the device code.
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

Activations of a layer: `"none"`, `"relu"`, `"sigmoid"`, `"tanh"`, `"swish"`, `"gelu"`, `{"leaky_relu": 0.01}` and `"softmax"`. The ReLU is exact on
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

### Rust library

The same flow as a program, `tt-zkml/lib/tt-zkml/examples/quickstart.rs` (`cargo run --release --example quickstart`):

```rust
use tt_zkml::modelfile::ModelFile;
use tt_zkml::proof::{ModelCommitment, VerifyingKey};
use tt_zkml::witness::PublicInputs;
use tt_zkml::{device, proof, Activation, Device, Dtype, Layer, Model};

// A model: float weights `[in, out]` row-major per layer, and a float input `[batch, in]`.
let layers = vec![Layer::new(64, 128, Activation::Relu), Layer::new(128, 32, Activation::None)];   // or Sigmoid, Tanh, Swish, Gelu, LeakyRelu(0.01), Softmax
let model_file = ModelFile { dtype: Dtype::Bf16, layers, weights };   // weights: Vec<Vec<f32>>, input: Vec<f32> (batch 32)

// 1. Run it on the device: the trace holds the output, and the int32 accumulators and the scalers of every layer.
device::check_abi()?;
let device = Device::open(0)?;
let mut model = Model::new(&device, &model_file.layers, model_file.dtype)?;
model.load_parameters(&model_file.weights)?;
let trace = model.forward(&input, 32)?;
let output: Vec<i32> = trace.output_values();   // the network output: [32, 32] int8 values (quantized; trace.output holds the raw device bytes)
let floats: Vec<f32> = trace.dequantized_output();   // the same output as floats, ~ what the unquantized network computes (divided by all the scalers)

// 2. Prove it: the CPU rebuilds the quantized tensors from the floats and the trace, converts them to M31 and proves the constraints.
let proof = proof::prove(&model_file, &input, &trace)?;

// 3. Verify it: no device and no weights. The verifier holds the model's commitment (computed once by whoever holds the weights: the architecture
//    and a 32-byte root) and the float input; the output is part of the proof (proof.output == output, proof.dequantized_output() == floats).
let commitment = ModelCommitment::new(&model_file)?;
proof::verify(&proof, &PublicInputs { model: commitment.clone(), input: input.clone() })?;

// Many proofs of one model and batch size: prepare a key once, then a verification costs nothing proportional to the model.
let key = VerifyingKey::new(&commitment, 32)?;
proof::verify_with_key(&proof, &key, &input)?;

// The proof is compact binary data (proof.to_bytes() / Proof::from_bytes) and so is easy to store or send.
```

The proof is not zero knowledge: the verifier is never given the weights, but every proof opens a few values of the committed columns, so enough
proofs of one model reveal it (see `tt-zkml/README.md`).

The device context is thread-affine: open the device, create and run models and drop them on one thread (the `main` thread in the CLI and the tests).
The Python bindings of the C ABI (`abi/python`) cover the device part (steps 1) only; the proof is Rust.

<!-- TODO: use the tt-metal library from the Rust code for proving (generate the proof on the device, not only on the CPU). -->
