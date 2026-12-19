# tt-zkml (Rust)

```
lib/tt-zkml-sys/   raw bindings to the C ABI (tt-abi/include/tt_zkml/tt_zkml.h); links libtt_zkml_abi.so
lib/tt-zkml/       library: device (safe Device / Model / Trace), modelfile (model directory format), air (constraints), witness, proof (prove / verify with stwo)
bin/tt-zkml/       the CLI (package tt-zkml-cli, binary tt-zkml)
bin/gen-act-tables/  writes lib/tt-zkml/src/air/act_tables.rs, act_tables_wide.rs and act_tables_exp.rs (the lookup tables of the activations); not in the workspace
```

The tables of the activations are generated and committed. To write them again: `cargo run --release` in `bin/gen-act-tables/` (rug
computes the entries with 1400 bits, the layout of the files is in minijinja templates; the first build compiles GMP and MPFR,
which takes a minute and needs `m4`). It writes the Rust files only: the device's headers come from `tt-core/bin/gen_activation_tables`,
and `tests/r11_tables.rs` compares the two results entry for entry.

Build the C++ side first (`cmake --preset default && cmake --build .build/default --target tt_zkml_abi` in `tt-abi/`), then `cargo test`.
The library directory is `<repo>/tt-abi/.build/default/lib`, or `TT_ZKML_ABI_LIB_DIR`; `TT_METAL_HOME` gives the RPATH of the tt-metal libraries.

```bash
tt-zkml example --out model/ --dims 64,128,32 --batch 64   # model.json, w0.f32 ..., input.f32 (random)
tt-zkml example --out model/ --dims 64,64,64,64 --bias --skip 1:-1,2:0 --activation-bits 10   # a bias, skip connections, 10-bit activations
tt-zkml run     --model model/ --input model/input.f32 [--trace-dir trace/]
tt-zkml prove   --model model/ --input model/input.f32 [--proof proof.bin]   # exit code 2 until the prover exists
```

`example` options for the model: `--activation` (one name, or one per layer), `--bias` (every layer, or `--bias 0,2` for the layers
named), `--skip layer:source,...` (the output of layer `source`, or -1 for the input of the network, is added to layer `layer` before
its activation; the source is an earlier layer with as many features as the layer has outputs), `--activation-bits 7|10`.

Model format: a directory with `model.json` (`{"dtype": "bf16", "layers": [{"in": 64, "out": 128, "activation": "relu", "weights": "w0.f32"}, ...]}`;
activations: `"none"`, `"relu"`, `"relu6"`, `"sigmoid"`, `"tanh"`, `"swish"`, `"gelu"`, `{"leaky_relu": 0.01}`, `"softmax"`, `"sqrt"`, `"rsqrt"`, `"exp"`, `{"pow": 2}`; `tt-zkml example --activation ...` writes them; a layer may also have `"bias": "b0.f32"` and `"skip_from": 0`, and the model
`"activation_bits": 10` next to `"dtype"`) and the
weights as little-endian f32, `[in, out]` row-major (a bias: `out` values). Input: little-endian f32, `[batch, in]` row-major. The trace directory has `output.u8` (`output.u16` with 10-bit activations: sign-magnitude 16-bit values),
`acc_<layer>.u32` (little-endian raw sign-magnitude int32 bits) and `trace.json` (scalers and file names).

## Several cards

`tt_zkml::CardPool` runs independent batches on every card of a machine at once (one worker process per card, started by the
library): each batch is a forward pass of its own, with the trace `Model::forward` gives, and is proven like any other.

```rust
let mut pool = CardPool::new(&model_file.layers, model_file.dtype, model_file.activation_bits, &[])?;   // every card
pool.load_parameters_with(&model_file.weights, &model_file.biases)?;
let traces = pool.forward(&inputs, 32)?;       // one batch per input, `pool.cards()` at a time; or `submit` / `wait` per card
```

The process must not have opened a `Device` itself (a card belongs to one process). Four cards give 2.6 to 3 times the forward
passes of one (`tt-core/benchmarks/multi_card`); proving a batch takes far longer than its pass and is not made faster by cards.

## Proof

```bash
tt-zkml commit --model model/ --out model.commitment                                # once, by whoever holds the weights
tt-zkml prove  --model model/ --input model/input.f32 [--proof proof.bin]           # device forward pass, then the proof (and its verification)
tt-zkml verify --proof proof.bin --commitment model.commitment --input input.f32    # no device, no weights
```

**What the verifier holds.** Not the model: a `ModelCommitment` (the architecture: layer sizes, activations, dtype; and a 32-byte Merkle root of the
weights' floats), the float input, and the proof with its public statement (the output and the scaler exponents). The commitment is computed once from
the weights and depends on nothing else (not on the batch size or the input). The whole commitment (architecture, dtype and root) is what identifies the
model: the root alone fits other shapes of the same numbers, so models are named by `ModelCommitment::id()`, a hash of all of it. A `VerifyingKey` is
built by the verifier itself and is never loaded from a file. The proof contains five commitment trees: the model (its root must be the
commitment), the trace, the lookup trace, the constants of the statement (index columns, flags, multiplicities, tables: the verifier knows their root
from the shapes alone; a `VerifyingKey` caches it per model and batch size) and the composition polynomial. Verification then costs nothing proportional
to the model: about 0.04 s for a 256-512-256-64 network at batch 64, with a 2.2 MB proof and a 591-byte commitment.

**A second commitment for large models: the quantized weights.** `tt-zkml commit --quantized-weights` and
`tt-zkml prove --quantized-weights` (`ModelCommitment::new_quantized`, `proof::prove_quantized`) commit to the integers the device computes with
(`q = RNE(w * 2^kw)`, in `[-127, 127]`) and to the exponent `kw` of every weight tensor, instead of the floats. A proof then reads the weights from the
commitment and does not repeat their quantization, which is nearly all the memory of a proof of a large layer: one layer of 16,384 x 4096 weights takes
29 s and 18 GiB instead of 321 s and 261 GiB, and the 25,088 x 4096 layer of VGG16 on ImageNet (refused with the float commitment) 51 s and 31 GiB. The
outputs are the same. What is given up: this commitment does not bind the floats the integers were rounded from, and it shows the power of two above the
largest weight of every tensor. The two commitments of a model have different ids, and a proof verifies against the one it was made for only. Weights per
layer: `2^26` with the float commitment, `2^28` with the quantized one.

**A commitment of the float model, proofs on the quantized weights: the certified commitment.** `tt-zkml commit --certified`
(`ModelCommitment::new_certified`, `ProverModel::new_certified`) is the quantized commitment with a certificate: a proof, made once, that the committed
integers are the quantization of the floats of the model. Its id is the id of the float commitment (`ModelCommitment::new(model).id()`), so it names
the float model: one changed bit of one weight is another id, also when the integers are the same. The proofs are those of `prove --quantized-weights`,
one per input; the verifier checks the certificate when it builds its key (`VerifyingKey::new`, or `verify`) and refuses the commitment otherwise.
The certificate is made a piece at a time (a layer, or a chunk of `2^24` weights of a large one), so its memory does not grow with the model: VGG16 on
ImageNet (138 M parameters) is certified in 620 s with 76 GiB (38 MiB, checked in 32 s), after which an image is proven in 50 s; `docs/audit.md`,
section 42. For this the float weights of a layer of more than `2^24` weights are committed in chunks: the float commitment of such a model is not
what it was before 2026-12-19.

**The products are checked at random.** The multiplications of a layer are not written into the proof's trace: every output position shows one random
combination of its outputs against combinations of the weights that the prover states and the lookups tie to the committed weights (Freivalds' check;
`lib/tt-zkml/docs/zk-circuits.pdf`, "The products of a layer"; `docs/audit.md`, section 36). The cost of a layer is that of its inputs, outputs and
weights, not of their product: VGG16 on a 224 x 224 image (138 M parameters, 15.5 G multiplications) is proven in 54 s with 63 GiB and verified in
5.5 s, with the quantized commitment, on 32 threads. `TT_ZKML_PROFILE=1` prints where the time of a proof goes.

**A prover that makes many proofs of one model** keeps the committed tree of the model: `ProverModel::new(&model)` (or `new_quantized`) builds it
once, and `prover_model.prove(&model, &input, &trace)` makes the same proofs as `proof::prove` without building it again.

**Not hidden in the cryptographic sense.** The proof is not zero knowledge (stwo does not blind the trace). The verifier is never given the weights, but
every proof opens the committed columns at about 64 positions and one random point; these are evaluations of fixed polynomials, so a number of proofs of
the order of (number of weights of the largest layer) / 65 determines them. Treat the commitment as "the verifier does not need the model", not as
"the model is secret". Real hiding needs zero-knowledge blinding of the model tree, which is not implemented.

The device returns, per layer, the int32 accumulator and the power-of-two scalers. The CPU (`witness.rs`) rebuilds `q_x0` and `q_w` from the float
input / weights and `scaler_x` / `scaler_w`, and every next `q_x` from the previous accumulator, checks that they reproduce the device's accumulators and
output, converts everything to M31 columns (`air/trace.rs`) and proves the constraints of `air/`:

- `Tensor` (input `X_0` and weights `W_l`): every element takes its float `(sign, m, e')` and proves `q = round_half_even(float * 2^k)` (variable shift
  from the power-of-two table, ties to even), that no scaled float exceeds 127 and that `k` is the largest exponent that fits; `q` is range checked to
  [-127, 127] and yielded once per use by the matmul. For the input the float is the verifier's public one (a lookup); for the weights it is the committed
  model: the row equals the model's columns, and since nobody but the committer knows them, the constraints make every committed triple well formed
  themselves (sign a bit, significand limb checked). bf16 models: the floats are the bf16-rounded values.
- `Matmul(l)`: `acc = sum_k x_k * w_k`, one row per output element; `x_k`, `w_k` and `acc` are tied by LogUp lookups to the tensors.
- `Requant(l)`: ReLU, then `out = round_half_even(acc / 2^s)` (`acc = out * 2^s + rem`, `|rem| <= 2^(s-1)`, ties to even) or `acc * 2^ko`, and that the
  exponent is the largest one (one row has `|acc| * 2^(ko+1) > 127`); its output is the next layer's `X`, so the layers are linked. With a table
  activation (sigmoid, tanh, swish, gelu, leaky ReLU, ReLU6) the requantized value `r` is followed by one more column `T[r]`, tied to it by a lookup
  `(table, exponent index, r, T[r])`, and that column is the output. The table is the one of the layer's exponent `e = e_in + kw + ko` (`r` stands for
  `r * 2^-e`); sigmoid and tanh results have the exponent 7, the others keep `e` (`air/act.rs`).
- `Softmax(l)` (a softmax layer, at most 1024 classes): one row per row of the batch with the columns of all classes. It takes the requantized
  values `r_j` from `Requant(l)` and proves the largest one `m` (every `m - r_j` is in `0 ..= 254`, one is 0), `E_j = exp_table[m - r_j]` (a lookup
  into the table of exp of the layer's exponent), `S = sum E_j`, and `out_j = min(127, floor((256 E_j + S) / (2 S)))` (a division with a limb
  checked remainder); `out_j` is the output of the layer, with the exponent 7.
- Tables: the range table `0 ..= 254` (values and 7-bit limbs), the powers of two, and one `ActTable` per table activation (its tables for every
  exponent: constants of the statement, generated once with exact arithmetic and shared with the device).
- Public statement: the layer shapes, activations and exponents, the network output, the model commitment and (known to the verifier, not in the proof)
  the float input: the verifier adds the input and the output to the LogUp sum and compares the model tree's root with the commitment, so a proof is about
  exactly that committed model on that input.

Soundness: the constraints were audited (a manual review, an independent adversarial review, regression tests for every finding and mutation testing of
those tests); see `docs/audit.md` for the findings (3 critical in the first version, all fixed), the argument for each component and the limits.
The table activations were added later and audited in a fifth round (sections 10 and 11 of the audit document: one medium finding in the reading
of old commitment files, several low ones, all fixed). The softmax was added after that round and audited in a sixth (sections 12 and 13: no soundness bug; test gaps and a prover-side panic, fixed).
Supported ranges: scaler exponents in [-122, 127] (every finite f32), `K <= 32768` input features per layer (8192 with a skip connection, 2048 with 10-bit activations), at most 64 layers; the verifier takes the layers and activations from its own model.

The circuits are documented in full (every column, constraint and lookup, with worked examples) in `lib/tt-zkml/docs/zk-circuits.pdf`
(source `zk-circuits.typ`, build `typst compile docs/zk-circuits.typ docs/zk-circuits.pdf` from `lib/tt-zkml/`; the numbers of the examples come from
`cargo run --release --example circuit_examples`).

Tests: `cargo test` (the library tests need no device and include forged witnesses and proofs; `tests/proof.rs` is the end-to-end test: it builds a
network, runs it on the device, rebuilds the witness from the trace, proves and verifies, then checks that forged traces, inputs, proofs and statements are
refused; `tests/abi.rs` tests the device API; `tests/audit.rs` has a regression test for every finding of the soundness audit, written as a malicious
prover that rewrites the columns of a component; `tests/forgery_fuzz.rs` is a randomized forgery test: random networks, random forged witnesses and columns,
and it fails if the verifier ever accepts a statement other than the true one; `FUZZ_ITERS=2000 FUZZ_SEED=7 cargo test --release --test forgery_fuzz` runs it longer).
`tests/row_exhaustive.rs` runs the real constraint code on single rows for every choice a malicious prover has, over small domains, and requires that
every accepted row is a true one (`ROW_FULL=1 cargo test --release --test row_exhaustive` for the full domain).
The `forgery` cargo feature (enabled by `cargo test`) only exposes the internals these tests need. Needs nightly Rust (`rust-toolchain.toml`).
