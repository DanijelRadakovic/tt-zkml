# benchmarks: tt-zkml against LuminAIR

The same fully connected networks, proven with tt-zkml (the network runs on a Tenstorrent Blackhole card, the proof is made on the CPU) and
with [LuminAIR](https://github.com/gizatechxyz/LuminAIR) (everything on the CPU). Both use the stwo Circle STARK prover over M31. Measured:
the time to execute, to prove and to verify, the size of the proof, the memory, and how close the output of each is to the network in floats.

```
common/net.rs        the networks, the float reference and the measures of precision: one file, included by both programs
tt-zkml-bench/       tt-zkml side (path dependency on ../tt-zkml; nightly-2026-01-15, stwo c87ea10)
luminair-bench/      LuminAIR side (git dependency, revision 9026bd3; nightly-2025-04-06, stwo 0790eba)
run.sh               builds both and runs the sweep -> results/raw.txt
summarize.py         raw.txt -> results/results.md
depth.sh             error against depth with random weights (1 to 1000 layers) -> results/depth_raw.txt
common/limits.sh     what LuminAIR is given and tried with, from the memory of the machine (the run scripts read it)
mnist/               trained MNIST networks: train.py, run.sh, summarize.py -> results/mnist.md
zkml_benchmark/      the dense MNIST networks of ZKML-Benchmark, with bias: convert.py, run.sh, summarize.py -> results/zkml_benchmark.md
modulus/             the two MLP suites of Modulus Labs' "The Cost of Intelligence": architectures.py, run.sh, summarize.py -> results/modulus.md
float_vs_zk/         ordinary float execution with tt-metal (ttnn) against tt-zkml: time, error, power -> results/float_vs_zk.md
cpu_vs_zk/           the same quantized network on the CPU with AVX-512 VNNI against the card: time, power -> results/cpu_vs_zk.md
cnn/                 networks of convolutions (LeNet-5, ResNet-20, VGG16, and VGG16, VGG19, ResNet-50 on ImageNet), all the way: CPU with AVX-512 VNNI
                     against the card (time, power, energy), the proof (post-processing, time, memory, size), the verifier -> results/cnn.md
report.py            raw.txt -> the figures and the tables of benchmarks.typ (results/*.png, results/tables.typ)
benchmarks.typ       the report: benchmarks.pdf (python3 -I report.py && typst compile benchmarks.typ benchmarks.pdf);
                     it also reads results/float_vs_zk.typ, cpu_vs_zk.typ and cnn.typ, which the summarize.py of those suites write
```

They are two programs because LuminAIR pins an older stwo and an older Rust nightly than tt-zkml; `rustup` picks the toolchain of each
from its `rust-toolchain.toml`. `luminair-bench/Cargo.lock` is LuminAIR's own (newer versions of some dependencies need a newer compiler).

```bash
# once: the C ABI library (tt-abi/README.md), and a Blackhole card
./run.sh                                        # the sweep, about 45 minutes
REPS=1 NETS="32:64,128,64,32" ./run.sh          # one network: <batch>:<layer widths>
tt-zkml-bench/target/release/tt-zkml-bench f32 32 64,128,64,32
luminair-bench/target/release/luminair-bench matched 32 64,128,64,32
```

## What is run

- **The network.** Layers `x W` without bias, ReLU on every layer but the last. Weights and input come from a fixed generator: the input
  uniform in [-1, 1), the weights of a layer with K inputs uniform in +-sqrt(6 / K), so the values keep their size from layer to layer as in a
  trained network. Batch and widths are multiples of 32 (tt-zkml works in 32 x 32 tiles).
- **tt-zkml**, with f32 and with bf16 input tensors: `Model::forward` on the card (one core or a grid, as the operation chooses), then
  `proof::prove`, `proof::verify`. Parameters: blow-up 4, 118 queries, 16 bits of proof of work (64 queries until 2026-12-10; everything
  here was measured again with 118, which made the proofs of both systems about 1.7 times larger and left the proving times where they were).
- **LuminAIR**, twice: `default` is LuminAIR as it is, with stwo's default parameters (blow-up 2, **3 queries**, 5 bits of proof of work: a
  demonstration setting, not a secure one); `matched` is the same prover and verifier with tt-zkml's parameters. For that,
  `luminair-bench/src/prove_with.rs` and `verify_with.rs` are LuminAIR's `prove` and `verify` with the parameters as an argument instead of
  `PcsConfig::default()`; nothing else is changed.
- Every number is the median of 3 runs of the whole program. The first forward pass of tt-zkml (which compiles the kernels) is not counted.

## Results

Blackhole p300c, AMD Ryzen 7 9700X (8 cores, 16 threads), a container with 249 GiB of memory, 2026-12-16. (The measurements up to 2026-12-15 were made on a p150b with a Ryzen 7 7700X and 31 GiB, where the memory ended the range of both systems much earlier.) `results/results.md` has every table.

| Network (batch x widths) | MACs | tt-zkml: forward pass | LuminAIR: forward pass | tt-zkml: prove | LuminAIR (same parameters): prove | LuminAIR / tt-zkml | tt-zkml: memory | LuminAIR: memory |
|---|---|---|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 0.06 ms | 3.8 ms | 50 ms | 136 ms | 2.7x | 131 MiB | 123 MiB |
| 32 x 64-64-32 | 0.20 M | 0.07 ms | 20 ms | 104 ms | 499 ms | 4.8x | 173 MiB | 945 MiB |
| 32 x 64-128-64-32 | 0.59 M | 0.09 ms | 60 ms | 153 ms | 1.84 s | 12.1x | 256 MiB | 3.6 GiB |
| 32 x 64 (8 layers of 64) | 1.05 M | 0.12 ms | 101 ms | 264 ms | 3.45 s | 13.1x | 347 MiB | 6.9 GiB |
| 32 x 128-128-128-128 | 1.57 M | 0.10 ms | 151 ms | 308 ms | 3.61 s | 11.7x | 453 MiB | 7.3 GiB |
| 32 x 256-256-256 | 4.19 M | 0.11 ms | 427 ms | 705 ms | 13.9 s | 19.7x | 985 MiB | 27.3 GiB |
| 32 x 256-256-256-256 | 6.29 M | 0.12 ms | 624 ms | 1.04 s | 14.8 s | 14.2x | 1.3 GiB | 29.0 GiB |
| 32 x 512-512-512 | 16.8 M | 0.16 ms | 1.59 s | 2.66 s | 56.2 s | 21.1x | 3.3 GiB | 109 GiB |
| 64 x 512-512-512-512 | 50.3 M | 0.26 ms | out of memory | 6.27 s | out of memory | - | 7.7 GiB | more than 249 GiB |
| 128 x 1024-1024-1024 | 268 M | 0.60 ms | too large for stwo | 31.4 s | too large for stwo | - | 35.6 GiB | |

The forward pass of tt-zkml is one `Model::forward` on the card (f32 input; the median of 5 calls after the first, which compiles the
kernels), with the input sent to the card and the execution trace read back. The forward pass of LuminAIR is `gen_trace`: it executes the graph on the CPU in fixed point *and* fills the trace tables, which
cannot be separated in its API.

- **Proving: tt-zkml is 2.7 to 22 times faster at the same parameters**, and 1.4 to 12.7 times faster than LuminAIR at its own, much weaker,
  default parameters. The gap grows with the size of the layers.
- **Memory: LuminAIR needs 5 to 34 times more**, and that is what ends its range: 109 GiB for 16.8 M multiply-accumulates, and
  more than the 249 GiB of this container for 50.3 M (at its own default parameters it proves that one, in 126 GiB). The largest
  network, 268 M, it cannot prove at any memory: its multiplication table would have more rows than stwo's circle group has
  (`log_size <= M31_CIRCLE_LOG_ORDER`). tt-zkml proves 268 M in 35.6 GiB.
- **Why** (from the two designs, not measured separately): LuminAIR turns a matmul into one trace row per product, batch x inputs x
  outputs rows in its multiplication table (its largest table has 2^20 rows for 0.59 M products and 2^23 for 6.3 M: `max_log_rows` in the
  raw file), every row with LogUp links to the rows that produce and consume its values. tt-zkml has one row per output element with the K
  products of that element as columns, so the same products need about K times fewer rows and no links between them.
- **Execution:** 0.06 to 0.6 ms on the card against 4 ms to 1.6 s for LuminAIR's execution on the CPU, which fills the trace tables as it
  runs. tt-zkml's forward pass includes sending the input to the card and reading the execution trace back (the accumulators of every
  layer and the scalers), which is what its prover starts from.
- **Verification:** LuminAIR 3 to 7 ms at the same parameters, tt-zkml 3 to 73 ms (183 ms for the largest). tt-zkml's verifier rebuilds
  the quantization of the public input and the lookup tables, which grows with the batch and the width; with a prepared key
  (`verify_with_key`) it is somewhat less (the raw file has both).
- **Proof size:** LuminAIR 0.34 to 1.1 MiB at the same parameters (18 to 46 KiB at its default 3 queries), tt-zkml 0.35 to 7.3 MiB. tt-zkml
  has several components per layer (matmul, requantization, the weights), each of which adds its openings; LuminAIR has one table per
  kind of operation, whatever the number of layers.

## Precision

Both replace the floats by integers, in different ways:

| | tt-zkml | LuminAIR |
|---|---|---|
| Numbers | 8-bit integers (7 bits and a sign), a power-of-two scale **per tensor**, chosen from its largest value | fixed point with **12 fractional bits** in a 31-bit field element, one scale for everything |
| Between layers | the int32 accumulator is requantized to 8 bits | the product is rounded back to 12 fractional bits |
| Range | any: the scale follows the tensor | a product must stay below 2^31 / 2^24 = 128 in real terms |

Against the network in 64-bit floats (relative RMS error of the output; the share of rows whose largest output is where the reference has
it):

| Network | tt-zkml f32 | tt-zkml bf16 | LuminAIR | tt-zkml: same argmax | LuminAIR: same argmax |
|---|---|---|---|---|---|
| 32 x 32-32 | 1.41 % | 1.46 % | 0.06 % | 100 % | 100 % |
| 32 x 64-64-32 | 1.89 % | 1.93 % | 0.10 % | 97 % | 100 % |
| 32 x 64-128-64-32 | 2.30 % | 2.43 % | 0.13 % | 94 % | 100 % |
| 32 x 64 (8 layers of 64) | 3.58 % | 3.99 % | 0.20 % | 97 % | 100 % |
| 32 x 128-128-128-128 | 2.33 % | 2.35 % | 0.17 % | 100 % | 100 % |
| 32 x 256-256-256 | 1.92 % | 1.98 % | 0.20 % | 97 % | 100 % |
| 32 x 256-256-256-256 | 2.25 % | 2.34 % | 0.23 % | 97 % | 97 % |
| 32 x 512-512-512 | 1.85 % | 1.91 % | 0.29 % | 97 % | 100 % |
| 64 x 512-512-512-512 | 2.20 % | 2.27 % | 0.34 % | 98 % | 100 % |
| 128 x 1024-1024-1024 | 1.95 % | 2.01 % | - | 97 % | - |

- **LuminAIR is 6 to 24 times more precise**: 12 fractional bits against 7 bits. The error of tt-zkml is 1.4 to 4 % and grows with the
  depth (every layer requantizes to 8 bits); LuminAIR's is 0.06 to 0.34 % and also grows with depth and width.
- bf16 input costs tt-zkml little more than f32 (the weights are rounded to bf16 before they are quantized to 8 bits).
- These networks have random weights and outputs that are close to each other, so "the same argmax" is a hard test here: a row changes
  when two outputs differ by less than the error. On a trained classifier the margins are larger.
- The price of LuminAIR's precision is in the tables above: its numbers are field elements whose products are range-checked one by one.
  tt-zkml's 8 bits are what makes the device's int8 matmul and the short range checks possible.

## Networks that end in a softmax

The same networks with a softmax over the outputs of the last layer (`<batch>:<widths>:softmax` in `NETS`; tt-zkml's integer softmax on
the device, luminal's `softmax` in LuminAIR). LuminAIR at tt-zkml's parameters:

| Network (batch x widths) | tt-zkml: forward | LuminAIR: forward | ratio | tt-zkml: prove | LuminAIR: prove | ratio | tt-zkml: error | LuminAIR: error |
|---|---|---|---|---|---|---|---|---|
| 32 x 64-64-32 | 0.09 ms | 20 ms | 233x | 88 ms | 552 ms | 6.3x | 5.5 % | 0.21 % |
| 32 x 64-128-64-32 | 0.11 ms | 58 ms | 536x | 174 ms | 1.94 s | 11.1x | 5.7 % | 0.22 % |
| 32 x 64 (8 layers of 64) | 0.15 ms | 99 ms | 671x | 280 ms | 3.85 s | 13.8x | 11.3 % | 0.42 % |
| 32 x 128-128-128-128 | 0.12 ms | 149 ms | 1264x | 332 ms | 3.75 s | 11.3x | 23.7 % | 0.78 % |
| 32 x 256-256-256 | 0.13 ms | 427 ms | 3237x | 776 ms | 15.0 s | 19.3x | 42.3 % | 1.37 % |
| 32 x 256-256-256-256 | 0.15 ms | 620 ms | 4163x | 1.09 s | 15.0 s | 13.7x | 42.4 % | 1.41 % |
| 32 x 512-512-512 | 0.18 ms | 1.61 s | 9200x | 2.74 s | 60.0 s | 21.9x | 70.2 % | 2.80 % |
| 64 x 512-512-512-512 | 0.28 ms | out of memory | - | 6.23 s | out of memory | - | 68.5 % | 2.76 % |
| 128 x 1024-1024-1024 | 0.72 ms | too large for stwo | - | 31.6 s | too large for stwo | - | 86.6 % | - |

- Time and memory are close to those of the networks without a softmax: adding the softmax costs tt-zkml up to 14 % more proving time
  than the same network without it (1 % for 1024 classes at a batch of 128) and LuminAIR up to 11 % more. The ratios between the two
  systems are the same.
- **tt-zkml's softmax loses its precision as the number of classes grows.** Its output is an 8-bit integer in units of 1/128, and with
  random weights the probabilities of a row are all about 1 / (number of classes): 4 units with 32 classes, half a unit with 256, an eighth
  with 1024, where nearly every output is 0. LuminAIR keeps 12 fractional bits (0.2 to 2.8 %). This is the worst case for an 8-bit output,
  a flat distribution over many classes; a trained classifier puts its probability on a few classes. `benchmarks.pdf` has the details.

## Trained networks: MNIST

`mnist/train.py` trains fully connected networks without bias on MNIST (two of 3 layers, and a series of width 64 at 8, 32, 128, 512 and
1000 layers); `mnist/run.sh` measures their accuracy on the test set with both systems and the times of one batch -> `results/mnist.md`.
The trained weights and the data are not in git (`train.py` makes them again).

| Layers | Float | tt-zkml f32 | LuminAIR | tt-zkml: error of the probabilities | LuminAIR |
|---|---|---|---|---|---|
| 3 (800-128-64-32) | 97.24 % | 97.18 % | 97.23 % | 1.60 % | 0.035 % |
| 3 (800-256-128-32) | 97.95 % | 97.92 % | 97.94 % | 1.23 % | 0.033 % |
| 8 | 97.56 % | 97.51 % | 97.56 % | 2.47 % | 0.070 % |
| 32 | 97.75 % | 97.73 % | 97.75 % | 4.10 % | 0.165 % |
| 128 | 97.19 % | 96.79 % | 97.19 % | 10.8 % | 0.437 % |
| 512 | 96.71 % | 80.80 % | - | 43.7 % | - |
| 1000 | 96.00 % | 65.50 % | - | 63.0 % | - |

With trained weights tt-zkml keeps the accuracy of the float network up to 32 layers and nearly to 128; at 512 and 1000 layers the
rounding of every layer to 8 bits has added up to a wrong answer. LuminAIR is within 0.01 points wherever it ran (up to 128 layers, for memory: 116 GiB there).
The deep networks stay close to identity layers (that is how they train without bias, normalization or skip connections), so their
breakdown is theirs, not a law. `benchmarks.pdf`, section 8, has the tables and the caveats.

## The dense MNIST networks of ZKML-Benchmark

[ZKML-Benchmark](https://github.com/Guy1m0/ZKML-Benchmark) compares EZKL, zkml, circomlib-ml and opML on six small MNIST networks. Its
three fully connected ones (196-25-10, 784-56-10, 196-24-14-10: dense layers with bias, ReLU, about 5 200 and 44 500 parameters) run here
with upstream's trained weights: `zkml_benchmark/convert.py` fetches the repository at a fixed revision and writes the networks and the
test set, `zkml_benchmark/run.sh` measures them -> `results/zkml_benchmark.md`. Its three convolutional networks need convolution, which
tt-zkml does not have. The weights are upstream's (GPL-3.0) and are not in git.

- tt-zkml runs each network padded with zeros to multiples of 32 (224-32-32, 800-64-32, 224-32-32-32), which does not change the 10
  outputs in floats; LuminAIR runs the widths as they are. What is proven are the 10 outputs of the last layer (as in upstream's circom
  circuits), the class is the largest.
- "Changed" is the share of the 9984 test images whose class is not the class of the float network (upstream's "accuracy loss").

| Network | System | Images per proof | Changed | Prove | Prove per image | Memory |
|---|---|---|---|---|---|---|
| 196-25-10 | tt-zkml, 7-bit activations | 32 | 0.39 % | 113 ms | 3.5 ms | 219 MiB |
| | tt-zkml, 10-bit activations | 32 | 0.09 % | 121 ms | 3.8 ms | 223 MiB |
| | LuminAIR | 32 | 0.01 % | 522 ms | 16 ms | 940 MiB |
| | LuminAIR | 1 | 0.01 % | 57 ms | 57 ms | 36 MiB |
| 784-56-10 | tt-zkml, 7-bit activations | 32 | 0.29 % | 461 ms | 14 ms | 714 MiB |
| | tt-zkml, 10-bit activations | 32 | 0.07 % | 479 ms | 15 ms | 730 MiB |
| | LuminAIR | 32 | 0.00 % | 3.58 s | 112 ms | 7.3 GiB |
| | LuminAIR | 1 | 0.00 % | 256 ms | 256 ms | 254 MiB |
| 196-24-14-10 | tt-zkml, 7-bit activations | 32 | 0.87 % | 109 ms | 3.4 ms | 225 MiB |
| | tt-zkml, 10-bit activations | 32 | 0.62 % | 129 ms | 4.1 ms | 230 MiB |
| | LuminAIR | 32 | 0.00 % | 494 ms | 15 ms | 942 MiB |
| | LuminAIR | 1 | 0.00 % | 49 ms | 49 ms | 37 MiB |

Median of 3 runs, LuminAIR at tt-zkml's parameters. A batch of 32 is the smallest tt-zkml runs, so it has no row for one image.

For orientation only, what upstream published for one image per proof (its author's machine, not run here; from its
`benchmarks/benchmark_results.csv`): on 784-56-10, circomlib-ml 2.35 s and 2.3 GB with 0.04 % changed, zkml 21.7 s and 2.4 GB with
0.00 %, EZKL 38 s and 4.8 GB with 0.00 % in its accuracy mode or 2.66 s and 221 MB with 6.4 % in its resources mode. Different
machines, different proof systems and security levels: `results/zkml_benchmark.md` lists all of them next to the numbers measured here.

- tt-zkml proves a batch of 32 in 0.11 to 0.48 s, 4.5 to 8 times faster than LuminAIR on the same batch, with 4 to 10 times less memory.
- With 7-bit activations tt-zkml changes the class of 0.3 to 0.9 % of the images, with 10-bit activations of 0.07 to 0.6 %; LuminAIR of at
  most 0.01 %. The accuracy on the test set moves by at most 0.1 points in every case.
- 10-bit activations cost 4 to 18 % more proving time here (the 18 % is a difference of 20 ms on the smallest network).

## The MLP suites of Modulus Labs' "The Cost of Intelligence"

[The paper](https://eprint.iacr.org/2026/1063) compares six proof systems (Groth16, Gemini, Winterfell, Halo2, Plonky2, zkCNN), not
zkML tools, on two suites of MLPs written as circuits in each: 12 networks of growing parameter count (49 k to 18 M parameters, 20 or
30 layers of growing width) and 14 of growing depth (3 to 500 layers of 100 and 200 units). Every layer has a bias, all but the last
ReLU. `modulus/architectures.txt` has the widths of all 26, read from the paper's benchmark code by `modulus/architectures.py` (the
parameter counts agree with the paper's appendix); the paper's weights are not published, so the weights are generated here.
`modulus/run.sh` -> `results/modulus.md`. The paper gives its results as charts, for one input per proof, on a 128 GB machine; they are
not repeated here.

tt-zkml proves a batch of 32 inputs (its smallest) with the widths padded with zeros; LuminAIR runs the widths as they are, at
tt-zkml's parameters, for 32 inputs and for one. Memory limit 249 GiB, median of 3 runs:

| Network | Parameters | Layers | tt-zkml: padding | prove 32 inputs | per input | memory | LuminAIR: prove 32 | prove 1 | memory (1) |
|---|---|---|---|---|---|---|---|---|---|
| FC_48564_params | 49 k | 20 | 32 | 0.64 s | 20 ms | 0.8 GiB | 3.72 s | 0.27 s | 0.3 GiB |
| FC_177522_params | 179 k | 20 | 32 | 1.72 s | 54 ms | 2.1 GiB | 14.9 s | 0.55 s | 1.0 GiB |
| FC_517529_params | 521 k | 30 | 64 | 4.49 s | 140 ms | 5.4 GiB | 56.5 s | 1.79 s | 3.6 GiB |
| FC_1195804_params | 1.2 M | 30 | 128 | 11.5 s | 360 ms | 14.0 GiB | out of memory | 3.96 s | 7.7 GiB |
| FC_2236477_params | 2.2 M | 30 | 128 | 18.8 s | 587 ms | 22.6 GiB | - | 8.20 s | 15.3 GiB |
| FC_4107399_params | 4.1 M | 30 | 256 | 39.3 s | 1.23 s | 46.3 GiB | - | 8.43 s | 15.6 GiB |
| FC_7770136_params | 7.8 M | 30 | 256 (10 bits only) | 68.9 s | 2.15 s | 76.9 GiB | - | 17.1 s | 31.1 GiB |
| FC_11216646_params | 11.2 M | 30 | 512 (10 bits only) | 138 s | 4.32 s | 149 GiB | - | 34.9 s | 61.5 GiB |
| FC_14773663_params | 14.8 M | 30 | | does not run on the device | | | - | 33.9 s | 62.1 GiB |
| FC_18252933_params | 18.3 M | 30 | | does not run on the device | | | - | 66.6 s | 122 GiB |
| FC_3_layers | 44 k | 3 | 32 | 0.40 s | 12 ms | 0.6 GiB | 3.70 s | 0.26 s | 0.2 GiB |
| FC_10_layers | 175 k | 10 | 32 | 1.44 s | 45 ms | 1.8 GiB | 15.0 s | 0.54 s | 1.0 GiB |
| FC_50_layers | 1.1 M | 50 | 32 | 8.72 s | 272 ms | 10.6 GiB | out of memory | 4.05 s | 7.7 GiB |
| FC_100_layers | 2.2 M | 100 | 32 | 16.5 s | 515 ms | 19.8 GiB | - | 8.26 s | 15.4 GiB |
| FC_150_layers | 3.2 M | 150 | 32 | 24.4 s | 763 ms | 29.0 GiB | - | 8.38 s | 15.6 GiB |
| FC_200_layers | 4.2 M | 200 | 32 | 33.0 s | 1.03 s | 38.2 GiB | - | 15.4 s | 28.4 GiB |
| FC_350_layers | 7.2 M | 350 | 32 | 58.8 s | 1.84 s | 66.0 GiB | - | 17.6 s | 31.3 GiB |
| FC_500_layers | 10.2 M | 500 | 32 | 85.8 s | 2.68 s | 93.7 GiB | - | 35.1 s | 61.8 GiB |

("-" for LuminAIR: more multiply-adds than it fits in this memory, not tried. tt-zkml: 7-bit activations, or 10 bits where only they run. `results/modulus.md` has all 26, the 10-bit runs,
verification, proof sizes and the errors.)

- **tt-zkml proves every network the device runs:** 21 of the 26 with 7-bit activations and 24 with 10 bits, up to 500 layers (86 s,
  94 GiB) and 11.2 M parameters (138 s, 149 GiB, 10 bits). With 31 GiB it stopped at 150 layers and 2.2 M parameters.
- **The same 32 inputs:** where both ran, tt-zkml proves them 6 to 13 times faster than LuminAIR, which runs out of memory from
  about 37 M multiply-adds on. Per input, tt-zkml's batch costs 7 to 21 times less than a LuminAIR proof of one input.
- **One input, which is what the paper measures:** tt-zkml has no batch below 32, so from about 0.5 M parameters on a single
  LuminAIR proof is finished sooner than tt-zkml's batch (1.79 s against 4.49 s) and with less memory, and LuminAIR proves all 26
  that way (18 M parameters: 67 s, 122 GiB), where tt-zkml's range is ended by the device, not by the prover.
- **Padding costs:** the paper's widths are not multiples of 32 (100 becomes 128, 200 becomes 224: 43 % more multiply-adds in the depth
  suite). A layer whose weights do not fit the memory of one core needs a grid of cores, and a grid needs every width to divide over its
  columns: the wide networks are padded to 64, 128 or 256, and FC_4107399_params is run with 224 M multiply-adds instead of the 139 M of a padding to 32.
- **What does not run on the device:** at 7 bits the networks from 7.8 M parameters on (a grid takes at most 1024 inputs per layer at 7 bits, and their layers are wider); at both widths
  the two largest networks, whose layers do not fit the cores with any padding up to 512.
- **The forward pass** on the card ran for every network that the device accepts, 0.14 to 19 ms for 32 inputs (500 layers: 19 ms).
- **Precision** (generated weights, so a hard case): the error of the outputs is 2 to 12 % at 7 bits, 1 to 5 % at 10 bits, and 0.15
  to 2.9 % for LuminAIR. 10-bit activations cost up to 5 % more proving time.

## Networks of convolutions: the CPU against the card, and the proof

`cnn/` (its README has what is run and how it is measured; `results/cnn.md` the tables with their notes). **Another machine than
the tables above: AMD EPYC 8124P (16 cores, 32 threads, AVX-512 VNNI), 503 GiB of memory, Blackhole p150b (one of four cards is
used), 2026-12-19.** One image per pass, random weights, the certified commitment. The CPU runs the same quantized network as the
card, with `VPDPBUSD`; its integers and the card's are the same on every network.

Execution (the power of the CPU is an estimate: its busy cores at 7.8 W each, at most 125 W; the card's is read from its sensors,
with the host's CPU added):

| Model | Parameters | Multiply-adds | CPU: 1 thread | CPU: 16 threads | power | energy | Card: forward pass | of which: trace to the host | power | energy | Card / CPU: time | energy | error | integers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LeNet-5 (MNIST, 28 x 28) | 61,706 | 0.4 M | 253 us | 474 us | 12 W | 3.0 mJ | 234 us | 36 us | 73 W | 17.0 mJ | 0.92x | 5.75x | 3.12 % | the same |
| ResNet-20 (CIFAR-10, 32 x 32) | 275,786 | 40.8 M | 3.08 ms | 4.40 ms | 10 W | 32.1 mJ | 889 us | 248 us | 71 W | 62.7 mJ | 0.29x | 1.95x | 1.14 % | the same |
| VGG16 (CIFAR-10, 32 x 32) | 15,245,130 | 313.7 M | 6.75 ms | 4.52 ms | 82 W | 372 mJ | 1.07 ms | 242 us | 71 W | 76.0 mJ | 0.24x | 0.20x | 2.50 % | the same |
| VGG16 (ImageNet, 224 x 224) | 138,357,544 | 15,470.3 M | 302 ms | 49.3 ms | 71 W | 3.49 J | 11.7 ms | 3.12 ms | 97 W | 1.13 J | 0.24x | 0.32x | 4.36 % | the same |
| VGG19 (ImageNet, 224 x 224) | 143,667,240 | 19,632.1 M | 348 ms | 58.2 ms | 72 W | 4.20 J | 12.5 ms | 3.43 ms | 97 W | 1.22 J | 0.22x | 0.29x | 4.52 % | the same |
| ResNet-50 (ImageNet, 224 x 224) | 25,630,824 | 4,089.3 M | 135 ms | 45.8 ms | 77 W | 3.52 J | 8.43 ms | 2.58 ms | 89 W | 747 mJ | 0.18x | 0.21x | 2.46 % | the same |

What a pass of the card is made of. The CPU has its result in the memory of the host; the card is sent the input and asked for the
trace (the accumulators of every layer: read from its memory, and copied out of its tiles). The last two columns are the card
against the CPU without these transfers and with them:

| Model | CPU: best | Card: whole pass | input to the card | program on the card | trace to the host | (read + copy) | host | trace | transfers / pass | Card / CPU: without the transfers | with |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LeNet-5 (MNIST, 28 x 28) | 253 us | 234 us | 41 us | 139 us | **36 us** | 20 us + 16 us | 7 us | 32 KiB | 33 % | 0.62x | 0.92x |
| ResNet-20 (CIFAR-10, 32 x 32) | 3.08 ms | 889 us | 57 us | 563 us | **248 us** | 62 us + 186 us | 4 us | 784 KiB | 34 % | 0.19x | 0.29x |
| VGG16 (CIFAR-10, 32 x 32) | 4.52 ms | 1.07 ms | 55 us | 642 us | **242 us** | 75 us + 167 us | 116 us | 1.2 MiB | 28 % | 0.17x | 0.24x |
| VGG16 (ImageNet, 224 x 224) | 49.3 ms | 11.7 ms | 877 us | 4.74 ms | **3.12 ms** | 1.66 ms + 1.47 ms | 2.45 ms | 57.6 MiB | 34 % | 0.16x | 0.24x |
| VGG19 (ImageNet, 224 x 224) | 58.2 ms | 12.5 ms | 827 us | 5.28 ms | **3.43 ms** | 1.78 ms + 1.64 ms | 2.45 ms | 62.5 MiB | 34 % | 0.14x | 0.22x |
| ResNet-50 (ImageNet, 224 x 224) | 45.8 ms | 8.43 ms | 823 us | 4.15 ms | **2.58 ms** | 1.48 ms + 1.10 ms | 636 us | 43.2 MiB | 40 % | 0.11x | 0.18x |

The proof of the card's execution, on the CPU. The post-processing on the host is the witness out of the trace (the quantized
input and weights, the requantized values, the checks) and the columns of the proof in M31, as one number; the proof is the rest:

| Model | Card: forward pass | Host: post-processing | Proof | Together | Peak memory | Proof size | Proving: energy (CPU, estimate) |
|---|---|---|---|---|---|---|---|
| LeNet-5 (MNIST, 28 x 28) | 234 us | 5.49 ms | 184 ms | 190 ms | 273 MiB | 2.7 MiB | 16.48 J (87 W) |
| ResNet-20 (CIFAR-10, 32 x 32) | 889 us | 21.1 ms | 631 ms | 653 ms | 873 MiB | 13.6 MiB | 81.48 J (125 W) |
| VGG16 (CIFAR-10, 32 x 32) | 1.07 ms | 266 ms | 2.62 s | 2.88 s | 3.1 GiB | 68.4 MiB | 305 J (106 W) |
| VGG16 (ImageNet, 224 x 224) | 11.7 ms | 5.88 s | 46.0 s | 51.9 s | 58.7 GiB | 138.6 MiB | 6487 J (125 W) |
| VGG19 (ImageNet, 224 x 224) | 12.5 ms | 5.69 s | 50.2 s | 55.9 s | 62.4 GiB | 159.4 MiB | 6988 J (125 W) |
| ResNet-50 (ImageNet, 224 x 224) | 8.43 ms | 1.36 s | 24.8 s | 26.2 s | 33.8 GiB | 166.2 MiB | 3272 J (125 W) |

Once per model (the commitment with its certificate, kept by the prover), and the verifier (the first time; making the key it
keeps; a verification with the key):

| Model | Commitment: time | peak memory | certificate | Verification: the first time | Making the key (once) | Verification with the key |
|---|---|---|---|---|---|---|
| LeNet-5 (MNIST, 28 x 28) | 935 ms | 466 MiB | 1.9 MiB | 82.0 ms | 54.1 ms | 25.5 ms |
| ResNet-20 (CIFAR-10, 32 x 32) | 4.14 s | 1.0 GiB | 10.2 MiB | 421 ms | 284 ms | 128 ms |
| VGG16 (CIFAR-10, 32 x 32) | 103.7 s | 18.6 GiB | 18.9 MiB | 4.39 s | 3.50 s | 721 ms |
| VGG16 (ImageNet, 224 x 224) | 605.2 s | 74.5 GiB | 38.4 MiB | 23.4 s | 21.7 s | 1.78 s |
| VGG19 (ImageNet, 224 x 224) | 654.8 s | 75.4 GiB | 43.0 MiB | 25.3 s | 23.2 s | 2.06 s |
| ResNet-50 (ImageNet, 224 x 224) | 135.4 s | 18.7 GiB | 79.9 MiB | 11.8 s | 8.41 s | 3.34 s |

Accuracy with trained weights on a labelled test set (`cnn/trained.py`, `cnn/accuracy.sh`; 2026-12-20 and 21), next to
the error of the outputs with the generated weights of the tables above. The float network: the same weights and images in
PyTorch. "Float, as trained": a ResNet of torchvision with its own 3 x 3 pooling behind the first convolution; "Float" and
the card have the 2 x 2 max pooling of the library there. The networks of ImageNet on two test sets: all 50,000 images of
its validation set (ILSVRC 2012) and 2000 of ImageNetV2.

| Model | Weights | Test set | Images | Float, as trained: top-1 | Float: top-1 | Card: top-1 | Difference | Float: top-5 | Card: top-5 | The same class | Outputs: error, trained | error, generated weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LeNet-5 (MNIST, 28 x 28) | here, 8 epochs | MNIST test set | 10,000 | the same | 99.30 % | 99.30 % | +0.00 | - | - | 99.96 % | 1.78 % | 3.12 % |
| ResNet-20 (CIFAR-10, 32 x 32) | here, 30 epochs | CIFAR-10 test set | 10,000 | the same | 90.33 % | 90.32 % | -0.01 | - | - | 98.66 % | 4.79 % | 1.14 % |
| VGG11 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | the same | 69.04 % | 68.43 % | -0.61 | 88.63 % | 88.34 % | 92.76 % | 9.50 % | - |
| VGG13 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | the same | 69.94 % | 69.52 % | -0.42 | 89.26 % | 89.12 % | 94.49 % | 7.11 % | - |
| VGG16 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | the same | 71.59 % | 71.40 % | -0.19 | 90.39 % | 90.24 % | 94.96 % | 7.37 % | 4.36 % |
| VGG19 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | the same | 72.39 % | 72.06 % | -0.33 | 90.89 % | 90.66 % | 94.91 % | 6.89 % | 4.52 % |
| ResNet-18 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | 69.76 % | 57.81 % | 55.12 % | -2.69 | 80.94 % | 78.81 % | 84.43 % | 18.01 % | - |
| ResNet-34 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | 73.30 % | 63.21 % | 62.10 % | -1.11 | 84.71 % | 84.17 % | 86.57 % | 18.50 % | - |
| ResNet-50 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | 76.15 % | 69.36 % | 68.76 % | -0.59 | 89.21 % | 88.82 % | 89.19 % | 18.46 % | 2.46 % |
| ResNet-101 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | 77.37 % | 71.15 % | 66.77 % | -4.38 | 90.34 % | 87.49 % | 82.17 % | 31.76 % | - |
| ResNet-152 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | 78.31 % | 72.03 % | 68.99 % | -3.04 | 90.72 % | 88.90 % | 85.54 % | 27.87 % | - |
| VGG11 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | the same | 56.85 % | 56.75 % | -0.10 | 78.40 % | 77.95 % | 91.10 % | 9.74 % | - |
| VGG13 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | the same | 57.45 % | 56.95 % | -0.50 | 78.50 % | 79.00 % | 93.05 % | 7.28 % | - |
| VGG16 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | the same | 59.85 % | 59.35 % | -0.50 | 81.60 % | 81.10 % | 93.60 % | 7.54 % | 4.36 % |
| VGG19 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | the same | 61.30 % | 61.50 % | +0.20 | 81.55 % | 81.70 % | 93.10 % | 7.13 % | 4.52 % |
| ResNet-18 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | 58.60 % | 45.85 % | 43.70 % | -2.15 | 68.60 % | 66.90 % | 80.90 % | 18.20 % | - |
| ResNet-34 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | 61.80 % | 51.20 % | 50.50 % | -0.70 | 74.85 % | 74.35 % | 84.75 % | 18.94 % | - |
| ResNet-50 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | 64.10 % | 56.00 % | 55.35 % | -0.65 | 78.30 % | 78.90 % | 86.35 % | 18.83 % | 2.46 % |
| ResNet-101 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | 66.65 % | 58.00 % | 54.90 % | -3.10 | 80.80 % | 77.65 % | 79.20 % | 32.43 % | - |
| ResNet-152 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | 68.55 % | 61.25 % | 56.70 % | -4.55 | 81.85 % | 79.30 % | 79.45 % | 28.13 % | - |

- **LeNet-5 and ResNet-20 keep the accuracy of the float network; the four VGG networks lose 0.2 to 0.6 points** on the
  validation set of ImageNet (VGG16: 71.40 % on the card, 71.59 % in floats). On 50,000 images these small losses are real.
- **The ResNets of ImageNet lose 0.6 to 4.4 points** (ResNet-101 the most), and their outputs are 18 to 32 % away from the
  float network's: 7-bit activations are not enough for the deep ones. They are also not the trained networks: the pooling
  of the card costs them 6 to 12 points in floats, before any quantization (ResNet-50: 69.4 against 76.2 %).
- **The float networks are the published ones** (VGG16 71.59 %, ResNet-50 as trained 76.15 %).
- **The error with generated weights says nothing about a trained network** (ResNet-50: 2.5 % generated, 18 % trained).
- **Execution: the card is 3.5 to 5.4 times faster than the CPU's best run on every network but LeNet-5** (the same time there: a
  pass is 0.23 ms), and a pass takes a fifth to a third of the energy on the four large networks. On the two small ones the card
  takes more (2 to 6 times): it draws about 60 W whether it computes or not, and the CPU runs them on one core.
- **The transfers do not take the advantage away.** Sending the input and getting the trace back is 28 to 40 % of a pass of the
  card (the trace alone 16 to 31 %: 2.6 ms for the 43 MiB of ResNet-50, 3.1 and 3.4 ms for the 58 and 62 MiB of VGG16 and VGG19 on ImageNet). Without them
  the card would be 5 to 9 times faster than the CPU on the five larger networks; with them it is 3.5 to 5.4 times faster.
- **The proof is what a verified result costs**: 0.2 s to 56 s against 0.2 to 13 ms for the forward pass; the post-processing on
  the host is 3 to 11 % of it. ResNet-50 on ImageNet: 26.2 s and 33.8 GiB; VGG16: 51.9 s and 58.7 GiB; VGG19: 55.9 s and 62.4 GiB.
- **The commitment with its certificate is the largest single cost, once per model**: 10 to 11 minutes and 75 GiB for VGG16 and VGG19
  on ImageNet (138 and 144 M parameters), 2.3 minutes for ResNet-50 (25.6 M).
- **The verifier**: the first verification checks the certificate too (12 s for ResNet-50, 23 and 25 s for VGG16 and VGG19 on ImageNet); with the
  key it keeps, 1.8 to 3.3 s for the ImageNet networks and under a second for the others.

## What the two proofs say (they are not the same statement)

| | tt-zkml | LuminAIR (revision 9026bd3) |
|---|---|---|
| The computation | the quantized network, **including the quantization** of the float input and weights to 8 bits | the fixed-point graph; the conversion of the floats to fixed point is outside the proof |
| The model | committed: the verifier holds a 32-byte root and the architecture, not the weights | the verifier takes the preprocessed commitment from the proof |
| Input and output | the float input is public, the output is part of the proof and bound to it | not bound as public values by the verifier |
| Parameters | blow-up 4, 118 queries, 16 bits of proof of work | stwo's defaults: 3 queries |
| Operations | fully connected layers, ReLU, sigmoid, tanh, swish, gelu, leaky ReLU, softmax (tables) | a general tensor graph: add, mul, recip, sqrt, sin, exp2, log2, max, sum, comparisons |

So LuminAIR is the more general and the more precise framework, and tt-zkml the faster and smaller-in-memory prover of one family of
networks, with a statement that covers more of the path from floats to output.

## Limits of this comparison

- One machine, one card (reset before the first suite); the load average was 2 at the start of the sweep. The three repetitions agree within a few
  percent for the proving times; the small verification times of LuminAIR at its default parameters scatter (0.2 to 12 ms).
- Only fully connected layers with ReLU and a softmax at the end: the family both support directly. No convolution, no bias, no other
  activation. The weights are random; trained networks were not measured.
- LuminAIR's range ended at the memory of this container (249 GiB), which is not a limit of LuminAIR itself, except for the largest
  network of the sweep, whose table is beyond what stwo can commit.
- The proving time of tt-zkml includes rebuilding the witness on the CPU from the floats and the execution trace (the trace itself is
  read back by the forward pass); LuminAIR's does not include its execution, which builds its trace (reported separately). LuminAIR's circuit settings (`gen_circuit_settings`) and tt-zkml's model
  commitment are one-time costs and are in `setup_ms` of the raw file, not in the tables.
- `luminair-bench/src/prove_with.rs` and `verify_with.rs` are copies of LuminAIR code (MIT) and have to follow it if the revision changes.
