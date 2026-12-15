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
mnist/               trained MNIST networks: train.py, run.sh, summarize.py -> results/mnist.md
zkml_benchmark/      the dense MNIST networks of ZKML-Benchmark, with bias: convert.py, run.sh, summarize.py -> results/zkml_benchmark.md
modulus/             the two MLP suites of Modulus Labs' "The Cost of Intelligence": architectures.py, run.sh, summarize.py -> results/modulus.md
report.py            raw.txt -> the figures and the tables of benchmarks.typ (results/*.png, results/tables.typ)
benchmarks.typ       the report: benchmarks.pdf (python3 -I report.py && typst compile benchmarks.typ benchmarks.pdf)
```

They are two programs because LuminAIR pins an older stwo and an older Rust nightly than tt-zkml; `rustup` picks the toolchain of each
from its `rust-toolchain.toml`. `luminair-bench/Cargo.lock` is LuminAIR's own (newer versions of some dependencies need a newer compiler).

```bash
# once: the C ABI library (abi/README.md), and a Blackhole card
./run.sh                                        # the sweep, about 30 minutes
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

Blackhole p150b, AMD Ryzen 7 7700X (8 cores, 16 threads), 2026-12-15. `results/results.md` has every table.

| Network (batch x widths) | MACs | tt-zkml: forward pass | LuminAIR: forward pass | tt-zkml: prove | LuminAIR (same parameters): prove | LuminAIR / tt-zkml | tt-zkml: memory | LuminAIR: memory |
|---|---|---|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 0.08 ms | 4.4 ms | 33 ms | 148 ms | 4.5x | 123 MiB | 123 MiB |
| 32 x 64-64-32 | 0.20 M | 0.09 ms | 24 ms | 88 ms | 625 ms | 7.1x | 162 MiB | 944 MiB |
| 32 x 64-128-64-32 | 0.59 M | 0.11 ms | 68 ms | 163 ms | 2.37 s | 14.5x | 242 MiB | 3.6 GiB |
| 32 x 64 (8 layers of 64) | 1.05 M | 0.13 ms | 112 ms | 299 ms | 4.60 s | 15.4x | 335 MiB | 6.9 GiB |
| 32 x 128-128-128-128 | 1.57 M | 0.12 ms | 175 ms | 353 ms | 4.79 s | 13.6x | 435 MiB | 7.3 GiB |
| 32 x 256-256-256 | 4.19 M | 0.12 ms | 552 ms | 831 ms | 19.4 s | 23.4x | 960 MiB | 27.3 GiB |
| 32 x 256-256-256-256 | 6.29 M | 0.14 ms | 785 ms | 1.25 s | 20.6 s | 16.5x | 1.3 GiB | 29.0 GiB |
| 32 x 512-512-512 | 16.8 M | 0.17 ms | out of memory | 3.24 s | out of memory | - | 3.3 GiB | more than 31 GiB |
| 64 x 512-512-512-512 | 50.3 M | 0.25 ms | out of memory | 7.83 s | out of memory | - | 7.7 GiB | |
| 128 x 1024-1024-1024 | 268 M | 0.56 ms | out of memory | 43.9 s | out of memory | - | 30.9 GiB | |

The forward pass of tt-zkml is one `Model::forward` on the card (f32 input; the median of 5 calls after the first, which compiles the
kernels), with the input sent to the card and the execution trace read back. The forward pass of LuminAIR is `gen_trace`: it executes the graph on the CPU in fixed point *and* fills the trace tables, which
cannot be separated in its API.

- **Proving: tt-zkml is 4.5 to 23 times faster at the same parameters**, and 2.4 to 13.8 times faster than LuminAIR at its own, much weaker,
  default parameters. The gap grows with the size of the layers.
- **Memory: LuminAIR needs 6 to 29 times more**, and that is what ends its range here: the container has 31 GiB, and from 16.8 M
  multiply-accumulates on it is killed. (Checked by hand for 32 x 512-512-512; the two larger networks are larger in every table.) tt-zkml
  proves 268 M in 30.9 GiB, which is at that limit too.
- **Why** (from the two designs, not measured separately): LuminAIR turns a matmul into one trace row per product, batch x inputs x
  outputs rows in its multiplication table (its largest table has 2^20 rows for 0.59 M products and 2^23 for 6.3 M: `max_log_rows` in the
  raw file), every row with LogUp links to the rows that produce and consume its values. tt-zkml has one row per output element with the K
  products of that element as columns, so the same products need about K times fewer rows and no links between them.
- **Execution:** 0.1 to 0.6 ms on the card against 5 ms to 0.85 s for LuminAIR's execution on the CPU, which fills the trace tables as it
  runs. tt-zkml's forward pass includes sending the input to the card and reading the execution trace back (the accumulators of every
  layer and the scalers), which is what its prover starts from.
- **Verification:** LuminAIR 3 to 7 ms at the same parameters, tt-zkml 4 to 86 ms (411 ms for the largest). tt-zkml's verifier rebuilds
  the quantization of the public input and the lookup tables, which grows with the batch and the width; with a prepared key
  (`verify_with_key`) it is somewhat less (the raw file has both).
- **Proof size:** LuminAIR 0.34 to 0.92 MiB at the same parameters (18 to 41 KiB at its default 3 queries), tt-zkml 0.35 to 7.3 MiB. tt-zkml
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
| 32 x 512-512-512 | 1.85 % | 1.91 % | - | 97 % | - |
| 64 x 512-512-512-512 | 2.20 % | 2.27 % | - | 98 % | - |
| 128 x 1024-1024-1024 | 1.95 % | 2.01 % | - | 97 % | - |

- **LuminAIR is 10 to 24 times more precise**: 12 fractional bits against 7 bits. The error of tt-zkml is 1.4 to 4 % and grows with the
  depth (every layer requantizes to 8 bits); LuminAIR's is 0.06 to 0.23 % and also grows with depth and width.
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
| 32 x 64-64-32 | 0.11 ms | 25 ms | 229x | 92 ms | 712 ms | 7.7x | 5.5 % | 0.21 % |
| 32 x 64-128-64-32 | 0.13 ms | 70 ms | 542x | 194 ms | 2.60 s | 13.4x | 5.7 % | 0.22 % |
| 32 x 64 (8 layers of 64) | 0.16 ms | 115 ms | 711x | 315 ms | 5.17 s | 16.4x | 11.3 % | 0.42 % |
| 32 x 128-128-128-128 | 0.13 ms | 176 ms | 1314x | 386 ms | 5.08 s | 13.2x | 23.7 % | 0.78 % |
| 32 x 256-256-256 | 0.15 ms | 537 ms | 3703x | 880 ms | 20.6 s | 23.4x | 42.3 % | 1.37 % |
| 32 x 256-256-256-256 | 0.16 ms | 805 ms | 5032x | 1.30 s | 20.7 s | 16.0x | 42.4 % | 1.41 % |
| 32 x 512-512-512 | 0.19 ms | out of memory | - | 3.32 s | out of memory | - | 70.2 % | - |
| 64 x 512-512-512-512 | 0.28 ms | out of memory | - | 7.67 s | out of memory | - | 68.5 % | - |
| 128 x 1024-1024-1024 | 0.69 ms | out of memory | - | 46.9 s | out of memory | - | 86.6 % | - |

- Time and memory are close to those of the networks without a softmax: adding the softmax costs tt-zkml 0 to 19 % more proving time
  than the same network without it (7 % for 1024 classes at a batch of 128) and LuminAIR up to 14 % more. The ratios between the two
  systems are the same.
- **tt-zkml's softmax loses its precision as the number of classes grows.** Its output is an 8-bit integer in units of 1/128, and with
  random weights the probabilities of a row are all about 1 / (number of classes): 4 units with 32 classes, half a unit with 256, an eighth
  with 1024, where nearly every output is 0. LuminAIR keeps 12 fractional bits (0.2 to 1.4 %). This is the worst case for an 8-bit output,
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
| 128 | 97.19 % | 96.79 % | - | 10.8 % | - |
| 512 | 96.71 % | 80.80 % | - | 43.7 % | - |
| 1000 | 96.00 % | 65.50 % | - | 63.0 % | - |

With trained weights tt-zkml keeps the accuracy of the float network up to 32 layers and nearly to 128; at 512 and 1000 layers the
rounding of every layer to 8 bits has added up to a wrong answer. LuminAIR is within 0.01 points wherever it ran (32 layers, for memory).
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
| 196-25-10 | tt-zkml, 7-bit activations | 32 | 0.39 % | 113 ms | 3.5 ms | 203 MiB |
| | tt-zkml, 10-bit activations | 32 | 0.09 % | 120 ms | 3.7 ms | 207 MiB |
| | LuminAIR | 32 | 0.01 % | 658 ms | 21 ms | 940 MiB |
| | LuminAIR | 1 | 0.01 % | 57 ms | 57 ms | 37 MiB |
| 784-56-10 | tt-zkml, 7-bit activations | 32 | 0.29 % | 539 ms | 17 ms | 654 MiB |
| | tt-zkml, 10-bit activations | 32 | 0.07 % | 544 ms | 17 ms | 669 MiB |
| | LuminAIR | 32 | 0.00 % | 4.95 s | 155 ms | 7.3 GiB |
| | LuminAIR | 1 | 0.00 % | 289 ms | 289 ms | 254 MiB |
| 196-24-14-10 | tt-zkml, 7-bit activations | 32 | 0.87 % | 137 ms | 4.3 ms | 210 MiB |
| | tt-zkml, 10-bit activations | 32 | 0.62 % | 133 ms | 4.1 ms | 215 MiB |
| | LuminAIR | 32 | 0.00 % | 650 ms | 20 ms | 942 MiB |
| | LuminAIR | 1 | 0.00 % | 50 ms | 50 ms | 38 MiB |

Median of 3 runs, LuminAIR at tt-zkml's parameters. A batch of 32 is the smallest tt-zkml runs, so it has no row for one image.

For orientation only, what upstream published for one image per proof (its author's machine, not run here; from its
`benchmarks/benchmark_results.csv`): on 784-56-10, circomlib-ml 2.35 s and 2.3 GB with 0.04 % changed, zkml 21.7 s and 2.4 GB with
0.00 %, EZKL 38 s and 4.8 GB with 0.00 % in its accuracy mode or 2.66 s and 221 MB with 6.4 % in its resources mode. Different
machines, different proof systems and security levels: `results/zkml_benchmark.md` lists all of them next to the numbers measured here.

- tt-zkml proves a batch of 32 in 0.11 to 0.54 s, 5 to 9 times faster than LuminAIR on the same batch, with 4 to 11 times less memory.
- With 7-bit activations tt-zkml changes the class of 0.3 to 0.9 % of the images, with 10-bit activations of 0.07 to 0.6 %; LuminAIR of at
  most 0.01 %. The accuracy on the test set moves by at most 0.1 points in every case.
- 10-bit activations cost at most 6 % more proving time here, which is within the scatter of the runs.

## The MLP suites of Modulus Labs' "The Cost of Intelligence"

[The paper](https://eprint.iacr.org/2026/1063) compares six proof systems (Groth16, Gemini, Winterfell, Halo2, Plonky2, zkCNN), not
zkML tools, on two suites of MLPs written as circuits in each: 12 networks of growing parameter count (49 k to 18 M parameters, 20 or
30 layers of growing width) and 14 of growing depth (3 to 500 layers of 100 and 200 units). Every layer has a bias, all but the last
ReLU. `modulus/architectures.txt` has the widths of all 26, read from the paper's benchmark code by `modulus/architectures.py` (the
parameter counts agree with the paper's appendix); the paper's weights are not published, so the weights are generated here.
`modulus/run.sh` -> `results/modulus.md`. The paper gives its results as charts, for one input per proof, on a 128 GB machine; they are
not repeated here.

tt-zkml proves a batch of 32 inputs (its smallest) with the widths padded with zeros; LuminAIR runs the widths as they are, at
tt-zkml's parameters, for 32 inputs and for one. Memory limit 31 GiB, median of 3 runs:

| Network | Parameters | Layers | tt-zkml: padding | prove 32 inputs | per input | memory | LuminAIR: prove 32 | prove 1 | memory (1) |
|---|---|---|---|---|---|---|---|---|---|
| FC_48564_params | 49 k | 20 | 32 | 0.74 s | 23 ms | 0.7 GiB | 5.06 s | 0.31 s | 0.3 GiB |
| FC_177522_params | 179 k | 20 | 32 | 2.07 s | 65 ms | 2.1 GiB | 20.5 s | 0.69 s | 1.0 GiB |
| FC_517529_params | 521 k | 30 | 64 | 5.43 s | 170 ms | 5.3 GiB | - | 2.43 s | 3.6 GiB |
| FC_1195804_params | 1.2 M | 30 | 128 | 14.1 s | 439 ms | 13.9 GiB | - | 5.36 s | 7.7 GiB |
| FC_2236477_params | 2.2 M | 30 | 128 | 22.9 s | 716 ms | 22.5 GiB | - | 11.1 s | 15.3 GiB |
| FC_4107399_params | 4.1 M | 30 | 256 | out of memory | | | - | 11.2 s | 15.6 GiB |
| FC_7770136_params | 7.8 M | 30 | 256 (10 bits only) | out of memory | | | - | 24.5 s | 30.9 GiB |
| 11 M, 15 M, 18 M parameters | | 30 | | do not run or out of memory | | | - | - | |
| FC_3_layers | 44 k | 3 | 32 | 0.47 s | 15 ms | 0.5 GiB | 5.12 s | 0.30 s | 0.2 GiB |
| FC_10_layers | 175 k | 10 | 32 | 1.74 s | 54 ms | 1.7 GiB | 20.7 s | 0.69 s | 1.0 GiB |
| FC_50_layers | 1.1 M | 50 | 32 | 10.6 s | 332 ms | 10.5 GiB | - | 5.52 s | 7.7 GiB |
| FC_100_layers | 2.2 M | 100 | 32 | 20.0 s | 624 ms | 19.7 GiB | - | 11.2 s | 15.4 GiB |
| FC_150_layers | 3.2 M | 150 | 32 | 29.0 s | 906 ms | 28.9 GiB | - | 11.3 s | 15.6 GiB |
| FC_200_layers | 4.2 M | 200 | 32 | out of memory | | | - | 20.5 s | 28.4 GiB |
| FC_350_layers | 7.2 M | 350 | 32 | out of memory | | | - | 24.4 s | 30.9 GiB |
| FC_500_layers | 10.2 M | 500 | 32 | out of memory | | | - | - | |

("-" for LuminAIR: more multiply-adds than it fits in this memory, not tried. `results/modulus.md` has all 26, the 10-bit runs,
verification, proof sizes and the errors.)

- **The same 32 inputs:** where both ran, tt-zkml proves them 7 to 12 times faster than LuminAIR. Per input, tt-zkml's batch costs
  11 to 20 times less than a LuminAIR proof of one input.
- **One input, which is what the paper measures:** tt-zkml has no batch below 32, so from about 0.5 M parameters on a single
  LuminAIR proof is finished sooner than tt-zkml's batch (2.43 s against 5.43 s) and with less memory, and LuminAIR reaches 7.8 M
  parameters and 350 layers here where tt-zkml stops at 2.2 M parameters and 150 layers.
- **Padding costs:** the paper's widths are not multiples of 32 (100 becomes 128, 200 becomes 224: 43 % more multiply-adds in the depth
  suite). A layer whose weights do not fit the memory of one core needs a grid of cores, and a grid needs every width to divide over its
  columns: the wide networks are padded to 64, 128 or 256, and FC_4107399_params is run with 224 M multiply-adds instead of the 139 M of a padding to 32.
- **What does not run on the device:** at 7 bits the networks from 7.8 M parameters on (a grid takes at most 1024 inputs per layer at 7 bits, and their layers are wider); at both widths
  the two largest networks, whose layers do not fit the cores with any padding up to 512.
- **The forward pass** on the card ran for every network that the device accepts, 0.2 to 18 ms for 32 inputs (500 layers: 18 ms).
- **Precision** (generated weights, so a hard case): the error of the outputs is 2 to 12 % at 7 bits, 1 to 5 % at 10 bits, and 0.15
  to 1.4 % for LuminAIR. 10-bit activations cost about 3 % more proving time at most.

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

- One machine, one card; the host was not idle at the start of the sweep (load average 5). The card had to be reset once
  (`tt-smi -r 0`): as it was found, every network with 10-bit activations on a grid of cores came back with a wrong output, which the
  prover refuses; after the reset all of them are right. The 7-bit runs were not affected (each of their proofs was verified); the 10-bit
  runs of the Modulus suite are those after the reset. The three repetitions agree within a few
  percent for the proving times; the small verification times of LuminAIR at its default parameters scatter (0.2 to 12 ms).
- Only fully connected layers with ReLU and a softmax at the end: the family both support directly. No convolution, no bias, no other
  activation. The weights are random; trained networks were not measured.
- LuminAIR's range ended at the memory of this container (31 GiB), not at a limit of LuminAIR itself: on a machine with more memory it
  goes further, at the times its growth suggests.
- The proving time of tt-zkml includes rebuilding the witness on the CPU from the floats and the execution trace (the trace itself is
  read back by the forward pass); LuminAIR's does not include its execution, which builds its trace (reported separately). LuminAIR's circuit settings (`gen_circuit_settings`) and tt-zkml's model
  commitment are one-time costs and are in `setup_ms` of the raw file, not in the tables.
- `luminair-bench/src/prove_with.rs` and `verify_with.rs` are copies of LuminAIR code (MIT) and have to follow it if the revision changes.
