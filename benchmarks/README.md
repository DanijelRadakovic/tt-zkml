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
  `proof::prove`, `proof::verify`. Parameters: blow-up 4, 64 queries, 16 bits of proof of work.
- **LuminAIR**, twice: `default` is LuminAIR as it is, with stwo's default parameters (blow-up 2, **3 queries**, 5 bits of proof of work: a
  demonstration setting, not a secure one); `matched` is the same prover and verifier with tt-zkml's parameters. For that,
  `luminair-bench/src/prove_with.rs` and `verify_with.rs` are LuminAIR's `prove` and `verify` with the parameters as an argument instead of
  `PcsConfig::default()`; nothing else is changed.
- Every number is the median of 3 runs of the whole program. The first forward pass of tt-zkml (which compiles the kernels) is not counted.

## Results

Blackhole p150b, AMD Ryzen 7 7700X (8 cores, 16 threads), 2026-12-08. `results/results.md` has every table.

| Network (batch x widths) | MACs | tt-zkml: forward pass | LuminAIR: forward pass | tt-zkml: prove | LuminAIR (same parameters): prove | LuminAIR / tt-zkml | tt-zkml: memory | LuminAIR: memory |
|---|---|---|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 0.10 ms | 4.7 ms | 31 ms | 154 ms | 5.0x | 120 MiB | 123 MiB |
| 32 x 64-64-32 | 0.20 M | 0.09 ms | 25 ms | 87 ms | 673 ms | 7.7x | 161 MiB | 945 MiB |
| 32 x 64-128-64-32 | 0.59 M | 0.11 ms | 74 ms | 179 ms | 2.55 s | 14.3x | 241 MiB | 3.6 GiB |
| 32 x 64 (8 layers of 64) | 1.05 M | 0.14 ms | 118 ms | 312 ms | 4.68 s | 15.0x | 334 MiB | 6.9 GiB |
| 32 x 128-128-128-128 | 1.57 M | 0.12 ms | 182 ms | 370 ms | 4.84 s | 13.1x | 431 MiB | 7.3 GiB |
| 32 x 256-256-256 | 4.19 M | 0.13 ms | 560 ms | 888 ms | 20.3 s | 22.9x | 959 MiB | 27.3 GiB |
| 32 x 256-256-256-256 | 6.29 M | 0.14 ms | 838 ms | 1.26 s | 21.6 s | 17.1x | 1.3 GiB | 29.0 GiB |
| 32 x 512-512-512 | 16.8 M | 0.17 ms | out of memory | 3.28 s | out of memory | - | 3.3 GiB | more than 31 GiB |
| 64 x 512-512-512-512 | 50.3 M | 0.26 ms | out of memory | 7.89 s | out of memory | - | 7.7 GiB | |
| 128 x 1024-1024-1024 | 268 M | 0.55 ms | out of memory | 46.1 s | out of memory | - | 30.8 GiB | |

The forward pass of tt-zkml is one `Model::forward` on the card (f32 input; the median of 5 calls after the first, which compiles the
kernels), with the input sent to the card and the execution trace read back. The forward pass of LuminAIR is `gen_trace`: it executes the graph on the CPU in fixed point *and* fills the trace tables, which
cannot be separated in its API.

- **Proving: tt-zkml is 5 to 23 times faster at the same parameters**, and 2.7 to 12.8 times faster than LuminAIR at its own, much weaker,
  default parameters. The gap grows with the size of the layers.
- **Memory: LuminAIR needs 6 to 28 times more**, and that is what ends its range here: the container has 31 GiB, and from 16.8 M
  multiply-accumulates on it is killed. (Checked by hand for 32 x 512-512-512; the two larger networks are larger in every table.) tt-zkml
  proves 268 M in 30.8 GiB.
- **Why** (from the two designs, not measured separately): LuminAIR turns a matmul into one trace row per product, batch x inputs x
  outputs rows in its multiplication table (its largest table has 2^20 rows for 0.59 M products and 2^23 for 6.3 M: `max_log_rows` in the
  raw file), every row with LogUp links to the rows that produce and consume its values. tt-zkml has one row per output element with the K
  products of that element as columns, so the same products need about K times fewer rows and no links between them.
- **Execution:** 0.1 to 0.6 ms on the card against 5 ms to 0.85 s for LuminAIR's execution on the CPU, which fills the trace tables as it
  runs. tt-zkml's forward pass includes sending the input to the card and reading the execution trace back (the accumulators of every
  layer and the scalers), which is what its prover starts from.
- **Verification:** LuminAIR 2 to 4 ms at the same parameters, tt-zkml 2 to 80 ms (350 ms for the largest). tt-zkml's verifier rebuilds
  the quantization of the public input and the lookup tables, which grows with the batch and the width; with a prepared key
  (`verify_with_key`) it is somewhat less (the raw file has both).
- **Proof size:** LuminAIR 0.2 to 0.55 MiB at the same parameters (18 to 41 KiB at its default 3 queries), tt-zkml 0.2 to 4.4 MiB. tt-zkml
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
| 32 x 64-64-32 | 0.11 ms | 26 ms | 234x | 106 ms | 738 ms | 7.0x | 5.5 % | 0.21 % |
| 32 x 64-128-64-32 | 0.14 ms | 73 ms | 527x | 192 ms | 2.63 s | 13.7x | 5.7 % | 0.22 % |
| 32 x 64 (8 layers of 64) | 0.18 ms | 122 ms | 682x | 316 ms | 5.32 s | 16.8x | 11.3 % | 0.42 % |
| 32 x 128-128-128-128 | 0.15 ms | 182 ms | 1180x | 387 ms | 5.20 s | 13.4x | 23.7 % | 0.78 % |
| 32 x 256-256-256 | 0.16 ms | 564 ms | 3526x | 944 ms | 20.7 s | 21.9x | 42.3 % | 1.37 % |
| 32 x 256-256-256-256 | 0.17 ms | 820 ms | 4824x | 1.34 s | 21.8 s | 16.3x | 42.4 % | 1.41 % |
| 32 x 512-512-512 | 0.26 ms | out of memory | - | 3.54 s | out of memory | - | 70.2 % | - |
| 64 x 512-512-512-512 | 0.28 ms | out of memory | - | 7.92 s | out of memory | - | 68.5 % | - |
| 128 x 1024-1024-1024 | 0.83 ms | out of memory | - | 63.1 s | out of memory | - | 86.6 % | - |

- Time and memory are close to those of the networks without a softmax: adding the softmax costs tt-zkml 0 to 22 % more proving time
  than the same network without it (37 % for 1024 classes at a batch of 128) and LuminAIR up to 14 % more. The ratios between the two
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

## What the two proofs say (they are not the same statement)

| | tt-zkml | LuminAIR (revision 9026bd3) |
|---|---|---|
| The computation | the quantized network, **including the quantization** of the float input and weights to 8 bits | the fixed-point graph; the conversion of the floats to fixed point is outside the proof |
| The model | committed: the verifier holds a 32-byte root and the architecture, not the weights | the verifier takes the preprocessed commitment from the proof |
| Input and output | the float input is public, the output is part of the proof and bound to it | not bound as public values by the verifier |
| Parameters | blow-up 4, 64 queries, 16 bits of proof of work | stwo's defaults: 3 queries |
| Operations | fully connected layers, ReLU, sigmoid, tanh, swish, gelu, leaky ReLU, softmax (tables) | a general tensor graph: add, mul, recip, sqrt, sin, exp2, log2, max, sum, comparisons |

So LuminAIR is the more general and the more precise framework, and tt-zkml the faster and smaller-in-memory prover of one family of
networks, with a statement that covers more of the path from floats to output.

## Limits of this comparison

- One machine, one card; the host was not idle at the start of the sweep (load average 3). The three repetitions agree within a few
  percent for the proving times; the small verification times of LuminAIR at its default parameters scatter (0.2 to 12 ms).
- Only fully connected layers with ReLU and a softmax at the end: the family both support directly. No convolution, no bias, no other
  activation. The weights are random; trained networks were not measured.
- LuminAIR's range ended at the memory of this container (31 GiB), not at a limit of LuminAIR itself: on a machine with more memory it
  goes further, at the times its growth suggests.
- The proving time of tt-zkml includes rebuilding the witness on the CPU from the floats and the execution trace (the trace itself is
  read back by the forward pass); LuminAIR's does not include its execution, which builds its trace (reported separately). LuminAIR's circuit settings (`gen_circuit_settings`) and tt-zkml's model
  commitment are one-time costs and are in `setup_ms` of the raw file, not in the tables.
- `luminair-bench/src/prove_with.rs` and `verify_with.rs` are copies of LuminAIR code (MIT) and have to follow it if the revision changes.
