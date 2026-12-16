# cpu_vs_zk: the quantized network on the CPU (AVX-512 VNNI) against tt-zkml on the card

Is the card worth it for the execution? The same quantized network, executed on the CPU with the vector instructions made for
int8 inference and on the Blackhole card. Results: `../results/cpu_vs_zk.md` (from `../results/cpu_vs_zk_raw.txt`).

```bash
cpu_vs_zk/run.sh                                   # everything, about 25 minutes
SUITES=modulus ONLY="FC_3_layers FC_5_layers" cpu_vs_zk/run.sh
```

## What is run

- **The networks**: those of `float_vs_zk/` (the sweep of `../run.sh` with and without a softmax, the trained MNIST networks, the
  two Modulus suites), with the same padding and the same activation bits.
- **The CPU** (`../tt-zkml-bench/src/cpu.rs`, `tt-zkml-bench vnni ...`): the network tt-zkml runs, not a float one. Weights quantized
  once to 7 bits and a sign, activations of 7 (or 10) bits and a sign, int32 accumulators; the matrix products with `VPDPBUSD`
  (7-bit activations, offset to unsigned bytes) or `VPDPWSSD` (10-bit), four outputs at a time, the rows of the batch on the
  threads. The scalers, the rounding, ReLU and the softmax are the library's own code, the one a proof is checked against. With 1
  thread and with all of them (16).
- **tt-zkml**: `Model::forward` on the card, f32 input.
- **The same integers.** Every run compares the CPU's result with the device's trace: the scalers, the accumulators of every
  layer, the output and its exponent. They are equal on every network, so the two are executions of the same thing: the error
  against the float network is the same, and a proof can be made from either (the proof is the same work on the CPU for both, and
  is not run here).

## What is measured

- **Time.** One forward pass from the floats to the output with the accumulators of every layer (what a proof needs): the mean of
  a loop of `POWER_SECS` (4) seconds. The ratio is tt-zkml over the faster of the two CPU runs.
- **Power, in watts.** The CPU: **an estimate**, its busy cores (CPU time over elapsed time) at 11 W each, at most 88 W (the package
  limit of the Ryzen 7 9700X); the container exposes no energy counter. tt-zkml: the chip, read from the cards' sensors during the
  loop (about 77 W whether a network runs or not), plus the host's CPU at the same estimate.

## Limits of the comparison

- The CPU code is written for this benchmark: straightforward VNNI dot products, no cache blocking, no tuning per shape. A tuned
  int8 inference library may be faster on the large layers.
- A network that the card cannot run (padding, memory of a core) runs on the CPU with the same padding all the same.
- One run per network; the machine's 8 cores have 16 threads.
