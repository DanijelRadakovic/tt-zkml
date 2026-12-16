# The chained network on all CPU threads with SIMD, against the device (`execute_network`)

The CPU side of the multi-core device work: the same job as `zkml::prim::execute_network` (x and every weight quantized per tensor to 8
bits, exact int8 matmul into int32, ReLU, per-tensor requantization), bit for bit, with every stage vectorized by hand (AVX2) on a thread
pool. It is the number a multi-core device program has to beat. `benchmarks/nn_network` has the plain C++ and the AVX-512 VNNI variants;
this one runs on a host without AVX-512 and vectorizes the quantization and the requantization too, not only the matmul.

```bash
cmake --preset default && cmake --build .build/default --target zkml_nn_network_multicore_bench
.build/default/zkml_nn_network_multicore_bench simdcheck                 # AVX2 against scalar C++, no device
TT_METAL_HOME=... benchmarks/nn_network_multicore/run_all.sh             # sweep: results/net.txt, net.md, check.txt (about 15 min)
CPUONLY=1 TT_METAL_HOME=... benchmarks/nn_network_multicore/run_all.sh   # re-measure the CPU rows, keep the device rows
.build/default/zkml_nn_network_multicore_bench cpusimd 12 128 512 8 20   # threads M W L reps
.build/default/zkml_nn_network_multicore_bench device bf16 128 512 8 20
```

## How the AVX2 network works

- **Matmul.** AVX2 has no int8 dot product that is exact for two signed operands (`vpmaddubsw` saturates), so the operands are int16 and
  `vpmaddwd` is used: 16 products, neighbours added into 8 int32 lanes, exact. The lanes are 8 output columns and the two products of a
  lane are two consecutive `k`. The weights are quantized straight into that layout (`[block of 8 columns][k / 2][column][k % 2]`), a task
  is 4 rows x 16 columns (8 accumulators), and the tasks are split over the threads.
- **Quantization** (16 floats per step) and **requantization** (8 accumulators per step, round half to even in 32-bit lanes) are
  vectorized as well. On one thread the whole network is 4.6 to 6.5 times faster than the scalar C++ of `benchmarks/nn_network`.
- **Correctness** (`results/check.txt`): identical to the scalar network on 12 cases (shapes up to 160 x 320, up to 32 layers, 1 to 24
  threads, and three sparse cases built by hand for the requantization branches random data never reaches: a left shift, a negative
  sign-magnitude byte, an all-zero accumulator), and 0 differences against the device on 3 shapes (bytes, accumulators, scalers).

## Baseline: one Tensix core against the CPU

Machine: AMD EPYC 7352 (Zen 2, AVX2, no AVX-512), 24 usable CPUs. Device: one Blackhole core, bf16 input, weights quantized on every call
(as on the CPU). Times are microseconds for the whole network; device = wall time of one `execute_network` call (median of 20). **CPU
times are the minimum of 30 runs, not the median**, because the host was shared while this was measured (see the caveat below).

| M x W | L | MACs | C++ 1 thread | AVX2 1 thread | best AVX2 (threads) | device, 1 core | device vs best AVX2 |
|---|---|---|---|---|---|---|---|
| 32 x 64 | 2 | 0.3 M | 75 | 13 | 13 (1) | 122 | 9.3x slower |
| 32 x 64 | 8 | 1.0 M | 278 | 48 | 48 (1) | 121 | 2.5x slower |
| 32 x 64 | 32 | 4.2 M | 1085 | 188 | 188 (1) | 199 | 1.1x slower |
| 32 x 128 | 2 | 1.0 M | 253 | 39 | 39 (1) | 116 | 3.0x slower |
| 32 x 128 | 8 | 4.2 M | 943 | 156 | 156 (1) | 120 | 1.3x faster |
| 32 x 128 | 32 | 16.8 M | 3766 | 634 | 634 (1) | 313 | 2.0x faster |
| 32 x 256 | 2 | 4.2 M | 961 | 150 | 150 (1) | 121 | 1.2x faster |
| 32 x 256 | 8 | 16.8 M | 3711 | 595 | 566 (6) | 228 | 2.5x faster |
| 32 x 256 | 32 | 67.1 M | 14630 | 2372 | 1509 (6) | 734 | 2.1x faster |
| 32 x 512 | 2 | 16.8 M | 3705 | 615 | 205 (12) | 241 | 1.2x slower |
| 32 x 512 | 8 | 67.1 M | 14336 | 2458 | 812 (12) | 618 | 1.3x faster |
| 32 x 512 | 32 | 268.4 M | 57525 | 10805 | 3509 (12) | 2283 | 1.5x faster |
| 128 x 64 | 2 | 1.0 M | 201 | 36 | 36 (1) | 90 | 2.5x slower |
| 128 x 64 | 8 | 4.2 M | 761 | 136 | 136 (1) | 133 | 1.0x faster |
| 128 x 64 | 32 | 16.8 M | 2900 | 553 | 553 (1) | 271 | 2.0x faster |
| 128 x 128 | 2 | 4.2 M | 626 | 121 | 107 (6) | 112 | 1.0x slower |
| 128 x 128 | 8 | 16.8 M | 2533 | 471 | 405 (6) | 198 | 2.0x faster |
| 128 x 128 | 32 | 67.1 M | 9477 | 1859 | 1046 (6) | 485 | 2.2x faster |
| 128 x 256 | 2 | 16.8 M | 2294 | 461 | 280 (6) | 163 | 1.7x faster |
| 128 x 256 | 8 | 67.1 M | 8847 | 1802 | 723 (6) | 383 | 1.9x faster |
| 128 x 256 | 32 | 268.4 M | 34935 | 7305 | 2135 (12) | 1240 | 1.7x faster |
| 128 x 512 | 2 | 67.1 M | 8286 | 1751 | 578 (6) | 333 | 1.7x faster |
| 128 x 512 | 8 | 268.4 M | 33233 | 7061 | 2038 (12) | 1059 | 1.9x faster |
| 128 x 512 | 32 | 1073.7 M | 132006 | 28930 | 6035 (12) | 3929 | 1.5x faster |

- The device is slower for the small networks, where the host cost of a call (about 90 to 120 us wall for the smallest ones) is more than
  the CPU needs for the whole network: 9.3x slower at 32 x 64, 2 layers.
- One Tensix core is faster than the best the CPU did for 17 of the 24 networks, by 1.0 to 2.5 times. The 7 where it is slower are the
  2-layer networks up to width 128, 32 x 512 with 2 layers, and all of 32 x 64.
- The largest network here (128 x 512, 32 layers, 1074 M MACs) takes 3.9 ms on one core against 6.0 ms on the CPU.

**Caveat on the CPU numbers.** The host had a load average of about 50 from other tenants during the run, and the 24 usable CPUs are the
second hardware threads of cores whose first threads were busy. The one-thread numbers are stable (median and minimum within about 4 %); the
multi-thread numbers are not: three repeats of the same 12-thread run gave 3.8, 5.0 and 5.1 ms, and 24 threads were often slower than 6.
The minimum is the closest available to an undisturbed CPU, and it is still pessimistic for the CPU. **Re-run `CPUONLY=1` on a quiet
machine before quoting a CPU number**; on a CPU with AVX-512 VNNI use the `cpuvnni` rows of `benchmarks/nn_network` as well. Full tables with
median and minimum for every thread count: `results/net.md`.

## What limits the single-core program

Checked while preparing the multi-core version:

- **Not the kernel text.** The compute kernel loops over the layers with the layer sizes as run-time arguments, so the code does not grow
  with the depth: 9.5 + 12.5 + 17.0 KB for the three compute RISC-Vs, 1.1 KB the reader, 2.5 KB the writer, about 43 KB in all.
- **The number of layers is capped at 32** by the run-time arguments of the compute kernel (1 + 7 per layer, at most 256 words).
- **The data is the limit.** The circular buffers have 1,460,288 B of L1. One core holds x, one layer of weights (float and quantized),
  one accumulator and two activation buffers, for bf16 about `3 W^2 + 8 M W` bytes: at M = 128 the largest square layer is W = 512
  (640 needs 1.92 MB), and fp32 input does not fit at W = 512 (2.0 MB).
- **Where the time goes** (`benchmarks/nn_network/results/stages/`, per layer at 128 x 512): quantizing the weights 49.9 us, matmul
  57.2 us, requantization 24.7 us; reader and writer never hold the compute kernel up.

## NoC and DRAM (`benchmarks/noc_bench/results/noc.txt`, measured for this work; 1350 MHz, 1 cycle = 0.74 ns)

- One-way write to another core: 89 cycles to the next core in the same row on NoC 0, 94 to the next in the same column, about 4 to 10
  cycles per further hop, up to about 330 cycles (0.24 us) for the farthest core. Each NoC is one-directional: against its direction a
  transfer wraps around (200+ cycles), which the other NoC avoids.
- A 4 KB transfer to another core and its acknowledgement: 240 to 394 cycles (0.18 to 0.29 us).
- DRAM reads, tensor interleaved over the 8 banks, 16 reads in flight: 59 GB/s for one core, 39 GB/s per core with 8 cores reading,
  25 with 16, 15 with 32; the total saturates near 400 GB/s. With everything in one bank the total is 63 GB/s.

A layer takes tens to hundreds of microseconds, so moving data between cores is cheap next to computing, and which cores are used is a
second-order effect. What matters is which stages the split parallelizes.

## The network on several Tensix cores (`mc`, `mc_program.hpp`, `kernels/mc_*.cpp`)

The three splits are built here, as one benchmark program on a grid of R x C cores: the grid row selects a slice of the batch (tile
rows), the grid column a slice of the output columns of every layer (tile columns). `1 x C` is the column split, `R x 1` the batch split,
`R x C` both, `1 x 1` one core. It is not part of the `execute_network` operation yet. It supports ReLU / no activation and K <= 1024.

```bash
.build/default/zkml_nn_network_multicore_bench mc      bf16 128 512 32 4 16 10   # dtype M width L R C reps
.build/default/zkml_nn_network_multicore_bench mccheck fp32 128 512 6 4 16       # against the SIMD network (fp32) or execute_network (bf16)
TT_METAL_HOME=... benchmarks/nn_network_multicore/run_mc.sh                      # sweep: results/mc_check.txt, mc.txt (about an hour)
python3 benchmarks/nn_network_multicore/summarize_mc.py results/mc.txt > results/mc.md
```

How it works (details in the kernels):

- **Agreement.** A scaler computed from a slice is only local. Compute pushes it to the writer, the writer exchanges it with the cores
  of its group over the NoC (a mailbox in L1, the same address on every core), takes the minimum and hands the global scaler back as a
  tile; compute loads it into LReg7. The weights are agreed among the cores of a grid row, the requantization among the row and then the
  column, x among the column.
- **Exchange.** With a column split the writer writes the requantized bytes of the core's slice into the next activation buffer of
  every core of the grid row. The activation tiles are column-major, so a slice is one contiguous block.
- **Correct** (`results/mc_check.txt`): 0 differences in output bytes, accumulators and scalers on 13 cases, up to 64 cores and 40
  layers, against the SIMD CPU network and against `execute_network` on one core.

Results (`results/mc.md` has every grid; bf16, wall time of one run, median of 10; CPU = best minimum over 1 / 12 / 24 threads):

| M x width | layers | MACs | best CPU | one core | best column split | best batch split | best of both | vs one core | vs CPU |
|---|---|---|---|---|---|---|---|---|---|
| 128 x 256 | 64 | 537 M | 3.46 ms | 2227 us | 671 us (1 x 8) | 1256 us (4 x 1) | 382 us (4 x 8) | 5.8x | 9.0x |
| 128 x 512 | 32 | 1074 M | 4.95 ms | 3863 us | 562 us (1 x 16) | 2204 us (4 x 1) | 316 us (4 x 16) | 12.2x | 15.6x |
| 128 x 512 | 64 | 2147 M | 9.30 ms | 7633 us | 1063 us (1 x 16) | 4424 us (4 x 1) | 588 us (4 x 16) | 13.0x | 15.8x |
| 128 x 1024 | 64 | 8590 M | 32.5 ms | does not fit | 2359 us (1 x 16) | does not fit | 1581 us (2 x 16) | - | 20.6x |
| 512 x 512 | 64 | 8590 M | 15.7 ms | does not fit | 3269 us (1 x 16) | 5471 us (8 x 1) | 1174 us (8 x 8) | - | 13.4x |
| 512 x 1024 | 64 | 34360 M | 62.8 ms | does not fit | does not fit | does not fit | 2860 us (4 x 16) | - | 22.0x |

- **Depth costs nothing extra**: the time per layer is constant (128 x 512 on 64 cores: 8.4 us per layer on chip at 64 layers), and
  the fixed cost of a call is spread over more layers, so deeper networks gain more.
- **The column split scales, the batch split does not**: at 128 x 512 the column split is 7.2x on 16 cores, the batch split 1.7x on 4,
  because every core of a batch split quantizes all the weights. Together they give 13x on 64 cores.
- **The splits lift the L1 limit**: width 1024 and batch 512 do not fit on one core; 512 x 1024 fits only with both splits.
- **The scaling is not linear.** 128 x 512, per layer on chip: 118 us on one core, 15.6 us on 16 (ideal 7.4), 8.4 us on 64 (ideal
  1.8). The profile of the 1 x 16 run shows where it goes: each core waits about 5 us per layer in the weight agreement for the slowest
  core of the row, and the slow cores are slow in sending their slice (2.4 to 6.9 us, growing along the column of cores): 16 cores each
  writing 4 KB to 16 cores is 1 MB per layer over shared NoC links.
- **Tried, not adopted.** Multicast (`MC_SEND=1`; the writer is on NoC 1, so the rectangle is given from its far corner) is correct but
  4.5 times slower with 16 cores broadcasting at once (72 against 16 us per layer). Sending each write on the NoC of its direction
  (`MC_SEND=2`) gains 7 % for the column split and loses a little with both splits. A second layer of weights in L1 (so the reader is
  a layer ahead) is kept: it gains with both splits.
- The CPU caveat above applies: the host was shared, so the CPU numbers are pessimistic for the CPU.

## The `execute_network` operation on a grid of cores (`op`, `opcheck`, `run_op.sh`)

The program of the section above is now the `MultiCore` program of the operation (`src/device/operations/network_execution/device/`):
`execute_network_multi_core_program.cpp`, `multi_core_plan.hpp`, and the kernels `execute_network_multi_core.cpp`, `multi_core_reader.cpp`,
`multi_core_writer.cpp`. What the operation adds to the benchmark program:

- **It chooses the grid.** `select_program_factory` estimates the run time of one core and of every grid the tensors allow (`estimate_us`,
  fitted to `results/op_fit.txt` and `results/op_fit2.txt`) and takes the fastest. A small network stays on one core. The caller can pass a
  grid (`NetworkGrid{rows, cols}`; `{1, 1}` is one core), and `ZKML_NETWORK_GRID=RxC` sets it for every call that does not name one.
- **Every activation.** The table activations follow the agreed scalers; the softmax is computed after the exchange, on whole rows.
- **Limits.** Layers with K above 1024 run on one core (only the float requantizer on a grid). At most 32 layers, as before.

Results (`results/op.md`, from `./run_op.sh` and `summarize_op.py`; wall time of one call, bf16, ReLU, the CPU is `cpusimd` on its best
thread count):

| M x width | layers | best CPU | one core | chosen grid | on the grid | vs one core | vs CPU |
|---|---|---|---|---|---|---|---|
| 64 x 64 | 4 | 36 us | 85 us | 1 x 1 | 91 us | - | 0.4x |
| 128 x 128 | 8 | 239 us | 163 us | 2 x 4 | 114 us | 1.4x | 2.1x |
| 128 x 256 | 16 | 849 us | 676 us | 2 x 8 | 214 us | 3.2x | 4.0x |
| 128 x 512 | 32 | 4798 us | 3871 us | 4 x 16 | 455 us | 8.5x | 10.6x |
| 256 x 512 | 32 | 6845 us | does not fit | 4 x 16 | 598 us | - | 11.4x |
| 512 x 512 | 32 | 10.91 ms | does not fit | 8 x 8 | 764 us | - | 14.3x |
| 128 x 1024 | 32 | 15.09 ms | does not fit | 4 x 16 | 1114 us | - | 13.5x |
| 512 x 1024 | 32 | 29.41 ms | does not fit | 4 x 16 | 1567 us | - | 18.8x |

All 110 worker cores (M = 352 is 11 tile rows, the widths are 10 or 20 tile columns; 32 layers):

| M x width | best CPU | one core | 11 x 5 (55 cores) | 11 x 10 (110 cores) | 110 cores vs CPU |
|---|---|---|---|---|---|
| 352 x 320 | 3583 us | 3427 us | 482 us | 501 us | 7.1x |
| 352 x 640 | 12.97 ms | does not fit | 1092 us | 1125 us | 11.5x |

110 cores are not faster than 55 for these two: with one tile row and one or two tile columns per core the agreements and the exchange are
what is left. The operation chose 11 x 10 for both, about 3 % slower than 11 x 5.

Table activations (128 x 512, 16 layers, on 4 x 16 cores): sigmoid 8180 us on one core, 382 us on the grid (21x), the same for gelu and
leaky ReLU; a softmax as the last layer 6079 us against 1326 us (4.6x), because every core of a grid row computes the softmax of whole rows.

Bit-exactness (`results/op_check.txt`): 48 comparisons of a grid against one core, 0 differences (every output byte, accumulator and scaler):
every activation on 2 x 1, 1 x 2, 2 x 2 and 4 x 4 cores, fp32 and bf16, up to 110 cores. One more case has no one-core reference (it does
not fit on one core).

## The plan this was built from

Every scaler is per tensor: `2^k` from the absmax of the whole weight tensor, and of the whole accumulator of a layer. Cores that share a
layer therefore have to agree on a global value before they quantize. The scaler is monotone in the absmax, so the global scaler is the
**minimum of the cores' local scalers**: one small value per core and layer, exchanged over the NoC.

| split | what each core holds | parallelizes | limit |
|---|---|---|---|
| batch rows | all of W, a slice of the batch | matmul, requantization | the weight quantization stays on every core: at 128 x 512 at most 2.6x; a 32-row batch (one tile row) cannot be split at all |
| **output columns** | a column slice of W, the whole input activation | weight quantization, matmul, requantization | one tile column per core: 16 cores at W = 512; after each layer every core needs the others' output slices (M x N bytes, 64 KB at 128 x 512) |
| both | a column slice of W, a slice of the batch | everything, on (tile columns) x (tile rows) cores | 64 cores at 128 x 512 |

The column split is the one to build first: it divides all three stages, it also divides the weight and accumulator buffers by the
number of cores (so layers wider than 512 fit), and its extra cost is the exchange of one layer's int8 output between the cores, which
the NoC numbers above put at a few microseconds. Estimate, not a measurement: a 128 x 512 layer takes about 123 us on one core today; on
16 cores the compute part is about 8 us, plus the exchange and the two scaler agreements per layer.

Since then the program has moved into the `execute_network` operation, with the table activations and the softmax (next section).
Still open: K above 1024 (the integer requantizer) and the NoC congestion of the exchange.
