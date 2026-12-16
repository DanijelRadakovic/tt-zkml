# Deep networks: the best CPU setup against `execute_network` on a grid of cores

`benchmarks/nn_network_multicore` measured the multi-core operation against a CPU that was shared with other tenants and had no AVX-512;
its CPU numbers are pessimistic for the CPU. This benchmark repeats the comparison on a quiet host with AVX-512 VNNI, and extends it to
what that benchmark could not run: networks of 200 layers, layers of different widths, and every activation on the CPU side too.

```bash
cmake --preset default && cmake --build .build/default --target zkml_nn_deep_bench   # only on a host with AVX-512 F, BW, VNNI, VBMI
TT_METAL_HOME=... benchmarks/nn_network_deep/run.sh                                   # the sweep, about 25 minutes
python3 -I benchmarks/nn_network_deep/summarize.py benchmarks/nn_network_deep/results > benchmarks/nn_network_deep/results/deep.md
.build/default/zkml_nn_deep_bench cpu 8 128 512 200 relu 10                 # threads M widths L act reps
.build/default/zkml_nn_deep_bench dev bf16 128 1024,512,256,512 200 gelu auto 10
.build/default/zkml_nn_deep_bench check bf16 128 512,256 200 mix auto       # CPU against device, bit for bit
```

`widths` is a comma list that repeats: x is `M x widths[0]`, layer `l` is `widths[l % n] x widths[(l + 1) % n]`. `act` is one of `relu`,
`none`, `sigmoid`, `tanh`, `swish`, `gelu`, `leaky` (on every layer but the last), `softmax` (ReLU, the last layer a softmax), `mix` (ReLU,
sigmoid, softmax, swish, leaky ReLU, tanh, none, gelu in turn, the last layer a softmax).

## What is compared

- **The same job, bit for bit.** x and every weight tensor quantized per tensor to 8 bits on every call, an exact int8 matmul, the scaler of
  the requantization, the requantization, the activation. `check` compares the CPU network with the device on every output byte, every
  accumulator of every layer and every scaler; `results/check.txt` has it for every network of the sweep: **40 of 40 with 0 differences**.
- **The CPU** (`bench.cpp`): AVX-512. The matmul is VNNI `vpdpbusd` (four u8 x s8 products per int32 lane; the activations are kept as
  value + 128 and the term `128 * sum w` is subtracted per column), 4 rows x 32 columns per task on a thread pool; quantization and
  requantization 16 lanes at a time; a table activation is a 255-entry byte lookup, 64 bytes at a time (VBMI); the softmax per row with one
  division per distinct distance to the maximum. It is 1.6 to 2.8 times faster than the AVX2 network of `nn_network_multicore` on the same
  host. Threads 1, 2, 4, 8, 16 on 8 cores / 16 threads; the best is reported.
- **The device:** one `execute_network` call until the device has finished (results stay on the device), bf16, on one core (`1x1`) and on the
  grid the operation chooses. The device also writes every accumulator to DRAM (the trace); the CPU keeps none.
- Times are medians of up to 10 runs after two warm-up runs. The host was otherwise idle (median and minimum agree within a few percent).

## Results (`results/deep.md` has every row and the CPU by thread count)

Machine: AMD Ryzen 7 9700X (8 cores, 16 threads, AVX-512 VNNI). Device: Blackhole p100a, up to 110 cores.

The two tables below are from the first run of the sweep, before the scaler of a ReLU layer was changed (see the end). `results/deep.md` and
`results/check.txt` are from the run after it: every time is within a few percent of the table (run-to-run noise), except that one core with
ReLU is 2 to 3 % slower (128 x 512: 3915 us against 3810 us at 32 layers, 24.1 ms against 23.6 ms at 200), which is the one more SFPU
instruction of the scaler sweep; on a grid there is no visible difference (358 us against 359 us).

Up to 32 layers (the networks of `nn_network_multicore/results/op.md`, re-measured), ReLU:

| M x width | layers | best CPU (threads) | one core | grid (cores) | on the grid | grid vs one core | grid vs best CPU | vs CPU on the earlier host |
|---|---|---|---|---|---|---|---|---|
| 64 x 64 | 4 | 6 us (1) | 43 us | 1 x 1 | 44 us | 1.0x | 0.1x | 0.4x |
| 128 x 128 | 8 | 36 us (8) | 120 us | 2 x 4 (8) | 72 us | 1.7x | 0.5x | 2.1x |
| 128 x 256 | 16 | 155 us (8) | 594 us | 2 x 8 (16) | 144 us | 4.1x | 1.1x | 4.0x |
| 128 x 512 | 32 | 1143 us (8) | 3810 us | 4 x 16 (64) | 359 us | 10.6x | 3.2x | 10.6x |
| 256 x 512 | 32 | 1846 us (8) | does not fit | 4 x 16 (64) | 492 us | - | 3.8x | 11.4x |
| 512 x 512 | 32 | 3106 us (4) | does not fit | 8 x 8 (64) | 647 us | - | 4.8x | 14.3x |
| 128 x 1024 | 32 | 5429 us (16) | does not fit | 4 x 16 (64) | 970 us | - | 5.6x | 13.5x |
| 512 x 1024 | 32 | 9688 us (16) | does not fit | 4 x 16 (64) | 1591 us | - | 6.1x | 18.8x |

200 layers:

| M x widths | activation | MACs | best CPU (threads) | one core | grid (cores) | on the grid | grid vs one core | grid vs best CPU |
|---|---|---|---|---|---|---|---|---|
| 128 x 128 | relu | 0.4 G | 757 us (4) | 2376 us | 2 x 4 (8) | 967 us | 2.5x | 0.8x |
| 128 x 256 | relu | 1.7 G | 2237 us (4) | 7008 us | 4 x 8 (32) | 1377 us | 5.1x | 1.6x |
| 128 x 512 | relu | 6.7 G | 8430 us (8) | 23.6 ms | 4 x 16 (64) | 2148 us | 11.0x | 3.9x |
| 512 x 512 | relu | 26.8 G | 15.5 ms (8) | does not fit | 8 x 8 (64) | 3733 us | - | 4.1x |
| 128 x 1024 | relu | 26.8 G | 33.9 ms (16) | does not fit | 4 x 16 (64) | 5893 us | - | 5.8x |
| 512 x 1024 | relu | 107.4 G | 65.3 ms (16) | does not fit | 4 x 16 (64) | 9048 us | - | 7.2x |
| 352 x 320 | relu | 7.2 G | 5990 us (4) | 20.8 ms | 11 x 10 (110) | 2046 us | 10.2x | 2.9x |
| 128 x 512,256 | relu | 3.4 G | 5003 us (4) | 12.8 ms | 4 x 8 (32) | 1652 us | 7.8x | 3.0x |
| 256 x 512,128 | relu | 3.4 G | 3202 us (4) | 11.9 ms | 4 x 4 (16) | 2115 us | 5.6x | 1.5x |
| 128 x 1024,512,256,512 | relu | 8.4 G | 10.8 ms (8) | does not fit | 4 x 8 (32) | 3303 us | - | 3.3x |
| 512 x 1024,256 | relu | 26.8 G | 15.8 ms (8) | does not fit | 8 x 8 (64) | 4050 us | - | 3.9x |
| 128 x 512 | sigmoid / tanh / swish / gelu / leaky | 6.7 G | 8.4 to 8.8 ms | 104 ms | 4 x 16 (64) | 3.2 to 3.4 ms | 30 to 32x | 2.4 to 2.6x |
| 128 x 512 | softmax (last layer) | 6.7 G | 8429 us (8) | 27.7 ms | 4 x 16 (64) | 3162 us | 8.7x | 2.7x |
| 128 x 512 | mix (a softmax every 8 layers) | 6.7 G | 8851 us (16) | 177.5 ms | 4 x 16 (64) | 28.9 ms | 6.2x | 0.3x |
| 512 x 512 | gelu | 26.8 G | 15.4 ms (8) | does not fit | 8 x 8 (64) | 8685 us | - | 1.8x |
| 512 x 512 | mix | 26.8 G | 16.0 ms (8) | does not fit | 8 x 8 (64) | 58.8 ms | - | 0.3x |

What the numbers say:

- **The earlier CPU numbers were pessimistic by a factor of about 3 to 5.** On a quiet AVX-512 VNNI host the CPU reaches 0.8 to 1.8 GMAC/s
  for the whole job; the grid's advantage for the 32-layer ReLU networks is 3.2x to 6.1x from width 512 up, not 10x to 19x. At 128 x 256 the
  two are equal, and below that the CPU wins (a whole 64 x 64 network takes the CPU 6 us; a device call costs about 40 us before it computes).
- **The device numbers themselves are reproduced** (128 x 512, 32 layers: 359 us here against 455 us; the host part of a call is cheaper on
  this machine), and one core against the grid is unchanged: about 10x on 64 cores.
- **Depth changes little.** 200 layers cost what 32 layers cost per layer (128 x 512 on 64 cores: 10.7 us per layer at 200 layers, 11.2 at
  32), and the ratio to the CPU is the same or slightly better (3.9x against 3.2x).
- **The advantage grows with the size of the layers**: 0.8x at 128 x 128, 1.6x at 128 x 256, 3.9x at 128 x 512, 7.2x at 512 x 1024. A CPU
  thread pool is close to its best at 4 to 8 threads on this machine; 16 threads help only at width 1024.
- **Layers of changing widths** run on the grid that the narrowest layer allows (the grid columns divide the tile columns of every layer), so
  they gain less: 1.5x to 5.5x.
- **Table activations cost the device more than the CPU.** A table activation is one vector lookup per 64 bytes on the CPU (no measurable
  cost), and a byte loop on the pack RISC-V on the device: with sigmoid, tanh, swish, gelu or leaky ReLU the grid is 2.4x to 2.6x faster
  than the CPU instead of 3.9x. On one core such a network takes 104 ms against 24 ms with ReLU.
- **The softmax inside a network is where the device loses**: every core of a grid row computes the softmax of whole rows, one integer
  division per element on a RISC-V. With a softmax every 8 layers (`mix`) the grid takes 29 to 59 ms and the CPU is 3 times faster. A softmax
  only as the last layer costs about 1 ms.

## Two things this benchmark found in the operation

- **The limit of 32 layers was not a limit.** It came from an assumed 256 run-time argument words; tt-metal allows 4096 per kernel on a Tensix
  core. `max_layers` is now 1024 (`network_layout.hpp`): the kernel-config buffer of a core holds 1126 layers in the tightest case measured, 1190 on one core; 1024 layers run on one core and on grids, bit-exact against the CPU for every activation.
- **A wrong result on a grid with layers of different widths (fixed).** With a column split every layer's slice goes through the 8-page ring
  `c_out`, and both the compute kernel and the writer assumed that every layer starts at the beginning of the ring. That holds when all slices
  have 1, 2, 4 or 8 tiles, which is every square network that was tested, and not when the layers have different widths (slices of 1, 2, 1,
  2, ... tiles reach the end of the ring with a block that runs across it) or a slice has 3, 5, 6 ... tiles: the output of the layer after
  the wrap was garbage. Both kernels now carry the position of the ring from layer to layer (`ring_pos`; `quant_pass_rt` takes the page it
  starts at). Regression test: `ExecuteNetwork.GridWithChangingWidthsMatchesOneCore` (fails without the fix).

- **The scaler of a ReLU layer (changed).** Matching the CPU to the device showed that for a ReLU layer the device took the scaler of the
  requantization from `max(0, acc)`, while the Rust witness check and the circuit define it by the raw accumulators (`|acc|`), for every
  activation, and bound every raw accumulator by it. The two differ when the most negative accumulator of a layer needs a smaller scaler than
  the largest positive one (2 of 24 first layers tried here); for such a layer `prove` refused an honest device run. The device now uses
  `|acc|` for every activation (`acc_absmax_face` in `layer_sfpu.hpp`: the sign is always cleared, one more SFPU instruction per step of the
  sweep), and so do the host models of the tests and the CPU networks of the benchmarks. `tt-zkml/lib/tt-zkml/tests/proof.rs` proves device
  runs of ReLU networks with mostly negative accumulators. The price is resolution in exactly those layers: the positive values share the 7
  bits with a range set by the negatives. `DEEP_RELU_POSITIVE=1 ... check` shows the old rule against the device.
