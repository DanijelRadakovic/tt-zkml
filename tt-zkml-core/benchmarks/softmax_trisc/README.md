# softmax_trisc

The softmax of a layer of `execute_network` runs on the pack RISC-V, on the bytes the packer has just written, while the unpack and the
math RISC-V of the core wait. This benchmark runs the requantization sweep of a softmax layer (`requant_softmax_pass_rt<true>`: float
requantizer, Int8 packer, a band of 32 rows packed before anything is pushed) on one core with the softmax done in five ways, and compares
every output byte with `zkml::activation::softmax_row` (the definition the circuit proves). Nothing here is in the operation.

`zkml_softmax_trisc_bench <variant 0..5|all> <M> <N> <gauss|uniform|relu|flat|neg> <e> <reps>`; `run.sh` is the sweep,
`results/softmax_trisc.txt` its output (every run: 0 bytes differ).

| variant | the softmax of a band |
|---|---|
| none | not computed: what the sweep costs without it (subtracted from the others) |
| pack | the operation's `zkml::act::softmax` on the pack RISC-V |
| split3 | rows 0..10 on the pack, 11..21 on the unpack, 22..31 on the math RISC-V. The pack RISC-V waits for the packer, sends the address of the band to the other two through the hardware mailboxes and waits for a word from each. Every RISC-V has its own copy of the table of exp |
| vmax | the largest value of every row from the vector unit: after the requantization of a block (3 tiles), a sweep of SFPLOAD and SFPSWAP folds the block into 8 lanes per row, stored in DST tile 3 and packed to a page of its own; the pack RISC-V takes the largest of those 8 bytes and does the two remaining passes |
| split3_vmax | both |
| pack_copy | `pack` with the benchmark's copy of the row code (the copy against the original: within 5 %) |

The softmax alone (sweep less `none`), M = 128 rows, values normally distributed up to 127, Blackhole p150b, 2026-12-08. The sweep without
the softmax is 1 to 22 us.

| N | pack us | split3 us | vmax us | split3_vmax us | split3 | vmax | split3_vmax |
|---|---|---|---|---|---|---|---|
| 32 | 166.9 | 61.7 | 157.6 | 57.2 | 2.71x | 1.06x | 2.92x |
| 64 | 350.3 | 126.5 | 306.3 | 111.5 | 2.77x | 1.14x | 3.14x |
| 96 | 521.3 | 188.0 | 452.9 | 164.5 | 2.77x | 1.15x | 3.17x |
| 128 | 805.6 | 268.5 | 771.9 | 267.6 | 3.00x | 1.04x | 3.01x |
| 256 | 1059.5 | 357.8 | 1041.3 | 362.8 | 2.96x | 1.02x | 2.92x |
| 512 | 1462.3 | 500.5 | 1492.2 | 518.8 | 2.92x | 0.98x | 2.82x |
| 1024 | 2272.6 | 756.8 | 2282.9 | 794.9 | 3.00x | 1.00x | 2.86x |

* The row split gives 2.7 to 3.0 times at every width and for every distribution of the values (2.67 to 3.11 over the whole sweep): the
  three RISC-Vs do not slow each other down in L1, and the two mailbox words per band and RISC-V cost nothing that shows.
* The maximum on the vector unit gives 4 to 16 % below 128 features, where it removes one of three passes (the pass is the cheapest of
  the three). From 128 features on the rows are done through the counts of the byte values, where the maximum is a short scan: nothing to
  gain (0.97 to 1.10), and the blocks of 3 tiles instead of 4 cost a little.
* Both together: 2.9 to 3.2 times below 128 features, no better than the split alone above.
* 2000 repetitions of a band (2000 handshakes of the three RISC-Vs), 1024 rows and 512 rows: 0 bytes differ.
* Seen on the way: at exactly 128 features the counts are slower than the three passes on the pack RISC-V (49 ns per element against 42
  at 96 features); the threshold of `softmax_band` (4 tiles) may be one step too low.

Not measured: the size of the three kernels with the softmax code in each (the kernel-config buffer limits the number of layers), the
softmax of a grid (`softmax_split`, where the bytes are in the activation buffer and the writer takes part), and the integer requantizer
(K > 1024).

## In the operation (2026-12-08)

The row split is in `execute_network` (`act_lut.hpp`: `softmax`, `softmax_peer_band` on one core; `softmax_split`, `softmax_split_peer` on a
grid, where each of the three steps of a slice is divided the same way). The maximum on the vector unit is not. Whole networks, bf16,
`zkml_nn_deep_bench dev`, median of 10, the same card before and after (`mix`: every activation in turn, a softmax every 8 layers):

| Network | grid | before | after | |
|---|---|---|---|---|
| 128 x 32, 16 layers, last softmax | 1 x 1 | 238 us | 147 us | 1.62x |
| 128 x 64, 16 layers, last softmax | 1 x 1 | 443 us | 225 us | 1.97x |
| 128 x 256, 16 layers, last softmax | 1 x 1 | 1526 us | 933 us | 1.63x |
| 128 x 512, 16 layers, last softmax | 1 x 1 | 3259 us | 2432 us | 1.34x |
| 128 x 512, 16 layers, last softmax | 4 x 16 | 271 us | 274 us | 0.99x |
| 128 x 512, 200 layers, last softmax | 4 x 16 | 2088 us | 2040 us | 1.02x |
| 128 x (512, 64, 1024), last softmax | 4 x 2 | 421 us | 244 us | 1.72x |
| 128 x 64, 200 layers, mix | 1 x 1 | 15.8 ms | 10.4 ms | 1.52x |
| 128 x 64, 200 layers, mix | 4 x 2 | 2877 us | 2183 us | 1.32x |
| 128 x 128, 200 layers, mix | 1 x 1 | 34.4 ms | 21.8 ms | 1.58x |
| 128 x 128, 200 layers, mix | 4 x 4 | 3094 us | 2395 us | 1.29x |
| 128 x 512, 200 layers, mix | 1 x 1 | 108.6 ms | 86.1 ms | 1.26x |
| 128 x 512, 200 layers, mix | 4 x 16 | 4415 us | 3740 us | 1.18x |
| 512 x 512, 200 layers, mix | 8 x 8 | 11.5 ms | 8.6 ms | 1.33x |
| 128 x 1024, 32 layers, mix | 4 x 16 | 1492 us | 1263 us | 1.18x |

* Nothing where the softmax is a small part of the network (one softmax of 32 features per core on 4 x 16), up to 2 times where it is most
  of it. On one core the other table activations of `mix` (a byte loop on the pack RISC-V) are now the larger part.
* The price is kernel text: the softmax code is in all three compute kernels (about 8 KB), and the text shares the kernel-config buffer
  with the arguments of the layers. With the arguments as they were (24 bytes per layer) a network with a softmax held 846 layers instead
  of 1024. The routines are single copies (`noinline`), a kernel has only the code of its case (one core, a grid row of one core, a split
  row), and a network without a softmax has no softmax code at all; compiling the routines for size gave the space back but also the speed
  (128 x 64: 326 us). So the arguments were packed to 16 bytes per layer (`network_layout.hpp`, `layer_arg`: the compute kernel has one
  word and replays where the tables of a layer are, the reader two, the writer one). At 1024 layers, checked bit for bit against the CPU:
  3184 B left in the tightest case measured (128 x 512 on 4 x 16, every activation), 19.5 KB without a softmax (2.4 KB before all this).

## The table activations too (2026-12-08)

Sigmoid, tanh, swish, gelu and leaky ReLU are a byte lookup on every packed block, until now on the pack RISC-V alone. The three RISC-Vs
now take a third of the bytes of a block each (`apply`, `apply_peer`, `apply_bytes` in `act_lut.hpp`; the same mailbox handshake as the
softmax, the table read from L1 by all three). Whole networks, bf16, median of 10, before and after on the same card (before: with the
softmax split and the packed arguments):

| Network | grid | before | after | |
|---|---|---|---|---|
| 128 x 64, 200 layers, gelu | 1 x 1 | 11.2 ms | 4.6 ms | 2.43x |
| 128 x 64, 200 layers, gelu | 4 x 2 | 2082 us | 1265 us | 1.65x |
| 128 x 128, 200 layers, gelu | 1 x 1 | 22.6 ms | 9.3 ms | 2.42x |
| 128 x 128, 200 layers, gelu | 4 x 4 | 2335 us | 1434 us | 1.63x |
| 128 x 512, 32 layers, gelu | 1 x 1 | 16.5 ms | 8.3 ms | 1.98x |
| 128 x 512, 200 layers, gelu | 4 x 16 | 3296 us | 2626 us | 1.26x |
| 512 x 512, 200 layers, gelu | 8 x 8 | 8467 us | 5174 us | 1.64x |
| 128 x 1024, 32 layers, gelu | 4 x 16 | 1133 us | 918 us | 1.23x |
| 128 x 512, 200 layers, sigmoid / tanh / swish / leaky | 4 x 16 | 3274 to 3414 us | 2567 to 2600 us | 1.28x to 1.33x |
| 128 x 512, 200 layers, relu | 4 x 16 | 1990 us | 2023 us | 0.98x |
| 128 x 64, 200 layers, mix | 1 x 1 | 10.4 ms | 6.3 ms | 1.65x |
| 128 x 128, 200 layers, mix | 4 x 4 | 2391 us | 1860 us | 1.29x |
| 128 x 512, 200 layers, mix | 1 x 1 | 85.9 ms | 52.9 ms | 1.63x |
| 128 x 512, 200 layers, mix | 4 x 16 | 3706 us | 3287 us | 1.13x |
| 512 x 512, 200 layers, mix | 8 x 8 | 8598 us | 6600 us | 1.30x |
| 128 x (1024, 512, 256, 512), 200 layers, mix | 4 x 8 | 5850 us | 4777 us | 1.22x |

Sigmoid and leaky ReLU give the numbers of gelu in every shape (the pass is the same loop). ReLU, which the packer does, is unchanged.
At 1024 layers: 2560 B left in the tightest case measured (128 x 512 on 4 x 16, every activation), 18.7 KB without a softmax.
