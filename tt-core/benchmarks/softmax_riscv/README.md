# softmax_riscv

The integer softmax of `execute_network` (`softmax_band` in `act_lut.hpp`) is a byte loop on a baby RISC-V with one division per element.
This benchmark runs that loop and six other ways on the bytes of a layer, on one core, and compares every output byte with
`zkml::activation::softmax_row` (the definition the circuit proves). The two best ways are in the operation since 2026-12-04
(`softmax_band`: `recip_words` below 128 features, `hist_recip` from 128 on); the table at the end is what that did to whole networks.

`zkml_softmax_riscv_bench <variant 0..6|all> <M> <N> <gauss|uniform|relu|flat> <e> <reps>`; `run.sh` is the sweep, `results/softmax.txt`
its output (every run: 0 bytes differ).

| variant | what |
|---|---|
| loop | the operation's: three passes, a division per element |
| memo, memo_words | the result of a byte value kept per row (a division per distinct value); bytes or words |
| hist, hist_words | one pass counts the byte values, the maximum, the sum and the results come from the 256 counts, one pass replaces the bytes |
| recip_words | three passes, a word at a time, the table of exp in local memory, the division replaced by a multiplication with the reciprocal of 2 S and an exact correction |
| hist_recip | hist_words with the local table and the reciprocal |

ns per element (Blackhole, data-movement RISC-V, M = 128, values normally distributed up to 127, 2026-12-04):

| N | loop | recip_words | hist_recip | best | gain |
|---|---|---|---|---|---|
| 32 | 80.2 | 55.9 | 134.2 | 55.9 | 1.4x |
| 64 | 79.5 | 54.9 | 82.0 | 54.9 | 1.4x |
| 128 | 79.1 | 54.3 | 52.6 | 52.6 | 1.5x |
| 256 | 78.9 | 54.1 | 35.5 | 35.5 | 2.2x |
| 512 | 78.9 | 53.9 | 25.4 | 25.4 | 3.1x |
| 1024 | 79.0 | 53.9 | 19.8 | 19.8 | 4.0x |

* The division is not most of the cost: without it (recip_words) the loop still takes 54 of 79 ns. The core runs about one instruction per
  cycle, and three passes over sign-magnitude bytes are about 70 instructions per element.
* The histogram wins from about 128 features on: two simple passes (about 17 ns per element together) and a fixed cost per row (about
  3.3 us for the scans of the 256 counts, and 17 ns per distinct value). Below that the three passes with the reciprocal are better.
* The distribution matters little: ReLU-like data (half zeros) 22 ns at N = 512, uniform (221 distinct values per row) 28 ns.
* The loop of the operation was measured at about 59 to 62 ns per element inside the operation (pack RISC-V); here it is 79 ns. The
  ratios should carry over, the absolute numbers are those of this kernel.

In the operation (bf16, `zkml_nn_deep_bench dev`, median of 10; "best CPU" from benchmarks/nn_network_deep):

| Network | grid | before | after | best CPU |
|---|---|---|---|---|
| 128 x 512, 16 layers, last softmax | 1 x 1 | 5987 us | 3274 us | 564 us |
| 128 x 512, 16 layers, last softmax | 4 x 16 | 1218 us | 536 us | 564 us |
| 128 x 512, 200 layers, last softmax | 4 x 16 | 3207 us | 2388 us | 8429 us |
| 128 x 512, 200 layers, a softmax every 8 | 4 x 16 | 28.7 ms | 11.6 ms | 8.9 ms |
| 128 x 512, 200 layers, a softmax every 8 | 1 x 1 | 177.6 ms | 108.4 ms | 8.9 ms |
| 512 x 512, 200 layers, a softmax every 8 | 8 x 8 | 58.8 ms | 23.7 ms | 16.0 ms |
| 128 x 1024, 32 layers, a softmax every 8 | 4 x 16 | 11.0 ms | 3.6 ms | - |
| 128 x 128, 200 layers, a softmax every 8 | 4 x 4 | 8.4 ms | 6.6 ms | - |
| 128 x 64, 16 layers, last softmax | 1 x 1 | 626 us | 463 us | - |
| 128 x 64, 200 layers, a softmax every 8 | 4 x 2 | 5.0 ms | 3.8 ms | - |

One softmax of 128 x 512 on 4 x 16 went from about 920 us to about 240 us. The compute kernel is about 1.2 KB smaller (no division
loop per element), so the deepest network (584 layers) has more room in the kernel-config buffer than before, not less.
