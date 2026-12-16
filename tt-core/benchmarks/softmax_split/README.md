# softmax_split

One softmax layer on a grid of R x C cores, two ways. `full`: as `execute_network` does it, every core of a grid row has the complete rows
and computes the softmax of all of them. `split` ("option B"): every core computes only its slice of the rows; the cores of a grid row agree
on the largest value of every row and then on its sum, in two rounds through slots in L1 that the other cores write (one slot per sender,
recognised by a tag). Two data-movement kernels per core stand for the pack RISC-V of the compute kernel (`kernels/worker.cpp`) and for the
writer (`kernels/writer.cpp`), with the hand-off through circular buffers that the operation would have. Not part of the operation.

`zkml_softmax_split_bench <full|split> <M> <N> <RxC> <gauss|uniform|relu> <e> <iterations>`; `run.sh` is the sweep, `results/split.txt`
its output. Every run is compared with `zkml::activation::softmax_row`: 0 bytes differ.

Time of one softmax layer (the slowest core), Blackhole, 2026-12-04:

| M x N | grid | full | split | of that waiting for the others | |
|---|---|---|---|---|---|
| 128 x 512 | 4 x 16 | 421 us | 74 us | 2.4 us | 5.7x |
| 128 x 512 | 4 x 8 | 421 us | 126 us | 1.5 us | 3.3x |
| 128 x 512 | 4 x 4 | 421 us | 239 us | 1.1 us | 1.8x |
| 128 x 512 | 4 x 2 | 421 us | 468 us | 0.9 us | 0.9x |
| 128 x 512 | 2 x 16 | 840 us | 146 us | 2.4 us | 5.8x |
| 128 x 512 | 1 x 16 | 1680 us | 289 us | 2.6 us | 5.8x |
| 128 x 1024 | 4 x 16 | 654 us | 132 us | 2.5 us | 5.0x |
| 128 x 256 | 4 x 8 | 295 us | 68 us | 1.4 us | 4.3x |
| 128 x 128 | 4 x 4 | 219 us | 65 us | 0.9 us | 3.4x |
| 128 x 64 | 4 x 2 | 105 us | 64 us | 0.7 us | 1.6x |
| 512 x 512 | 8 x 8 | 842 us | 250 us | 1.6 us | 3.4x |
| 512 x 1024 | 4 x 16 | 2616 us | 520 us | 2.8 us | 5.0x |
| 352 x 320 | 11 x 10 | 328 us | 70 us | 1.6 us | 4.7x |

* The two rounds cost 1 to 3 us together. The gain is the smaller amount of work per core.
* The split works on a slice with three passes per row (57 ns per element here); the complete rows use the histogram (26 ns at 512
  features). So the split pays from about 4 grid columns on, and loses with 2.
* These kernels run on a data-movement RISC-V, where the same code is slower than on the pack RISC-V of the operation: `full` for
  128 x 512 on 4 x 16 is 421 us here and about 330 us in the operation. The ratios should carry over, not the absolute numbers.

In the operation since 2026-12-04 (`softmax_split` in `act_lut.hpp`, the writer, `multi_core_layout.hpp`). Measured there (bf16, median of
10, the grid as given): 128 x 512 with a last softmax, 16 layers, on 4 x 16: 536 us -> 265 us (best CPU 564 us); 200 layers with a softmax
every 8: 11.6 ms -> 4.4 ms (best CPU 8.9 ms); 512 x 512 on 8 x 8, the same network: 23.7 ms -> 11.5 ms (best CPU 16.0 ms). One softmax
layer of 128 x 512 on 4 x 16: about 330 us -> about 80 us.

## Option 3: the split with the counts of a row kept between the rounds (`splith`)

The split works on a slice with three passes per row because the table of results per row (the histogram) needs the row's sum, which is
only known after round 2. `splith` counts the byte values of a row once, in the first step, and keeps the 256 counts of every row in L1
(512 bytes per row of the core, 16 KB per tile row) for the two later steps. `run_h.sh` is the sweep, `results/splith.txt` its output
(every run: 0 bytes differ). Time of one softmax layer, M = 128, 2026-12-05:

| features | grid | features of a slice | full | split | splith |
|---|---|---|---|---|---|
| 1024 | 4 x 2 | 512 | 642 us | 874 us | **516 us** |
| 1024 | 4 x 4 | 256 | 642 us | 442 us | **382 us** |
| 1024 | 4 x 8 | 128 | 642 us | **228 us** | 295 us |
| 1024 | 4 x 16 | 64 | 642 us | **125 us** | 239 us |
| 768 | 4 x 2 | 384 | 528 us | 658 us | **451 us** |
| 768 | 4 x 3 | 256 | 528 us | 441 us | **381 us** |
| 512 | 4 x 2 | 256 | 411 us | 441 us | **379 us** |
| 512 | 4 x 4 | 128 | 411 us | **225 us** | 292 us |
| 512 | 4 x 16 | 32 | 411 us | **71 us** | 197 us |
| 256 | 4 x 2 | 128 | 285 us | **223 us** | 290 us |
| 128 | 4 x 2 | 64 | 208 us | **114 us** | 228 us |

* `splith` is about 21 ns per element and 5 us per row (the counts moved to L1 and read twice); the split is 53 to 69 ns per element and
  nothing per row. They cross between 128 and 256 features per slice.
* With `splith` for slices of 256 features and more and the split below, no grid in the sweep is slower than the complete rows: the two
  columns that the split made 16 to 31 % slower (audit round 8) become 8 to 20 % faster.

In the operation since 2026-12-05 for slices of 256 features and more (`smx_counts_tiles = 8` in `multi_core_layout.hpp`;
`softmax_count_row` and friends in `act_lut.hpp`; the counts are in `c_smx` when they fit L1). Measured there: 128 x (512, 64, 1024),
last layer softmax, on 4 x 2: 697 us -> 459 us, and the operation now chooses 4 x 2 instead of 4 x 1 (587 us -> 462 us); 256 rows on
8 x 2: 701 us -> 415 us; a softmax of 768 features on 4 x 3: 372 us -> 343 us; 20 layers with a last softmax of 1024 on 4 x 2: 1240 us ->
1003 us. Grids with narrow slices are unchanged.
