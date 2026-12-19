# conv_view: can a convolution read its windows in place?

`execute_conv_network` builds, for every band of a layer, the matrix of windows (the GATHER: selection matmuls, and until
2026-12-19 a conversion to bytes in the SFPU), and that is most of its time on the device
(`benchmarks/results/vgg16_cpu_vs_device.md`). A 3 x 3 window at one tap is the feature map shifted by a constant number of
positions, so with the map stored ROW-MAJOR (a row per position, its channels in a row, the padding of the image included as
rows of zeros), the activations of a tap are rows of the map itself.

`zkml_conv_view_bench [--passes 300]` runs `out = sum over the 9 taps of X[rows of the tap] @ W_tap` on one core in two ways
(`kernels/compute.cpp`) and compares every output with the integers of the host:

- **gathered**: the matrix of windows as tiles, made on the host; the products are the int8 matmuls of the operation
  (this is the operation WITHOUT the cost of its gather);
- **view**: the row-major map; unpacker 1 reads the activation tile of (tile row, tap, channel tile) in place, in its
  tileize mode (16 datums of a row, then on by the bytes of a row: `UNPACR`, `DiscontiguousInputRows`, in the ISA
  documentation), a face per `UNPACR`, as tt-llk's `_llk_unpack_tilize_` does it for unpacker 0. The weights are tiles.

## Result (2026-12-19, Blackhole p150b, HiFi4, int32 accumulators)

`results/view.md`. Every output is exact in both modes, on maps of 32 to 512 channels and 1 to 4 tile rows, and a product
costs the same in both: about 50 ns, the time of the int8 matmul of two tiles. Reading a window in place is free next to
the matmul (the unpacker works while the matrix unit multiplies).

So a convolution needs no matrix of windows. What the operation would need to use this (not built):

- the store of a feature map row-major with its padding (today: tiles; the packer has an untilize mode);
- the rows of an output that fall on the padding set to zero (the output row of padded position `i` is the window whose
  top left corner is `i`; written `pw + 1` rows on, the rows that are not outputs land exactly on padding positions);
- the pooling and the layer behind the convolutions reading that layout; stride 1 only as it is here.

## On a grid of cores (`zkml_conv_view_grid_bench`, `grid.cpp`, `results/grid.md`)

One layer on R x C cores: a grid row has a slice of the output rows (positions), a grid column a slice of the output
channels; every core fetches its rows of the map and the weights of its columns from DRAM and writes its accumulators to
DRAM. Layers of VGG16 at 160 x 160, 2 to 108 cores of the 110 of the card, every output exact.

- One core does a layer of 0.94 G multiply-adds in 1.5 ms: about 600 G per second, the rate of the matmul itself.
- Rows and columns are worth the same: 4 x 1, 2 x 2 and 1 x 4 cores take the same time.
- 16 cores: 0.12 to 0.14 ms a layer (75 to 85 % of 16 times one core). 32 cores: 0.08 to 0.09 ms. Beyond about 60 cores a
  layer of this size no longer gets faster (0.06 to 0.07 ms): what is left is the start of the program and the fetches.
- A layer of 64 channels has two tile columns: with a split of the columns alone (what execute_conv_network has) it can use
  two cores. The rows are what lets it use the card.

Not in the measurement: what a network needs between two layers (the scaler agreed by the cores, the requantization, the
store of the next map), and pieces larger than the memory of a core (512 -> 512 needs at least 2 grid columns here).
