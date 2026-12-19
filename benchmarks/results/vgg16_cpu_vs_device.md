# VGG16: the quantized network on the CPU (AVX-512 VNNI) and on the device

2026-12-19. `tt-zkml-bench vgg <cifar|imagenet|side> [images]` (`../tt-zkml-bench/src/vgg.rs`). One forward pass from the
float image to the output, with the int32 accumulators of every layer (what a proof needs). No proof.

- **Machine**: AMD EPYC 8124P, 16 cores / 32 threads, AVX-512 VNNI; four Blackhole p150b, of which the run uses ONE (card 0).
- **Model**: VGG16 (13 convolutions 3 x 3 with padding 1, 5 max poolings, 3 fully connected layers), random weights, a
  bias in every layer, 7-bit activations, f32. Side 32: the CIFAR-10 network (512 - 512 - 10). Other sides: the layers of
  ImageNet behind the convolutions (4096 - 4096 - 1000); 224 is VGG16 on ImageNet.
- **CPU**: `VPDPBUSD` dot products, four outputs at a time; a convolution gathers its window from a padded copy of the map;
  the rows of the image on the threads. Not tuned (no cache blocking, no per-shape code). Mean of at least 2 s of passes.
- **Device**: `Model::forward`, the one program of the convolutions. Median of 10 passes that alternate between two inputs.
- **The same integers**: on every size the device ran, its trace (the scalers, the accumulators of every layer, the
  output) is the CPU's, for both inputs. The CPU's integers are the library's reference execution (checked at side 32).

| side | images | multiply-adds | CPU, 1 thread | CPU, 16 threads | device (one card) | device vs 16 threads |
|---|---|---|---|---|---|---|
| 32 (CIFAR-10) | 1 | 314 M | 7.0 ms | 4.7 ms | **2.6 ms** | 1.8 x faster |
| 32 (CIFAR-10) | 8 | 2.5 G | 51.8 ms | **14.0 ms** | 24.1 ms | 1.7 x slower |
| 32 (CIFAR-10) | 32 | 10.0 G | 198.8 ms | **41.9 ms** | 92.8 ms | 2.2 x slower |
| 64 | 1 | 1.3 G | 27.8 ms | 10.3 ms | **8.5 ms** | 1.2 x faster |
| 96 | 1 | 2.9 G | 56.6 ms | **16.3 ms** | 18.3 ms | 1.1 x slower |
| 128 | 1 | 5.1 G | 105.1 ms | **24.5 ms** | 47.6 ms | 1.9 x slower |
| 160 | 1 | 7.9 G | 160.9 ms | **33.8 ms** | 76.2 ms | 2.3 x slower |
| 192 | 1 | 11.4 G | 226.2 ms | **46.9 ms** | does not run | |
| 224 (ImageNet) | 1 | 15.5 G | 304.8 ms | **61.9 ms** (32 threads: 58.4 ms) | does not run | |

**The device does not run VGG16 on ImageNet.** At sides 192 and 224 the program of the convolutions refuses the model: "a
layer does not fit the memory of a core in its smallest pieces" (1.56 MB and 2.08 MB against the 1.35 MB a core has for
it). Up to side 160 it runs.

Against one CPU thread the device is 2.1 to 3.3 times faster at every size it runs. Against 16 threads it is ahead for one
small image (sides 32 and 64) and behind from side 96 on, and behind for a batch of CIFAR images.

Not measured: power; more than one card; a tuned int8 library on the CPU (it may be faster than this code on the large
layers); the first run of the device (1.6 s, the compilation of the kernels) and the loading of the weights (0.2 to 2 s).

## Where the time of the device's pass goes (profile, 2026-12-19)

`ZKML_CONV_PROFILE=1 TT_METAL_DEVICE_PROFILER=1 tt-zkml-bench vgg ...`: the steps of `ConvModel::forward` on the host
(a line per call on stderr) and cycle counters in the three kernels (`conv_profile.hpp`; values in
`$TT_METAL_HOME/generated/profiler/.logs/profile_log_device.csv`, rows `TS_DATA`). The program runs on 16 cores; the
numbers of the device are the mean over the cores of one pass, on the math RISC-V (the one every tile passes through).

| step | side 32, 1 image | side 160, 1 image | side 32, 32 images |
|---|---|---|---|
| **the pass, as the caller sees it** | 2.65 ms | 77.3 ms | 95.4 ms |
| the program on the device | 1.76 ms (66 %) | 33.2 ms (43 %) | 39.3 ms (41 %) |
| host: the windows of the first layer, quantized | 0.16 ms | 4.3 ms | 5.0 ms |
| host: reading the accumulators from the device | 0.20 ms | 2.0 ms | 2.5 ms |
| host: the trace out of the tiles, the poolings | 0.29 ms (11 %) | 19.0 ms (25 %) | 24.7 ms (26 %) |
| the rest (the C interface and the Rust copy of the trace; not timed, the difference) | 0.1 ms | 18 ms (23 %) | 23 ms (24 %) |

Inside the program on the device (share of the kernel time of a core):

| step of the math RISC-V | side 32, 1 image | side 160 | side 32, 32 images |
|---|---|---|---|
| GATHER: the matrix of windows of a band | 86 % | 88 % | 90 % |
| - its selection matmuls (a window position is an int8 matmul with a 0/1 tile) | 36 % | 34 % | 36 % |
| - the results back to bytes (the requantizer of the SFPU, a pass per tile) | 49 % | 53 % | 52 % |
| the products of the layers (the matmul with the weights) | 5.4 % | 5.8 % | 5.6 % |
| their start values (bias), the largest accumulator | 4.3 % | 4.9 % | 3.5 % |
| the requantization of the accumulators | 0.6 % | 0.5 % | 0.5 % |

The products of the network themselves take 1.9 ms at side 160: 7.9 G multiply-adds on 16 cores, 256 G per core and
second, 39 % of what the matmul of a core does at its best. Making the matrix of windows costs 15 times more than
multiplying it. The other RISC-Vs: the reader spends 62 % of the program fetching the pieces of the source and the tables
of the bands from DRAM at side 160 (3 % for one CIFAR image); the unpacker waits for it 30 % of the time.

## After the first step (2026-12-19): the packer makes the bytes of the gather

The selection matmuls leave the selected byte as a sign-magnitude int32, and the packer converts that to the byte itself
(INT32 to INT8 in the ISA documentation): the pass of the SFPU over every gathered tile is gone. The traces are the CPU's
as before (the 45 cases of `cnn_device`, and the runs below).

| | before | now |
|---|---|---|
| side 32, 1 image: the pass | 2.54 ms | 1.80 ms |
| side 160, 1 image: the pass | 75.6 ms | 62.3 ms |
| side 160: the program on the device | 33.2 ms | 18.7 ms |
| side 32, 32 images: the pass | 95.4 ms | 79.7 ms |

On the device the gather is now 78 % (all of it the selection matmuls), the products of the layers 10 %. Reading the
windows in place would remove the rest: `tt-core/benchmarks/conv_view/` shows that it is exact and costs nothing next to
the matmul. Not built into the operation.

One thing is not understood: the gather still loads the tile of ones into DST first (as it did for the requantizer).
Without that load the accumulators of a layer whose gather is a single tile were wrong (every column off by a constant).

## The rewrite (2026-12-19): windows read in place, on a grid of cores

`execute_conv_view` (`tt-core/src/device/operations/conv_view_execution`, `device/view_layout.hpp`): a layer reads its
windows from the map of the layer in front, stored row by row with its padding (unpacker 1 in tileize mode: no matrix
of windows), and every layer has its own grid of rows x columns over 64 cores (since then: chosen per plan, see below). A model ran this way if it had only
convolutions of stride 1 without skip connections or branches, max poolings behind convolutions and fully connected
layers, with the ReLU or no activation (the last layer: any); every other model runs as before (`execute_conv_network`;
`ZKML_CONV_OLD=1` forces that one). The trace is copied out of the tiles on several threads (C++ and Rust).

Same runs as the first table; on every one the device's trace is the CPU's, for both inputs.

| side | images | CPU, 1 thread | CPU, 16 threads | device before (16 cores) | device now (64 cores) | now vs 16 threads |
|---|---|---|---|---|---|---|
| 32 (CIFAR-10) | 1 | 7.2 ms | 4.7 ms | 2.6 ms | **1.3 ms** | 3.7 x faster |
| 32 (CIFAR-10) | 8 | 51.9 ms | 13.5 ms | 24.1 ms | **7.1 ms** | 1.9 x faster |
| 32 (CIFAR-10) | 32 | 203.8 ms | 40.5 ms | 92.8 ms | **20.4 ms** | 2.0 x faster |
| 64 | 1 | 28.7 ms | 9.8 ms | 8.5 ms | **5.2 ms** | 1.9 x faster |
| 96 | 1 | 59.5 ms | 17.6 ms | 18.3 ms | **7.5 ms** | 2.3 x faster |
| 128 | 1 | 105.4 ms | 24.6 ms | 47.6 ms | **11.7 ms** | 2.1 x faster |
| 160 | 1 | 157.5 ms | 35.5 ms | 76.2 ms | **16.5 ms** | 2.2 x faster |
| 192 | 1 | 229.3 ms | 44.8 ms | did not run | **23.0 ms** | 2.0 x faster |
| 224 (ImageNet) | 1 | 309.2 ms | 63.6 ms | did not run | **31.5 ms** | 2.0 x faster |
| 224 (ImageNet) | 4 | 1254.6 ms | 201.7 ms | did not run | **136.3 ms** | 1.5 x faster |

Where a pass goes now (profile, one image):

| step | side 160 | side 224 (ImageNet) |
|---|---|---|
| the program on the device (kernel time of a core) | 3.3 ms (was 33.2 ms) | 5.9 ms |
| host: the map of the input | 0.6 ms | 1.1 ms |
| host: reading the accumulators from the device | 2.2 ms | 4.0 ms |
| host: the trace out of the tiles (16 threads) | 4.4 ms | 6.5 ms |
| host: the poolings and the output | 2.9 ms | 5.6 ms |
| the rest (the C interface, the Rust copy) | about 3 ms | about 5 ms |

The device is no longer what a pass waits for: at side 160 the program takes 3.3 ms of the 16.5. On a core of it the
products are 7 % of the kernel time; most of the rest is waiting for the other cores (a layer of few tile rows or columns
gives work to few cores) and writing the rows of the next map.

Two things found on the way:

- **A race in both programs, fixed.** The pack RISC-V quantizes the bias from floats the reader fetches, and nothing made
  it wait for them (`wait_front` is a wait of the unpack RISC-V alone): when little work is in front of it, it used the
  floats an earlier layer had left in the buffer. In the old program a gather was always in front and hid it; the first
  step (the packer makes the bytes of the gather) made a short gather possible, and the tile of ones that the gather
  "needed" then was just a delay. The pack RISC-V now waits for the floats itself, in both programs; the tile of ones is gone.
- **VGG16 on ImageNet runs.** The old program refused sides 192 and 224 (a layer did not fit a core).

Not done (then): stride 2, depthwise convolutions and branches (`input_from`) in the new program; the host steps that
are left (about three quarters of a pass). Strides and depthwise convolutions: see the last section.

## Skip connections, table activations, and the cores chosen per plan (2026-12-19)

The new program now also runs models with **skip connections** (the reader of a core makes, for every accumulator tile,
the tile of the values its rows add out of the rows of the earlier layer's map; the accumulator starts from it) and with
**table activations** (sigmoid, tanh, swish, gelu, leaky ReLU, ReLU6, powers: the tables are resident in every core, as
in the old program). `cnn_device`: every case passes; on the new program now run the residual blocks, the two outputs
kept for skip connections, the added output of a pooling and every table activation. The ResNet-20-like network (a
stride of 2 between its groups), the projection shortcut (a branch) and the average poolings (depthwise) still run as
the old program. These test models are too small to show a difference in time (residual blocks: 0.23 ms on the new
program, 0.22 ms on the old one; the table activations 0.11 to 0.13 ms against 0.14 to 0.15 ms; one pass each).

**The number of cores is no longer fixed (it was 64).** `ConvModel::plan_view` lays the model out for every number of
cores the card has that is a grid for the mailbox (rows x columns, both at most 16; 110 worker cores here), estimates
the time of each layout, and takes the fewest cores within 3 % of the best estimate. The estimate is, per layer, the
work of its busiest core: 12 us per accumulator tile + 50 ns per product of two tiles, plus 40 us per layer.
`ZKML_CONV_CORES=n` still forces at most n cores; `ZKML_CONV_PROFILE=1` prints the estimate of every layout.

Estimate against the measured time of the program (the host's wait for it, median of 10 passes), VGG16, bit-exact on
every run:

| model | cores | estimate | measured |
|---|---|---|---|
| CIFAR-10, 1 image | 1 | 8.20 ms | 7.36 ms |
| | 4 | 2.55 ms | 2.48 ms |
| | 8 | 1.63 ms | 1.38 ms |
| | 16 | 1.14 ms | 0.82 ms |
| | 32 | 0.96 ms | 0.61 ms |
| | 64 | 0.91 ms | 0.57 ms |
| | 110 | 0.89 ms | 0.54 ms |
| | **chosen: 44** | 0.91 ms | **0.54 ms** |
| CIFAR-10, 32 images | 16 | 11.63 ms | 12.31 ms |
| | 64 | 3.48 ms | 3.76 ms |
| | 110 | 2.41 ms | 3.62 ms |
| | **chosen: 104** | 2.47 ms | **3.30 ms** |
| side 160, 1 image | 16 | 7.52 ms | 10.13 ms |
| | 64 | 2.44 ms | 3.30 ms |
| | 110 | 1.80 ms | 2.74 ms |
| | **chosen: 104** | 1.85 ms | **2.76 ms** |
| ImageNet, 1 image | 16 | 13.44 ms | 17.88 ms |
| | 64 | 3.94 ms | 5.96 ms |
| | 110 | 2.73 ms | 4.63 ms |
| | **chosen: 104** | 2.80 ms | **4.53 ms** |
| ImageNet, 4 images | 64 | 13.00 ms | 17.98 ms |
| | **chosen: 108** | 8.20 ms | **13.18 ms** |

The estimate is rough in absolute terms (too high by up to 65 % on the small model, too low by up to 40 % on the large
ones: it knows nothing of the bands and of the traffic to DRAM), but it orders the layouts as the measurements do, and
the layout it picks is as fast as the best one measured on every run. Against the fixed 64 cores the program is 5 %
faster on CIFAR-10 with a third fewer cores, and 12 to 27 % faster on the larger inputs. A whole pass gains less, since
the host steps dominate it (ImageNet, 1 image: 28.3 ms median, the same as with 64 cores within the noise of the runs;
4 images: 131.0 ms against 135.2 ms).


## Strides and depthwise convolutions (2026-12-19)

The new program now runs convolutions of any stride and depthwise convolutions (so also the average pooling, which is a
2 x 2 depthwise convolution with the stride 2). Only a branch (`input_from`, e.g. a projection shortcut) and a skip
connection that adds a map read by a convolution with a stride still send a model to the old program.

- **A stride s**: the map such a layer reads is stored as s planes (plane r: the lines r, r + s, ... of all images), so
  that an output row is again a view with a constant row stride (s rows) and no output row is computed for nothing; a
  band has the same rows of every plane. The writers (and the poolings) place their rows by plane.
- **Depthwise**: one product per position of the window and output tile (the tile of its own channels, weights on the
  diagonal), not one per tile of input channels.

`cnn_device`: every case passes. New cases: a MobileNet-like network (first layer with a stride on an odd map, 40 to 96
channels, depthwise 3 x 3 with strides 1, 2 and 3, one of them with a skip connection; f32 with 3 images, bf16 with 1),
strides 3 and 2 with windows larger, equal and smaller than the stride, and a stem with strides on 4 images of 96 x 96
(planes in bands; not proven, as the other large cases). Only the projection shortcut still runs as the old program.

The time of the program (the host's wait for it), one pass each, old program against the new one:

| model | old program | new program | cores chosen |
|---|---|---|---|
| ResNet-20-like, 32 x 32, 1 image (22 layers) | 0.87 ms | 0.52 ms | 39 |
| MobileNet-like, 33 x 33, 3 images (10 layers) | 0.62 ms | 0.28 ms | 70 |
| LeNet-5 with average pooling, 1 image | 0.22 ms | 0.10 ms | 32 |
| a stride of 2 and an odd map, 3 images | 0.12 ms | 0.10 ms | 20 |
| stem with strides, 96 x 96, 4 images | 3.77 ms | 0.29 ms | 110 |

The whole pass of the stem (with the host steps): 13.4 ms on the old program, 3.1 ms on the new one.

## Branches (2026-12-19)

The new program now runs models in which a layer reads an earlier layer that is not the one in front of it
(`input_from`): the output of a layer is one map whatever reads it. The map has the largest padding of the convolutions
that read it (one with less starts its windows further in); it is in planes only if every reader is a convolution with
the same stride above 1, otherwise it has one plane and a convolution with a stride reads every s-th line of it, at the
price of output rows that are computed and discarded (the full padded width per output line). With this every model with
convolutions that the device accepts runs as the new program.

`cnn_device`: every case passes, all convolutional ones on the new program. New cases: a bottleneck block with a
projection (strides 1 and 2 on one map), and a 13-layer model with shared maps (two paddings on one map, strides 3 and 1
on one map, a pooling and a strided convolution on one padded map, fully connected layers that read earlier layers; f32
and bf16). The prover accepts at most two layers with a geometry reading one map, so the cases stay within that.

The time of the program, one pass each (these models are small; the first two are within the noise of one pass):

| model | old program | new program |
|---|---|---|
| a projection shortcut, 2 images | 0.13 ms | 0.15 ms |
| a bottleneck block with a projection, 3 images | 0.14 ms | 0.14 ms |
| branches on shared maps, 13 layers, 2 images | 0.39 ms | 0.22 ms |

## ResNet-50 (2026-12-19)

`tt-zkml-bench resnet50 [side] [images]` (`benchmarks/tt-zkml-bench/src/vgg.rs`, `resnet50`): the bottleneck blocks
3 - 4 - 6 - 3 with the stride on the 3 x 3 convolution, a projection (a branch) in the first block of a group, a bias in
every convolution (a folded batch normalization), random weights: 56 layers, 25.6 M parameters, 4.09 G multiply-adds per
image at 224 x 224. Two things are not the original network: the pooling behind the first convolution is the library's
2 x 2 max pooling (not 3 x 3 with the stride 2; the map behind it has the same size), and the global average pooling is
a depthwise 7 x 7 convolution with the weights 1/49. The CPU code is the VNNI code of the VGG runs, with the skip
connections, the branches and the depthwise layer added (plain integer code for that one layer); at side 64 its integers
are the library's reference execution (`CHECK=1`). On every run below the device's trace (the scalers, the accumulators
of every layer, the output) is the CPU's, for both inputs.

| side | images | CPU, 1 thread | CPU, 16 threads | device (whole pass, median) | device vs 16 threads | the program on the device | cores chosen |
|---|---|---|---|---|---|---|---|
| 64 | 1 | 14.8 ms | 12.7 ms | **3.4 ms** | 3.7 x faster | 1.36 ms | 64 |
| 224 | 1 | 136.1 ms | 43.1 ms | **16.6 ms** | 2.6 x faster | 3.76 ms | 100 |
| 224 | 4 | 549.2 ms | 128.4 ms | **56.1 ms** | 2.3 x faster | 10.47 ms | 100 |
| 224 | 8 | - | 234.2 ms | **106.5 ms** | 2.2 x faster | 19.74 ms | 104 |

(CPU: mean of the passes of 2 to 3 seconds; 32 threads are slower than 16 on this machine: 50.1 ms at 224, 1 image.)

The old program does not run it at 224 x 224 ("a layer does not fit the memory of a core in its smallest pieces").

The cores, at 224 x 224 with 1 image (the program / the whole pass): 16 cores 14.46 / 27.8 ms, 64 cores 5.02 / 18.0 ms,
110 cores 3.63 / 16.1 ms, the 100 the plan chooses 3.76 / 16.6 ms. As with VGG16 the program is the smaller part of a
pass (3.8 of 16.6 ms); the rest are the host steps.

## The host steps of a pass (2026-12-19)

`ZKML_CONV_PROFILE=1` prints the steps of a pass: `zkml_conv_profile` from `ConvModel::forward` (C++; the copy out of the
tiles now split into making the vectors and copying), and `zkml_conv_profile_rust` from `Model::forward` (the call into
the library, the copy of the trace into Rust, its release). Medians of the passes of one run (the first two left out), ms:

| step | ResNet-50, 1 image | ResNet-50, 8 images | VGG16 ImageNet, 1 image | VGG16 CIFAR-10, 1 image |
|---|---|---|---|---|
| the input: quantized and laid out as its map | 1.27 | 9.96 | 1.17 | 0.03 |
| the input: to the device | 0.48 | 3.06 | 0.47 | 0.04 |
| starting the program (the arguments of the cores) | 0.54 | 0.58 | 0.25 | 0.09 |
| **the program on the device** | **3.76** | **19.77** | **4.56** | **0.55** |
| reading the accumulators from the device | 3.50 | 26.58 | 3.97 | 0.19 |
| the trace: making its vectors (first touch of the memory) | 1.92 | 9.26 | 3.92 | 0.02 |
| the trace: copying the rows out of the tiles | 1.73 | 11.91 | 2.02 | 0.14 |
| the poolings and the output on the host | 0.84 | 6.44 | 5.64 | 0.12 |
| Rust: the copy of the trace | 2.70 | 18.34 | 4.15 | 0.05 |
| the whole pass (median) | 17.1 | 107.0 | 28.3 | 1.4 |
| read from the device / the trace | 48.6 / 42.4 MiB | 373 / 339 MiB | 55.7 / 51.7 MiB | 2.0 / 1.1 MiB |

What it says:

- The device computes for 16 to 22 % of a pass on the large models (40 % on CIFAR-10). Everything else is the host.
- **Moving the accumulators is more than half of a pass.** Every accumulator of every layer (the trace the prover
  needs) crosses memory three times: from the device into a buffer (about 14 GiB/s), out of the tiles into the vectors
  of the trace (first touch + copy), and again from the C++ trace into the Rust one. ResNet-50, 1 image: 3.5 + 3.7 + 2.7
  = 9.9 of 17.1 ms; 8 images: 66 of 107 ms; VGG16 ImageNet: 14.1 of 28.3 ms.
- The poolings on the host are one thread: 5.6 ms on VGG16 ImageNet (five poolings, the first on 224 x 224 x 64).
- The input is laid out byte by byte on one thread: 1.3 ms an image at 224 x 224 (10 ms for 8).

## One copy of the trace instead of three (2026-12-19)

The accumulators now go from the buffer read from the device straight into the memory of the Rust trace:
`ttzk_conv_model_forward_into` (with `ttzk_conv_model_trace_sizes`) takes a buffer of the caller per layer, and
`ConvModel::forward(x, images, &into)` writes the rows there (the poolings too). `Model::forward` in Rust gives it the
vectors of its `Trace`, not zeroed first (zeroing them cost more than the copy it saved: 18.9 ms a pass against 17.1; the
library writes every word, and the vectors get their length after the call). The C++ trace is no longer made and copied.

| | whole pass before | now | CPU, 16 threads | device vs 16 threads |
|---|---|---|---|---|
| ResNet-50, 224 x 224, 1 image | 17.1 ms | **12.4 ms** | 43.1 ms | 3.5 x faster |
| ResNet-50, 224 x 224, 8 images | 107.0 ms | **76.3 ms** | 234.2 ms | 3.1 x faster |
| VGG16 ImageNet, 1 image | 28.3 ms | **17.3 ms** | 49.7 ms (this run; 63.6 in the first table) | 2.9 x faster |
| VGG16 CIFAR-10, 1 image | 1.4 ms | 1.3 ms | 4.6 ms | 3.5 x faster |

Gone: making the vectors of the C++ trace (1.9 / 9.3 / 3.9 ms) and the Rust copy (2.7 / 18.3 / 4.2 ms). Left of the
movement of the trace: the read from the device (3.5 / 26.4 / 4.0 ms) and the one copy out of the tiles (1.9 / 11.1 /
2.1 ms). The same trace on every run (the device's is the CPU's).

## The host poolings and the input on several threads (2026-12-19)

The steps of the host that were one thread now run on up to 16: the layout of the input as its map (and the scan for its
largest value), the max poolings, and the requantization of the layers the host reads (those in front of a pooling, and
the last one). The threads are kept between the calls (`Workers` in `conv_model.cpp`: starting 16 threads costs about a
millisecond, which is a whole pass of a small network); a step uses them only above a size (2^17 input values, 2^18
values of a layer), so the small models stay on one thread.

Two things found on the way:

- The loops read their parameters through references of a lambda; the compiler then reads them again after every value it
  writes, and the loop is no vector code. With copies the requantization of VGG16 CIFAR-10 went from 0.41 ms back to
  0.06 ms on one thread.
- The buffer of the requantized values was resized for every layer; growing it zeroes the new part, megabytes on one
  thread in every pass. It now only grows, and stays.

| | whole pass before | now | CPU, 16 threads | device vs 16 threads |
|---|---|---|---|---|
| ResNet-50, 224 x 224, 1 image | 12.4 ms | **11.2 ms** | 43.6 ms | 3.9 x faster |
| ResNet-50, 224 x 224, 8 images | 76.3 ms | **64.1 ms** | 232.2 ms | 3.6 x faster |
| VGG16 ImageNet, 1 image | 17.3 ms | **14.2 ms** | 51.6 ms | 3.6 x faster |
| VGG16 ImageNet, 4 images | not measured (131.0 ms before the single copy) | **46.5 ms** | 187.1 ms | 4.0 x faster |
| VGG16 CIFAR-10, 1 image | 1.3 ms | 1.3 ms | 4.8 ms | 3.6 x faster |

The steps (ms; ResNet-50 1 image / 8 images / VGG16 ImageNet 1 image): the input map 1.25 -> 0.38 / 9.8 -> 1.7 /
1.19 -> 0.36; the poolings and the output 0.66 -> 0.61 / 5.3 -> 1.5 / 4.4 -> 2.3. What a pass is made of now, ResNet-50
with 1 image (11.2 ms): the program on the device 3.7, the read of the accumulators from the device 3.5, the copy out of
the tiles 1.7, the input 0.8 (0.47 of it the upload), starting the program 0.5, the poolings and the output 0.6.

## The read of the accumulators through pinned memory (2026-12-19)

tt-metal reads a DRAM buffer by having the dispatch core send its pages through the completion queue, from which a
thread of tt-metal copies them out: about 14 GiB/s here. With the destination pinned and mapped to the NoC
(`experimental::PinnedMemory`, `ShardDataTransferSetPinnedMemory`) the dispatch core writes the pages into the host's
memory itself. Benchmark (`zkml_device_read_bench`, `tt-core/benchmarks/device_read`), median of 9, the data the same:

| buffer | ordinary read | pinned read | pinning the memory (once) |
|---|---|---|---|
| 2 MiB | 0.138 ms (14.1 GiB/s) | 0.066 ms (29.8 GiB/s) | 0.12 ms |
| 48 MiB | 3.478 ms (13.5 GiB/s) | 1.220 ms (38.4 GiB/s) | 2.47 ms |
| 372 MiB | 26.410 ms (13.8 GiB/s) | 9.747 ms (37.3 GiB/s) | 12.2 ms |

(This machine: `can_map_to_noc` 1. Splitting a read into 4 or 16 calls changes nothing.)

In `ConvModel::forward` the accumulators are now read into memory that belongs to the plan (the size is the plan's),
allocated and pinned at the first pass of a plan and kept; if the system cannot map memory to the NoC, or the pinning
fails, or with `ZKML_CONV_NO_PIN=1`, the read is the ordinary one (checked: 3.35 ms, the same trace).

| | read before | read now | whole pass before | now | CPU, 16 threads | device vs 16 threads |
|---|---|---|---|---|---|---|
| ResNet-50, 224 x 224, 1 image | 3.54 ms | 1.40 ms | 11.2 ms | **9.3 ms** | 43.6 ms | 4.7 x faster |
| ResNet-50, 224 x 224, 8 images | 26.33 ms | 10.31 ms | 64.1 ms | **50.0 ms** | 232.2 ms | 4.6 x faster |
| VGG16 ImageNet, 1 image | 4.00 ms | 1.59 ms | 14.2 ms | **12.0 ms** | 51.6 ms | 4.3 x faster |
| VGG16 ImageNet, 4 images | 15.55 ms | 6.01 ms | 46.5 ms | **38.1 ms** | 187.1 ms | 4.9 x faster |
| VGG16 CIFAR-10, 1 image | 0.21 ms | 0.08 ms | 1.32 ms | **1.21 ms** | 4.8 ms | 3.9 x faster |

A pass of ResNet-50 with 1 image is now: the program on the device 3.7 ms, the copy out of the tiles 1.8, the read 1.4,
the input 0.8, starting the program 0.5, the poolings and the output 0.6.

## The copy out of the tiles with non-temporal stores (2026-12-19)

What bounds the copy: a plain copy of 42 MiB in 64-byte pieces on 16 threads of this machine takes 0.89 ms into memory
that was written before (0.74 ms with non-temporal stores, 3.0 ms into fresh memory), 339 MiB 10.1 ms (7.2 ms). The
copy of the trace takes no page faults (counted: `copy_page_faults` in the profile line; the vectors of the Rust trace
come from memory the trace before it had), so it was at 1.2 to 1.7 times that bound.

- Asking for the next row of every tile ahead of time (software prefetch: a row hops over up to 64 tiles) changed
  nothing, and is not in the code.
- **Non-temporal stores** are: an ordinary store reads the cache line it writes first, a third of the traffic of a
  copy. `stream_rows` (AVX-512, for layers whose width is a multiple of 16, in traces of 2^20 words and more) writes whole
  cache lines at aligned addresses, a line being the end of one piece of 16 words and the start of the next where the
  destination is not aligned; other layers, other CPUs and `ZKML_CONV_NO_STREAM=1` take the plain copy.

| | copy before | copy now | whole pass before | now |
|---|---|---|---|---|
| ResNet-50, 224 x 224, 1 image | 1.56 ms | 1.12 ms | 9.2 ms | **8.7 ms** |
| ResNet-50, 224 x 224, 8 images | 12.51 ms | 9.89 ms | 50.0 ms | **47.8 ms** |
| VGG16 ImageNet, 1 image | 2.03 ms | 1.51 ms | 11.9 ms | **11.3 ms** |
| VGG16 ImageNet, 4 images | 10.18 ms | 9.50 ms | 38.7 ms | **38.2 ms** |

(Before and now measured back to back, the plain copy with `ZKML_CONV_NO_STREAM=1`; the trace is the CPU's on every run.)
