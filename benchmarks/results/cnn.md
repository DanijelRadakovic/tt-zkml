# Networks of convolutions: the CPU (AVX-512 VNNI) against the card, and the proof

- **Machine**: AMD EPYC 8124P 16-Core Processor (16 cores, 32 threads), 503 GiB of memory; Blackhole p150b (one card is used); load 0.60 1.15 5.17, 2026-12-19T16:09Z. 1 image(s) per pass, loops of 4 s.
- **The networks** have random weights (uniform, the scale of a layer from its inputs) and a bias in every layer with weights. LeNet-5 with
  max pooling; ResNet-20 with its 1 x 1 shortcuts; VGG16 and VGG19; ResNet-50 with the bottleneck blocks 3-4-6-3 (the pooling behind its first
  convolution is the library's 2 x 2 max pooling, not 3 x 3 with the stride 2). An average over a map is a depthwise convolution.
- **CPU**: the SAME quantized network the card runs (7-bit weights and activations, int32 accumulators), its products with
  `VPDPBUSD` (AVX-512 VNNI), with 1 thread and with a thread per core; the mean of a loop. Straightforward code, not a tuned library.
- **The card**: `Model::forward`, from the floats of the input to the trace on the host (the scalers and the accumulators of
  every layer, which the proof needs), the mean of a loop. "integers": the CPU's and the card's are compared, all of them.
- **Power and energy.** The CPU: an ESTIMATE, its busy cores (CPU time over elapsed time) at 7.8 W each, at most 125 W
  (the package limit over the cores; this container exposes no energy counter). The card: read from its sensors during the loop
  (the mean of the cards' sensors, a resolution of 1 W), plus the host's CPU at the same estimate. Energy: power times the time of a pass.
- **Error**: relative RMS error of the card's output against the same network in 64-bit floats.

## Execution: the CPU against the card

| Model | Parameters | Multiply-adds | CPU: 1 thread | CPU: 16 threads | power | energy | Card: forward pass | of which: trace to the host | power | energy | Card / CPU: time | energy | error | integers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LeNet-5 (MNIST, 28 x 28) | 61,706 | 0.4 M | 253 us | 474 us | 12 W | 3.0 mJ | 234 us | 36 us | 73 W | 17.0 mJ | 0.92x | 5.75x | 3.12 % | the same |
| ResNet-20 (CIFAR-10, 32 x 32) | 275,786 | 40.8 M | 3.08 ms | 4.40 ms | 10 W | 32.1 mJ | 889 us | 248 us | 71 W | 62.7 mJ | 0.29x | 1.95x | 1.14 % | the same |
| VGG16 (CIFAR-10, 32 x 32) | 15,245,130 | 313.7 M | 6.75 ms | 4.52 ms | 82 W | 372 mJ | 1.07 ms | 242 us | 71 W | 76.0 mJ | 0.24x | 0.20x | 2.50 % | the same |
| VGG16 (ImageNet, 224 x 224) | 138,357,544 | 15,470.3 M | 302 ms | 49.3 ms | 71 W | 3.49 J | 11.7 ms | 3.12 ms | 97 W | 1.13 J | 0.24x | 0.32x | 4.36 % | the same |
| VGG19 (ImageNet, 224 x 224) | 143,667,240 | 19,632.1 M | 348 ms | 58.2 ms | 72 W | 4.20 J | 12.5 ms | 3.43 ms | 97 W | 1.22 J | 0.22x | 0.29x | 4.52 % | the same |
| ResNet-50 (ImageNet, 224 x 224) | 25,630,824 | 4,089.3 M | 135 ms | 45.8 ms | 77 W | 3.52 J | 8.43 ms | 2.58 ms | 89 W | 747 mJ | 0.18x | 0.21x | 2.46 % | the same |

The power and the energy of the CPU are those of its faster run (1 thread or a thread per core). Card / CPU below 1: the card is faster, or needs less energy.

## What a forward pass on the card is made of: is the transfer worth it?

The CPU has its result in the memory of the host when it has computed it; the card has to be given the input and asked for
the trace. The pass of the card above is all of this:

- **input to the card**: the input quantized, laid out as the card reads it, and sent;
- **program on the card**: started and waited for (the computation itself);
- **trace to the host**: the accumulators of every layer read from the card's memory, and copied out of the card's tiles into
  the trace (the two together: what the card pays and the CPU does not);
- **host**: what the host computes of the pass itself (the max poolings and the output of the network, from the accumulators).

The last columns: the pass of the card without its two transfers against the CPU, and with them (the column of the table above).

| Model | CPU: best | Card: whole pass | input to the card | program on the card | trace to the host | (read + copy) | host | trace | transfers / pass | Card / CPU: without the transfers | with |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LeNet-5 (MNIST, 28 x 28) | 253 us | 234 us | 41 us | 139 us | **36 us** | 20 us + 16 us | 7 us | 32 KiB | 33 % | 0.62x | 0.92x |
| ResNet-20 (CIFAR-10, 32 x 32) | 3.08 ms | 889 us | 57 us | 563 us | **248 us** | 62 us + 186 us | 4 us | 784 KiB | 34 % | 0.19x | 0.29x |
| VGG16 (CIFAR-10, 32 x 32) | 4.52 ms | 1.07 ms | 55 us | 642 us | **242 us** | 75 us + 167 us | 116 us | 1.2 MiB | 28 % | 0.17x | 0.24x |
| VGG16 (ImageNet, 224 x 224) | 49.3 ms | 11.7 ms | 877 us | 4.74 ms | **3.12 ms** | 1.66 ms + 1.47 ms | 2.45 ms | 57.6 MiB | 34 % | 0.16x | 0.24x |
| VGG19 (ImageNet, 224 x 224) | 58.2 ms | 12.5 ms | 827 us | 5.28 ms | **3.43 ms** | 1.78 ms + 1.64 ms | 2.45 ms | 62.5 MiB | 34 % | 0.14x | 0.22x |
| ResNet-50 (ImageNet, 224 x 224) | 45.8 ms | 8.43 ms | 823 us | 4.15 ms | **2.58 ms** | 1.48 ms + 1.10 ms | 636 us | 43.2 MiB | 40 % | 0.11x | 0.18x |

(The parts are measured inside the library and summed over the loop; a pass has a little more than their sum, the call itself.)

## Accuracy with trained weights, next to the error with generated ones

The tables above are of networks with generated weights: their "error" says how far the outputs of the card are from the float
network's on one image, not whether a class changes. Here the same networks have TRAINED weights and run on a labelled test set
(`cnn/trained.py`, `cnn/accuracy.sh`): how many images get the class of their label, on the card and in the float network (the
same weights and the same images in PyTorch), on how many images the two give the same class, and how far the outputs are apart.

| Model | Weights | Test set | Images | Float, as trained: top-1 | Float: top-1 | Card: top-1 | Difference | Float: top-5 | Card: top-5 | The same class | Outputs: error, trained | error, generated weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LeNet-5 (MNIST, 28 x 28) | here, 8 epochs | MNIST test set | 10,000 | the same | 99.30 % | 99.30 % | +0.00 | - | - | 99.96 % | 1.78 % | 3.12 % |
| ResNet-20 (CIFAR-10, 32 x 32) | here, 30 epochs | CIFAR-10 test set | 10,000 | the same | 90.33 % | 90.32 % | -0.01 | - | - | 98.66 % | 4.79 % | 1.14 % |
| VGG11 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | the same | 69.04 % | 68.43 % | -0.61 | 88.63 % | 88.34 % | 92.76 % | 9.50 % | - |
| VGG13 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | the same | 69.94 % | 69.52 % | -0.42 | 89.26 % | 89.12 % | 94.49 % | 7.11 % | - |
| VGG16 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | the same | 71.59 % | 71.40 % | -0.19 | 90.39 % | 90.24 % | 94.96 % | 7.37 % | 4.36 % |
| VGG19 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | the same | 72.39 % | 72.06 % | -0.33 | 90.89 % | 90.66 % | 94.91 % | 6.89 % | 4.52 % |
| ResNet-18 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | 69.76 % | 57.81 % | 55.12 % | -2.69 | 80.94 % | 78.81 % | 84.43 % | 18.01 % | - |
| ResNet-34 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | 73.30 % | 63.21 % | 62.10 % | -1.11 | 84.71 % | 84.17 % | 86.57 % | 18.50 % | - |
| ResNet-50 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | 76.15 % | 69.36 % | 68.76 % | -0.59 | 89.21 % | 88.82 % | 89.19 % | 18.46 % | 2.46 % |
| ResNet-101 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | 77.37 % | 71.15 % | 66.77 % | -4.38 | 90.34 % | 87.49 % | 82.17 % | 31.76 % | - |
| ResNet-152 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNet validation set (ILSVRC 2012) | 50,000 | 78.31 % | 72.03 % | 68.99 % | -3.04 | 90.72 % | 88.90 % | 85.54 % | 27.87 % | - |
| VGG11 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | the same | 56.85 % | 56.75 % | -0.10 | 78.40 % | 77.95 % | 91.10 % | 9.74 % | - |
| VGG13 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | the same | 57.45 % | 56.95 % | -0.50 | 78.50 % | 79.00 % | 93.05 % | 7.28 % | - |
| VGG16 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | the same | 59.85 % | 59.35 % | -0.50 | 81.60 % | 81.10 % | 93.60 % | 7.54 % | 4.36 % |
| VGG19 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | the same | 61.30 % | 61.50 % | +0.20 | 81.55 % | 81.70 % | 93.10 % | 7.13 % | 4.52 % |
| ResNet-18 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | 58.60 % | 45.85 % | 43.70 % | -2.15 | 68.60 % | 66.90 % | 80.90 % | 18.20 % | - |
| ResNet-34 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | 61.80 % | 51.20 % | 50.50 % | -0.70 | 74.85 % | 74.35 % | 84.75 % | 18.94 % | - |
| ResNet-50 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | 64.10 % | 56.00 % | 55.35 % | -0.65 | 78.30 % | 78.90 % | 86.35 % | 18.83 % | 2.46 % |
| ResNet-101 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | 66.65 % | 58.00 % | 54.90 % | -3.10 | 80.80 % | 77.65 % | 79.20 % | 32.43 % | - |
| ResNet-152 (ImageNet, 224 x 224) | torchvision IMAGENET1K_V1 | ImageNetV2 (matched frequency) | 2,000 | 68.55 % | 61.25 % | 56.70 % | -4.55 | 81.85 % | 79.30 % | 79.45 % | 28.13 % | - |

Float, as trained: a ResNet of torchvision has a 3 x 3 max pooling with the stride 2 behind its first convolution, the network here
a 2 x 2 max pooling; that column is the float network with its own pooling, "Float" the float network with the pooling of the card.
Difference: in percentage points, the card less the float network. The last two columns are the relative RMS error of the outputs
against the float network: over the test set with the trained weights, and on one image with the generated ones (the tables above).

## How much of the machines a forward pass uses

Multiply-adds per second (one multiply-add is two operations), achieved against what the hardware can do. The peak of the card:
653 G/s per Tensix core (a product of two 32 x 32 tiles of int8 in 50.2 ns, measured), times the cores the program ran on.
The peak of the CPU: 2.00 T/s on its 16 cores (VPDPBUSD on data in the first-level cache, `cnn/vnni_peak.c`).

| Model | Multiply-adds | Card: cores | peak of them | program on the card | of its peak | whole pass | CPU: best run | of its peak |
|---|---|---|---|---|---|---|---|---|
| LeNet-5 (MNIST, 28 x 28) | 0.4 M | 32 | 20.89 T/s | 3 G/s | 0.0 % | 2 G/s | 2 G/s | 0.1 % |
| ResNet-20 (CIFAR-10, 32 x 32) | 40.8 M | 39 | 25.46 T/s | 72 G/s | 0.3 % | 46 G/s | 13 G/s | 0.7 % |
| VGG16 (CIFAR-10, 32 x 32) | 313.7 M | 44 | 28.72 T/s | 489 G/s | 1.7 % | 293 G/s | 69 G/s | 3.5 % |
| VGG16 (ImageNet, 224 x 224) | 15,470.3 M | 104 | 67.89 T/s | 3.26 T/s | 4.8 % | 1.33 T/s | 314 G/s | 15.7 % |
| VGG19 (ImageNet, 224 x 224) | 19,632.1 M | 104 | 67.89 T/s | 3.72 T/s | 5.5 % | 1.57 T/s | 338 G/s | 16.9 % |
| ResNet-50 (ImageNet, 224 x 224) | 4,089.3 M | 100 | 65.27 T/s | 986 G/s | 1.5 % | 485 G/s | 89 G/s | 4.5 % |

## The proof of the card's execution

From the trace of the card to the proof, on the CPU: the **post-processing** on the host is everything between the forward pass and
the prover proper, as one number: the witness out of the trace (the quantized input and weights, the requantized values of every
layer, the checks that the trace is an execution of the model) and the columns of every component of the proof (the values as
elements of the field M31). The **proof** is the rest: the commitments to the columns, the lookups, the constraints, FRI.
Peak memory: the largest resident memory of the process during the post-processing and the proof.

| Model | Card: forward pass | Host: post-processing | Proof | Together | Peak memory | Proof size | Proving: energy (CPU, estimate) |
|---|---|---|---|---|---|---|---|
| LeNet-5 (MNIST, 28 x 28) | 234 us | 5.49 ms | 184 ms | 190 ms | 273 MiB | 2.7 MiB | 16.48 J (87 W) |
| ResNet-20 (CIFAR-10, 32 x 32) | 889 us | 21.1 ms | 631 ms | 653 ms | 873 MiB | 13.6 MiB | 81.48 J (125 W) |
| VGG16 (CIFAR-10, 32 x 32) | 1.07 ms | 266 ms | 2.62 s | 2.88 s | 3.1 GiB | 68.4 MiB | 305 J (106 W) |
| VGG16 (ImageNet, 224 x 224) | 11.7 ms | 5.88 s | 46.0 s | 51.9 s | 58.7 GiB | 138.6 MiB | 6487 J (125 W) |
| VGG19 (ImageNet, 224 x 224) | 12.5 ms | 5.69 s | 50.2 s | 55.9 s | 62.4 GiB | 159.4 MiB | 6988 J (125 W) |
| ResNet-50 (ImageNet, 224 x 224) | 8.43 ms | 1.36 s | 24.8 s | 26.2 s | 33.8 GiB | 166.2 MiB | 3272 J (125 W) |

## Once per model, and the verifier

The **commitment** is made once per model and kept by the prover: the committed quantized weights with the certificate that they are
the quantization of the committed floats (`ProverModel::new_certified`). The **first verification** has the proof, the input and
the commitment as it is published, and checks the certificate too. A verifier that verifies again keeps a **key** for the model
and the number of images (`VerifyingKey::new`: the certificate checked, the constant columns committed); with it a verification
is the last column.

| Model | Commitment: time | peak memory | certificate | Verification: the first time | Making the key (once) | Verification with the key |
|---|---|---|---|---|---|---|
| LeNet-5 (MNIST, 28 x 28) | 935 ms | 466 MiB | 1.9 MiB | 82.0 ms | 54.1 ms | 25.5 ms |
| ResNet-20 (CIFAR-10, 32 x 32) | 4.14 s | 1.0 GiB | 10.2 MiB | 421 ms | 284 ms | 128 ms |
| VGG16 (CIFAR-10, 32 x 32) | 103.7 s | 18.6 GiB | 18.9 MiB | 4.39 s | 3.50 s | 721 ms |
| VGG16 (ImageNet, 224 x 224) | 605.2 s | 74.5 GiB | 38.4 MiB | 23.4 s | 21.7 s | 1.78 s |
| VGG19 (ImageNet, 224 x 224) | 654.8 s | 75.4 GiB | 43.0 MiB | 25.3 s | 23.2 s | 2.06 s |
| ResNet-50 (ImageNet, 224 x 224) | 135.4 s | 18.7 GiB | 79.9 MiB | 11.8 s | 8.41 s | 3.34 s |
