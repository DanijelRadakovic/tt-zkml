# Networks of convolutions: the CPU (AVX-512 VNNI) against the card, and the proof

- **Machine**: AMD EPYC 8124P 16-Core Processor (16 cores, 32 threads), 503 GiB of memory; Blackhole p150b (one card is used); load 0.54 1.20 5.77, 2026-12-19T16:42Z. 1 image(s) per pass, loops of 4 s.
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
| VGG11 (CIFAR-10, 32 x 32) | 9,750,922 | 153.3 M | 3.73 ms | 2.72 ms | 85 W | 231 mJ | 779 us | 139 us | 71 W | 54.9 mJ | 0.29x | 0.24x | 4.24 % | the same |
| VGG13 (CIFAR-10, 32 x 32) | 9,935,434 | 228.8 M | 5.18 ms | 3.65 ms | 84 W | 305 mJ | 938 us | 209 us | 71 W | 66.9 mJ | 0.26x | 0.22x | 3.28 % | the same |
| VGG16 (CIFAR-10, 32 x 32) | 15,245,130 | 313.7 M | 6.73 ms | 4.52 ms | 82 W | 370 mJ | 1.07 ms | 237 us | 72 W | 76.6 mJ | 0.24x | 0.21x | 2.50 % | the same |
| VGG19 (CIFAR-10, 32 x 32) | 20,554,826 | 398.7 M | 8.38 ms | 5.36 ms | 81 W | 432 mJ | 1.21 ms | 262 us | 72 W | 86.5 mJ | 0.23x | 0.20x | 2.80 % | the same |
| ResNet-18 (CIFAR-10, 32 x 32) | 11,177,354 | 555.4 M | 11.5 ms | 8.10 ms | 86 W | 697 mJ | 1.36 ms | 458 us | 72 W | 97.5 mJ | 0.17x | 0.14x | 2.53 % | the same |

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
| VGG11 (CIFAR-10, 32 x 32) | 2.72 ms | 779 us | 55 us | 458 us | **139 us** | 49 us + 90 us | 112 us | 718 KiB | 25 % | 0.22x | 0.29x |
| VGG13 (CIFAR-10, 32 x 32) | 3.65 ms | 938 us | 55 us | 546 us | **209 us** | 64 us + 145 us | 113 us | 1.1 MiB | 28 % | 0.18x | 0.26x |
| VGG16 (CIFAR-10, 32 x 32) | 4.52 ms | 1.07 ms | 57 us | 645 us | **237 us** | 72 us + 164 us | 116 us | 1.2 MiB | 27 % | 0.17x | 0.24x |
| VGG19 (CIFAR-10, 32 x 32) | 5.36 ms | 1.21 ms | 59 us | 752 us | **262 us** | 82 us + 180 us | 119 us | 1.3 MiB | 27 % | 0.17x | 0.23x |
| ResNet-18 (CIFAR-10, 32 x 32) | 8.10 ms | 1.36 ms | 59 us | 810 us | **458 us** | 113 us + 345 us | 13 us | 2.3 MiB | 38 % | 0.10x | 0.17x |

(The parts are measured inside the library and summed over the loop; a pass has a little more than their sum, the call itself.)

## How much of the machines a forward pass uses

Multiply-adds per second (one multiply-add is two operations), achieved against what the hardware can do. The peak of the card:
653 G/s per Tensix core (a product of two 32 x 32 tiles of int8 in 50.2 ns, measured), times the cores the program ran on.
The peak of the CPU: 2.00 T/s on its 16 cores (VPDPBUSD on data in the first-level cache, `cnn/vnni_peak.c`).

| Model | Multiply-adds | Card: cores | peak of them | program on the card | of its peak | whole pass | CPU: best run | of its peak |
|---|---|---|---|---|---|---|---|---|
| VGG11 (CIFAR-10, 32 x 32) | 153.3 M | 44 | 28.72 T/s | 334 G/s | 1.2 % | 197 G/s | 56 G/s | 2.8 % |
| VGG13 (CIFAR-10, 32 x 32) | 228.8 M | 75 | 48.96 T/s | 419 G/s | 0.9 % | 244 G/s | 63 G/s | 3.1 % |
| VGG16 (CIFAR-10, 32 x 32) | 313.7 M | 44 | 28.72 T/s | 487 G/s | 1.7 % | 293 G/s | 69 G/s | 3.5 % |
| VGG19 (CIFAR-10, 32 x 32) | 398.7 M | 44 | 28.72 T/s | 530 G/s | 1.8 % | 329 G/s | 74 G/s | 3.7 % |
| ResNet-18 (CIFAR-10, 32 x 32) | 555.4 M | 75 | 48.96 T/s | 686 G/s | 1.4 % | 409 G/s | 69 G/s | 3.4 % |

## The proof of the card's execution

From the trace of the card to the proof, on the CPU: the **post-processing** on the host is everything between the forward pass and
the prover proper, as one number: the witness out of the trace (the quantized input and weights, the requantized values of every
layer, the checks that the trace is an execution of the model) and the columns of every component of the proof (the values as
elements of the field M31). The **proof** is the rest: the commitments to the columns, the lookups, the constraints, FRI.
Peak memory: the largest resident memory of the process during the post-processing and the proof.

| Model | Card: forward pass | Host: post-processing | Proof | Together | Peak memory | Proof size | Proving: energy (CPU, estimate) |
|---|---|---|---|---|---|---|---|
| VGG11 (CIFAR-10, 32 x 32) | 779 us | 176 ms | 1.89 s | 2.07 s | 2.0 GiB | 44.3 MiB | 206 J (99 W) |
| VGG13 (CIFAR-10, 32 x 32) | 938 us | 187 ms | 1.91 s | 2.09 s | 2.3 GiB | 47.6 MiB | 226 J (108 W) |
| VGG16 (CIFAR-10, 32 x 32) | 1.07 ms | 260 ms | 2.81 s | 3.07 s | 3.0 GiB | 68.4 MiB | 308 J (100 W) |
| VGG19 (CIFAR-10, 32 x 32) | 1.21 ms | 344 ms | 3.35 s | 3.70 s | 3.7 GiB | 89.2 MiB | 374 J (101 W) |
| ResNet-18 (CIFAR-10, 32 x 32) | 1.36 ms | 225 ms | 2.70 s | 2.93 s | 3.3 GiB | 62.6 MiB | 335 J (114 W) |

## Once per model, and the verifier

The **commitment** is made once per model and kept by the prover: the committed quantized weights with the certificate that they are
the quantization of the committed floats (`ProverModel::new_certified`). The **first verification** has the proof, the input and
the commitment as it is published, and checks the certificate too. A verifier that verifies again keeps a **key** for the model
and the number of images (`VerifyingKey::new`: the certificate checked, the constant columns committed); with it a verification
is the last column.

| Model | Commitment: time | peak memory | certificate | Verification: the first time | Making the key (once) | Verification with the key |
|---|---|---|---|---|---|---|
| VGG11 (CIFAR-10, 32 x 32) | 66.4 s | 17.7 GiB | 13.0 MiB | 3.07 s | 2.60 s | 444 ms |
| VGG13 (CIFAR-10, 32 x 32) | 66.8 s | 17.3 GiB | 14.4 MiB | 2.78 s | 2.25 s | 478 ms |
| VGG16 (CIFAR-10, 32 x 32) | 104.7 s | 18.4 GiB | 18.9 MiB | 4.52 s | 3.81 s | 715 ms |
| VGG19 (CIFAR-10, 32 x 32) | 142.7 s | 19.3 GiB | 23.4 MiB | 5.90 s | 4.96 s | 965 ms |
| ResNet-18 (CIFAR-10, 32 x 32) | 76.8 s | 17.5 GiB | 20.9 MiB | 3.52 s | 2.84 s | 652 ms |
