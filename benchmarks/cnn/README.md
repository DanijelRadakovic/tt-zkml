# cnn: networks of convolutions, the CPU against the card, and the proof

The other suites of this directory run fully connected networks. This one runs networks of convolutions, and measures the whole
way of one in one table set: the same quantized network on the CPU with AVX-512 VNNI and on the Blackhole card (time, power,
energy), then what a proof of the card's execution costs (the post-processing on the host, the proof, its memory and size) and
what the verifier does (the first time, and with what it keeps). Results: `../results/cnn.md` (from `../results/cnn_raw.txt`).

```bash
cnn/run.sh                                     # the six networks: about 55 minutes, about 80 GiB of memory
MODELS="lenet5 resnet20 vgg16-cifar" cnn/run.sh
MODELS=resnet50 IMAGES=4 APPEND=1 cnn/run.sh   # (APPEND: the raw file is kept, the lines are added)
COMMITMENT=quantized cnn/run.sh                # without the certificate (see below)
NAME=cnn_cifar MODELS="vgg11-cifar vgg13-cifar vgg16-cifar vgg19-cifar resnet18" cnn/run.sh
                                               # another set: ../results/cnn_cifar_raw.txt, .md, .typ (section 11 of the report)
NO_PROVE=1 cnn/run.sh                          # the executions only
../tt-zkml-bench/target/release/tt-zkml-bench cnn resnet50 1
```

## The networks (`../tt-zkml-bench/src/cnn.rs`, `vgg.rs`)

| name | network | input |
|---|---|---|
| `lenet5` | LeNet-5 with max pooling: 2 convolutions 5 x 5, 3 fully connected layers | 28 x 28 x 1 (MNIST) |
| `resnet20` | ResNet-20: 3 groups of 3 basic blocks (16, 32, 64 channels), 1 x 1 shortcuts with the stride 2 | 32 x 32 x 3 (CIFAR-10) |
| `vgg11-cifar`, `vgg13-cifar`, `vgg19-cifar` | the other VGG networks for CIFAR-10 (not in the default set) | 32 x 32 x 3 |
| `resnet18` | ResNet-18 for 32 x 32 images: 4 groups of 2 basic blocks, 64 to 512 channels (not in the default set) | 32 x 32 x 3 |
| `vgg16-cifar` | VGG16 with 512 - 512 - 10 behind the convolutions | 32 x 32 x 3 (CIFAR-10) |
| `vgg16-imagenet` | VGG16 with 4096 - 4096 - 1000 | 224 x 224 x 3 (ImageNet) |
| `vgg19-imagenet` | VGG19 (16 convolutions) with 4096 - 4096 - 1000 | 224 x 224 x 3 (ImageNet) |
| `resnet50` | ResNet-50: bottleneck blocks 3 - 4 - 6 - 3, the stride on the 3 x 3 convolution, projections | 224 x 224 x 3 (ImageNet) |

Random weights (uniform in +-sqrt(6 / inputs of the layer), so the values keep their size from layer to layer) and a bias in
every layer with weights (in a ResNet: the folded batch normalization). Not the trained networks: the times, the memory and the
sizes do not depend on the values; the error against the floats does, a little. Two things are not the original ResNet-50: the
pooling behind its first convolution is the library's 2 x 2 max pooling (not 3 x 3 with the stride 2 and a padding; the map
behind it has the same size), and an average over a map (ResNet-20, ResNet-50) is a depthwise convolution over the whole map
with the weights 1 / positions.

## What is run, and what is measured

1. **The CPU** (`CpuVgg` in `vgg.rs`): the quantized network of tt-zkml, not a float one: weights of 7 bits and a sign quantized
   once, activations of 7 bits and a sign, int32 accumulators, the products with `VPDPBUSD` four outputs at a time, the rows of a
   map on the threads; skip connections, branches, the scalers, the rounding and the ReLU are the library's own code. A loop of
   `POWER_SECS` (4) seconds with 1 thread, with a thread per core and with every hardware thread (the raw file has all three; the
   tables the first two). Straightforward code: no cache blocking, no code per shape; a tuned int8 library may be faster.
2. **The card**: `Model::forward` in the same loop: the input quantized and sent, the program on the card, the accumulators of every
   layer read back into the trace. The integers of the two (the scalers, the accumulators of every layer, the output) are compared.
   **What a pass of the card is made of** (`Model::last_timing`, summed over the loop): the input to the card (quantized, laid
   out, sent), the program on the card (started and waited for), the **trace to the host** (the accumulators read from the
   card's memory, and their copy out of the card's tiles into the trace), and what the host computes of the pass itself (the max
   poolings, the output). The CPU has no transfers: the tables give the card against the CPU without them and with them.
3. **Power**: the sensors of the cards (`/sys/class/hwmon`, name `blackhole`, 1 W of resolution, every 50 ms; the mean of the
   sensors: a machine with several cards runs one of them, and the sensors do not say which) while the card's loop runs, plus the
   host's CPU. The CPU's power is **an estimate**: its busy cores (CPU time of the process over elapsed time) at the package
   limit over the cores, at most the package limit (`summarize.py` has the numbers per processor); the container exposes no
   energy counter (no readable RAPL). The energy of a pass is the power times its time.
4. **The error**: the output of the card against the same network in 64-bit floats on the CPU, relative RMS.
5. **The commitment** (once per model): `ProverModel::new_certified`, the commitment of the quantized weights with the
   certificate that they are the quantization of the committed floats, kept by the prover. `COMMITMENT=quantized`: without the
   certificate (`new_quantized`: seconds, and the statement is then about the quantized weights).
6. **The proof** of the card's trace:
   - **post-processing on the host**, one number: `NetworkWitness::from_trace` (the quantized input and weights, the requantized
     values of every layer, the checks that the trace is an execution of the model) and the columns of every component of the
     proof (the values as elements of M31; the stage "trace built" of the prover, which `tt_zkml::profile::capture` reports);
   - **the proof**: everything behind it (the commitments, the lookup columns, the constraints, FRI);
   - **peak memory**: the largest resident memory of the process over both (`VmHWM`, started again before them, after the memory
     the commitment freed went back to the system); the proof's size is that of `Proof::to_bytes`.
7. **The verifier**: `proof::verify` with the commitment as it is published (the first time: it checks the certificate and commits
   the constant columns); then `VerifyingKey::new` (what a verifier keeps for a model and a number of images: made once) and
   `proof::verify_with_key`, the median of 3.

The proof parameters are those of the other suites: blow-up 4, 118 queries, 16 bits of proof of work.

8. **The peak rates** (the forward pass only): the multiply-adds per second of a pass against what the hardware can do. The card:
   the measured time of a product of two tiles (`tt-core/benchmarks/conv_view`) times the cores the program ran on
   (`Model::last_timing().cores`). The CPU: `cnn/vnni_peak.c` (`gcc -O2 -march=native -fopenmp cnn/vnni_peak.c -o /tmp/vnni_peak
   && /tmp/vnni_peak`; its "shared" kernel with a thread per core; `summarize.py` has the number per processor).

## Accuracy with trained weights

The tables of `run.sh` are of generated weights. For the accuracy the same networks get trained weights and a labelled test set:

```bash
python3 cnn/trained.py lenet5            # trains on MNIST here (minutes); resnet20: on CIFAR-10 (30 epochs: 1.5 h on 8 cores)
python3 cnn/trained.py vgg16-imagenet    # torchvision's weights and 2000 images of ImageNetV2 (1.3 GB); vgg19-imagenet
cnn/accuracy.sh                          # every network that has cnn/trained/<model>/ -> ../results/cnn_accuracy_raw.txt, cnn.md, cnn.typ
```

`trained.py` builds a network in PyTorch as `cnn.rs` builds it, trains it (or loads torchvision's weights), folds a batch
normalization into the convolution in front of it, and writes the weights in the layout of the library, the test images as
bytes, the labels and the outputs of the float network. `tt-zkml-bench cnn-accuracy` runs the test set on the card and counts:
the images that get the class of their label (card and float), the images on which the two agree, and the error of the outputs.
`cnn/trained/` is not in the repository (weights and data: gigabytes). Not there: VGG16 on CIFAR-10 (not trained), and ResNet-50
(its pooling here is not the trained network's).

## Limits

- One run per network; one image per pass unless `IMAGES` says otherwise.
- The CPU side is the benchmark's own code (see 1.), and its power is an estimate (see 3.).
- The peak memory of the verifier is not measured (it would need a process of its own).
