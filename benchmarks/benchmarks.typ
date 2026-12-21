#set page(paper: "a4", margin: (x: 1.7cm, y: 1.8cm), numbering: "1")
#set text(size: 10pt)
#set par(justify: true)
#set heading(numbering: "1.")
#show raw: set text(size: 8.5pt)
#show raw.where(block: true): it => block(fill: luma(247), stroke: 0.4pt + luma(200), inset: 6pt, radius: 3pt, width: 100%, it)
#show table: set text(size: 8.5pt)

#let note(t) = block(fill: rgb("#fff7e0"), stroke: 0.5pt + rgb("#d9b44a"), inset: 7pt, radius: 3pt, width: 100%, t)
#let warn(t) = block(fill: rgb("#fdecec"), stroke: 0.5pt + rgb("#d98a8a"), inset: 7pt, radius: 3pt, width: 100%, t)
#let good(t) = block(fill: rgb("#eef7ee"), stroke: 0.5pt + rgb("#8ab98a"), inset: 7pt, radius: 3pt, width: 100%, t)
#import "results/tables.typ": *
#import "results/float_vs_zk.typ": *
#import "results/cpu_vs_zk.typ": *
#import "results/cnn.typ": *
#import "results/cnn_cifar.typ": *
// the tables of text in this file: left-aligned (the generated tables of numbers have their own `tbl`)
#let tbl(cols, ..args) = table(columns: cols, inset: 4pt, stroke: 0.4pt + luma(170), align: left, ..args)

#align(center)[
  #text(size: 17pt, weight: "bold")[tt-zkml against LuminAIR]
  #v(2pt)
  #text(size: 10pt)[The same networks, executed, proven and verified with both: time, memory, proof size and precision]
]

#v(6pt)

Both systems prove that a neural network was executed correctly, and both use the stwo Circle STARK prover over the field M31. They differ in where the network runs and in how the numbers are represented. *tt-zkml* runs a network quantized to 8 bits on a Tenstorrent Blackhole card and proves the execution trace on the CPU. *LuminAIR* (Giza, `github.com/gizatechxyz/LuminAIR`, revision `9026bd3`) executes a general tensor graph in fixed point on the CPU and proves it there.

This document is the result of running both on the same networks. Every number in it is _measured_ (the median of 3 runs), and every table is generated from the raw output in `benchmarks/results/raw.txt`.

#good[
  *In short.* On the networks both can run, at the same security parameters:
  - the *forward pass* is 66 to about 10,000 times faster with tt-zkml (the device against LuminAIR's execution on the CPU);
  - *proving* is 2.7 to 22 times faster with tt-zkml;
  - LuminAIR needs 5 to 34 times more *memory*, which ended its range at 17 million multiply-adds on this machine (109 of its 249 GiB); tt-zkml went to 268 million, in 36 GiB;
  - LuminAIR's output is 6 to 24 times *closer to the float network* (12 fractional bits against 8-bit integers);
  - LuminAIR's proofs are smaller and verify faster;
  - with a *softmax* as the last layer (@softmax) the times and the memory are the same story, but tt-zkml's precision falls off with the number of classes: its probabilities are 8-bit integers in steps of 1/128, which is too coarse for hundreds of classes of similar probability;
  - on *trained* networks (MNIST, @mnist) tt-zkml keeps the accuracy of the float network up to 32 layers (within 0.06 points) and nearly to 128 (0.4 points), and loses it at 512 and 1000 layers; LuminAIR stays within 0.01 points wherever it could be run;
  - on the networks of two *published benchmarks*, which have a bias on every layer: the three dense MNIST networks of ZKML-Benchmark (@zkb) are proven for 32 images in 0.11 to 0.48 s with the class of 0.3 to 0.9 % of the images changed (0.07 to 0.6 % with 10-bit activations); of the 26 MLPs of Modulus Labs' "The Cost of Intelligence" (@modulus) tt-zkml proves 21 on this machine (24 with 10-bit activations: every network the device runs, up to 500 layers and 11 million parameters), 6 to 13 times faster than LuminAIR for the same 32 inputs, but it has no batch below 32 and has to pad the widths, so for a _single_ input of the larger networks a LuminAIR proof is finished sooner, and LuminAIR proves all 26 that way.
  - against *ordinary float execution* with tt-metal on the same card (@float): tt-zkml's forward pass alone takes #fvz_execute.min to #fvz_execute.max of the float one run as one command (median #fvz_execute.median; the float network started layer by layer from the host is #fvz_trace.median slower than that); with the proof, #fvz_total.min to #fvz_total.max (median #fvz_total.median).
  - *networks of convolutions* (@cnn, on another machine): VGG16, VGG19 and ResNet-50 at the size of ImageNet run on the card #cnn_faster times faster than the same quantized network on the CPU with AVX-512 VNNI (the transfers between the host and the card included), and their executions are proven in under a minute.
]

#outline(depth: 1, indent: 1em)

= What was run <setup>

#tbl((auto, 1fr),
  [*The networks*], [Fully connected layers `x W` without bias, ReLU on every layer but the last, which has no activation (sections 2 to 6) or a softmax over its outputs (@softmax): the family both systems support directly. Weights and input come from a fixed pseudo-random generator, the same numbers in both programs: the input uniform in \[-1, 1), the weights of a layer with K inputs uniform in #sym.plus.minus sqrt(6 / K), so that the values keep their size from layer to layer as in a trained network. Batch and widths are multiples of 32.],
  [*tt-zkml*], [`Model::forward` on the card (one core or a grid of cores, as the operation chooses), then `proof::prove` and `proof::verify` on the CPU. f32 input tensors unless bf16 is named. Parameters: blow-up 4, 118 queries, 16 bits of proof of work. (64 queries until 2026-12-10; everything here was measured again with 118, which made the proofs of both systems about 1.7 times larger and left the proving times where they were.)],
  [*LuminAIR*], [The same network as a luminal graph; `gen_trace`, `prove`, `verify`. Run twice: *as shipped*, with stwo's default parameters (blow-up 2, 3 queries, 5 bits of proof of work: a demonstration setting), and at *the same parameters* as tt-zkml. For the second, the benchmark carries a copy of LuminAIR's `prove` and `verify` whose only change is that the parameters are an argument.],
  [*The machine*], [AMD Ryzen 7 9700X (8 cores, 16 threads), a container with 249 GiB of memory, one Blackhole p300c. 2026-12-16. (The measurements up to 2026-12-15 were made with a Ryzen 7 7700X, 31 GiB and a p150b, where the memory ended the range of both systems much earlier.)],
  [*How*], [`benchmarks/run.sh`: two programs (LuminAIR pins an older stwo and an older Rust nightly than tt-zkml) that share one source file with the networks, the float reference and the measures of precision. Each run is a fresh process; 3 runs per network and system.],
)

#figure(image("results/speed_memory.png", width: 100%), caption: [Forward pass, proving time and peak memory against the size of the network (both axes logarithmic; LuminAIR at tt-zkml's parameters). LuminAIR's lines end where it ran out of memory (and, for the largest network, where its table is larger than stwo can commit).])

= The forward pass <forward>

#table_forward

#v(2pt)
*The ratio grows from 66 to about 10,000*, because the time on the device hardly moves (0.06 to 0.60 ms: these networks are small for it, and most of the time is the fixed cost of a call) while LuminAIR's grows with the number of products.

#warn[*The two columns are not the same kind of work.* tt-zkml's number is one inference on the card, including sending the input and reading back the execution trace (the accumulators of every layer). LuminAIR's number is its `gen_trace` step: it executes the graph in fixed point *and* fills the tables of the proof, one row per product; its interface does not separate the two. So this is "what each system needs before it can start proving", not a comparison of two bare inferences. The first forward pass of tt-zkml in a process also compiles the kernels (80 ms to 1.2 s here, cached afterwards) and is not counted.]

= Proving <prove>

#table_prove

#v(2pt)
- *At the same parameters tt-zkml is 2.7 to 22 times faster*, and the gap grows with the width of the layers.
- Even against LuminAIR *as shipped*, whose 3 queries make the proof far cheaper (and far weaker), tt-zkml is 1.4 to 12.7 times faster.
- tt-zkml's time includes rebuilding the witness on the CPU from the floats and the device trace.

*Why* (from the two designs; not measured separately). LuminAIR turns a matmul into one trace row per product: batch #sym.times inputs #sym.times outputs rows in its multiplication table (its largest table has 2#super[20] rows for 0.59 M products and 2#super[23] for 6.3 M), every row with lookup links to the rows that produce and consume its values. tt-zkml has one row per output element, with the K products of that element as columns: about K times fewer rows, and no links between them.

Forward pass and proving together, which is the time from input to proof:

#table_total

= Memory <memory>

#table_memory

#v(2pt)
LuminAIR's memory is what ended its range here: 109 GiB for 16.8 M multiply-adds, and more than the 249 GiB of the container for 50.3 M at tt-zkml's parameters (at its own default parameters it proves that network, in 126 GiB). That is a limit of the machine. The largest network, 268 M multiply-adds, is beyond LuminAIR at any memory: its multiplication table would have more rows than the circle group of stwo has (`log_size <= M31_CIRCLE_LOG_ORDER` fails), where tt-zkml, with one row per output element, proves it in 35.6 GiB.

= Verification and proof size <verify>

LuminAIR at the same parameters as tt-zkml:

#table_verify

#v(2pt)
*Here LuminAIR is ahead.* Its proofs are 0.34 to 1.1 MiB and verify in 3 to 7 ms, whatever the network; tt-zkml's are 0.35 to 7.3 MiB and verify in 3 to 183 ms. Two reasons: tt-zkml has several components per layer (matmul, requantization, the weights), each of which adds its openings to the proof, where LuminAIR has one table per kind of operation whatever the number of layers; and tt-zkml's verifier rebuilds the quantization of the public input and the constant tables, which grows with the batch and the width. (As shipped, with 3 queries, LuminAIR's proofs are 18 to 46 KiB.)

= Precision <precision>

Both replace the floats of the network by integers, in different ways:

#tbl((auto, 1fr, 1fr),
  [], [*tt-zkml*], [*LuminAIR*],
  [Numbers], [8-bit integers (7 bits and a sign) with a power-of-two scale *per tensor*, chosen from its largest value], [fixed point with *12 fractional bits* in a 31-bit field element, one scale for everything],
  [Between layers], [the 32-bit accumulator is requantized to 8 bits], [a product is rounded back to 12 fractional bits],
  [Range], [any: the scale follows the tensor], [a product must stay below 2#super[31] / 2#super[24] = 128 in real terms],
)

The output of each against the same network in 64-bit floats: the relative RMS error, sqrt(#sym.sum err#super[2] / #sym.sum ref#super[2]), and the share of the rows of the batch whose largest output is at the same position as in the reference.

#table_precision

#grid(columns: (1fr, 1.15fr), gutter: 12pt, align: horizon,
  image("results/precision.png", width: 100%),
  [
    - *LuminAIR is 6 to 24 times more precise.* tt-zkml's error is 1.4 to 3.6 %, LuminAIR's 0.06 to 0.34 %.
    - Both grow with the depth: every layer rounds again. The 8-layer network is tt-zkml's worst.
    - bf16 input costs tt-zkml little more than f32.
    - "The same argmax" is a hard test on these networks: the weights are random, the outputs of a row are close to each other, and a row changes when two of them differ by less than the error. A trained classifier has larger margins.
  ],
)

#note[The precision and the speed are two sides of one choice. LuminAIR's numbers are field elements whose products are range-checked one by one, which is what the tables of @prove and @memory show. tt-zkml's 8 bits are what makes the device's int8 matmul and its short range checks possible.]

= Networks that end in a softmax <softmax>

The same networks with a softmax over the outputs of the last layer, per row of the batch. In tt-zkml it is the integer softmax of `softmax.pdf` (a table of exp, an exact division, computed on the device). In LuminAIR it is luminal's `softmax`, exp(x - max) / sum, which LuminAIR proves with its exp2, reciprocal, max and sum components.

== Forward pass

#table_forward_softmax

== Proving

#table_prove_softmax

== Memory

#table_memory_softmax

== Verification and proof size

#table_verify_softmax

#v(2pt)
*Time and memory are close to those of the networks without a softmax*: the softmax is work per batch row and class, against batch #sym.times inputs #sym.times outputs for a matmul. Each system is compared here with *itself*, the same network with and without the softmax: adding the softmax costs tt-zkml up to 14 % more proving time (for example 174 ms instead of 153 ms for 32 x 64-128-64-32; 1 % for the 1024 classes at a batch of 128, 31.6 s instead of 31.4 s), and it costs LuminAIR up to 11 % more (552 ms instead of 499 ms for 32 x 64-64-32). The ratios between the two systems stay where they were (6 to 22 times at the same parameters). LuminAIR ran out of memory at the same networks. tt-zkml's proofs grow with the softmax (15 columns per class and batch row): 27.5 MiB for 1024 classes at a batch of 128, against 7.3 MiB without it.

== Precision

The outputs are now probabilities, compared with the softmax of the float network:

#table_precision_softmax

#warn[*tt-zkml's softmax loses its precision as the number of classes grows.* Its output is an 8-bit integer in units of 1/128. These networks have random weights, so the probabilities of a row are all of similar size, about 1 / (number of classes): with 32 classes that is 4 units of the output (5 to 11 % error), with 256 classes half a unit (42 %), with 1024 classes an eighth of a unit, and nearly every output is 0 (87 %). The largest output is then shared by many classes, which is why "the same argmax" falls to 32 %. LuminAIR keeps 12 fractional bits and stays between 0.2 and 2.8 %.

This is the worst case for an 8-bit output: a flat distribution over many classes. A trained classifier puts most of the probability on a few classes, which 1/128 resolves; and the class with the largest *logit* can be read from a network without the softmax (the tables of @precision), where tt-zkml agrees with the float network in 94 to 100 % of the rows. But a use that needs small probabilities over many classes is outside what 8 bits can say.]

= Trained networks: MNIST <mnist>

Everything above uses random weights, which say little about accuracy: they are the worst case for the softmax (@softmax), and a deep random network has no signal left to compare (its output in floats goes to zero after about 64 layers). So the same comparison was made with networks *trained* on MNIST.

#tbl((auto, 1fr),
  [*The networks*], [Fully connected, *without bias* (tt-zkml has none), ReLU, a softmax at the end; trained in floats with PyTorch (`benchmarks/mnist/train.py`), 8 epochs, one run each. The 784 pixels are padded with zeros to 800 inputs; there are 32 outputs, of which only the first 10 are ever a target. Two ordinary networks of 3 layers, and a series of one width (64) at 8, 32, 128, 512 and 1000 layers.],
  [*The deep ones*], [A plain network of hundreds of layers without bias, normalization or skip connections does not train from a random start. Their hidden layers start as the identity plus a little noise and are trained from there; all reach 96 to 98 % in floats.],
  [*What is measured*], [The accuracy on 9,984 test images (312 batches of 32) in floats, with tt-zkml and with LuminAIR; how often the class is the one the float network gives; the error of the output probabilities; and the times of one batch.],
)

== Accuracy

#table_mnist_accuracy

#figure(image("results/mnist_depth.png", width: 62%), caption: [The networks of width 64. The numbers are tt-zkml's accuracy. LuminAIR could be run to 128 layers on this machine, where it lies on the float line.])

- *Up to 32 layers tt-zkml has the accuracy of the float network* (at most 0.06 points below it), with f32 and with bf16 input. At 128 layers it is 0.4 points below.
- *At 512 and 1000 layers it does not:* 80.8 % and 65.5 % against 96.7 % and 96.0 %. The rounding of every layer to 8 bits adds up, and at that depth it changes the answer.
- *LuminAIR is within 0.01 points of the float network* at every depth it could be run (128 layers here, for memory: 116 GiB there).

== How far the outputs are from the float network

The relative RMS error of the output probabilities over the whole test set, and the share of the images that get the same class as from the float network:

#table_mnist_error

#v(2pt)
With trained weights the error of tt-zkml's probabilities is 1.2 to 4 % at ordinary depths, not the 42 to 87 % of the random networks of @softmax: a trained classifier puts its probability on a few classes, which steps of 1/128 resolve. It grows with the depth: 2.5 % at 8 layers, 4.1 % at 32, 10.8 % at 128, and much faster after.

#warn[*The 512- and 1000-layer results are those of these networks, not a law.* Their layers stay close to the identity (that is how they could be trained at all), so every layer changes the signal only a little, and a rounding error of fixed size per layer may weigh more here than in a network trained another way. And the two input formats of tt-zkml differ by 7 points at 1000 layers (65.5 % with f32, 72.2 % with bf16), with no explanation found: at that depth the result is sensitive to small differences. One training run per network, one dataset.]

== Time and memory for one batch of 32

LuminAIR at tt-zkml's parameters; one run each.

#table_mnist_speed

#v(4pt)
#table_mnist_proof

#v(2pt)
The same picture as with random weights: the forward pass 1,100 to 3,500 times faster on the device, proving 9 to 16 times faster, 12 to 30 times less memory; LuminAIR's proofs smaller and faster to verify. tt-zkml's 1000-layer network is run in 10 ms and proven in 26 s, in 27 GiB; its proof has 285 MiB.

#note[One run each, and the load of the host was high when this run started (a load average of 7), so these times are less clean than those of the sections above; the 3-layer networks of this section have layers of 800 inputs, which the earlier ones do not.]

= The dense MNIST networks of ZKML-Benchmark <zkb>

ZKML-Benchmark (`github.com/Guy1m0/ZKML-Benchmark`, revision `a525e24`) compares EZKL, zkml, circomlib-ml and opML on six small MNIST networks. Its three fully connected ones run here with the weights its author trained; its three convolutional ones are not run here (tt-zkml has had convolutions since 2026-12-17, see @vgg).

#tbl((auto, 1fr),
  [*The networks*], [196-25-10, 784-56-10 and 196-24-14-10: dense layers *with bias*, ReLU on the hidden layers; 5,185, 44,530 and 5,228 parameters. 196 inputs are the image reduced to 14 #sym.times 14 as upstream does it. `benchmarks/zkml_benchmark/convert.py` fetches the repository and writes the networks and the test set; the weights (GPL-3.0) are not in tt-zkml's repository.],
  [*What is proven*], [The 10 outputs of the last layer, as in upstream's circom circuits; the class is the largest of them. (Upstream's models end in a softmax, which does not change the class.)],
  [*tt-zkml*], [Every width padded with zeros to a multiple of 32 (224-32-32, 800-64-32, 224-32-32-32), which leaves the 10 outputs as they are in floats. A batch of 32 images per proof, its smallest. Activations of 7 bits, and of 10 bits (the weights stay at 7).],
  [*LuminAIR*], [The widths as they are, at tt-zkml's parameters; a batch of 32, and one image per proof, which is what upstream measures.],
  [*What is measured*], [On 9,984 test images: the accuracy, and the share of images whose class is not that of the float network (upstream's "accuracy loss"). The times are the median of 3 runs. 2026-12-16.],
)

== Accuracy

#table_zkb_accuracy

#v(2pt)
- *The accuracy on the test set moves by at most 0.1 points* in every case.
- tt-zkml changes the class of 0.3 to 0.9 % of the images with 7-bit activations and of 0.07 to 0.6 % with 10-bit activations: 10 bits help the two networks of two layers clearly and the one of three layers only a little. LuminAIR changes at most 0.01 %.

== Time and memory

#table_zkb_speed

#v(2pt)
For the same 32 images tt-zkml proves 4.5 to 8 times faster than LuminAIR with 4 to 10 times less memory. 10-bit activations cost 4 to 18 % more proving time (the 18 % is 20 ms on the smallest network).

== Next to the published numbers

#table_zkb_published

#warn[*The published rows were not run here.* They are copied from upstream's `benchmarks/benchmark_results.csv` (testing size 2500): its author's machine, one image per proof, other proof systems at their own security levels, and opML is a fraud proof, not a zero-knowledge proof. They are here for orientation, not as a measured comparison. tt-zkml's rows are a batch of 32 images in one proof; it has no row for one image.]

= The MLP suites of "The Cost of Intelligence" <modulus>

Modulus Labs' paper (eprint 2026/1063, first published in January 2023) does not compare zkML tools: its authors wrote the same MLPs as circuits in six proof systems (Groth16, Gemini, Winterfell, Halo2, Plonky2, zkCNN) and measured proving time and memory for one input per proof. Its two suites of networks are run here.

#tbl((auto, 1fr),
  [*Parameter count suite*], [12 networks of 49 thousand to 18 million parameters: 20 layers from 32 inputs to 100 outputs, or 30 layers from 784 inputs to 1000 outputs, the widths growing from layer to layer (up to 1773 #sym.times 1773).],
  [*Depth suite*], [14 networks of 3 to 500 layers of 100 and 200 units in turn, 32 inputs and 100 outputs up to 40 layers, 784 and 1000 from 50 layers on.],
  [*Layers*], [A bias on every layer, ReLU on all but the last. The widths of every layer are read from the paper's benchmark code (`github.com/Modulus-Labs/benchmarking_master`, by `benchmarks/modulus/architectures.py`); the parameter counts of all 26 agree with the paper's appendix. *The weights are generated here* (the paper's are not published), like those of @setup, with a bias uniform in #sym.plus.minus 1 / sqrt(K).],
  [*tt-zkml*], [A batch of 32 inputs per proof, its smallest. The widths are padded with zeros: to multiples of 32 on one core. A layer whose weights do not fit the memory of one core needs a grid of cores, and a grid of C columns needs every width to be a multiple of 32 C; the benchmark takes the smallest padding of 32, 64, 128, 256, 512 with which the network runs. Activations of 7 and of 10 bits.],
  [*LuminAIR*], [The widths as they are (the same function: the padding is zeros), at tt-zkml's parameters, for 32 inputs and for one. Not tried beyond 64 million multiply-adds, which is more than fits its memory here (@memory).],
  [*The machine*], [The same: 16 threads and a limit of 249 GiB of memory; median of 3 runs. 2026-12-16. The paper used 128 GB and gives its results as charts, which are not repeated here.],
)

== Parameter count suite

#table_modulus_params

#v(4pt)
#table_modulus_params_more

== Depth suite

#table_modulus_depth

#v(4pt)
#table_modulus_depth_more

#v(2pt)
"out of memory": the prover ran out of the memory of the container (249 GiB; a LuminAIR run is given 90 % of it). "does not run": the device refuses the network. †: with 10-bit activations (the network does not run with 7). "not tried": more multiply-adds than LuminAIR fits here. The multiply-adds of tt-zkml are those of what it runs: the padded widths, times 32 inputs. The errors are relative RMS errors of the outputs against the network in floats.

== What this shows

- *tt-zkml proves every network the device runs:* 21 of the 26 with 7-bit activations and 24 with 10 bits, up to 500 layers (92 s, 94 GiB) and 11.2 million parameters (140 s, 149 GiB, 10 bits). With 31 GiB it stopped at 150 layers and 2.2 million parameters.
- *The same 32 inputs:* where both ran, tt-zkml proves them 6 to 13 times faster than LuminAIR, which runs out of memory from about 37 million multiply-adds on. Per input, tt-zkml's batch costs 7 to 21 times less than a LuminAIR proof of one input.
- *One input, which is what the paper measures:* tt-zkml has no batch below 32. From about half a million parameters on, a single LuminAIR proof is finished sooner than tt-zkml's batch (1.79 s against 4.49 s) and with less memory, and LuminAIR proves all 26 networks that way (18 million parameters in 67 s and 122 GiB), where the range of tt-zkml is ended by the device, not by the prover.
- *The forward pass* on the card takes 0.14 to 19 ms for 32 inputs, for every network the device accepts, including the one of 500 layers.
- *Precision:* the error of the outputs is 2 to 12 % with 7-bit activations, 1 to 5 % with 10-bit activations, and 0.15 to 2.9 % with LuminAIR. Generated weights are the hard case (@limits). 10-bit activations cost up to 5 % more proving time.

== The four largest networks <modulus-large>

The tables above are of 2026-12-16, when the device refused the networks of 7.8 million parameters and more with 7-bit activations, and the two largest with any: their layers do not fit the memory of the cores of the program of fully connected networks. Since 2026-12-17 a model whose tensors do not fit goes to another program of the device by itself, the one that runs convolutional networks (@vgg): it keeps the output of every layer in DRAM and takes a layer in pieces that fit a core, so the size of a tensor does not matter. The four networks the device refused were run that way, with 7-bit activations.

#table(columns: (4.2cm, 1fr, 1fr, 1fr, 1fr), inset: 4pt, stroke: 0.4pt + luma(170), align: (x, y) => if x == 0 { left } else { right },
  [Parameters], [*7.8 M*], [*11.2 M*], [*14.8 M*], [*18.3 M*],
  [Layers], [30], [30], [30], [30],
  [Widest layer], [1124 #sym.times 1124], [1369 #sym.times 1369], [1586 #sym.times 1586], [1773 #sym.times 1773],
  [Multiply-adds, 32 inputs], [262 M], [373 M], [490 M], [604 M],
  [Forward pass on the device], [2.8 ms], [2.3 ms], [2.5 ms], [2.7 ms],
  [Differences device / CPU], [0], [0], [0], [0],
  [Proving], [120 s], [163 s], [204 s], [246 s],
  [Peak memory], [65 GiB], [95 GiB], [122 GiB], [146 GiB],
  [Proof size], [42.5 MiB], [49.7 MiB], [56.3 MiB], [62.0 MiB],
  [Verification], [1.6 s], [1.9 s], [2.5 s], [2.7 s],
)

#v(2pt)
A batch of 32 inputs per proof, the widths padded with zeros to multiples of 32 (no wider padding: this program needs none), a bias on every layer, generated weights. Checked like the networks of @vgg: every scaler, every accumulator and the output of the device against the execution on the CPU, and the proof is made from the device's trace. On the machine of @vgg (two EPYC 7352, 503 GiB, shared), not the one of the tables above; one run each, so the forward passes scatter by a few tenths of a millisecond. `tt-zkml/lib/tt-zkml/examples/modulus_large.rs`.

So with 7-bit activations the device no longer refuses any of the 26 networks, and the four it refused are proven, to the end of the paper's parameter suite: 18.3 million parameters for 32 inputs in 4 minutes and 146 GiB. Per input that is 7.7 s, against the 67 s of a LuminAIR proof of one input measured above (on the other machine). The network of 11.2 million parameters, which the table above has with 10-bit activations only (140 s, 149 GiB, padded to 256), takes 163 s and 95 GiB with 7 bits and a padding to 32.

== Next to the six proof systems of the paper

The paper gives its results as charts of proving time and memory. The proving times below are *read off those charts* (figures 2 and 3 of version 1.2), so they are approximate: a few percent, more where the points of a chart lie on each other. A dash is a network for which the chart has no point for that system.

#table_modulus_paper_params

#v(4pt)
#table_modulus_paper_depth

#v(2pt)
- *LuminAIR, one input,* lies with the two fastest systems of the paper, Plonky2 and zkCNN, over the whole range, and well ahead of Groth16, Gemini, Halo2 and Winterfell.
- *tt-zkml per input,* its batch of 32 divided by 32, is 10 to 30 times below Plonky2 and zkCNN on the networks it proves (587 ms against about 10 s at 2.2 million parameters).
- *tt-zkml for one proof:* who needs one input still pays for 32. Then it is about level with Groth16 and Gemini, faster than Halo2, and 2 to 3 times slower than Plonky2, zkCNN and LuminAIR.
- *Range:* Halo2, Plonky2 and zkCNN reach 18 million parameters and 350 to 500 layers in the paper, with 128 GB. Here, with 249 GiB, LuminAIR proves all 26 for one input, and tt-zkml everything the device runs: up to 4.1 million parameters (11.2 million with 10-bit activations) and 500 layers.

*Proof size.* The paper does not measure it (nor verification); its only number is that Plonky2 gives proofs of about 70 kB after a step of recursion. Measured here on these suites: tt-zkml #modulus_proof_tt for 32 inputs, growing with the number of layers (every layer has its own components, each with its openings); LuminAIR #modulus_proof_luminair for one input. For orientation, from general knowledge and not from the paper: a Groth16 proof has a constant size of a few hundred bytes. So tt-zkml's proofs are by far the largest of these.

#warn[*This is orientation, not a measurement.* The paper's machine is another (AMD EPYC 7R32 on AWS, 128 GB; here a Ryzen 7 9700X with 16 threads and 249 GiB). Its times leave out witness generation and pre-processing; tt-zkml's include rebuilding the witness. Its circuits have their own fixed-point scaling and each system its own security level; tt-zkml proves a network quantized to 8 bits at 118 queries. Its implementations are those of early 2023. And the weights differ: the paper's are not published.]

#warn[*Limits of the operation that this suite found.*
  - *Padding.* The paper's widths are not multiples of 32: 100 becomes 128 and 200 becomes 224, which is 43 % more multiply-adds in the depth suite. The networks with wide layers need a grid and are padded to 64, 128 or 256: the one of 4.1 million parameters is run with 224 million multiply-adds instead of the 139 million of a padding to 32: 39 s and 46 GiB.
  - *Networks the device refused (until 2026-12-17: @modulus-large).* With 7-bit activations, those from 7.8 million parameters on: a grid takes at most 1024 inputs per layer at 7 bits, and their layers are wider. With both, the two largest (15 and 18 million parameters), whose layers do not fit the cores with any padding up to 512.
  - *The batch of 32.* It is what makes tt-zkml's proof of a large network 32 times the work the paper's question asks for.]

= Convolutional networks: VGG and ResNet-18 on CIFAR-10 <vgg>

The networks above are fully connected. tt-zkml also runs and proves convolutional networks; the four VGG networks, at the size zkCNN runs them, and ResNet-18 are measured here. LuminAIR is not part of this section: these networks were run with tt-zkml only. Generated from `benchmarks/results/cnn_cifar_raw.txt` (`NAME=cnn_cifar MODELS="vgg11-cifar vgg13-cifar vgg16-cifar vgg19-cifar resnet18" cnn/run.sh`); one run per network. @cnn has the same measurements with more columns, for networks up to the size of ImageNet.

#tbl((auto, 1fr),
  [*VGG*], [VGG11, VGG13, VGG16 and VGG19 for CIFAR-10: 3 #sym.times 3 convolutions with the padding 1 (8, 10, 13 and 16 of them, 64 to 512 channels), a 2 #sym.times 2 max pooling behind each of the five groups, then fully connected layers 512 - 512 - 10.],
  [*ResNet-18*], [The network of He et al. as it is used for 32 #sym.times 32 images: a 3 #sym.times 3 convolution of 64 channels, four groups of two residual blocks of 64, 128, 256 and 512 channels, an average over the 4 #sym.times 4 map and a fully connected layer of 10 outputs. A block is $"relu"("conv"("relu"("conv"(x))) + "shortcut"(x))$; the shortcut is $x$, and where a group halves the map and doubles the channels a 1 #sym.times 1 convolution with the stride 2 that reads what the block's first convolution reads. The average is a depthwise convolution with the weights 1/16.],
  [*Both*], [A bias on every layer with weights, ReLU on all but the last. *The weights are generated here*, like those of @setup; the image is 32 #sym.times 32 #sym.times 3 values uniform in \[0, 1).],
  [*One image per proof*], [Not a batch of 32: a row of the execution is an output position of the image, and a 32 #sym.times 32 map has 1024 of them. (The device takes several images at once; the proofs here are of one.)],
  [*On the device*], [The whole network is one program on a grid of cores, chosen for the network (the rows of positions and the columns of output channels of every layer are split over them). The output of every layer is kept in DRAM as a map, a row per position; a convolution reads its windows from that map in place, a layer that reads or adds an earlier layer (the shortcuts) reads that layer's map, and a layer is run in pieces that fit a core. The accumulators of every layer are read back for the proof.],
  [*On the CPU*], [The same integers with AVX-512 VNNI (`VPDPBUSD`), with 1 thread and with a thread per core: the code of @cnn. It was written for this comparison and is not a tuned implementation.],
  [*What is checked*], [Every scaler, every accumulator of every layer and the output of the device against the CPU's: no difference in any of the five. The proof is made from the device's trace and verified; the proven output is the device's.],
  [*The proof*], [Against the certified commitment of the model: the committed quantized weights, with the certificate that they are the quantization of the committed floats, made once per model. The products of a layer are checked with a random combination.],
  [*The machine*], [Another one than in the sections with LuminAIR: #cnn_cifar_machine (one of its four cards is used). `tt-zkml-bench cnn`.],
)

#table_cnn_cifar_summary

#v(2pt)
The peak memory is the largest resident memory of the process over the post-processing and the proof. "Post-processing": the witness out of the trace and the columns of the proof, as in @cnn.

- *The forward pass* is one launch of the device, #cnn_cifar_forward, of which #cnn_cifar_program is the program on the card; the rest is the input sent to the card, the accumulators read back and copied into the trace, and the poolings of the host. The card is #cnn_cifar_faster times faster than the CPU's best run.
- *Proving* takes #cnn_cifar_prove (the post-processing and the proof) and #cnn_cifar_memory for one image; the proofs, #cnn_cifar_size, are not succinct. ResNet-18 has more multiply-adds than VGG19 and a smaller proof: more of them are in layers of few rows.
- *Once per model:* the commitment with its certificate, #cnn_cifar_commit and 17 to 19 GiB, which is more than a proof needs. A verification with the key the verifier keeps takes #cnn_cifar_verify_key (the first one checks the certificate too).
- *Against the first measurement of these networks* (2026-12-17, on another machine, before the products were checked with a random combination, before the commitment of the quantized weights, and with the device's first program for convolutions): the forward pass took 1.8 to 3.8 ms, proving 2 to 5 minutes and 59 to 119 GiB, the proofs were 65 to 138 MiB, and the networks of ImageNet's size were out of reach. They are in @cnn now.
- *Limits.* A network of convolutions has 7-bit activations on the device, one image is one proof, and a bf16 model runs with its floats rounded on the host.

== The models of this document

#tbl((auto, 1fr, auto),
  [*Models*], [*What they are*], [*Section*],
  [The sweep], [Fully connected, ReLU, generated weights, growing size], [@forward to @precision],
  [The sweep with a softmax], [The same with a softmax as the last layer], [@softmax],
  [MNIST, trained], [Fully connected networks trained on MNIST, up to 1000 layers], [@mnist],
  [ZKML-Benchmark], [Its three dense MNIST networks, with the weights of its author], [@zkb],
  [Modulus Labs], [The 26 MLPs of "The Cost of Intelligence": 49 thousand to 18 million parameters, 3 to 500 layers], [@modulus],
  [VGG], [VGG11, VGG13, VGG16 and VGG19 on CIFAR-10: convolutions and max pooling], [this section],
  [ResNet-18], [On CIFAR-10: residual blocks with identity and projection shortcuts, an average pooling], [this section],
  [Networks of convolutions, all the way], [LeNet-5, ResNet-20, VGG16 on CIFAR-10, VGG16, VGG19 and ResNet-50 on ImageNet: the CPU against the card, the proof, the verifier], [@cnn],
  [Other zkML tools], [EZKL, zkml, zkCNN, DeepProve, zkGPT, zkLLM, ZKTorch: their published numbers, not run here], [@others],
)

= Against ordinary float execution with tt-metal <float>

The comparisons above are between two provers. This one asks what a proof costs at all: the same networks on the same card, once as an ordinary float network with tt-metal and once with tt-zkml, so that the result can be verified. Generated from `benchmarks/results/float_vs_zk_raw.txt` (`float_vs_zk/run.sh`); one run per network.

#tbl((auto, 1fr),
  [*The networks*], [The sweep of @setup (with and without a softmax), the trained MNIST networks of @mnist and @zkb, and the two suites of @modulus. A batch of 32, or 64 and 128 where the name says so.],
  [*tt-metal*], [`ttnn.linear` in bfloat16 with the weights on the device, ReLU on every layer but the last, a softmax at the end where the network has one. The widths are the network's own. Run two ways. *Layer by layer:* an operation per layer, each started from Python, so the host and the device talk for every layer. *One command:* the same operations recorded once as a trace of tt-metal (`begin_trace_capture`) and replayed by one command (`execute_trace`): the device runs the layers one after the other without the host, as tt-zkml runs its network as one program. The outputs of the two are the same, bit for bit. *The ratios are against the second:* it is the fair one, and the first is what the calls of a layer-by-layer program cost. (A trace is still a program per layer, started by the device's dispatcher; it is not one kernel for the whole network.)],
  [*The machine*], [#fvz_machine; the networks were run again here on 2026-12-21 for the second way of tt-metal, so the times of this section are not those of the sections with LuminAIR.],
  [*tt-zkml*], [f32 input and 7-bit activations (10 for the two Modulus networks that do not run with 7), the widths padded as in @modulus: the forward pass with its execution trace, then the proof on the CPU.],
  [*Time*], [One forward pass from the floats on the host to the result on the host (the mean of a loop of 6 seconds, after the kernels are compiled). "Execute + prove" adds the time of the proof. Verification is the verifier's work and is not counted.],
  [*Error*], [Relative RMS error of the outputs against the network in 64-bit floats, on the batch. The difference is in percentage points; negative means that tt-zkml is closer.],
  [*Power*], [In watts: what the chip and the CPU draw together while the work is done. The chip: read from the sensors of the cards while the forward pass runs in a loop, and while the CPU proves (#fvz_chip_w, the same whether a network runs or not once the device is open). The CPU: its busy cores at #fvz_cpu_watt. For tt-zkml it is the mean over the forward pass and the proof.],
)

#warn[*The power of the CPU is an estimate, not a measurement.* The container exposes no energy counter of the processor, so the number of busy cores (CPU time over elapsed time) is multiplied by the package limit of the processor over its cores (#fvz_cpu_watt on this machine). The power of the chip is measured. The energy of a batch is the power times the time, so it differs between the two by about the ratio of the times times the ratio of the powers.]

== The sweep
#table_fvz_sweep

== The sweep with a softmax at the end
#table_fvz_sweep_softmax

== MNIST, trained
#table_fvz_mnist

== The dense MNIST networks of ZKML-Benchmark
#table_fvz_zkml_benchmark

== The trained networks, step by step: time, precision, power

The power of tt-zkml in the tables above is one number, the mean over its forward pass and its proof. Here the three things that are done are apart, for the trained networks (a batch of 32): the float execution on the card, tt-zkml's execution on the card, and the proof on the CPU.
#table_fvz_trained_steps

#v(2pt)
The power is the chip and the host's CPU together while the step runs: the chip #fvz_chip_w (measured; it is the same whether it runs a float network, a network of tt-zkml, or nothing while the CPU proves), the CPU its busy cores at #fvz_cpu_watt (an estimate). The float execution draws #fvz_steps_w.float, tt-zkml's execution #fvz_steps_w.zk (the host is busy on one to three cores in both), the proof #fvz_steps_w.proof (most of the cores), for thousands of times longer. The error is against the network in 64-bit floats; at 512 and 1000 layers both have lost it.

#pagebreak(weak: true)
== Modulus, parameter count suite
The names are the numbers of parameters.
#table_fvz_modulus_params

== Modulus, depth suite
#table_fvz_modulus_depth

#v(2pt)
"does not run": the device refuses the network for tt-zkml (the circular buffers of the weights do not fit the memory of the cores, @modulus). The MNIST models are stored with padded widths (800 inputs, 32 outputs) and run so on both sides.

== What it shows

#good[
  On the #fvz_networks networks that run with both:
  - *Run as one command, the float network is faster than tt-zkml on every network.* tt-zkml's forward pass, with the trace a proof needs, takes #fvz_execute.min to #fvz_execute.max of tt-metal's time (median #fvz_execute.median): 1.2 to 2 times on the sweep and the trained MNIST networks, 2 to 6 times on the Modulus suites, the most on the deepest (500 layers: 22 ms against 3.7 ms).
  - *What the calls per layer cost.* tt-metal layer by layer takes #fvz_trace.min to #fvz_trace.max of its own time as one command (median #fvz_trace.median), #fvz_trace.deepest for #fvz_trace.deepest_layers layers. Against that way of running it, which the first version of this section had, tt-zkml is the faster one on 51 of the 53 networks; that was the host talking to the device for every layer, not the float arithmetic.
  - *The proof is the cost.* A float forward pass takes 67 µs to 4.7 ms and a proof 53 ms to 70 s: execution and proof together are #fvz_total.min to #fvz_total.max of the float execution (median #fvz_total.median). The ratio grows with the number of parameters; over the depth suite it is between 4,000 and 11,000.
  - *Power.* tt-zkml draws #fvz_power.min to #fvz_power.max of the power of the float execution (median #fvz_power.median): the same chip, and a CPU that is busy on most of its cores while it proves, where a float execution keeps one or two busy. It draws that for thousands of times longer.
  - *Precision.* With 7-bit activations tt-zkml is 0.5 to 6 points further from the float network than bfloat16 on most networks, and far further with a softmax over many outputs (@softmax). With 10-bit activations it is slightly closer than bfloat16. In very deep trained networks (512 and 1000 layers) both have lost the float network.
]

= Against the same network on the CPU with AVX-512 VNNI <cpu>

@float compares tt-zkml with a float network. This section asks whether the card is worth it for the execution itself: the *same quantized network*, executed on the CPU with the vector instructions made for int8 inference, and on the card. Generated from `benchmarks/results/cpu_vs_zk_raw.txt` (`cpu_vs_zk/run.sh`); one run per network.

#tbl((auto, 1fr),
  [*The networks*], [Those of @float, with the same padding and the same activation bits.],
  [*CPU*], [The network tt-zkml runs, not a float one (`tt-zkml-bench/src/cpu.rs`): weights quantized once to 7 bits and a sign, int32 accumulators, the matrix products with `VPDPBUSD` (`VPDPWSSD` with 10-bit activations), the rows of the batch on the threads; the scalers, the rounding, ReLU and the softmax are the library's own code. With 1 thread and with all 16 (8 cores).],
  [*The same integers*], [Every run compares the CPU's result with the device's trace: the scalers, the accumulators of every layer, the output. They are equal on all #cvz_same of the #cvz_networks networks that the card runs. So the error against the float network is the same, and a proof can be made from either execution: proving is the same work on the CPU for both and is not run here.],
  [*Time*], [One forward pass from the floats to the output with the accumulators of every layer (the mean of a loop of 4 seconds). The ratio is tt-zkml over the faster of the two CPU runs: below 1, the card is faster.],
  [*Power*], [In watts. The CPU: an estimate, its busy cores at 11 W each, at most 88 W (nothing measures it; the package limit of the Ryzen 7 9700X this suite ran on, over its cores). tt-zkml: the chip, read from the sensors of the cards, plus the host's CPU at the same estimate.],
)

== The sweep
#table_cvz_sweep

== The sweep with a softmax at the end
#table_cvz_sweep_softmax

== MNIST, trained
#table_cvz_mnist

== The dense MNIST networks of ZKML-Benchmark
#table_cvz_zkml_benchmark

== Modulus, parameter count suite
The names are the numbers of parameters.
#table_cvz_modulus_params

== Modulus, depth suite
#table_cvz_modulus_depth

#v(2pt)
"does not run": the device refuses the network (the circular buffers of the weights do not fit the memory of the cores); the CPU runs it with the same padding.

== What it shows

#good[
  On the #cvz_networks networks that the card runs:
  - *The same result.* The integers of the CPU and of the card are equal on all #cvz_same: the accumulators of every layer, the scalers, the output.
  - *Time.* tt-zkml on the card takes #cvz_time.min to #cvz_time.max of the faster CPU run (median #cvz_time.median); the card is faster on #cvz_card_faster of the #cvz_networks.
  - *Where the CPU is faster:* small networks (2 to 6 times at a few thousand parameters: a run on the card has a fixed cost of about 50 µs, and the CPU needs 10 to 40 µs for the whole network), and the Modulus depth suite (about 1.4 to 1.7 times: many small layers).
  - *Where the card is faster:* wide layers and large batches (0.7 to 0.8 of the CPU's time at 64 x 512 and 128 x 1024, 0.38 at 11 million parameters, with all 16 threads of the CPU busy), and the deep narrow trained MNIST networks (0.7 to 0.8, against one thread: more threads make the CPU slower there).
  - *Power.* Where the CPU is fastest with one thread it draws about 15 W by the estimate, against about 80 W for the card and its host. Where it needs all its threads it is at its 88 W limit, about 10 % above the card.
  - *With the proof, the execution does not matter:* adding the proving time to both, the two differ by a factor of #cvz_with_proof. The card does not make a proof cheaper, and the CPU does not either.
]

#note[The CPU code was written for this benchmark: plain VNNI dot products, four outputs at a time, the rows of the batch on the threads, no cache blocking and no tuning per shape. A tuned int8 inference library may be faster on the large layers. The two largest Modulus networks, which the card refuses, run on the CPU in 5.7 and 6.6 ms.]

= Networks of convolutions, all the way: the CPU, the card, the proof <cnn>

@cpu asks whether the card is worth it for fully connected networks, and @vgg has VGG and ResNet-18 on CIFAR-10. This section takes networks of convolutions, up to VGG16, VGG19 and ResNet-50 at the size of ImageNet, all the way: the same quantized network on the CPU and on the card (time, power, energy, and what the transfers between the host and the card cost), then the proof of the card's execution (the post-processing on the host, the proof, its memory and size) and the verifier. Generated from `benchmarks/results/cnn_raw.txt` (`cnn/run.sh`); one run per network, one image per pass (VGG19 was run on its own, an hour after the others).

#tbl((auto, 1fr),
  [*The machine*], [Another one than in the sections with LuminAIR: #cnn_machine. One of its four cards is used.],
  [*The networks*], [LeNet-5 with max pooling (28 #sym.times 28); ResNet-20 (32 #sym.times 32: three groups of three basic blocks, 1 #sym.times 1 shortcuts with the stride 2); VGG16 for CIFAR-10 (512 - 512 - 10 behind the convolutions) and for ImageNet (224 #sym.times 224, 4096 - 4096 - 1000), and VGG19 for ImageNet; ResNet-50 for ImageNet (bottleneck blocks 3 - 4 - 6 - 3, the stride on the 3 #sym.times 3 convolution, projections). *The weights are generated* (as in @setup), with a bias in every layer with weights. Two things are not the original ResNet-50: the pooling behind its first convolution is the library's 2 #sym.times 2 max pooling (not 3 #sym.times 3 with the stride 2), and an average over a map is a depthwise convolution with the weights 1 / positions.],
  [*CPU*], [The same quantized network the card runs (`tt-zkml-bench/src/vgg.rs`): weights and activations of 7 bits and a sign, int32 accumulators, the products with `VPDPBUSD` (AVX-512 VNNI), the rows of a map on the threads; skip connections, branches, the scalers, the rounding and the ReLU are the library's own code. With 1 thread and with a thread per core. Its result is what the card's trace is: the scalers, the accumulators of every layer, the output; no step of the prover is in its time or in the card's.],
  [*The card*], [`Model::forward`, the mean of a loop of 4 seconds: the input quantized and sent, the program on the card, the accumulators of every layer read back into the trace. The integers of the CPU and of the card are compared, all of them: they are the same on every network.],
  [*Power, energy*], [The CPU: an estimate, its busy cores at #cnn_cpu_watt (the package limit over the cores; nothing measures it here). The card: read from the sensors of the cards during the loop, plus the host's CPU at the same estimate. The energy of a pass is the power times its time.],
  [*Error*], [Relative RMS error of the card's output against the same network in 64-bit floats.],
  [*The proof*], [Of the card's trace, against the certified commitment of the model (the quantized weights, with the certificate that they are the quantization of the committed floats). The parameters of every section: blow-up 4, 118 queries, 16 bits of proof of work.],
)

== Execution: the CPU against the card
#table_cnn_execution

#v(2pt)
The power and the energy of the CPU are those of its faster run. Card over CPU below 1: the card is faster, or needs less energy.

== Accuracy with trained weights, next to the error with generated ones <accuracy>

The networks of the tables of this section have generated weights. Their "error" says how far the outputs of the card are from the float network's on one image; it does not say whether a class changes. For that the networks were given *trained* weights and run on a labelled test set, on the card and as a float network (the same weights and the same images, in PyTorch):

#tbl((auto, 1fr),
  [*LeNet-5*], [Trained here on MNIST (8 epochs); the 10,000 images of its test set.],
  [*ResNet-20*], [Trained here on CIFAR-10 (30 epochs, with batch normalization, which is folded into the convolutions for the card); the 10,000 images of its test set.],
  [*VGG11 to VGG19*], [The weights of torchvision (`IMAGENET1K_V1`), which has exactly these layers.],
  [*ResNet-18 to ResNet-152*], [The weights of torchvision (`IMAGENET1K_V1`; the batch normalizations folded). *Not the network that was trained:* torchvision's ResNet has a 3 #sym.times 3 max pooling with the stride 2 behind its first convolution, the card a 2 #sym.times 2 max pooling. "Float, as trained" is the float network with its own pooling, "Float" the float network with the pooling of the card: the change costs #cnn_accuracy_pool points before anything is quantized. The card is compared with the second.],
  [*The test sets of ImageNet*], [Two. The validation set of ImageNet itself (ILSVRC 2012; the Hugging Face dataset `ILSVRC/imagenet-1k`, which needs an account): all its 50,000 images. And ImageNetV2 (Recht et al., 2019: 10,000 new images of the same 1000 classes, public): 2000 of them, two of every class. A network is about 10 points less accurate on ImageNetV2, whatever the network.],
  [*Not here*], [VGG16 on CIFAR-10: it was not trained (hours on the CPU of this machine).],
  [*How*], [`cnn/trained.py` builds a network as `tt-zkml-bench` builds it, trains it or takes the weights, and writes them with the test images and the outputs of the float network; `tt-zkml-bench cnn-accuracy` (`cnn/accuracy.sh`) runs the test set on the card. The first batch is also run on the CPU: the integers are the card's. Run on 2026-12-20, on another host than the tables above (the accuracy does not depend on it).],
)

#table_cnn_accuracy

#v(2pt)
Difference: in percentage points, the card less the float network ("Float"). "The same class": on how many images the card and the float network give the same class. The last two columns are the relative RMS error of the outputs against the float network: over the test set with the trained weights, and on one image with the generated ones (the table above; "-": not measured).

- *LeNet-5 and ResNet-20 keep the accuracy of the float network, and the VGG networks nearly:* #cnn_accuracy_vgg points for the four VGG networks on the validation set of ImageNet. On 50,000 images the standard error of a difference is about 0.1 points, so these small losses are real: 0.6 points for VGG11, 0.2 to 0.4 for the others. VGG16: 71.40 % on the card, 71.59 % in floats.
- *The ResNets of ImageNet lose more:* #cnn_accuracy_resnet points: 2.7 for ResNet-18, 1.1 for ResNet-34, 0.6 for ResNet-50, 4.4 for ResNet-101 and 3.0 for ResNet-152. Their outputs are #cnn_accuracy_err_resnet away from the float network's (the VGG networks: #cnn_accuracy_err_vgg), and the card and the float network give the same class on #cnn_accuracy_same_resnet of the images (VGG: #cnn_accuracy_same_vgg). Activations of 7 bits are not enough for the deep ones; why (the folded batch normalizations, the skip connections, the depth) was not examined.
- *And they are not the trained networks:* with the pooling of the card a ResNet is #cnn_accuracy_pool points below itself in floats (ResNet-50: 69.4 against 76.2 %). A fair number for a ResNet of ImageNet needs its 3 #sym.times 3 pooling on the card and in the proof.
- *The float networks are the published ones:* 71.59 % for VGG16 and 76.15 % for ResNet-50 as trained, against the 71.59 and 76.13 % of torchvision.
- *The two test sets say the same:* on ImageNetV2 every network is about 10 points lower, and the differences between the card and the float network are of the same size (on its 2000 images half a point is 10 images).
- *Classes change more often than the accuracy:* on 5 to 7 % of the images for the VGG networks, in both directions.
- *The error with generated weights does not predict the one with trained weights.* 2.5 % for ResNet-50 with generated weights, 18 % with trained ones; 4.4 against 7.4 % for VGG16; 3.1 against 1.8 % for LeNet-5. The numbers with generated weights are of one image: they say that the card computes the network, and nothing about a trained one.

== What a pass of the card is made of: are the transfers worth it?

The CPU has its result in the memory of the host when it has computed it. The card is sent the input and asked for the trace: the accumulators of every layer are read from its memory and copied out of its tiles into the trace. The table has the parts of a pass of the card (measured inside the library, summed over the loop), and the card against the CPU without the two transfers and with them.
#table_cnn_parts

#v(2pt)
"Host": what the host computes of the pass itself, the max poolings and the output of the network, from the accumulators.

== Bound by computing or by moving data? The peak rates <peak>

The forward pass only. How much of what the hardware can do does a pass use, in multiply-adds per second (one multiply-add is two operations; the work is in int8, so these are not floating-point operations)? The peak of the card is taken from a measurement: a product of two 32 #sym.times 32 tiles of int8 (32768 multiply-adds) takes 50.2 ns on a Tensix core (`tt-core/benchmarks/conv_view`), #cnn_peak_core multiply-adds per second per core, times the cores the program ran on. The peak of the CPU: #cnn_peak_cpu on its 16 cores, `VPDPBUSD` on data in the first-level cache with a vector of activations shared by eight outputs (`cnn/vnni_peak.c`: with both operands from memory it is 1.2 T, with both in registers far more, which no dot product of a network is).
#table_cnn_peak

#v(2pt)
- *The card computes at #cnn_peak_share of its peak rate.* The products are not what a pass waits for: in the profile of the kernels (VGG16 at 160 #sym.times 160, `results/vgg16_cpu_vs_device.md`) they are 6 to 7 % of the time of the program. The rest is what happens around an accumulator tile: its start value, packing it, writing it to DRAM and reading it back for the requantization, the masks, and waiting for the other cores between the layers.
- *Per output value, handling costs about 20 times the arithmetic.* ResNet-50 has about 360 multiply-adds per output value: half a nanosecond at the peak rate. An accumulator tile of 1024 values costs about 12 µs around its products: 12 ns a value.
- *The trace sets the floor.* The prover needs every accumulator of every layer, 4 bytes per output value: an inference engine keeps them on the device, this workflow moves all of them to the host (@cnn: 43 to 62 MiB for a network of ImageNet, 2.6 to 3.4 ms). No faster kernel removes that.
- *So a forward pass is bound by moving and handling data, not by computing,* on the card and, for the trace, on the host (the read from the card and the copy into the trace run near the memory bandwidth of the machine). Moving data is what there is to gain; the products are not.
- *The CPU is at 5 to 17 % of its peak on the large networks:* its code gathers a window per position and is not blocked for the cache; that number says how far the benchmark's CPU code is from the processor, not how far a tuned library would be.

== Which NVIDIA card would be a fair comparison? <nvidia>

No GPU was run here. This is which card to take for one: a card with about the same peak computing rate and the same memory bandwidth. There are two answers, because the card has two peaks: the one its vendor publishes and the one this workload can use.

#{
  show table: set text(size: 8pt, hyphenate: false)
  show table: set par(justify: false)
  table(columns: (3.6cm, 1fr, 1fr, 1fr, 1fr), inset: 4pt, stroke: 0.4pt + luma(170), align: (x, y) => if x == 0 { left } else { right },
  table.header([*Card*], [*Peak, 8-bit*], [*Memory*], [*Memory bandwidth*], [*Power*]),
  [Blackhole p150, as published], [664 T/s (BLOCKFP8), 120 cores], [32 GB GDDR6], [512 GB/s], [300 W],
  [Blackhole p150, this workload], [144 T/s: 72 T multiply-adds on its 110 worker cores, exact int8], [32 GB GDDR6], [512 GB/s], [about 60 W measured at the card's sensor],
  [NVIDIA RTX 4090], [661 T/s (INT8)], [24 GB GDDR6X], [1008 GB/s], [450 W],
  [NVIDIA A100, 40 GB], [624 T/s (INT8)], [40 GB HBM2e], [1555 GB/s], [300 W],
  [NVIDIA L4], [242 T/s (INT8)], [24 GB GDDR6], [300 GB/s], [72 W],
  [NVIDIA T4], [130 T/s (INT8)], [16 GB GDDR6], [300 to 320 GB/s], [70 W],
  )
}

#v(2pt)
Operations per second (a multiply-add is two); the NVIDIA rates are the dense ones (half of the figures "with sparsity"). Published numbers, read on 2026-12-19: the p150 from Tenstorrent's specification as reported (the card had 140 cores and 774 T/s in earlier documents); the RTX 4090 and the L4, T4 and A100 from NVIDIA's datasheets and comparison tables of third parties.

- *By the published peak: the RTX 4090* (661 against 664 T/s), or the A100 with 40 GB (624). Both have more memory bandwidth than the Blackhole, 2 and 3 times, and the RTX 4090 draws half as much again.
- *By what this workload can use: between the T4 and the L4.* The exact int8 product of the Tensix core runs at a quarter of the published rate per core (1.3 against 5.5 T/s; the int8 product is exact only at the highest of the four fidelities of the core, and the factor is what four passes would give), and 110 of the cores are workers: 144 T/s, with 512 GB/s. The T4 (130 T/s, 300 to 320 GB/s) is the nearest in computing, the L4 (242 T/s, 300 GB/s) the nearest current card; both have less bandwidth than the Blackhole.
- *What a fair run needs.* The same integers (the scalers, the accumulators of every layer, the output), so a kernel written for it: a library for int8 inference does not round as this network does and does not give the accumulators. And the same transfers: the trace back to the host over PCIe, which the table of @cnn has as a column of its own. Since a pass is bound by moving data (@peak), the memory bandwidth and the way to the host will matter more for the result than the peak computing rate.

== The proof of the card's execution

The *post-processing* on the host is everything between the forward pass and the prover proper, as one number: the witness out of the trace (the quantized input and weights, the requantized values of every layer, the checks that the trace is an execution of the model) and the columns of every component of the proof (the values as elements of M31). The *proof* is the rest: the commitments to the columns, the lookups, the constraints, FRI. The peak memory is the largest resident memory of the process over both.
#table_cnn_proof

== Once per model, and the verifier

The commitment with its certificate is made once per model and kept by the prover. The first verification has the proof, the input and the commitment as it is published, and checks the certificate too. A verifier that verifies again makes a key for the model and the number of images once, and keeps it; the last column is a verification with it.
#table_cnn_verifier

== What it shows

#good[
  - *The same result.* The integers of the CPU and of the card are equal on all six networks: the scalers, the accumulators of every layer, the output.
  - *Execution.* The card is #cnn_faster times faster than the CPU's best run on every network but LeNet-5, where the two take the same time (a pass is a quarter of a millisecond). On the four large networks a pass of the card takes a fifth to a third of the CPU's energy; on the two small ones it takes 2 to 6 times more: the card draws about 60 W whether it computes or not, and the CPU runs them on one core.
  - *The transfers do not take the advantage away.* Sending the input and getting the trace back is #cnn_transfers of a pass of the card (the trace alone #cnn_trace_back). Without them the card would be #cnn_faster_bare times faster than the CPU on the five larger networks.
  - *The proof is what a verified result costs:* fractions of a second to a minute, against fractions of a millisecond to 13 ms for the forward pass. The post-processing on the host is #cnn_post of it. VGG16, VGG19 and ResNet-50 at the size of ImageNet are proven, each in under a minute and in 34 to 62 GiB.
  - *The commitment with its certificate is the largest single cost, once per model:* minutes and tens of GiB for the networks of ImageNet.
  - *The verifier:* the first verification checks the certificate too; with the key it keeps, a verification of the networks of ImageNet takes seconds, of the others under a second.
]

#note[The CPU code was written for this benchmark (as in @cpu): no cache blocking, no code per shape; a tuned int8 inference library may be faster. The CPU's power is an estimate. The networks are not the trained ones: the times, the memory and the sizes do not depend on the values, the error a little. The peak memory of the verifier is not measured.]

= Next to other zkML tools <others>

How tt-zkml stands next to the other tools that prove the inference of a neural network, from what their authors publish. *None of the rows of the other tools was run here.*

#warn[*Published numbers, not a benchmark.* Every tool was measured by its own authors, on its own machine, with its own quantization, its own security level, and its own statement (what the proof says differs: @statement). The times can be compared in order of magnitude, not in percent. The column "Read" says how the number got here: *table*: read in the paper's or the repository's own table; *abstract*: from the abstract only; *summary*: from an extraction of the page by a program, not checked against the table by eye. The papers of Modulus Labs (@modulus has them) and of Polyhedra's zkPyTorch could not be fetched for this section, and no tool below publishes the time of the execution itself apart from the proof.]

== The tools

#{
  show table: set text(size: 7.8pt, hyphenate: false)
  show table: set par(justify: false)
  table(columns: (1.9cm, 2.9cm, 3.5cm, 1.5cm, 2.3cm, 1.5cm, 1fr), inset: 3.5pt, stroke: 0.4pt + luma(170), align: left,
  table.header([*Tool*], [*Networks*], [*A published result*], [*Proof*], [*Machine*], [*NVIDIA GPU*], [*Read*]),
  [*tt-zkml* (here)], [Fully connected and convolutional (any stride, depthwise, skip connections, branches, 2 #sym.times 2 max pooling), 8-bit; table activations, softmax], [VGG16, CIFAR-10: #cnn_of.at("vgg16-cifar").prove. ResNet-50, ImageNet: #cnn_of.at("resnet50").prove. VGG16, ImageNet: #cnn_of.at("vgg16-imagenet").prove], [#cnn_of.at("lenet5").size to #cnn_of.at("resnet50").size], [16 cores (@cnn); the execution on a Blackhole card], [no: the prover is on the CPU], [measured here],
  [DeepProve (Lagrange)], [Language models (GPT-2, Gemma 3, Llama 2); also dense, convolution, pooling], [GPT-2, 512 tokens: 7.6 min, verified in 1.3 s], [10.7 MiB], [24 cores, 504 GB, no GPU in the published runs], [optional (CUDA)], [table (README)],
  [EZKL], [Any ONNX graph: MLP, CNN, trees, small transformers], [Dense 784-56-10: 2.7 s in its fast mode, 38 s in its exact mode (ZKML-Benchmark, @zkb)], [kilobytes (Halo2)], [not stated], [optional (Icicle, for the MSMs)], [table (third party)],
  [zkml (Kang et al.)], [TFLite models: CNNs, recommenders, a distilled GPT-2, a diffusion model], [VGG16, CIFAR-10: 637 s. ResNet-18 (0.28 M parameters): 53 s. MobileNet, ImageNet: 1226 s. Distilled GPT-2: 3652 s], [6.5 to 29 KB], [AWS EC2, CPU], [no], [table (paper)],
  [zkCNN], [CNNs: convolution, ReLU, max pooling, dense], [VGG16, CIFAR-10: 88.3 s, verified in 59 ms], [341 KB (LeNet: 71 KB)], [CPU], [no], [abstract],
  [zkGPT], [GPT-2], [21.8 s with 32 threads, verified in 0.35 s], [101 KB], [16 cores, 200 GB], [no], [table (paper)],
  [zkLLM], [Language models up to 13 billion parameters (OPT, LLaMA-2)], [LLaMA-2-13B: 803 s. OPT-125M: 74 s. (A sequence of 2048 tokens)], [141 to 188 KB], [12 cores and one NVIDIA A100], [required (CUDA)], [summary],
  [ZKTorch], [The MLPerf inference suite: BERT, ResNet-50, LLaMA-2-7B, SDXL, ...], [ResNet-50, ImageNet: 6270 s. LLaMA-2-7B, one token: 2645 s], [85 KB to 146 MB], [64 threads, 4 TB], [no], [summary],
  [LuminAIR (Giza)], [General tensor graphs], [None published; measured here in @forward to @modulus], [-], [CPU], [none mentioned], [measured here],
  )
}

#v(2pt)
Sources: DeepProve: `github.com/Lagrange-Labs/deep-prove` (README and `zkml/README.md`), and eprint 2026/1112. EZKL: `github.com/zkonduit/ezkl`. zkml: Chen, Waiwitlikhit, Stoica, Kang, "ZKML: An Optimizing System for ML Inference in Zero-Knowledge Proofs", EuroSys 2024 (tables 6 and 7: its KZG backend here). zkCNN: Liu, Xie, Zhang, CCS 2021 (eprint 2021/673; an earlier version of that paper has 163 s and 230 KB for VGG16). zkGPT: Qu et al., USENIX Security 2025 (table 3). zkLLM: Sun, Li, Zhang, CCS 2024 (arXiv 2404.16109, table 1). ZKTorch: Chen, Tang, Kang (arXiv 2507.07031, table 4). Read on 2026-12-19.

== DeepProve on GPT-2

The one tool with a published sweep of a language model. From the table of its repository (`zkml/README.md`): a 24-core AMD EPYC 9254 with 504 GB, without a GPU.

#table(columns: (1fr, 1fr, 1fr, 1fr, 1fr), inset: 4pt, stroke: 0.4pt + luma(170), align: (x, y) => if x == 0 { left } else { right },
  [*Sequence*], [*Proving*], [*Verification*], [*Proof size*], [*Tokens per minute*],
  [64 tokens], [2.35 min], [1.25 s], [7.95 MiB], [27],
  [128 tokens], [3.02 min], [1.14 s], [8.82 MiB], [42],
  [256 tokens], [4.60 min], [1.24 s], [9.77 MiB], [56],
  [512 tokens], [7.64 min], [1.33 s], [10.71 MiB], [67],
)

#v(2pt)
- *The forward pass is not published.* The output of its benchmark has a column for the time of the inference and one for the peak memory; no values of them are given.
- *Its paper has a higher number:* about 174 tokens per minute for GPT-2 and 86 for Gemma 3, and 1855 with the proof distributed over several machines (the abstract of eprint 2026/1112; the machine behind it was not read, and why it differs from the 67 of the repository is not known here).
- *A GPU:* a build for NVIDIA cards exists (the commitment and the inference on the GPU) and is called the fastest path; no numbers with it are published.
- *The proof system:* sum-check and GKR with lookups, HyperKZG commitments over BN254, which its README puts at about 100 bits of security; the code is marked as not audited.
- tt-zkml cannot be put next to this: it has no attention, no layer normalization and no embedding, so it does not run a language model.

== Does the tool commit to the model?

A commitment to the model is what lets a verifier say "this output came from *that* model" over many proofs without being given the weights each time. What the sources say (read on 2026-12-19; "not stated": the pages that could be read do not say, which is not "no"):

#{
  show table: set text(size: 7.8pt, hyphenate: false)
  show table: set par(justify: false)
  table(columns: (1.8cm, 3.6cm, 2.5cm, 2.3cm, 2.6cm, 1fr), inset: 3.5pt, stroke: 0.4pt + luma(170), align: left,
  table.header([*Tool*], [*Commitment to the model*], [*Kind*], [*Weights hidden?*], [*Its cost*], [*Read*]),
  [*tt-zkml* (here)], [Yes, once per model: to the *float* weights, with a certificate that the quantized weights the proofs use are their quantization. The verifier holds a 32-byte root and the architecture], [Merkle trees (the hash-based commitment of stwo)], [No: bound, not hidden (the proof is not zero knowledge)], [#cnn_of.at("lenet5").commit to #cnn_of.at("vgg19-imagenet").commit, up to #cnn_of.at("vgg19-imagenet").commit_memory (@cnn)], [measured here],
  [zkLLM], [Yes: "the prover commits to the model parameters", and publishes the commitment], [Hyrax (Pedersen-based, no trusted setup)], [Yes: "binding and hiding"; the privacy of the parameters is a stated goal], [12 s to 1270 s, 1 to 11 MB (OPT-125M to OPT-13B)], [text: paper; cost: summary],
  [zkGPT], [Yes: "the commitment to weight is done once in preprocessing and reused across all users"], [Hyrax], [The weights are in the witness of the proof], [not read], [paper],
  [DeepProve], [Yes: the model is pre-processed once into a proving and a verifying context, "committed to with a polynomial commitment scheme"; a context is for one quantization of the model], [HyperKZG (a trusted setup, or a public ceremony)], [not stated], ["the most expensive one-off step"; no number], [README],
  [zkml (Kang et al.)], [The paper's aim: the provider can "commit to a fixed model and prove that an output was generated from that fixed model". How the verifier gets the commitment was not read], [Halo2 with KZG or IPA], [The weights are known to the prover only (knowledge soundness is stated)], [not read], [paper, in part],
  [ZKTorch], [not stated. The prover commits to the input, the output and the activations; the weights are "known at compile time" and processed in the setup], [KZG], [The abstract: "without revealing the weights of the model to the user"], [not stated], [paper, in part],
  [EZKL], [Its documentation speaks of proofs "for the committed model"; the options for it were not found on the pages that could be read], [Halo2], [Its examples: a "private neural network" on public data], [not stated], [docs, in part],
  [zkCNN], [not stated in the repository; the paper could not be fetched], [Hyrax over BLS12-381], [Its repository: "this version doesn't add complete zero-knowledge property"], [not stated], [README only],
  [LuminAIR (Giza)], [not stated in its documentation. As read from its source for @statement: the verifier takes the commitment of the constant tables from the proof], [stwo (hash-based)], [not stated], [-], [docs; source],
  )
}

#v(2pt)
- *Most of the tools for language models commit to the model once* (zkLLM, zkGPT, DeepProve), as tt-zkml does, and pay for it once: zkLLM up to about 20 minutes for 13 billion parameters, tt-zkml #cnn_of.at("vgg16-imagenet").commit for the 138 million of VGG16.
- *What is committed differs.* tt-zkml commits to the floats and certifies their quantization; DeepProve's context is of one quantization of the model. For the others it was not read whether the commitment is to the floats or to the quantized weights.
- *Hiding differs.* zkLLM states a hiding commitment and a private model. tt-zkml's commitment binds the model and does not hide it.

== Where tt-zkml is stronger, and where it is weaker

#good[
  *Stronger.*
  - *Proving time for convolutional networks.* VGG16 on CIFAR-10 in #cnn_of.at("vgg16-cifar").prove, against 88 s (zkCNN) and 637 s (zkml); ResNet-50 on ImageNet in #cnn_of.at("resnet50").prove, against 6270 s (ZKTorch). No published proof of VGG16 or VGG19 at the size of ImageNet was found for another tool; here they take #cnn_of.at("vgg16-imagenet").prove and #cnn_of.at("vgg19-imagenet").prove.
  - *The execution is measured, and fast:* a forward pass on the card in milliseconds (#cnn_of.at("resnet50").forward for ResNet-50), given apart from the proof. No other tool above publishes it.
  - *The statement covers the quantization:* the proof starts at the float input and the committed float weights, and the output is bound to it. In several of the others the conversion to fixed point is outside the proof.
  - *No trusted setup:* a hash-based STARK over M31. EZKL, zkml with KZG and DeepProve need a setup over BN254 (about 100 bits; the public repository of EZKL has a notice of deprecation for that reason).
  - *The parameters are stated:* blow-up 4, 118 queries, 16 bits of proof of work.
]

#warn[
  *Weaker.*
  - *Proof size:* #cnn_of.at("lenet5").size (LeNet-5) to #cnn_of.at("resnet50").size (ResNet-50) for the convolutional networks, #cnn_of.at("vgg16-cifar").size for VGG16 on CIFAR-10, against kilobytes (zkml, zkCNN, zkGPT, zkLLM) and about 10 MiB (DeepProve). Not for a verifier on a chain.
  - *Memory:* #cnn_of.at("resnet50").memory to #cnn_of.at("vgg19-imagenet").memory to prove one image of ImageNet, and up to #cnn_of.at("vgg19-imagenet").commit_memory once per model for the commitment with its certificate, which takes #cnn_of.at("vgg16-imagenet").commit to #cnn_of.at("vgg19-imagenet").commit for the VGG networks.
  - *The networks:* no attention, no layer normalization, no embedding: no transformer and no language model, which is what DeepProve, zkGPT, zkLLM and ZKTorch are made for. The pooling is 2 #sym.times 2 max pooling; a map has at most two convolutions or poolings that read it.
  - *Precision:* activations of 7 bits and a sign in a network of convolutions (10 bits only in fully connected ones): #cnn_of.at("resnet20").error to #cnn_of.at("vgg19-imagenet").error away from the float network with generated weights; the accuracy of a trained network of ImageNet's size was not measured.
  - *No model import:* a network is written with the library's layers. EZKL reads ONNX, zkml TFLite, DeepProve ONNX, GGUF and SafeTensors.
  - *Hardware:* the execution measured here needs a Tenstorrent card, and the prover has no GPU path. EZKL and DeepProve can use an NVIDIA GPU; zkLLM needs one.
  - *Verification:* #cnn_of.at("resnet20").verify_key to #cnn_of.at("resnet50").verify_key with the key, #cnn_of.at("vgg16-cifar").verify_first to #cnn_of.at("vgg19-imagenet").verify_first the first time for the larger networks. zkCNN and zkml verify in milliseconds, DeepProve in about a second.
  - *Not zero knowledge:* the proof is a proof of integrity (stwo does not blind the trace). The verifier is not given the weights, only their commitment, but nothing hides them in the cryptographic sense. Several of the others are built to keep the model private.
  - *One implementation, measured by its authors,* as most of the others; EZKL and zkml have users and benchmarks from outside.
]

In short: tt-zkml is a fast prover of one family of networks (fully connected and convolutional, 8-bit) with a wide statement and no setup, at the price of large proofs and much memory, and without transformers. For a verifier on a chain, for language models, or for a private model, the other tools fit better today; for proving the inference of a convolutional network quickly at stated parameters, tt-zkml is ahead on the numbers above.

= What the two proofs say <statement>

The two are not proofs of the same statement, which matters when the times are compared:

#tbl((auto, 1fr, 1fr),
  [], [*tt-zkml*], [*LuminAIR (revision 9026bd3)*],
  [The computation], [the quantized network, *including the quantization* of the float input and weights to 8 bits], [the fixed-point graph; the conversion of the floats to fixed point is outside the proof],
  [The model], [committed: the verifier holds a 32-byte root and the architecture, not the weights], [the verifier takes the commitment of the constant tables from the proof],
  [Input and output], [the float input is public; the output is part of the proof and bound to it], [not bound as public values by the verifier],
  [Parameters], [blow-up 4, 118 queries, 16 bits of proof of work], [stwo's defaults: 3 queries],
  [Operations], [fully connected layers with an optional bias and skip connections; ReLU, sigmoid, tanh, swish, gelu, leaky ReLU, softmax], [a general tensor graph: add, mul, reciprocal, square root, sine, exp2, log2, max, sum, comparisons],
)

LuminAIR is the more general and the more precise framework. tt-zkml is the faster and smaller-in-memory prover of one family of networks, with a statement that covers more of the path from the floats to the output.

= Limits of this comparison <limits>

- *One machine, one card.* The card was reset before the first suite; the load average was 2 at the start of the sweep. The three runs agree within a few percent for the proving times; the sub-millisecond verification times of LuminAIR as shipped scatter.
- *Only fully connected layers with ReLU, and a softmax at the end, in the comparison with LuminAIR.* No other activation; a bias only in @zkb and @modulus. The convolutional networks of @vgg and @cnn were run with tt-zkml alone, on other machines.
- *Random weights in sections 2 to 7 and in @modulus.* They make the outputs of a row similar in size, which is the hard case for "the same argmax" and the worst case for an 8-bit softmax (@softmax). Trained networks are in @mnist and @zkb: one dataset (MNIST), one training run per network.
- *LuminAIR's range ended at the memory of this container*, see @memory.
- *One-time costs are not in the tables:* LuminAIR's circuit settings and tt-zkml's model commitment (both in the raw file as `setup_ms`), and the kernel compilation of tt-zkml's first forward pass.
- *What LuminAIR's verifier checks* is described here as read from its source at this revision, not tested.
- The palette of the figures is a documented default (blue and orange); its checker could not be run on this machine.

To reproduce: `benchmarks/README.md`. The tables and figures of this document: `python3 -I report.py && typst compile benchmarks.typ benchmarks.pdf` in `benchmarks/`.

#pagebreak(weak: true)
#import "results/trained_summary.typ": *
= The networks with trained weights: the CPU against the card <trained>

One place for the networks that have *trained* weights: the same quantized network on the CPU with AVX-512 VNNI and on the card, its time, its power and its error. Nothing here was measured again: the times and the power are those of @cpu (fully connected) and of @cnn and @vgg (convolutions), the errors and the accuracy with trained weights those of @accuracy. Generated from the result files of those sections (`trained_summary.py`).

The CPU and the card compute the same integers on every network (compared on every run), so an error is the error of both: it is against the float network with the same weights.

== Fully connected, trained on MNIST

A batch of 32. Time and power: #trained_machine_fc, 2026-12-16. The power of the CPU is that of its faster run, an estimate (its busy cores at 11 W each, at most 88 W); the card's is read from its sensors, with the host's CPU added. Error: relative RMS error of the outputs against the network in 64-bit floats.
#table_trained_fc

== Convolutions, trained: time, power and accuracy

One image per pass for the times. Time and power: #trained_machine_cnn (the CPU's power an estimate: its busy cores at 7.8 W each, at most 125 W), measured with generated weights: they depend on the shapes of the layers, not on the values. The error and the accuracy: with the trained weights, over the test set. ResNet-50 is the network with the 2 #sym.times 2 pooling of the card (in floats, as it was trained: 76.15 %).
#table_trained_cnn

== Trained, the accuracy only

These networks were run for the accuracy (@accuracy) and never through the timing of the CPU against the card. On the validation set of ImageNet; the ResNets with the pooling of the card.
#table_trained_accuracy_only

== Timed, without trained weights

For these there are no trained weights: the VGG networks and ResNet-18 of CIFAR-10 were not trained here, and VGG16 of CIFAR-10 is in both runs of @cnn and @vgg. The error is the one of a single image with generated weights, which says that the card computes the network and nothing about a trained one (@accuracy). The 26 networks of @modulus are not in this section either: that suite gives architectures, and their weights are generated.
#table_trained_time_only

#v(2pt)
The two groups of times are of two machines and are not to be compared with each other. The power of the CPU is an estimate in both.
