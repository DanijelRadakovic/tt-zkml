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
  - the *forward pass* is 48 to about 6,200 times faster with tt-zkml (the device against LuminAIR's execution on the CPU);
  - *proving* is 5 to 23 times faster with tt-zkml;
  - LuminAIR needs 6 to 28 times more *memory*, which ended its range at 6 million multiply-adds on this machine; tt-zkml went to 268 million;
  - LuminAIR's output is 10 to 24 times *closer to the float network* (12 fractional bits against 8-bit integers);
  - LuminAIR's proofs are smaller and verify faster;
  - with a *softmax* as the last layer (@softmax) the times and the memory are the same story, but tt-zkml's precision falls off with the number of classes: its probabilities are 8-bit integers in steps of 1/128, which is too coarse for hundreds of classes of similar probability;
  - on *trained* networks (MNIST, @mnist) tt-zkml keeps the accuracy of the float network up to 32 layers (within 0.06 points) and nearly to 128 (0.4 points), and loses it at 512 and 1000 layers; LuminAIR stays within 0.01 points wherever it could be run.
]

#outline(depth: 1, indent: 1em)

= What was run <setup>

#tbl((auto, 1fr),
  [*The networks*], [Fully connected layers `x W` without bias, ReLU on every layer but the last, which has no activation (sections 2 to 6) or a softmax over its outputs (@softmax): the family both systems support directly. Weights and input come from a fixed pseudo-random generator, the same numbers in both programs: the input uniform in \[-1, 1), the weights of a layer with K inputs uniform in #sym.plus.minus sqrt(6 / K), so that the values keep their size from layer to layer as in a trained network. Batch and widths are multiples of 32.],
  [*tt-zkml*], [`Model::forward` on the card (one core or a grid of cores, as the operation chooses), then `proof::prove` and `proof::verify` on the CPU. f32 input tensors unless bf16 is named. Parameters: blow-up 4, 64 queries, 16 bits of proof of work.],
  [*LuminAIR*], [The same network as a luminal graph; `gen_trace`, `prove`, `verify`. Run twice: *as shipped*, with stwo's default parameters (blow-up 2, 3 queries, 5 bits of proof of work: a demonstration setting), and at *the same parameters* as tt-zkml. For the second, the benchmark carries a copy of LuminAIR's `prove` and `verify` whose only change is that the parameters are an argument.],
  [*The machine*], [AMD Ryzen 7 7700X (8 cores, 16 threads), a container with 31 GiB of memory, one Blackhole p150b. 2026-12-08.],
  [*How*], [`benchmarks/run.sh`: two programs (LuminAIR pins an older stwo and an older Rust nightly than tt-zkml) that share one source file with the networks, the float reference and the measures of precision. Each run is a fresh process; 3 runs per network and system.],
)

#figure(image("results/speed_memory.png", width: 100%), caption: [Forward pass, proving time and peak memory against the size of the network (both axes logarithmic; LuminAIR at tt-zkml's parameters). LuminAIR's lines end where it ran out of memory.])

= The forward pass <forward>

#table_forward

#v(2pt)
*The ratio grows from 48 to about 6,200*, because the time on the device hardly moves (0.09 to 0.55 ms: these networks are small for it, and most of the time is the fixed cost of a call) while LuminAIR's grows with the number of products.

#warn[*The two columns are not the same kind of work.* tt-zkml's number is one inference on the card, including sending the input and reading back the execution trace (the accumulators of every layer). LuminAIR's number is its `gen_trace` step: it executes the graph in fixed point *and* fills the tables of the proof, one row per product; its interface does not separate the two. So this is "what each system needs before it can start proving", not a comparison of two bare inferences. The first forward pass of tt-zkml in a process also compiles the kernels (80 ms to 1.2 s here, cached afterwards) and is not counted.]

= Proving <prove>

#table_prove

#v(2pt)
- *At the same parameters tt-zkml is 5 to 23 times faster*, and the gap grows with the width of the layers.
- Even against LuminAIR *as shipped*, whose 3 queries make the proof far cheaper (and far weaker), tt-zkml is 2.7 to 12.8 times faster.
- tt-zkml's time includes rebuilding the witness on the CPU from the floats and the device trace.

*Why* (from the two designs; not measured separately). LuminAIR turns a matmul into one trace row per product: batch #sym.times inputs #sym.times outputs rows in its multiplication table (its largest table has 2#super[20] rows for 0.59 M products and 2#super[23] for 6.3 M), every row with lookup links to the rows that produce and consume its values. tt-zkml has one row per output element, with the K products of that element as columns: about K times fewer rows, and no links between them.

Forward pass and proving together, which is the time from input to proof:

#table_total

= Memory <memory>

#table_memory

#v(2pt)
LuminAIR's memory is what ended its range here: the container has 31 GiB, and from 16.8 M multiply-adds on its process was killed (confirmed by hand for 32 x 512-512-512; the two larger networks are larger in every respect). This is a limit of this machine, not of LuminAIR: with more memory it goes further, at the times its growth suggests. tt-zkml proved the largest network, 268 M multiply-adds, in 30.8 GiB.

= Verification and proof size <verify>

LuminAIR at the same parameters as tt-zkml:

#table_verify

#v(2pt)
*Here LuminAIR is ahead.* Its proofs are 0.2 to 0.55 MiB and verify in 2 to 4 ms, whatever the network; tt-zkml's are 0.2 to 4.4 MiB and verify in 2 to 350 ms. Two reasons: tt-zkml has several components per layer (matmul, requantization, the weights), each of which adds its openings to the proof, where LuminAIR has one table per kind of operation whatever the number of layers; and tt-zkml's verifier rebuilds the quantization of the public input and the constant tables, which grows with the batch and the width. (As shipped, with 3 queries, LuminAIR's proofs are 18 to 41 KiB.)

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
    - *LuminAIR is 10 to 24 times more precise.* tt-zkml's error is 1.4 to 3.6 %, LuminAIR's 0.06 to 0.23 %.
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
*Time and memory are close to those of the networks without a softmax*: the softmax is work per batch row and class, against batch #sym.times inputs #sym.times outputs for a matmul. Each system is compared here with *itself*, the same network with and without the softmax: adding the softmax costs tt-zkml 0 to 22 % more proving time (for example 106 ms instead of 87 ms for 32 x 64-64-32; 37 % for the 1024 classes at a batch of 128, 63 s instead of 46 s), and it costs LuminAIR up to 14 % more (738 ms instead of 673 ms for the same network). The ratios between the two systems stay where they were (7 to 22 times at the same parameters). LuminAIR ran out of memory at the same networks. tt-zkml's proofs grow with the softmax (15 columns per class and batch row): 15.9 MiB for 1024 classes at a batch of 128, against 4.4 MiB without it.

== Precision

The outputs are now probabilities, compared with the softmax of the float network:

#table_precision_softmax

#warn[*tt-zkml's softmax loses its precision as the number of classes grows.* Its output is an 8-bit integer in units of 1/128. These networks have random weights, so the probabilities of a row are all of similar size, about 1 / (number of classes): with 32 classes that is 4 units of the output (5 to 11 % error), with 256 classes half a unit (42 %), with 1024 classes an eighth of a unit, and nearly every output is 0 (87 %). The largest output is then shared by many classes, which is why "the same argmax" falls to 32 %. LuminAIR keeps 12 fractional bits and stays between 0.2 and 1.4 %.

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

#figure(image("results/mnist_depth.png", width: 62%), caption: [The networks of width 64. The numbers are tt-zkml's accuracy. LuminAIR could be run to 32 layers on this machine, where it lies on the float line.])

- *Up to 32 layers tt-zkml has the accuracy of the float network* (at most 0.06 points below it), with f32 and with bf16 input. At 128 layers it is 0.4 points below.
- *At 512 and 1000 layers it does not:* 80.8 % and 65.5 % against 96.7 % and 96.0 %. The rounding of every layer to 8 bits adds up, and at that depth it changes the answer.
- *LuminAIR is within 0.01 points of the float network* at every depth it could be run (32 layers here, for memory).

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
The same picture as with random weights: the forward pass 1,700 to 3,600 times faster on the device, proving 12 to 15 times faster, 13 to 21 times less memory; LuminAIR's proofs smaller and faster to verify. tt-zkml's 1000-layer network is run in 9 ms and proven in 32 s; its proof has 163 MiB.

#note[The load of the host was high when this run started (the training had just ended), so these times are less clean than those of the sections above; the 3-layer networks of this section have layers of 800 inputs, which the earlier ones do not.]

= What the two proofs say <statement>

The two are not proofs of the same statement, which matters when the times are compared:

#tbl((auto, 1fr, 1fr),
  [], [*tt-zkml*], [*LuminAIR (revision 9026bd3)*],
  [The computation], [the quantized network, *including the quantization* of the float input and weights to 8 bits], [the fixed-point graph; the conversion of the floats to fixed point is outside the proof],
  [The model], [committed: the verifier holds a 32-byte root and the architecture, not the weights], [the verifier takes the commitment of the constant tables from the proof],
  [Input and output], [the float input is public; the output is part of the proof and bound to it], [not bound as public values by the verifier],
  [Parameters], [blow-up 4, 64 queries, 16 bits of proof of work], [stwo's defaults: 3 queries],
  [Operations], [fully connected layers; ReLU, sigmoid, tanh, swish, gelu, leaky ReLU, softmax], [a general tensor graph: add, mul, reciprocal, square root, sine, exp2, log2, max, sum, comparisons],
)

LuminAIR is the more general and the more precise framework. tt-zkml is the faster and smaller-in-memory prover of one family of networks, with a statement that covers more of the path from the floats to the output.

= Limits of this comparison <limits>

- *One machine, one card.* The host was not idle at the start of the sweep (load average 3). The three runs agree within a few percent for the proving times; the sub-millisecond verification times of LuminAIR as shipped scatter.
- *Only fully connected layers with ReLU, and a softmax at the end.* No convolution, no bias, no other activation.
- *Random weights in sections 2 to 7.* They make the outputs of a row similar in size, which is the hard case for "the same argmax" and the worst case for an 8-bit softmax (@softmax). Trained networks are in @mnist: one dataset (MNIST), one training run per network.
- *LuminAIR's range ended at the memory of this container*, see @memory.
- *One-time costs are not in the tables:* LuminAIR's circuit settings and tt-zkml's model commitment (both in the raw file as `setup_ms`), and the kernel compilation of tt-zkml's first forward pass.
- *What LuminAIR's verifier checks* is described here as read from its source at this revision, not tested.
- The palette of the figures is a documented default (blue and orange); its checker could not be run on this machine.

To reproduce: `benchmarks/README.md`. The tables and figures of this document: `python3 -I report.py && typst compile benchmarks.typ benchmarks.pdf` in `benchmarks/`.
