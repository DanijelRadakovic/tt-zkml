#set page(paper: "a4", margin: (x: 1.7cm, y: 1.8cm), numbering: "1")
#set text(size: 10pt)
#set par(justify: true)
#set heading(numbering: "1.")
#show raw: set text(size: 8.5pt)
#show raw.where(block: true): it => block(fill: luma(247), stroke: 0.4pt + luma(200), inset: 6pt, radius: 3pt, width: 100%, it)

#let note(t) = block(fill: rgb("#fff7e0"), stroke: 0.5pt + rgb("#d9b44a"), inset: 7pt, radius: 3pt, width: 100%, t)
#let warn(t) = block(fill: rgb("#fdecec"), stroke: 0.5pt + rgb("#d98a8a"), inset: 7pt, radius: 3pt, width: 100%, t)
#let good(t) = block(fill: rgb("#eef7ee"), stroke: 0.5pt + rgb("#8ab98a"), inset: 7pt, radius: 3pt, width: 100%, t)
#let tbl(cols, ..args) = table(columns: cols, inset: 4pt, stroke: 0.4pt + luma(170), ..args)
#let bar(w, fill, label) = box(width: w, height: 14pt, fill: fill, stroke: 0.4pt, align(center + horizon, text(size: 7pt, label)))
#let gap(w) = box(width: w, height: 14pt)
#let cell(fill, label) = rect(width: 100%, height: 16pt, fill: fill, stroke: 0.4pt, inset: 0pt, align(center + horizon, text(size: 7pt, label)))

#let c_qw = rgb("#cfe2f3")
#let c_mm = rgb("#d9ead3")
#let c_rq = rgb("#fce5cd")
#let c_io = rgb("#e6e0f0")
#let c_sync = rgb("#f4cccc")
#let core_fill = (rgb("#cfe2f3"), rgb("#d9ead3"), rgb("#fce5cd"), rgb("#e6e0f0"))

#align(center)[
  #text(size: 18pt, weight: "bold")[`execute_network` on one Tensix core and on several] \
  #v(2pt)
  #text(size: 11pt)[How the work is scheduled today, the steps and costs of a column split and of a batch split, and what they measure]
]
#v(6pt)

This note has three parts. The first describes, step by step, how `execute_network` runs today on one Tensix core. It is taken from the code (`src/device/operations/network_execution/`) and from the profiler measurements in `benchmarks/nn_network/results/stages/`. The second describes the two ways to spread a layer over several cores, by output columns and by batch rows, with the steps each one needs and what each one costs. The third (@measured) is what the splits measure on the card.

#note[Both splits, and the two together, are *built and measured* as a benchmark program (`benchmarks/nn_network_multicore`, modes `mc` and `mccheck`). They are bit-exact against the CPU reference and against `execute_network` on one core. They are *not* part of the `execute_network` operation yet. The tables of sections 3 and 4 show the model (single-core stage times divided by the number of cores) next to the measurement; where they differ, the measurement is right.]

All examples use one network unless stated otherwise: batch M = 128, every layer 512 x 512, bf16 input, so in tiles Mt = 4, Kt = 16, Nt = 16. Card: Blackhole, 11 x 10 worker cores, 1350 MHz (1 cycle = 0.74 ns).

#outline(indent: 1.2em, depth: 2)
#pagebreak()

= The current implementation: one core

== What the operation computes

A network is a chain of layers `x -> matmul with W_0 -> activation -> matmul with W_1 -> ...`. All of it runs in 8-bit integers:

- `x` and every weight tensor are quantized *per tensor*: the scaler is a power of two chosen from the absolute maximum of the whole tensor, and every value becomes a sign-magnitude byte in [-127, 127].
- The matmul is exact: int8 times int8, summed into an int32 accumulator on the FPU.
- The accumulator is *requantized* back to bytes with a second per-tensor power-of-two scaler, chosen from the absolute maximum of the whole accumulator. Those bytes are the input of the next layer. Between the layers nothing is converted back to float.

The two words *per tensor* are what makes several cores harder than it looks, see @agree.

== Step 1: the host builds one program for one core

`zkml::prim::execute_network(x, weights, activations)` launches a device operation. On the host, in order:

#tbl((auto, 1fr),
  [*Validate and plan*], [`NetworkPlan::make` (`network_plan.hpp`) checks the tensors and the chain of shapes, and computes the tile counts of every layer and the capacity of each buffer (the largest layer decides).],
  [*Allocate outputs*], [Three DRAM tensors however deep the network is: `out` (bytes of the last layer), `scalers` (1 + 2L tiles) and `acc` (the accumulators of all layers side by side).],
  [*Pick the program*], [`select_program_factory` returns `SingleCore`, always. There is no other program yet.],
  [*Create (cache miss)*], [`SingleCore::create` (`execute_network_single_core_program.cpp`): checks that the buffers fit in L1, creates the circular buffers and three kernels on core (0, 0), and sets their runtime arguments.],
  [*Override (cache hit)*], [Only the DRAM addresses of x, the weights and the three outputs are rewritten.],
  [*Enqueue*], [The program goes to the device command queue. From here the core runs on its own.],
)

Core (0, 0) is hard-coded. The other 109 cores are idle for the whole call.

== Step 2: five processors on the core, coupled by circular buffers

A Tensix core has five small RISC-V processors. The program gives them three kernels:

#tbl((auto, auto, 1fr),
  [*Processor*], [*Kernel*], [*Job*],
  [NCRISC], [`reader.cpp`], [Reads tiles from DRAM over the NoC into L1.],
  [TRISC0, 1, 2], [`execute_network.cpp`], [One compute kernel compiled three times: unpack (L1 to the FPU inputs), math (FPU and SFPU), pack (results back to L1).],
  [BRISC], [`writer.cpp`], [Writes tiles from L1 to DRAM over the NoC.],
)

They never call each other. They share *circular buffers* (CBs) in L1: one side reserves space, fills it and pushes; the other side waits for tiles, uses them and pops. A push or a pop is the only signal between kernels, so the CBs are also the schedule.

#tbl((auto, auto, auto, 1fr),
  [*CB*], [*Name*], [*Size in the example*], [*Content*],
  [0], [`x`], [64 tiles, 128 KB], [The input, bf16. Layer 0 only.],
  [1], [`w`], [256 tiles, 512 KB], [The float weights of the layer being run.],
  [2], [`q_w`], [256 tiles, 256 KB], [The quantized weights of that layer.],
  [3], [`acc`], [64 tiles, 256 KB], [The int32 accumulator of that layer.],
  [4, 5], [`act_a`, `act_b`], [64 tiles, 64 KB each], [The quantized activations. Layer l reads one and writes the other (ping-pong).],
  [16], [`out`], [8 tiles], [A small ring for the output of the last layer.],
  [17, 18, 19], [scalers], [2 tiles each], [The scaler of x, of the weights and of the requantization.],
)

Buffers 1 to 5 are reused by every layer. Each layer pushes and pops their full capacity (unused tiles are padding), so the pointers are back at the start for the next layer. That is why the memory does not grow with the depth.

== Step 3: the reader

+ With table activations: the lookup tables into CB 6.
+ All tiles of `x` into CB 0, 16 tiles per NoC barrier.
+ For layer 0, 1, ... in order: the tiles of that layer's weights into CB 1, 16 at a time, pushed after each batch so compute can start before the layer is complete.

CB 1 holds one layer. The reader blocks in `reserve_back` until compute has popped the previous layer's weights, which compute does as soon as it has quantized them. So the weights of layer l + 1 are read while layer l is in its matmul.

== Step 4: the compute kernel

Once, before the loop: *QUANT_X*. Pass 1 over `x` finds the absolute maximum and turns it into the scaler, which stays in SFPU register LREG7 and is also packed to CB 17. Pass 2 quantizes `x` into `act_a`.

Then one loop over the layers. The layer sizes are runtime arguments (1 word plus 7 per layer), so the same code serves every layer:

#tbl((auto, 1fr),
  [*QUANT_W*], [Pass 1 over the weights in CB 1: absolute maximum, scaler into LREG7, scaler tile pushed to CB 18. Pass 2: quantize into `q_w` (CB 2), four tiles per DST block. Then *pop CB 1*: the reader may bring the next layer.],
  [*MATMUL*], [For every block of four output tiles: Kt calls of `matmul_tiles` per tile accumulate `act_in` x `q_w` in DST. An SFPU sweep over the block folds the absolute maximum of the accumulator into LREG7 (after the ReLU, if the layer has one). The block is packed into `acc` (CB 3). At the end: pop `q_w` and the input activation buffer.],
  [*REQUANT*], [The absolute maximum in LREG7 becomes the scaler of the requantization, packed to CB 19 but *not pushed yet*. One sweep over `acc` requantizes it into the other activation buffer (last layer: the output ring). A table activation or a softmax is applied to the packed bytes by the pack RISC-V. Only then is the scaler pushed.],
)

That last push is the hand-over to the writer: "the scaler of layer l has arrived" means "compute has finished reading the accumulator of layer l".

== Step 5: the writer

+ The scaler of `x`.
+ Per layer: the scaler of the weights; for the last layer the output tiles, streamed from the ring as the requantization produces them; then it waits for the scaler of the requantization, writes the accumulator to DRAM, pops it, and writes the scaler.

Popping the accumulator frees CB 3 for the next layer's matmul.

== How the three overlap, and where the time goes

#figure(
  block(width: 100%, inset: 4pt)[
    #set align(left)
    #grid(columns: (52pt, 1fr), row-gutter: 5pt,
      text(size: 8pt)[compute], [#bar(150pt, c_qw, [QUANT_W(l) 49.9 us])#bar(172pt, c_mm, [MATMUL(l) 57.2 us])#bar(74pt, c_rq, [REQUANT(l) 24.7 us])],
      text(size: 8pt)[reader], [#gap(150pt)#bar(27pt, c_io, [W(l+1)])#bar(219pt, luma(240), [blocked: CB 1 full until QUANT_W(l+1) ends])],
      text(size: 8pt)[writer], [#bar(17pt, c_io, [acc])#bar(379pt, luma(240), [waits for the scaler of layer l])],
    )
  ],
  caption: [One layer of the example on one core, to scale (131.8 us). The writer's first bar is the accumulator of layer l - 1 (5.8 us). The reader's bar is about 9 us, derived from 512 KB at the measured 59 GB/s.],
)

#tbl((auto, auto, auto, 1fr),
  [*Stage*], [*us per layer*], [*Share*], [*Cost per unit (measured)*],
  [QUANT_W], [49.9], [38 %], [263 cycles per weight tile, Kt x Nt = 256 tiles],
  [MATMUL], [57.2], [43 %], [75 cycles per `matmul_tiles` call, Mt x Nt x Kt = 1024 calls],
  [REQUANT], [24.7], [19 %], [520 cycles per accumulator tile, Mt x Nt = 64 tiles],
  [waiting for reader or writer], [0.03], [0 %], [],
)

Once per network, QUANT_X adds 13.6 us (286 cycles per tile).

#note[Three facts from this that decide the multi-core design:
- *The core is compute-bound.* Compute waits 0.03 us per layer for the reader and the writer together. Faster I/O would gain nothing; only more compute does.
- *Quantizing the weights is 38 % of a layer.* A split that leaves it on every core cannot gain much.
- *The limit of one core is data, not code.* The kernels are about 43 KB and do not grow with the depth (the cap of 32 layers comes from the runtime arguments). The buffers have 1426 KB of L1 (1,460,288 B) and the example uses 1280 KB of it: about 3 W#super[2] + 8 M W bytes for bf16. Width 640 at M = 128 does not fit.]

= What every multi-core split has to solve <agree>

== The scalers are per tensor

On one core, pass 1 sees the whole tensor and the scaler is simply in LREG7 when pass 2 starts. With a split, each core sees only its slice and gets a *local* scaler. Quantizing with it would give different bytes than the single-core program, and the result must stay bit-exact (the ZK circuit proves that exact arithmetic).

The fix is exact and small. The scaler is 2#super[k] with k decreasing as the absolute maximum grows, so:

#align(center)[*global scaler = the minimum of the cores' local scalers*]

One value per core is exchanged, the minimum is taken, and pass 2 starts with it. I call this one *agreement*. It costs little data but it is a synchronization point: no core can start pass 2 before the slowest core has finished pass 1.

== The compute kernel cannot talk to other cores

Only the two dataflow processors (NCRISC, BRISC) can use the NoC. So an agreement has four hops:

+ Compute packs its local scaler tile into a CB (it already does this today for the writer).
+ The dataflow kernel reads the value and sends it to its peers over the NoC.
+ When all P values are there, it takes the minimum and pushes the result into a second CB.
+ Compute waits on that CB and loads the value into LREG7. As built: the tile is unpacked into DST and one `SFPLOAD` puts it into LREG7 (the helper `scaler_to_lreg7` that the requantization already had).

Every core runs the same program, so every core's CBs are at the same L1 addresses. A core can therefore write straight into a peer's buffer without asking for the address. As built, the messages go into a *mailbox* in L1: one 64-byte slot per kind of message and sender, holding a value and a tag that names the round. (A NoC transfer needs the same 64-byte alignment at both ends, which is why a slot is 64 bytes.)

== What communication costs

Measured with `benchmarks/noc_bench` (`results/noc.txt`):

#tbl((1fr, auto),
  [*Transfer*], [*Measured*],
  [One-way write to the next core in the same row (NoC 0)], [89 cycles, 0.07 us],
  [One-way write to the next core in the same column], [94 cycles],
  [Each further hop], [4 to 10 cycles],
  [Farthest core on the grid], [about 330 cycles, 0.24 us],
  [Against a NoC's direction (it wraps around)], [200+ cycles; the other NoC avoids it],
  [4 KB to another core and the acknowledgement], [240 to 394 cycles, 0.18 to 0.29 us],
  [DRAM read, one core], [59 GB/s],
  [DRAM read per core with 8 / 16 / 32 cores reading], [39 / 25 / 15 GB/s (total saturates near 400 GB/s)],
  [4 KB DRAM read, nearest bank against the other banks], [about 455 against 558 cycles],
)

A layer takes tens of microseconds; a message takes a quarter of a microsecond at worst. So placement is a second-order effect: same row is cheapest, same column next, as expected, but the difference is about 0.1 us per message. *Which stages a split parallelizes matters far more than which cores it uses.* Placement is still free to get right, see @place.

= Column split

== The idea

Output column j of a layer depends on column j of the weights and on the *whole* input. So give each core a slice of the columns of W.

#figure(
  block(width: 78%)[
    #grid(columns: (1fr, 14pt, 1fr, 14pt, 1fr), align: horizon,
      [#align(center, text(size: 8pt)[input, M x K \ whole, on every core])
       #cell(luma(235), [all rows, all K])],
      align(center)[x],
      [#align(center, text(size: 8pt)[W, K x N \ one slice of columns per core])
       #grid(columns: (1fr, 1fr, 1fr, 1fr), ..range(4).map(i => cell(core_fill.at(i), [core #i])))],
      align(center)[=],
      [#align(center, text(size: 8pt)[output, M x N \ one slice of columns per core])
       #grid(columns: (1fr, 1fr, 1fr, 1fr), ..range(4).map(i => cell(core_fill.at(i), [core #i])))],
    )
  ],
  caption: [Column split with P = 4. The smallest slice is one tile column (32 columns), so P is at most Nt: 16 cores in the example.],
)

== Steps

*Host.* One program on a range of P cores instead of core (0, 0). Same three kernels on every core; each core gets its first column tile and its number of column tiles as runtime arguments. CB 1, 2 and 3 shrink by P.

*Once, before the layers.* Every core reads the whole `x` and quantizes it itself. Each core sees the whole tensor, so they all get the same scaler without an agreement. This is 13.6 us that is not divided (it can be split later like a layer's output).

*Per layer, on every core at the same time:*

#tbl((auto, 1fr, auto),
  [*Step*], [*What happens*], [*Cost*],
  [1. Read], [The reader brings only the core's columns of W: Kt x Nt / P tiles.], [divided by P],
  [2. Scale W], [Pass 1 over the slice: the local scaler.], [divided by P],
  [3. *Agreement 1*], [Local scalers exchanged; minimum into LREG7.], [new, fixed],
  [4. Quantize W], [Pass 2 over the slice into `q_w`.], [divided by P],
  [5. Matmul], [Whole input x slice of `q_w` into the slice of the accumulator. Local absolute maximum in LREG7.], [divided by P],
  [6. *Agreement 2*], [Local requantization scalers exchanged; minimum into LREG7.], [new, fixed],
  [7. Requantize], [The slice of the accumulator into a slice of bytes.], [divided by P],
  [8. *Exchange*], [Each core writes its slice of bytes into the next activation buffer of *every* core, at the slice's position, then sends each a "done" message. A core pushes the buffer to compute when it has all P slices.], [new, grows with P],
  [9. Write], [Each core writes its own tiles of the accumulator to DRAM. The pages of the cores do not overlap. One core writes the scalers.], [divided by P],
)

The last layer skips step 8: each core writes its slice of the output straight to DRAM.

== Costs

*Per layer, model against measurement.* The model divides the three single-core stage times by P and leaves the communication out. The measurement is the time per layer on the chip for a 32-layer network.

#tbl((auto, auto, auto, auto, auto, auto, auto),
  [*Cores*], [*QUANT_W*], [*MATMUL*], [*REQUANT*], [*Model*], [*Measured*], [*Measured against one core*],
  [1], [49.9], [57.2], [24.7], [131.8 us], [118.3 us], [1.0x],
  [2], [25.0], [28.6], [12.3], [65.9 us], [61.0 us], [1.9x],
  [4], [12.5], [14.3], [6.2], [33.0 us], [31.9 us], [3.7x],
  [8], [6.2], [7.1], [3.1], [16.5 us], [20.9 us], [5.7x],
  [16], [3.1], [3.6], [1.5], [8.2 us], [15.9 us], [7.4x],
)

The model's one-core time (131.8 us) is from a profiler run, which is a little slower than a normal run (118.3 us). The 2-core row is from an earlier run of the same program; the others are from the final sweep.

Up to 4 cores the split is as good as the model. At 8 and 16 it is not: at 16 cores a layer takes 15.9 us where the compute alone needs about 7.4 us.

*Where the difference goes* (profile of the 16-core run, per layer):

#tbl((auto, 1fr, auto),
  [*Item*], [*What was measured*], [*Time*],
  [Compute, without waiting], [Weight quantization, matmul, requantization on one core], [about 7 us],
  [Agreement on the requantization scaler], [15 messages out, 15 in, minimum, back to compute], [1.0 us],
  [Sending the slice], [Each core writes its 4 KB to all 16 cores: 1 MB per layer over shared NoC links. The first core of the column needs 2.4 us, the last 6.9 us], [2.4 to 6.9 us],
  [Agreement on the weight scaler], [The message itself is as cheap as the other one, but every core waits here for the slowest core of the row, which is still sending its slice], [1 to 5 us of waiting],
)

So the earlier estimate (11 to 14 us at 16 cores) was too low, and for one reason: the exchange. One sender to one receiver is fast, as the NoC bench showed. Sixteen cores sending to sixteen at the same time share the same links, and the cores at the end of the line get through last.

Two fixes were tried and measured:

- *Multicast* (one write reaches the whole row). Correct, but with 16 cores broadcasting at once it is 4.5 times slower: 72 us per layer instead of 16. The NoC reserves the whole path for a multicast, so the senders queue up.
- *Both NoCs*, each write on the NoC that runs in its direction. 7 % faster for the column split, slightly slower when both splits are combined.

Neither is on by default. What did help: a second layer of weights in L1, so the reader is a full layer ahead (8 to 16 % faster with both splits, no change for the column split alone).

#warn[The communication is a fixed cost per layer, so it limits the gain on small layers. A 32 x 128 layer takes 6.5 us on one core today. Four cores would compute it in 1.6 us and then spend more than that talking (the measured overhead is several microseconds per layer). Small networks should stay on one core; the program selection has to decide that from the shapes.]

*Memory per core* (example, bf16):

#tbl((auto, auto, auto, auto, auto, auto, auto),
  [], [`x`], [`w`], [`q_w`], [`acc`], [`act_a` + `act_b`], [*Total*],
  [One core], [128 KB], [512 KB], [256 KB], [256 KB], [128 KB], [1280 KB],
  [Column split, 16 cores], [128 KB], [32 KB], [16 KB], [16 KB], [128 KB], [320 KB],
)

The weights were the large part and they are divided by P. So the column split also lifts the width limit: layers wider than 512 fit, which one core cannot do at all. Measured: width 1024 at M = 128 runs on 16 cores (35.8 us per layer). The program as built uses 426 KB per core for the example, more than the 320 KB above, because it keeps two layers of weights and a 32 KB mailbox.

*Other costs.*
- DRAM traffic for the weights is unchanged in total (each tile is read once, by one core).
- The host sets runtime arguments for P cores instead of one. This adds to the fixed cost of a call (about 100 us today for a small network) and is not measured yet.
- P is at most Nt. A layer with 64 outputs can use two cores, whatever the batch.
- The table activations and the softmax keep the exponents of the scalers on the pack RISC-V. They must take them from the *global* scaler. Softmax also needs whole rows, which a column split cuts apart: it needs the gathered row on one core. ReLU and no activation need nothing extra.

= Batch split

== The idea

Row i of the output depends on row i of the input and on *all* of W. So give each core a slice of the rows of the batch.

#figure(
  block(width: 78%)[
    #grid(columns: (1fr, 14pt, 1fr, 14pt, 1fr), align: horizon,
      [#align(center, text(size: 8pt)[input, M x K \ one slice of rows per core])
       #stack(..range(4).map(i => cell(core_fill.at(i), [core #i])))],
      align(center)[x],
      [#align(center, text(size: 8pt)[W, K x N \ whole, on every core])
       #rect(width: 100%, height: 64pt, fill: luma(235), stroke: 0.4pt, align(center + horizon, text(size: 7pt)[all of W, \ quantized by every core]))],
      align(center)[=],
      [#align(center, text(size: 8pt)[output, M x N \ one slice of rows per core])
       #stack(..range(4).map(i => cell(core_fill.at(i), [core #i])))],
    )
  ],
  caption: [Batch split with P = 4. The smallest slice is one tile row (32 rows), so P is at most Mt: 4 cores in the example, and none at all for a batch of 32.],
)

== Steps

*Host.* As for the column split, but each core gets its first tile row and its number of tile rows. Only the activation and accumulator buffers shrink.

*Once, before the layers.* Each core reads and quantizes its rows of `x`. Now a core sees only a slice, so this needs one agreement on the scaler of `x`.

*Per layer, on every core at the same time:*

#tbl((auto, 1fr, auto),
  [*Step*], [*What happens*], [*Cost*],
  [1. Read], [The reader brings *all* of W to every core.], [*times P* in DRAM traffic],
  [2. Quantize W], [Pass 1 and pass 2 over all of W. Every core sees the whole tensor, so the scalers match without an agreement.], [*not divided*],
  [3. Matmul], [The core's rows x all of `q_w` into its rows of the accumulator.], [divided by P],
  [4. *Agreement*], [Local requantization scalers exchanged; minimum into LREG7.], [new, fixed],
  [5. Requantize], [The core's rows of the accumulator into its rows of the next activation buffer. Nothing is sent: the next layer on this core needs exactly these rows.], [divided by P],
  [6. Write], [Each core writes its rows of the accumulator to DRAM.], [divided by P],
)

== Costs

*Per layer, model against measurement.* Only the matmul and the requantization are divided. Every core repeats the whole weight quantization, P times the same work with the same result:

#tbl((auto, auto, auto, auto, auto, auto, auto),
  [*Cores*], [*QUANT_W*], [*MATMUL*], [*REQUANT*], [*Model*], [*Measured*], [*Measured against one core*],
  [1], [49.9], [57.2], [24.7], [131.8 us], [118.3 us], [1.0x],
  [2], [49.9], [28.6], [12.3], [90.9 us], [84.8 us], [1.4x],
  [4 (the most at M = 128)], [49.9], [14.3], [6.2], [70.4 us], [68.0 us], [1.7x],
  [no limit on P], [49.9], [0], [0], [49.9 us], [-], [2.64x at most],
)

Here the model holds: the batch split has almost no communication, so it measures what the division predicts. The last row is the ceiling for this layer shape, and M = 128 cannot get near it because it has only four tile rows.

A larger batch moves the ceiling, because the matmul and the requantization grow with M and the weight quantization does not. For M = 512 and the same layer the model gives 377 us on one core (which does not fit in L1, so it cannot be measured) and 90.8 us on 8 cores. Measured on 8 cores: 84.9 us per layer.

*Communication, per layer.* One agreement, about 1 us measured. No exchange of activations. This is the cheapest communication of the two splits.

*Memory per core* (example, bf16):

#tbl((auto, auto, auto, auto, auto, auto, auto),
  [], [`x`], [`w`], [`q_w`], [`acc`], [`act_a` + `act_b`], [*Total*],
  [One core], [128 KB], [512 KB], [256 KB], [256 KB], [128 KB], [1280 KB],
  [Batch split, 4 cores], [32 KB], [512 KB], [256 KB], [64 KB], [32 KB], [896 KB],
)

The weights stay whole on every core, so the width limit of 512 stays. What the batch split lifts is the *batch* limit: each core holds only its rows.

*Other costs.*
- DRAM traffic for the weights is multiplied by P. At 4 cores that is far below what DRAM delivers (39 GB/s per core with 8 cores reading), and the reader is not the bottleneck today, so this costs nothing visible until many cores are used.
- Table activations work row by row and the softmax needs whole rows: both are untouched by a batch split. Only the exponent on the pack RISC-V must follow the global scaler.

= Side by side

#tbl((auto, 1fr, 1fr),
  [], [*Column split*], [*Batch split*],
  [Each core holds], [a slice of the columns of W, the whole input], [all of W, a slice of the rows of the input],
  [Divided by P], [weight quantization, matmul, requantization], [matmul, requantization],
  [Not divided], [quantizing `x` (once per network)], [weight quantization (38 % of every layer)],
  [Most cores], [Nt (16 in the example)], [Mt (4 in the example)],
  [Agreements per layer], [2], [1],
  [Data between cores per layer], [the whole output, M x N bytes, to every core], [none],
  [Model, example], [8.2 us on 16 cores (16x)], [70.4 us on 4 cores (1.87x)],
  [*Measured*, example], [*15.9 us on 16 cores (7.4x)*], [*68.0 us on 4 cores (1.7x)*],
  [L1 per core, example, as built], [426 KB], [970 KB],
  [Lifts the limit on], [width], [batch],
  [Works for a batch of 32], [yes], [no],
  [Softmax], [needs the row gathered on one core], [unchanged],
)

#good[*The column split is the one that scales.* It is the only one of the two that divides all three stages. Measured, it gives 7.4 times at 16 cores where the batch split gives 1.7 at 4, and it works for every batch size. Its price is the exchange of one layer's bytes between the cores, which measures 2.4 to 6.9 us per layer at 16 cores and is now the largest loss.]

== Both together <place>

The two splits combine: a grid of cores where the *grid column* selects the slice of W's columns and the *grid row* selects the slice of the batch. Core (r, c) then:

- quantizes the columns c of W (the cores of one grid column do the same slice, each for itself, so weight quantization time is divided by the number of grid columns);
- needs only the rows r of the input, and those come from the cores of *its own grid row*. So the activations travel along rows, which is the cheapest direction on the NoC;
- takes part in the two agreements with all cores.

For the example on 16 x 4 = 64 cores the model gives 3.1 + 0.9 + 0.4 = 4.4 us of compute per layer. Measured: 8.7 us per layer, 12.2 times faster than one core for the whole 32-layer network. Splitting the batch as well helps the exchange too: each core sends a quarter of the bytes.

Measured for the example network (32 layers), time per layer on the chip:

#tbl((auto, auto, auto, auto),
  [*Grid (batch slices x column slices)*], [*Cores*], [*Per layer*], [*Against one core*],
  [1 x 16], [16], [15.9 us], [7.4x],
  [2 x 8], [16], [13.6 us], [8.7x],
  [2 x 16], [32], [10.8 us], [11.0x],
  [4 x 8], [32], [11.3 us], [10.5x],
  [4 x 16], [64], [8.7 us], [13.6x],
)

With the same 16 cores, 2 x 8 beats 1 x 16: a smaller exchange is worth more than a finer split of the weights.

Placement, as built and what the measurements say:

- The cores of one grid row are one column of cores on the chip (16 are two columns of 8 side by side), so they form a rectangle.
- The writer kernel runs on NoC 1 by default, not NoC 0. A multicast rectangle on NoC 1 must be given from its far corner; given the other way the cores hang and the board needs a reset.
- For most core rows one DRAM bank answers about 100 cycles sooner than the others. With interleaved tensors and 16 reads in flight this does not change the throughput, so it is not worth designing around.

= Measured on deep networks <measured>

`benchmarks/nn_network_multicore/run_mc.sh`; full tables in `results/mc.md`. bf16 input, every layer `width` x `width`, ReLU on every layer but the last. Times are for the whole network: wall time of one run on the device (median of 10), and the best of 1, 12 and 24 threads for the hand-written AVX2 network on the CPU (AMD EPYC 7352).

#tbl((auto, auto, auto, auto, auto, auto, auto, auto),
  [*M x width*], [*Layers*], [*Best CPU*], [*One core*], [*Best column split*], [*Best batch split*], [*Best of both*], [*Best against CPU*],
  [128 x 256], [64], [3.46 ms], [2.23 ms], [0.67 ms (1 x 8)], [1.26 ms (4 x 1)], [0.38 ms (4 x 8)], [9.0x],
  [128 x 512], [8], [1.31 ms], [0.99 ms], [0.16 ms (1 x 16)], [0.60 ms (4 x 1)], [0.13 ms (2 x 16)], [10.2x],
  [128 x 512], [32], [4.95 ms], [3.86 ms], [0.56 ms (1 x 16)], [2.20 ms (4 x 1)], [0.32 ms (4 x 16)], [15.6x],
  [128 x 512], [64], [9.30 ms], [7.63 ms], [1.06 ms (1 x 16)], [4.42 ms (4 x 1)], [0.59 ms (4 x 16)], [15.8x],
  [128 x 1024], [64], [32.5 ms], [does not fit], [2.36 ms (1 x 16)], [does not fit], [1.58 ms (2 x 16)], [20.6x],
  [512 x 512], [64], [15.7 ms], [does not fit], [3.27 ms (1 x 16)], [5.47 ms (8 x 1)], [1.17 ms (8 x 8)], [13.4x],
  [512 x 1024], [64], [62.8 ms], [does not fit], [does not fit], [does not fit], [2.86 ms (4 x 16)], [22.0x],
)

- *Depth costs nothing extra.* The time per layer is the same at 8, 32 and 64 layers (128 x 512 on 64 cores: 8.4 us per layer at 64 layers). The fixed cost of a call is spread over more layers, so deeper networks gain a little more.
- *The splits lift the L1 limit.* Width 1024 and batch 512 do not fit on one core. 512 x 1024 fits only with both splits.
- *Bit-exact.* 13 checks (`results/mc_check.txt`), up to 64 cores and 40 layers: 0 differences in output bytes, accumulators and scalers.

#warn[The CPU times were measured on a shared host under load (load average about 50), so they are pessimistic for the CPU. Measure the CPU again on a quiet machine before quoting the last column.]

= What is still open

+ *The exchange.* It is the largest loss at 16 cores per row. Multicast and using both NoCs did not solve it. Not tried yet: a 2-D block of cores per row so the traffic spreads over more links, and staggering the senders.
+ *Moving the program into the operation.* It is a benchmark program today. `execute_network_multi_core_program.cpp` does not exist yet.
+ *Table activations and softmax.* They keep the exponents of the scalers on the pack RISC-V, which must follow the global scaler. The benchmark program supports ReLU and no activation.
+ *K above 1024.* The benchmark program uses only the float requantizer.
+ *When to stay on one core.* Small layers lose to the communication; the program selection has to decide from the shapes.
+ *The host cost of a call on many cores.* The wall time is 30 to 100 us above the time on the chip in these runs; it was not studied further.
