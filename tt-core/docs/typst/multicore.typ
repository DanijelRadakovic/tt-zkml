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


#outline(indent: 1.2em, depth: 2)
#pagebreak()

= A small network with real numbers <example>

Before the real sizes, the whole idea on a network small enough to compute by hand. This section is about the matmul only: how it is cut into pieces and what the cores have to send each other. The quantization and its scalers are left out here. Every number of this section is in the figures, and the figures are drawn from the numbers by `docs/typst/img/multicore_example.py`.

== The network and how it is computed

The network gets a *batch* of M = 2 inputs, A and B. Each input is one *row* of `x` and has K = 3 features, so `x` is 2 x 3. The first layer has N = 2 neurons. Each neuron is one *column* of the weights `W1`, with one weight per feature, so `W1` is 3 x 2. The second layer has 2 neurons with 2 weights each, so `W2` is 2 x 2.

A layer is a matrix multiply. One number of the output is one row of the input times one column of the weights:

- `y1[A][0] = 1*1 + 2*2 + 3*0 = 5` (input A, neuron 0)
- `y1[A][1] = 1*0 + 2*(-1) + 3*3 = 7` (input A, neuron 1)
- `y1[B][0] = 0*1 + (-1)*2 + 2*0 = -2` (input B, neuron 0)
- `y1[B][1] = 0*0 + (-1)*(-1) + 2*3 = 7` (input B, neuron 1)

The output `y1` has one row per input and one column per neuron. ReLU replaces the negative numbers by 0 and gives `a1`, which is the input of the second layer:

- `y2[A][0] = 5*1 + 7*(-1) = -2` and `y2[A][1] = 5*2 + 7*1 = 17`
- `y2[B][0] = 0*1 + 7*(-1) = -7` and `y2[B][1] = 0*2 + 7*1 = 7`

#figure(
  image("img/example_single.png", width: 100%),
  caption: [The network on one core. The core holds every tensor whole and computes all four numbers of each layer.],
)

Two things can be read off the formulas, and each one allows one split:

- *The rows are independent.* The results of input A never use a number of input B. So different cores can compute different inputs. This is the batch split.
- *The columns are independent.* Column 0 of the output uses only column 0 of the weights. So different cores can compute different neurons. This is the column split.

== Batch split: one input per core

Core 0 gets row A of `x`, core 1 gets row B. Both need *all* of `W1` and all of `W2`, because every neuron is applied to every input.

#figure(
  image("img/example_batch.png", width: 100%),
  caption: [Batch split on two cores. Each core computes one row of every layer. The row it needs for layer 2 is the row it has just computed, so nothing moves between the cores.],
)

#tbl((auto, 1fr, 1fr),
  [], [*Core 0*], [*Core 1*],
  [holds of `x`], [row A: `[1 2 3]`], [row B: `[0 -1 2]`],
  [holds of `W1`, `W2`], [all of both], [all of both],
  [layer 1, then ReLU], [`[5 7]`, then `[5 7]`], [`[-2 7]`, then `[0 7]`],
  [sends to the other core], [nothing], [nothing],
  [layer 2], [`[-2 17]`], [`[-7 7]`],
)

The price: the weights are loaded and prepared once per core. In the figure they are grey on both cores, the same data twice.

== Column split: one neuron per core

Core 0 gets column 0 of every weight matrix, core 1 gets column 1. Both need *all* of `x`, because a neuron is applied to every feature of every input.

#figure(
  image("img/example_column.png", width: 100%),
  caption: [Column split on two cores. Each core computes one column of every layer. Layer 2 needs both columns of `a1`, so the cores send each other the column they computed (blue).],
)

#tbl((auto, 1fr, 1fr),
  [], [*Core 0*], [*Core 1*],
  [holds of `x`], [all of it], [all of it],
  [holds of `W1`], [column 0: `(1, 2, 0)`], [column 1: `(0, -1, 3)`],
  [layer 1, then ReLU], [A: 5, B: -2, then A: 5, B: 0], [A: 7, B: 7, then A: 7, B: 7],
  [*sends to the other core*], [its column `(5, 0)`], [its column `(7, 7)`],
  [input of layer 2], [A: `[5 7]`, B: `[0 7]`], [A: `[5 7]`, B: `[0 7]`],
  [holds of `W2`], [column 0: `(1, -1)`], [column 1: `(2, 1)`],
  [layer 2], [A: `5 - 7 = -2`, B: `0 - 7 = -7`], [A: `10 + 7 = 17`, B: `0 + 7 = 7`],
)

Each core loads only half of the weights. The price is the *exchange*: after every layer but the last, a core sends its part of the output to the other cores, because the next layer needs the whole row. In the figure the input of layer 2 has two colours on each core: the half the core computed and the half it received.

== Both: one input and one neuron per core

Four cores in a 2 x 2 grid. The grid row selects the input, the grid column selects the neuron, so each core computes a single number of each layer.

#figure(
  image("img/example_both.png", width: 100%),
  caption: [Both splits on four cores. The exchange stays inside a grid row: the two cores of input A swap their numbers, the two cores of input B swap theirs. Nothing goes between the grid rows.],
)

#tbl((auto, auto, auto, auto, auto, 1fr),
  [*Core*], [*Holds of `x`*], [*Holds of `W1`*], [*Layer 1, ReLU*], [*Receives*], [*Layer 2*],
  [(A, 0)], [row A], [column 0], [5, then 5], [7 from (A, 1)], [`5*1 + 7*(-1) = -2`],
  [(A, 1)], [row A], [column 1], [7, then 7], [5 from (A, 0)], [`5*2 + 7*1 = 17`],
  [(B, 0)], [row B], [column 0], [-2, then 0], [7 from (B, 1)], [`0*1 + 7*(-1) = -7`],
  [(B, 1)], [row B], [column 1], [7, then 7], [0 from (B, 0)], [`0*2 + 7*1 = 7`],
)

== The same in tiles: 128 inputs, layers of 512 x 512

The card does not work on single numbers but on *tiles* of 32 x 32 numbers, so the real tensors are drawn in tiles. The network of the measurements has a batch of M = 128 inputs with K = 512 features each, and every layer has N = 512 neurons. In tiles: `x` is 4 x 16, the weights of a layer are 16 x 16, the output of a layer is 4 x 16. Because every layer is 512 x 512, the output of a layer has the shape of its input, and the pictures below hold for each of the layers.

The matmul is the one of the small example with a tile in the place of a number. One output tile is one *row of tiles* of `x` times one *column of tiles* of `W`:

- `y[m][n] = x[m][0]*W[0][n] + x[m][1]*W[1][n] + ... + x[m][15]*W[15][n]`

That is 16 tile multiplies for one output tile and 4 x 16 x 16 = 1024 tile multiplies for a layer. In every picture one output tile is outlined in black, together with the row of `x` tiles and the column of `W` tiles it is computed from.

#figure(
  image("img/tiles_single.png", width: 100%),
  caption: [One layer on one core, in tiles. The core holds all 64 tiles of `x` and all 256 tiles of `W`, and computes all 64 output tiles.],
)

#figure(
  image("img/tiles_batch.png", width: 100%),
  caption: [Batch split on four cores. Each core holds one tile row of `x` (32 inputs) and all of `W`, and computes one tile row of the output. The outlined row of `x` tiles is whole on the core, so is the column of `W` tiles. The output row stays on the core as the input of the next layer.],
)

#figure(
  image("img/tiles_column.png", width: 100%),
  caption: [Column split on four cores. Each core holds all of `x` and four tile columns of `W` (128 neurons), and computes four tile columns of the output. The next layer needs all 16 columns, so each core sends its 16 tiles to the three other cores and receives 48.],
)

#figure(
  image("img/tiles_both.png", width: 93%),
  caption: [Both splits on four cores, a 2 x 2 grid. Each core holds two tile rows of `x` and eight tile columns of `W`. The exchange stays inside a grid row: core (0, 0) and core (0, 1) hold the same inputs and swap their halves of the output; the cores of grid row 1 do the same.],
)

#tbl((auto, auto, auto, auto, auto),
  [*Per core, per layer*], [*One core*], [*Batch split 4 x 1*], [*Column split 1 x 4*], [*Both 2 x 2*],
  [tiles of `x` on the core], [4 x 16 = 64], [1 x 16 = 16], [4 x 16 = 64], [2 x 16 = 32],
  [tiles of `W` on the core], [16 x 16 = 256], [16 x 16 = 256], [16 x 4 = 64], [16 x 8 = 128],
  [output tiles it computes], [4 x 16 = 64], [1 x 16 = 16], [4 x 4 = 16], [2 x 8 = 16],
  [tile multiplies], [1024], [256], [256], [256],
  [output tiles it sends], [none], [none], [16, to 3 cores], [16, to 1 core],
  [held by more than one core], [nothing], [`W`, by all 4], [`x`, by all 4], [`x` and `W`, by 2 each],
)

#pagebreak()

= The same example with quantization, matmul and activation <quant>

In @example the matmul was cut into pieces. On the card the matmul does not run on floats: the tensors are first turned into 8-bit integers, and the result is turned back into 8-bit integers for the next layer. This section adds those steps to the same small network, first on one core and then with each split. The figures are drawn from the numbers by `docs/typst/img/multicore_quant.py`, with the rules of the operation.

== The three steps of a layer

+ *Quantize.* A tensor is multiplied by its *scaler*, a power of two, and rounded to integers. The scaler is the largest power of two that keeps the largest absolute value of the *whole tensor* at or below 127. So one tensor has one scaler, and every value fits in 8 bits.
+ *Matmul and activation.* The 8-bit integers are multiplied and summed exactly into a 32-bit integer, the *accumulator*. ReLU runs on the accumulator: a negative sum becomes 0.
+ *Requantize.* The accumulator is too large for 8 bits, so it is quantized again by the same rule: one power of two for the whole accumulator, chosen from its largest absolute value after ReLU. The result is 8-bit again and is the input of the next layer. Only the first layer quantizes its input from floats.

== On one core

#figure(
  image("img/quant_single.png", width: 100%),
  caption: [The network of @example in integers, on one core. Each scaler is chosen from the largest value of the whole tensor, written under it.],
)

Step by step, with the numbers of the figure:

- *Scaler of `x`.* The largest absolute value of `x` is 3. `3 * 32 = 96` fits in 127 and `3 * 64 = 192` does not, so the scaler is 32 = 2#super[5]. Input A becomes `[32 64 96]`.
- *Scaler of `W1`.* Its largest value is 3 as well, so again 2#super[5].
- *Matmul.* `acc1[A][0] = 32*32 + 64*64 + 96*0 = 5120`. This is the float result 5 times `32 * 32 = 1024`: the two scalers multiply.
- *ReLU.* `acc1[B][0] = -2048` becomes 0. The other three stay.
- *Requantize.* The largest value is 7168. `7168 / 64 = 112` fits in 127 and `7168 / 32 = 224` does not, so the scaler is 1/64. `out1` is `[80 112]` for input A and `[0 112]` for input B.
- *Layer 2.* Its input is `out1`, which is already 8-bit, so only `W2` is quantized (largest value 2, scaler 2#super[5]). `acc2[A][1] = 80*64 + 112*32 = 8704`, the largest value, and `8704 / 128 = 68`, so the scaler is 1/128.

Every integer is the float value of @example times a known power of two, so nothing is lost in this example:

#tbl((auto, auto, auto, 1fr),
  [*Tensor*], [*Integers*], [*Divide by*], [*Float values, as in @example*],
  [`out1`], [`[80 112]`, `[0 112]`], [`32 * 32 / 64 = 16`], [`[5 7]`, `[0 7]`],
  [`out2`], [`[-8 68]`, `[-28 28]`], [`16 * 32 / 128 = 4`], [`[-2 17]`, `[-7 7]`],
)

#note[The example has values that divide evenly. With real data the multiplication by the scaler leaves a fraction, which is rounded to the nearest integer. That rounding is the only place where the integer network differs from the float one.]

== What a split changes: a core sees only its part

The matmul and ReLU are cut exactly as in @example, number by number. The new problem is the scaler. It is one number for the *whole* tensor, chosen from the largest value of the whole tensor, and a core that holds a part sees only the largest value of its part.

So every scaler of a tensor that is spread over several cores takes two steps: each core computes the scaler of its own part, the cores send each other that one number, and all use the *smallest*. The smallest scaler belongs to the core with the largest value, so it is the scaler one core would have chosen for the whole tensor. Only then the cores quantize. This is the *agreement*, the red arrows of the figures. It is one number per core and per tensor; the exchange of @example (blue) is a whole part of a tensor.

== Batch split

#figure(
  image("img/quant_batch.png", width: 100%),
  caption: [Batch split with quantization. Under each tensor: the scaler the core finds from its own part, and the one the two cores agree on.],
)

#tbl((auto, auto, auto, auto, 1fr),
  [*Scaler of*], [*Core 0 (input A)*], [*Core 1 (input B)*], [*Agreed*], [*Why*],
  [`x`], [largest 3: 2#super[5]], [largest 2: 2#super[5]], [2#super[5]], [each core holds one row of `x`],
  [`W1`, `W2`], [2#super[5]], [2#super[5]], [no agreement], [both cores hold all of the weights, so they compute the same scaler],
  [requantization 1], [largest 7168: 1/64], [largest 7168: 1/64], [1/64], [each core holds one row of the accumulator],
  [requantization 2], [largest 8704: 1/128], [largest 3584: 1/32], [1/128], [core 1 alone would choose 1/32; with it `8704 / 32 = 272` of core 0 would not fit],
)

The batch split sends no tensor data, but it is not free of communication: one agreement for `x` and one per layer for the requantization.

== Column split

#figure(
  image("img/quant_column.png", width: 100%),
  caption: [Column split with quantization. The cores agree on the scaler of each weight tensor and of each requantization, and exchange the 8-bit output of layer 1.],
)

#tbl((auto, auto, auto, auto, 1fr),
  [*Scaler of*], [*Core 0 (neuron 0)*], [*Core 1 (neuron 1)*], [*Agreed*], [*Why*],
  [`x`], [2#super[5]], [2#super[5]], [no agreement], [both cores hold all of `x`],
  [`W1`], [largest 2: 2#super[5]], [largest 3: 2#super[5]], [2#super[5]], [each core holds one column of `W1`],
  [requantization 1], [largest 5120: 1/64], [largest 7168: 1/64], [1/64], [each core holds one column of the accumulator],
  [`W2`], [largest 1: 2#super[6]], [largest 2: 2#super[5]], [2#super[5]], [core 0 alone would scale its column by 64, core 1 by 32: two scales in one tensor],
  [requantization 2], [largest 3584: 1/32], [largest 8704: 1/128], [1/128], [as above],
)

The order matters. The requantization of layer 1 has to be agreed *before* a core can produce its 8-bit `out1`, and `out1` has to be exchanged before the matmul of layer 2 can start. So per layer the column split has two agreements and one exchange, and the cores wait for each other at each of them.

== Both

#figure(
  image("img/quant_both.png", width: 100%),
  caption: [Both splits with quantization. The scaler of `x` is agreed between the grid rows, the scaler of a weight tensor inside a grid row, the scaler of a requantization among all four cores. The 8-bit output is exchanged inside a grid row.],
)

Each core computes one number of each layer, so each core's own scaler comes from that single number. Core (B, 0) computes `acc1 = -2048`, which ReLU turns into 0: its own part is all zero and puts no limit on the scaler. Core (A, 0) computes `acc2 = -1024` and alone would choose 1/16; the four cores agree on 1/128, which core (A, 1) needs for its 8704.

#tbl((auto, 1fr, 1fr),
  [*Scaler of*], [*Who holds different parts*], [*Who agrees*],
  [`x`], [the grid rows (different inputs)], [the cores of a grid column],
  [the weights of a layer], [the grid columns (different neurons)], [the cores of a grid row],
  [a requantization], [every core], [all cores: first inside the grid row, then along the grid column],
)

== In tiles

For the layer of 128 x 512 of @example nothing changes but the sizes: a core quantizes, multiplies and requantizes the tiles it holds, and the scalers are still one number per tensor however many tiles the tensor has. The figures show the first layer, the one that quantizes `x` from floats; in the later layers the input is already the 8-bit output of the layer before. Hatched tiles are floats, plain tiles are 8-bit integers, dotted tiles are the 32-bit accumulator. A scaler written in red is one the cores have to agree on.

#figure(
  image("img/quant_tiles_single.png", width: 100%),
  caption: [One layer on one core, in tiles, with the quantization. The core quantizes 64 tiles of `x` and 256 tiles of `W`, does 1024 tile multiplies and requantizes 64 accumulator tiles. Every scaler is its own.],
)

#figure(
  image("img/quant_tiles_batch.png", width: 100%),
  caption: [Batch split on four cores. Every core quantizes all 256 tiles of `W` (grey: the same work four times) and computes the same `W` scaler without asking. The scalers of `x` and of the requantization are agreed by the four cores. No tiles are sent.],
)

#figure(
  image("img/quant_tiles_column.png", width: 100%),
  caption: [Column split on four cores. Every core quantizes all 64 tiles of `x` (grey) and only its 64 tiles of `W`. The scalers of `W` and of the requantization are agreed by the four cores, then each core sends its 16 output tiles, 8-bit, to the three others.],
)

#figure(
  image("img/quant_tiles_both.png", width: 100%),
  caption: [Both splits on four cores, a 2 x 2 grid. The scaler of `x` is agreed by the two cores of a grid column, the scaler of `W` by the two cores of a grid row, the scaler of the requantization by all four. The 16 output tiles go to the other core of the grid row.],
)

#tbl((auto, auto, auto, auto, auto),
  [*Per core, per layer*], [*One core*], [*Batch split 4 x 1*], [*Column split 1 x 4*], [*Both 2 x 2*],
  [`x` tiles it quantizes (layer 1 only)], [64], [16], [64], [32],
  [`W` tiles it quantizes], [256], [256], [64], [128],
  [tile multiplies], [1024], [256], [256], [256],
  [accumulator tiles: ReLU and requantize], [64], [16], [16], [16],
  [agreement of the `x` scaler], [none], [4 cores], [none], [2 cores],
  [agreement of the `W` scaler], [none], [none], [4 cores], [2 cores],
  [agreement of the requantization scaler], [none], [4 cores], [4 cores], [4 cores],
  [8-bit output tiles it sends], [none], [none], [16, to 3 cores], [16, to 1 core],
)

The table also shows why the batch split gains less than its tile multiplies suggest: every core still quantizes all 256 tiles of the weights. The measurements are in @measured.

== Core distribution strategies <distribution>

So far "core (r, c)" was a position in the grid. On the chip it has to be a real core, and which one is a choice. The kernels do not care: every core gets the NoC coordinates of the cores of its grid row and of its grid column as run-time arguments, and every transfer is addressed to one core. So any assignment gives the same result, bit for bit. What changes is which grids can be placed at all, and how far the bytes travel.

The card has 11 columns of 10 worker cores. Three strategies were looked at. The operation uses the first; the other two exist only in a benchmark (`benchmarks/nn_network_placement`, the kernels of the operation with the placement as a parameter).

#let chip_colors = (rgb("#cfe2f3"), rgb("#d9ead3"), rgb("#fce5cd"), rgb("#e6e0f0"), rgb("#f4cccc"), rgb("#fff2cc"), rgb("#d0e0e3"), rgb("#ead1dc"))
#let chip(R, C, how) = {
  let w = calc.ceil(C / 10)
  let per = calc.ceil(C / w)
  let cells = ()
  for y in range(10) {
    for x in range(11) {
      let r = -1
      if how == "rect" {
        let rr = calc.quo(x, w)
        let c = calc.rem(x, w) * per + y
        if rr < R and y < per and c < C { r = rr }
      } else {
        let i = x * 10 + y
        if i < R * C { r = calc.quo(i, C) }
      }
      cells.push(rect(width: 9pt, height: 9pt, inset: 0pt, stroke: 0.3pt + luma(140),
        fill: if r < 0 { white } else { chip_colors.at(calc.rem(r, 8)) },
        align(center + horizon, text(size: 5pt, if r < 0 { "" } else { str(r) }))))
    }
  }
  grid(columns: 11, ..cells)
}

#figure(
  grid(columns: 4, column-gutter: 14pt, row-gutter: 5pt, align: center,
    chip(4, 16, "rect"), chip(4, 16, "linear"), chip(6, 16, "linear"), chip(16, 4, "linear"),
    text(size: 8pt)[4 x 16, rectangle], text(size: 8pt)[4 x 16, linear], text(size: 8pt)[6 x 16, linear only], text(size: 8pt)[16 x 4, linear only],
  ),
  caption: [The 11 x 10 worker cores; the number and the colour are the grid row of a core. In the rectangle a grid row of 16 is two chip columns of 8 and two cores of every column stay free. Packed linearly a grid row continues in the next chip column.],
)

*Option 1: the rectangle only (as built).* A grid row takes whole chip columns: one column for up to 10 cores, two columns side by side for 11 to 16. A grid fits when R x ceil(C / 10) is at most 11.

*Option 2: pack linearly.* Core (r, c) is number r x C + c, counted down the chip columns. A grid row is still a contiguous run of cores, but it may start in the middle of a column. A grid fits when R x C is at most 110.

*Option 3: the rectangle where it fits, linear otherwise.* Every grid that runs today keeps its place; only the grids that are refused today get the linear packing.

#tbl((auto, 1fr, 1fr, 1fr),
  [], [*Option 1: rectangle*], [*Option 2: linear*], [*Option 3: rectangle, else linear*],
  [Which grids fit], [R x ceil(C / 10) ≤ 11. Refused although the cores are there: 16 x 1, 16 x 2, 16 x 4, 12 x 8, 6 x 16, 8 x 12.], [R x C ≤ 110: all of them.], [R x C ≤ 110: all of them.],
  [Speed of the grids that fit today], [The reference. The fastest placement measured for every one of them.], [0 to 9 % slower (table below).], [As option 1.],
  [Speed of the other grids], [They do not run.], [As measured below.], [As option 2.],
  [Cores left unused], [Up to 2 of every 10 with C = 16 (two columns of 8).], [None inside the packing.], [As option 1 for the old grids.],
  [The automatic choice], [Unchanged.], [More candidates, and the estimate of the run time knows nothing about the placement.], [More candidates; the new ones need their own term in the estimate.],
  [Code], [None.], [About ten lines in the plan (`core()` and the test that the grid fits). All measured times change.], [The same lines and a case distinction.],
)

_Measured_ (bf16, ReLU, 32 layers, median of 30 runs; every run compared bit for bit with the operation). First the price of the linear packing for grids that also fit as a rectangle:

#tbl((1fr, auto, auto, auto),
  [*Network (M x width), grid*], [*Rectangle*], [*Linear*], [*Difference*],
  [128 x 512, 4 x 16], [331 us], [350 us], [\+ 6 %],
  [128 x 512, 2 x 16], [389 us], [420 us], [\+ 8 %],
  [512 x 512, 8 x 8], [619 us], [644 us], [\+ 4 %],
  [512 x 512, 4 x 16], [718 us], [718 us], [0 %],
  [512 x 768, 4 x 12], [1075 us], [1176 us], [\+ 9 %],
  [512 x 256, 8 x 4], [332 us], [363 us], [\+ 9 %],
)

Then what the grids that only fit linearly are worth, against the best grid that fits as a rectangle:

#tbl((1fr, auto, auto, auto),
  [*Network (M x width)*], [*Best rectangle*], [*Best grid that needs the linear packing*], [],
  [512 x 512], [8 x 8: 619 us], [16 x 4: 1015 us], [64 % slower],
  [512 x 256], [8 x 8: 321 us], [16 x 4: 337 us], [5 % slower],
  [512 x 1024], [4 x 16: 1517 us], [16 x 4: 3572 us], [2.4 times slower],
  [512 x 768], [4 x 12: 1075 us], [8 x 12: 1104 us], [3 % slower],
  [384 x 512], [6 x 8: 567 us], [6 x 16: 530 us], [*7 % faster*],
  [1024 x 512], [8 x 8: 933 us], [16 x 4: 1159 us], [24 % slower],
  [512 x 512, 200 layers], [8 x 8: 3432 us], [16 x 4: 5994 us], [75 % slower],
)

Two things follow.

- *More grid rows instead of grid columns does not pay.* In every network 16 rows with few columns lost to 8 x 8 or 4 x 16. This fits the table above ("every core still quantizes all the tiles of the weights" in a batch split): only the column split divides the work on the weights. A grid that is refused today wins only when it has more cores at the same number of columns, 6 x 16 against 4 x 16.
- *Where the cores are is worth up to 9 %*, more than the cost of a single message suggests (@agree). The rectangle keeps the cores of a grid row, which exchange the activations, in one or two chip columns.

#good[*Decision:* option 1 stays. Option 2 makes what runs today slower. Option 3 adds placement code and candidates the estimate cannot rank, for one network of seven and 7 %. The numbers are in `benchmarks/nn_network_placement/results/place.txt`.]

#pagebreak()

= How many cores a network uses <cores>

The sizes of the tensors set the limits. Between the limits the number of cores is a choice, and today it is made by hand.

== What the sizes of the tensors limit

A grid of R x C cores has R grid rows, each with a slice of the batch, and C grid columns, each with a slice of the neurons of every layer.

#tbl((auto, 1fr, auto),
  [*Limit*], [*Where it comes from*], [*For 128 x 512*],
  [R is at most Mt], [The batch split cuts tile rows of `x`, and a core needs at least one. The Mt tile rows have to divide evenly over the R grid rows.], [R = 1, 2 or 4],
  [C is at most Nt], [The column split cuts tile columns of the weights. The same C is used for every layer, so the tile columns of every layer have to divide evenly over the C grid columns.], [C = 1, 2, 4, 8 or 16],
  [a smallest number of cores], [Each core has to hold its part of `x`, of the weights and of the accumulator in its L1, about 1.4 MB. Large tensors do not fit on few cores.], [fits on one core],
  [R and C are at most 16], [The mailbox of the benchmark program has 16 places per grid row and per grid column.], [not reached by R],
  [the grid fits on the chip], [The cores of a grid row are placed in whole columns of the 11 x 10 worker cores: one column for C up to 10, two columns of 8 for C = 16. So R x ceil(C / 10) is at most 11 (@distribution).], [up to 4 x 16 (8 columns)],
)

The memory limit is the one that forces several cores. A layer of 128 x 1024 does not fit on one core at all, and of the grids tried for 512 x 1024 only 4 x 16 fits (@measured).

== What is a free choice

Between the limits every grid computes the same result, bit for bit. Which grid is the fastest does not follow from the sizes alone, because more cores also mean more exchange and more agreement. Measured for 128 x 512, per layer on the chip:

#tbl((auto, auto, auto, auto, auto, auto),
  [*Grid*], [1 x 1], [4 x 1], [1 x 4], [1 x 16], [4 x 16],
  [*Cores*], [1], [4], [4], [16], [64],
  [*Time per layer*], [118.3 us], [68.0 us], [31.9 us], [15.9 us], [8.7 us],
)

Four times the cores never gives a quarter of the time. For a small network the exchange and the agreements can cost more than the split saves, and one core is the better choice.

== How it is decided

The `execute_network` operation decides by itself, in `select_program_factory`:

+ It lists every grid the limits allow: R divides the tile rows of the batch, C divides the tile columns of every layer.
+ It estimates the run time of each grid and of one core (`estimate_us` in `multi_core_plan.hpp`): what the stages cost per tile on one core, what the agreements and the exchange add per layer, and what the host pays per core to start the program. The numbers are fitted to measurements on the card.
+ It takes the fastest. If that is one core, or no grid fits, the `SingleCore` program runs; otherwise the `MultiCore` program on that grid.

So a small network stays on one core, because the agreements, the exchange and the start of many cores cost more than the split saves. A caller that knows better passes the grid (`NetworkGrid{rows, cols}`, 1 x 1 forces one core); a grid that is not possible is refused with the reason. `network_grid(x, weights, activations)` returns what the operation would choose. @operation has the measurements.

#note[The estimate ranks the grids; it is within about 20 % of the measured times. Where two grids are that close the choice can be the slower of the two.]

#pagebreak()

= The current implementation: one core

#note[Both splits, and the two together, are *built and measured* as a benchmark program (`benchmarks/nn_network_multicore`, modes `mc` and `mccheck`). They are bit-exact against the CPU reference and against `execute_network` on one core. The `execute_network` operation has the same program since (@operation); this section and the next four describe the one-core program and the measurements of the benchmark program. The tables of sections 6 and 7 show the model (single-core stage times divided by the number of cores) next to the measurement; where they differ, the measurement is right.]

After @quant all examples use one network unless stated otherwise: batch M = 128, every layer 512 x 512, bf16 input, so in tiles Mt = 4, Kt = 16, Nt = 16. Card: Blackhole, 11 x 10 worker cores, 1350 MHz (1 cycle = 0.74 ns).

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
  [*Pick the program*], [`select_program_factory` returns `SingleCore` when one core is the fastest by its estimate or the only possibility, otherwise `MultiCore` (@cores). The steps below are the ones of `SingleCore`.],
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

== The steps of one layer as a picture

The pictures use a small layer so that every tile can be drawn: batch 128, 128 inputs and 128 outputs, so `x`, `W`, the accumulator and the output are each 4 x 4 tiles. All layers have the same shape. A filled tile is on the core; a white tile is not.

#figure(
  image("img/multicore_single.png", width: 100%),
  caption: [One core. Steps 2 to 6 repeat for every layer; the two activation buffers swap roles each time.],
)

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

Every core runs the same program, so every core's CBs are at the same L1 addresses. A core can therefore write straight into a peer's buffer without asking for the address. As built, the messages go into a *mailbox* in L1: one 64-byte slot per kind of message and sender, holding a value and a tag that names the round. (A NoC transfer needs the same 64-byte alignment at both ends, which is why a slot is 64 bytes.) The mailbox has its own document, `mailbox.pdf`: the layout, the tag, and the cases that went wrong.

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

A layer takes tens of microseconds; a message takes a quarter of a microsecond at worst. Per message the difference between a near and a far core is small: same row is cheapest, same column next, about 0.1 us apart. *Which stages a split parallelizes matters far more than which cores it uses.* But a layer has many transfers on links that the cores share, and the whole network does feel where the cores are: the same grid placed differently was measured 0 to 9 % slower (@distribution).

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

The same steps as a picture, on 4 cores. The pictures use a small layer so that every tile can be drawn: batch 128, 128 inputs and 128 outputs, so `x`, `W`, the accumulator and the output are each 4 x 4 tiles. All layers have the same shape. A filled tile is on the core; a white tile is not. Grey is data that every core holds a copy of; a colour is data that one core holds or produced.

#figure(
  image("img/multicore_column.png", width: 100%),
  caption: [Column split, 1 x 4 cores. Each core holds one tile column of the weights and the whole input. Two agreements and one exchange per layer.],
)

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

The same steps as a picture, on 4 cores (same small layer as before):

#figure(
  image("img/multicore_batch.png", width: 100%),
  caption: [Batch split, 4 x 1 cores. Each core holds one tile row of the batch and all of the weights. One agreement per layer, no exchange; the weight quantization is repeated on every core.],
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

As a picture, on 2 x 2 cores (same small layer as before):

#figure(
  image("img/multicore_both.png", width: 100%),
  caption: [Both splits, 2 x 2 cores. Core (r, c) holds batch slice r and column slice c. The weights are agreed and the bytes exchanged only inside a grid row; the requantization scaler is agreed among all cores.],
)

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

- The cores of one grid row are one column of cores on the chip (16 are two columns of 8 side by side), so they form a rectangle. Of the placements that were measured this is the fastest for every grid it can hold (@distribution).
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

= The operation on a grid of cores <operation>

The `MultiCore` program of `execute_network` is the benchmark program of @measured moved into the operation (`execute_network_multi_core_program.cpp`, `multi_core_plan.hpp`, the kernels `execute_network_multi_core.cpp`, `multi_core_reader.cpp`, `multi_core_writer.cpp`), with the grid chosen by the operation (@cores) and with every activation of the one-core program.

== What had to be added for the activations

- *Table activations* (sigmoid, tanh, swish, gelu, leaky ReLU). The table of a layer depends on the exponents of the scalers, which the pack RISC-V of the compute kernel tracks. On a grid it has to track the *agreed* scalers: it reads the exponent from the tile the writer hands to compute. The table is then applied to the core's own slice, before the slice is exchanged, so this work is divided by both splits.
- *Softmax.* It needs whole rows, and with a column split a core has a slice of them. What a core needs of the rest of a row are two numbers: the row's largest value and the row's sum. So a softmax layer requantizes its slice without a table, the slice goes into the core's own next activation buffer, and there the pack RISC-V computes the softmax of the slice in three steps with two rounds among the cores of the grid row in between: the largest value of every row of the slice (round 1: the largest of the C values is the row's), the sum of the exponentials of the slice against that value (round 2: the sum of the C values is the row's), the results. Two rounds because the definition is in integers on a rounded table of exp: a sum taken against the largest value of a slice cannot be converted exactly to the row's. The values travel like the messages of the mailbox, in slots of L1 that the other cores write (`multi_core_layout.hpp`, "The softmax"), with the nonce of the launch in the tag. Then the writer sends the finished slice to the other cores of the row, or to DRAM. Until 2026-12-04 every core of a grid row computed the softmax of the complete rows, so the column split did not divide this work (@softmaxsplit).

== Bit-exactness

The result does not depend on the grid. 48 comparisons of the operation on a grid against the operation on one core have 0 differences in every output byte, every accumulator and every scaler: every activation on 2 x 1, 1 x 2, 2 x 2 and 4 x 4 cores, a softmax between the layers and at the end, fp32 and bf16, up to 11 x 10 = 110 cores (`results/op_check.txt`). The tests of the operation pass on one core and with a grid forced, and a new test (`GridMatchesOneCore`) compares five grids with one core on a network of changing widths.

== The operation against the CPU

Wall time of one call, bf16, ReLU on every layer but the last, 32 layers at most (the limit of the operation). The CPU is the AVX2 network on the best thread count of the host. *One core* is the operation forced to 1 x 1.

#tbl((auto, auto, auto, auto, auto, auto, auto, auto),
  [*M x width*], [*Layers*], [*Best CPU*], [*One core*], [*Chosen grid*], [*On the grid*], [*vs one core*], [*vs CPU*],
  [64 x 64], [4], [36 us], [85 us], [1 x 1], [91 us], [-], [0.4x],
  [128 x 128], [8], [239 us], [163 us], [2 x 4], [114 us], [1.4x], [2.1x],
  [128 x 256], [16], [849 us], [676 us], [2 x 8], [214 us], [3.2x], [4.0x],
  [128 x 512], [32], [4798 us], [3871 us], [4 x 16], [455 us], [8.5x], [10.6x],
  [256 x 512], [32], [6845 us], [does not fit], [4 x 16], [598 us], [-], [11.4x],
  [512 x 512], [32], [10.91 ms], [does not fit], [8 x 8], [764 us], [-], [14.3x],
  [128 x 1024], [32], [15.09 ms], [does not fit], [4 x 16], [1114 us], [-], [13.5x],
  [512 x 1024], [32], [29.41 ms], [does not fit], [4 x 16], [1567 us], [-], [18.8x],
)

- The smallest network stays on one core, and there the CPU wins: a call costs the host about 80 to 100 us whatever runs on the chip.
- From 128 x 256 on the grid is 3 to 8 times faster than one core, and four of the eight networks do not fit on one core at all.
- Against the CPU the gain grows with the size of the network, to 18.8 times for 512 x 1024.

== All 110 worker cores

A batch of M = 352 is 11 tile rows, and a width of 320 or 640 is 10 or 20 tile columns. So a grid of 11 x 10 uses every worker core of the card, each with one tile row and one or two tile columns. 32 layers, bf16, ReLU.

#tbl((auto, auto, auto, auto, auto, auto, auto),
  [*M x width*], [*Best CPU*], [*One core*], [*11 x 5, 55 cores*], [*11 x 10, 110 cores*], [*110 cores vs one core*], [*110 cores vs CPU*],
  [352 x 320], [3583 us], [3427 us], [482 us], [501 us], [6.8x], [7.1x],
  [352 x 640], [12.97 ms], [does not fit], [1092 us], [1125 us], [-], [11.5x],
)

#warn[110 cores are not faster than 55 here. With one tile row and one or two tile columns per core there is almost no work left to divide, and what remains per layer is the agreements along 11 and 10 cores and the exchange. The operation chose 11 x 10 for both networks, about 3 % slower than 11 x 5: the two are closer than the estimate can tell apart.]

== Table activations and the softmax

128 x 512, 16 layers, the activation on every layer but the last; *softmax* is ReLU with a softmax as the last layer. All on the chosen grid of 4 x 16.

#tbl((auto, auto, auto, auto),
  [*Activation*], [*One core*], [*4 x 16 cores*], [*Gain*],
  [sigmoid], [8180 us], [382 us], [21.4x],
  [gelu], [8070 us], [383 us], [21.1x],
  [leaky ReLU], [8177 us], [382 us], [21.4x],
  [softmax as the last layer], [6079 us], [1326 us], [4.6x],
)

A table activation is a loop on the pack RISC-V over every output byte, by far the slowest stage on one core. On a grid each core runs it on its own slice only, so the gain is larger than for ReLU. The softmax gained less in this measurement because it was only divided by the four grid rows; that has changed since, see @softmaxsplit.

#note[Since 2026-12-08 the loop of a table activation, like the rows of a softmax, is divided among the *three* compute RISC-Vs of a core (@trisc). The numbers of this table are from before that.]

= Problems that occurred and what the audit fixed <audit>

The grid program was reviewed on 2026-12-04 (audit round 7; the full record is in `tt-zkml/docs/audit.md`, section 14). Three reviewers worked independently: one read the kernels, one the host code, one ran experiments on the device. In isolation the program was right: about 3,000 grid runs against one core, no difference and no hang. The problems were at the edges: what an *earlier* program leaves behind, very deep networks, and the host's cache. Every fix has a test that fails without it.

== Wrong results

#tbl((auto, 1fr, 1fr),
  [*Problem*], [*What happened*], [*Fix*],
  [Stale mailbox words],
  [A message was recognised by a tag that was the same in every run. L1 is not cleared between programs, so a word left by an earlier program (its last message, the slots of an aborted run, or tensor data with the same bits) was taken for the message of a peer. A core then requantized with the scaler of another network: a complete, wrong output, no error. Reproduced: 15 of 20, 13 of 20 and 10 of 10 runs wrong in three constructions.],
  [Every tag carries an 18-bit *nonce* of the launch, new for every call (also on a program-cache hit). The kernel clears the tags of its slots and of its transmit words when it ends. After the fix 0 wrong, also across processes.],
  [The output ring after it wraps],
  [With a column split the slice of every layer goes through the 8-page ring `c_out`. Compute and writer both assumed that every layer starts at page 0 of the ring. That only holds when every slice has a tile count that divides 8: with layers of different widths the layer after the wrap was garbage. Found by the benchmark of deep networks, before the review; the earlier checks used square networks.],
  [The position in the ring is carried from layer to layer in both kernels.],
  [The grid was not in the cache key],
  [The grid the operation chooses (or `ZKML_NETWORK_GRID`) was decided inside the device operation, after the program cache had been asked. The first program built for a shape was reused whatever grid a later call wanted.],
  [The grid is resolved before the launch and is part of the attributes, so of the key.],
  [Weights in different memory],
  [Weights partly in L1 and partly in DRAM were accepted and all read as one type.],
  [Refused with an error.],
)

== Hangs

#tbl((auto, 1fr, 1fr),
  [*Problem*], [*What happened*], [*Fix*],
  [Layer 256],
  [`wait_front(n)` on the accumulator buffer compares n with a 16-bit count of all pages _ever_ pushed, not of the pages that are there. From the second layer on the sweep therefore did not wait at all (no wrong result was seen from that in any check), and when the count wrapped at 65,536 pages it waited for ever: layer 256 with a 256-page buffer. This is in the one-core kernel too.],
  [`rebase_front` before the sweeps of each layer sets the reference of the count to the pages pushed before the layer. 256 layers and more run on one core and on a grid (@depth).],
  [The poll and the L1 cache],
  [The writer waited for a message with a bare loop on the tag word. Another core writes that word over the NoC, which the RISC-V's data cache does not see. Not observed to fail; it rested on the cached line being evicted.],
  [`invalidate_l1_cache()` before every read of a slot, and before reading the scaler tile the packer wrote.],
)

== Hazards closed without a reproduction

- *Store, then send.* The NoC reads a message out of L1; the store that put it there may not have reached L1 yet. The kernel now reads the words back before it asks the NoC.
- *One transmit word for all messages.* A next message could be written while the NoC was still reading the previous one. Now there is a transmit word per kind and bank.

== Host

- *Reading the results back* read the device once per layer and per element. Now once per tensor (`scaler_values()`, `acc_raw_all()`).
- *A grid from the environment or the attributes* was not bounded. Now each side must be 1 to 16, or 0 x 0 for "choose".
- *`network_grid()`*, which only reports the choice, built the table bank on the device as a side effect. It does not any more.

== Popping a page: the barrier, not "flushed"

The NoC reads the source of a write out of L1 after the instruction that asked for it. The writer freed the pages of the ring `c_out` and of the accumulator after `noc_async_writes_flushed()`, which waits until the *requests were sent*, as tt-metal's own kernels do. That the source has been read completely at that moment is a convention; the documentation does not state it. If it were false, compute would overwrite a page that is still being sent.

A stress test was written for exactly this (`benchmarks/noc_flush_stress`): fill a source, write it, wait, overwrite it at once, read the destination back. _Measured_: with no wait (the control) the last 64 bytes of a 4 KB transfer arrive overwritten in every iteration that overwrites the tail first; with "flushed", *0 wrong words in about 20 million iterations*, up to 64 cores sending to 64 cores at once, to L1 and to DRAM, on both NoCs. So the convention held on this card. (For transfers of 1 KB and less the control finds nothing, so the test says nothing about those.)

It is still an observation, so the two pops now wait for `noc_async_write_barrier()`: every destination has *acknowledged* the data, which is safe by definition. _Measured_ cost: +1.0 % on 4 x 16, +0.6 % on 1 x 16, nothing measurable on 8 x 1, 2 x 2 and 11 x 10.

The messages of the mailbox keep "flushed". Their source words are written again only two rounds later, and the protocol itself guarantees that every peer has read the message by then (a core sends round r + 1 only after it has read round r of every peer). The barrier there costs 2.5 to 4.5 % and adds nothing.

== How deep a network can be <depth>

The depth was capped at 256 layers, a number that had been run, not a limit that had been measured. Two limits of tt-metal decide, and both are about the *run-time arguments*, because the sizes of every layer are arguments of the kernels:

#tbl((auto, 1fr, auto),
  [*Limit*], [*What uses it*], [*Reached at*],
  [4094 arguments per kernel], [The compute kernel: 1 + 7 words per layer (Kt, Nt, ReLU, and four words for the tables of the activation).], [584 layers (4089 words on one core, 4091 on a grid)],
  [70,688 bytes of kernel-config buffer per core], [The arguments of the three kernels, 44 bytes per layer on one core and 52 on a grid, and the kernel text.], [about 620 layers],
)

_Measured_ at 584 layers with tt-metal's own telemetry (`TT_METAL_LOG_JIT_TELEMETRY=1`):

#tbl((1fr, auto, auto, auto),
  [*Network, grid*], [*Arguments*], [*Kernel text*], [*Left of 70,688 B*],
  [ReLU, one core], [25,744 B], [42,592 B], [2,032 B],
  [All activations mixed, one core], [25,744 B], [42,848 B], [1,776 B],
  [All activations mixed, 2 x 2], [30,448 B], [37,856 B], [2,048 B],
  [ReLU, 4 x 16], [30,576 B], [38,240 B], [1,536 B],
  [for comparison: mixed, one core, 256 layers], [11,312 B], [42,832 B], [16,224 B],
)

- *The activation does not matter.* The kernel text differs by less than 300 bytes between a network without activations and one with every table activation and a softmax: the code for all of them is always in the kernel, and which one a layer uses is a run-time argument. A "lighter" activation does not buy depth.
- *The grid does not matter much either.* A grid has a smaller compute kernel and more arguments per layer; the two nearly cancel.
- *So the limit is 584 layers for every network*, set by the arguments of the compute kernel, with the buffer about 35 layers behind it. `max_layers` is now 584. Checked bit for bit against the CPU at 584 layers: every activation on one core and on 2 x 2, ReLU and a last softmax on 4 x 16, the mixed network on 4 x 8, gelu on all 110 cores. 585 layers are refused with a plain message.

#note[The proof side has the same limit since then: `MAX_LAYERS` of the Rust crate was 64 and is 584. A 584-layer network (layers of 32 x 64, batch 32) is run on the device, proven and verified in the device test, in 10 to 11 s; its proof has 83 MB with ReLU and 107 MB with every activation, because every layer adds its own components to the proof.]

*Packed arguments and 1024 layers (2026-12-05).* The softmax work of that week made the kernels larger, and at 584 layers the free part of the buffer fell to 1.4 KB. The seven words of a layer in the compute kernel are now two: the tile columns of the input and of the output (12 bits each), three flags and the number of tables (5 bits) in one word, and the first table of the layer in the other. The writer had already gone from three words per layer to one. The arguments of a layer are now 24 bytes on all three kernels together (8 compute, 12 reader, 4 writer) instead of 44 to 52, which left 13.0 KB free at 584 layers in the tightest case.

The real maximum was then found by running networks of growing depth until tt-metal refused the program, each compared bit for bit with the CPU:

#tbl((1fr, auto, auto),
  [*Network, grid*], [*Deepest that runs*], [*First that is refused*],
  [fp32 input, 352 x 320, every activation, 11 x 10 (the tightest found)], [1126 layers], [1127],
  [bf16, 64 x 64, every activation, one core], [1190 layers], [1191],
)

The limit is the kernel-config buffer in both; the numbers of arguments are far from theirs (the reader has 3076 of 4094 at 1024 layers). *`max_layers` is now 1024*, and so is the limit of the prover: about 2.4 KB of the buffer are then free in the tightest case, room for the kernels to grow. The earlier limit had been set at the edge, and the next addition to a kernel then needed this packing first. Checked at 1024 layers, bit for bit: fp32 on all 110 cores and on 5 x 16, every activation; bf16 on one core, 2 x 2, 4 x 2 with a wide last softmax, 4 x 16 and 8 x 8. Time: 128 x 512 on 4 x 16, 1024 layers, 10.4 ms with ReLU and 22.0 ms with every activation; 512 x 512 on 8 x 8, 19.1 ms. A 1024-layer network of 32 x 64 layers is run on the device, proven and verified in the device test in 18 to 20 s; the proof has 146 MB with ReLU and 188 MB with every activation.

#note[On a grid every core keeps 128 bytes of L1 per layer for the scalers the first core writes out: 140 KB at 1024 layers, which a shape that only just fits L1 does not have. And the float value of the output of a very deep network can leave the range of a 32-bit float (the test network above does: its dequantized output is inf); the integers, which are what is proven, are not affected.]

*Sixteen bytes per layer (2026-12-08).* The softmax code went into all three compute kernels (@trisc), about 8 KB of text, and a network with a softmax then held 846 layers. The arguments of a layer are now 16 bytes instead of 24:

#tbl((auto, auto, auto, 1fr),
  [*Kernel*], [*Before*], [*Now*], [*How*],
  [compute], [2 words], [1 word], [the tile columns of the input and of the output (12 bits each) and the activation (3 bits). What the kernel needs to know about an activation follows from it, and the place of the layer's tables in the bank is *replayed* by the kernel, layer after layer, instead of being an argument (`LutCursor` in `network_layout.hpp`)],
  [reader on a grid], [3 words], [2 words], [the two tile counts share a word],
  [writer on one core], [2 words], [1 word], [the first column tile of a layer's accumulator is a running sum, as on a grid],
)

The host runs the same replay when it builds the arguments and refuses to start the program if it disagrees with its own layout of the bank, so the two cannot drift apart silently. A network without a softmax has no softmax code in its kernels any more. _Measured_ at 1024 layers, each compared bit for bit with the CPU (bf16; a Blackhole p150b):

#tbl((1fr, auto),
  [*Network, grid*], [*Left in the buffer at 1024 layers*],
  [128 x 512, every activation, 4 x 16 (the tightest found)], [2560 B],
  [128 x 64, every activation, 4 x 2], [2720 B],
  [32 x 32, every activation, one core], [3600 B],
  [128 x 512, gelu (no softmax), 4 x 16], [18.7 KB],
)

`max_layers` stays 1024, which is also the limit of the prover; the Rust device test runs, proves and verifies 1024 layers with every activation and a softmax at the end.

The table below is what was written before the first packing: its first row is done.

To go deeper the arguments have to shrink, since the kernel text is fixed:

#tbl((auto, 1fr, auto),
  [*Change*], [*What it means*], [*Depth*],
  [Pack the words of a layer], [The 7 words of the compute kernel fit in 2 (Kt and Nt are 12 bits each, the rest are flags and small indices); reader and writer 3 to 2 each. About 24 bytes per layer instead of 44 to 52.], [about 1,100 on one core, 1,300 on a grid (the buffer)],
  [Layer table as data], [The sizes of the layers in a small tensor that the reader brings into L1, like the lookup tables, instead of arguments.], [no limit from tt-metal; next are the 4,095 rounds of the mailbox tag and 128 bytes of L1 per layer for the stored scalers],
  [A smaller kernel], [Every 5 KB of text removed is about 100 layers.], [a little],
)

== The softmax: from three times slower than the CPU to twice as fast <softmaxsplit>

The softmax was the one place where the grid lost to the CPU. Two changes, both on 2026-12-04, both bit-identical to the definition the circuit proves (every variant was first measured in a benchmark of its own, against `softmax_row`):

+ *Cheaper per element* (`benchmarks/softmax_riscv`). The softmax was one division per element in a byte loop. Now the bytes are read as words, the division is a multiplication with the reciprocal of the row's sum and an exact correction, and from 128 features on a row is two passes with a table of results per row (one division per distinct value).
+ *Divided by the grid columns* (`benchmarks/softmax_split`). Every core computes the softmax of its slice; the cores of a grid row agree on the largest value and on the sum of every row in two rounds, which cost 1 to 3 us together.

_Measured_ (bf16, median of 10 runs, grid 4 x 16 unless said):

#tbl((1fr, auto, auto, auto, auto),
  [*Network*], [*Before*], [*Cheaper per element*], [*and split*], [*Best CPU*],
  [128 x 512, 16 layers, last softmax], [1218 us], [536 us], [265 us], [564 us],
  [128 x 512, 200 layers, last softmax], [3207 us], [2388 us], [2082 us], [8429 us],
  [128 x 512, 200 layers, a softmax every 8], [28.7 ms], [11.6 ms], [4.4 ms], [8.9 ms],
  [512 x 512, 200 layers, a softmax every 8, 8 x 8], [58.8 ms], [23.7 ms], [11.5 ms], [16.0 ms],
  [128 x 1024, 32 layers, a softmax every 8], [11.0 ms], [3.6 ms], [1.5 ms], [],
  [128 x 128, 200 layers, a softmax every 8, 4 x 4], [8.4 ms], [6.6 ms], [3.0 ms], [],
  [128 x 64, 200 layers, a softmax every 8, 4 x 2], [5.0 ms], [3.8 ms], [2.8 ms], [],
)

One softmax layer of 128 x 512 on 4 x 16 cores went from about 920 us to about 80 us. Networks without a softmax are unchanged (128 x 512, 32 layers, ReLU: 356 us).

The split added code to the compute kernel and to the writer, and at 584 layers the program no longer fit the kernel-config buffer on a wide grid (528 bytes over, @depth). The writer now takes one argument word per layer instead of three (the first column tile of a layer's accumulator is the sum of the widths before it; the softmax flag is a bit of the width), which leaves 4.1 to 4.9 KB at 584 layers on a grid, more than before.

*Wide slices (2026-12-05).* The softmax of a slice was three passes over its bytes for every width, and complete rows of a wide layer had been done with a table of results per row, so with two grid columns and a layer of 768 features or more the split was 16 to 31 % slower than what it replaced, and the operation chose one column for such layers. A slice of 256 features and more now uses the table too: the byte values of a row are counted once, in the first step, and the 256 counts of every row are kept in L1 between the two rounds (512 bytes per row of the core; without them, if they do not fit, three passes). Measured first in `benchmarks/softmax_split` ("option 3"), then in the operation, on networks where a narrow layer limits the grid to two or three columns and the last layer is a wide softmax:

#tbl((1fr, auto, auto, auto),
  [*Network (batch; layer widths)*], [*Chosen before*], [*Chosen now*], [*Change*],
  [128; 512, 64, 1024], [4 x 1: 587 us], [4 x 2: 462 us], [- 21 %],
  [256; 512, 64, 1024], [8 x 1: 551 us], [8 x 2: 416 us], [- 25 %],
  [512; 512, 64, 1024], [8 x 1: 1085 us], [8 x 2: 821 us], [- 24 %],
  [128; 512, 128, 64, 1024], [4 x 1: 567 us], [4 x 2: 427 us], [- 25 %],
  [128; 256, 96, 768], [4 x 3: 372 us], [4 x 3: 343 us], [- 8 %],
  [128; 20 layers of 64, 1024, 512, the last 1024], [4 x 2: 1240 us], [4 x 2: 1003 us], [- 19 %],
)

The same grid before and after, 128; 512, 64, 1024 on 4 x 2: 697 us and 459 us. Networks with narrow slices are unchanged (128 x 512, a softmax every 8 layers, 4 x 16: 4.5 ms).

#note[The split softmax was reviewed in audit round 8 (`tt-zkml/docs/audit.md`, section 15): three independent reviewers, about 1,820 runs compared bit for bit with the CPU, 0 differences and no hang. What the round changed: a slot is sent in two parts (the values, and the tag only when every core has acknowledged them), a test with networks whose slots overlap what an earlier program left (it fails without the nonce and the clearing of the pages), a test of shapes nothing reached before, and a row sum of 0 can no longer hang a core. What it left: some guards have no test that fails without them; and it found the split 16 to 31 % slower than before with two grid columns and layers of 768 features or more, which the wide slices above have since removed (that change to the arithmetic of a core came after the round).]

== The softmax and the table activations on three processors <trisc>

Until 2026-12-08 the softmax and the table activations ran on the pack RISC-V alone, while the unpack and the math RISC-V of the core waited: they have issued everything the layer needs from them, and the next thing they are asked for waits behind the pack RISC-V. All three see the same L1, and the rows of a softmax (and the bytes of a table activation) are independent, so the work is divided in three (`softmax.pdf` has the details and the benchmark):

#tbl((auto, 1fr),
  [*Who*], [*What*],
  [pack RISC-V], [leads. It waits for the packer (one core) or for the tag "landed" (a grid), sends the other two an address through the *hardware mailboxes* of the core, does its third, and waits for a word from each before it pushes],
  [unpack and math RISC-V], [block in a mailbox read until the address arrives (a read of an empty mailbox blocks, so the word is also the wait), drop their L1 cache, do their third in place, make sure their bytes are in L1 and send a word back],
)

- *One core:* per band of a softmax layer rows 0 to 10, 11 to 21 and 22 to 31; per block of a table activation a third of its bytes each.
- *A grid:* each of the three steps of a slice (the largest value, the sum, the results) is divided the same way. The three write what a step produces for their rows into scratch words of `c_smx`; the pack RISC-V fills the page for the writer from them. The writer and the slots are unchanged.

#note[These hardware mailboxes are queues of 32-bit words between the processors of *one* core. The mailbox of `mailbox.pdf` is a piece of L1 that *other cores* write over the NoC. Only the name is shared.]

_Measured_ in a benchmark of the sweep alone (`benchmarks/softmax_trisc`): 2.7 to 3.0 times for the softmax at every width from 32 to 1024 features. Whole networks, the same card before and after ("mix": every activation in turn, a softmax every 8 layers; the second step is the table activations):

#tbl((1fr, auto, auto, auto, auto),
  [*Network*], [*Grid*], [*Before*], [*Softmax over three*], [*And the tables*],
  [128 x 64, 16 layers, last layer softmax], [one core], [443 us], [233 us], [-],
  [128 x (512, 64, 1024), last layer softmax], [4 x 2], [421 us], [230 us], [-],
  [128 x 512, 16 layers, last layer softmax], [4 x 16], [271 us], [254 us], [-],
  [128 x 512, 200 layers, mix], [one core], [108.6 ms], [85.9 ms], [52.9 ms],
  [128 x 512, 200 layers, mix], [4 x 16], [4415 us], [3645 us], [3287 us],
  [512 x 512, 200 layers, mix], [8 x 8], [11.5 ms], [8.5 ms], [6.6 ms],
  [128 x 512, 200 layers, gelu], [4 x 16], [3296 us], [-], [2626 us],
  [512 x 512, 200 layers, gelu], [8 x 8], [8467 us], [-], [5174 us],
  [128 x 128, 200 layers, gelu], [one core], [22.6 ms], [-], [9.3 ms],
  [128 x 512, 200 layers, ReLU], [4 x 16], [1990 us], [-], [2023 us],
)

ReLU is the packer's and does not change. The price was kernel text, which is what limits the depth of a network: @depth has how it was paid. This change was *not* reviewed by an independent reviewer; it passes every test (C++ core, C ABI, Python, the Rust crate with its device proofs) and is bit for bit equal to the CPU network on every network tried.

== What the fixes cost

_Measured_, the flush in the poll and the read-backs together, 30 runs each: +3.5 % on 4 x 16 cores (128 x 512, 32 layers: 366.7 us against 354.4 us), +0.3 % to +1.0 % on 1 x 16, 8 x 1 and 2 x 2. The cost is in the writer's wait loops, so it grows with the number of peers. The nonce and `rebase_front` cost nothing that can be measured.

== Not fixed

+ *Grids that do not fit as a rectangle* are refused: a grid needs R x ceil(C / 10) of the 11 chip columns, so 16 x 4 or 6 x 16 cannot be placed although the card has 110 cores and the mailbox allows 16 rows. Measured with another placement, these grids were faster in one network of seven, by 7 %, so this was left as it is (@distribution).
+ *A peer that never answers* still hangs the whole operation: the poll has no timeout. The same holds inside a core since the three processors share the softmax: a mailbox read has no timeout.
+ *The nonce is not a protection against an adversary*, only against leftovers. The proof does not depend on the grid, so this is a question of correct results from a trusted device, not of soundness.

= What is still open

+ *The exchange.* It is the largest loss at 16 cores per row. Multicast and using both NoCs did not solve it. Not tried yet: a 2-D block of cores per row so the traffic spreads over more links, and staggering the senders.
+ *K above 1024.* The grid program uses only the float requantizer, so a network with a wider layer runs on one core.
+ *More than 1024 layers.* The kernel-config buffer holds 1126 layers in the tightest case measured (@depth); the limit is 1024 to leave room. (That was at 24 bytes per layer; at 16, with the softmax code in three kernels, about 160 layers fit above 1024 in the tightest case.) Beyond that the arguments of the reader and of the compute kernel would have to become data that the reader brings in, or the kernels smaller.
+ *The estimate.* It is a fit to a few shapes on one card. A grid with one tile per core is where it is weakest.
+ *The host cost of a call on many cores.* The wall time is 30 to 100 us above the time on the chip in these runs; it was not studied further.
