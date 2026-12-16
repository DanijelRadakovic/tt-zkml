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
#let cell(w, fill, label, h: 18pt) = box(width: w, height: h, fill: fill, stroke: 0.4pt, align(center + horizon, text(size: 7pt, label)))
#let arrow = text(size: 9pt)[#sym.arrow.r]

#let c_a = rgb("#cfe2f3")
#let c_b = rgb("#d9ead3")
#let c_c = rgb("#fce5cd")
#let c_d = rgb("#e6e0f0")
#let c_bad = rgb("#f4cccc")
#let c_idle = luma(240)

#align(center)[
  #text(size: 17pt, weight: "bold")[The softmax of `execute_network`]
  #v(2pt)
  #text(size: 10pt)[What it computes, why it cannot overflow, where it runs on the device, and how it was made fast]
]

#v(6pt)

This document is about one activation, the softmax, from its definition to the last optimization. It answers the questions that were open in the notes, each in its own place, and collects everything in one text: the earlier explanations are spread over `multicore.pdf`, `zk-circuits.pdf`, the audit document and three benchmark READMEs. Numbers marked _measured_ are from the Blackhole machines of December 2026; nothing was measured again for this document.

#outline(depth: 2, indent: 1em)

#pagebreak()

= The questions, and the short answers <answers>

The questions from the notes, with the short answer to each and the section that explains it. The rest of the document does not depend on this page.

#tbl((4.3cm, 1fr, 2.5cm),
  [*Question from the notes*], [*Short answer*], [*Where*],
  [Replace the division by a per-row reciprocal: is that for the proof or for the device?],
  [*Only for the device.* The circuit never divides: it checks a quotient and a remainder with one multiplication, and it does not care how the device found the quotient. On the device the reciprocal alone was worth 79 #sym.arrow.r 54 ns per element; the larger gains came from other changes.],
  [@recip, @proof],
  [Is the softmax arithmetically safe, or can it hit infinity?],
  [*The textbook formula is not safe; ours is.* The basic formula overflows in floats (@intro). Ours cannot: there is no float in it. Everything is taken relative to the largest value of the row, so every exponential is between 0 and 4096, the sum is between 4096 and 2#super[22], and the divisor is never 0. The bounds are listed, and the one place where an "inf" was seen (the float value of the output of a very deep network) is not in the softmax.],
  [@safe],
  [What does "a byte loop on the pack RISC-V, three passes over every row" mean?],
  [The softmax is not done by the vector unit but by ordinary software on one of the small processors of the core, which walks over the bytes of a row three times: once for the largest value, once for the sum, once for the results. That was the whole original implementation. Since then the passes got cheaper, and the rows are divided among *three* of those processors (@trisc).],
  [@where, @trisc],
  [Will "L1 shared tiles" improve the softmax?],
  [*Yes, and it is built.* On a grid of cores each core now computes the softmax of its own slice of a row, and the cores of a grid row exchange two small vectors through a piece of L1 that the other cores write into. That is the shared tile. It divides the softmax by the number of grid columns.],
  [@split],
  [What exactly was optimized?],
  [Five steps: cheaper arithmetic per element, a table of results per row, the split over the grid columns, the table again for wide slices, and the rows divided among the three compute processors of a core (@trisc, 1.3 to 2 times more on a network where the softmax matters). The first four together: one softmax layer of 128 x 512 on 64 cores went from about 920 us to about 80 us, and the network that was 3.3 times slower than the CPU is 2 times faster.],
  [@perelement to @results],
  [Could the largest value of a row come from the vector unit, so that two passes are enough?],
  [*It can, and it is not worth it.* Measured: 4 to 16 % below 128 features and nothing above, for an extra sweep of the vector unit and an extra buffer. Dividing the rows among three processors gives 2.7 to 3 times at every width, so that is what was built.],
  [@trisc],
)

#pagebreak()

= The softmax function <intro>

This section is about the softmax as it is in every textbook, on real numbers. The softmax of `execute_network` is a changed version of it; the next section shows what was changed and why.

== The formula

The softmax takes a list of N real numbers $x_1, ..., x_N$ (often called _logits_) and returns a list of N numbers $p_1, ..., p_N$:

$ p_j = e^(x_j) / (e^(x_1) + e^(x_2) + dots.c + e^(x_N)) = e^(x_j) / (sum_(k=1)^N e^(x_k)) $

It does two things, one after the other:

#align(center)[
  #grid(columns: 7, column-gutter: 5pt, align: center + horizon,
    cell(2.6cm, c_idle, h: 30pt)[inputs $x_j$\ any real numbers],
    arrow,
    cell(3.2cm, c_a, h: 30pt)[*exp*: $e^(x_j)$\ every value positive],
    arrow,
    cell(3.2cm, c_c, h: 30pt)[*sum* of all of them\ $e^(x_1) + dots.c + e^(x_N)$],
    arrow,
    cell(3.6cm, c_b, h: 30pt)[*divide* each by the sum\ they add up to 1],
  )
]

+ The exponential makes every value positive, whatever its sign, and keeps the order: a larger input gives a larger value. It also stretches differences: one more in the input is 2.718 times more in the output.
+ The division by the sum makes the values add up to 1.

So the result can be read as probabilities: every $p_j$ is between 0 and 1, they sum to 1, and the largest input gets the largest probability. This is why the softmax is the usual last layer of a classifier: the network produces one number per class, and the softmax turns them into "how likely is each class".

== Examples

#figure(
  image("img/softmax_examples.png", width: 100%),
  caption: [The three examples: the inputs above, their softmax below.],
)

#grid(columns: (1fr, 1fr, 1fr), column-gutter: 8pt, align: top,
  [
    *Example 1: x = [2, 1, 0.1]*
    #tbl((auto, auto, auto, auto),
      [*j*], [*$x_j$*], [*$e^(x_j)$*], [*$p_j$*],
      [1], [2], [7.389], [*0.659*],
      [2], [1], [2.718], [*0.242*],
      [3], [0.1], [1.105], [*0.099*],
      [], [sum], [11.212], [1.000],
    )
  ],
  [
    *Example 2: x = [1, 1, 1, 1]*
    #tbl((auto, auto, auto, auto),
      [*j*], [*$x_j$*], [*$e^(x_j)$*], [*$p_j$*],
      [1], [1], [2.718], [*0.250*],
      [2], [1], [2.718], [*0.250*],
      [3], [1], [2.718], [*0.250*],
      [4], [1], [2.718], [*0.250*],
      [], [sum], [10.873], [1.000],
    )
  ],
  [
    *Example 3: x = [5, 0, 0]*
    #tbl((auto, auto, auto, auto),
      [*j*], [*$x_j$*], [*$e^(x_j)$*], [*$p_j$*],
      [1], [5], [148.413], [*0.987*],
      [2], [0], [1.000], [*0.007*],
      [3], [0], [1.000], [*0.007*],
      [], [sum], [150.413], [1.000],
    )
  ],
)

In every table $p_j$ is $e^(x_j)$ divided by the sum of the column. Example 2: equal inputs give the uniform distribution, whatever their value. Example 3: a difference of 5 in the input is already almost everything in the output; this is the "soft maximum" of the name.

== Only the differences matter

The softmax does not look at how large the inputs are. It looks at *how far apart* they are. Three lists that have the same differences (the second value is 1 below the first, the third 1.9 below) and very different sizes:

#tbl((auto, auto, auto, auto),
  [*inputs*], [*their exponentials*], [*sum*], [*softmax*],
  [[2, 1, 0.1]], [7.39, 2.72, 1.11], [11.21], [*[0.659, 0.242, 0.099]*],
  [[12, 11, 10.1]], [162,755, 59,874, 24,343], [246,972], [*[0.659, 0.242, 0.099]*],
  [[-8, -9, -9.9]], [0.000335, 0.000123, 0.0000502], [0.000509], [*[0.659, 0.242, 0.099]*],
)

The exponentials are completely different, millions in one row and ten-thousandths in another, and the result is the same to the last digit. The reason: moving every input up by the same amount c multiplies *every* exponential by the same factor $e^c$ (going from the first row to the second, c = 10 and the factor is $e^(10)$ = 22,026). The sum is multiplied by that factor too. In the division the factor is above and below the line, and it cancels:

$ e^(x_j + c) / (sum_k e^(x_k + c)) = (e^c dot e^(x_j)) / (e^c dot sum_k e^(x_k)) = e^(x_j) / (sum_k e^(x_k)) $

With only two values this can be seen as one curve. The probability of the first value is

$ p_1 = e^(x_1) / (e^(x_1) + e^(x_2)) = 1 / (1 + e^(-(x_1 - x_2))) $

(divide above and below by $e^(x_1)$): the two inputs appear only as their difference $x_1 - x_2$. The pairs (1, 0), (5, 4) and (100, 99) all have the difference 1 and all give $p_1$ = 0.731.

#figure(
  image("img/softmax_function.png", width: 100%),
  caption: [Left: the exponential stretches differences (the three inputs of example 1). Right: the softmax of two values as a function of their difference. Every pair with the same difference is the same point of the curve: the three marked pairs are one point.],
)

This property is the key to the rest of the section: it is why the basic formula can be repaired when it breaks.

== The basic formula is not arithmetically safe

A computer does not have real numbers. It has floats with a largest value, and the exponential reaches it very quickly:

#figure(
  image("img/softmax_overflow.png", width: 100%),
  caption: [The size of exp(x). A 32-bit float ends at 3.4 #sym.dot 10#super[38], which exp(x) passes at x = 88.7; a 64-bit float at x = 709.8.],
)

Take x = [102, 101, 100.1]. It has the differences of example 1, so it should give [0.659, 0.242, 0.099]. Computed as the formula is written, in 32-bit floats:

#tbl((auto, auto, auto, auto, auto),
  [*j*], [*$x_j$*], [*$e^(x_j)$, the true value*], [*$e^(x_j)$ in a 32-bit float*], [*$p_j$*],
  [1], [102], [1.99 #sym.dot 10#super[44]], [*infinity*], [*NaN*],
  [2], [101], [7.31 #sym.dot 10#super[43]], [*infinity*], [*NaN*],
  [3], [100.1], [2.97 #sym.dot 10#super[43]], [*infinity*], [*NaN*],
  [], [sum], [3.01 #sym.dot 10#super[44]], [*infinity*], [infinity / infinity],
)

Every exponential is above the largest 32-bit float (3.4 #sym.dot 10#super[38]) and becomes infinity; the sum is infinity; and infinity divided by infinity is NaN, "not a number".

#warn[*The basic formula overflows.* An input of 89 or more is enough in 32-bit floats: its exponential is infinity, the sum is infinity, and the result is "not a number", although the true result is an ordinary probability. Nothing announces it: the computation simply returns NaN. In the other direction very negative inputs underflow to 0, and if all of them do, the sum is 0 and the division is 0 / 0.]

The cure is the property of the previous paragraph: *subtract the largest input from all of them first*. The result is the same, and now the largest input is 0, every other one is negative, and every exponential is between 0 and 1:

$ p_j = e^(x_j - m) / (sum_(k=1)^N e^(x_k - m)), quad quad m = max {x_1, x_2, ..., x_N} $

#figure(
  image("img/softmax_safe_theaiedge.jpg", width: 50%),
  caption: [Save Softmax.],
)

The same list, with m = 102 subtracted first:

#tbl((auto, auto, auto, auto, auto),
  [*j*], [*$x_j$*], [*$x_j - m$*], [*$e^(x_j - m)$*], [*$p_j$*],
  [1], [102], [0], [1.000], [*0.659*],
  [2], [101], [-1], [0.368], [*0.242*],
  [3], [100.1], [-1.9], [0.150], [*0.099*],
  [], [], [sum], [1.518], [1.000],
)

#pagebreak()

= The softmax of `execute_network`: integers instead of real numbers <definition>

In `execute_network` there are no real numbers and no floats inside a network. The values that flow from layer to layer are *8-bit integers*, and everything that is computed from them is computed in *32-bit integers* (int32). The softmax therefore cannot be the formula of the previous section; it is that formula rewritten step by step until only integers are left. This rewritten definition, not the real formula, is what the device computes and what the proof proves.

== What the inputs are

A layer produces integers $r_j$ between -127 and 127. An integer r *stands for* the real number

$ x = r dot 2^(-e) $

where e is the _exponent_ of the layer: a known integer that follows from the scalers of the quantization (see `zk-circuits.pdf`). With e = 6, the integer 31 stands for 31 / 64 = 0.484. The softmax of the operation has to compute, as well as integers can, the softmax of the real numbers that its integers stand for.

== From the real formula to the integer one, step by step

#table(columns: (auto, 1fr, 6.6cm), inset: 6pt, stroke: 0.4pt + luma(170), align: (left, left, left + horizon),
  [*Step*], [*What changes*], [*The formula after the step*],
  [0], [The textbook formula.], [$display(p_j = e^(x_j) / (sum_k e^(x_k)))$],
  [1], [*Subtract the largest value* (the safe softmax). Nothing can overflow any more, and the result is the same.], [$display(p_j = e^(-(x_max - x_j)) / (sum_k e^(-(x_max - x_k))))$],
  [2], [*The inputs are integers.* Put $x = r dot 2^(-e)$. With m the largest integer of the row, the distance $x_max - x_j$ is $(m - r_j) dot 2^(-e)$. Call the integer distance $d_j = m - r_j$: it is between 0 and 254.], [$display(p_j = e^(-d_j dot 2^(-e)) / (sum_k e^(-d_k dot 2^(-e))))$],
  [3], [*The exponential becomes a table of integers.* Only 255 values of d can occur, so $e^(-d dot 2^(-e))$ is computed once for each of them, multiplied by 4096 and rounded to an integer. Call the table $X_e$.], [$E_j = X_e [d_j]$, with $X_e [d] = "round"(4096 dot e^(-d dot 2^(-e)))$],
  [4], [*The sum is an integer sum.*], [$S = E_1 + E_2 + dots.c + E_N$],
  [5], [*The result is an integer too.* The probability $E_j slash S$ is stored in units of 1/128: the result is $128 dot E_j slash S$ rounded to the nearest integer. Rounding is done inside the integer division: add half the divisor before dividing.], [$display(o_j = floor((256 dot E_j + S) / (2 dot S)))$],
  [6], [*Clamp to 127*, the largest int8. Only a result of exactly 128 is affected (a row where one value has everything).], [$display(o_j = min(127, floor((256 dot E_j + S) / (2 dot S))))$],
)

Why the last formula rounds: $128 dot E slash S$ rounded to the nearest integer is $floor(128 dot E slash S + 1 slash 2)$, and putting both terms over the denominator 2S gives $floor((256 dot E + S) slash (2 S))$.

Collected, the definition is five lines, and every quantity in it is an integer:

```
m   = max_j r_j                               the largest value of the row
d_j = m - r_j                                 the distance to it: 0 .. 254
E_j = X_e[d_j]                                the table of exp: 0 .. 4096
S   = E_1 + ... + E_N                         the sum: at least 4096
o_j = min(127, floor((256 * E_j + S) / (2 * S)))
                                              the result: 0 .. 127, in units of 1/128
```

As a picture, for one row of the batch:

#align(center)[
  #grid(columns: 9, column-gutter: 4pt, align: center + horizon,
    cell(2.3cm, c_idle, h: 30pt)[int8 values $r_j$\ -127 .. 127],
    arrow,
    cell(2.5cm, c_a, h: 30pt)[*largest* m,\ distance $d_j = m - r_j$],
    arrow,
    cell(2.5cm, c_a, h: 30pt)[*table*\ $E_j = X_e [d_j]$],
    arrow,
    cell(2.3cm, c_c, h: 30pt)[*sum*\ $S = E_1 + dots.c + E_N$],
    arrow,
    cell(3.4cm, c_b, h: 30pt)[*divide, round, clamp*\ $o_j$ = 0 .. 127 (int8)],
  )
]

It is the picture of the previous section with three differences: the largest value is found first, the exponential is a table lookup, and the division is an integer division.

#note[An output o stands for the probability o / 128. So *the output of a softmax layer always has the exponent 7* (128 = 2#super[7]), whatever the exponent e of its input was.]

== The table of exp

#figure(
  image("img/softmax_tables.png", width: 100%),
  caption: [The table $X_e$ for five exponents. It starts at 4096 for d = 0 (the largest value of the row) and falls to 0. The exponent decides how fast: it plays the role of the scale of the inputs.],
)

There is one table per exponent e from -4 to 21: 26 tables of 255 entries, generated with exact arithmetic by `scripts/gen_activation_tables.py`.

#tbl((auto, auto, auto, 1fr),
  [*e*], [*first entries X#sub[e]\[0..4\]*], [*first d with X = 0*], [*what the softmax looks like*],
  [-4], [4096, 0, 0, 0, 0], [1], [a hard maximum: only the largest value gets anything],
  [0], [4096, 1507, 554, 204, 75], [10], [sharp],
  [4], [4096, 3848, 3615, 3396, 3190], [145], [],
  [6], [4096, 4032, 3970, 3908, 3848], [never (X\[254\] = 77)], [soft],
  [21], [4096, 4096, 4096, 4096, 4096], [never], [the uniform distribution],
)

Below -4 and above 21 the tables do not change any more, so e is clamped to that range.

== Examples in integers

In every example all numbers are integers that fit a 32-bit integer (the largest int32 is 2,147,483,647). The real softmax of the numbers the integers stand for is shown only for comparison.

#figure(
  image("img/softmax_int_examples.png", width: 100%),
  caption: [The first three examples: the int8 inputs above; below, the integer result next to the real softmax times 128.],
)

#grid(columns: (1.25fr, 1fr), column-gutter: 10pt, align: top,
  [
    *Example 1: r = [31, -78, 9] at e = 6* (m = 31, S = 7746, 2S = 15,492)
    #tbl((auto, auto, auto, auto, auto, auto),
      [*j*], [*$r_j$*], [*$d_j$*], [*$E_j$*], [*$256 E_j + S$*], [*$o_j$*],
      [1], [31], [0], [4096], [1,056,322], [*68*],
      [2], [-78], [109], [746], [198,722], [*12*],
      [3], [9], [22], [2904], [751,170], [*48*],
      [], [], [], [S = 7746], [], [sum 128],
    )
  ],
  [
    *Example 2: r = [5, 5, 5, 5] at e = 6* (m = 5, 2S = 32,768)
    #tbl((auto, auto, auto, auto, auto, auto),
      [*j*], [*$r_j$*], [*$d_j$*], [*$E_j$*], [*$256 E_j + S$*], [*$o_j$*],
      [1 .. 4], [5], [0], [4096], [1,064,960], [*32*],
      [], [], [], [S = 16,384], [], [sum 128],
    )
  ],
)

In example 1 the integers stand for 31/64, -78/64, 9/64 = [0.48, -1.22, 0.14]. The divisions are 1,056,322 / 15,492 = 68 remainder 2866, 198,722 / 15,492 = 12 remainder 12,818 and 751,170 / 15,492 = 48 remainder 7554. Compared with the real softmax:

#tbl((auto, auto, auto, auto),
  [*j*], [*integer result $o_j$*], [*as a probability, $o_j slash 128$*], [*real softmax of [0.48, -1.22, 0.14]*],
  [1], [68], [0.531], [0.529],
  [2], [12], [0.094], [0.096],
  [3], [48], [0.375], [0.375],
)

In example 2 every value is the largest, every distance is 0, and every result is 32 = 0.25 #sym.dot 128: the uniform distribution, as in example 2 of the previous section.

*Example 3: one value has everything, r = [127, -127, -127, -127] at e = 0* (m = 127; the table at e = 0 is 0 from d = 10 on; S = 4096, 2S = 8192)

#tbl((auto, auto, auto, auto, auto, auto, auto),
  [*j*], [*$r_j$*], [*$d_j$*], [*$E_j$*], [*$256 E_j + S$*], [*divided by 8192*], [*$o_j$*],
  [1], [127], [0], [4096], [1,052,672], [128, remainder 4096], [*127* (clamped from 128)],
  [2, 3, 4], [-127], [254], [0], [4096], [0, remainder 4096], [*0*],
)

In real numbers this row is [127, -127, -127, -127], and the textbook formula needs e#super[127] = 1.4 #sym.dot 10#super[55]: infinity for a 32-bit float. In the integer formula the largest number that appears is 1,052,672.

*Example 4: the same integers at another exponent.* r = [31, -78, 9] as in example 1, so d = [0, 109, 22] every time; only the table changes:

#tbl((auto, auto, auto, auto, auto, auto),
  [*e*], [*the integers stand for*], [*$E = X_e [d]$*], [*S*], [*o*], [*real softmax #sym.dot 128*],
  [4], [1.94, -4.88, 0.56], [4096, 5, 1036], [5137], [*[102, 0, 26]*], [102.1, 0.1, 25.8],
  [6], [0.48, -1.22, 0.14], [4096, 746, 2904], [7746], [*[68, 12, 48]*], [67.7, 12.3, 48.0],
  [8], [0.12, -0.30, 0.04], [4096, 2676, 3759], [10,531], [*[50, 33, 46]*], [49.8, 32.5, 45.7],
)

The same bytes give different results, because they stand for different real numbers: a smaller exponent means larger real values and a sharper distribution. This is why the device has to know the exponent of the layer and pick the table for it.

*Example 5: the largest numbers that can occur.* A row of 1024 equal values, the widest softmax that is allowed:

#tbl((auto, auto, auto),
  [*quantity*], [*value*], [*of the int32 range (2,147,483,647)*],
  [every $E_j$], [4096], [],
  [S = 1024 #sym.dot 4096], [4,194,304 = 2#super[22]], [0.2 %],
  [$256 E_j + S$], [5,242,880], [0.24 %],
  [2S], [8,388,608 = 2#super[23]], [0.4 %],
  [$o_j$], [0], [],
)

*32-bit integers are enough for every softmax*, with room to spare. The result is 0 for every element: a probability of 1/1024 is below half of 1/128 and rounds to 0.

== Three properties worth knowing

- *The output has 7 bits.* A probability below 1/256 becomes 0. A row of n equal values gives o = 1 for n up to 256 and *o = 0 for 257 and more* (example 5): the output of a softmax over many classes with a flat distribution is all zeros. This is why the output check of a benchmark says little for a softmax of 512 or 1024 features, and why the benchmarks also compare the accumulators of the layers behind it.
- *A lone maximum gives 127, not 128* (example 3).
- *At most 1024 features.* The reason is in the proof (@safe).

#note[The result differs from the real softmax by rounding only, and it is the same integer on every implementation: the C++ reference `softmax_row` in `common/activation.hpp`, the device, the CPU of the benchmarks and the circuit of the proof.]

== Where this formula comes from

It is not taken from one paper. It was put together for this project when the softmax was added to `execute_network`, from standard ingredients, with two requirements that a general-purpose integer softmax does not have: *the device must be able to compute it exactly* (the same integers on every implementation), and *the proof must be able to check it cheaply*.

#tbl((auto, 1fr, 1fr),
  [*Ingredient*], [*Where it is standard*], [*What this project chose*],
  [Subtract the largest value first], [The safe softmax of every numerical library (the previous section).], [Kept as it is: the distance $d = m - r$.],
  [Integers that stand for real numbers through a scale], [Integer-only inference: Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference" (2018), the scheme behind TensorFlow Lite.], [The scale is always a power of two, $2^(-e)$, as everywhere in this project. That is what makes one table per integer e enough.],
  [The exponential only of non-positive arguments, in fixed point or from a table], [The int8 softmax of TensorFlow Lite and of CMSIS-NN (`arm_softmax_s8`) work this way: they compute exp of the differences to the maximum in fixed point.], [A plain table of 255 integers per exponent, scaled by 4096. A table lookup is something the proof can check with one lookup argument.],
  [An integer division with rounding], [Ordinary fixed-point arithmetic.], [Round half up, written as one floor division, so that the proof checks it with a quotient and a remainder (@proof).],
)

The constants are choices of this project, not of a paper:

- *4096* as the scale of the table: with at most 1024 features the sum stays at or below 2#super[22], which keeps every product of the proof's check below its 31-bit field (@safe).
- *1/128* as the unit of the output: the result is an int8 from 0 to 127, and the exponent 7 is the same fixed exponent the sigmoid and the tanh of this project have.
- *The clamp at 127*, because 128 does not fit an int8.

#note[The libraries named above are named as the same family of method, from general knowledge of them. This formula was not derived from their code and is *not* bit-compatible with them: they use other scales, other rounding and an output of 1/256. If a citation is needed for a publication, the claims about them should be checked against their sources first.]

== What tt-metal's own softmax does, and why it is not used

tt-metal has a softmax operation (`ttnn.softmax`, in `ttnn/cpp/ttnn/operations/normalization/softmax`). *It has no integer version.* Its device operation accepts only float tensors (FLOAT32, BFLOAT16, BFLOAT8_B) and refuses everything else. Its compute kernel does the textbook formula in the vector unit, in floats:

#align(center)[
  #grid(columns: 9, column-gutter: 4pt, align: center + horizon,
    cell(2.6cm, c_idle, h: 30pt)[float tiles x],
    arrow,
    cell(2.9cm, c_d, h: 30pt)[optional: the largest\ of the row, subtract],
    arrow,
    cell(2.3cm, c_a, h: 30pt)[*exp* in the\ vector unit],
    arrow,
    cell(2.5cm, c_c, h: 30pt)[*sum* of the row,\ then *1 / sum*],
    arrow,
    cell(2.3cm, c_b, h: 30pt)[*multiply* by\ the reciprocal],
  )
]

So tt-metal also has the safe form, as an option (`numeric_stable`), and it also replaces the division by a reciprocal. But everything in it is a float: the exponential is the vector unit's float exponential (with a faster, less exact variant as an option), the reciprocal is a float reciprocal, and the result is rounded as floats are. That is right for inference and cannot be used here:

- the values of `execute_network` between layers are int8, not floats;
- two float implementations (the device and a CPU) do not give the same bits, and the proof is about exact integers that the verifier can recompute;
- proving a float exponential and a float reciprocal inside the circuit would cost far more than one table lookup and one multiplication.

This is why the softmax of this project is its own kernel code and not a call of tt-metal's, and why it runs as software on a RISC-V and not in the vector unit (@where).

= Can it overflow? <safe>

This is the question "is the softmax arithmetically safe, does it hit infinity". The short answer: the integer softmax of the previous section cannot, and this section lists why, quantity by quantity.

== The safe form is built in

The textbook formula overflows in floats (@intro): one input of 89 or more and the result is NaN. The integer definition starts from the safe form, in which the largest value is subtracted first, and then leaves floats altogether:

#align(center)[
  #cell(4.2cm, c_bad)[textbook: exp(127) = inf] #arrow #cell(3cm, c_bad)[sum = inf] #arrow #cell(3.6cm, c_bad)[inf / inf = NaN]
]
#v(2pt)
#align(center)[
  #cell(4.2cm, c_b)[ours: d = m - r = 0 .. 254] #arrow #cell(3cm, c_b)[E = X\[d\] #sym.lt.eq 4096] #arrow #cell(3.6cm, c_b)[S between 4096 and 2#super[22]]
]

It never forms the exponential of a positive number: the table is indexed by the distance d = m - r, which is never negative.

== The bounds of every quantity

#tbl((auto, auto, 1fr),
  [*Quantity*], [*Range*], [*Why*],
  [d#sub[j] = m - r#sub[j]], [0 .. 254], [both are in [-127, 127] and m is the largest. The table has exactly 255 entries.],
  [E#sub[j]], [0 .. 4096], [a table entry: 4096 #sym.dot exp of a number that is at most 0. Small values round to 0: an underflow is a 0, never an error.],
  [S], [4096 .. 4,194,304 = 2#super[22]], [at most 1024 entries of at most 4096; *at least 4096*, because the largest element has d = 0 and contributes X\[0\] = 4096.],
  [2 S], [8192 .. 2#super[23]], [*never 0*: there is no division by zero.],
  [256 E#sub[j] + S], [below 2#super[23]], [256 #sym.dot 4096 + 2#super[22] = 5 #sym.dot 2#super[20]. Fits 32 bits with room.],
  [quotient], [0 .. 128], [E#sub[j] #sym.lt.eq S, so 128 E / S #sym.lt.eq 128; clamped to 127.],
)

Nothing here is near the limit of a 32-bit integer, and nothing is a float. On the device the largest intermediate is the 64-bit product of the reciprocal method (@recip), which is formed as a 64-bit number.

== The bound that the proof adds

The circuit works in a field of 31 bits (p = 2#super[31] - 1). Its check of the division contains the product 2 S #sym.dot q with q up to 128, and that must not wrap around p. The exact condition is 257 #sym.dot S < p + 1, which allows S up to 8,355,968. With at most 1024 features S is at most 4,194,304: a margin of a factor of two. *This is where the limit of 1024 features comes from.* 2048 features, or a table scaled by 8192, would make the proof unsound; a compile-time assertion in the Rust crate guards the constants.

== The two things that are not this

#note[
  *"A sum of 0 hangs the core."* With the generated tables S cannot be 0 (the largest element contributes 4096). It can only be 0 if a caller supplies a table bank of its own in which X\[0\] = 0. The division by reciprocal would then loop for ever, so the kernel treats a sum of 0 as a divisor of 1 (audit round 8). It is a guard for a wrong input, not a case of the softmax.

  *"The output is inf."* That was seen in the 1024-layer test network, and it is not in the softmax: it is the *float value of the output of a very deep network without a softmax*, r #sym.dot 2#super[-e], whose exponent e keeps growing from layer to layer until 2#super[-e] leaves the range of a float. The integers are fine and they are what is proven. A softmax layer in fact *stops* this growth: its output has the exponent 7 again.
]

= Where it runs on the device <where>

This section explains the note "a byte loop on the pack RISC-V, three passes over every row".

== The five processors of a core

A Tensix core has five small RISC-V processors and one vector coprocessor (see `babyrisc.pdf`). Two processors move data (the reader and the writer of a program), three run the compute kernel: one feeds the coprocessor's *unpacker*, one drives the *math* (the FPU for the matmul, the SFPU for per-element work), one drives the *packer*, which writes results into a buffer in L1.

#align(center)[
  #cell(2.4cm, c_idle)[reader (NCRISC)] #arrow #cell(2.2cm, c_a)[unpack RISC-V] #arrow #cell(2.6cm, c_a)[math: FPU / SFPU] #arrow #cell(2.2cm, c_c)[*pack RISC-V*] #arrow #cell(2.4cm, c_idle)[writer (BRISC)]
]

A layer is: quantize the weights, multiply (int8 #sym.times int8 into an int32 accumulator), requantize the accumulator back to int8, apply the activation. Requantization runs in the SFPU, 32 values at a time. ReLU is free (the packer zeroes negative values).

== Why the softmax is software on the pack RISC-V

The vector unit cannot do the softmax as it is defined:

- it has *no gather*: it cannot look up a table with a different index per lane, and the definition is a table lookup;
- it has *no integer division*, and a float division or reciprocal does not give the exact floor the proof requires;
- a row of the softmax is up to 1024 values, more than the 32 x 32 values the unit holds at once in a way that suits a row-wise sum.

So the softmax, like the table activations, is ordinary C++ on a RISC-V. It is the *pack* RISC-V because of where the data is: right after the packer has written the requantized bytes of a layer into L1, and before those bytes are handed to the next stage, the pack RISC-V is the processor that knows their address and can change them in place.

#warn[These processors are small: the clock is 1.35 GHz, and the measured times fit about one instruction per clock cycle, so a loop that spends 80 instructions on an element spends about 60 ns on it. The CPU that the device is compared with does the same softmax with wide vector instructions and pays almost nothing for it. *That gap, software on a tiny processor against AVX-512, is why the softmax was the one place where the device lost, and why it was hard to compare: on the CPU the softmax does not show in the time of a network at all.*]

#note[This describes where the softmax *started*. The pack RISC-V still leads, because it is the one that knows when the packer has finished, but since 2026-12-08 the other two compute processors do two thirds of the rows: @trisc.]

== The bytes of a row

The requantized values are in *UInt8 tiles* of 32 x 32 bytes, each stored as four 16 x 16 *faces*. A *band* is 32 rows of the batch; with N features it is nt = N / 32 tiles side by side. Row r of the batch is therefore not one piece of memory: it is 16 bytes in the left face and 16 in the right face of every tile of the band, 2 #sym.dot nt runs of 16 bytes.

#align(center)[
  #grid(columns: 3, column-gutter: 10pt, row-gutter: 3pt, align: center,
    grid(columns: 2, cell(1.6cm, c_a, h: 26pt)[face 0], cell(1.6cm, c_a, h: 26pt)[face 1], cell(1.6cm, c_idle, h: 26pt)[face 2], cell(1.6cm, c_idle, h: 26pt)[face 3]),
    grid(columns: 2, cell(1.6cm, c_a, h: 26pt)[face 0], cell(1.6cm, c_a, h: 26pt)[face 1], cell(1.6cm, c_idle, h: 26pt)[face 2], cell(1.6cm, c_idle, h: 26pt)[face 3]),
    grid(columns: 2, cell(1.6cm, c_a, h: 26pt)[face 0], cell(1.6cm, c_a, h: 26pt)[face 1], cell(1.6cm, c_idle, h: 26pt)[face 2], cell(1.6cm, c_idle, h: 26pt)[face 3]),
    text(size: 8pt)[tile 0: features 0 .. 31], text(size: 8pt)[tile 1: features 32 .. 63], text(size: 8pt)[tile 2: features 64 .. 95],
  )
]
#align(center, text(size: 8pt)[A band of N = 96 features. Rows 0 .. 15 of the batch are in the upper faces (blue), 16 .. 31 in the lower ones. Row 5 is the sixth line of 16 bytes in each of the six blue faces.])

A value is a *sign-magnitude* byte: bit 7 is the sign, bits 0 .. 6 the magnitude (so -3 is `0x83`, and `0x80` is "minus zero", which counts as 0).

== The original implementation: three passes

```cpp
for each of the 32 rows of the band:
    m = -127
    for every byte b of the row:  m = max(m, value(b))        // pass 1: the largest value
    S = 0
    for every byte b of the row:  S += X[m - value(b)]        // pass 2: the sum
    for every byte b of the row:                              // pass 3: the results
        b = min(127, (256 * X[m - value(b)] + S) / (2 * S))
```

That is the "byte loop, three passes over every row". Each pass loads every byte, turns the sign-magnitude byte into a number, and pass 3 does a table lookup, a multiplication and a *division* for every element. _Measured_ inside the operation: *59 to 62 ns per element*, at every width. A softmax over 128 rows of 512 features is 65,536 elements: about 4 ms on one core.

= Making an element cheaper <perelement>

All variants of this section were first written as a stand-alone benchmark (`benchmarks/softmax_riscv`, seven variants on one core, every output byte compared with `softmax_row`) and only then put into the operation.

== Words, and a local table

Two small things. The bytes are loaded and stored as *32-bit words*, the four words of a run of 16 bytes before anything is stored back: a quarter of the memory accesses. And the table of exp, which lives in L1, is *copied once per softmax layer into the processor's local memory* (255 entries, 510 bytes), where a lookup is cheaper.

== The reciprocal instead of the division <recip>

This is the first question of the notes.

A division is the slowest instruction of this processor (it takes many clock cycles, an addition one), and pass 3 did one per element. But *within one row the divisor is always the same*, 2S. So the row needs only one real division, to compute a reciprocal, and every element is then a multiplication:

```cpp
inv = floor((2^32 - 1) / (2 * S))            // once per row: the only division
q   = (num * inv) >> 32                      // per element: an estimate of the quotient
rem = num - q * (2 * S)
while (rem >= 2 * S) { rem -= 2 * S; q++; }  // make it exact
```

The estimate is never too large, and it is too small by at most 1 (inv is at most 2#super[32] / 2S, so the estimate is at most the true quotient; and num is below 2#super[23], so the error is below 2). The loop corrects that. *The result is the floor of the division, bit for bit*, which the kernel reviewer of audit round 8 confirmed on 600 million cases against the ordinary division.

#tbl((auto, auto, auto, auto, auto, auto),
  [*S*], [*2S*], [*inv*], [*num = 256 E + S*], [*estimate (num #sym.dot inv) >> 32*], [*after the correction*],
  [7746], [15492], [277,237], [1,056,322 (E = 4096)], [68], [68],
  [7746], [15492], [277,237], [198,722 (E = 746)], [12], [12],
  [4096], [8192], [524,287], [565,248 (E = 2192)], [68], [*69*: one step of the loop],
)

#good[
  *Is this for the proof or for the device? Only for the device.* It changes how fast the device finds the quotient, not the quotient. The proof side is untouched, because the circuit does not divide at all (@proof): it is given the quotient and a remainder and checks `256 E + S = 2 S q + rem` with `0 <= rem <= 2S - 1`. A reciprocal would not make that check any easier, and none is used there.

  *What it was worth.* _Measured_ in the benchmark: 79 ns #sym.arrow.r 54 ns per element. So the division was *not* most of the cost, which was a surprise: three passes over sign-magnitude bytes are simply many instructions. The larger gain is the next step.
]

== A table of results per row (the histogram)

Once m and S of a row are known, the result of an element depends *only on its byte value*. There are at most 255 different values, and a row of 512 elements has far fewer different values than elements. So:

+ *Count.* One pass over the row counts how often each byte value occurs: 256 counters.
+ *From the counters:* the largest value (the highest counter that is not 0), the sum S (count #sym.times table entry, added over the values that occur), and the *result of every value that occurs*: one division per distinct value, into a 256-entry table.
+ *Replace.* A second pass replaces every byte by its table entry.

Two simple passes instead of three, and the divisions fall from N to the number of distinct values.

#tbl((auto, auto, auto, auto, auto),
  [*value in the row*], [*how often*], [*d = 5 - value*], [*E = X#sub[4]\[d\]*], [*result*],
  [5], [2], [0], [4096], [10],
  [3], [5], [2], [3615], [9],
  [0], [6], [5], [2997], [7],
  [-2], [3], [7], [2645], [6],
)
#align(center, text(size: 8pt)[A row of 16 values with 4 distinct ones, e = 4. S = 2 #sym.dot 4096 + 5 #sym.dot 3615 + 6 #sym.dot 2997 + 3 #sym.dot 2645 = 52,184. Four divisions instead of sixteen.])

The price is a *fixed cost per row*: the code walks over all 256 counters twice, whatever the width of the row. For a narrow row that costs more than it saves:

#tbl((auto, auto, auto, auto, auto, auto),
  [*Features*], [*original loop*], [*three passes, reciprocal*], [*histogram, reciprocal*], [*best*], [*gain*],
  [32], [80.2 ns], [*55.9*], [134.2], [55.9], [1.4x],
  [64], [79.5], [*54.9*], [82.0], [54.9], [1.4x],
  [128], [79.1], [54.3], [*52.6*], [52.6], [1.5x],
  [256], [78.9], [54.1], [*35.5*], [35.5], [2.2x],
  [512], [78.9], [53.9], [*25.4*], [25.4], [3.1x],
  [1024], [79.0], [53.9], [*19.8*], [19.8], [4.0x],
)
#align(center, text(size: 8pt)[_Measured_ in `benchmarks/softmax_riscv`, ns per element, 128 rows. The benchmark's processor is a little slower than the operation's (79 against about 60 ns for the original loop); the ratios carry over.])

So the operation uses *the histogram from 128 features on and the three passes with the reciprocal below* (`softmax_band` in `act_lut.hpp`). _Measured_ in the operation, one softmax over 128 rows on one core: 170 / 330 / 476 us at 32 / 64 / 96 features, 687 / 889 / 1262 us at 128 / 256 / 512.

= On a grid of cores: the shared tile <split>

This section answers "will L1 shared tiles improve the softmax".

== The problem

On a grid of R x C cores a *grid column* holds a slice of the output columns of every layer (see `multicore.pdf`). A softmax needs whole rows, and a row is spread over the C cores of a grid row. The first version solved this the simple way: every core sent its slice to every core of its grid row (they exchange the activations anyway), and then *every core computed the softmax of the complete rows*.

#align(center)[
  #grid(columns: 2, row-gutter: 5pt, column-gutter: 8pt, align: (right + horizon, left),
    text(size: 8pt)[before: core 0], [#cell(2cm, c_a)[own slice]#cell(2cm, c_idle)[slice of 1]#cell(2cm, c_idle)[slice of 2]#cell(2cm, c_idle)[slice of 3] #text(size: 8pt)[ softmax of all 4 slices]],
    text(size: 8pt)[core 1], [#cell(2cm, c_idle)[slice of 0]#cell(2cm, c_b)[own slice]#cell(2cm, c_idle)[slice of 2]#cell(2cm, c_idle)[slice of 3] #text(size: 8pt)[ the same softmax again]],
    text(size: 8pt)[now: core 0], [#cell(2cm, c_a)[own slice] #text(size: 8pt)[ softmax of its slice only, with m and S of the whole row]],
    text(size: 8pt)[core 1], [#cell(2cm, c_b)[own slice] #text(size: 8pt)[ the same for its slice]],
  )
]

With 16 grid columns, sixteen cores did identical work. The column split did not divide the softmax at all; only the batch split did.

== What a core needs from the others

Look at the definition again. For its own elements a core needs, from the rest of the row, exactly *two numbers per row of the batch*: the largest value m of the whole row and the sum S of the whole row. Both are easy to combine from parts:

- m of the row is the *largest* of the largest values of the slices;
- S of the row is the *sum* of the partial sums of the slices, if every slice computed its partial sum against the same m.

So the cores of a grid row do not need each other's bytes. They need each other's m, and then each other's partial sum.

== The shared tile

A core cannot ask another core for a number. What it can do is *write into another core's L1 over the NoC*. Every core of the grid runs the same program, so every core has the same buffers at the same addresses. One of them, `c_smx`, is a piece of L1 that is never used as a queue: it is a table of *slots*, one per sender and round, that the other cores write into. This is the "L1 shared tile": memory at the same address on every core, written by the neighbours, read locally. It is the same mechanism as the mailbox for the scalers (`mailbox.pdf`), with a vector as the payload instead of one number.

#align(center)[
  #cell(1.6cm, c_idle)[landed tag]#cell(2.6cm, c_a)[round 1, from core 0]#cell(2.6cm, c_a)[round 1, from core 1]#cell(1cm, c_a)[...]#cell(2.6cm, c_c)[round 2, from core 0]#cell(2.6cm, c_c)[round 2, from core 1]#cell(1cm, c_c)[...]#cell(2.2cm, c_d)[m and S of the rows]
]
#align(center, text(size: 8pt)[`c_smx` on one core. A round-1 slot holds one byte per row of the core (the largest value of the sender's slice), a round-2 slot one 32-bit word per row (its partial sum). For a core with 32 rows: 64 and 192 bytes per slot. The last part is the core's own: m and S of its rows, and for wide slices the counters described below.])

== The two rounds, with numbers

A row of 8 values at e = 5 on a grid row of two cores, four values each:

#tbl((auto, 1fr, 1fr),
  [], [*Core 0: r = \[12, -3, 40, 7\]*], [*Core 1: r = \[55, 20, -64, 38\]*],
  [*Step 1*: largest value of the slice], [40], [55],
  [*Round 1*: exchange, take the largest], [m = *55*], [m = *55*],
  [*Step 2*: E = X#sub[5]\[55 - r\], partial sum], [\[1069, 669, 2563, 914\] #sym.arrow.r 5215], [\[4096, 1372, 99, 2408\] #sym.arrow.r 7975],
  [*Round 2*: exchange, add], [S = 5215 + 7975 = *13,190*], [S = *13,190*],
  [*Step 3*: results of the own slice], [\[10, 6, 25, 9\]], [\[40, 13, 1, 23\]],
)

The eight results are exactly those of one core working on the whole row (the real softmax times 128 is 10.4, 6.5, 24.9, 8.9, 39.8, 13.3, 1.0, 23.4).

== Why two rounds and not one

It would be simpler if each core sent its largest value *and* a sum computed against its own largest value, and the receiver converted. For real numbers that works: a sum against 40 times exp(-(55 - 40) / 32) is the sum against 55. *For the rounded table it does not:*

#warn[Core 0, against its own largest value 40: the entries are \[1707, 1069, 4096, 1460\], sum 8332. Converted: 8332 #sym.dot exp(-15/32) = *5214.03*. The sum the definition asks for, against 55, is *5215*. The difference of 1 is the rounding of four table entries, and it would change a result somewhere in some row. The proof is about the integers of the definition, so a core must know m before it can take its sum: two rounds.]

== How a round travels

The pack RISC-V does the arithmetic, but only the writer can use the NoC, so a round has four steps:

#align(center)[
  #cell(3.6cm, c_c, h: 26pt)[pack RISC-V:\ the vector of its slice] #arrow #cell(2.6cm, c_idle, h: 26pt)[a page of\ `c_smx_out`] #arrow #cell(3.8cm, c_idle, h: 26pt)[writer: a NoC write\ to every core of the row] #arrow #cell(3.2cm, c_a, h: 26pt)[a slot in `c_smx`\ of every core]
]
#v(2pt)
#align(center)[
  #cell(5.4cm, c_a, h: 26pt)[all C slots carry the tag of this layer] #arrow #cell(6cm, c_c, h: 26pt)[the pack RISC-V of every core reads them\ directly and takes the largest / the sum]
]

A softmax layer on one core of the grid, in order:

#tbl((auto, 1fr, 1fr),
  [], [*Compute kernel*], [*Writer*],
  [1], [requantize the slice (no table), as any layer], [copy the slice into the core's *own* next activation buffer; store the tag "landed"],
  [2], [the pack RISC-V waits for "landed", computes the largest value of every row of the slice, pushes the page], [write the accumulator to DRAM; then send the page to slot \[round 1\]\[this core\] of every core of the row],
  [3], [waits until all C slots of round 1 have the tag; m of every row; partial sums; pushes the page], [send it to the slots of round 2],
  [4], [waits for round 2; S of every row; the results of the slice, in place; pushes a third page: "the slice is final"], [send the finished slice to the other cores of the row (or to DRAM, for the last layer); then the usual "done" message],
)

The guards are those of the mailbox, for the same reasons (L1 is not cleared between programs, another core's writes do not pass through this processor's cache):

- a slot is recognised by a *tag* that carries a nonce of the launch, the kind and the layer;
- the writer sends *the values first and the tag only when every core has acknowledged them*, so a core that sees the tag has the values (audit round 8: nothing in tt-metal says that the parts of one transfer arrive in order);
- the pack RISC-V invalidates its L1 cache before it reads a slot;
- a page is freed only after the write barrier.

== Wide slices: the counters kept between the rounds

The split has a catch. The table of results (the histogram) needs S, and S is only known after round 2, while the counting would happen in step 1. So the split first used *three passes* for every slice. For a narrow slice that is right. For a wide one it is slower than what it replaced: with two grid columns and 1024 features a slice is 512 features, and the split was 27 to 31 % slower than the old way (measured in audit round 8).

The fix: for a slice of 256 features or more the byte values of a row are counted *once*, in step 1, and *the 256 counters of every row are kept in L1* (512 bytes per row of the core, in `c_smx`) until the two rounds are over. The largest value comes from the counters in step 1, the partial sum in step 2, the results in step 3.

#tbl((auto, auto, auto, auto, auto, auto),
  [*Features*], [*Grid*], [*Features per slice*], [*complete rows (old)*], [*split, three passes*], [*split, counters kept*],
  [1024], [4 x 2], [512], [642 us], [874 us], [*516 us*],
  [1024], [4 x 4], [256], [642 us], [442 us], [*382 us*],
  [1024], [4 x 8], [128], [642 us], [*228 us*], [295 us],
  [512], [4 x 4], [128], [411 us], [*225 us*], [292 us],
  [512], [4 x 16], [32], [411 us], [*71 us*], [197 us],
)
#align(center, text(size: 8pt)[_Measured_ in `benchmarks/softmax_split`, one softmax layer, 128 rows. The two ways cross between 128 and 256 features per slice.])

If the counters do not fit in L1 (a core with many rows), the plan leaves them out and the slice is done with three passes: slower, the same result.

= All three processors: the rows divided <trisc>

Everything so far made the work of *one* processor smaller. This section uses two more.

== Two processors with nothing to do

While the pack RISC-V computes the softmax of a band, the unpack and the math RISC-V of the same core wait. They have already issued every instruction the layer needs from them, and the next thing they are asked for (the weights of the next layer) waits behind the softmax.

#align(center)[
  #cell(3.4cm, c_idle, h: 26pt)[unpack RISC-V:\ *idle*] #h(4pt) #cell(3.4cm, c_idle, h: 26pt)[math RISC-V:\ *idle*] #h(4pt) #cell(4.6cm, c_c, h: 26pt)[pack RISC-V:\ all 32 rows of the band]
]

All three see the same L1, so each can read and overwrite the bytes of a band. And the rows of a softmax are *independent*: every row has its own largest value and its own sum. So the rows can be divided with nothing to exchange, unlike the split over the grid columns (@split), where one row is spread over several cores.

#align(center)[
  #cell(4.2cm, c_c, h: 26pt)[pack RISC-V:\ rows 0 to 10] #h(4pt) #cell(4.2cm, c_a, h: 26pt)[unpack RISC-V:\ rows 11 to 21] #h(4pt) #cell(4.2cm, c_b, h: 26pt)[math RISC-V:\ rows 22 to 31]
]

== How the three agree: the hardware mailboxes

The other two must not touch the band before the packer has written it, and the pack RISC-V must not hand the band on before they are done. Between the processors of one core there is a small hardware queue in every direction (the *mailbox*: 32-bit words, see `babyrisc.pdf`), and *a read of an empty mailbox blocks until a word arrives*. So one word is both the message and the wait:

#tbl((auto, 1fr, 1fr),
  [], [*Pack RISC-V (leads)*], [*Unpack and math RISC-V*],
  [once per layer], [sends the address of the layer's table of exp], [copy the table into their own local memory],
  [1], [waits until the packer has written the band], [blocked in a mailbox read],
  [2], [sends the address of the band to both], [wake up, drop their L1 cache (the packer wrote these bytes)],
  [3], [rows 0 to 10, in place], [rows 11 to 21 and 22 to 31, in place],
  [4], [blocked in a read from each of them], [make sure their bytes are in L1, send a word back],
  [5], [pushes the band], [go on with the next band],
)

Every processor has its own copy of the table of exp, its own counters and its own table of results; the rows are whole runs of 16 bytes, so no two processors ever write the same word.

#note[This mailbox is the hardware queue *inside* a core. It is not the "mailbox" of `mailbox.pdf`, which is a piece of L1 that *other cores* write into over the NoC. The two only share the name.]

On a grid, each of the three steps of a slice (the largest value, the sum, the results: @split) is divided the same way: the pack RISC-V sends a word per step, the three write what the step produces for their rows into scratch words in the shared tile, and the pack RISC-V fills the page for the writer from there.

== What was measured first, and what was not built

`benchmarks/softmax_trisc` runs the real requantization sweep of a softmax layer on one core, with the softmax done in several ways, and checks every byte against the definition. The softmax alone, 128 rows, _measured_:

#tbl((auto, auto, auto, auto, auto, auto),
  [*Features*], [*pack RISC-V alone*], [*rows over three*], [*largest value from the vector unit*], [*gain, rows over three*], [*gain, vector unit*],
  [32], [167 us], [62 us], [158 us], [2.71 x], [1.06 x],
  [64], [350 us], [127 us], [306 us], [2.77 x], [1.14 x],
  [96], [521 us], [188 us], [453 us], [2.77 x], [1.15 x],
  [128], [806 us], [269 us], [772 us], [3.00 x], [1.04 x],
  [256], [1060 us], [358 us], [1041 us], [2.96 x], [1.02 x],
  [512], [1462 us], [501 us], [1492 us], [2.92 x], [0.98 x],
  [1024], [2273 us], [757 us], [2283 us], [3.00 x], [1.00 x],
)

- *The rows over three processors: 2.7 to 3 times at every width*, for every distribution of the values. The three do not slow each other down in L1, and the two words per band cost nothing that shows.
- *The largest value from the vector unit* removes the first of the three passes: after the requantization a sweep of `SFPSWAP` folds a block into 8 values per row, which are packed to a page of their own. It gives 4 to 16 % below 128 features, where the pass it removes is the cheapest of the three, and nothing above, where the rows go through the counters and the largest value is a short scan. It needs an extra sweep and an extra buffer. *It was not built.*

== The table activations too

Sigmoid, tanh, swish, gelu and leaky ReLU are a byte lookup on every packed block (`apply` in `act_lut.hpp`), until then also on the pack RISC-V alone. They are divided the same way: a third of the bytes of a block each, the same handshake, the table read from L1 by all three.

== The price: kernel text, and how it was paid

The softmax code is now in three kernels instead of one, about 8 KB of text more. The text of the kernels shares one buffer of 70,688 bytes per core with the arguments of the layers, and that buffer is what limits the depth of a network (`multicore.pdf`). With the arguments as they were, *a network with a softmax held 846 layers instead of 1024.*

#tbl((1fr, 1fr),
  [*What was done*], [*Effect*],
  [The routines are single copies, not inlined at every call; a kernel has only the code of its own case (one core, a grid row of one core, a split row)], [less text, the same speed],
  [A network without a softmax has no softmax code at all], [it has *more* room than before: 18.7 KB left at 1024 layers (2.4 KB before)],
  [Compiling the routines for size], [gave the space back *and the speed* (128 x 64: 326 us instead of 233): not used],
  [The arguments of a layer packed from 24 to 16 bytes], [1024 layers again, with 2.6 KB left in the tightest case measured],
)

The packing: the compute kernel has one word per layer (the two tile counts and the activation) and works out by itself where the tables of a layer are in the bank, by replaying the host's layout; the host runs the same replay when it builds the arguments and refuses to start if the two differ. The reader has two words per layer, the writer one.

= What it added up to <results>

== One softmax layer

128 rows of 512 features on 4 x 16 = 64 cores, _measured_ in the operation as the difference between a network with and without the softmax:

#align(center)[
  #cell(3.6cm, c_bad)[original: about 920 us] #arrow #cell(4.2cm, c_c)[cheaper per element: about 300 us] #arrow #cell(4.2cm, c_b)[split over the columns: about 80 us]
]

== Whole networks, against the CPU

bf16, median of 10 runs. The CPU is the AVX-512 network of `benchmarks/nn_network_deep` at its best thread count (its softmax: one division per distinct distance to the maximum of a row).

#tbl((1fr, auto, auto, auto, auto, auto),
  [*Network*], [*Grid*], [*Original*], [*Per element*], [*And split*], [*Best CPU*],
  [128 x 512, 16 layers, last layer softmax], [4 x 16], [1218 us], [536 us], [*265 us*], [564 us],
  [128 x 512, 200 layers, last layer softmax], [4 x 16], [3207 us], [2388 us], [*2082 us*], [8429 us],
  [128 x 512, 200 layers, a softmax every 8], [4 x 16], [28.7 ms], [11.6 ms], [*4.4 ms*], [8.9 ms],
  [512 x 512, 200 layers, a softmax every 8], [8 x 8], [58.8 ms], [23.7 ms], [*11.5 ms*], [16.0 ms],
  [128 x 512, 16 layers, last layer softmax], [one core], [5987 us], [*3274 us*], [-], [564 us],
)

The network with a softmax every 8 layers was 3.3 times slower than the CPU and is 2 times faster. On *one core* the device is still far behind the CPU with a softmax: one small processor against a desktop CPU with AVX-512 on several threads.

Wide slices (a narrow layer limits the grid to two or three columns, the last layer is a wide softmax); the grid is the one the operation chooses:

#tbl((1fr, auto, auto, auto),
  [*Network (batch; layer widths)*], [*Before the counters were kept*], [*After*], [*Change*],
  [128; 512, 64, 1024], [4 x 1: 587 us], [4 x 2: 462 us], [-21 %],
  [256; 512, 64, 1024], [8 x 1: 551 us], [8 x 2: 416 us], [-25 %],
  [128; 256, 96, 768], [4 x 3: 372 us], [4 x 3: 343 us], [-8 %],
  [128; 20 layers, the last one 1024 wide], [4 x 2: 1240 us], [4 x 2: 1003 us], [-19 %],
)

== With the rows over three processors

The same card before and after (a Blackhole p150b; the tables above are from a p100a), bf16, median of 10. "Mix" is every activation in turn with a softmax every 8 layers. The first step is the softmax, the second the table activations:

#tbl((1fr, auto, auto, auto, auto, auto),
  [*Network*], [*Grid*], [*Before*], [*Softmax over three*], [*And the tables*], [*In all*],
  [128 x 64, 16 layers, last layer softmax], [one core], [443 us], [*233 us*], [-], [1.90 x],
  [128 x 512, 16 layers, last layer softmax], [one core], [3259 us], [*2402 us*], [-], [1.36 x],
  [128 x (512, 64, 1024), last layer softmax], [4 x 2], [421 us], [*230 us*], [-], [1.83 x],
  [128 x 512, 16 layers, last layer softmax], [4 x 16], [271 us], [254 us], [-], [1.07 x],
  [128 x 64, 200 layers, mix], [one core], [15.8 ms], [10.4 ms], [*6.3 ms*], [2.51 x],
  [128 x 128, 200 layers, mix], [4 x 4], [3094 us], [2352 us], [*1860 us*], [1.66 x],
  [128 x 512, 200 layers, mix], [one core], [108.6 ms], [85.9 ms], [*52.9 ms*], [2.05 x],
  [128 x 512, 200 layers, mix], [4 x 16], [4415 us], [3645 us], [*3287 us*], [1.34 x],
  [512 x 512, 200 layers, mix], [8 x 8], [11.5 ms], [8.5 ms], [*6.6 ms*], [1.74 x],
)

The gain follows how much of a network is softmax (or table activations): nothing where a softmax of 32 features per core is a small part of 16 layers on 64 cores, 2 times and more where they are most of it. A network with a table activation on every layer (gelu, 200 layers) went from 11.2 to 4.6 ms on one core and from 8.5 to 5.2 ms at 512 x 512 on 8 x 8.

Against the CPU of that machine (an AMD Ryzen 7 7700X with AVX-512, the best of 1 to 16 threads), _measured_ after the softmax step and before the tables were divided:

#tbl((1fr, auto, auto, auto, auto),
  [*Network*], [*Best CPU*], [*Grid*], [*On the grid*], [*Grid against CPU*],
  [128 x 32, 16 layers, last layer softmax], [32 us], [4 x 1], [102 us], [0.32 x],
  [128 x 128, 16 layers, last layer softmax], [119 us], [4 x 4], [130 us], [0.92 x],
  [128 x 256, 16 layers, last layer softmax], [221 us], [4 x 8], [160 us], [1.38 x],
  [128 x 512, 16 layers, last layer softmax], [667 us], [4 x 16], [252 us], [2.65 x],
  [128 x 1024, 16 layers, last layer softmax], [3626 us], [4 x 16], [568 us], [6.39 x],
  [128 x 512, 200 layers, mix], [9068 us], [4 x 16], [3715 us], [2.44 x],
  [512 x 512, 200 layers, mix], [18.2 ms], [8 x 8], [8607 us], [2.11 x],
)

The device wins from about 256 features on; below that the whole network fits in the CPU's cache and one thread is fastest. On one core the device stays behind the CPU everywhere.

== What is still true

- *The three-processor split was not reviewed by an independent reviewer.* It passes every test of the C++ core, of the C ABI, of Python and of the Rust crate (which proves and verifies device runs of 1024 layers), and is bit for bit equal to the CPU network on every network tried.
- *A processor that never answers hangs the layer.* The mailbox reads have no timeout.
- *With one grid column nothing is split.* A softmax then costs what it costs on one core, divided by the grid rows only.
- *A peer that never answers hangs the layer.* The rounds wait without a timeout, like the mailbox.
- *Some guards have no test that fails without them* (the wait for "landed", the two-part send, the cache invalidations). They rest on the reasoning and on the review of audit round 8. The split with the counters and everything after it was *not* reviewed by an independent reviewer.
- *The output check is weak for wide softmax layers* (the output is mostly zeros, @definition).

= The proof side <proof>

For completeness, because the first question was about it.

The circuit has a component `Softmax` with one row per row of the batch and, per feature, the columns r, d, a "this is the maximum" bit, E, the result and the limbs of two range checks (15 columns per feature). What it checks is the definition, not a way of computing it:

#tbl((auto, 1fr),
  [*Check*], [*Meaning*],
  [d = m - r, and (table, d, E) is a row of the table of exp], [E is the table entry; and d is in 0 .. 254, so m is at least every r],
  [exactly one element is marked, and a marked element has d = 0], [m is attained: it is the maximum],
  [S = sum of E], [the sum],
  [256 E + S = 2 S q + rem, with 0 #sym.lt.eq rem #sym.lt.eq 2S - 1], [*q is the floor of the division.* One multiplication and two range checks; no division anywhere],
  [the result is min(q, 127)], [the clamp],
)

So for the prover the "division" is a multiplication that it checks, with the quotient and the remainder supplied by the witness (which the host computes with an ordinary division). Whether the device used a division, a reciprocal, a table per row or two rounds between sixteen cores is invisible to the proof. That is the point of defining the softmax in integers: *any implementation that gives the same integers is correct, and the device was free to become fast.*

The cost on the proof side is the width: 15 columns and 12 lookups per feature and row. A softmax over 32 classes adds little; over 1024 classes at a batch of 64 the proof of a 64-256-1024 network is about 12.8 MB.

= Where things are

#tbl((auto, 1fr),
  [*What*], [*Where*],
  [The definition, in C++], [`src/common/activation.hpp`: `softmax_row`, `softmax_exponent_index`, `softmax_max_features`],
  [The tables of exp], [`src/common/activation_tables.hpp` (`SOFTMAX_TABLES`), generated by `scripts/gen_activation_tables.py`],
  [On the device, per row], [`src/device/kernels/compute/act_lut.hpp`: `softmax_div` (the reciprocal), `SoftmaxRow` (the three passes), `softmax_band_rows` (histogram or three passes, for a range of rows), `softmax_local` (the local table and counters)],
  [Over the three processors], [the same file: `softmax` and `softmax_peer_band` (one core), `softmax_split_peer` (a grid), `softmax_part_begin` (which rows are whose), `apply`, `apply_peer`, `apply_bytes` (the table activations); the calls in `layer_stages.hpp`],
  [The arguments of a layer], [`network_layout.hpp`: `layer_arg`, `LutCursor`],
  [On a grid], [the same file: `softmax_split`, `softmax_count_row`, `softmax_sum_of_counts`, `softmax_results_of_counts`; the slots in `multi_core_layout.hpp` ("The softmax", `smx_*`); the writer's part in `kernels/dataflow/multi_core_writer.cpp`],
  [The circuit], [`tt-zkml/lib/tt-zkml/src/air/` (`Kind::Softmax`), described in `zk-circuits.pdf`, section 8],
  [Tests], [`test_execute_network.cpp`: `Softmax*`, `SoftmaxOnAGridMatchesOneCore`, `SoftmaxOnAGridEdgeShapes`, `AnEarlierSoftmaxGridRunDoesNotLeakIntoTheNext`; Rust: `tests/audit_softmax.rs`],
  [Benchmarks], [`benchmarks/softmax_riscv` (per element), `benchmarks/softmax_split` (the split, and the counters), `benchmarks/softmax_trisc` (the three processors, the vector unit, and the networks before and after), `benchmarks/nn_network_deep` (whole networks against the CPU)],
  [Audits], [`tt-zkml/docs/audit.md`: section 13 (the softmax, round 6), section 15 (the split, round 8), section 16 (what came after)],
)
