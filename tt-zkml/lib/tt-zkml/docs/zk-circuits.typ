// The circuits (AIR) of tt-zkml: every column, constraint and lookup, with worked examples.
// Build: typst compile docs/zk-circuits.typ docs/zk-circuits.pdf   (from lib/tt-zkml/)
// The numbers of the examples are printed by the trace generator: cargo run --release --example circuit_examples
#set document(title: "tt-zkml: the circuits", author: "tt-zkml")
#set page(paper: "a4", margin: (x: 18mm, y: 20mm), numbering: "1", header: context {
  if counter(page).get().first() > 1 [#set text(size: 8pt, fill: gray); tt-zkml: the circuits #h(1fr) AIR over M31, stwo Circle STARK]
})
#set text(size: 9.5pt)
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => { v(0.9em); text(size: 14pt, it); v(0.3em) }
#show heading.where(level: 2): it => { v(0.6em); text(size: 11.5pt, it); v(0.2em) }
#show raw.where(block: false): set text(size: 8.8pt)
#show raw.where(block: true): set text(size: 8.3pt)
#show table.cell.where(y: 0): set text(weight: "bold")

#let P = $p$
#let cell(body) = text(size: 8.6pt, body)
#let ctable(columns, ..args) = table(columns: columns, stroke: 0.4pt + gray, inset: (x: 4pt, y: 3.5pt), ..args)
#let box(body, fill: luma(245)) = block(fill: fill, inset: 6pt, radius: 2pt, width: 100%, body)
#let note(body) = block(fill: rgb("#fff7e0"), inset: 6pt, radius: 2pt, width: 100%, text(size: 9pt, body))

#align(center)[
  #text(size: 20pt, weight: "bold")[The circuits of tt-zkml]\
  #v(2pt)
  #text(size: 11pt)[Every column, constraint and lookup of the AIR, with worked examples]
]
#v(6pt)

= What is proven

A quantized neural network runs on a Tenstorrent device. This document describes the *circuits* that prove that the output is exactly what the quantized
network computes on the verifier's own model and input. The proof system is a Circle STARK (stwo) over the Mersenne field
$FF_p$, $p = 2^31 - 1$, with LogUp lookups between the components.

*Statement.* For the verifier's model, given as a *commitment* (the layers with their activations, the dtype, and a 32-byte root $C$ that commits to the float
weights $W_l$), the float input $X$ (rounded first for a bf16 model), and for the prover's per-layer exponents $(k_x, k_(w,l), k_(o,l))$ and public output $Y$ (a tensor of floats, see @output), the proof shows:

+ $q^x_0 = op("rne")(X dot 2^(k_x))$ and $q^w_l = op("rne")(W_l dot 2^(k_(w,l)))$, where $op("rne")$ is round-half-to-even and each $k$ is the *largest*
  exponent with $op("absmax") dot 2^k <= 127$ ($k = 127$ means "all zero");
+ $a_l = q^x_l dot q^w_l$ exactly, in integers ($a_l$ is the int32 accumulator of the device);
+ $o_l = op("relu")^"?" (op("requant")(a_l))$ with $op("requant")(a) = op("rne")(a / 2^s)$ if $k_(o,l) = -s < 0$, $a dot 2^(k_o)$ if $0 <= k_o <= 6$, $0$ if $k_o = 127$,
  and $k_o$ the *largest* exponent with $max |a| dot 2^(k_o) <= 127$ (over the raw accumulators, also under a ReLU); $q^x_(l+1) = o_l$.
  A layer with a *table activation* (sigmoid, tanh, swish, gelu, leaky ReLU, ReLU6) has instead $r_l = op("requant")(a_l)$ and $o_l = T_(e_l)[r_l]$, the entry of the
  activation's lookup table for the exponent $e_l$ of the layer (section 7); a *softmax* layer has $o_l = op("softmax")_(e_l)(r_l)$ row by row (section 8);
+ $Y = o_(L-1)$.

The verifier is not given the weights: it holds the commitment $C$, computed once by whoever holds the model, and the proof shows that the committed
weights were used (sections 3 and 4). This is not zero knowledge: each proof opens a few values of the committed columns, so enough proofs of one model reveal
it. The input and the output are public. The device and its trace are not trusted: only the proof matters. The circuits were audited in five rounds (see docs/audit.md; the fourth on the commitment design, the fifth on the table activations of section 7); every constraint below is the fixed one.
The softmax (section 8) was audited in a sixth round.

== The pieces and how they are linked

#figure(
  {
    let b(t, w: 70pt) = rect(width: w, inset: 5pt, radius: 2pt, stroke: 0.6pt, fill: luma(245), align(center, text(size: 8pt, t)))
    let a = text(size: 11pt, $arrow.r$)
    align(center, grid(columns: 7, column-gutter: 4pt, align: horizon + center,
      b[public input $X$\ committed $W_l$], a, b[*Tensor*\ quantize], a, b[*Matmul*\ $a = x w$], a, b[*Requant*\ ReLU, round]))
  },
  caption: [Data flow of one layer. The input floats reach `Tensor` by a lookup of public values, the weights as columns of the committed model; the other arrows are LogUp lookups on tuples. The output $o_l$ of `Requant` is the input $q^x_(l+1)$ read by the next layer's `Matmul`; the
    last output is public.],
)

#ctable((auto, 1fr, auto),
  [Component], [One row per], [Role],
  [`Tensor` ($X_0$, $W_l$)], [element of the tensor], [takes the float (public input, or committed weight), proves $q = op("rne")("float" dot 2^k)$, range checks $q$, yields it to the matmul],
  [`Matmul`($l$)], [output element $(m, n)$], [proves $a = sum_k x_k w_k$ and reads $x_k, w_k$ from the tensors, yields $a$],
  [`Requant`($l$)], [output element $(m, n)$], [consumes $a$, applies ReLU and the rounding (and a table activation, by a lookup), yields $o$ as the next layer's $x$],
  [`Table`], [value $0 dots 254$], [the range table (multiplicities)],
  [`Pow2Table`], [shift $1 dots 25$], [the powers of two $2^s$ (multiplicities)],
  [`ActTable`], [exponent and value $r$], [the lookup tables of one table activation, for every exponent (multiplicities)],
  [`Softmax`($l$)], [row of the batch], [takes the requantized values of a softmax layer, proves their softmax, yields it as the next layer's $x$],
  [`Output`], [element of the output], [consumes the integer $o$ of the last layer, proves that the float $Y = o dot 2^(-E)$ has the parts $(s, m, e')$, yields them to the public side],
)

= Conventions

== Columns, rows and padding

A component has a trace of $2^L$ rows ($L >= 4$, the smallest power of two that holds its data). A proof commits five Merkle trees of columns:

#ctable((auto, auto, 1fr),
  [Tree], [Contents], [How the verifier knows it is right],
  [0], [the *model*: sign, significand and exponent of every weight], [its root must equal the model commitment $C$ the verifier holds],
  [1], [the *trace*: the prover's witness], [the constraints],
  [2], [the LogUp interaction trace], [the constraints and the claimed sums],
  [3], [the *constants* of the statement: index columns `i`, `j`, `m`, `n`, the flag `real`, the multiplicity `mult`, the tables], [it recomputes the root from the shapes alone (cached per model and batch size)],
  [4], [the composition polynomial], [stwo's verification],
)

The model tree is lifted only to the size of the largest weight tensor, so $C$ does not depend on the batch size or on anything else of a proof.
Below, "preprocessed" means a constant of tree 3. Rows beyond the data are *padding rows*: their
preprocessed `real` and `mult` are $0$ and their trace columns are free (but constrained like any row). Every lookup that is not self-balancing carries
`real` or `mult` as its multiplicity, so padding rows cannot be used to prove anything; the "largest" counters below are explicitly gated by `real`.

All constraints have degree $<= 3$ (the quotient has degree $< 2^(L+1)$). A constraint is written $c = 0$; "$[c = 0]$" in prose means the condition holds.

== Lookups (LogUp)

A *use* of a tuple $t$ with multiplicity $mu$ adds the fraction $mu / h(t)$ to the component's sum, where $h(t) = sum_i alpha_i t_i - z$ with random $z, alpha_i$ drawn after
the base trace is committed. A *yield* is a use with negative multiplicity. Over all components and the verifier's public part, the sum of every
relation must be $0$; with overwhelming probability this holds iff the multiset of used tuples equals the multiset of yielded tuples
(counted with multiplicities). A lookup is therefore "this tuple appears in that other place the right number of times".

#ctable((auto, auto, 1fr),
  [Relation], [Tuple], [Meaning],
  [`Range`], [$(v)$], [$v$ is in the table $0 dots 254$],
  [`Pow2`], [$(s, p_2)$], [$p_2 = 2^s$, $1 <= s <= 25$],
  [`Tensor`], [$("tag", i, j, v)$], [element $(i, j)$ of a quantized tensor has value $v$ (also: $("tag", 0, 0, 0)$ counts "largest" rows)],
  [`Float`], [$("tag", i, j, s, m, e')$], [element $(i, j)$ of a public float tensor is $(-1)^s dot m dot 2^(e' - 150)$],
  [`Act`], [$("table", epsilon, r, v)$], [$v = T_epsilon [r]$ in the activation table component "table", at the exponent index $epsilon$],
)

Tags of `Tensor`: $x_l = 4l$ (the input of layer $l$), $w_l = 4l + 1$, $a_l = 4l + 2$ (the accumulator), $"hit"_l = 4l + 3$, and
$"fhit"_t = 2^(20) + t$ for the "largest float" counter of the float tensor $t$. Tags of `Float`: $0$ for $X$, $l + 1$ for $W_l$.

== Gadgets used everywhere

#ctable((auto, 1fr),
  [Gadget], [What it guarantees],
  [$op("Range")(v)$], [lookup of the value $v + 127$ in `Range`: $v in [-127, 127]$ (an integer). Written $op("Range")_0(v)$ without the offset: $v in [0, 254]$.],
  [$op("Limbs")(v; l_0 dots l_3)$], [$v = sum_(t=0)^3 l_t 128^t$ with every limb $op("Range")_0$-checked. Then $v$ is an integer in $[0, 2^(29))$ (limbs are at most 254, so the sum is at most
    $536 thin 870 thin 910$). This is the "non-negative and small" check; it cannot wrap in $FF_p$.],
  [bit], [$b (b - 1) = 0$],
  [two-sided bound], [$v_1 + v_2 = 2H - 2$ with $v_1, v_2$ both $op("Limbs")$-checked gives $0 <= v_1, v_2 <= 2H - 2$ in the integers (the sum is $< 2^30 < p$), i.e. $|v_1 - (H - 1)| <= H - 1$.],
  [is-zero ($z, g, g^(-1)$)], [$z (z - 1) = 0$, $z g = 0$, $(1 - z)(g dot g^(-1) - 1) = 0$ force $z = 1 <=> g = 0$.],
)

= The model commitment

== What is committed and who holds what

The model is committed *once*, by whoever holds the weights, independently of any proof. For every layer $l$, each weight (as the device sees it: rounded to
bf16 for a bf16 model) is written as the triple $(S, M, E)$ with value $(-1)^S dot M dot 2^(E - 150)$: the sign, the 24-bit significand and the biased
exponent (at least 1; zero is $(0, 0, 1)$). The three columns of a layer have one row per weight, in row-major order of the $[k, n]$ tensor, padded to a
power of two (at least 16 rows) with $(0, 0, 1)$. The columns of all layers, in layer order, are committed as one Merkle tree with the commitment scheme of
the proofs; its root $C$ is the commitment.

#ctable((auto, 1fr),
  [Object], [Contents and use],
  [`ModelCommitment`], [the dtype, the layers (sizes, ReLU flags) and the root $C$ (32 bytes). Computed by `tt-zkml commit` / `ModelCommitment::new`. This is all the
    verifier holds of the model. *The whole object is the commitment*: $C$ alone binds the numbers, not what they mean (16 numbers fit a $4 times 4$, a $2 times 8$ or an $8 times 2$ layer, with or
    without ReLU), so the architecture and the dtype must come from the same trusted source as $C$. `id()`, a hash of the parameters, the dtype, the layers and
    $C$, names a model by one value.],
  [`VerifyingKey`], [the commitment, a batch size, and the root of the tree of constants for these shapes. Built by the verifier itself (`VerifyingKey::new`), cached in
    memory and reused for every proof of that model and batch size; it is trusted like the verifier and is never loaded from a file.],
  [the proof], [contains the model tree again (tree 0); its root must equal $C$. So every proof against one commitment is about the same committed columns.],
)

#figure(
  {
    let b(t, w: 92pt) = rect(width: w, inset: 5pt, radius: 2pt, stroke: 0.6pt, fill: luma(245), align(center, text(size: 8pt, t)))
    let a = text(size: 11pt, $arrow.r$)
    align(center, grid(columns: 7, column-gutter: 4pt, align: horizon + center,
      b[*commit* (once)\ weights $arrow.r$ $C$], a, b[*prove* (per input)\ weights, input, device trace $arrow.r$ proof], a, b[*key* (once per batch size)\ shapes $arrow.r$ constants root], a, b[*verify*\ $C$, key, input, proof]))
  },
  caption: [Who needs what. Only `commit` and `prove` touch the weights. The verifier's work per proof is proportional to the input and the output, not to the model.],
)

*The commitment depends only on the model.* The model tree is "lifted" (its columns are repeated) only to the size of the largest weight tensor, not to the size of
the trace, so $C$ is the same for every batch size and input. (stwo gives the first tree of a proof its own size; this is why the model is tree 0.)

== How a proof is tied to the commitment

+ Tree 0 of the proof must have the root $C$ (the verifier compares 32 bytes).
+ In the `Tensor` component of the weights of layer $l$, row $r$ reads the committed triple of its element and must repeat it in its own columns:
  $s = S$, $m = M$, $e' = E$ (constraint T0a of the next section). The quantization constraints then work on $(s, m, e')$ exactly as for the public input.
+ Nobody but the committer knows $(S, M, E)$, and the committer may be the cheating prover. The circuit therefore checks the triple itself: $s$ is a bit (T0b),
  $m$ is limb checked to $0 <= m < 2^(29)$ (T0c), and $e'$ is confined to one small integer range by the range checks of the quantization shift. So every
  committed triple that has a proof at all is one well-defined number, and its quantization $q$ and the exponent $k_w$ are unique. A committer who writes values
  that are not proper floats has still committed to one fixed quantized model (or to one for which no proof exists).

== Example: the model tree of $W = [127.0, 2.5, -3.5, 0.0]$

A single layer with $k dot n = 4$ weights gives three columns of 16 rows (the first four are the weights, the other twelve are padding):

#ctable((auto,) * 5,
  [row], [weight], [$S$], [$M$], [$E$],
  [0], [127.0], [0], [16646144], [133],
  [1], [2.5], [0], [10485760], [128],
  [2], [-3.5], [1], [14680064], [128],
  [3], [0.0], [0], [0], [1],
  [4 ... 15], [(padding)], [0], [0], [1],
)

($127.0 = 16646144 dot 2^(133 - 150)$, $2.5 = 10485760 dot 2^(-22)$, $-3.5 = -14680064 dot 2^(-22)$.) The commitment is the Merkle root of these three columns. The `Tensor`
rows of the example in the next section start from exactly these values; changing any weight by one bit of its significand changes $C$, and a proof made with the
changed weight is rejected with "the proof is not about the committed model".

== What the commitment does not give

- *It does not hide the weights.* The proof system is not zero knowledge. Every proof opens each model column at 64 points of the extended domain and at one random
  point, about 68 linear equations in the column's values. A tensor of $2^a$ rows is determined after about $2^a slash 68$ proofs of the model (any tensor of at most 64
  rows after a single proof), and fewer in practice, because the trace repeats the same values. The commitment means "the verifier does not need the weights".
- *It commits to the quantized model.* stwo enforces that a small column is the periodic repetition of its rows only for columns read at two points (the LogUp sum). A
  cheating committer could commit a small tensor that is not periodic, i.e. several triples per element. By the argument of the audit (not demonstrated) the LogUp sum,
  which is periodic, forces all of them to the same $q$ and $k_w$, so the quantized weights and the output are still unique.

== The second commitment: the quantized weights <qweights>

The quantization of a weight (the next section) is 37 trace columns and 26 range lookups per weight, and it is repeated in every proof although the weights
never change: for a large layer it is nearly all of the memory of a proof. A model therefore has a *second* commitment, `ModelCommitment::new_quantized`
(`tt-zkml commit --quantized-weights`), in which the quantization is done once, by the committer:

- the tree holds, for every weight, the integer $q = "RNE"(w dot 2^(k_w))$ in $[-127, 127]$ (negative values as $p - |q|$) instead of the triple $(S, M, E)$;
- the commitment states the exponent $k_w$ of every weight tensor (`weight_exponents`, hashed into `id()`);
- the biases are committed as floats, as before.

A statement says which commitment it is about (the flag `wq` of its layers, the same in all of them, mixed into the transcript), and the verifier refuses a
statement whose flag or whose $k_w$ is not the commitment's. For such a statement the weights of layer $l$ are the component `QWeights` in place of `Tensor`:

#ctable((auto, 1fr),
  [Rule], [Meaning],
  [Q1], [$q_p - Q_p = 0$ for every slot $p$ of the row: the trace repeats the committed integer (tree 0).],
  [Q2], [range lookup of $q_p + 127$: $-127 <= q_p <= 127$. The committer is not trusted for the range: a committed 128 has no proof.],
  [Q3], [yield $("tag"_w, 0, "idx" + p, q_p)$ with multiplicity $m$ (the matmul rows that read the weight). The place of weight $(i, j)$ is $i dot n + j$; the matmul row of
    output column $j$ reads feature $i$ at the place $j + i dot n$ (its column index plus a constant).],
)

*Rows.* A row holds `slots` weights: 1 for a tensor of up to $2^(16)$ weights, then the power of two that keeps the component at $2^(16)$ rows, at most 1024
(`qweight_slots`). Weight $r$ is in row $floor(r slash "slots")$, slot $r mod "slots"$; the constant `idx` of a row is the place of its first weight. The reason is
memory: the cells are the same, but the hash trees and the FRI layers of a proof follow the *rows* of its tallest component (with a weight per row, 67 million weights
still needed 156 GiB; with 1024 per row, 18 GiB). The last row with weights may be partly empty: its missing slots hold 0 and use a second multiplicity
constant that is 0 in that row.

*What changes in meaning.* The exponent $k_w$ is not derived in the proof (there is no float it would be the scaler of, and no "largest float" term in the public
sum): it is part of the commitment. The quantized commitment binds the integer model the device executes; it does not bind the floats the integers were
rounded from, and it shows $k_w$, the power of two above the largest weight of every tensor. Both commitments of a model give the same outputs.

#ctable((auto, auto, auto, auto),
  [one layer, batch 1], [weights], [float commitment], [quantized commitment],
  [$16384 times 4096$], [$2^(26)$], [321 s, 261 GiB], [29 s, 18 GiB],
  [$25088 times 4096$ (VGG16, first fully connected layer)], [$2^(26.6)$], [refused (size)], [51 s, 31 GiB],
  [$32768 times 8192$], [$2^(28)$], [refused], [118 s, 67 GiB],
)

== The certified commitment: quantized weights that name the float model <certified>

The quantized commitment alone does not say which floats its integers came from: two float models that round to the same integers have the same one. The
*certified* commitment (`ModelCommitment::new_certified`, `tt-zkml commit --certified`) is the quantized commitment plus a *certificate*, a proof made once
by the committer:

#align(center)[_the committed integers are $"RNE"(w dot 2^(k_w))$ of the floats $w$ committed under the root $R_F$, $k_w$ is the exponent of every weight
tensor, and the biases of the two commitments are the same floats._]

$R_F$ is the root of the float commitment of the model (`ModelCommitment::new`), and the `id()` of a certified commitment is *the id of that float
commitment*: it names the float model. Whoever holds the model computes the same id from the floats; a model that differs in one bit of one weight has
another $R_F$ and another id, also when its integers are the same. The proofs of forward passes are those of the quantized commitment, unchanged (the
certified commitment has the same `root` and `weight_exponents`): one proof per input, without the quantization of the weights. The verifier checks the
certificate when it builds its key (`VerifyingKey::new`; `verify` does it too) and refuses the commitment if it does not hold.

*The floats in chunks.* The floats of a weight tensor of more than $2^(24)$ weights are committed as several chunks, each $floor(2^(24) slash n)$ input
features (rows of the $k times n$ tensor) with its own columns $(S, M, E)$; a smaller tensor is one chunk, as it always was. The component `Tensor` of a
chunk is the rows of the tensor from its first input feature on (its constant $i$ starts there), in a proof against the float commitment as well.

*Several proofs, one set of lookups.* A stwo proof has one tree for a committed model (and the constraint framework four trees in all), and the
quantization of all the floats of a large model does not fit one proof. The certificate is therefore a proof per *piece* over the float commitment and one
over the quantized commitment, which share their lookups; all are inside the certificate, and nothing outside deals with them.

#ctable((auto, auto, 1fr),
  [Proof], [Tree 0], [Components],
  [a piece: a weight tensor, or one chunk of it], [the float commitment, root $R_F$ (the piece reads its own columns)], [`Tensor` of the rows of the
    piece, exactly as in a proof against the float commitment (the rules T of the next section: the float of the row is the committed one, $q$ is its
    rounding at $k_w$; the row that justifies $k_w$ is in one of the chunks), yielding $("tag"_w, i, j, q)$ *once*; with the last chunk of a layer
    `BiasSide`, yielding the committed triple $(l, 0, j, S, M, E)$ of its bias to the float relation; the range table and the table of powers of two.],
  [the integers], [the quantized commitment, root $R_Q$], [per layer `QCert`: every committed integer $Q$ consumes $("tag"_w, i, j, Q)$ at its place (the
    rows and slots of `QWeights`); per bias `BiasSide`, consuming its committed triple.],
)

The transcript absorbs the statement (the id of the float commitment, $R_F$, $R_Q$, the stated exponents), then the root of the *trace* of every proof, and
only then draws the elements of the lookups, once, for all of them. From there each proof is an ordinary one on its own copy of the transcript (its
number, its claimed sums). The prover builds the trace of a piece twice: to commit it, and to prove the piece; its memory is that of one piece. The
verifier checks every proof, its first tree against $R_F$ or $R_Q$, its constants, and that

$ sum_("components of all the proofs") "claimed sum" - sum_(l: k_w < 127) 1 / ("tag"_"fhit" (l), 0, 0, 0) = 0 . $

Every place $(i, j)$ of a tensor occurs once on each side, as a constant, so the sum cancels only if $Q_(i j) = q_(i j)$ for every weight, and the bias
triples only if they are equal at every $j$. The range of $q$, the rounding and the exponent are the rules of `Tensor`; nothing new is proven about a float.

*Cost.* The quantization of every weight (37 trace columns per weight) is the cost a proof against the float commitment pays every time, paid once and
a chunk at a time. The verifier's key commits the constants of the pieces once (index columns of the size of the model), as the key of a float commitment does.

#ctable((auto, auto, auto, auto, auto),
  [model], [certificate (once)], [size], [its check], [a forward pass against it],
  [VGG16, CIFAR-10 (15.2 M parameters, 16 pieces)], [103 s, 21 GiB], [18.9 MiB], [5.4 s], [2.5 s],
  [VGG16, ImageNet (138 M parameters, 22 pieces)], [620 s, 76 GiB], [38.4 MiB], [31.5 s], [49.5 s],
)

= Component `Tensor`: quantizing a float

One component for the input $X$ (layer 0) and one for every weight matrix $W_l$. For the tensor $t$ with scaler exponent $k$, row $r$ is element $(i, j)$ with
the float $v = (-1)^s dot m dot 2^(e' - 150)$ (public for the input, committed for the weights) ($m$ the 24-bit significand, $e'$ the biased exponent, at least 1; subnormals and zero use $e' = 1$, zero has
$m = 0$). The quantization is $q = (-1)^s dot op("rne")(m dot 2^(-"sh"))$ with the shift $"raw" = 150 - e' - k$ (because $v dot 2^k = m dot 2^(-"raw")$).

*Preprocessed*: `i`, `j`, `mult` ($n$ for $X$, $m$ for $W$: how often the matmul reads each element), `real`.
*Model* (weights only, tree 0): $S, M, E$, the committed sign, significand and exponent of the element.
*Trace* (37 columns): $q, s, m, e'$ and
$q_a, p_2, "sh", c, "diff", r, e, "half", v_1[4], v_2[4], z, g, g^(-1), r_n[4], h, h_v[4], h_s, m_l[4]$.
(An all-zero tensor, $k = 127$, has only $q, s, m, e'$.)

*Where the float comes from.* For the input, $(s, m, e')$ is the verifier's public float, by a lookup. For the weights it is the committed model:
#ctable((auto, 1fr, 1fr),
  [], [Constraint], [Meaning],
  [T0a], [weights: $s - S = 0$, $m - M = 0$, $e' - E = 0$], [the row quantizes the committed float of its element (every row, also padding)],
  [T0b], [$s (s - 1) = 0$], [the sign is a bit],
  [T0c], [$m - sum m_l = 0$ ($op("Limbs")$)], [$0 <= m < 2^(29)$: no product with $m$ can wrap],
)
T0b and T0c matter for the weights: nobody but the committer knows the committed values, so the circuit itself makes each triple a well-formed number
(the exponent is bounded by the range checks of the shift below). A commitment to values that are not proper floats is still a commitment to one fixed
model.

*Lookups of a row.*
#ctable((auto, 1fr),
  [use], [meaning],
  [input only: `Float`$(op("tag"), i, j, s, m, e')$, mult $+"real"$], [consumes the public float of the element: $s$, $m$, $e'$ are *equal* to the verifier's values],
  [`Tensor`$(op("tag"), i, j, q)$, mult $-"mult"$], [yields the quantized element, once per use by the matmul],
  [$op("Range")(q)$], [$q in [-127, 127]$],
  [`Pow2`$("sh", p_2)$], [$p_2 = 2^("sh")$ with $"sh" in [1, 25]$],
  [$op("Range")_0(q_a), op("Range")_0(g), op("Range")_0("diff"), op("Range")_0(h_s), op("Range")("half")$], [small non-negative columns],
  [$op("Limbs")(v_1), op("Limbs")(v_2), op("Limbs")(r_n), op("Limbs")(h_v), op("Limbs")(m_l)$], [the five limb sets (20 `Range` lookups)],
  [`Tensor`$("fhit", 0, 0, 0)$, mult $+h$], [counts the "largest float" row (the verifier subtracts one)],
)

*Constraints* ($"raw" := 150 - k - e'$ is a small integer; $H := p_2 slash 2$, computed as $2^30 p_2$ in $FF_p$):

#ctable((auto, 1fr, 1fr),
  [], [Constraint], [Meaning],
  [T1], [$q - q_a (1 - 2 s) = 0$], [$q$ is the signed value of the magnitude $q_a$],
  [T2], [$c (c - 1) = 0$], [$c = 1$ marks a tiny float],
  [T3], [$(1 - c)("sh" - "raw") = 0$], [normal case: the shift is the raw shift],
  [T4], [$(1 - c)("diff" - (24 - "raw")) = 0$], [with $op("Range")_0("diff")$: normal means $"raw" <= 24$],
  [T5], [$c ("sh" - 25) = 0$], [tiny case: the shift is 25],
  [T6], [$c ("diff" - ("raw" - 25)) = 0$], [with $op("Range")_0("diff")$: tiny means $"raw" >= 25$],
  [T7], [$c dot q_a = 0$], [a tiny float (scaled value $< 1 slash 2$) quantizes to $0$],
  [T8], [$r - (m - q_a p_2) = 0$], [the remainder of $m$ divided by $2^("sh")$],
  [T9], [$e (e - 1) = 0$], [$e = 1$ marks a tie],
  [T10], [$e (r - H)(r + H) = 0$], [a tie has $|r| = H$],
  [T11], [$e (q_a - 2 "half") = 0$], [and an even $q_a$ (round half to even)],
  [T12], [$(1 - e)(sum v_1 - (H - 1 + r)) = 0$], [not a tie: $v_1 = H - 1 + r >= 0$],
  [T13], [$(1 - e)(sum v_2 - (H - 1 - r)) = 0$], [not a tie: $v_2 = H - 1 - r >= 0$; with T12 and the two-sided bound $|r| <= H - 1$],
  [T14], [$g - (127 - q_a) = 0$], [with $op("Range")_0(q_a), op("Range")_0(g)$: $q_a in [0, 127]$],
  [T15-T17], [is-zero gadget on $g$ with flag $z$], [$z = 1 <=> q_a = 127$],
  [T18], [$sum r_n + z r = 0$], [$q_a = 127 ==> r <= 0$: the scaled float is $<= 127$ *exactly*, not only $< 127.5$],
  [T19], [$h (h - 1) = 0$], [$h$ marks the element that justifies the scaler],
  [T20], [$h (1 - "real") = 0$], [only a real element can be that element (padding rows are free)],
  [T21], [$h_s - h (20 - "sh") = 0$], [with $op("Range")_0(h_s)$: $h = 1 ==> "sh" <= 20$],
  [T22], [$h (sum h_v - (2 m - 127 p_2 - 1)) = 0$], [with $op("Limbs")(h_v)$: $h = 1 ==> 2m > 127 dot 2^("sh")$, i.e. $|v| dot 2^(k+1) > 127$],
)

*Why this is the quantization.* T3-T7 fix the shift: for a float with $"raw" <= 24$ it is $"raw"$ itself, for a tiny one it is 25 and the result is forced to 0 (the true
value is $m slash 2^("raw") < 2^(24) slash 2^(25) = 1 slash 2$, which rounds to 0). T8-T13 make $q_a$ the nearest integer to $m slash 2^("sh")$ with ties to even.
The bound $q_a p_2 <= 127 dot 2^(24) < p$ (T14 and $"sh" <= 24$ when $c = 0$; $q_a = 0$ when $c = 1$) means $q_a p_2$ never wraps modulo $p$, so $r$ is the true
integer remainder. T18 makes $127$ an exact upper bound; T19-T22 together with the verifier's "exactly one" (section 10) make $k$ the *largest* exponent: some real
element exceeds $127 slash 2$ after scaling by $2^k$.

== Example: the weights $W = [127.0, 2.5, -3.5, 0.0]$, $k_w = 0$

The largest absolute value is 127, so $127 dot 2^0 <= 127 < 127 dot 2^1$ and $k_w = 0$. Rows computed by the trace generator ($H = p_2 slash 2$):

#ctable((auto,) * 11,
  [float], [$s$], [$m$], [$e'$], [raw], [$q_a$], [sh], [$p_2$], [$r$], [$e$ / half], [$q$],
  [127.0], [0], [16646144], [133], [17], [127], [17], [131072], [0], [0 / 0], [127],
  [2.5], [0], [10485760], [128], [22], [2], [22], [4194304], [2097152 = $H$], [1 / 1], [2],
  [-3.5], [1], [14680064], [128], [22], [4], [22], [4194304], [-2097152 = $-H$], [1 / 2], [-4],
  [0.0], [0], [0], [1], [149], [0], [25], [33554432], [0], [0 / 0], [0],
)

- $2.5$ is a tie: $m slash p_2 = 2.5$, $r = +H$, so $e = 1$ and $q_a$ must be even: $q_a = 2$ with half $= 1$ ($q_a = 2 dot "half"$). $-3.5$: $q_a = 4$ (half $= 2$), $s = 1$ gives $q = -4$.
- $127.0$: raw $= 17 <= 24$, so $c = 0$, $"diff" = 24 - 17 = 7$. $q_a = 127$ gives $g = 0$, $z = 1$ and $r_n = -r = 0$ (the value is exactly $127$, not above).
  This is also the *largest* element: $2m = 33 thin 292 thin 288 > 127 dot 2^(17) = 16 thin 646 thin 144$, so $h = 1$, $h_s = 20 - 17 = 3$,
  $h_v = 2m - 127 p_2 - 1 = 16 thin 646 thin 143$ with limbs $[127, 127, 119, 7]$. Exactly one element has $h = 1$.
- $0.0$: raw $= 150 - 1 - 0 = 149 >= 25$: tiny, $c = 1$, sh $= 25$, "diff" $= 149 - 25 = 124$, $q_a = 0$, $r = m = 0$, and for $e = 0$ the limbs of
  $v_1 = v_2 = H - 1 = 2^(24) - 1 = 16 thin 777 thin 215$ are $[127, 127, 127, 7]$.
- For the other rows $v_1, v_2$ of ties are $0$ (the $(1 - e)$ factor switches T12/T13 off).

== Example: the input $X = [0.3, -1.5, 0.02, 2.0]$

The largest is $2.0$: $2 dot 2^5 = 64 <= 127 < 128 = 2 dot 2^6$, so $k_x = 5$.

#ctable((auto,) * 7,
  [float], [$s$], [$m$], [$e'$], [raw $= 150 - e' - 5$], [$m slash 2^("raw")$], [$q$],
  [0.3], [0], [10066330], [125], [20], [9.6], [10],
  [-1.5], [1], [12582912], [127], [18], [48.0], [-48],
  [0.02], [0], [10737418], [121], [24], [0.64], [1],
  [2.0], [0], [8388608], [128], [17], [64.0], [64],
)

Here $2.0$ is the element with $h = 1$ ($2m = 16 thin 777 thin 216 > 127 dot 2^(17) = 16 thin 646 thin 144$), and $0.02$ has raw $= 24$, the largest
shift without clamping ($q_a = 1$ since $0.64 > 1 slash 2$).

= The products of a layer: the randomized check <dot>

Since 2026-12-19 the products $x_k w_k$ of a layer are *not* in the trace. Writing them out costs a row per output element with $2K + 1$ columns,
$M dot N dot (2K + 1)$ cells, which is what kept a network like VGG16 out of reach. A layer $A = X W + b$ is checked at random instead (Freivalds' check):
for coefficients $c_0, ..., c_(N-1)$ that the prover does not know when it commits the trace,

$ sum_j c_j A_(m j) = sum_t X_(m t) u_t + beta, quad u_t = sum_j c_j W_(t j), quad beta = sum_j c_j b_j $

holds for every output position $m$ if $A = X W + b$, and if some $A_(m j)$ is wrong it holds only with probability about $N slash 2^(124)$. The equality is in $FF_p$,
so it gives $A_(m j) equiv (X W + b)_(m j)$ modulo $p$; that the integers are equal follows from the bounds of the values, exactly as for the constraint M1 below.

*Order of the transcript.* (1) the trace is committed; (2) the verifier draws $zeta$, and $c_j = 1 slash (j - zeta)$ (a sum $sum_j d_j slash (j - zeta)$ of
fractions with distinct poles is zero for a random $zeta$ only if every $d_j = 0$; the form is chosen so that a component with a row per $j$ can add up
$beta$ as a LogUp sum); (3) the prover sends the *claims* of every layer, $u_0, ..., u_(K-1)$ and, with a bias, $beta$ (`Proof::product_claims`); they are
mixed into the transcript; (4) the elements of the lookups are drawn, and the claims are tied to the committed values with them.

#ctable((auto, 1fr, 1fr),
  [Component], [Rows and columns], [Constraints and lookups],
  [`Dot`], [a row per output position $m$ (row of the batch, or position of a convolution); columns $x_0 dots x_(K-1)$, $d_0 dots d_(N-1)$ with
    $d_j = (X W + b)_(m j)$; constants `m`, `real` (and `base`, the padding flags of a convolution)],
    [D1: $sum_t x_t u_t + "real" dot beta - sum_j c_j d_j = 0$ with the claims and the $c_j$ as constants. L1 (as in `Matmul`): each $x_t$ is read from the input
    tensor. L3: each $d_j$ is yielded as the accumulator $(a_l, m, j, d_j)$; in a layer with a skip connection as $("dot"_l, m, j, d_j)$],
  [`WRows`], [a row per input feature $t$ with its $N$ weights $w_(t 0) dots w_(t, N-1)$; constants `t` (the row, also where there are no weights), `tn`, `real`],
    [each weight is read from the tensor relation, where the quantization of the weights yields it once. U: the fraction $(sum_j c_j w_(t j)) slash "u"(2l, t)$],
  [`QWeights` (quantized commitment)], [the same rows: the committed integers of feature $t$ (@qweights); no `WRows`],
    [Q1, Q2 and the fraction U; the weights are not yielded to anyone],
  [`Bias`], [unchanged rows], [instead of yielding its value to matmul rows: the fraction $gamma_l dot "real" dot b_j slash (j - zeta)$, $gamma_l = 1 slash "u"(2l + 1, 0)$],
  [`SkipAdd`], [a layer with a skip connection: a row per output element, columns `dot`, `acc`, the added value (and its rounding for a negative shift)],
    [$"acc" = "dot" + a dot 2^d$; reads $("dot"_l, m, n, "dot")$ and the activation of the source, yields the accumulator],
)

*The public part.* The verifier adds $- sum_t u_t slash "u"(2l, t) - gamma_l beta$ for every layer with the check, from the claims of the proof. The rows of the
weights hand over $u_t$ at the tuple $(2l, t)$, the statement takes the claimed value: since the elements of the relation `u` are drawn after the claims, the
sums cancel only if every claim is the combination of the committed weights (and $beta$ that of the committed biases). A padding row of `WRows` has its own
index $t >= K$, for which the statement has no claim: nothing can be hidden there.

*Which layers.* Every layer with weights except a depthwise convolution (the average pooling): its rows multiply 4 values each, and it keeps the component
`Matmul` of the next section, with a row per output element.

*Cost.* $M (K + N)$ cells for the rows and $K N$ for the weights, instead of $M N (2K + 1)$. One layer of $16384 times 4096$ weights (quantized commitment): 9 s and
6 GiB (29 s and 18 GiB with `Matmul`); VGG16 on ImageNet, one image, 15.5 G products: 54 s and 63 GiB with the quantized commitment; VGG16 on CIFAR-10, 314 M products: 3.4 s and 3.2 GiB with the quantized commitment, 84 s and 63 GiB with
the float commitment (its proof did not fit 31 GiB before). The proof grows by the claims, 16 bytes per input feature.

= Component `Matmul`

(Since 2026-12-19: the component of the depthwise convolutions only; see @dot for the other layers. The reading of the inputs, L1, and the bounds are those of `Dot` too.)

One row per output element $(m, n)$ of $[M, K] dot [K, N]$; row index $m N + n$. *Preprocessed*: `m`, `n`, `real`. *Trace*: $x_0 dots x_(K-1)$, $w_0 dots w_(K-1)$, $a$
($2K + 1$ columns).

#ctable((auto, 1fr, 1fr),
  [], [Constraint / lookup], [Meaning],
  [M1], [$a - sum_(k=0)^(K-1) x_k w_k = 0$], [the accumulator is the dot product (degree 2)],
  [L1], [for each $k$: use `Tensor`$(x_l, m, k, x_k)$, mult $+"real"$], [$x_k$ is the quantized input element $(m, k)$],
  [L2], [for each $k$: use `Tensor`$(w_l, k, n, w_k)$, mult $+"real"$], [$w_k$ is the quantized weight element $(k, n)$],
  [L3], [yield `Tensor`$(a_l, m, n, a)$, mult $-"real"$], [the accumulator, consumed by `Requant`],
)

The tuples contain the *position* $(m, k)$ or $(k, n)$, and the tensor yields each element exactly $N$ (resp. $M$) times, so a row cannot read another value than the
committed element: the used multiset must equal the yielded one, and a different value at $(m, k)$ in any of the $N$ rows breaks the balance.
Since $|x_k|, |w_k| <= 127$ and $K <= 32768$, the dot product is at most $127^2 dot 32768 = 528,515,072 < 2^(29)$. The accumulator $a$ is the value the
requantization reads, which bounds it by $127 dot 2^(22)$ (@ranges). With a bias below $2^(23)$ the three together stay below $p$
($528,515,072 + 8,388,608 + 532,676,608 < 2^(31) - 1$), so an $a$ that satisfies M1 in $FF_p$ is the dot product as an integer. (A layer with a skip
connection has at most 8192 inputs: the added activations take up to $1023 dot 2^(20)$ of that room.)

*Example.* $X = mat(1, 2; 3, -1)$, $W = mat(2, 0; -1, 3)$, so $A = X W = mat(0, 6; 7, -3)$ ($M = K = N = 2$). The four data rows (the other 12 rows of the 16-row trace are padding with $"real" = 0$):

#ctable((auto,) * 8,
  [row], [$(m, n)$], [$x_0$], [$x_1$], [$w_0$], [$w_1$], [$a$], [check],
  [0], [(0,0)], [1], [2], [2], [-1], [0], [$1 dot 2 + 2 dot (-1) = 0$],
  [1], [(0,1)], [1], [2], [0], [3], [6], [$1 dot 0 + 2 dot 3 = 6$],
  [2], [(1,0)], [3], [-1], [2], [-1], [7], [$3 dot 2 + (-1)(-1) = 7$],
  [3], [(1,1)], [3], [-1], [0], [3], [-3], [$3 dot 0 + (-1) dot 3 = -3$],
)

Tuples used: row 0 uses $(x_l, 0, 0, 1), (x_l, 0, 1, 2), (w_l, 0, 0, 2), (w_l, 1, 0, -1)$; row 1 uses $(x_l, 0, 0, 1), (x_l, 0, 1, 2), (w_l, 0, 1, 0), (w_l, 1, 1, 3)$; and so on.
The `Tensor` component of $X$ yields $(x_l, 0, 0, 1)$ with multiplicity $N = 2$, and indeed rows 0 and 1 use it once each. If row 1 claimed $x_0 = 5$, the tuple $(x_l, 0, 0, 5)$ would be
used once with no matching yield, and the LogUp sum would not vanish.

== Convolutions: the same component with another way of reading the input <conv>

A convolution output is a dot product like any other: the accumulator of output channel $n$ at one output position is the sum over the window and the
input channels, $K = C_"in" dot k_h dot k_w$ products. So a convolution is a `Matmul` component with one row per (image, output position, output channel),
the same columns $x_0 dots x_(K-1)$, $w_0 dots w_(K-1)$, $a$ and the same constraint M1. What changes is *which element of the input tensor* column $k$ reads.

A feature map of $H times W$ positions and $C$ channels of a batch of images is the tensor $[B dot H dot W, C]$: row $(b dot H + y) dot W + x$, column the channel.
The output of a convolution has that form again (its rows are $B dot O_H dot O_W$, its columns the output channels), so layers chain as before.

#ctable((auto, 1fr, 1fr),
  [Layer], [Column $k$ of the row of output $(b, o_y, o_x)$, channel $n$ reads], [Rows $M$, features $K$],
  [fully connected], [element $(m, k)$], [$B$, $K$],
  [convolution, stride $s$ (no padding)], [$("base" + k_y W + k_x, c_"in")$ with $"base" = (b H + o_y s) W + o_x s$ and $k = (c_"in" k_h + k_y) k_w + k_x$], [$B dot O_H dot O_W$, $C dot k_h dot k_w$],
  [depthwise convolution (the pooling)], [$("base" + k_y W + k_x, n)$: the row's own channel; $k = k_y k_w + k_x$], [$B dot O_H dot O_W$, $k_h dot k_w$],
  [fully connected on a feature map], [$(b H W + p, c)$ with $k = c dot H W + p$], [$B$, $H W C$],
)

*In the circuit.* `base` is one more preprocessed column of the component (a constant of the architecture, like `m` and `n`); the offset $k_y W + k_x$ and the
channel are constants of column $k$. The lookup L1 becomes: use `Tensor`$(x_l, "base" + "offset"_k, c_k, x_k)$. The tuple is still linear in the columns, so
nothing is added to the trace and the degree of the constraints is what it was. The weights are read as before, L2: `Tensor`$(w_l, k, n, w_k)$.

*How often an element is read.* In a fully connected layer every input element is read by $N$ rows. In a convolution a pixel is read by the windows that cover it:
a corner by one, an inner pixel by $k_h dot k_w$ (times $N$ output channels; once per window for a depthwise one). Whoever yields the element (the quantized input, or the
requantization of the layer in front) therefore has its multiplicity as a preprocessed *column*, $"reads"(i, j)$, in the place of the constant. A pixel that no
window covers (the last row of an odd side under a pooling of stride 2) has the multiplicity 0.

*The average pooling* $2 times 2$ is the depthwise convolution with $k_h = k_w = s = 2$ and every weight $1 slash 4$: weights like any others (committed, quantized to $64 dot 2^(-8)$),
the accumulator $64 (x_0 + x_1 + x_2 + x_3)$, and the ordinary requantization, which rounds half to even. No new component.

*Why the argument of the fully connected layer still holds.* A row can only read the value that the tensor yields *at the address of its window*: the address is made of
preprocessed constants, and the multiset of the reads must be the multiset of the yields. A prover who takes the windows of another image, or the right pixels in another
order, has rows whose every constraint holds and whose tuples no one yields (`tests/cnn.rs` makes that proof; the verifier refuses it). The verifier's work grows by the
constants only: `base` and the multiplicities are part of the tree of constants that follows from the architecture.

*Padding.* With $P$ rows and columns of zeros around the feature map ($O_H = (H + 2P - k_h) slash s + 1$), the window of a row at an edge has positions outside the
image. Such a position reads nothing and its value is 0. The component then has one more preprocessed column per position $t$ of the window, $"in"_t$: "the row is
real and position $t$ of its window is inside the image".

#ctable((auto, 1fr, 1fr),
  [], [Constraint / lookup], [Meaning],
  [L1'], [for each $k$ (position $t$ of the window): use `Tensor`$(x_l, "base" + "offset"_k, c_k, x_k)$, mult $+"in"_t$], [read where the position is inside; nothing where it is in the padding],
  [M2], [$x_k (1 - "in"_t) = 0$ for each $k$], [a position in the padding has the value 0 (it is not looked up: nothing else says what it holds)],
)

$"base" = (b H + o_y s - P) W + o_x s - P$ can be negative for a row at the upper or left edge; the column holds it as a field element, so that
$"base" + "offset"_k$ is the row of the tensor for every position that is inside (and an address nobody yields, with the multiplicity 0, for the others).
A pixel is read by the windows that cover it in the padded map; $P$ is smaller than the window, so every window has a position inside the image.
`padded_convolution_rows` has every row of a $3 times 3$ convolution with $P = 1$ on a $3 times 3$ image: the honest rows read exactly the positions inside, and a row
with a value in the padding is refused, also with the accumulator that fits it.

*Skip connections.* A convolution can add the output of an earlier layer (a residual block, $"relu"("conv"("conv"(x)) + x)$): the tensor with the same rows (the output positions of every image) and the same channels, element $(i, j)$ to accumulator $(i, j)$, as a fully connected layer does it. The tensor that is added is usually also what a convolution reads, so whoever yields it (a requantization or a max pooling) has as the multiplicity of an element its reads by the windows *plus one for every layer that adds it*.

*Branches.* A layer can read the output of an earlier layer than the one in front of it (the field `input_from` of its description). The projection shortcut of a residual block is one: $"relu"("conv"("conv"(x)) + "proj"(x))$, where the projection, a $1 times 1$ convolution, and the block's first convolution both read $x$. Nothing is added to a component: the lookups of a row name the tensor the layer reads (the output of layer $s$ is yielded under the tag of the input of layer $s + 1$), the exponent of its accumulator is that of the tensor it reads plus that of its weights, and whoever yields a tensor counts every layer that reads it (at most two with a geometry, any number of fully connected ones and of skip connections). An output that is all zero in a run cannot be read this way: its exponent is the one the layer behind it gives it.

*Not supported:* dilation, groups other than 1 and depthwise; a skip connection of a layer on a feature map, of a pooling, or from the input of a network that starts with a convolution; a softmax in front of a convolution.
On the device a convolution is run as a fully connected layer whose rows are the windows (built by the cores themselves, or by the host for what the one-program path does not take); the trace has the integers of the execution on the CPU.

== Component `MaxPool`: the 2 x 2 max pooling <maxpool>

A max pooling layer has no weights, no accumulator and no requantization: its output is one of its inputs, at the scale of its input (in the statement the layer has
$k_w = k_o = 0$, so the chain of exponents passes through it). One component takes the place of `Matmul`, `Tensor`($W$) and `Requant`: one row per output element
$(b, p_y, p_x)$, channel $n$.

*Preprocessed*: `i`, `j`, `real`, `mult`, `base`. *Trace* (17 columns): the four inputs $x_0 dots x_3$ of the window, the output $o$, a selector $s_i$ per input, and
two limbs $d_i [2]$ per input.

#ctable((auto, 1fr, 1fr),
  [], [Constraint / lookup], [Meaning],
  [P1], [$s_i (s_i - 1) = 0$ for $i = 0 dots 3$; $sum_i s_i - 1 = 0$], [exactly one input is chosen],
  [P2], [$sum_i s_i (o - x_i) = 0$], [the output is the chosen input (degree 2)],
  [P3], [$d_i [0] + d_i [1] dot B - (o - x_i) = 0$ for every $i$], [with $op("Limbs")(d_i)$: $o - x_i >= 0$],
  [L1], [for each $i$: use `Tensor`$(x_l, "base" + "offset"_i, n, x_i)$, mult $+"real"$], [the inputs are the window of the row, in the row's channel ($"offset" = d_y W + d_x$)],
  [L2], [yield `Tensor`$(x_(l+1), i, j, o)$, mult $-"mult"$], [the output of the layer, to whoever reads it (with its number of reads, as a requantization yields)],
  [L3], [$op("Limbs")(d_0) dots op("Limbs")(d_3)$], [8 `Range` lookups],
)

*Why $o$ is the maximum.* By P1 and P2, $o$ is one of the four inputs. By P3 it is not below any of them: two limbs hold at most $254 (1 + B)$, far below $p$, and the
inputs are activations, which whoever yields them has range checked ($|x_i| <= 127$ or $1023$), so a difference $o - x_i$ that has limbs is a small non-negative integer and
cannot be a wrapped negative one. An input that is at least every input is the maximum. A padding row is the row of four zeros with the first one chosen.
`max_pool_rows_exhaustive` tries 550,560 rows (every four inputs of a set of values, outputs around them, selectors that are not one bit): the 7,184 accepted ones all
have the maximum as their output.

*All-zero tensors.* A pooling keeps the scale it is given: an all-zero tensor in front of it counts as the bits of the activations (the layer's `zin`), and the tensor
behind it is an ordinary one at that exponent.

= Component `Requant`: ReLU and the requantization

One row per output element of layer $l$ (the same shape as the matmul output). *Preprocessed*: `i`, `j`, `real`, `mult` (how often the next matmul reads
the element: $n_(l+1)$, and $1$ for the last layer whose output is public). Columns depend on the mode of $k_o$:

#ctable((auto, 1fr),
  [Mode], [Condition and columns],
  [Zero], [$k_o = 127$ ($max |a| = 0$). Columns: $a, o$.],
  [Left($k_o$)], [$0 <= k_o <= 6$. Columns: $a, o$, [ReLU: $p, a_p, "ap"[4], "ng"[4]$], $s_a$, $h_p, h_n, h_v[4]$.],
  [Right($s$)], [$k_o = -s$, $1 <= s <= 22$. Columns: $a, o$, [ReLU columns], $e, "half", v_1[n_s], v_2[n_s], u_1[4], u_2[4]$, $h_p, h_n, h_v[4]$ with $n_s = ceil(s slash 7)$. For $s = 22$ (the _large_ shift): $"sg", M[5], D[5]$ in place of $u_1, u_2$, and no $"ap"$, $"ng"$.],
)

Let $a' = a_p$ with a ReLU and $a' = a$ without; $H = 2^(s-1)$; $"rem" := a' - o dot 2^s$; $T$ = the smallest integer with $T dot 2^(k_o + 1) > 127$
(`hit_threshold`: $T = floor(127 slash 2^(k_o+1)) + 1$ if $k_o + 1 >= 0$, else $127 dot 2^(-k_o-1) + 1$).

#ctable((auto, 1fr, 1fr),
  [], [Constraint], [Meaning],
  [R0], [Zero: $a = 0$, $o = 0$], [all accumulators are zero],
  [R1], [ReLU: $p (p - 1) = 0$], [$p$ is a bit: "non-negative"],
  [R2], [ReLU: $a_p - p a = 0$], [$a_p = a$ or $0$],
  [R3], [ReLU: $a_p - sum "ap" = 0$ ($op("Limbs")$)], [$a_p >= 0$],
  [R4], [ReLU: $(p - 1) a - sum "ng" = 0$ ($op("Limbs")$)], [$p = 0 ==> a <= 0$; so $a_p = max(a, 0)$],
  [R5], [Left: $o - a' dot 2^(k_o) = 0$], [exact (no wrap: $|a| <= 127$ is range checked)],
  [R5b], [Left: $s_a - a dot 2^(k_o) = 0$, with $op("Range")(s_a)$], [the *raw* accumulator fits: $|a| dot 2^(k_o) <= 127$, also under a ReLU where $o$ bounds only $max(a, 0)$],
  [R6], [Right: $e (e - 1) = 0$], [$e$ marks a tie],
  [R7], [Right: $e ("rem"^2 - H^2) = 0$], [a tie has $|"rem"| = H$],
  [R8], [Right: $e (o - 2 "half") = 0$], [and an even $o$],
  [R9, R10], [Right: $(1 - e)(sum v_1 - (H - 1 + "rem")) = 0$, $(1 - e)(sum v_2 - (H - 1 - "rem")) = 0$], [not a tie: $|"rem"| <= H - 1$ (two-sided bound)],
  [R11, R12], [Right, $s <= 21$: $sum u_1 - (127 dot 2^s - a) = 0$, $sum u_2 - (127 dot 2^s + a) = 0$], [$|a| <= 127 dot 2^s$ for the *raw* accumulator ($op("Limbs")$)],
  [R11b], [Right, $s = 22$: $"sg" ("sg" - 1) = 0$, $t (t - 1)(t - 2) = 0$ for the top limb $t$ of $M$ and of $D$, $M - (1 - 2 "sg") a = 0$, $D - (127 dot 2^s - M) = 0$], [the same bound as a sign and a magnitude. $M$ and $D$ are four limbs ($op("Limbs")$) plus $2^(28) t$, so both are in $[0, 2^(30) - 2]$, their sum is below $p$ and $M + D = 127 dot 2^s$ holds in the integers: $0 <= M <= 127 dot 2^s$, $a = plus.minus M$. ($254 dot 2^(22)$ does not fit the four limbs of $u_1$, $u_2$.)],
  [R12b], [Right, $s = 22$, ReLU: $p + "sg" - 1 = 0$ in place of R3, R4], [$p = 1 ==> a = M >= 0$, $p = 0 ==> a = -M <= 0$],
  [R13, R14], [$h_p (h_p - 1) = 0$, $h_n (h_n - 1) = 0$], [bits: the "largest" row has a positive / negative accumulator],
  [R15], [$(h_p + h_n)(1 - "real") = 0$], [only a real row can be it],
  [R16], [$h_p (a - T) + h_n (-a - T) - sum h_v = 0$], [$|a| >= T$ on that row ($op("Limbs")$), i.e. $|a| dot 2^(k_o+1) > 127$],
)

*Lookups of a row.* use `Tensor`$(a_l, i, j, a)$ with mult $+"real"$ (the accumulator from the matmul); yield `Tensor`$(x_(l+1), i, j, o)$ with mult $-"mult"$
(the next layer's input); $op("Range")(o)$; with a ReLU the limbs of $a_p$ and $"ng"$; Right: $op("Range")("half")$ and the limbs of $v_1, v_2, u_1, u_2$;
Left: $op("Range")(a)$ (this keeps $|a| <= 127$, so $a dot 2^(k_o)$ cannot wrap) and $op("Range")(s_a)$; for the modes with a hit: the limbs of $h_v$ and `Tensor`$("hit"_l, 0, 0, 0)$ with mult $h_p + h_n$.

*Why the exponent is the largest.* $o$ is range checked to $[-127, 127]$, which only says the *rounded* value fits. R11/R12 (and the range check of $a$ in Left mode)
bound the *exact* value of the raw accumulator: $|a| <= 127 dot 2^s$ (Right) or $|a| dot 2^(k_o) <= 127$ via $s_a$ (Left), so $max|a| dot 2^(k_o) <= 127$. R13-R16 and the verifier's "exactly one" give a real row with $|a| dot 2^(k_o+1) > 127$, so $k_o + 1$ would not fit.
Together $k_o$ is the largest exponent, which is what the device chooses.

== Example: $a = [1000, -2500, 300]$, $k_o = -5$

$max|a| = 2500$: $2500 dot 2^(-5) = 78.1 <= 127$ and $2500 dot 2^(-4) = 156 > 127$, so $k_o = -5$ ($s = 5$, $H = 16$, $T = 127 dot 2^4 + 1 = 2033$).

#ctable((auto,) * 9,
  [$a$], [$o$ (no ReLU)], [rem], [$v_1 = 15 + "rem"$], [$v_2 = 15 - "rem"$], [$u_1 = 4064 - a$], [$u_2 = 4064 + a$], [hit], [$h_v$],
  [1000], [31], [$1000 - 992 = 8$], [23], [7], [3064], [5064], [], [],
  [-2500], [-78], [$-2500 + 2496 = -4$], [11], [19], [6564], [1564], [$h_n = 1$], [$2500 - 2033 = 467$],
  [300], [9], [$300 - 288 = 12$], [27], [3], [3764], [4364], [], [],
)

($1000 slash 32 = 31.25 arrow 31$, $-2500 slash 32 = -78.125 arrow -78$, $300 slash 32 = 9.375 arrow 9$. The limbs of $u_1, u_2$ and $h_v$ are the base-128 digits, e.g. $u_1(1000) = 3064 = [120, 23, 0, 0]$, $h_v = 467 = [83, 3, 0, 0]$.)
The row with $a = -2500$ is the one flagged as "largest": $|a| >= 2033$. With a ReLU the same rows give $o = [31, 0, 9]$: for $a = -2500$, $p = 0$, $a_p = 0$,
$"ng" = 2500$ (limbs $[68, 19, 0, 0]$), $"rem" = 0 - 0 = 0$, so $v_1 = v_2 = 15$.

*A tie.* $a = 24$, $s = 3$ ($H = 4$): $24 slash 8 = 3$ exactly, no tie. $a = 12$: $12 slash 8 = 1.5$, $"rem"$ for $o = 2$ is $12 - 16 = -4 = -H$: a tie, $e = 1$, and $o = 2$ is even ($"half" = 1$); $o = 1$ would give
$"rem" = +4 = H$ but is odd, so R8 rejects it.

*An exponent that is too large (rejected).* $a = [16257, 127]$: $s = 8$ is the largest ($127 dot 2^8 = 32512 >= 16257$). Claiming $s = 7$ would round $16257 slash 128 = 127.0078$ to $127$
(which passes $|o| <= 127$), but $u_1 = 127 dot 128 - 16257 = -1 < 0$ cannot be limb-checked, so R11 fails.

== Example: left shift and zero mode

$a = [20, -30, 5]$: $max|a| = 30$, $30 dot 2^2 = 120 <= 127 < 240$, so $k_o = 2$ (Left(2)), $o = [80, -120, 20]$, $T = floor(127 slash 8) + 1 = 16$. Every $a$ is range checked
to $[-127, 127]$ (otherwise $a dot 2^(k_o)$ could wrap modulo $p$) and $s_a = a dot 4 = [80, -120, 20]$ is range checked too. With a ReLU the outputs are $[80, 0, 20]$,
but $s_a = -120$ still bounds the negative accumulator: $a = -40$ would give $s_a = -160$, which is rejected, so $k_o = 2$ could not be claimed for it. The first row with $|a| >= 16$ (here $a = 20$) is flagged $h_p = 1$; the verifier only needs exactly one such row.
$a = [0, 0, 0]$: $k_o = 127$, Zero mode: R0 forces $a = o = 0$ in every row and there is no hit.

= Table activations <act>

The ReLU is exact on the accumulator. The other activations are not polynomial, so they are *lookup tables on the requantized int8 value*: a layer
computes $r = op("requant")(a)$ exactly as before (with $k_o$ still the largest exponent for the raw accumulators) and its output is $o = T[r]$.

*What $r$ stands for.* Every quantized tensor has an exponent: a value $v$ stands for the real number $v dot 2^(-e)$. The input has $e = k_x$; the
accumulator of a layer has $e_"in" + k_w$; its requantized values have
$ e_l = e_("in", l) + k_(w,l) + k_(o,l), quad e_("in", 0) = k_x, quad e_("in", l+1) = e_("out", l). $
With $x = r dot 2^(-e)$ and $op("rne")$ = round half to even, the tables are:

#ctable((auto, 1fr, auto),
  [Activation], [$T_e [r]$, $r in [-127, 127]$], [$e_"out"$],
  [sigmoid], [$min(127, op("rne")(128 dot sigma(x)))$, #h(0.3em) $sigma(x) = 1 slash (1 + e^(-x))$], [$7$],
  [tanh], [$op("clamp")(op("rne")(128 dot tanh x), -127, 127)$], [$7$],
  [swish (SiLU)], [$op("rne")(r dot sigma(x))$], [$e$],
  [gelu], [$op("rne")(r dot (1 + tanh(0.7978845608 dot x dot (1 + 0.044715 dot x^2))) slash 2)$ (the tanh form of luminal / LuminAIR)], [$e$],
  [leaky ReLU], [$r$ for $r >= 0$, $-op("rne")(|r| dot "slope")$ otherwise, $"slope" in [0, 1]$ a float of the model ($-0$ is refused)], [$e$],
  [sqrt], [$op("rne")(sqrt(r dot 2^(b - 1 - i)))$ for $r > 0$, $0$ otherwise; $b$ the bits of the activations, $i in {0, 1}$ the parity of $e + b - 1$ (two tables)], [$floor((e + b - 1) slash 2)$],
  [rsqrt], [$op("rne")(sqrt(2^(2 b - 1 - i) slash r))$ for $r > 0$, the largest value $Q$ for $r = 0$, $0$ for $r < 0$; $i$ the parity of $2 b - 1 - e$ (two tables)], [$floor((2 b - 1 - e) slash 2)$],
  [exp], [$op("rne")(exp(r dot 2^(-e)) dot 2^(e'))$, generated with 1400 bits for every exponent of the range of the other generated tables], [$e' = floor(log_2 (Q slash exp(Q dot 2^(-e))))$, generated with the table: 5 at $e = 7$, 6 from $e = 8$ on (7 bits)],
  [power $p$], [$op("rne")(r^p slash 2^((p - 1) b))$ with the sign of $r^p$; $p in [2, 5]$ an integer of the model (one table, not depending on $e$)], [$p e - (p - 1) b$],
  [ReLU6], [$0$ for $r <= 0$, $min(r, op("rne")(6 dot 2^e))$ otherwise: the value 6 in the units of the layer is the level a larger value is cut to (3 at $e = -1$,
    2 at $-2$, 1 at $-3$; from $e = 5$ on, $e = 8$ with 10 bits, it is above every value and the table is the ReLU). A table per exponent, computed, not generated], [$e$],
  [none, ReLU], [$r$ (no table)], [$e$],
)

A sigmoid or tanh result is in units of $1 slash 128$ whatever the input was, so the exponent restarts at $7$; the others have $|T[r]| <= |r|$ and keep the
exponent of their input. The first four tables depend on $e$. They are generated once, with 400 digits (no entry is within $10^(-60)$ of a rounding tie,
so they do not depend on a math library), for $e in [-3, 15]$; outside that range they no longer change (the function is saturated, or linear up to
rounding: each function approaches its limit from one side, so the rounding at the ends of the range holds for every exponent beyond them), so $e$ is clamped: $epsilon = op("clamp")(e, -3, 15) + 3 in [0, 18]$. The leaky ReLU does not depend on $e$ ($epsilon = 0$); it is computed in
integers from the bits of the slope. The ReLU6 has a table for the same exponents, with the same clamp; the one place where its table
is not the formula is below the range: for $e <= -4$ the formula's level is 0 and the table keeps the level 1 of $e = -3$ (one unit is then 16 or
more: such a layer has accumulators a thousand times the 6 it cuts at). The device applies the same tables to its requantized bytes.

*sqrt, rsqrt, exp and powers* differ from the other table activations in one thing: the exponent of their output is neither that of their input nor a fixed
one, but the function of $e$ in the last column, chosen as the largest exponent at which the largest result still fits (so the entry of $r$, in units of
$2^(-e')$, is the function of $r dot 2^(-e)$ rounded: within half a unit, for every entry). sqrt, rsqrt and the powers are computed in integers, exactly
(a root by its integer part and one comparison, which also decides a tie); exp is generated. The circuit is unchanged: the `Act` lookup into the table of the
activation, and the chain of exponents takes $e'$ from the activation. exp is meant for small values: of a value of 10 or more it leaves every exponent a later
layer or the float output can have, and such a run is refused; below the range of its tables ($e < -3$) the table and the exponent of $e = -3$ are used. The
device applies them like the other tables; its kernels follow the exponent of every layer, and have the four rules of the last column (the exponents of the
outputs of exp as a small table of their own).

*What a ReLU6 costs in precision.* The exponent of a layer is chosen for its largest accumulator, before the cut: a layer whose values reach 48 has 6 at
the level 16 of 127, four bits of the seven. The 10-bit activations give three bits more; an exponent chosen for the range $[0, 6]$ (a requantization that
saturates) would give all of them, and is not done.

*The exponent is not a witness.* $k_x$, $k_w$, $k_o$ are public values of the statement, each proven to be the largest one by the constraints above, and
the activations are the verifier's (the commitment). So $epsilon$ of every layer is a *constant* of the circuit, computed by prover and verifier alike.

*Columns and lookups.* `Requant` gets one more column, $t$ (the last one; the others are unchanged, $o$ now holds $r$):

#ctable((auto, 1fr, 1fr),
  [], [Lookup], [Meaning],
  [A1], [use `Act`$("table"_l, epsilon_l, o, t)$ with multiplicity $1$, on *every* row], [$t = T_(epsilon_l)[o]$; also $o in [-127, 127]$. A padding row holds $o = 0$, $t = T[0]$],
  [A2], [yield `Tensor`$(x_(l+1), i, j, t)$ with mult $-"mult"$ (instead of $o$)], [the next layer, or the public output, reads the activated value],
)

There is no polynomial constraint on $t$: the lookup binds it. "table" is the id of a table component: one per activation that depends on the
exponent (shared by all its layers), one per leaky ReLU layer (its slope). In Zero mode ($k_o = 127$) $a = o = 0$ and $t = T[0]$ ($64$ for the
sigmoid, $0$ otherwise), which is the same for every exponent.

*Component `ActTable`.* Constants (tree 3): $(epsilon, r, v)$ with $v = T_epsilon [r]$, one row for each of the $19 dot 255 = 4845$ pairs (padded to
$2^(13)$ rows by repeating the last row), or $255$ rows ($2^8$) for a leaky ReLU. Trace: a multiplicity $mu$. It yields `Act`$("table", epsilon, r, v)$ with
$-mu$. The component holds the tables of *every* exponent, so the constants of a statement depend on the architecture only, not on the exponents of a
proof (the verifying key stays per model and batch size).

*Why a wrong output is rejected.* The tuple of a row contains the constants "table" and $epsilon_l$, so it can only be matched by a row of that
activation's component at that exponent, and that row is $(r, T_(epsilon_l)[r])$: the entry of another $r$, of another exponent or of another activation
is a different tuple, which nothing yields. Multiplicities are free, but they only scale tuples that are in the table. The number of `Act` lookups is
counted with the range lookups in the bound "fewer than $p$" (section 11).

== Example: $r = [31, -78, 9]$ at $e = 6$

The rows of the example of section 6 ($a = [1000, -2500, 300]$, $k_o = -5$), in a layer with $k_x = 5$ and $k_w = 6$: $e = 5 + 6 - 5 = 6$, so
$x = r slash 64 = [0.484, -1.219, 0.141]$ and $epsilon = 9$.

#ctable((auto,) * 5,
  [$r$], [$x$], [tanh: $128 tanh x arrow t$], [sigmoid: $128 sigma(x) arrow t$], [swish: $r sigma(x) arrow t$],
  [31], [0.484], [$57.57 arrow 58$], [$79.20 arrow 79$], [$19.18 arrow 19$],
  [-78], [-1.219], [$-107.43 arrow -107$], [$29.20 arrow 29$], [$-17.80 arrow -18$],
  [9], [0.141], [$17.88 arrow 18$], [$68.49 arrow 68$], [$4.82 arrow 5$],
)

With a tanh the next layer reads $[58, -107, 18]$ at the exponent $7$ ($58 slash 128 = 0.453 approx tanh 0.484 = 0.450$). Claiming $t = 57$ for $r = 31$
uses the tuple $("table", 9, 31, 57)$, which is not a row (the row of $r = 31$ is $58$; $57$ is the entry of $r = 30$ or of $r = 31$ at another exponent).

*Accuracy.* The proof is about the quantized network; how close that is to the float network is a property of the quantization. In front of a table
activation the value has 7 bits for the whole range of the accumulators (its step is $max|a| slash 127$), which is coarse where a saturating function
is steep, and the errors of the layers add up: on random networks the mean error of the dequantized output stays at a few percent of its range, but
single outputs of a deep tanh network can be far off.

= Softmax <softmax>

The softmax is a function of a whole row of the batch, $r_0 dots r_(N-1)$ (the requantized values of the layer, $N <= 1024$), not of one value. In
integers, with the exponent $e$ of the layer as in section 7:
$ m = max_j r_j, quad d_j = m - r_j in [0, 254], quad E_j = X_e [d_j] = op("rne")(4096 dot e^(-d_j 2^(-e))), quad S = sum_j E_j, quad
  o_j = min(127, floor((256 E_j + S) / (2 S))). $
$o_j$ is $128 E_j slash S$ rounded half up, a probability in units of $1 slash 128$ ($e_"out" = 7$). Working relative to the largest element keeps
every $E_j$ in $[0, 4096]$ and $S >= 4096$. $X_e$, the table of exp, is generated like the other tables for $e in [-4, 21]$ ($26$ tables of $255$
entries) and is constant outside: below, $X[d] = 0$ for $d >= 1$ (a hard maximum); above, $X[d] = 4096$ for all $d$ (the uniform distribution),
approached from one side. The device computes the same integers on its requantized bytes (a division per element on the RISC-V).

*Component `Softmax`*($l$): one row per row $i$ of the batch, with the columns of all $N$ features side by side (as `Matmul` has the columns of all
$K$ inputs). Constants: `i`, `real`, `mult`. Columns: $m$, $S$, and per feature $j$: $r_j, d_j, z_j, E_j, c_j, o_j, g_j$, the limbs $"rm"_j[4]$ and
$"rb"_j[4]$ ($2 + 15 N$ columns). `Requant`($l$) of a softmax layer yields its values as `Tensor`$("pre"_l, i, j, r)$ (tag $2^(21) + l$) instead of
as the next layer's input. With $q_j := o_j + c_j$ and $"rem"_j := sum "rm"_j$:

#ctable((auto, 1fr, 1fr),
  [], [Constraint or lookup], [Meaning],
  [S0], [$d_j - (m - r_j) = 0$; use `Act`$("exp", epsilon, d_j, E_j)$], [$E_j = X_epsilon [d_j]$, and $d_j in [0, 254]$: $m >= r_j$ for every $j$],
  [S1, S2], [$z_j (z_j - 1) = 0$, $z_j d_j = 0$], [a marked element has $d_j = 0$],
  [S3], [$sum_j z_j - 1 = 0$], [one element is marked: $m$ is attained, so it is the maximum],
  [S4], [$S - sum_j E_j = 0$], [the sum ($S >= 4096$: the marked element has $E = 4096$)],
  [S5], [$256 E_j + S - 2 S q_j - "rem"_j = 0$, #h(0.3em) $sum "rb"_j - (2 S - 1 - "rem"_j) = 0$ ($op("Limbs")$ both)], [$q_j = floor((256 E_j + S) slash (2 S))$: $0 <= "rem"_j <= 2S - 1$],
  [S6], [$c_j (c_j - 1) = 0$, $c_j (q_j - 128) = 0$], [$c_j$ can only be set if the quotient is $128$],
  [S7], [$g_j - (127 - o_j) = 0$ with $op("Range")_0(o_j)$, $op("Range")_0(g_j)$], [$o_j in [0, 127]$, so $q_j in [0, 128]$ and $o_j = min(q_j, 127)$],
  [S8], [use `Tensor`$("pre"_l, i, j, r_j)$ with mult $"real"$; yield `Tensor`$(x_(l+1), i, j, o_j)$ with $-"mult"$], [the values are the requantization's; the output goes to the next layer or the public output],
)

*No wrap-around.* $S <= 1024 dot 4096 = 2^(22)$ (a sum of at most 1024 table entries), $q_j <= 128$, $"rem"_j < 2^(29)$ and in fact $<= 2S - 1$:
the right side of S5 is below $2^(30) + 2^(23) < p$ and the left side below $2^(23)$, so S5 holds in the integers and the quotient is unique. This is
why a softmax layer has at most 1024 features. The exact condition is $257 S < p + 1$, i.e. $S < 8 thin 355 thin 968$ ($2039$ features): the margin is
less than a factor of two, and $2048$ features or a table scale of $2^(13)$ would be unsound (a compile-time assertion guards the constant). A padding row is the softmax of a row of zeros (every constraint holds on it; it consumes and yields
nothing). Two constraints are redundant and kept for clarity: the bit check of $z_j$ (a non-bit $z_j$ is still only non-zero where $d_j = 0$) and the
lower range check of $o_j$ (a negative quotient contradicts S5).

== Example: $r = [31, -78, 9]$ at $e = 6$

$m = 31$, $d = [0, 109, 22]$, $X_6[d] = op("rne")(4096 dot e^(-d slash 64)) = [4096, 746, 2904]$, $S = 7746$.

#ctable((auto,) * 6,
  [$j$], [$r_j$], [$E_j$], [$256 E_j + S$], [$q_j$, $"rem"_j$ (divisor $2S = 15492$)], [$o_j$ ($128 dot$ real softmax)],
  [0], [31], [4096], [1056322], [$68$, $2866$], [68 (67.7)],
  [1], [-78], [746], [198722], [$12$, $12818$], [12 (12.3)],
  [2], [9], [2904], [751170], [$48$, $7554$], [48 (48.0)],
)

The outputs sum to $128$ here; in general only up to the rounding of each element. The output has 7 bits: a probability below $1 slash 256$ is $0$
(a flat row of more than 256 features is all zeros) and a lone maximum gives $127$. Claiming $o_0 = 69$ needs $"rem"_0 = 1056322 - 15492 dot 69 = -12626 < 0$, which has no limbs; $o_0 = 67$ needs
$"rem"_0 = 18358 > 2S - 1 = 15491$, so $"rb"_0$ has none.

*Cost.* The component is wide: $15 N$ columns and $12 N$ lookups per row of the batch. A softmax over 32 classes adds little; over 1024 classes at a
batch of 64 the proof of a 64-256-1024 network is about 12.8 MB and takes about 3 s to generate (0.15 s to verify).

= Component `Output`: the output as floats <output>

The public output of a proof is not the integers of the last layer but the floats they stand for: $Y_(i j) = o_(i j) dot 2^(-E)$, with $E$ the exponent of
the output (the sum of the exponents of the statement along the layers; a number the verifier computes from the statement). The step from $o$ to
$Y$ is a component of the proof, so a verifier neither converts anything nor trusts a conversion: it holds the floats, and the proof is about them.

Because $|o| <= 2^b - 1$ ($b = 7$ or $10$ bits) and the scale is a power of two, $Y$ is an exact float: no rounding is involved. Let $a = |o|$ have $k$ bits
($2^(k-1) <= a < 2^k$, $k = 0$ for $a = 0$). In the notation of the `Tensor` component, $v = (-1)^s dot m dot 2^(e' - 150)$ with a 24-bit significand, the float of $o$ is
$ s = [o < 0], quad m = a dot 2^(24 - k), quad e' = 126 + k - E quad (k >= 1), wide (s, m, e') = (0, 0, 1) quad (o = 0) $
($m dot 2^(e' - 150) = a dot 2^(-E)$, and $2^(23) <= m < 2^(24)$: a normal float). A zero is $+0$.

*The range of $E$.* The float must be a normal one for every $k$ in $1 dots b$: $1 <= 126 + k - E <= 254$, so $b - 128 <= E <= 126$ ($-121 dots 126$ with 7 bits,
$-118 dots 126$ with 10). A statement whose $E$ is outside is refused by the prover and by the verifier (`validate_output_exponent`): the outputs of such a
network would be subnormal or beyond the largest float, and they have no proof.

*Preprocessed*: `i`, `j`, `real`. *Trace* ($10 + b$ columns): $o, s, a, m, e', u_1[2], u_2[2], z_0 dots z_b$ ($z_k = 1$ says "$a$ has $k$ bits").

*Lookups of a row.*
#ctable((auto, 1fr),
  [use], [meaning],
  [`Tensor`$(x_L, i, j, o)$, mult $+"real"$], [consumes the output of the last layer (what the public side consumed before): $o$ is the circuit's output of this element],
  [`Float`$("fout", i, j, s, m, e')$, mult $-"real"$], [yields the parts of the float; the public side consumes the parts of the verifier's $Y_(i j)$, so they are equal],
  [$op("Limbs")(u_1), op("Limbs")(u_2)$], [two limb pairs (4 `Range` lookups): $u_1, u_2 >= 0$],
)

*Constraints* (every row, also padding: a padding row is the row of $o = 0$):
#ctable((auto, 1fr, 1fr),
  [], [Constraint], [Meaning],
  [O1], [$s (s - 1) = 0$], [the sign is a bit],
  [O2], [$a - (1 - 2 s) o = 0$], [$a = plus.minus o$],
  [O3], [$z_k (z_k - 1) = 0$ for every $k$; $sum_k z_k - 1 = 0$], [exactly one bit length is chosen],
  [O4], [$s dot z_0 = 0$], [a zero has the sign $0$: there is no $-0$ (it would be another float of the same value)],
  [O5], [$sum u_1 - (a - sum_(k >= 1) z_k 2^(k-1)) = 0$], [$a >= 2^(k-1)$ ($a >= 0$ for $k = 0$): with $op("Limbs")$, and so $a$ is a small non-negative integer, not a wrapped one],
  [O6], [$sum u_2 - (sum_(k >= 1) z_k (2^k - 1) - a) = 0$], [$a <= 2^k - 1$ ($a <= 0$ for $k = 0$): with O5, $k$ is the bit length of $a$, and $a = 0$ exactly when $z_0 = 1$],
  [O7], [$m - a dot sum_(k >= 1) z_k 2^(24 - k) = 0$], [the significand is $a$ shifted to 24 bits (degree 2); $0$ for a zero],
  [O8], [$e' - z_0 - sum_(k >= 1) z_k (126 + k - E) = 0$], [the biased exponent ($E$ is a constant of the statement); $1$ for a zero],
)

*Why this is the float.* O2 with O5 and O6 makes $a$ an integer in $[0, 2^b - 1]$ with $o = plus.minus a$ (two limbs hold at most $2^(16)$, so nothing wraps
modulo $p$), and $k$ its bit length. For $a > 0$ both signs give different values of $o$, so $s$ is the sign of $o$; for $a = 0$ O4 fixes $s = 0$. O7 and O8 then
give the one normalized triple of the value $o dot 2^(-E)$. Every triple a row can yield is thus a function of $o$, and $o$ is the value the last layer
yielded for this element. On the public side, a float has exactly one triple (the verifier computes it from the bits of $Y_(i j)$), so the proof verifies for
exactly one tensor of floats. The test `output_rows_exhaustive` tries, for every $o$ and several $E$, every assignment of the columns in a neighbourhood of
the honest row: only the honest row satisfies O1-O8.

= Tables

*Range table* (component `Table`, preprocessed $(g_i, v_i)$ with $v_i = min(i mod 256, 254)$ and $g_i = floor(i slash 256)$, for $G$ *copies* of the values $0 dots 254$; trace: $mu_i$): yields
`Range`$(g_i, v_i)$ with multiplicity $-mu_i$. All uses of `Range` in the whole network must be matched, so every checked value is in $[0, 254]$ (a copy has $254$ twice so that it has
256 rows; the prover books the uses of $254$ on the first).

*Why copies.* LogUp proves that the uses of a tuple and its yields are equal _modulo $p$_. A value outside the table that could be used $p$ times would cancel, so no tuple may
be used $p$ times. With one table that bounded the range lookups of a whole statement by $p$ (about 82 million weights, at 26 range lookups each). A range lookup therefore names
a copy: the lookups of a statement are counted in the order of its components and, within a component, of the lookups of a row; a lookup with $c$ lookups in front of it uses the
copy $floor(c slash 2^(30))$. The number $c$ is a constant of the statement (it follows from the shapes), so the copy is a constant in the tuple, `Range`$(g, v)$, not a column. A copy
then has fewer than $2^(30)$ uses plus those of one column of one component (at most $2^(28)$ rows): below $p$. A statement of fewer than $2^(30)$ range lookups has one copy,
$G = 1$. (`r19_range.rs` runs small networks with copies of $2^(10)$ lookups: a use that is booked on another copy than the one its lookup names does not verify.)

*Power-of-two table* (component `Pow2Table`, 32 rows: $s_i = min(i + 1, 25)$, $p_(2,i) = 2^(s_i)$; trace: $mu_i$): yields `Pow2`$(s_i, p_(2,i))$ with $-mu_i$. It fixes the pair
$("sh", p_2)$ of every quantized float: $p_2$ is exactly $2^("sh")$ and $1 <= "sh" <= 25$.

= The public part and the verifier

The verifier adds to the claimed sums of the components the part it can compute itself, with $h_T, h_F$ the combinations of the `Tensor` and `Float` relations:
$ P = sum_((i, j)) 1 / h_F("fout", i, j, s, m, e')_(Y) #h(0.4em) - #h(0.4em) sum_(l : k_(o,l) != 127) 1 / h_T("hit"_l, 0, 0, 0)
  #h(0.4em) - #h(0.4em) sum_((i, j)) 1 / h_F(0, i, j, s, m, e')_(X) #h(0.4em) - #h(0.4em) [k_x != 127] / h_T("fhit"_0, 0, 0, 0)
  #h(0.4em) - #h(0.4em) sum_l [k_(w,l) != 127] / h_T("fhit"_(l+1), 0, 0, 0) $
(the $(s, m, e')$ come from the verifier's own input floats, rounded to bf16 first for a bf16 model, and from the output floats $Y$ of the proof). The terms mean: the component
`Output` consumes the integers of the last layer and yields the parts of their floats once, and the public side consumes the parts of $Y$ (so the floats of the circuit's output are $Y$, @output); every "largest" counter is checked to be exactly one; the quantization of the input consumes the float tuple of its element and the
public side yields it (so the quantized input is the quantization of exactly the verifier's floats). The weights do not appear: they are bound by the root of tree 0.
The verifier's work is proportional to the input and the output, not to the model. `verify` returns `Ok` only if:

+ the statement is the verifier's: the layers, activations (with the slope of a leaky ReLU, compared bit for bit) and shapes ($m, k, n$) equal those of the model commitment and the batch size of the key (only the exponents $k_x, k_w, k_o$ come from the proof);
  the root of tree 0 is the model commitment $C$ and the root of tree 3 is the one the verifier computed for these shapes (the verifying key; it is
  built only after the cheaper checks have passed, or taken from the verifier's own cache);
  the floats are finite as given and after the dtype's rounding (a NaN would round to $-0$ in bf16); the public output is as many finite floats as the last layer
  has elements, and the exponent of the output is in the range in which they are normal floats (@output); the total number of range lookups of the statement is below $p$ (LogUp only proves counts modulo $p$);
+ the proof file is well formed before anything is computed with it: its size is within the bound of the statement, its bytes are the canonical
  binary serialization (no trailing data, no other spelling), the parameters it states are the verifier's, every field element is reduced (below $p$: stwo's
  arithmetic assumes it), the last FRI layer has the size of the parameters, and its shape is that of the statement (trees, sampled values per column,
  decommitments, one queried value per query position, which the verifier derives by replaying the transcript, and equal rows where several queries
  fall on one leaf of the smaller model tree); any panic inside the stwo verifier is turned into a rejection as well;
+ the statement (the parameters of the proof system, layers, output, input floats) is mixed into the Fiat-Shamir transcript first; the model root follows as the first commitment;
+ the number of commitments and sampled columns is that of the statement; the lookup elements are drawn after the base trace and the claimed sums are mixed into the transcript
  before the interaction trace is committed;
+ $sum_c "claimed"_c + P = 0$ (it is bound to the per-row LogUp constraints by the framework, and must vanish for each relation: they have independent random elements);
+ the stwo verification (composition polynomial at the out-of-domain point, FRI, proof of work) succeeds with the verifier's parameters: blowup 4, 118 queries, 16 bits of proof of work.

= Supported ranges and the integer bounds that prevent wrap-around <ranges>

Statements outside these ranges are refused by prover and verifier (never unsound):
$k_x, k_w in [-122, 127]$ (every finite f32) with a quantization shift of at least 1 for every non-zero float; $K <= 32768$ (8192 for a layer with a skip connection; 2048 with 10-bit activations); right shift $s <= 22$ (a layer without a bias and a skip connection needs at most 20; with them, which this document does not describe, the accumulator is $b_q + a_s dot 2^d + x dot w$ with $|b_q| < 2^(23)$ and $d <= 20$, and needs up to 22); at most 1024 layers (the depth the device runs); every tensor at most $2^(24)$ elements;
a tensor of only tiny non-zero floats (scaler capped at 127) is not supported; the slope of a leaky ReLU is in $[0, 1]$; a softmax layer has at most 1024 features; the total number of range and
activation lookups of all components (rows times lookups per row, padding included) must be below $p$.

#ctable((auto, auto, 1fr),
  [Quantity], [Bound], [Why it is below $p = 2^31 - 1$ (no wrap-around)],
  [$x$, $w$, $o$], [$[-127, 127]$], [range checked],
  [$a$], [$|a| <= 127^2 dot 32768 < 2^(29)$ for a plain layer; with a bias and a skip connection (then $K <= 8192$) $<= 127 dot 2^(22) < 2^(29)$], [$K <= 32768$; the bound of the requantization (R11, R12, R11b)],
  [$m$], [$< 2^(24)$ (input), $< 2^(29)$ (weights)], [input: pinned to the public float by the `Float` lookup; weights: the committed value, limb checked (T0c)],
  [$q_a p_2$], [$<= 127 dot 2^(24) = 2.13 dot 10^9$], [$"sh" <= 24$ unless $c = 1$, where $q_a = 0$],
  [$o dot 2^s$, $s <= 22$], [$<= 127 dot 2^(22)$], [$o$ is range checked],
  [$a dot 2^(k_o)$, $k_o <= 6$], [$<= 127 dot 64$], [$|a| <= 127$ is range checked in Left mode (and $s_a$ checks the scaled value)],
  [range and `Act` lookup counts], [$< p$], [checked for the whole statement (LogUp counts are modulo $p$)],
  [$t = T[r]$], [$[-127, 127]$], [a row of an activation table (constants)],
  [limb sums], [$< 2^(29)$], [four limbs of at most 254],
  [$u_1, u_2 = 127 dot 2^s plus.minus a$], [$<= 254 dot 2^(21) < 2^(29)$], [$|a| <= 127 dot 2^s$ and $s <= 21$],
  [$M$, $D$ ($s = 22$)], [$<= 2^(30) - 2 < p slash 2$], [four limbs of at most 254 and a top limb of 0, 1 or 2 with the weight $2^(28)$],
  [$h_v = 2m - 127 p_2 - 1$], [$< 2^(25)$], [$"sh" <= 20$ is forced when $h = 1$],
)
