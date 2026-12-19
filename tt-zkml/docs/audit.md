# Soundness audit of the tt-zkml AIR

Scope: `tt-zkml/lib/tt-zkml/src/{air/*.rs, proof.rs, witness.rs}` over stwo (`starkware-libs/proving` rev `c87ea10`, Circle STARK over M31, constraint
framework, LogUp). Date: 2026-11-27. Two rounds:

* **Round 1** audited the AIR as first written (the "v3" with float quantization binding): findings F1 to F12.
* **Round 2** audited the code after the round-1 fixes, with a fresh independent reviewer: findings G1 to G6.
* **Round 3** audited the code after the round-2 fixes, with separate reviewers for the constraint algebra and for the verifier, and with a new
  exhaustive row-level check that uses the real constraint code as its oracle: no constraint finding; verifier findings H1 to H4 and low items.

Every finding of the three rounds is fixed and has a regression test, except the items listed as open in sections 3.2 and 3.3.

**Bottom line.** The first version was not sound: 7 distinct ways for a malicious prover to make `proof::verify` accept a false statement were found
(three of them critical) and all were confirmed by running forged proofs. The second round, on the fixed code, found two more critical ways (G1, G2), a
verifier crash on malformed proofs (G3) and a counting limit of LogUp (G4); the author's own second pass had missed G1 and G2. All are fixed. After the
fixes, neither round finds a further way to violate the statement, under the assumptions and limits listed in section 6. The third round found nothing in
the constraints (two independent derivations and an exhaustive row-level check agree), but it found that the verifier trusted the ENCODING of the proof:
field elements that are not reduced reach stwo's arithmetic, which is then not field arithmetic (H1, reported as a possible soundness break and fixed
without building the attack), and several sizes were not checked (H2 to H4). That every round found something serious is a reason for caution: this is
manual review plus independent adversarial review plus mutation testing plus randomized and exhaustive tests, **not** a machine-checked proof and not a
third-party audit (section 7).

> **After round 3 the statement changed: the model is a commitment.** The verifier no longer takes the weights; the model is a commitment (tree 0 of
> the proof, its root compared with the verifier's `ModelCommitment`), the constants of the statement moved to their own tree (tree 3, root recomputed by
> the verifier from the shapes and cached in a `VerifyingKey`), and the weight rows are pinned to the model tree by equality constraints instead of a
> lookup of public floats; the constraints also check that a committed triple is well formed (sign bit, significand limbs). The proof encoding became
> binary (bincode). Sections 1 to 8 describe the code as audited in rounds 1 to 3 (public weights); **section 9 is the audit of the commitment design
> (round 4).**

## 1. The statement

`verify(proof, inputs)` returns `Ok` only if, for the verifier's `inputs` (model layers with their ReLU flags, float weights, float input, dtype), the
prover's `proof.specs` (per layer: `m, k, n, relu, ko, kw, kx`) and the public `proof.output`:

1. `q_x0 = round_half_even(X * 2^kx)` and `q_w[l] = round_half_even(W_l * 2^kw_l)`, where `X`, `W_l` are the floats the device sees (rounded to bf16 first for
   a bf16 model) and `kx`, `kw_l` are the LARGEST exponents with `absmax * 2^k <= 127` (`k = 127`: the tensor is all zero);
2. `acc[l] = q_x[l] @ q_w[l]` exactly (int32);
3. `out[l] = relu?(requant(acc[l]))`, `requant` = `round_half_even(acc / 2^s)` for `ko = -s < 0`, `acc * 2^ko` for `0 <= ko <= 6`, `0` for `ko = 127`;
   `ko` is the LARGEST exponent with `max|acc| * 2^ko <= 127` (over the raw accumulators, also under a ReLU); `q_x[l+1] = out[l]`;
4. `proof.output == out[last]`.

The layers, activations and shapes come from the verifier's model, not from the proof (finding F7). The exponents come from the proof and are proven to be
the largest ones.

Not in the statement: zero knowledge (the float weights and input are public inputs of the verifier), and anything about how the device produced the trace
(the trace is untrusted; only the proof matters).

## 2. Method

1. **Manual review** by the author of every constraint, lookup and verifier check, with the explicit question "which quantities are integers, what are
   their bounds, can a field wrap-around (mod p = 2^31 - 1) or a free column change the meaning?".
2. **Independent adversarial review** by a separate reviewer that was given only the code and the statement (not the author's conclusions). It worked on a
   copy, built forged proofs by rewriting columns of an otherwise honest trace (a malicious prover is not bound by the honest trace generator), and
   reported only findings it confirmed with a running test that `verify` accepted. It had a negative control (the same forgery without column forging is
   rejected).
3. **Regression tests** (`lib/tt-zkml/tests/audit.rs`): every finding is a test in which a forged proof must not verify. The forgeries are written through
   a hook (`air::trace::HOOK`, exposed by the `forgery` cargo feature that `cargo test` enables) that rewrites the columns of a component.
4. **Mutation testing of the regression tests**: each fix was switched off in turn, and the matching test must then FAIL (the forgery is accepted). This
   showed that three tests (`f1`, `f5`, `f6`) were first vacuous (rejected for an unrelated reason) and they were rewritten, or accompanied by an
   isolated one (`f1b`), until the fix under test was the only thing rejecting the forgery. In round 2, `g1` and `g6` were first vacuous in the same way
   and were rewritten. Result: every fix below is covered by a test that fails without it (tables, section 3).
5. **Randomized forgery test** (`lib/tt-zkml/tests/forgery_fuzz.rs`, added after round 1): random networks, random forged witnesses and columns, tampered
   proofs and public inputs; it fails if `verify` accepts any statement other than the true one (which is unique for fixed public floats). Mutation testing
   of the fuzzer itself showed what it can and cannot find: it catches a removed matmul constraint within seconds, but not the subtle local constraints
   (tie handling, the bound limbs, the hit gating, the ReLU gadget), which only the targeted tests of item 3 cover. A clean fuzz run is breadth, not proof.

6. **Exhaustive row-level check** (`lib/tt-zkml/tests/row_exhaustive.rs`, added in round 3): the real `NetEval::evaluate` is run on single rows
   through a small `EvalAtRow` implementation, for every flag pattern a prover could choose and for interface values beyond every bound (all outputs,
   accumulators beyond the bound of each exponent, significands around every rounding boundary), and with single derived columns deviating from their
   forced value. A row is accepted if the real constraints vanish and its lookups are table values or the expected interface tuples; every accepted row
   must satisfy the row-level statement (rounding, bound on the raw value, "largest" flags only where true and never on padding rows), and every honest
   row must be accepted. Full run: about 180 million candidate rows. Mutation testing: with any one of 19 constraints or lookups removed (including every
   round-1 and round-2 fix that is a row-level property, and the ones the random fuzzer cannot find), a test fails. It does not cover properties of many
   rows together (exactly-one counters, multiplicities), which are LogUp arguments.

Round 1: both reviews found the same critical issues independently (F1 to F4); the independent reviewer found F5 to F7 and the transcript and robustness
points as well. Round 2: a new reviewer, given only the code and the statement and asked not to read this report or the audit tests before finishing its
own analysis, found G1 to G6; the author's parallel pass found none of them. Round 3: one reviewer for the constraint system (a hand derivation of
what every component forces, an independent brute-force model of the rows, edge-case completeness runs and consistent forgeries: no finding) and one
for the verifier. The first verifier reviewer was stopped by the platform's safeguards when it began to build a working forgery for H1, and its report
arrived truncated (H1 and H2 only; a further item it had announced is lost); a second reviewer then redid the verifier review as a validation review
(gaps shown by malformed inputs, no forgeries) and reported H3, H4 and the low items.

## 3. Findings

### 3.1 Round 1

Severity: critical = a false statement is accepted; high = accepted under a plausible adversary; medium/low = robustness or defense in depth.

| ID | Sev. | Where | Problem | Fix | Test (fails without the fix) |
|---|---|---|---|---|---|
| F1 | critical | Float tuple | The public float was bound through `sm = 2m + s` only; `(s, m)` and `(1-s, m + 2^30)` give the same `sm` (`1/2 = 2^30` in M31), so the sign and mantissa of a tiny float could be replaced: a zero weight became `-32`. | The tuple is `(tag, i, j, s, m, e')` (arity 6): `s`, `m`, `e'` are pinned as field elements to the public values. | `f1_*`, `f1b_*` (mutation M6) |
| F2 | critical | Tensor, shift 25 | `qa * 2^25` wraps (`64 * 2^25 = 2^31 = 1 mod p`): `r = m - 1` passes the nearest-rounding check, so ANY float whose scaled magnitude is below 0.5 (every zero weight, every tiny value) could be quantized to ±64. | Tiny floats (raw shift `>= 25`) take a branch that forces `qa = 0` (`c * qa = 0`); a normal shift is `<= 24`, so `qa * 2^sh <= 127 * 2^24 < p` never wraps. | `f2_*` (M5) |
| F3 | critical | Requant, left shift | `acc * 2^ko` wraps for `ko >= 4` (`acc = 2^25`, `ko = 6` gives `1`); nothing bounded `|acc|` for a left shift. | `Left` mode range checks the raw accumulator to `[-127, 127]`. | `f3_*` (M4) |
| F4 | high | Hit rows | The "largest accumulator/float" counter rows were not gated by the `real` flag; padding rows have free columns and could carry the one hit, so a smaller (not largest) exponent `ko`, `kw` or `kx` was accepted. | `(hp + hn) * (1 - real) = 0` and `h * (1 - real) = 0`. | `f4a_*` (M1), `f4b_*` (M2) |
| F5 | high | Requant, right shift | `out = ±127` with a positive remainder was accepted: `ko` one too large when `127 * 2^s < max|acc| < 127 * 2^s + 2^(s-1)`. | `-127 * 2^s <= acc <= 127 * 2^s` as two limb-checked non-negative numbers. | `f5_*` (M3) |
| F6 | high | Requant under ReLU | The negative raw accumulators were not bounded by the exponent (only the ReLU'd values were), though the device chooses `ko` over the raw values. | The same bound is on the raw `acc`. | `f6_*` (M3) |
| F7 | high | Verifier | `relu`, `m`, `k`, `n` of every layer were taken from the proof; a proof for another activation or another split of the same flat floats verified. | `PublicInputs` carries the layers; `verify` compares `(k, n, relu)` and derives `m`. | `f7_*` |
| F8 | medium | Transcript | The statement (exponents, activations, output, floats) and the claimed sums were not mixed into the Fiat-Shamir transcript; the exponents and ReLU flags are constants of the constraints and are in no committed tree. | The statement is mixed in first, the claimed sums before the interaction commitment. | `the_statement_and_the_claimed_sums_*` |
| F9 | low | Statement | `ko in 41..=127` all meant "all zero" (malleable, and `dequantized_output` reported the claimed exponent). | Only 127 is accepted. | `statements_are_canonical_*` |
| F10 | low | Verifier | Shapes and the number of layers from the proof were unbounded (memory DoS). | `MAX_LAYERS = 64`, tensors of at most `2^24` elements, `K <= 8192`. | same |
| F11 | low | Verifier | A float finite in f32 can round to infinity in bf16. | Finiteness is checked after the dtype's rounding. | same |
| F12 | info | PCS | The configuration was blowup 2, 70 queries, 10 bits of work: about 80 bits only under the conjectured FRI bound, about 45 bits under the proven bound. | Blowup 4, 64 queries, 16 bits of work: about 144 bits conjectured, about 80 bits under the proven (Johnson bound) analysis (an estimate: `64 * log2(1/sqrt(rate = 1/4)) + 16`). Cost: proving time about 1.4x. | (config) |

Other changes made for the fixes: the largest right shift is 20 (was 22) so that the bound check fits four 7-bit limbs; `K <= 8192` (the honest
accumulator then never exceeds `127 * 2^20`).

### 3.2 Round 2

| ID | Sev. | Where | Problem | Fix | Test (fails without the fix) |
|---|---|---|---|---|---|
| G1 | critical | Requant, left shift under ReLU | The round-1 fix F6 bounded the raw accumulator only in the right-shift mode. In the left-shift mode `out = max(acc, 0) * 2^ko` bounds only the non-negative part, and the range check of `acc` allows up to 127, so a negative accumulator in `[-127, -64]` let an exponent one too large through: `acc = [20, -100]`, true `ko = 0` and output `[20, 0]`, accepted `ko = 1` and output `[40, 0]`. | A column `sa = acc * 2^ko` of the RAW accumulator, range checked to `[-127, 127]` (no wrap: `|acc| <= 127` is still range checked). | `g1_*` |
| G2 | critical | Verifier, public output | The output range check was `v.abs() > 127`; in a release build `i32::MIN.abs()` wraps to `i32::MIN` and passes, and `i32::MIN` is `-1` in M31, so the tuple matched the circuit's `-1`: `proof.output` claimed `-2^31` where the network gives `-1` (and `dequantized_output` reported it). | `!(-127..=127).contains(v)`. | `g2_*` |
| G3 | high | Verifier, robustness | A structurally malformed stwo proof (inner vectors of the wrong length: sampled values of a column, decommitments, queried values) made the verifier panic inside stwo; a wrong number of mask values of an interaction column panicked during an unwinding, which aborts the process (`catch_unwind` cannot contain it). | `check_structure` compares every tree, every column's number of sampled values (from `Components::mask_points`), the decommitments and the queried values with the statement before stwo reads the proof; any remaining panic in stwo's verifier is caught and becomes a rejection. | `g3_*` (nine malformations) |
| G4 | medium | LogUp counting | LogUp proves equality of counts modulo p. The supported limits allowed statements with more than p range lookups in total (64 layers of large tensors: about `25 p`); a value outside the table used exactly p times would cancel and break every range check. Not exploited (it needs about `10^11` cells), but within the stated limits. | `check_lookup_budget`: the verifier and the prover refuse statements with p or more range lookups (rows times range lookups per row over all components, padding included). The other relations have far fewer uses per tuple. | `g4_*` |
| G5 | low | Verifier, robustness | `ko = i32::MIN` in a proof overflowed in `-ko` (a panic in a debug build). | `ko.unsigned_abs()`; the shift is then refused by `validate`. | `g5_*` |
| G6 | low | Verifier, public floats | A NaN rounds to `-0.0` in bf16 (`round_bf16`), and finiteness was checked only after the rounding, so a NaN input was accepted as `-0.0`. | Finiteness is checked before the rounding too (verifier and witness). | `g6_*` |

Not fixed (low, reported in round 2):

* The verifier recomputes the whole preprocessed commitment for every proof before the cheaper checks of the transcript; a garbage proof therefore
  costs a full recomputation. It is bounded by the verifier's own model (the statement's shapes must equal it). The structure checks now run first;
  caching the root per model would remove the rest.
* The CPU reference treats subnormal floats exactly. If the device flushes them to zero, the results differ only for scaler exponents near the
  upper limit (`k >= 126`). Not checked on hardware.

### 3.3 Round 3

Constraints (`air/kind.rs`, `air/trace.rs`, `air/spec.rs`): **no finding**. Checked by a reviewer's derivation and brute-force model, and by the
exhaustive row-level check of section 2, item 6. Two low completeness items: the exponent range `[-100, 127]` was narrower than necessary (now
`[-122, 127]`, which covers every finite f32), and a tensor of only tiny non-zero floats stays unprovable (known). One correction of this report: L1
justified the lookup budget by "the other relations are used less", which is false for the tensor relation (see L1 below for the right reason).

Verifier (`proof.rs`):

| ID | Sev. | Problem | Fix | Test |
|---|---|---|---|---|
| H1 | high, possibly critical (not demonstrated) | stwo deserializes `M31` as a raw `u32` and its `+`, `-` assume reduced operands (`partial_reduce(a + b)`); nothing rejected values in `[p, 2^32)`. In a release build such values are processed silently with arithmetic that is not field arithmetic (a wrap modulo 2^32 is an error of 2 modulo p); a debug build panics. The out-of-domain check is computed from `sampled_values` after its challenges are fixed and before those values enter the transcript, so the prover can choose the encoding `v` or `v + p` of each value knowing the challenges. The reviewer traced a path from this to a subset-sum over the encodings that would let an invalid trace pass that check; it was stopped before building it, and no forged proof was produced. | Every field element of a proof (claimed sums, sampled values, queried values, FRI witnesses, last-layer coefficients) must be below p, checked before any arithmetic. | `h1_*` |
| H2 | high (DoS) | `last_layer_poly.log_size` is read from the proof, is not covered by the transcript (only the coefficients are hashed), and is used by stwo as a loop bound and a shift amount: on an otherwise valid proof a large value makes the verifier allocate and loop. | `check_last_layer`: exactly `2^LOG_LAST_LAYER_DEGREE_BOUND` coefficients and the matching `log_size`. | `h2_*` |
| H3 | high (crash under `panic=abort`) | G3's structure check compared the lengths of the queried columns only with each other; stwo asserts that each has one value per distinct query position, a number that only the transcript gives. The panic was contained only by `catch_unwind`. | `query_counts` replays stwo's transcript steps on a copy of the channel and the verifier refuses other lengths itself. `catch_unwind` stays as a backstop only. | `h3_*` |
| H4 | high (DoS) / medium (malleability) | The verifier's memory followed the proof file, not the statement (an ignored JSON field of 46 MiB cost 780 MiB; larger files end in an out-of-memory abort); unknown fields, whitespace and other spellings were accepted; the `config` embedded in the proof was ignored (a proof "stating" 1 query verified). | A size limit derived from the statement before parsing; the bytes must be the canonical serialization (re-serialize and compare); the embedded parameters must equal the verifier's. | `h4_*` |

Low, fixed: `Proof::dequantized_output` panicked on an unverified proof with no layers; the FRI parameters were not in the transcript (now mixed in with
the statement, for version separation); the CLI divided by zero for a model with a zero-sized layer and joined an unchecked weights path (`load_model` now
refuses both); the security comment in `proof.rs` overstated the proven bound (corrected, section 6).

Open: the preprocessed root is recomputed for every proof (bounded by the verifier's own model; the limits allow large models); subnormal floats on the
device (section 3.2); stwo itself should reject unreduced field elements at deserialization and return errors instead of asserting (to be reported
upstream); building with `panic=abort` is not recommended, because stwo's remaining asserts are only caught, not excluded.

## 4. Why the fixed AIR is sound (the review)

Notation: p = 2^31 - 1; "integer" means the canonical representative in `[0, p)` or `(-p/2, p/2)` as the context says. A *limb decomposition* of a
column `v` is `v = sum_{t<4} l_t * 128^t` with every `l_t` looked up in the range table `[0, 254]`.

**L1 (lookups are multiset equality).** A LogUp relation with random challenges `(z, alpha)` drawn after the base commitment makes `sum use_i / (z - h(t_i))
= 0` over all components and the public part imply, except with probability about `N / 2^124` (QM31), that the multiset of used tuples equals the multiset of
yielded tuples with the multiplicities as field elements; this is equality of counts because no single tuple can be used p times: for the range relation
the total number of uses is below p (`check_lookup_budget`, G4); for the tensor, float and power-of-two relations the total can be larger (the tensor
relation is used `2K + 1` times per matmul row), but the index part of every tuple is a preprocessed constant or a constant of the constraint, so a wrong
value at one index can be used at most as often as that index occurs (`n`, `m`, or once; the hit counters at most once per row), far below p. Every component's claimed
sum is bound by the framework's cumulative-sum constraint (`cumsum_shift = claimed_sum / 2^log_size`, cyclic `[-1, 0]` mask), and the verifier requires
`sum(claimed) + public_sum = 0` for each relation (relations have separate challenges, and the check on the total forces per-relation cancellation).

**L2 (range table).** The table is the preprocessed column `0..=254` (and `254` again) with prover multiplicities; by L1 every looked-up value is in
`[0, 254]` as a field element. A column `v` looked up as `v + 127` is an integer in `[-127, 127]`.

**L3 (no wrap).** Four limbs sum to at most `254 * (1 + 128 + 128^2 + 128^3) = 536 870 910 < 2^29`. A limb-checked column is therefore an integer in
`[0, 2^29)`; if two such columns satisfy `a + b = c` (field) with `c < 2^29`, then `a + b = c` as integers (the sum is `< 2^30 < p`). This gives, e.g.,
`v1 + v2 = 2H - 2` with both non-negative, hence `v1, v2 in [0, 2H-2]`.

**L4 (public floats and the tensor quantization).** Each real tensor row consumes `(tag, i, j, s, m, e')` and the public side yields the verifier's value for
every `(i, j)`; by L1 the row's `s, m, e'` equal the public ones as field elements (`s` a bit, `m < 2^24`, `e' in [1, 254]`; `0 <= m` and `m < 2^24` are
therefore integers). Then:

* `raw = 150 - kexp - e'` is a small integer (`|raw| < 400`). With the bit `c`: `c = 0`: `sh = raw` and `diff = 24 - raw >= 0` (range checked), so
  `sh in [1, 24]` (the Pow2 table lookup excludes `sh <= 0`); `c = 1`: `sh = 25`, `diff = raw - 25 >= 0`, and `qa = 0`. `(sh, p2)` is a row of the Pow2 table, so
  `p2 = 2^sh` exactly.
* `qa` is range checked to `[0, 254]` and `g = 127 - qa` too, so `qa in [0, 127]` (integers). Then `qa * p2 <= 127 * 2^24 = 2 130 706 432 < p` for `c = 0` and
  `qa * p2 = 0` for `c = 1`: **no wrap**, so `r = m - qa * p2` is the exact integer.
* `|r| = H` (a tie, `H = 2^(sh-1)`) with `qa` even (`qa = 2 * half`, `half` range checked), or `|r| <= H - 1` by L3 on `v1 = H - 1 + r`, `v2 = H - 1 - r`. A tie
  cannot be reached for `c = 1` (`m < 2^24 = H`). So `qa = round_half_even(m / 2^sh)`; for `c = 1`, `m / 2^raw < 1/2` makes this `0`, the correct value.
  `q = (1 - 2s) * qa`, with the sign `s` pinned.
* `qa = 127` forces `r <= 0` (`z`, `g`, `ginv`, `rn` limbs: `z = 1` iff `g = 0`, then `-r` is a non-negative limb sum), i.e. `|float| * 2^k <= 127` exactly,
  not only `< 127.5`.
* Largest scaler: `h` is a bit, only on real rows, `hs = h * (20 - sh)` range checked forces `sh <= 20` when `h = 1`, and `hv = 2m - 127 * 2^sh - 1 >= 0`
  (`127 * 2^20 < 2^27`: no wrap); the counter `sum h` is checked to be exactly 1 by the public `-1`, so exactly one real element has `2m > 127 * 2^sh`, i.e.
  `|float| * 2^(k+1) > 127`. Together with the `<= 127` bound this makes `k` the largest exponent. An all-zero tensor (`k = 127`) is forced by `m = 0` on every
  real row, and a non-zero tensor cannot claim it.

**L5 (matmul).** `acc = sum x_k w_k` with `|x_k|, |w_k| <= 127` (they are the range-checked tensor entries, by the tuple lookups `(tag, i, k, x)` /
`(tag, k, j, w)`), `K <= 8192`, so `|acc| <= 127^2 * 8192 < 2^28 < p`: exact. The tensor tuples are used by the matmul rows exactly `n` (resp. `m`) times with
the entry's `(i, j)` in the tuple, so by L1 every row reads the committed entry, not a value of its own. The accumulator is yielded once to the requantization.

**L6 (requantization).** Rows consume `acc` from the matmul (L1), so `acc` is the exact matmul result.

* ReLU: `p` a bit, `ap = p * acc`, `ap` and `(p - 1) * acc` limb checked: `p = 1` gives `acc = ap >= 0`, `p = 0` gives `acc <= 0`, `ap = 0`; so `a' = max(acc, 0)`.
* Right shift `s in [1, 20]`: with `|out| <= 127` (range check), `rem = a' - out * 2^s` is an exact integer (`< 2^29 + 127 * 2^20`); then as in L4:
  `out = round_half_even(a' / 2^s)`, tie handled by evenness. `|acc| <= 127 * 2^s` on the RAW accumulator by `u1 = 127 * 2^s - acc >= 0`,
  `u2 = 127 * 2^s + acc >= 0` (limb checked; `u <= 254 * 2^20 < 2^29`), so `max|acc| * 2^ko <= 127` exactly (F5, F6).
* Left shift `ko in [0, 6]`: the raw `acc` is range checked to `[-127, 127]`, so `out = a' * 2^ko` and `sa = acc * 2^ko` cannot wrap (F3); `sa` is range checked,
  so `|acc| * 2^ko <= 127` holds for the RAW accumulator, also under a ReLU where `|out| <= 127` would bound only `max(acc, 0)` (G1).
* Zero mode: `acc = out = 0` on every row (`ko = 127` only).
* Largest exponent: exactly one real row has `|acc| >= T` where `T` is the smallest integer with `T * 2^(ko+1) > 127` (`hp`/`hn` bits, gated by `real`, `hv`
  limb checked, counted against the public `-1`); with the bound above, `ko` is the largest exponent (the device's `choose_ko`).

**L7 (links).** Each requantization yields `out` as the tensor `X_{l+1}` once per use by the next matmul (`n_{l+1}` times, a preprocessed constant); the last
layer's output is consumed by the public side, which computes the tuples from `proof.output`. So the matmul reads exactly the previous layer's output, and
the public output is the network's output.

**L8 (padding rows).** All fractions that are not self-balancing use `real` or `mult` preprocessed columns, which are zero on padding rows; the remaining
unconditional lookups (range checks, powers of two) are self-balancing (each use is counted in the table multiplicities). The hit counters are gated by
`real` (F4). Padding-row columns are otherwise free but constrained like any row, and no constraint of a padding row feeds a real one.

**L9a (the encoding of a proof).** A proof is accepted only in its canonical serialization, within a size bound that follows from the statement, with
every field element reduced, with the parameters of the verifier, with the last FRI layer of the size of the parameters, and with exactly one queried
value per query position (H1 to H4). stwo's arithmetic therefore only sees field elements, and its asserts on shapes are not reachable from a proof file
as far as the review found (a panic would still be a rejection).

**L9 (verifier).** The preprocessed root is recomputed from the verifier's statement (index columns, `real`, multiplicities, tables) and compared; the PCS
and FRI parameters are the verifier's, not read from the proof; the full structure of the stwo proof (trees, sampled values per column, decommitments,
queried values) is checked before stwo reads it, and a panic inside stwo is a rejection (G3); the statement and claimed sums are in the transcript before
the challenges they feed. Every integer of the statement is attacker-controlled: the checks on it avoid overflow (G2, G5), and the public floats must be
finite before and after the dtype's rounding (G6). Constraint degrees are at most 3, so the composition polynomial bound `log_size + 1` suffices
(the quotient has degree `< 2^(L+1)`).

## 5. Integer ranges (where wrap-around was possible)

| Quantity | Bound | Prime p = 2^31 - 1 | Why safe |
|---|---|---|---|
| `x`, `w` | `[-127, 127]` | | range checked |
| `acc` | `127^2 * 8192 < 2^28` | yes | `K <= 8192` |
| `m` (float significand) | `< 2^24` | | pinned to the public value |
| `qa * 2^sh` (quantization) | `<= 127 * 2^24 = 2.13e9` | `< p = 2.147e9` | `sh <= 24`, else `qa = 0` |
| `out * 2^s`, `s <= 20` (requant) | `<= 127 * 2^20 = 1.33e8` | yes | `MAX_SHIFT = 20` |
| `acc * 2^ko`, `ko <= 6` (requant) | `<= 127 * 64` | yes | `|acc| <= 127` is checked; `sa = acc * 2^ko` is range checked (G1) |
| range lookups of a statement | `< p` | yes | `check_lookup_budget` (G4) |
| `proof.output` entries (i32) | `[-127, 127]` | | checked without `abs()` (G2) |
| limb sums | `< 2^29` | yes | four limbs of at most 254 |
| `u1, u2 = 127 * 2^s -+ acc` | `< 254 * 2^20 + ...` | yes | `< 2^29` |
| `hv = 2m - 127 * 2^sh - 1` (`sh <= 20`) | `< 2^25` | yes | `sh <= 20` is forced when `h = 1` |
| `2m + s` | no longer used | | removed (F1) |

## 6. Assumptions and limits

* stwo's DEEP-ALI + FRI soundness holds with the verifier-chosen parameters (blowup 4, 118 queries since 2026-12-10, section 22; 16 bits of proof
  of work for the queries and 16 for the out-of-domain point), and the lifted-Merkle PCS binds columns of mixed sizes. Security estimates: the
  query phase has about 96 bits in the unique-decoding regime (`118 * log2(8/5) + 16`), which is the analysis the parameters are chosen for;
  about 252 bits under the conjectured capacity-level soundness of FRI, which is disputed. The terms that the queries do not change: the LogUp
  error at most about 2^-93 at the lookup budget, the DEEP error about 2^-97, and the commit phase, which under unique decoding is only
  estimated (about 2^-89 for an ordinary statement, section 22) and under the Johnson-bound analysis was about 2^-58 at the largest supported
  domain. With 64 queries, the setting of rounds 3 to 13, the query phase had about 59 bits under unique decoding and about 66 with a concrete
  proximity parameter. 128 proven bits are out of reach of a 124-bit field.
* The Fiat-Shamir transcript is Blake2s with the statement mixed in first.
* Supported ranges: `kx, kw in [-122, 127]` (every finite f32), a quantization shift of at least 1 for every non-zero float, `K <= 8192`, right shift of the requantization at most 20,
  at most 1024 layers (64 until 2026-12, sections 14.4 and 16), every tensor at most `2^24` elements, fewer than p range lookups in total (G4), finite public floats before and after the dtype's
  rounding. Statements outside these are refused (by the prover and by the verifier), not unsound.
* The proof is an integrity proof, not zero knowledge: the weights and the input are public inputs of the verifier. The output is public.
* `verify` must be given `PublicInputs` from a trusted source (the model the verifier cares about). Everything about the network's structure is taken from it.
* The device and its trace are not trusted; a trace that does not reproduce an honest execution simply cannot be proven.

## 7. What this audit is not

* Not a machine-checked proof: the arguments in section 4 are manual. The constraints were not modelled in a proof assistant or checked with a dedicated
  ZK-circuit analysis tool (for example an under-constraint solver).
* Round 3's H1 was fixed defensively: the attack the reviewer described was not built, so whether it was exploitable in practice is not established.
  The first verifier review of round 3 is incomplete (stopped, report truncated); the second covered the same scope as a validation review.
* Not an audit by a third party. Three rounds with independent reviewers plus a test suite is reasonable evidence, not a guarantee: the first version
  contained seven findings that passed all of its original tests, and the round-1 fixes still contained two critical ones (G1, G2) that the author's own
  second pass missed.
* stwo itself (the constraint framework, the prover and verifier, FRI and the PCS) was relied on, not audited.

Recommended next steps before any production use: an external review of `air/kind.rs` and `proof.rs`; running the randomized forgery test (now in
`tests/forgery_fuzz.rs`) for long runs in CI; running the mutation procedure below in CI so that the regression tests keep failing when a constraint is
removed; and a model of the constraints in an under-constraint checker. Lessons from round 2 for further changes: every bound must hold for the RAW value in
every mode (with and without ReLU), and every number in a proof is attacker-controlled, including its integer overflows.

## 8. Reproducing

```bash
cd tt-zkml
cargo test --release -p tt-zkml --lib                 # the unit tests
cargo test --release -p tt-zkml --test audit          # the forgeries and malformed proofs of all rounds (f*, g*, h*)
ROW_FULL=1 cargo test --release -p tt-zkml --test row_exhaustive   # the exhaustive row-level check, full domain (minutes)
cargo test --release -p tt-zkml --test forgery_fuzz   # the randomized forgery test (FUZZ_ITERS, FUZZ_SEED for longer runs)
cargo test --release -p tt-zkml --test proof          # the end-to-end test on a device
```

Mutation check of one fix (example, F4): in `src/air/kind.rs` delete the line
`eval.add_constraint((hp.clone() + hn.clone()) * (one - real));` and run `cargo test --release --test audit`: `f4a_*` must fail. The other mutations: delete
`eval.add_constraint(h.clone() * (one.clone() - real));` (`f4b`), the two `u1_limbs` / `u2_limbs` constraints (`f5`, `f6`), the `Use::Range` on `c.acc` in
the left-shift branch of `uses()` (`f3`), `eval.add_constraint(cl * qa.clone());` (`f2`), and pin `(s, m)` only through `2m + s` in the Float tuple (`f1b`).
Round 2: delete the `Use::Range` on `sa` and the `left_scaled` constraint (`g1`); use `v.abs() > spec::QMAX` for the output check in `proof.rs` (`g2`); remove
the `check_structure` call and the `catch_unwind` around `stwo_verify` (`g3`, the abort ends the test process); use `(-ko) as u32` in `LayerSpec::mode` and run
in a debug build (`g5`); check finiteness only after the rounding (`g6`).

## 9. Round 4: the model commitment

Scope: the commitment design described in the notice at the top (`proof.rs`: `ModelCommitment`, `VerifyingKey`, `verify` / `verify_with_key`, the five
trees; `air/kind.rs`: the constants tree, the equality and well-formedness constraints of `Tensor(W)`). Statement: `Ok` implies that there is one fixed
quantized model determined by the commitment (the committed triples read as `(-1)^s * m * 2^(e'-150)`, with the verifier's architecture) and that the
output is the quantized network of that model on the verifier's input, with the largest exponents.

Method: an independent reviewer (code and statement only; cheating prover and cheating committer played by editing prover-side code of a copy), the
author's pass, the exhaustive row-level check extended with rows that differ from the model and with malformed committed values (full domain: about 200
million candidate rows; mutation: removing the equality constraints, the sign-bit constraint or the significand limbs makes a test fail), and the
forgery fuzz (1,000 iterations on the final code, now failing also if any forged proof reaches the panic backstop).

**Result: no way was found to make an honest verifier (authentic commitment, self-built key) accept a false statement.**

| ID | Sev. | Problem | Fix | Test |
|---|---|---|---|---|
| C1 | medium | A `VerifyingKey` could be deserialized, and `verify_with_key` does not re-derive its `constants_root`: whoever supplies the key chooses the constants of the circuit. Confirmed by the reviewer: with a key whose root was replaced, a proof with two swapped index constants verified for an output the committed model does not give. | The key cannot be deserialized any more: it is built by `VerifyingKey::new` from the commitment (documented as trusted like the verifier itself). | (by construction) |
| C2 | medium | The Merkle `root` alone binds the values of the columns, not their meaning: the reviewer proved and verified different networks under one root (4x4, 2x8, 8x2, with and without ReLU; two layers swapped). Not a break while the verifier takes `layers` and `dtype` from the same trusted source as `root`; it is one if a model is identified by the root. | `ModelCommitment::id()`: a hash of the parameters, the dtype, the layers and the root; the CLI prints and names models by the id; the documentation says the whole struct is the commitment. | `a_model_commitment_depends_on_the_model_only` |
| C3 | low (a caught panic) | The model tree is smaller than the other trees, so several query positions fall on one leaf; stwo asserts that the repeated rows agree, and a tampered proof reached that assert (rejected only by `catch_unwind`). Found by the fuzzer and by the reviewer. | The verifier compares the repeated rows itself (`query_positions`). | `m3_*`; the fuzz fails on any backstop rejection |
| C4 | low | `verify` built the whole key before any cheap check of the proof. | The key is built only after every check that does not need it. | |
| C5 | low | `ModelCommitment::from_floats` accepted models for which no proof can exist (layers that do not chain, tensors of only tiny non-zero values). | Refused at commitment time. | `a_model_commitment_depends_on_the_model_only` |

Open, by reasoning only (the reviewer did not build it because it needs changes inside stwo's prover): in stwo's lifted commitment a column of a small
component is committed as its periodic repetition, but periodicity is enforced only for columns with two mask points (the LogUp cumulative sum). A
cheating committer could commit a small weight tensor as a non-periodic column, which amounts to several different float triples per element. The LogUp
cumulative sum is periodic and forces every such copy to the same quantized value, exponent and lookups, so the QUANTIZED model and the output stay
unique; the claim "one float model per commitment" then holds for the quantized weights, which is what the network computes with. The same property of
stwo applies to every small component's trace columns, with the same argument.

Verified by the reviewer: the root is the one of tree 0 of real proofs and is independent of batch size and input (1x1 tensors at batch 1, a model much
smaller and much larger than the trace, 64 layers); the committed triples are well-defined numbers with a unique quantization (`m <= 2^29 - 2`,
`qa * p2 < p`, the clamped branch forces `m < 2^24` so `q = 0` is the correct rounding, `e'` is confined to one integer range by the range checks of the
shift, non-normalized significands are accepted only with the right `q`); padding rows of the model tree cannot influence a real row or serve as the
"largest" element; the constants depend only on the shapes and their root does not depend on the tree's index; committing the constants after the lookup
challenges is sound because their root is pinned; the statement, the model root and the trace root precede the challenges; hostile commitments, keys
and proof files are errors, not panics.

Not hidden: each proof opens every model column at 64 points of the extended domain and one out-of-domain point (about 68 linear equations per column),
so a weight tensor of `2^a` rows is determined after about `2^a / 68` proofs of that model (any tensor of at most 64 rows after one proof), and fewer in
practice, because the trace repeats the same values. The commitment means "the verifier does not need the weights", not "the weights are secret".

## 10. The table activations (added after round 4; audited in round 5, section 11)

Sigmoid, tanh, swish, gelu and leaky ReLU were added as lookup tables on the requantized int8 value of a layer (`air/act.rs`, section 7 of
`lib/tt-zkml/docs/zk-circuits.pdf`). This section is the author's own description, written before any review; section 11 is the independent
review of it (round 5) and what it changed.

### 10.1 What changed in the circuit

| Piece | Change |
|---|---|
| `Requant(l)` with a table activation | one more column `t` (the last; all earlier columns and constraints are untouched, `out` holds the requantized value `r`); a lookup `Act(table, eidx, out, t)` with multiplicity 1 on every row, padding included; the tuple yielded to the next layer / the public output carries `t` instead of `out` |
| `ActTable` | new component, one per activation that depends on the exponent and one per leaky ReLU layer: constants `(e, r, T_e[r])` in the tree of constants for every exponent index, one trace column (multiplicity) |
| `Act` relation | new LogUp relation of arity 4, its own random elements |
| statement | the activation (and the bits of a leaky slope) of every layer is in the transcript (`tt-zkml proof v5`) and in `ModelCommitment::id` (`v2`); the verifier takes it from its commitment and compares it with the proof's bit for bit |
| exponent | `eidx` is a constant of the circuit computed from the public exponents: `e_l = e_in + kw + ko`, `e_in(0) = kx`, `e_out = 7` after sigmoid / tanh, clamped to the generated range `[-3, 15]` |

Nothing in the audited parts was edited except: `RqCols` gets the optional last column, the tuple a requantization yields reads `act` if present,
`range_lookups` also counts `Act` lookups, and the test hook now also reaches the table components (multiplicities can be tampered with in tests).

### 10.2 The argument

* `t = T[r]` for the right table: the tuple `(table, eidx, r, t)` has two constants. Only the `ActTable` with that id yields tuples with that first
  element, and its rows with that `eidx` are exactly `(r, T_eidx[r])` for `r` in `[-127, 127]` (the padding rows repeat a valid row). Multiplicities
  are free trace values but only scale valid tuples. The total number of `Act` uses is below `p` (counted in the lookup budget), so no tuple
  outside the table can cancel modulo `p`.
* `eidx` is the right one: it is not a witness. `kx`, `kw`, `ko` are in the statement and each is proven to be the largest exponent by the audited
  constraints (T19-T22 and R11-R16); the activations are the verifier's. A prover cannot move the exponent without breaking those.
* `r` is still the requantization: constraints R0-R16 are unchanged and apply to `out`.
* Zero mode: `a = out = 0`, and `T[0]` does not depend on the exponent (checked for every table), so the clamp of an exponent that is far out of
  range (`ko = 127`) is harmless.
* The tables themselves are trusted constants: generated with 400 digits (then by `tt-core/scripts/gen_activation_tables.py`; since 2026-12-16 by `tt-core/bin/gen_activation_tables` for the device and `tt-zkml/bin/gen-act-tables` for the circuit, see the note at the end), with an assertion that
  no entry is within `1e-60` of a rounding tie and that the tables are constant below `e = -3` and above `e = 15` (checked for `-40 <= e < 90`;
  beyond that it is an analytic argument: saturation on one side, `r * f(0) + o(1)` with a non-tie on the other, not a computation). Both copies
  (C++ and Rust) are tested against one checksum and against an independent evaluation of the formulas (long double / f64).

### 10.3 What was tested

* Device: `tt-core/tests/cpp/operations/network_execution/test_execute_network.cpp` (every activation, one to nine layers, widths 32 to 1088,
  f32 and bf16, zero tensors, every table of the exponent range and the clamping on both sides): the device output equals the host reference bit for
  bit. `tests/proof.rs`: device forward pass, witness, proof and verification for every activation on three network shapes and a mixed 6-layer network.
* Forged witnesses (`proof.rs` unit tests, `tests/audit.rs` N1-N4): an output that is not the table entry with everything after it recomputed
  honestly; the table of another exponent; of another activation; the activation skipped; a padding row that is not a table row; tampered
  multiplicities; a requantization exponent one off; the statement or the commitment with another activation or slope.
* `tests/forgery_fuzz.rs`: random networks now draw random activations, with four new consistent forging strategies for them.
* `tests/row_exhaustive.rs`: the real `NetEval::evaluate` on single rows with a table activation: every value of the activation column in
  `[-130, 130]` against requantized values around the honest one and at the edges (14.6 million candidate rows in the default domain, more with
  `ROW_FULL=1`; exactly the valid rows are accepted).
* Mutation: with the `Act` lookup removed, all four suites fail (unit, N1/N2, the row check, the fuzz); yielding `out` instead of `t`, a wrong
  exponent index and a wrong table row break the honest proofs.

### 10.4 Open

* (Closed by round 5: an independent review of the circuit and of the device kernel, and the argument for the tables outside `[-3, 15]`.)
* Accuracy is not a soundness matter but is worth knowing: the value in front of a table activation has 7 bits for the whole range of the
  accumulators. On random networks the mean error of the dequantized output against the float network was 0.5-4% of the output range, but single
  outputs of a three-layer tanh network were off by more than the range of the function.

## 11. Round 5: the table activations and the changes around them

Scope: commit `51563bf` against `2a0af33` (the table activations: device kernel, host code, C ABI, Python and Rust bindings, witness, circuit,
verifier). Method as in the earlier rounds: two independent reviewers (fresh agents that were given the code and the questions, not the author's
conclusions), one on the circuit and the verifier working on a private copy with mutation testing, one on the device kernel, the tables and the
bindings with its own host reference and the device; plus the author's own pass. The reviewers were told to try to break section 10.

### 11.1 Result

**No way was found to make the verifier accept a wrong activation output, and no device result differed from an independent reference.** One
false acceptance was confirmed, outside the circuit (R5-1). Everything found is fixed; the fixes are listed with their tests.

| Id | Severity | Finding | Fix | Test |
|---|---|---|---|---|
| R5-1 | medium, confirmed | A model commitment JSON written before the activations (`"relu": true`) was read without an error as a model with **no** activation: unknown fields were ignored and `activation` had a default. The Merkle root does not bind activations, so a proof of the same weights without the ReLU verified against the verifier's old commitment file. | `Layer` and `ModelCommitment` refuse unknown fields; `activation` has no default. (`model.json` keeps reading `"relu": true`, explicitly.) | `review_act::r3`, `proof::tests::a_model_commitment_depends_on_the_model_only` |
| R5-2 | low, confirmed | Python: `Layer(64, 64, "tanh")` set the third field `relu` to a true value and meant a ReLU. | a non-bool `relu` is a `TypeError` | `test_basic.py::test_table_activations` |
| R5-3 | low, confirmed from source | `execute_network` accepted a caller-made table bank of the right shape made for other activations or slopes (not reachable through `Model`, the C ABI, Python or Rust). | the bank carries its activations and slope bits; a mismatch is refused | `ExecuteNetwork.TableActivationsProgramCacheAndBank` |
| R5-4 | low, theoretical (never reproduced) | The pack RISC-V read bytes written by the packer without invalidating its (non-coherent, 4-line) L1 data cache, and its last table stores were not ordered against the push that releases the consumer. | `fence` after `tensix_sync`; the last word is read back | all device suites; no timing change measured |
| R5-5 | low, argued | `leaky_negative` underflowed (`150 - exp`) for slopes that are not valid (NaN, infinite, above 2^24): a panic in debug builds. Not reachable from `verify` (validation comes first), reachable through the public `Activation::table` / `apply` on the prover's side. | checked subtraction; an invalid slope has no table | `review_act::r5` |
| R5-6 | info | `-0.0` was a valid slope: the same function as `0.0` with another model id. | refused (Rust and C++) | `review_act::r5`, `spec::activation_tests` |
| R5-7 | info | `execute_network` built the bank before validating `x`; a stale comment said "at most 6 layers". | validated first; comment corrected | |

Test gaps found by mutation (the code was right, but a wrong version passed every test): the padding rows of an `ActTable` holding a non-table row
(a real hole if it were so); the activation lookup missing in Zero mode (caught only by the row check, by no proof-level test); `Act` lookups
missing from the lookup budget. Closed by `review_act::r6` and `r1`; each of the three mutants now fails a test.

### 11.2 What the reviewers established independently

Circuit and verifier:

* `t = T_eidx[out]` is enforced on every row in Zero, Left and Right mode, for intermediate layers and for the public output; another exponent,
  another activation, another layer's leaky table (ids `16 + layer` and `2..5` do not collide), a shared table at another layer's exponent with the
  multiplicities rebooked (`review_act::r2`), and the padding rows of a table give no usable tuple.
* The exponent index is pinned. `ko`, `kw`, `kx` are each unique for a given witness (the "largest" hit at one exponent contradicts the bound at its
  neighbours; 127 is forced exactly for an all-zero tensor), `spec::validate` leaves no second spelling, the arithmetic is in `i64`. Where the chain
  is meaningless (after an all-zero layer without a reset) every value is 0 and `T[0]` does not depend on the exponent.
* The `Act` relation has its own random elements; only `ActTable` yields into it; negative values are encoded the same way on both sides.
* The activation id and the slope bits are in the transcript, in the model id and in the verifier's comparison; no panic in `verify` for NaN,
  infinite, out-of-range or subnormal slopes; the bincode encoding is canonical; a slope survives its JSON spelling bit for bit (the author checked
  all 1,065,353,217 floats in `[0, 1]`).
* No regression for networks without table activations: every addition is guarded, `RqCols` indices and the order of the lookups are unchanged, the
  28 earlier audit tests pass, the constants still depend on the architecture and the batch only.
* 11 mutants of the new code: 9 killed by existing tests, 2 survived (now killed, see above).

Device, tables and bindings:

* About 190 forward passes on the device against the reviewer's own reference (its own tables from mpmath, its own quantizer and requantizer, an
  exact-rational leaky ReLU), comparing scalers, accumulators, output bytes and the exponent of the output: 0 mismatches. This covers 32 layers, both
  requantizer paths, output ring wrap, f32 and bf16, zero and subnormal and 1e±30 inputs (exponents from -99 to 526, clamped on both sides),
  per-layer weight scales that would expose a stale scaler read-back, six slopes on one cached program and two live models with different slopes.
* `tensix_sync()` after `tile_regs_release()` is sufficient to see the packer's bytes (from the LLK and the ISA documentation); the address
  computation, the table buffer and its polling, the program cache and the kernel globals are right.
* All 19,380 table entries recomputed independently by both reviewers (120 and 160 digits, other formulas): no mismatch; the closest approach to a
  rounding tie is 2.5e-6. The leaky ReLU in integers equals exact rational round-half-to-even for more than 80,000 slopes including ties, subnormals
  and one ulp below 1.
* Struct layouts and the ABI version agree between the C header, the Python ctypes structs and the Rust `repr(C)` structs.

The tables outside `[-3, 15]` (the exponent of an adversarial model can be anywhere in about `[-9000, 16000]`): checked numerically for
`-200 .. 329` and at `-300` and `-9000`, and it holds for every exponent by monotonicity. Below the range `|x|` only grows, each function moves monotonically
towards its limit (`128`, clamped to 127; `r`; `0`), and the value at `e = -3` already rounds to the limit. Above the range `x -> 0`: `128 s(x) -> 64`
and `128 tanh(x) -> 0` monotonically; swish and gelu are `r/2 + d` with `d` of a fixed sign (that of `r * x`, positive) decreasing to 0, so an odd `r`
never reaches its tie and the rounding at `e = 15` holds for every larger exponent.

### 11.3 Left open

* Theoretical only: the two orderings of R5-4 rest on the ISA text, not on a reproduction; they are now made explicit either way.
* Not reviewed: stwo itself; watcher / profiler builds of the kernel; more than one device or another core; NaN / infinite inputs with table
  activations on the device (the prover refuses non-finite floats); requantization components with more rows than a table (over 8192 rows) and
  networks near 64 layers were not exercised by the circuit reviewer (the limit is 584 since 2026-12 and 584 layers are proven in the device test, section 14.4).
* A C client compiled against the version 1 header gets no error unless it calls `ttzk_abi_version()` (Python and Rust check it).
* The host model of the C++ device tests takes its tables from the same header as the device; the independent check of the tables is the
  long-double / mpmath recomputation, not those tests.
* Accuracy (section 10.4) is unchanged: it is a property of the quantization, not of the proof.

## 12. The softmax (added after round 5; audited in round 6, section 13)

The softmax was added after the review of section 11. This section is the author's own description, written before any review; section 13 is the
independent review of it (round 6), which corrected two statements below (the list of mutation survivors and the stated bound).

### 12.1 What it is

A softmax layer works on each row of the batch, `r_0 .. r_{N-1}` (the requantized values, `N <= 1024`), in integers:
`m = max r_j`, `d_j = m - r_j`, `E_j = exp_table_e[d_j] = RNE(4096 * exp(-d_j * 2^-e))`, `S = sum E_j`,
`out_j = min(127, floor((256 E_j + S) / (2 S)))`; the output has the exponent 7. The table of exp is generated like the others (26 tables for
`e` in `[-4, 21]`, constant outside by the same monotonicity argument: a hard maximum below, the uniform distribution above).

| Piece | Change |
|---|---|
| device | the requantization of a softmax layer packs a whole band of the batch (the `Nt` tiles of 32 rows) before pushing; the pack RISC-V computes the rows in place (maximum, table, sum, one integer division per element); the output ring holds whole bands |
| `Requant(l)` of a softmax layer | unchanged constraints; it yields its values under the new tag `pre_l = 2^21 + l` (once each) instead of as the next layer's input |
| `Softmax(l)` | new component, one row per row of the batch, `2 + 15 N` columns: constraints S0-S7 and the lookups of section 8 of `zk-circuits.pdf` |
| `ActTable` | also holds the softmax's tables of exp (`(e, d, exp_table[d])`, id 7); `Use::Act` got the position offset of its key (127 or 0), used only for booking multiplicities |
| statement | activation id 7; `spec::validate` refuses a softmax layer with more than 1024 features |

### 12.2 The argument

* The values are the requantization's: the tuple `(pre_l, i, j, r_j)` is yielded only by `Requant(l)`, once per element, and its `out` column
  is range checked, so `r_j` is an int8 on a real row.
* `m` is the maximum: the lookup of `(d_j, E_j)` puts every `d_j = m - r_j` in `[0, 254]` (no wrap: both are small), so `m >= r_j`; `z_j d_j = 0` and
  `sum z_j = 1` give an element with `d_j = 0`. (The bit check of `z_j` is redundant.)
* `E_j` is the table entry of `d_j` at the exponent index of the layer, a circuit constant as in section 10; `S` is their sum, at least 4096 (the
  marked element) and at most `1024 * 4096 = 2^22` as an integer.
* The division holds in the integers: `256 E_j + S < 2^23`, `2 S q_j + rem_j < 2^30 + 2^23 < p` with `q_j = out_j + c_j <= 128` (range checks of
  `out_j` and `127 - out_j`, `c_j` a bit) and `0 <= rem_j <= 2S - 1` (both limb checked), so `q_j` is the unique quotient.
* `out_j = min(q_j, 127)`: `c_j` can only be set if `q_j = 128`, and `out_j <= 127` forces it then. Without the bit check a prover could write
  `out_j = 128 - c_j` for any `c_j` when the quotient is 128 (found by mutation, see below): the bit check is necessary.
* A padding row is the softmax of a row of zeros; it consumes and yields nothing.

### 12.3 What was tested

* Device against the host reference, bit for bit: 1 to 1024 classes, one to five bands of the batch, as the output and inside the network, after
  every other activation, both requantizer paths, every table of exp and the clamping on both sides, zeros, f32 and bf16.
* `tests/proof.rs`: device, witness, proof and verification for five softmax networks, with forged traces, proofs and activations.
* Unit tests: honest proofs for 1 to 40 classes, a clamped quotient, equal elements, an all-zero layer, every exponent; forged witnesses (a
  probability off by one in either direction, two probabilities of a row exchanged, the table of another exponent, a hard maximum, the uniform
  distribution, the activation skipped, other requantized values), each with the following layers recomputed honestly.
* `review_act::s1`, `s2`: every column of a softmax row moved by one on a real and on a padding row; a complete, consistent softmax row of other
  values than the requantization's.
* `row_exhaustive::softmax_rows`: the real constraint code on single rows of 2 and 3 features with every prover choice enumerated (12 million
  candidate rows by default; a larger domain of 180 million was run once; the full `ROW_FULL=1` domain, an estimated 2 billion, was not run): only softmax rows are accepted.
* The forgery fuzz draws softmax layers.
* Mutation, 17 mutants of the component: 15 killed. The two survivors are the redundant constraints named above (the bit check of `z_j`, the
  lower range check of `out_j`). (Round 6 found two more survivors with finer mutants: see R6-1.) Three mutants first survived because of gaps in the row test, not in the code (the bit check of `c_j`, the range
  checks of the two remainder limb groups: the test never tried a non-bit clamp value or a limb outside the table); the test was extended and
  kills them now.

### 12.4 Open

* (Closed by round 6: an independent review of the circuit and of the kernel pass.)
* The component is wide (15 columns and 12 lookups per class per row of the batch): 1024 classes at batch 64 give a 12.8 MB proof and about 3 s
  of proving for a 64-256-1024 network.
* The device pass costs about 65 microseconds per output tile (1024 values), dominated by the integer division on the RISC-V.
* Rounding: `out_j` is within about 1/128 of the softmax of the requantized values; the outputs of a row sum to 128 up to the rounding of each
  element (not exactly 128).

## 13. Round 6: the softmax

Scope: commit `5cf21c8` against `06c227e` (the softmax: device kernel pass, host code, bindings, witness, the `Softmax` component, verifier).
Method as in round 5: two independent reviewers given the code and the questions, not the author's conclusions, and told to break section 12. One
worked on the circuit and the verifier on a private copy (20 mutants, its own tests), one on the device with its own reference (its own tables,
quantizer and requantizer); plus the author's pass.

### 13.1 Result

**No soundness or completeness bug was found in the softmax circuit, its link to the requantization, the statement binding or the verifier, and no
device result differed from the independent reference** (about 990 forward passes over about 480 configurations). What was found is below; all of
it is fixed or documented.

| Id | Severity | Finding | Fix | Test |
|---|---|---|---|---|
| R6-1 | low, confirmed (test gap) | The range checks of the upper limbs of the two remainder groups were untested: with the check of the top limb of `rem` or of `rb` removed, the whole suite passed, and under that mutant a forged proof (an output off by one) verified. The row test only ever put an out-of-range value into limb 0. | the row test also puts the value into the last limb; the reviewer's proof-level tests adopted | `row_exhaustive::softmax_rows`, `audit_softmax::a11`, `a12` |
| R6-2 | low, confirmed (test gap) | Nine constraints and lookups of the component were guarded by the row test only: no prove-and-verify test noticed their removal, because the trace builder never writes a self-consistent forged row. `d = mx - r` was killed only incidentally. | `audit_softmax::a12`: one complete forged row per constraint, rejected by the real code (the reviewer showed each is accepted under exactly its own mutant, so every attack is real) | `audit_softmax::a12` |
| R6-3 | low, confirmed (prover side) | `softmax_row` summed in `u32` without bounding the row: 2^20 equal values sum to 2^32, wrap to 0 and divide by zero, a panic also in release builds, reachable from the witness builders before the specs are validated. The verifier never calls it. | a row wider than a softmax layer may be has no softmax | `audit_softmax::a13` |
| R6-4 | info | The 1024-feature limit has less than a factor of two of margin, and section 12 stated a looser bound than the exact one: the division holds in the integers while `257 S < p + 1`, i.e. `S < 8,355,968` (2039 features at a table scale of 4096). At that value a quotient of 128 is accepted for an element with `E = 0`. 2048 features, or a table scale of 2^13, would be silently unsound. | a compile-time assertion next to the constant | `spec.rs` |
| R6-5 | low, not reproduced | The byte-rewriting passes on the pack RISC-V ordered their stores against the push by reading back one word, which proves nothing about earlier stores if the load is forwarded from a store buffer (hardware semantics not verifiable from the sources). 500 repeated runs on cached programs: no mismatch. | a fence after the last store, in `apply` and in `softmax` | device suites |
| R6-6 | low, confirmed from source | Limits and ids were written in several places without a tie (1024 features twice in C++ and once in Rust; two C++ enums converted by a numeric cast; a table of shared bank positions sized exactly for the current kinds). | compile-time assertions in C++ | |
| R6-7 | info | A property of the definition: the output has 7 bits, so a probability below 1/256 is 0. A flat row of more than 256 features is all zeros; a lone maximum gives 127, not 128. Device, reference and circuit agree. | documented | |
| R6-8 | info | Section 12.3 said the two redundant constraints were the only mutation survivors; with finer mutants four survived (R6-1). The doc of `dequantized_output` omitted the softmax; stale comments. | corrected | |

### 13.2 What the reviewers established independently

Circuit and verifier:

* A real softmax row that satisfies the constraints and lookups is exactly the definition. `d` is a field value in `[0, 254]` with an int8 `r`, so a
  free `mx` cannot wrap; the maximum is forced, ties are harmless (either tied element may be marked, a non-maximum cannot); `S` is a sum of at most
  1024 entries of at most 4096; the clamp is airtight for nine `(out, c)` combinations including non-bit `c`; `rem` is in `[0, 2S - 1]`
  (`rem + rb = 2S - 1`, both below 2^29). A field-level sweep over every `E`, every `q` in `[-127, 128]` and 1,800 values of `S` up to 2^22 found no
  wrong acceptance.
* **Both redundancy claims of section 12 are true.** The bit check of `z_j`: under its removal 762 rows with non-bit selectors (2, -1, 1/2, 3) are
  accepted out of 12 million candidates, every one the honest softmax row with the true maximum. The lower range check of `out_j`: under its removal
  the accepted set is identical, including 1024-feature rows at `S = 2^22`. The second depends on the margin of R6-4 and on the division, the `rb`
  constraint, the limb checks and the range check of `g`: both checks stay in the code.
* Linking: `(pre_l, i, j, r)` is yielded once per real row by the layer's `Requant` only and consumed once per real softmax row; the tags are
  distinct for every layer; verified end to end for batches of 1, 3, 17 and 33, for 1 and 1024 features, softmax last, intermediate, twice in a row,
  and after a left-shift requantization.
* Padding rows may hold the softmax of any values (accepted, changes nothing); the same on a real row, or a padding row that is not a softmax row,
  is rejected. Another softmax layer's table of exp with the multiplicities rebooked is rejected.
* The exponent index is pinned: moving `ko`, `kw` or `kx` by one or two is rejected in the statement and for a prover that rebuilds everything
  consistently, on four networks including softmax after and before other resets.
* stwo imposes no limit on the number of lookup columns; the constraints have degree at most 2 and the lookup pairs 3, as in the audited components.
  An honest 1024-class statement verifies. More than 1024 features (1025 to 2^20) are refused by `verify`, `VerifyingKey::new` and the commitment
  without a panic.
* No regression: with the sources of the previous commit rebuilt, seven networks without a softmax give byte-identical proofs in both versions, and
  each version verifies the other's.
* 20 mutants: 16 killed by the author's suite, 2 are the redundant constraints, 2 were the gap of R6-1. After the fixes, 12 of them re-run on the
  final tree are killed at the row level and at the proof level (one, `d = mx - r`, at the proof level only).

Device:

* The packer's write address across several blocks that are not pushed, `reserve_back` of a band on every buffer, the output ring (a multiple of
  the band for every width, the writer's arithmetic and its assertion), and the padding of an intermediate softmax layer are right, from the LLK
  sources and on the device for every band width from 1 to 32 tiles.
* The pass itself: byte addressing, bounds of every read and write, the table as 16-bit entries across two faces, index range including the `-0`
  byte, no overflow and no division by zero, and a hardware divide instruction (no library call) in the compiled kernel.
* Exponent tracking and the bank layout match the definition: every table of exp and the clamping on both sides, 60 random mixes of all eight
  activations, 32 softmax layers sharing one set of tables.
* No measurable slowdown for networks without a softmax against the previous commit built separately.
* Both reviewers recomputed all 6,630 table entries independently (no mismatch; the closest rounding tie is 3e-5 away) and confirmed that the
  tables are constant for every exponent outside `[-4, 21]`; the integer softmax of a row equals exact rational arithmetic on thousands of rows.

### 13.3 Left open

* The hardware ordering of R6-5 rests on the documentation, not on a proof or a reproduction.
* Not reviewed: stwo itself; watcher, assert and profiler builds of the kernel; shapes that do not fit the L1 of this card; the full `ROW_FULL=1`
  domain of the row test; measured verifier cost on hostile statements; proving time and memory for 1024 classes at a large batch.
* The host model of the C++ device tests uses the same table and the same `softmax_row` as the device's bank; the independent checks are the
  reviewers' references and the recomputation of the tables, which are not part of the repository's tests.
* Cost is unchanged: 15 columns per class per row of the batch (a 1024-class softmax alone is a 12 MB proof), and about 70 ns per element on the
  device, one division each (a reciprocal per row would remove most of it).
  Done on 2026-12-04, after this round and not reviewed independently: the device computes the same bytes with a reciprocal per row and, from
  128 features on, one division per distinct value of a row (`softmax_band`; measured in `tt-core/benchmarks/softmax_riscv`, where every
  variant is compared with `softmax_row`). The definition and the circuit are unchanged; the device tests and the deep benchmark's checks pass.


## 14. Round 7: the multi-core execution

The grid of cores of `execute_network` (R x C: rows of the batch times columns of the output, a mailbox in L1 for the agreement on the scalers
and the exchange of the activations) was reviewed by three independent reviewers (kernels, host, device experiments), each given the code and
questions, not conclusions. Nothing of the circuit changed: the grid must give the bytes, accumulators and scalers of one core, and the statement
that is proven is the same.

### 14.1 Result

| id | where | finding | state |
| --- | --- | --- | --- |
| R7-1 | writer, mailbox | A slot of the mailbox was recognised by a tag made of the kind and the round only. The words an earlier grid program left in L1 (its own tags, or any data that looks like one) were taken as the answer of a peer: wrong scalers, silently wrong outputs. Reproduced before the fix: 15 of 20, 13 of 20 and 10 of 10 runs wrong in three constructions. | fixed: an 18-bit nonce per run in every tag (runtime argument, new for each run, also on a program-cache hit), and the slots are cleared at the end of the kernel |
| R7-2 | compute, both kernels | `wait_front` on the accumulator buffer compares with a 16-bit count of all pages ever pushed: no wait from the second layer on, and a hang once the count wraps (layer 256 with a 256-page buffer). | fixed: `rebase_front` before the sweeps of each layer |
| R7-3 | writer | A word was stored to L1 and sent over the NoC without reading it back; the poll of a slot did not invalidate the L1 cache; one transmit word was shared by all kinds. | fixed: read-back before the send, `invalidate_l1_cache()` in the poll, a transmit word per kind and bank |
| R7-4 | host | The grid the operation chooses was not part of the key of the program cache: the first choice for a shape was reused whatever a later call (or `ZKML_NETWORK_GRID`) would choose. | fixed: the grid is resolved before `launch` and is an attribute |
| R7-5 | host | Reading the scalers and accumulators back read the device once per layer and element. | fixed: `scaler_values()`, `acc_raw_all()`, one read |
| R7-6 | host | Weights in different memory types (L1 and DRAM) were accepted and addressed as one type. | fixed: refused |
| R7-7 | host | A grid from the environment or the attributes was not bounded (overflow in the products); `network_grid()` built a table bank as a side effect. | fixed: 1..16 each, or (0,0) for the choice of the operation; no side effect |
| R7-8 | compute, writer | The position in the output ring was reset at each layer: garbage after the ring wraps when the widths change (found by the deep benchmark, before the review). | fixed: the position is carried across layers |

### 14.2 The regression tests, and that they fail without the fix

* `AnEarlierGridRunDoesNotLeakIntoTheNext` (R7-1): with the nonce switched off, 25 of 25 runs wrong; with it, 0. The reviewers' three
  constructions and a fourth across processes (a new process and a new device after the first program): 0 wrong with the fix.
* `TwoHundredFiftySixLayersWithAWideLastLayer` (R7-2): without `rebase_front` the test does not return (killed after 240 s, board reset).
* `TheChosenGridIsPartOfTheCacheKey` (R7-4): fails without the two assignments.
* `GridWithChangingWidthsMatchesOneCore` (R7-8).

After the fixes: the 7 test binaries of the core, the 8 of the ABI, the Python tests and the Rust tests (with the device proofs) pass; the deep
benchmark's check is bit-exact (output, accumulators, scalers) for 200 layers on the grids 2x2, 4x2, 8x2 and 2x1 with relu, softmax, gelu and no
activation. The device reviewer ran about 3,000 grid runs against one core in isolation with no difference and no hang.

### 14.3 Left open

* Closed after the round: the writer popped the pages of the ring and of the accumulator after `noc_async_writes_flushed()` (requests
  sent), which rests on a convention of tt-metal. A stress test (`tt-core/benchmarks/noc_flush_stress`: overwrite the source right after
  the wait, read the destination back) found 0 wrong words in about 20 million iterations with "flushed", while its control (no wait) fails
  in every configuration of 4 KB and more; the two pops now wait for `noc_async_write_barrier()` (acknowledged) all the same, at a measured
  cost of at most 1 %. `mail_send` keeps "flushed": its source words are rewritten two rounds later, when the protocol guarantees that every
  peer has read the message (the barrier there costs 2.5 to 4.5 %).
* A grid is placed as a rectangle (a grid row in whole columns of cores) and needs `R * ceil(C / 10)` of the 11 columns of this card: 16 x 4
  or 6 x 16 are refused although the card has 110 cores and the code allows 16 rows. Measured after the round with another placement
  (`tt-core/benchmarks/nn_network_placement`): the refused grids were faster in one network of seven, by 7 %, and the rectangle is the
  fastest placement for the grids it holds (others 0 to 9 % slower), so the placement was left as it is.
* Measured after the round: the depth limit is 584 layers for every activation and grid (4094 run-time arguments per kernel, 7 per layer
  for the compute kernel), with 1.5 to 2 KB of the 70,688-byte kernel-config buffer left at that depth; `max_layers` is 584 and 584 layers
  were checked bit for bit against the CPU (`tt-core/docs/multicore.pdf`, "How deep a network can be"). What was written here before:
  the size of the kernel configuration (runtime arguments of a deep network on a large grid) is not checked against tt-metal's budget by this
  code; tt-metal fails at program creation.
* The mailbox nonce has 18 bits and protects against leftovers, not against an adversary: the device is trusted by the host, and the proof does
  not depend on the grid.
* The softmax checks of the deep benchmark compare outputs that are mostly zero for wide layers (a flat row of many classes); the accumulators
  and scalers are compared as well.
* Not reviewed: grids on other cards, harvested rows other than this card's, two programs on the device at once, watcher and profiler builds.

### 14.4 After the round: the depth limit of the prover

`MAX_LAYERS` was 64 (finding F10: a bound on what a verifier accepts) and is 584, the depth the device runs. It was not reviewed by an
independent reviewer; what was checked:

* Nothing in the constraints depends on the number of layers. The LogUp counts are bounded by `check_lookup_budget`, which counts rows and
  refuses a statement at the field size whatever its depth (G4). The other relations are bounded per index (section 4), not per layer.
* The tags stay distinct: `4 * l + 3 <= 2339 < 2^20`, the float counters `2^20 + tensor` with at most 585 tensors, the pre-activations
  `2^21 + l`; a leaky ReLU's table id is `16 + l`. `a8_tags_are_distinct` runs up to `MAX_LAYERS`.
* The sums of exponents are in `i64` (at most 584 terms of a few hundred each).
* Device test (`tests/proof.rs`): 584 layers of 32 x 64 / 64 x 32, batch 32, bf16, run on the device, proven and verified, with ReLU and with
  every activation in turn and a last softmax; 585 layers are refused by the device with an error. All other tests pass unchanged.

What changes for a verifier: the bound on a hostile statement is 9 times larger in the number of layers (the number of rows is still bounded
by the lookup budget and each tensor by `2^24` elements). And a deep proof is large: 83 MB for the 584-layer ReLU network above, 107 MB with
the activations (about 140 to 180 KB per layer for these small layers: every layer adds its own components and their openings), 10 to 11 s
to run, prove and verify.

## 15. Round 8: the split softmax on a grid

Until 2026-12-04 every core of a grid row computed the softmax of the complete rows. Now every core computes the softmax of its slice, and
the cores of a grid row agree on the largest value and on the sum of every row in two rounds through slots in L1 that the other cores write
(`multi_core_layout.hpp`, "The softmax"; `softmax_split` in `act_lut.hpp`; the writer forwards the values). The definition and the circuit
are unchanged. Three independent reviewers, given the code and questions: the kernels (reading, and an emulation of the kernel code on the
host), the host code, and experiments on the device from a private copy.

### 15.1 Result

No wrong result and no hang in a supported configuration. The device reviewer compared about 1,820 runs with an independent CPU
implementation, bit for bit (output, accumulators, scalers): 0 differences. What the round changed:

| id | where | finding | state |
| --- | --- | --- | --- |
| R8-1 | writer, slots | The tag of a slot was the last word of one NoC transfer, on the assumption that a transfer reaches L1 in order; the values and the tag are in different 16-byte words, and a slot above 16 KB is several transfers. Not reproduced (the reviewer moved the tag to the first word, also with injected delays: no difference), but nothing in tt-metal states the order. | fixed: the values first, the write barrier, then the last 16 bytes with the tag |
| R8-2 | tests | No test noticed the nonce being removed from the softmax tags. The reviewer constructed pairs of networks where the tag word of a slot of the second is where the first left the tag of a page it handed to its writer: with a constant nonce 12 of 60 runs wrong and a hang; unmutated 0 of 120. | test `AnEarlierSoftmaxGridRunDoesNotLeakIntoTheNext` (the reviewer's pairs); the writer also clears the tag of a page before it pops it |
| R8-3 | pack RISC-V | A row sum of 0 made `softmax_div` loop for ever. Not reachable with the generated tables (the largest value contributes 4096); reachable with a foreign table bank, and it is how a stale value shows as a hang. | fixed: a sum of 0 divides by 1 |
| R8-4 | host | Limits and comments were those of before the change: the compute kernel has 2 more arguments on a grid (4091 of 4094 at 584 layers), the predicate "the network has a softmax" and the index of the nonce existed twice. | fixed: one predicate in the plan, the indices in `network_layout.hpp`, a `static_assert` that ties `max_layers` to the argument layout |
| R8-5 | tests | Shapes no test reached: slices whose rows are all negative, slices of 3 and 6 tiles and three columns with fp32 input, 32 tile rows per core, a grid row of 16, a one-layer network, the cache hit of a softmax grid. | test `SoftmaxOnAGridEdgeShapes` |

### 15.2 What the reviewers established

* **Arithmetic.** `softmax_div` is exact (the reviewer's bounds: num < 2^23, 8192 <= 2S <= 2^23, the estimate is the quotient or one below);
  the kernel code compiled for the host with the cores as threads matched `softmax_row` on about 19,000 rows (C from 1 to 16, every table,
  rows of -0, of -127, lone maxima) under the address and undefined-behaviour sanitizers, and 6 * 10^8 divisions matched `/`.
* **Addresses and sizes.** Slots, scratch and pages do not overlap, are 64-byte aligned and agree between the three users, for 1 to 512
  tile rows per core and 1 to 16 columns (brute force on the host).
* **Protocol.** No deadlock and no slot rewritten before it is read, traced for a softmax first, in the middle, twice in a row and last,
  with one column and with one row. On the device: seven variants of an injected delay of 0.3 ms (writer or pack RISC-V; first, last or
  alternating column) gave 0 differences in 161 runs.
* **Run-time arguments and buffers** agree between host and kernels for general L, R, C; the program cache key covers what the new buffers
  depend on; both nonces are rewritten on a cache hit.
* **Limits.** 584 layers with softmax on grids up to all 110 cores, bf16 and fp32; 32 tile rows per core; rows of 16 cores; 1024 features.
  The smallest free part of the kernel-config buffer at 584 layers is about 3 KB (fp32, 11 x 10).

### 15.3 The guards, removed one at a time (device reviewer, before R8-1)

| removed | the tests | reading |
| --- | --- | --- |
| the nonce in the tags | pass (before R8-2) | needed: see R8-2 |
| the nonce and the clearing of the tags at the end | 3 tests fail | caught |
| the wait for "landed" | pass | needed: with a delayed writer 2 of 2 runs wrong and 3 hangs. No test has such a delay. |
| "push `c_done`, then softmax" swapped | hang | caught |
| the `done` message of a softmax layer | hang | caught |
| the tag in the last word (moved to the first) | pass, also with delays | not observable; replaced by R8-1 |
| the cache invalidations before the reads | pass | not observable on this hardware (as for the mailbox) |
| the read-backs before a push | pass | not observable |
| the barrier before a page is popped (flushed, or nothing) | pass | slack: two pages, a page is rewritten a round later |
| the barrier before `done`; `done` before the slice | pass, also with delays | implied by the order of the NoC from one core to another and by the next weight agreement |
| the requantized slice of a softmax layer sent to all cores | pass | not a guard: it saves traffic |
| arithmetic: the division without its correction, the reductions over C - 1 cores | fail or hang | caught |

### 15.4 Left open

* **Guards without a test.** The wait for "landed" (shown to be needed only with an injected delay), the two-part send of R8-1 (written
  after the reviewer's mutation runs: its regression set on the final code passed, 562 runs, but no mutation of it was tried), the cache
  invalidations and read-backs. They rest on the reasoning, as the same guards of the mailbox do.
* **The nonce alone.** `AnEarlierSoftmaxGridRunDoesNotLeakIntoTheNext` fails when the nonce is constant AND the pages are not cleared (10 of
  50 runs wrong); with either one it passes. The case only the nonce covers, a run that was cut off, has no test: the reviewer killed runs
  in the middle of a softmax layer 15 times and found no failure even with the nonce off.
* **Two grid columns and wide layers were slower than before; changed after the round (2026-12-05), not reviewed.** The softmax of a slice
  was three passes over its bytes; complete rows of 128 features or more had used a table of results per row. Measured by the reviewer
  against the previous commit, one softmax layer: 1024 features on two columns +27 to +31 %, 768 features on 4 x 2 +16 %. Since then a slice
  of 256 features and more uses the table as well, from counts of the byte values of every row that are kept in `c_smx` between the two
  rounds (`softmax_count_row`, `softmax_sum_of_counts`, `softmax_results_of_counts` in `act_lut.hpp`; `smx_counts` in the layout and the
  plan). Only the arithmetic of a core changed, not what the cores exchange. 128 x (512, 64, 1024) on 4 x 2: 697 us -> 459 us. Checked:
  bit-exact against the CPU on 15 networks with slices of 256 to 512 features (softmax last and in the middle, fp32, 584 layers), new cases
  in `SoftmaxOnAGridEdgeShapes` that fail under a mutation of the sum from the counts, all suites. The kernel-config buffer at 584 layers:
  1.4 KB left in the tightest case measured (fp32, 11 x 10), down from 3 KB.
* A host process that is killed during a run leaves the cores busy: the next device open fails until the board is reset. One follow-up run
  after such a kill hung instead (not reproduced, output not captured).
* The check of the output bytes is weak for a softmax of 512 features and more (the output is all zero or one-hot); wrong sums there show
  through the accumulators of later layers. The arithmetic mutations were caught at 64 to 256 features.
* Not done: the nonce after 262,143 launches or colliding across processes; a "landed" word faked by tensor data; watcher and profiler
  builds; two programs at once.

## 16. After round 8: packed arguments and 1024 layers (not reviewed)

Changes of 2026-12-05, after the rounds above, checked as described but not by an independent reviewer:

* **The softmax of a wide slice** (section 15.4).
* **The arguments of a layer of the compute kernels are two words instead of seven** (`layer_arg` in `network_layout.hpp`: the tile columns
  of the input and of the output in 12 bits each, three flags, the number of tables in 5 bits; and the first table). The host refuses a
  layer whose values do not fit the fields (`NetworkPlan::compute_args`). Checked: bit-exact against the CPU on one core and on grids.
* **`max_layers` and the prover's `MAX_LAYERS` are 1024** (584 before). The limit of the device is the kernel-config buffer of a core:
  found by running, the deepest network is 1126 layers in the tightest case (fp32, 11 x 10, every activation; 1127 is refused by tt-metal)
  and 1190 on one core; 1024 leaves about 2.4 KB. For the prover nothing depends on the number (section 14.4: the lookup budget counts rows,
  the tags are distinct up to it, which `a8_tags_are_distinct` runs; `4 * 1024 + 3 < 2^20`). Checked: 1024 layers bit-exact against the CPU
  on eight networks and grids; 1024 layers of 32 x 64 run on the device, proven and verified (146 MB with ReLU, 188 MB with every
  activation, 18 to 20 s); 1025 layers refused.
* A verifier's bound on a hostile statement is 16 times the 64 layers the audits of the circuit assumed (the rows are bounded by the
  lookup budget, each tensor by `2^24` elements). The dequantized output of the 1024-layer test network is inf (its float values leave the
  range of an f32); the test compares it bit for bit.

## 17. Round 9: bias, skip connections and 10-bit activations

The three additions after round 8 (the bias of a layer, `Kind::Bias`; skip connections, `Kind::Matmul { skip }`; activations of 10 bits,
`QWide`, `SmWide`, the wide tables) were reviewed on 2026-12-09 by three independent reviewers, one per addition, with the rule of the
earlier rounds: a finding counts only with a running test. The reviewers could not edit `src/`; the mutation testing was done
after the round (section 17.4). Their tests are `tests/r9_bias.rs` (12), `tests/r9_skip.rs` (11 with the one of section 17.4) and `tests/r9_wide.rs` (8).

### 17.1 Result

**No soundness finding and no verifier panic.** One completeness bug of the prover, fixed; five limits that are narrower than documented:
one fixed later (the all-zero input, section 17.6), four left as they are (every one is refused by prover and verifier, nothing false is accepted).

| Id | Severity | What | State |
|---|---|---|---|
| R9W-1 (= C3 of the skip review) | medium, completeness | An honest layer with 10-bit activations and the largest right shift, 18, had no proof: the bound check `1023 * 2^18 -+ acc` needs limbs up to about `2^29`, which the constraints allow (digits up to 254) and `spec.rs` counts on, but the witness generator wrote base-128 digits only (below `2^28`). Reached by K > 1032 at full scale, or by a skip connection with a shift of 17 or 18 at any K. Found by two reviewers independently. | Fixed: `limbs` in `air/trace.rs` writes digits up to 254. `r9w1_*` in `r9_wide.rs`, `c3_*` in `r9_skip.rs` (they failed before the fix). |
| C1, R9W-2 | low, completeness | A skip shift inside the documented `0..=20` can need a requantization shift above the maximum: with 10-bit activations a source at full scale and `d >= 19` (the largest right shift is 18), with 7 bits `d = 20` with `|a| = 127` and a dot product of the same sign. | Fixed on 2026-12-15 (section 24): the largest requantization shift is 22 (narrow) and 20 (wide). Every narrow run with `d <= 20` and every wide run with `d <= 19` has a proof; wide with `d = 20` and added values near 1023 is refused for good (the field). |
| R9-B2 | info, completeness | The margin "no honest layer needs a larger shift" does not count the bias: K at its maximum, everything saturated and a bias of `2^22` units needs shift 21 (7 bits) or 19 (10 bits). | Fixed on 2026-12-15 (section 24). |
| C2, R9-B3 | info, completeness | An all-zero input (`kx = 127`) had no proof when a layer had a bias or a skip connection behind it (and the device's host refused the run): the exponent of an all-zero tensor is the mark 127, and the chain of exponents was 127 off after it. The same for a layer whose weights or accumulators are all zero. | Fixed (section 17.6). |
| R9-B1 | low | A bias that rounds to exactly `±2^23` (a tie) is proven; the documented limit and the device's host check are `< 2^23`. The rounding is correct. | Fixed on 2026-12-15 (section 24): the bias row has the range check `qa <= 2^23 - 1`, and there is no witness. |

### 17.2 What the reviewers established

* **Bias.** Every column of a bias row is pinned (sign bit, limbs, the shift by the power-of-two lookup, `n2 - 1 - qa >= 0` keeps the
  rounding in the integers); the row equals the committed float of its row; padding rows yield nothing; `tag_b` is disjoint from the
  other tags; eight forgeries of what a matmul row reads (the next column's bias, another layer's, none, doubled, negated, off by one, one
  batch row different) are each rejected by the lookup alone; a layer without a bias cannot add one; the flag is in the model's id and the
  transcript. The `clamp(-1000, 1000)` of `layout` is never active on a proof: `validate` and `validate_exponents` run first, and about
  80 hostile rewrites of the exponents are refused without a panic.
* **Skip connections.** The added activation is element `(i, j)` of the right tensor: forgeries with consistent later layers (zeros, the
  next column, the next batch row, negated, off by one, another layer's output, the layer's own input, the value in front of a table
  activation or of a softmax, a fractional field element) are all rejected, for the sources tanh, softmax, ReLU and the input, with two
  readers of one source, at 7 and at 10 bits. The multiplicities are exactly the next layer's `n` plus the readers. The shift comes from
  the verifier's side: a proof built with the clamped shift for `d = -2` or `d = 27` is refused. Hostile sources (`s < -1`, `s >= l`, a
  width that does not match) are refused. Wrap-around: the worst sum of dot product, bias limbs and `1023 * 2^20` plus the bound on
  `|acc|` stays below p (about 3.7 million of margin).
* **10-bit activations.** `QWide` keeps the quantization of the input in the integers; the requantization bounds `out`, and in the left
  shifts `acc`, to 1023 by limb pairs; `K <= 2048` is enforced by the verifier before anything else; a wide layer cannot read a narrow
  table (one table per activation, built with the one width of the network); every entry of the wide tables is within 1023; in the wide
  softmax the sum is bounded by the constraints (at most 1024 looked-up entries of at most 4096) and the division stays in the integers.
  Other widths than 7 and 10, mixed widths and proofs for the other width are refused without a panic.

### 17.3 Test gaps found, and left open

* The bias and skip forgeries of `tests/residual.rs` break a row constraint, so they stop in the prover; before this round no whole-proof
  test had the bias lookup or the skip lookup as the only reason for a rejection (the `r9` files add those).
* `tests/forgery_fuzz.rs` generated no network with a bias, a skip connection or 10-bit activations. Closed after the round: it now draws
  them (about a third with 10 bits, more than half with a bias, about 40 % with a skip connection) and forges them too (a quantized
  bias or its float, the bias flag, the source of a skip connection with and without a consistent rest, the added activations taken
  from elsewhere, the other width; the same in the statement and in the verifier's model). 3,120 iterations with three seeds: no
  false statement accepted.
* `tests/row_exhaustive.rs` has its own limb helper (digits up to 254), which is why it accepted the honest rows that the prover could
  not build (R9W-1). Its bias rows use one exponent.
* The flag `bias` in the transcript is redundant with the comparison against the model: no test notices its removal.
* Not reviewed: the device side (that its exponents after sigmoid, tanh and softmax and for zero layers are those of `exponents()`, the
  bf16 rounding of the bias), `gen_activation_tables.py`, `modelfile.rs`; the cost of a verifier for 1024 layers with many skip connections (quadratic in the layers by reading, not measured).

### 17.4 Mutation testing (after the round)

`docs/mutation_r9.py` switches off or weakens, one at a time, 86 constraints, lookups and checks of the three additions (37 of the bias,
14 of the skip connections, 35 of the 10-bit activations: a polynomial constraint is multiplied by zero, a lookup is removed, a check of
the statement is disabled) and runs the whole-proof tests (`residual`, `wide`, `r9_bias`, `r9_skip`, `r9_wide`) and the row-level tests of
the component in `row_exhaustive`. A mutation is caught if a test fails. The table of all 86 is `docs/mutation_r9.txt`.

The first run found 20 mutations that no test noticed. Fourteen were closed with tests (below and section 17.5) and the run was repeated for them:

| | Mutations | Caught by a whole-proof test | Only by the row tests | By no test (first run) |
|---|---|---|---|---|
| Bias | 37 | 7 | 25 | 5 (8) |
| Skip connections | 14 | 14 | 0 | 0 (1) |
| 10-bit input | 13 | 3 | 10 | 0 (4) |
| 10-bit requantization | 10 | 3 | 7 | 0 (4) |
| 10-bit softmax | 8 | 4 | 4 | 0 (2) |
| 10-bit statement | 4 | 3 | 0 | 1 (1) |
| All | 86 | 34 | 46 | 6 (20) |

**What the first run found, and what was done.**

* **Twelve range checks that no test violated**: of the 10-bit input the limbs of `qa`, `g` and `half` and the lookup of `(sh2, n2)`; of
  the 10-bit requantization the limbs of `out`, of `half`, and in a left shift of `acc` and of the scaled `acc`; of the 10-bit softmax the
  limbs of `out` and the constraint that `out` is its limb pair; of the bias the limbs of `m` and of `qa`. The row tests wrote canonical
  limbs (or zeros) only, so no candidate row ever had a limb outside the table. `row_exhaustive` now (a) requires of a sample of the
  ACCEPTED rows of the requantization, tensor, bias and wide softmax tests that the row is refused when one of its limb groups is
  written another way with the same sum and a limb outside the table (`refuse_limbs_outside_the_table`; likewise a bound `n2` that is
  not `2^sh2`, and limbs of `out` that are another value), and asserts that every group was tried; and (b) runs the wide requantization
  and the wide input once more with a value that has no limbs written whole into one limb (`wide_rows_with_a_whole_value_in_one_limb`),
  with accumulators whose left shift passes the modulus. All twelve are caught now. Check (a) shows that the lookup is there, not that a
  wrong row needs it: the earlier softmax tests already offered raw `out` limbs and accepted no wrong row, so that range is implied
  by the division there.
* **The verifier's comparison of the skip sources with the model.** It is the only guard in one case, which no test had: two layers
  that exchange their sources (layers 2 and 3 adding layers 0 and 1, against 1 and 0). Every source is read as often as before, so the
  constants of the statement are the same, the weights are the same, and the proof of the exchanged network is an honest proof of
  another function. With the comparison in place it is refused; with it removed it verifies against the model.
  `a_proof_with_exchanged_skip_sources_is_not_a_proof_of_the_model` in `r9_skip.rs` (7 and 10 bits). No change of the verifier.

**The six that no test notices, left as they are.**

* Five constraints of the bias row, each derived to be redundant in section 17.5: that `m` is its limb sum, that `cl` and `e` are
  bits, and two details of the clamped shift. (The sixth of the group, that `qa` is its limb sum, is NOT redundant: section 17.5.)
* The width of the activations in the model's id: an equivalent mutation. A wide model also hashes a header of its own, and there are
  two widths only, so the ids differ without the number (`the_width_is_part_of_the_model_id` passes either way).

Also to know: 25 of the 37 bias mutations are caught by the row tests only. The forgeries of the whole-proof tests change a whole value
(a float, a quantized bias), which several constraints refuse together, so no single one is the only guard there.

### 17.5 The six bias constraints that were called redundant, derived

The work on the bias had set six constraints of the bias row aside as redundant, and the mutation run found no test for them. Each was
derived again from the other constraints. Notation of `BCols`: the committed float `(s, m, e')`, `raw = 150 - e' - kexp`, the shift `sh`
with `p2 = 2^sh` and `n2 = 2^(26 - sh)` from the power-of-two table (`sh` and `26 - sh` in `1 ..= 25`), `h = 2^(sh-1)`, the clamp flag
`cl`, the tie flag `e`, `r = m - qa * p2`. A group of four limbs in the range table sums to an integer in `[0, 2^29 - 2]`.

| Constraint | Result | Why |
|---|---|---|
| `qa = limb_sum(qal)` (B1) | **Needed.** | It is the only thing that makes `qa` non-negative: the bound `n2 - 1 - qa >= 0` bounds it from above only. Without it `qa = (m - r - p) / 2^sh` (about `-2^(31 - sh)`, with a small `r` that makes the division exact) satisfies `m = qa * 2^sh + r` in the field, the bound and the rounding constraints, and `q = qa (1 - 2 s)` is then a bias of about `-2^(31 - sh)`: a wrong value that the matmul adds. Confirmed on the real constraint code: with the constraint switched off the row test accepts `q = -402653184` for `m = 2^29 - 2`, `raw = 2`. By the derivation the same holds for honest significands from `sh = 3` on, and the requantization that follows does not refuse such an accumulator in every case. |
| `m = limb_sum(ml)` (B0) | Redundant for the rounding. | `m` is the committed column. Without the constraint it is any field element, but `r = m - qa * p2` with `0 <= qa < 2^(26 - sh)` and `|r| <= h` forces it to stand for the integer `qa * 2^sh + r`, in `(-2^24, 2^26 + 2^24)`, and `q` is the rounding of that integer. What the constraint adds is the shape of a committed float (`0 <= m < 2^29`); the set it leaves is the smaller one. |
| `cl` is a bit | Redundant. | For `cl` neither 0 nor 1, both branches bind: `sh = raw` and `sh = 25`, so `raw = 25`, and `diff = 24 - raw = -1` and `diff = raw - 25 = 0` at once. No row. |
| `(1 - cl)(diff - (24 - raw))` | Redundant for soundness. | It keeps `raw <= 24` in the branch without the clamp. Without it `raw = 25` is also possible there (`sh = raw` must be a row of the table, so not more), and that row is the correct rounding with a shift of 25. It only lets a non-normalized `m >= 2^24` be proven at `raw = 25`, where the clamped branch has no row for it. |
| `cl (sh - 25)` | Redundant for soundness. | In the clamped branch `qa = 0` and `raw >= 25`. With another `sh <= 25` the row needs `|m| <= 2^(sh-1)`, which is stricter than what makes the float round to 0 (`m <= 2^(raw-1)`): `q = 0` is still right. |
| `e` is a bit | Redundant. | For `e` neither 0 nor 1 the tie and the no-tie constraints all bind: `r = +-h`, and `h - 1 + r` and `h - 1 - r` both sums of limbs. One of the two is `-1`, which no limbs sum to. No row. |

The first row is the one result that changes something: the constraint was already in the circuit, so nothing was unsound, but no
test would have noticed its removal. `bias_rows_exhaustive` now offers negative magnitudes (`q` near `t - k 2^(31 - sh)` with
`qa` of the same sign), and the mutation is caught. The five redundant ones stay in the circuit as they are: they are cheap,
and two of them (`cl` and `e` are bits) are what a reader expects to find next to a flag.

### 17.6 After the round: an all-zero tensor in the chain of exponents

The scaler of a tensor that is all zero is `2^127` (`kx` and `kw` at 127, `ko = 127`): a mark, since every exponent fits a zero. It
was counted as it is in the chain of exponents (`e_out = e_in + kw + ko`, the accumulator at `e_in + kw`), so after an all-zero input,
or after a layer with all-zero weights or accumulators, every exponent was 127 (or 254) off. Nothing depended on it while the values
were zero and the next layers had no bias and no skip connection. With one, the bias had to be quantized at `2^(127 + kw)` and a skip
connection shifted by more than a hundred bits: the device's host refused the run, and the prover the statement (C2, R9-B3). A batch
of blank inputs is the case a user meets.

**The rule now:** in the chain, an exponent of 127 or more counts as 0 (`chain_exponent`). The statement is unchanged (the exponents
of a proof are the device's scalers, with the mark); what changes is what is derived from them: the exponent a bias is quantized at
(`acc_exponent`, the constant `kexp` of `Kind::Bias`), the shift of a skip connection (`skip_shift`), and the table a table activation
or a softmax is looked up in after an all-zero layer (`exponents`). The same rule in four places, which must agree: the pack RISC-V of
the device (`note_scaler`, `note_global_scaler` in `act_lut.hpp`), the host's checks (`Model::finish_into`), the C++ reference of the
tests, and `spec.rs` / `witness.rs`.

**Why it is sound.** The chain is computed by the verifier from the exponents of the statement, as before; a prover chooses nothing
new. The mark itself is still proven: `kx = 127` or `kw = 127` makes the tensor component force every value to zero, and `ko = 127` is
the mode in which every accumulator and output is zero. So the rule applies exactly where the tensor IS zero, and for a zero any
exponent is a true one: `0 = 0 * 2^-e`.

**What changes for existing statements:** only the ones with an all-zero tensor, and of those only what comes after it. Without a
bias or a skip connection the values are the same as before (a table activation of 0 is the same in every table of its kind, and a
softmax of equal values the same in every table of exp); the `output_exponent` of the trace is smaller by the 127s.

**Tested:** on the device against the CPU reference, at 7 and 10 bits, on one core and on a grid
(`ZeroTensorsBeforeABiasOrASkipConnection` in `test_execute_network.cpp`: a bias on the first layer and on every layer, a bias behind
two all-zero layers, skip connections from the input and over two layers, with table activations and a softmax); the two review tests
that showed the refusal now require the proof (`an_all_zero_input_of_a_layer_with_a_bias_is_proven` in `r9_bias.rs`,
`c2_an_all_zero_input_with_skip_connections_is_proven` in `r9_skip.rs`, each with a forged output that is refused); end to end through
the CLI on the card. All C++ device suites (51, 4 and 12 tests), the Rust suite, the C ABI and the Python tests pass. Reviewed and
mutation tested afterwards: section 17.7.

### 17.7 Round 10: the rule for an all-zero tensor, reviewed and mutation tested

One independent reviewer (2026-12-09), with the rule of the earlier rounds, no device and no edits of `src/`; its tests are
`tests/r10_zero.rs` (10). **No soundness finding, no verifier panic; the four places agree by reading.**

What the reviewer established: 127 is the only spelling of the mark (`validate` refuses `kx`, `kw` above 127 and `ko` in 41..126 and
above 127, so `>= 127` is `== 127` on every statement that reaches the constraints); the mark is still proven and is keyed on the raw
exponent, not on its value in the chain (`QCols`, `Mode::Zero`, the public sum); the mark and a real exponent 0 give the same derived
constants but are not interchangeable (977 rewritten statements refused, 12 forgeries proven again and refused by the verifier, for
`kx`, `kw` and `ko`, 7 and 10 bits, with a bias and a skip connection on the layer); `ko = 127` claimed where a bias or a skip
connection makes the accumulator non-zero is refused; the tables, the exponent of a bias and the shift of a skip connection come from
the statement alone; in the kernel the rule is applied once (`state.last` is only copied or added, the vector unit still has the real
scaler); the pool, the worker and the C ABI only copy the exponent of the output.

| Id | Severity | What | State |
|---|---|---|---|
| Z1 | low, completeness | A skip connection whose source is all zero is still held to a shift in `0..=20`, although a zero shifted by anything is zero: a network proven for an ordinary input can be refused for a blank one (`d = 21`). Host and prover refuse alike. | Fixed (section 19). |
| Z2 | info | After an all-zero input the bias of the first layer is quantized at the exponent of the weights alone: with weights of magnitude 100 a bias of 0.4 is proven as 0. A property of the rule. | Fixed on 2026-12-15 (section 25): an all-zero input has the nominal exponent of an input of the range [-1, 1). |
| Z3 | info | One kind of statement that the old chain accepted is refused now: accumulators that cancel (`ko = 127` alone), weights of about `2^54` and `2^66`, a skip from the input. Not a network anyone runs. | Open. |
| Z4 | info, not new | A tensor of tiny non-zero values (largest below `127 * 2^-127`) has the capped scaler `2^127` and is not zero. It could not be proven before and cannot now; the device runs it, and the exponent of its output is now 127 off. | Open. |
| Z5 | info, by reading | The host reads the exponent with `ilogb`, the device from the exponent field: they agree on `2^127` and on infinity, not on NaN, zero or subnormal scalers, which no run produces and the prover refuses. | Open. |

Seen while the device tests were extended, the open item of the skip connections again: a layer with all-zero weights has the
exponent of its input, so a skip connection to it from a source with a finer exponent has a negative shift and is refused (a residual
block whose last layer is zero).

**Device test gaps the reviewer named, closed:** no device test had all-zero weights with a bias, and no grid run an all-zero layer
other than the input. `ZeroTensorsBeforeABiasOrASkipConnection` and `tests/proof.rs` have both now (the latter end to end: the
device, the host, the witness from the trace, the proof; 12 cases of an all-zero input and 10 of all-zero weights).

**Mutation testing** (`docs/mutation_r10.py`, results `docs/mutation_r10.txt`): 21 mutations that remove or change the rule in one
spot: 9 in `spec.rs`, 4 in the simulation of `witness.rs`, 2 in the kernel, 2 in the constant the C++ sides share, 4 in the host. Each
ran the tests without a device (`pure`), the device against the C++ reference (`kernel`) and the end-to-end test on the card
(`device`), as far as they apply. **All 21 are caught.**

* The 13 Rust mutations are all caught without a device. The end-to-end test also catches the 8 that change what the verifier derives
  from a real run; it cannot see the 4 of the simulation (a device run does not use it) nor "the rule from 126 on" (no run has a real
  exponent of 126).
* The 8 C++ mutations are all caught by the end-to-end test. The test against the C++ reference catches the 3 that remove the rule
  in the kernel or in the shared constant; it cannot see the 4 of the host (it does not use the host's checks) nor "the mark counts
  as 1" in the shared constant, because the reference shares that constant with the kernel: only a test across the device and the
  prover pins the value 0. That is the reason the end-to-end cases were added.

## 18. Round 11: the device side of the bias, the skip connections and the 10-bit activations; the tables; the verifier's cost

Round 9 had reviewed the circuit side of the three additions and left three things open (section 17.3). They were done on 2026-12-09:
two independent reviewers (no edits of `src/`), and one measurement.

### 18.1 The device against the circuit

The prover rebuilds a run on the CPU from the device's trace and refuses it when an accumulator, a scaler or the output is not what the
circuit's arithmetic gives, so "the device is the circuit" is a test: run on the card, prove, verify. `tests/r11_device.rs` does that
(one program with `fn main`, as `tests/proof.rs`; about 4 minutes by default, `R11_NETWORKS`, `R11_SEED`, `R11_PARTS` for more).

**No run in which the device's value is not the circuit's.** The reviewer ran 1,222 device runs: 1,145 proved and verified with a
full proof, 77 refused, no mismatch, no hang. (Run again after the round: 670 runs by default, 625 proved, 45 refused, no mismatch.)

* By hand (622 runs): the bias at every kind of bf16 tie (even, odd, one ulp beside, rounding up to a power of two, negative, -0.0,
  subnormal), in bf16 and f32, with random weights, zero weights and a zero input; exact ties of its quantization; `2^23 - 1`;
  saturated inputs and weights at K = 256, 4096 (7 bits, shift 19) and 2048 (10 bits, shift 18); zero input, zero weights, both, in
  front of a bias, a skip connection, a tanh and a softmax; a skip shift of 0 to 21 after each of the eight activations; EVERY entry
  of every table (sigmoid, tanh, swish, gelu at every exponent and one beyond each end, five leaky slopes, 7 and 10 bits) with a
  second layer that reads the results through a skip connection; the softmax at every exponent of its table, and at 1024 features on
  one core and on grids.
* At random (300 networks, 600 runs): depths 1 to 8, widths 32 to 256, every activation, a bias on 135 of the first 150, a skip
  connection on 118, half with 10 bits and half bf16, each on one core and on a second grid (up to 4 x 4).
* By reading, pair by pair: the three bf16 roundings (tt-metal's, the host's, `round_bf16`) are one bit formula; the device reads the
  bias as the prover assumes (the fp32 word, or the bf16 half shifted by 16); `quantize_float_bits` is the same code on both sides;
  the exponent of the bias, the chain and the choice of the table, the shift of a skip connection, the start value of the
  accumulator, the requantization and the 10-bit softmax each match their Rust counterpart; the kernel of a grid has the order of
  the kernel of one core.

| Id | Severity | What | State |
|---|---|---|---|
| R11-D1 | low, usability | The host checks the bias and the shift of a skip connection after a run, but not the exponent of the requantization: a run that needs a right shift above 20 (18 with 10 bits) returns a trace without a message, and `prove` then refuses it (21 runs; the device's values in all of them are the simulation's). The device side of C1 / R9W-2. | Fixed (section 19). |
| R11-D2 | info, by reading | With 7 bits the host does not check K <= 8192 (the device's own limit is 66,560); in practice the memory of a core refuses such a layer first. | Open. |
| (R9-B1) | low | Seen on the device: a bias that rounds to exactly `2^23` is refused by the host and provable by the circuit. | Fixed on 2026-12-15 (section 24). |

Also seen: more than two saved sources of skip connections is refused with a raw `TT_FATAL` and a backtrace instead of a message; and
a comment of the kernel says the wide requantizer needs `k >= -20`, where the device is still right at `k = -21`.

Not covered: K = 8192 at 7 bits on the device (it does not fit a core; a shift of 20 was reached through skip connections only);
whether a forced grid was the one used (inferred); more than 8 layers with a bias or skip connections, batches above 128, grids above
4 x 4; the reader and writer kernels line by line.

### 18.2 The activation tables and their generator

**No wrong entry and no difference between the C++ and the Rust copy.** All 290,073 committed entries (19,380 + 6,630 of the 7-bit
tables, 204,700 + 59,363 of the 10-bit ones) equal an independent recomputation at 120 digits from the definitions, parsed from the
committed files themselves; `gen_activation_tables.py` reproduces the four files byte for byte; the checksums in the code are those of
the entries, on both sides. The generator works at 400 digits, and the entry closest to a rounding tie is `4e-8` away, so nothing
depends on the machine's floats (a plain double-precision generator gives the same 290,073 entries). The properties the circuit
relies on hold: every entry in range, `|T[r]| <= |r|` for swish and gelu, the table of exp starts at 4096 and does not increase, the
sum of a softmax row is at least 4096 and at most `2^22`. The leaky ReLU, computed at run time on both sides from the bits of the
slope: 7.3 million entries of 3,588 slopes against exact rationals, no difference, the same hash in C++ and Rust.
`tests/r11_tables.rs` (3 tests) keeps the comparison of the compiled Rust tables with the C++ headers.

Small things, none of them a number: the script opens its files without a fixed encoding and line ending (it fails in a C locale on
the copyright sign); its comment on the range it checks holds for the 7-bit tables only; one comment on the softmax bound is true for
7 bits only; some neighbouring tables are identical; the gelu is the tanh approximation, as documented (one unit from the exact form
in 6 of 4,845 narrow and 326 of 51,175 wide entries). The recomputation is in `/localdev/ctr-dradakovic/r11_tables_scratch/`, not in
the repository.

### 18.3 The cost of a verifier for many layers with skip connections

`skip_shift` and `acc_exponent` walk the chain of exponents from the first layer, and the verifier calls them for every layer:
quadratic in the layers. Measured (`examples/verifier_cost.rs`: layers of 8 features with tanh, one row, a bias and a skip
connection on every layer):

| Layers | The chain for all layers | Verification with a key | Share |
|---|---|---|---|
| 64 | 0.014 ms | 39 ms | 0.04 % |
| 128 | 0.058 ms | 79 ms | 0.07 % |
| 256 | 0.25 ms | 159 ms | 0.16 % |
| 512 | 0.86 ms | 386 ms | 0.22 % |
| 1024 | 3.4 ms | 834 ms | 0.41 % |

Quadratic as read (four times per doubling), and of no weight: at the largest statement the verifier accepts, 1024 layers, it is
3.4 ms, and the verifier does it twice (the check of the exponents, then the layout). The verification as a whole is linear in the
layers; a bias and a skip connection on every layer about double it (their components). Left as it is.

## 19. Round 12: a skip connection from an all-zero source, and the host's check of the requantization

Two of the open limits, closed on 2026-12-09. Not reviewed by an independent reviewer; mutation tested as described.

### 19.1 A source that is all zero is added with the shift 0 (Z1)

The shift of a skip connection is the exponent of the accumulator minus the exponent of the source, and must be in `0..=20`. For a
source that is all zero the difference says nothing: `0 * 2^d` is the same for every `d`, and the exponent of such a tensor in the
chain is a convention (section 17.6). Held to the range all the same, a network that is proven for an ordinary input was refused for
a blank one.

**The rule now** (`source_is_zero`, `skip_shift` in `spec.rs`): a source that the statement MARKS as all zero is added with the shift
0. Marked means: the input of the network with `kx = 127`; or a layer whose requantization is in the zero mode (`ko = 127`) and whose
activation maps 0 to 0, which all do but the sigmoid (its output is then 1/2 everywhere) and the softmax (a uniform row). A source
that is zero without the mark (a ReLU of negative values only) has a real exponent and keeps the rule of the range.

**Why it is sound.** The verifier derives the shift from the statement, as before. The mark is proven: with `kx = 127` the tensor
component forces every value of the input to zero, and in the zero mode every accumulator and requantized value of the layer is
zero, after which a table activation is the lookup of `T[0] = 0`. The matmul row reads the added value from that tensor by its
lookup, so it is 0, and `acc = dot + b + 0 * 2^d` holds for every `d`: the constant 0 is one true choice. A statement that claims
the mark for a source that is not zero is refused as it always was (`the_mark_of_a_source_cannot_be_claimed_for_the_shift`).

**Where.** `spec.rs`; the host's check after a run (`Model::finish_into`); the C++ reference of the device tests. The device needs
no change: it shifts by the clamped difference of the exponents and adds zeros.

### 19.2 The host refuses a requantization shift above the largest (R11-D1)

`Model::finish_into` checked the bias and the shift of a skip connection of a run, not the exponent of its requantization: a run
whose accumulators need a right shift above 20 (18 with 10-bit activations: `max_requant_shift`) came back without a word and only
the prover refused it. It is refused now by the host, with the layer and the shift it would need. Nothing changes in what can be
proven.

### 19.3 Tested

* `r10_zero.rs`: the test that showed Z1 now requires the proof of the blank input for 24 scales of the weights (and that an ordinary
  input with a shift out of the range is still refused), a layer as the source under tanh, ReLU and gelu (shift 0) and under a
  sigmoid (not marked); the claim of the mark for a source that is not zero is refused, as a rewritten statement and as a witness.
  The reviewer's own derivation of the shift in that file was extended by the rule, with a check that a marked source is zero.
* On the card, end to end (`tests/proof.rs`, 7 and 10 bits): a network whose skip from the input needs a shift far above 20 is refused
  by the host for an ordinary input and runs and is proven for a blank one; a run that needs a requantization shift of 21 is refused
  by the host with the message. `r11_device.rs`: its 21 runs that were "refused by the prover only" are refused by the host now (670
  runs, 625 proved, 45 refused, no mismatch).
* Mutations of the rule in `spec.rs`, each caught by a test without a device: no rule; every source counts as zero; the input counts
  as zero whatever its exponent; a layer counts as zero whatever its mode; a zero layer under a sigmoid or a softmax counts as zero.
  (The second to the fourth would be unsound. `a_statement_with_a_shift_out_of_range_is_refused_not_clamped` and
  `a_fractional_field_element_as_the_added_activation_is_rejected` of round 9 are among the tests that catch them.) The two changes of
  the host were not mutated: each is shown by a device case that fails without it.
* All suites: the C++ device suites (51, 4, 12), the C ABI (5), Python (12), the Rust suite with the three device programs.

## 20. Round 13: a skip connection whose source is finer than the accumulator is rounded

A skip connection adds `a * 2^d`, with `d` the exponent of the accumulator minus the exponent of the source. A negative `d` (the
source is finer than the accumulator: large weights, a source of much smaller values than the layer's input, a layer with all-zero
weights) was refused by the host and by the prover. Since 2026-12-10 the added values are rounded to the accumulator's exponent:

    acc = x @ w + b + RNE(a / 2^s),   s = min(-d, 11)

round half to even (of the magnitude, the sign kept). Beyond 11 bits every activation (at most 1023) rounds to 0, so the shift is
capped there and every negative `d` is supported. A shift above 20 is refused as before. Not reviewed by an independent reviewer;
mutation tested (20.4).

### 20.1 The circuit

A matmul row of a layer whose skip connection has a negative shift has 13 more columns (`SrCols`): the activation `a`, read from the
source tensor by the row's lookup (where a row with `d >= 0` reads the value it adds), and the witness of the rounding of the
column `ar` it adds:

* `ar + Q` and `Q - ar` are limb pairs in the range table (`Q` the largest activation): `ar` is in a range in which `ar * 2^s` is far
  below the modulus, so `rem = a - ar * 2^s` is an integer;
* no tie: `2^(s-1) - 1 + rem` and `2^(s-1) - 1 - rem` are limb pairs, so `|rem| <= 2^(s-1) - 1`;
* a tie (`e = 1`): `rem = +-2^(s-1)` and `ar = 2 hf`, with `hf + Q` a limb pair: `ar` is even.

`a` is an integer in `[-Q, Q]` (the source tensor), so `ar` is the one value `RNE(a / 2^s)`. The shift is the verifier's, from the
exponents of the statement, as the shift of every skip connection.

**Not a component of its own.** The first version was one (`SkipRound`, with the rounded values on their way to the matmul under a
tag), and no honest proof verified: the constants of a statement, and with them a verifier's key, are a function of the
architecture alone (`shape_specs` has placeholder exponents), and a component that exists for some exponents only changes the tree of
the constants. What depends on the exponents of a run may add columns to the trace of a component (as the modes of the
requantization do), never a component or a constant. A matmul row has the constants the rounding needs whatever the shift is.

### 20.2 The device

`acc_init_round_body` (layer_sfpu.hpp) writes the start value of the accumulator with the vector unit:
`q = (m + 2^(s-1) - 1 + (floor(m / 2^s) & 1)) >> s` on the magnitude, and the sign only if `q != 0`. Tried first in
`benchmarks/acc_init` (modes 6 and 7): every value from -1023 to 1023 as a start value, every shift from 1 to 11, both tile formats,
both signs, with the matmul on top: 110 runs, no wrong accumulator. The pack RISC-V sends the shift signed, clamped to `-11 .. 20`
(`skip_shift_to_math`); the host refuses a shift above 20 only; `skip_round` in network_layout.hpp is the function of the reference.
The kernels grew by the two instantiations of the body; the tests of the depth limits (`SkipConnectionLimits`, 1024 layers) pass
unchanged.

### 20.3 Tested

* **Rows, exhaustive** (`skip_round_rows_exhaustive`): both widths, every shift 1 to 11, EVERY activation of the range and three
  beyond each end, candidates for the rounded value around the true one, at the ends of the range and where `ar * 2^s` passes the
  modulus, every tie flag (also values that are not bits), deviations of `hf`, an accumulator that is not the rounded value, the limb
  groups with a whole value in one limb, and rewritten with a limb outside the table: an accepted real row adds `RNE(a / 2^s)` and
  reads `a` once; every honest row is accepted.
* **Whole proofs** (`residual.rs`): the accumulators are `x @ w + RNE(a / 2^s)`; six other roundings (the floor, the truncation, half
  away from zero, the activation unrounded, nothing added, one more) with everything after them derived consistently have no proof that
  verifies; the statement with another exponent of the weights (another shift, also one that is not negative) is refused. The
  randomized forgery test draws networks with negative shifts (it used to draw them again).
* **The device against the reference** (`SkipConnectionsFinerThanTheAccumulator`): weights scaled by `2^8` to `2^22` (shifts from
  about -1 to far below -11), the input, a saved earlier layer and the layer's own input as the source, with a bias, table activations
  and a softmax around, 7 and 10 bits, f32 and bf16, one core and grids.
* **End to end on the card** (`tests/proof.rs`): shifts -2, -3, -4, -6, -7, -8 and -16, 7 and 10 bits, the device's run proven and
  verified, forged traces and another output refused, not a proof of the model without the skip connection.
* Three tests that showed the refusal of a negative shift now require the proof (`unsupported_executions_are_refused`, Z3 of
  `r10_zero.rs`, the reviewer's derivation of the shift).

### 20.4 Mutation testing

`docs/mutation_r13.py`, results `docs/mutation_r13.txt`: 32 mutations, each run against the tests without a device (`pure`, with the
row tests of the matmul), the device against the C++ reference (`kernel`) and the end-to-end test on the card (`device`), as far as
they apply.

| | Mutations | Caught | Not caught |
|---|---|---|---|
| The circuit: the constraints and lookups of the rounding | 17 | 14 | 3 |
| The prover's arithmetic (`skip_round`, the range of the shift, `accumulate`) | 5 | 5 | 0 |
| The device (the vector code, what the pack RISC-V sends) | 7 | 7 | 0 |
| The function the C++ sides share, the host's checks | 3 | 3 | 0 |
| All | 32 | 29 | 3 |

The three that no test notices are single constraints that the others imply:

* **`ar + Q` is its limb pair, and `Q - ar` is its limb pair, each alone.** One of the two is enough: a limb pair is below `2^15`, so
  either one puts `ar` within `2^15` of the range, while a value that would make `ar * 2^s` pass the modulus is at least `2^20` away
  (`s <= 11`). The other bound then follows from the rounding. **Together they are needed:** with both switched off the row test
  accepts `ar = 1073741759` for `a = -129` at shift 1.
* **The tie flag is a bit.** With a flag that is neither 0 nor 1 the constraints of the tie and of no tie all bind: `rem = +-2^(s-1)`
  and both `2^(s-1) - 1 +- rem` limb pairs, of which one is `-1`: no row. (The same argument as for the bias, section 17.5.)

What the groups can and cannot see: the mutations of the vector code are all caught by the device test against the reference AND by
the end-to-end test, also "the sign on a rounded zero" (a minus zero as a start value is not harmless). The reference shares
`skip_round` with the host, so a floor in that function is seen by the test against the reference (the device still rounds) and not
by the end-to-end test, which does not use it. The two mutations of the host's check are seen by the end-to-end test only.

### 20.5 What this closes, and what is left

Closed: the open item "a negative shift is refused, not rounded" of the work on the skip connections, Z3 (section 17.7), and the case
seen in round 10 (a layer with all-zero weights and a skip connection from a finer source: a residual block whose last layer is
zero). Left: a shift above 20 is refused (C1, R9W-2); the rounding costs at most half a unit of the accumulator per added value,
which is below what the requantization of the layer discards in every case but a left shift.

## 21. Cleanups after round 13

Five small things that the rounds above had left (2026-12-10). No independent review.

* **Three constraints that the others imply are gone**: in the bias row that `cl` and that `e` are bits, in the rounding of a skip
  connection that the tie flag is a bit (sections 17.5 and 20.4: a flag that is neither 0 nor 1 makes both branches bind, and then
  there is no row). A comment stands where each was. The row tests offer such flags (2, -1 and 2 at once) and accept none of them, as
  before. The three other constraints of the bias row that section 17.5 calls redundant for soundness (`m` is its limb sum, and the
  two details of the clamped shift) STAY: without them other malformed or non-normalized committed floats would have a row, which is
  not a change for a cleanup. `mutation_r13.py` has the tie flag's mutation no more.
* **`gen_activation_tables.py` writes its four files with a fixed encoding and line ending** (finding T1 of section 18.2). Run in a
  plain C locale, where it failed on the copyright sign: the four table files are byte for byte the committed ones.
* **A model that needs a third saved output for its skip connections is refused when it is made**, with a message that names the
  outputs (`Model`'s constructor; it reached an internal assertion of the operation, with a backtrace, at the first forward pass).
  `SkipConnectionsNeedAtMostTwoSavedOutputs` in `test_model_api.cpp`.
* **The device against the circuit, for what round 11 had left out** (section 18.1): `tests/r11_device.rs` has a part `large` with
  three more kinds of random networks: 9 to 40 layers with a bias and skip connections, batches of 256 to 512 rows, and 8 tile rows
  and columns everywhere on grids above 4 x 4 (up to 8 x 8). Run with 12 networks of each kind: 72 runs, 58 proved and verified, 14
  refused by the host (a bias too large for the input), no mismatch; 12 of the runs on grids above 4 x 4. By default the part has 4
  networks of each kind (694 runs in all: 645 proved, 49 refused, no mismatch).
* **`mutation_r9.py` runs again**: seven of its patterns were those of the matmul before round 13.

All suites after the five: the C++ device suites (52, 5 and 12 tests), the C ABI (5), Python (12), the Rust suite with the three
device programs.

## 22. The proven security level: 118 queries

2026-12-10. No independent review; the security figures are an analysis on paper, not something a test can show.

**The decision.** `N_QUERIES` in `proof.rs` goes from 64 to 118; the blow-up (4) and the proof of work (16 bits) stay.

**Why 118.** With 64 queries only the CONJECTURED soundness of FRI gave more than 100 bits; the proven analyses gave 59 (unique decoding)
to 66 (a concrete proximity parameter). In the unique-decoding regime a query catches a word farther than `(1 - rate) / 2 = 3/8` from the
code with probability 3/8, so each query is worth `log2(8/5) = 0.678` bits: 118 queries give 80 bits, 96 with the proof of work. More
queries would buy nothing, because the other terms are bounded by the field of 124 bits: lookups about 2^-93, the out-of-domain point
about 2^-97, and the commit phase. For the commit phase under unique decoding there is only an ESTIMATE here, `columns * domain / 2^124`,
about 2^-89 for an ordinary statement and less for a larger one; it was not derived rigorously and nobody checked it. So: the query
phase has 96 proven bits, the proof as a whole about 89 at best, and the commit-phase term is the open point.

**What it costs** (`docs/security_cost.sh`, results in `docs/security_cost.txt`; `examples/security_cost.rs`; four networks, release
build, measured 2026-12-10 on a Ryzen 7 7700X; `security_cost.txt` is that run), against 64 queries:

| Setting | query phase, proven | proving time | prover memory | proof size | verification (with key) |
|---|---|---|---|---|---|
| blow-up 4, 64 queries (before) | 59 bits | 1 | 1 | 1 | 1 |
| blow-up 4, 90 queries | 77 bits | 1.00 to 1.13 | 1.00 | 1.34 to 1.37 | 1.17 to 1.26 |
| **blow-up 4, 118 queries (chosen)** | 96 bits | 0.97 to 1.34 | 1.00 | 1.71 to 1.76 | 1.33 to 1.46 |
| blow-up 8, 97 queries | 96.5 bits | 1.24 to 1.42 | 1.77 to 1.93 | 1.45 to 1.48 | 1.22 to 1.35 |

The largest of the four (batch 64, four layers of 512): 7.30 s, 7.63 GiB, 3.16 MiB, 25.7 ms before; 7.63 s, 7.60 GiB, 5.40 MiB, 34.2 ms
with 118 queries. The 1.34 in the proving time is the smallest network (153 ms to 206 ms); the three larger ones are within 5 %.
Blow-up 8 gives the same level with smaller proofs but nearly twice the prover's memory, and memory is what limits the size of a
network, so it was not taken.

**What changes for a user.** The parameters are mixed into the transcript and into the model's identifier, so proofs, verifying keys
and commitment identifiers made before the change are not accepted after it, and the other way round. `max_proof_bytes` follows the
constant. The numbers in `benchmarks/` were measured again with 118 queries (LuminAIR "matched" at 118 too).

## 23. A card state in which the 10-bit kernels computed wrong values: `DEST_ACCESS_CFG`

2026-12-15. Found on a machine taken over as it was (a Blackhole p150b), explained and fixed the same day on another (p300c). No
independent review.

* **What was seen.** With 10-bit activations, every run on a grid of cores came back with wrong values on all cores but the first, and
  the 10-bit softmax on one core was wrong too: `tests/proof.rs` stopped at its first 10-bit softmax, `tests/r11_device.rs` had 98
  mismatches (all of them 10 bits on a grid), and 8 networks of the Modulus benchmark failed in the prover. 7-bit runs were right. It
  was the same at every run. The wrong values were in whole tile rows 0 to 3 and 16 to 23, in the requantized output and in the
  accumulators. A reset of the card (`tt-smi -r`) removed it.
* **Nothing wrong was accepted.** The prover refuses a trace that is not the integer computation ("output[i] = .., but the
  requantization gives ..").
* **The cause: two bits of the Tensix configuration register `DEST_ACCESS_CFG`, `remap_addrs` and `swizzle_32b`.** tt-metal's untilize
  (`pack_untilize_init`, which calls `llk_math_reconfig_remap(true)`) sets both, to read DST in strides of 16 rows, and nothing in
  tt-metal clears them afterwards. A program launch does not reset the coprocessor, so they stay set on every core that has run an
  untilize, for every later program, until the card is reset. They change where the 16-bit rows of DST lie relative to the 32-bit
  ones: code that uses one view only does not notice, the 10-bit activations use both (16-bit tiles next to 32-bit accumulators).
* **How it was established.**
  * Reproduced from a reset card with ordinary ttnn work, then bisected: one `ttnn.to_layout(x, ROW_MAJOR_LAYOUT)` is enough.
    Convolution, pooling, upsample, permute, slice and tilize do it too (they untilize); element-wise operations, matmul, softmax and
    reductions, integer operations, transpose, pad, concat and reshape do not.
  * After it, a network of ONE tile on ONE core is wrong with 10 bits (256 accumulators and 316 outputs of 1024, rows 0 to 3 and 16 to
    23) and right with 7.
  * On a reset card, a kernel that sets the two bits itself gives exactly those numbers and rows. One bit alone gives another, smaller
    pattern (`remap_addrs`: rows 16 to 23; `swizzle_32b`: 57 outputs in rows 8 to 11, no accumulator).
  * On a card with the bits set, a kernel that clears them is right.
* **The fix.** `tt-core/src/device/kernels/compute/hw_startup.hpp`: `zkml::hw_startup` is tt-metal's
  `compute_kernel_hw_startup` followed by `llk_math_reconfig_remap(false)`; all five compute kernels (`execute_network`, its
  multi-core kernel, `execute_layer`, `quantize`, `to_m31`) call it. Only the 10-bit paths were seen to fail; the others get it because
  they have no reason to depend on what ran before.
* **After the fix, every device suite on a card on which ttnn had set the bits first** (convolution, pooling and the data-movement
  operations, on the whole grid): `tests/proof.rs`, `tests/abi.rs`, `tests/r11_device.rs` (694 runs, 645 proved, 49 refused, no
  finding), and the C++ suites `test_execute_network` (52), `test_execute_layer` (12), `test_pot_quantize_per_tensor` (9),
  `test_pot_quant_m31` (4), `test_model_api` (5), `test_sequential` (4), `test_l1_check` (10).
* **A test of the repository** (2026-12-16): `TheDestRemapOfAnEarlierProgram` in `test_execute_network.cpp` sets the two bits on
  every worker core itself, with a kernel of one line (`tests/.../kernels/leave_dest_remap.cpp`), and then runs 10-bit networks on
  one core and on grids, with a table activation and a softmax, and a 7-bit one. With the call in `hw_startup.hpp` taken out it
  fails (1257, 1278, 6653 and 20789 wrong values in the four 10-bit runs, none in the 7-bit one); with it, it passes.
* **Other state an earlier program leaves** (2026-12-16): not searched register by register, but run against: after the whole mix
  of ttnn operations of the reproduction (112 operations: element-wise, binary, matmul, softmax and reductions, convolution and
  pooling, integer types, data movement) on the card, without a reset, every device suite passes: the C++ suites (53, 12, 9, 4, 5,
  4 tests) and `tests/proof.rs`, `tests/abi.rs`, `tests/r11_device.rs` (694 runs, 663 proved, 31 refused, no mismatch). So nothing
  else that those operations leave shows in what the suites cover. A register that none of them touches is not excluded.
* **What is left.** It is a tt-metal behaviour worth reporting upstream: an untilize changes the results of an unrelated later
  program on the same card (`pack_untilize_init` calls `llk_math_reconfig_remap(true)`, and neither `pack_untilize_uninit` nor a
  kernel start calls it with `false`). Not reported from here.

## 24. The range of a bias, and larger requantization shifts

2026-12-15. Closes R9-B1, R9-B2 and C1 / R9W-2 of section 17. No independent review.

### 24.1 A bias is below `2^23`: the circuit says so now

The documented limit and the host's check were `|b_q| < 2^23`; the circuit accepted one value more, the tie of the largest
significand at the shift 1, which rounds to exactly `2^23`. The bias row has four more columns, the limbs of `2^23 - 1 - qa`
(`BCols::top`, constraint B3'; both sides are sums of four limbs, below `2^29`: no wrap), `quantize_float_bits` returns `None` for
that float, and the simulation has no witness for it. Nothing changes for a run the device accepts.

### 24.2 The largest right shift of a requantization: 22 and 20

The limits 20 (7-bit activations) and 18 (10 bits) were what a layer `acc = x @ w` needs. With a bias and a skip connection
`acc = b_q + a * 2^d + x @ w`, and runs inside the documented ranges were refused:

| | largest accumulator | shift it needs | before | now |
|---|---|---|---|---|
| 7 bits, `d <= 20`, `K <= 8192`, a bias | `127 * 2^20 + 127 * 127 * 8192 + 2^23 = 273,686,528` | 22 | 20 | **22** |
| 10 bits, `d <= 19`, `K <= 2048`, a bias | `1023 * 2^19 + 1023 * 127 * 2048 + 2^23 = 810,813,440` | 20 | 18 | **20** |
| 10 bits, `d = 20`, added values near 1023 | above `1023 * 2^20` | 21 | - | refused |

The last row stays: a signed accumulator is one field element only while its bound is below half the modulus, `2^30`, and
`1023 * 2^21` is above the modulus itself. So with 10 bits a skip shift of 20 is supported while no accumulator passes
`1023 * 2^20`, and refused (by the host, with a message, and by the prover) otherwise. (Section 17 and the README of that day said
that 10 bits "always works up to 18": that was too much for the old limits, where a source at full scale with `d = 18` and a dot
product of the same sign already needed 19.)

**The circuit.** The bound `|acc| <= qmax * 2^s` was two range checks, `qmax * 2^s -+ acc` in four limbs each (at most `2^29 - 2`).
That holds `2 * qmax * 2^s` up to the shift 21 with 7 bits and 18 with 10. For the LARGE shifts (22; 19 and 20: `bound_is_big`) the
row has the accumulator as a sign and a magnitude instead (`RqBig`):

```text
sg (sg - 1) = 0      M = (1 - 2 sg) acc      D = B - M      t (t - 1)(t - 2) = 0 for the top limb of M and of D
```

`M` and `D` are four limbs of the range table and a top limb of weight `2^28`. Both are integers in `[0, 2^30 - 2]`, below half the
modulus, so `D + M = B` holds in the integers and `0 <= M <= B < 2^30`. Under a ReLU such a row has `p = 1 - sg` in place of the
two range checks of `ap` and of `-acc` (which would not fit four limbs at the 10-bit shift 20). A row of a smaller shift is what it
was: no proof of an execution that was provable before changes its columns.

**The device** computes these runs as it did (the integer requantizer shifts by `24 - s` or `21 - s` bits, still at least 1; the
exponent comes from integer code); only the host's limit moved (`max_requant_shift`: 22 and 20).

### 24.3 Tests

* `tests/row_exhaustive.rs`, `large_shift_requantization_rows`: the rows of the shifts 21 and 22 (7 bits), 19 and 20 (10 bits), with
  and without a ReLU: accumulators around the rounding boundaries, around the bound on both sides, around the weights of the top
  limbs, around half the modulus and where only a top limb above 2 could hold them; every sign flag 0, 1, 2, every top limb 0 to 7,
  and magnitudes that are not the accumulator's. 85,532,832 candidate rows; 3,669 accepted, each with an accumulator inside the
  bound and its correct output. `bias_rows_exhaustive` offers the bias of `2^23` and asserts that it has no row.
* `tests/r9_skip.rs`, `the_largest_requantization_shifts_are_proven`: whole proofs at the 7-bit shift 22 (a network built so that
  every term is at its largest: `acc = 270,557,183`) and at the 10-bit shifts 19 and 20, accumulators of both signs, with and
  without a ReLU, each with a forged output refused. `c1_a_shift_in_range_has_its_requantization` (the former finding C1) and the
  rewritten tests of `r9_bias.rs` and `r9_wide.rs`: what was refused is proven; 10 bits at `d = 20` and full scale is refused.
* `docs/mutation_r14.py` (results in `mutation_r14.txt`): 22 mutations of the new constraints, lookups and limits. 18 are caught by
  a test; 4 do not compile (the constants are held together by compile-time assertions). None is uncaught. The first run of it had
  two uncaught mutations (the constraint on the top limbs, and `M = +-acc`): the row test offered only honest values for those
  columns. It offers the forged ones now (the numbers above are with them).
* The device, with the host's new limits (a Blackhole p300c): `tests/proof.rs` (the 7-bit run with a skip shift of 20 after a
  sigmoid, which needs the shift 21, was refused and is proven now; the same with 10 bits needs 21 and is refused, as before),
  `tests/abi.rs`, and `tests/r11_device.rs`: 694 runs, 663 proved and verified, 31 refused, no mismatch (before: 645 and 49; the 18
  runs that moved were refused for their requantization shift). The C++ suites `test_execute_network` (52), `test_model_api` (5),
  `test_execute_layer` (12). And the whole Rust suite.

The 7-bit shift 22 cannot be reached on this device (checked 2026-12-16): it needs every term at its largest, and so a layer of
8192 inputs (`127 * 2^20 + 127 * 127 * K + 2^23 > 127 * 2^21` only from K = 7750 on). Such a layer needs 1.87 MB of the L1 of one
core in bf16 (2.92 MB in fp32) and 1.46 MB are free; a grid takes at most 1024 inputs per layer with 7 bits. The largest layer
that runs has 4096 inputs, with which the accumulator stays below `127 * 2^21`. So on the device the 7-bit requantizer is
exercised up to the shift 21 and the 10-bit one up to its largest, 20; the shift 22 is proven from the simulation, and the
device's integer code for it is the one of every other shift (a left shift by `24 - s` bits, 2 here).


## 25. An all-zero tensor of activations has a nominal exponent

2026-12-15. Closes Z2 of section 17.6. The rule of the zero tensors again (four places that must agree). No independent review.

**Before.** In the chain of exponents every all-zero tensor counted as the exponent 0 (`chain_exponent`). After an all-zero input
the bias of the first layer was therefore quantized at the exponent of the weights alone: with weights of magnitude 100 a bias of
0.4 was proven as 0 (Z2).

**Now.** An all-zero tensor of ACTIVATIONS counts as the bits of the activations, 7 or 10: the exponent of an input whose largest
magnitude is in `[1/2, 1)`. That is the input of the network (`kx = 127`: `input_exponent`) and the requantized values of a layer
whose accumulators are all zero (`ko = 127`: `layer_exponent`). All-zero WEIGHTS (`kw = 127`) still count as 0. A blank batch is
then treated like an ordinary input of the range `[-1, 1)`. The second half was not asked for and was needed: with the input alone,
an all-zero first layer handed "the nominal exponent plus the exponent of its weights" to the next layer, whose bias then did not
fit (a 10-bit network with a bias on its second layer, proven before, was refused).

**Why it is sound** is what section 17.6 says: the chain is computed by the verifier from the exponents of the statement, a prover
chooses nothing, the mark is proven where it stands, and for a tensor of zeros every exponent is a true one.

**What it costs: a blank batch can be refused where an ordinary one runs.** The nominal exponent is right for inputs of the range
`[-1, 1)`. A model whose ordinary inputs are larger has a coarser scale for them than for a blank batch, and a first-layer bias
that fits (`|b_q| < 2^23`) at the coarser one can be too large at the nominal one. Seen on the device at once: a 10-bit network
with inputs up to 2 (exponent 9) and biases up to 250.5 runs for its ordinary input and is refused for a blank one (exponent 10).
The host, the simulation and the prover agree on it, and the message names the bias. The user chose this rule knowing the price
(the alternative, to lower the nominal exponent until the biases fit, is a more complex rule in four places).

**Where.** `spec.rs` (`input_exponent`, `layer_exponent`, used by `acc_exponent`, `skip_shift`, `exponents`), `witness.rs` (the
simulation); `network_layout.hpp` (the same two functions, for the host's checks in `model.cpp` and the reference of the C++
tests); `act_lut.hpp` (the pack RISC-V: `note_input`, and `select` for a layer; `State::last_zero`).

**Tests.** `r10_zero.rs` has the chain written again from the definition, with the new rule (`check_against_definition`), and
`the_bias_after_an_all_zero_input_has_the_precision_of_an_ordinary_input` (the case of Z2: 51 and 410 instead of 0, the same as for
an ordinary input; proven, a forged output refused). Nine tests that had the old rule in them are rewritten. On the device (a
Blackhole p300c): `test_execute_network` (52, with `ZeroTensorsBeforeABiasOrASkipConnection` against the C++ reference),
`test_model_api` (5), `test_execute_layer` (12); `tests/proof.rs`; `tests/r11_device.rs`: 694 runs, 659 proved and verified, 35
refused, no mismatch (4 runs more are refused than in section 24: the blank batch described above, on two grids and in two float
formats; the test now requires that refusal). `docs/mutation_r15.py` (results in `mutation_r15.txt`): 14 mutations, each of which puts one of the four places back to the old rule
or gives it the 7-bit exponent with 10-bit activations. All 14 are caught: the six of the proofs' side by the Rust tests without a
device (and four of them also end to end on the card), the eight of the C++ sides end to end on the card, six of them also by the
kernel test against the C++ reference. (The two mutations of the host's check alone are seen only end to end: the kernel test
compares the device with the reference, not with the host's check.)

## 26. A blank batch is not refused for its bias: the exponent of an all-zero tensor is the model's

2026-12-16. Changes the rule of section 25 where it was too tight. No independent review.

**The problem** (section 25, "what it costs"): an all-zero tensor of activations counted as the bits of the activations, which is
right for inputs of the range `[-1, 1)`. A model with larger inputs, or with a large bias, could be refused for a blank batch where
its ordinary batches ran, because the bias did not fit (`|b_q| < 2^23`) at that finer scale. Seen on the device: inputs up to 2, a
bias of 250.5, 10-bit activations.

**The rule now.** An all-zero tensor of activations counts, for the layer that reads it, as `zero_input_exponent` of that layer:
the bits of the activations, or, when the layer's bias would not fit there, the largest exponent below them at which it does (at
most 64 below; a bias that does not fit there is refused, as any bias that is too large). The largest magnitude of the bias decides
(the rounding is monotonic). Everything else is as in section 25: the input of the network and the results of a layer with zero
accumulators under an activation that keeps a zero are such tensors, all-zero weights count as 0.

**Who knows the value.** It depends on the bias and on the exponent of the weights of the layer, so on the model alone, not on the
execution. But a verifier has neither. So:

* **The commitment of the model carries it** (`ModelCommitment::zero_exponents`, one per layer; left out, and then not part of the
  identifier, when every layer has the default, so the commitments of models without large biases are what they were). The
  statement of a proof has it per layer (`LayerSpec::zin`), and the verifier refuses a statement whose values are not the
  commitment's. A prover chooses nothing.
* **What a wrong value in a commitment would mean.** The committer could write another exponent (in its range) than the rule gives.
  That is not a forgery: for a tensor of zeros every exponent is a true one, and the commitment then defines a model that
  quantizes its bias more coarsely for blank batches, the same for every proof against it. An honest prover (whose device follows
  the rule) has no proof against such a commitment. It is the model owner who commits, as for the weights.
* **The device does not compute it** (on a grid a core has only its columns of the bias, and a further run-time argument per layer
  would cost depth: the arguments share a buffer with the kernel text). The host computes it when the parameters are loaded and
  writes `2^z` into the second row of the tile row of the bias (every element), where the pack RISC-V of every core reads it when
  the tensor it has just seen was marked all zero (`quantize_bias`, `State::in_zero`). A layer without a bias has the bits.

**Where.** `spec.rs` (`zero_input_exponent`, `input_exponent`, `exponents`, `LayerSpec::zin` and its range in `validate`),
`witness.rs` (the simulation, and the witness of a device run), `proof.rs` (the commitment, its identifier, the verifier's
comparison); `network_layout.hpp` (`zero_input_exponent`, for the host and the reference of the C++ tests), `model.cpp`
(`load_parameters` computes and writes it, `finish_into` checks a run with it), `act_lut.hpp` (`note_input`, `select`,
`quantize_bias`), `execute_network.hpp` (the contract of the bias tile row: row 0 the bias, row 1 the exponent).

**Tests.**

* `r10_zero.rs`: the chain written again from the definition, now with the rule above (`zin_ref`, in f64, not the library's
  integer code), and `a_blank_batch_is_not_refused_for_a_large_bias`: biases of 250.5 to 3 * 10^9 and weights of three scales, on
  the first layer and behind two all-zero layers, 7 and 10 bits. Each is proven; the exponent is the largest at which the bias
  fits; it does not depend on the input; the commitment has it; a proof whose statement has another exponent, a prover that works
  with another one, and a commitment with other exponents (another identifier) are refused.
* On the device (a Blackhole p300c): `test_execute_network` has blank inputs with biases up to 4000, 10^6 and 10^9 (one core, a
  grid, bf16, behind all-zero layers) against the C++ reference; `tests/proof.rs` proves blank batches with the biases times 4000
  and times 10^6 end to end. The C++ suites (52, 5, 12, 4 tests), the whole Rust suite; `tests/r11_device.rs`: 694 runs, 663 proved
  and verified, 31 refused, no mismatch (the blank batch that section 25 saw refused is proven again, with the exponent 9).
* `docs/mutation_r16.py` (results in `mutation_r16.txt`): 22 mutations of the rule, of the places that use it, carry it and check
  it, on both sides. 21 are caught (13 of the proofs' side by the Rust tests, 8 of the C++ sides on the card). One is not, and
  changes nothing in a supported run: the kernel marking zero accumulators under a sigmoid or a softmax as an all-zero tensor. The
  next layer's bias then would be quantized at the layer's own exponent of a zero input, which differs from the right one only
  when the bias does not fit at the right one, and such a run the host refuses anyway. The first run of the script had three more
  uncaught, each a gap of the tests, closed since: the same condition in the proofs' chain (now
  `zero_accumulators_under_a_sigmoid_or_a_softmax_are_not_a_zero_tensor`), the range of the exponent in a statement
  (`an_exponent_of_a_zero_tensor_outside_its_range_is_refused`), and the host taking the exponent of bf16 weights from the floats
  as given (a device case in `tests/proof.rs`, with a weight at the boundary of its exponent).

**The benchmarks** (`benchmarks/`) were all measured again on 2026-12-16, after the changes of sections 23 to 26, on the machine of
that day (a Ryzen 7 9700X, 249 GiB, a Blackhole p300c: another one than before, so the numbers are not comparable with the earlier
ones). With that memory tt-zkml proves every network of the Modulus suites that the device runs (up to 500 layers and, with 10-bit
activations, 11.2 million parameters).

## 27. The output of a proof is the floats: the conversion is a component of the proof

2026-12-16. No independent review.

**Before.** The statement of a proof held the integers of the last layer (`proof.output: Vec<i32>`), and
`proof.dequantized_output()` computed the floats from them and from the exponents of the statement. That function was not part of
the proof: a verifier who wanted floats had to call it, and to trust it.

**Now.** `proof.output` is the floats (`Vec<f32>`), and a new component, `Output` (`Kind::Output`, one row per element of the
output), proves the step. A row consumes the integer `o` that the last layer yields for its element (the lookup the public side
had before), and yields the float `o * 2^-E` as its sign, 24-bit significand and biased exponent to the public side, which
consumes the parts of the verifier's floats. `E` is the exponent of the output, a constant that follows from the exponents of the
statement. The constraints O1 to O8 (`zk-circuits.typ`, "Component `Output`") make the three parts a function of `o`: the sign,
the number of bits `k` of the magnitude (one flag per `k`, the magnitude between `2^(k-1)` and `2^k - 1` by two limb pairs), the
significand `|o| * 2^(24-k)` and the exponent `126 + k - E`; a zero is `+0.0`. No rounding is involved (at most 10 bits times a
power of two). A float has one such triple, so a proof verifies for exactly one tensor of floats.

* The transcript binds the floats bit for bit (`mix_statement`; the headers of the proofs are `v6` and `W2`: older proofs do not
  verify). This is needed, not a formality: with the output outside the transcript a prover could look for another tensor of
  floats with the same LogUp sum after the challenges are known (2^32 candidates per element, a many-list birthday search).
* The integers are still available: `proof.quantized_output()` derives them from the floats (the inverse, exact).
* Cost: `10 + bits` columns on as many rows as the last layer has outputs; not measurable in the proving times of the tests.

**A new limit.** The output must be normal floats: `E` in `-121 ..= 126` with 7-bit activations, `-118 ..= 126` with 10 bits
(`validate_output_exponent`; a compile-time assertion ties the range to the biased exponents 1 to 254). Outputs between about
`1e-36` and `1e38` in size. A network whose values leave that range has no proof any more: the prover and the verifier refuse it
with a message. Before, such a run was proven about its integers (and its dequantized output was `inf` or `0`). The device still
runs it; the host does not refuse it. Seen in the tests: the deepest network of `tests/proof.rs` (584 layers, random weights in
`[-1, 1)`) has outputs of about `2^1431` and is now refused; the same network with every layer scaled by a power of two is
proven.

**Tests.**

* `row_exhaustive.rs`, `output_rows_exhaustive`: for every integer in and around the range, several `E`, both widths: every
  assignment near the honest row (signs 0 to 2; flag sets with none, two, a 2, and non-bits that add up to one; other magnitudes,
  significands and exponents) against the constraints and the lookups. Only the honest row is accepted, and it is the float.
* `r17_output.rs` (5 tests, whole proofs): the output of a proof is the float of every integer (7 and 10 bits; no activation, ReLU,
  sigmoid, tanh and softmax at the end; a bias; weights from 3e-33 to 1e12 times the usual); another float (one unit in the last
  place, another sign, another exponent, the output of another element, `-0.0` for a zero, subnormals, NaN) does not verify; forged rows of the component (another
  integer than the last layer's, another float than the integer's) have no proof; exponents outside the range, outputs of
  another size and non-finite values are refused with their messages.
* `proof.rs` (unit test): every float of the output and of the input, their lengths and the exponents move the transcript.
* The whole Rust suite with the device (a Blackhole p300c): passes; `tests/proof.rs` compares the proven floats with the device's
  dequantized output bit for bit on every network; `r11_device.rs`: 694 runs, 663 proved and verified, 31 refused, as before.
* `docs/mutation_r17.py` (results in `mutation_r17.txt`): 29 mutations of the constraints, the lookups, the public side, the
  transcript and the checks. 26 are caught by a test and 2 by the compile-time assertion (a wider range of `E`). One is not:
  `NetworkWitness::from_trace` without its check of `E`, which `check()` repeats before every proof (the mutation of `check()`
  is caught). The first run had six more uncaught, each a gap of the tests, closed since: a flag that is not a bit (the row test
  offered no such flags), the output outside the transcript (editing a proof fails by the lookups either way, so only the
  transcript test sees it), and four checks that another check covers (the verifier's range of `E`, size and finiteness of the
  output; the check of a witness), now tested by their messages.

**Not done.** The C ABI has no proofs, so nothing changed there (`Trace::dequantized_output()` is the device's
output, not a proven one). The host (`Model::forward`) does not warn that a run's output is outside the provable range.

**2026-12-16, after section 27: the Python bindings are removed** (`tt-abi/python`, a ctypes package over the C ABI with 12 tests). The
C ABI stays, for the Rust crates only. The earlier sections name the Python tests among the suites that were run at their time; those
records are left as they were.

**2026-12-16: the tables of the activations have two generators.** The Python script that wrote the tables for both sides
(`tt-core/scripts/gen_activation_tables.py`, mpmath) is removed. `tt-core/bin/gen_activation_tables` (C++: MPFR for the arithmetic,
inja for the layout of the headers; `bin/gen_activation_tables.sh` builds and runs it) writes `activation_tables.hpp` and
`activation_tables_wide.hpp`; `tt-zkml/bin/gen-act-tables` (Rust: rug for the arithmetic, minijinja for the layout) writes
`act_tables.rs` and `act_tables_wide.rs`. Each has the definitions, 1400 bits, the check that no value is within 1e-60 of a tie, and
the checks that the tables are constant outside their range of exponents. Both were run: the four files are what the Python script
wrote, byte for byte, but for the two comment lines that name the generator (the same checksums: `0x294F02DF6BD8375A`,
`0x94E432A82B4A6CFE`, `0xA307012E13A87600`, `0xE2D63A58F1ECF5B1`). The two programs share no code, so `tests/r11_tables.rs`, which
compares the Rust tables with the C++ headers entry for entry, now compares two independent computations.

## 28. Convolutions (LeNet): the matmul with computed addresses

2026-12-17. No independent review. No device: a model with a convolution is executed on the CPU (`NetworkWitness::simulate_model`).

**What is new.** A layer has a geometry (`spec::Geo`, in `LayerSpec::geo` and `Layer::geo`): `Dense` (what every layer was), `Conv`
(a window of `kh x kw` over a feature map `h x w x c`, a stride, no padding; `depthwise` or not) and `Flat` (a fully connected layer
on a feature map). A feature map is the tensor `[images * h * w, c]`. The 2 x 2 average pooling is the depthwise convolution with
stride 2 and the weights 1/4 (`Layer::avg_pool2d`, `Layer::avg_pool_weights`).

**The circuit** (`zk-circuits.typ`, "Convolutions"). No new component. The matmul component of such a layer has one more preprocessed
column, `base`, and reads input feature `k` at `(base + offset_k, channel_k)` (`Src::PreAdd`; the row's own channel for a depthwise
layer). The multiplicity with which the quantized input and a requantization yield an element is a preprocessed column,
`LayerSpec::reads(i, j)`, where it was the constant `n`. Weights, bias, requantization, ReLU and the output are what they were.

**The statement.** The geometry is the verifier's: it is in the model's commitment (and in its id, only for a model that has one, so
the ids of the other models are what they were) and compared with the statement of a proof; the rows of every layer must be those of
the batch (`batch * oh * ow`). `validate` refuses a geometry whose features do not follow from it, a chain whose feature maps do not
fit, and what is not supported (a skip connection at such a layer, a softmax in front of one).

**Tests** (`tests/cnn.rs`, no device).

* The execution against a reference written in the test from the definition (loops over image, position, channel and window, its own
  choice of the exponent and its own rounding), accumulators and outputs of every layer; and against the network in floats (1.1 to
  2.5 % relative RMS).
* Proven and verified: LeNet-5 on 28 x 28 (batch 2: 0.4 s, 3.2 MiB) and on 32 x 32 x 3 (the CIFAR-10 shape of zkCNN and DeepProve,
  with average pooling), the networks `28_6_16_10_5` and `14_5_11_80_10_3` of ZKML-Benchmark, two convolutions on a 7 x 9 image.
* `reads` against a count of the reads of every element (convolution, pooling with even and odd sides, a layer on a feature map).
* Forgeries: another accumulator, output or input pixel (24 witnesses: refused by the check, and the prover cannot make the proof);
  **the windows of another image** (the trace of the same model on a shifted image, presented with this input: every constraint
  holds, the proof is made, the verifier refuses it for both inputs); statements with another geometry; a model with another
  geometry; the images in another order.
* The other suites pass unchanged.

**Not done.** Max pooling: done the same day, section 29. Padding (VGG; zkCNN's LeNet on 28 x 28 pads
its first layer by 2). The device does not run a convolution. No mutation testing of the new code yet, and the row-level exhaustive
test does not cover a matmul row with a geometry. 10-bit activations with a convolution were not tried. Proofs made before this
change do not parse (a layer of a statement has one more field).

## 29. Max pooling

2026-12-17. No independent review. No device.

**What is new.** `Geo::MaxPool { h, w, c }` (`Layer::max_pool2d`): a 2 x 2 max pooling with stride 2. The layer has no weights (an empty
tensor in the model, nothing in the commitment's tree), no bias, no activation, and no scale of its own: `validate` requires
`k = 4`, `n = c`, `kw = ko = 0`. Its output has the exponent of its input.

**The circuit** (`zk-circuits.typ`, "Component `MaxPool`"): one component in the place of the matmul, the weights and the
requantization of the layer (`Kind::MaxPool`, `MpCols`, 17 columns). A row reads the four inputs of its window by position, has a
selector per input (bits, one set), `sum s_i (o - x_i) = 0`, and the limbs of every `o - x_i` (so `o >= x_i`); it yields `o` as the
output of the layer. The public sum has no "largest accumulator" and no "largest weight" term for such a layer.

**All-zero tensors.** A pooling passes the scale on: an all-zero tensor in front of it counts as the bits of the activations, and the
tensor behind it is an ordinary one at that exponent (the simulation and `spec::exponents` agree; a blank image is proven in the
test, with and without a bias).

**Tests.**

* `row_exhaustive.rs`, `max_pool_rows_exhaustive`: 550,560 candidate rows for 7 and 10 bits (every four inputs of a set of values
  with both ends of the range; outputs: every input, one more and one less than the largest, the ends of the range and beyond;
  selectors: the honest ones, none, two, a 2, and non-bits that add up to one; limbs moved out of the table). 7,184 are accepted;
  each has the maximum as its output, reads its four inputs once and yields its output with the multiplicity of the row. The honest
  row of every four inputs is accepted.
* `cnn.rs`: LeNet-5 with max pooling on 32 x 32 (as zkCNN runs it), the CIFAR-10 CNN of DeepProve's benchmark (32 x 32 x 3, conv 5,
  max pooling, conv 5, max pooling, 400-120-84-10), a max pooling as the last layer on odd sides, two in a row, and one as the first
  layer (on the signed input): executed, compared with a reference written in the test and with the floats, proven and verified.
  Forged outputs (another input of the window, one more or less than the largest: 20 and more witnesses) are refused; statements
  that give the pooling a scale, weights, a bias or an activation are refused; the same network with the average pooling is another
  model.

**Not done.** Padding. The device. Mutation testing of sections 28 and 29. The forged outputs of the whole-proof test are stopped by
the prover (a constraint of their own row fails), so it is the row test that speaks for the verifier there.

## 30. Padding of a convolution

2026-12-17. No independent review. No device.

**What is new.** `Geo::Conv` has `pad`: that many rows and columns of zeros around the feature map (`Layer::conv2d(..).with_padding(p)`;
smaller than the window, so every window has a position inside the image). `oh = (h + 2 pad - kh) / stride + 1`.

**The circuit** (`zk-circuits.typ`, "Padding"). The matmul component of such a layer has a preprocessed flag per position of the
window, `in_t` ("the row is real and position t is inside the image"). An input feature at position t is looked up with the
multiplicity `in_t` (not `real`), and the new constraint `x_k (1 - in_t) = 0` makes a position in the padding 0. The base address of
a row at the upper or left edge is negative and is held as a field element; the positions inside still get the row of the tensor.
The multiplicity of a pixel counts the windows that cover it in the padded map (`LayerSpec::reads`).

**Why the constraint is needed.** A position in the padding is not looked up, so without it the prover could put any value there
and move the accumulator by it times a weight.

**Tests.**

* `row_exhaustive.rs`, `padded_convolution_rows`: every row of a 3 x 3 convolution with the padding 1 on a 3 x 3 image (every
  pattern of positions inside and outside). The honest row is accepted and reads the positions inside once each and those in the
  padding not at all; 256 rows with a value (1, -1, 127, p - 1) at a position in the padding, with the accumulator that is the dot
  product of what the row holds, are refused; so is a padding row that holds a value.
* `cnn.rs`: LeNet-5 on 28 x 28 as zkCNN runs it (the first convolution with the padding 2, max pooling: 0.6 s, 3.5 MiB for a batch
  of 2), a small VGG (3 x 3 convolutions with the padding 1 in pairs, max pooling), and a network with a padding smaller than
  "same", a stride of 2 with padding, a padding beyond the size the map keeps, and a 3 x 3 average pooling with stride 2 and
  padding 1: executed, compared with the reference of the test (which pads the map itself) and with the floats, proven, verified.
  `reads` against a count of the reads for four padded geometries. A padding the window does not allow is refused in a statement.

**Not done.** The device. Mutation testing of sections 28 to 30. VGG11 / VGG16 themselves were not run: the circuit has them (3 x 3,
padding 1, max pooling), their size was not tried.

**VGG11 and VGG16 at full size** (2026-12-17, `tests/cnn.rs`, `vgg11_and_vgg16_at_full_size`, an ignored test; CIFAR-10, one image,
the layers of zkCNN: 3 x 3 convolutions with the padding 1, 2 x 2 max pooling, 512 - 512 - 10). On a machine with a memory limit
of 31 GiB and 8 threads:

* executed and the witness checked: VGG11 (9.75 M parameters, 153 M multiply-adds) in 2.2 s, 2.6 % from the network in floats,
  the same class; VGG16 (15.2 M parameters, 314 M multiply-adds) in 4.7 s, 2.5 %, the same class.
* **not proven**: the proof of VGG11 did not fit 29 GiB (the prover ended at an allocation); VGG16 was not tried for a proof here.
  By the memory of the fully connected networks (149 GiB for 705 M multiply-adds) VGG11 needs about 32 GiB and VGG16 about 66 GiB:
  an estimate, to be measured on the machine with 249 GiB.

## 31. Up to 32,768 input features per layer

2026-12-18. No independent review.

**What changed.** `MAX_K` is 32,768 (it was 8192) for 7-bit activations. A layer with a skip connection keeps 8192 (`MAX_K_SKIP`,
new, checked in `validate`); 10-bit activations keep 2048. Asked for by the widest layer of VGG16 on ImageNet (25,088 inputs).

**Why 8192 was not a limit of the field.** It was the number at which the four-limb range checks and the largest shift of the time
(20) met. The checks of the requantization depend on its shift, not on `K`, and since section 24 they reach `127 * 2^22`. What
`K` has to respect is stated in `spec.rs` and asserted at compile time:

* a plain layer always has a proof: `127 * 127 * 32768 = 528,515,072 <= 127 * 2^22 = 532,676,608`;
* the matmul constraint cannot wrap: `|x @ w| + |b| + |a| <= 528,515,072 + 2^23 + 127 * 2^22 < p`, with the dot product bounded
  by the range of its factors, the bias by its row (`< 2^23`) and the accumulator by the requantization that reads it;
* with a skip connection (`K <= 8192`): `127^2 * 8192 + 2^23 + 1023 * 2^20 + 127 * 2^22 < p`.

**What is refused.** With a bias, more than 32,505 saturated inputs can pass `127 * 2^22`: the run needs the shift 23 and has no
proof (refused by the simulation with the exponent in its message; not a statement). No layer of a real network is near it.

**Tests** (`tests/r18_inputs.rs`, no device): 32,768 saturated inputs (the accumulator 528,515,072, shift 22) proven and verified,
with another exponent, output or accumulator refused; 25,088 saturated inputs with a bias of +-2^22 units proven; 32,769 inputs,
2049 inputs with 10 bits, a skip connection on 8193 inputs refused; the bias with which the largest layer still fits
(`127 * 2^22` exactly) proven, one unit more refused. `r9_bias.rs` keeps its largest-layer test at 8192.

**Not changed, and in the way of VGG16 on ImageNet.** `MAX_TENSOR_ELEMENTS` is `2^24`: a weight tensor of 25,088 x 4096 has
102,760,448 elements and is refused. The matmul component of such a layer is 50,177 columns wide. The device does not run layers
of this width.

## 32. FOUND AND FIXED: a wrapped accumulator with 10-bit activations and a skip connection shifted by 20

2026-12-18. Found while the bounds of section 31 were written down. **A soundness bug, open from 2026-12-15 (commit `7d54f3d`,
section 24) to this fix.** No independent review.

**The bug.** The matmul constraint `a = x @ w + b + a_s * 2^d` holds in the field. It says that `a` is the sum only if the two
cannot differ by the modulus, that is, if `|sum| + |a| < p` for everything a statement allows. With 10-bit activations:

* the added activations reach `1023 * 2^20 = 2^30 - 2^20` at the largest shift of a skip connection, `d = 20`;
* a dot product on top (up to `1023 * 127 * 2048`) takes the sum beyond `2^30`;
* the accumulator is bounded by the requantization, `|a| <= 1023 * 2^s`, and since section 24 `s` may be 20: `2^30 - 2^20`.

So for a sum between `p - 1023 * 2^20` and `2^30 + ...` the field element is also a negative number within the bound. The honest
run is refused (it needs the shift 21). A prover could present it with the negative reading: every constraint holds.

**Shown.** `tests/r18_inputs.rs`, `wide_skip_at_the_largest_shift_cannot_wrap`: 64 inputs of 1023, weights of `127 * 2^-20`, a skip
from the input. The accumulators are 1,081,008,192; as `acc - p` they are -1,066,475,455, inside `1023 * 2^20`. The forged proof
claims the output -1017 for every element (the true value is positive). **Before the fix the verifier answered `Ok`.**

**Why section 24 missed it.** It raised the largest shift of the 10-bit requantization from 18 to 20 and checked that the BOUND
`1023 * 2^20` is below `2^30`. With the shift 18 the bound was `1023 * 2^18`, which left no negative reading for any sum a
statement allows; nobody looked at the sum of the matmul constraint again when the bound grew. The assertion that was written
covers `d <= 19` and was read as "d = 20 is refused when it does not fit", which is true of the honest prover only.

**The fix.** With 10-bit activations a skip connection is shifted by at most 19 (`MAX_SKIP_SHIFT_WIDE`, `max_skip_shift(bits)`,
`validate_exponents`: prover and verifier). Then `1023 * 2^19 + 1023 * 127 * 2048 + 2^23 + 1023 * 2^20 = 1,883,468,800 < p`.
The same inequality is now a compile-time assertion for each of the three cases (10 bits; 7 bits with a skip connection; 7 bits
with 32,768 inputs), next to the constants it depends on, so that a limit cannot be raised without it. The device's host refuses
`d = 20` with 10 bits too (`network_layout.hpp`, `max_skip_shift_of`; `model.cpp`).

**What it costs.** A 10-bit run with `d = 20` and small added values, which was proven, is refused. (`d` near 20 is a source a
million times coarser than the layer that adds it.)

**7-bit activations were not affected**: `127 * 2^20 + 127^2 * 8192 + 2^23 + 127 * 2^22 = 806,311,424 < p`.

**Still to do.** The other sums that are constraints in the field (the bias row, the rounding of a skip connection, the softmax,
the output) were written with their own "no wrap" arguments and were not looked at again today.

## 33. Tensors of up to 2^26 elements, and what the lookup budget allows

2026-12-18. No independent review.

`MAX_TENSOR_ELEMENTS` is `2^26` (it was `2^24`). The number was asked for by the widest layer of VGG16 on ImageNet, 25,088 x 4096 =
102,760,448 weights, and does NOT reach it: what decides is `check_lookup_budget`. Every range lookup of a statement goes to one
table, LogUp counts the uses of a tuple modulo `p`, and a weight has 26 range lookups; the rows of a component are padded to a
power of two. Measured with the function itself, for one layer with a bias and a ReLU:

| weights | | budget |
|---|---|---|
| 16,384 x 4096, 32,768 x 2048 | 2^26 | within |
| 25,088 x 4096 | 102.8 M (rows: 2^27) | 3,490,754,560 range lookups: refused |
| 32,768 x 4096 | 2^27 | refused |

So `2^26` is the largest weight tensor a statement can have, and the constant is set to it: a larger one would only move the
refusal from `validate` to the budget, and would allow tensors with fewer lookups per row at a size nothing here has run.
Two layers of `2^26` weights in one statement are refused by the budget too: it is of the whole statement.

**Tests** (`tests/r18_inputs.rs`): the sizes above through `validate` and `check_lookup_budget`; and, as an ignored test, a layer of
16,384 x 4096 proven and verified (the result is recorded below when it has run).

**What VGG16 on ImageNet needs beyond this.** A budget per table and not per statement: range lookups split over several tables
(one per range-checked column, for instance), each of which then counts at most the rows of one component. And, for its size (138
million weights, 15.5 billion multiply-adds for one image), another matmul check than a row per output.

**The largest weight tensor, proven** (2026-12-18, 32 threads, 503 GiB): 16,384 x 4096 = 67,108,864 weights, one input: proven
in 321 s, peak memory 261 GiB, a proof of 49 MiB, verified in 30 s (with the commitment of the model and the key built for it).
That run was with one range table.

## 34. Copies of the range table

2026-12-18. No independent review.

**What it removes.** One range table for a statement bounded its range lookups by `p` (LogUp counts the uses of a tuple modulo
`p`): section 33. With copies of the table the bound is per copy, and a statement can have as many range lookups as its rows.

**The rule** (`kind.rs`: `range_starts`, `range_group`, `Kind::Table { groups }`; `zk-circuits.typ`, "Tables"). The tuple of the
range relation is `(copy, value)`. The range lookups of a statement are counted in the order of its components and, within a
component, of the lookups of a row; a lookup with `c` lookups in front of it uses the copy `c >> 30`. The table component has
`groups * 256` rows `(g, v)` and a multiplicity for each. `groups` follows from the shapes, like every constant: the prover chooses
nothing, and the copy of a lookup is a constant in its tuple.

**Why it is sound.** A tuple `(g, v)` with `v` outside `0 ..= 254` is yielded by nobody. To cancel its uses it would have to be
used `p` times. The uses of the tuples of copy `g` are at most the lookups that name `g`: fewer than `2^30` plus the rows of one
component (a "slot" is not split), and `check_lookup_budget` refuses a component of more than `2^28` rows:
`2^30 + 2^28 < p` (a compile-time assertion). The function also checks that every lookup names a copy the table has, and bounds
the lookups into the activation tables and the table of powers of two, which have one copy each, by `p`.

**What changes for the proofs there were.** A statement of fewer than `2^30` range lookups has one copy: the same rows and
columns as before, with one more constant column in the table and one more element (0) in the tuple. The constants of every
statement changed (the keys of the verifiers), and the proofs are not those of before.

**Tests.**

* `r19_range.rs` (a program of its own: it sets the size of a copy for the whole process, a switch of the test builds, to
  `2^10` lookups): three networks (ReLU; bias and a skip connection; table activations and a softmax with 10 bits) with 10 to 15
  copies: proven, verified, the same outputs as with one copy. A proof made with one copy does not verify against the statement
  with many, nor one made with copies of `2^10` against `2^12`. **A use booked on another copy** (the multiplicity of a value of
  copy 0 moved to the same value of the last copy, through the hook: every row constraint holds, the proof is made) does not verify.
* `audit.rs`, G4: the statement of 64 layers that was refused for its lookups (more than `2^31`) is one now, with every copy
  below `2^30 + 2^28` uses; a table with a copy too few is refused.
* `r18_inputs.rs`: two layers of `2^26` weights in one statement (more than `p` range lookups) pass `check_lookup_budget`.
* The row tests (`row_exhaustive.rs`) run with copy 0.

**A real statement with more than one copy.** The run of 67 million weights (16,384 x 4096, 1.7 billion range lookups, two
copies) was made again with this change: proven, verified, 49 MiB, 261 GiB of peak memory as before. (Its 344 s are not a
measurement: another proof ran on the machine at the time; 321 s before the change.)
`MAX_TENSOR_ELEMENTS` stays `2^26`: the next size needs about 520 GiB by that run. (Section 35 removes the cost that this
number is made of, for a commitment that holds the quantized weights.)

## 35. A commitment of the quantized weights: no quantization of the weights in a proof

2026-12-18. No independent review.

**What it removes.** The quantization of a weight is 37 trace columns and 26 range lookups, a row per weight, and it is repeated
in every proof although the weights never change. It was about 95 % of the memory of a proof of a large layer (261 GiB for 67
million weights, section 33).

**The change.** A model has a second commitment, `ModelCommitment::new_quantized` (CLI: `commit --quantized-weights`,
`prove --quantized-weights`). Its tree holds, for every weight, the integer `q = RNE(w * 2^kw)` the device computes with, and the
commitment states the exponent `kw` of every weight tensor (`weight_exponents`; hashed into the id). The biases stay floats. The
statement says which commitment it is about (`LayerSpec::wq`, the same in every layer, part of the transcript), and for such a
statement the weights of a layer are the component `Kind::QWeights` instead of `Kind::Tensor`:

* a trace column per weight with the constraint `q - Q_committed = 0` (the committed column, tree 0),
* a range lookup of `q + 127` (so `-127 <= q <= 127`: what every bound of the accumulator assumes),
* the tuple `(tag_w, 0, place, q)` yielded `m` times, `place = i * n + j`; the matmul rows read the same tuple (`place` is
  the column index of the row plus the constant `kk * n`).

There is no "largest float" term for these weights in the public sum: nothing in the proof derives `kw`. The verifier takes it
from the commitment and refuses a statement with another one.

**Many weights in a row.** With six columns left per weight the memory was still 156 GiB for 67 million weights: what was left
was not cells but the hash trees and the FRI layers, which follow the number of rows of the tallest component (about 4 GiB per
tree and 2^24 rows, four trees). So a large tensor has `slots` weights per row (`qweight_slots`: the power of two that keeps the
component at `2^16` rows, at most 1024): the same cells, a short component. Slot `p` of a row yields `(tag_w, 0, idx + p, q_p)`;
the last row with weights may be partly empty, and the slots it does not have use a second multiplicity column that is 0 there.

**What the two commitments mean.** Both are commitments of the same model file and give the same outputs. The float commitment
binds the floats; the quantized one binds the integers and exponents, i.e. the model the device executes. What is given up:
(1) nothing proves that the integers are the rounding of particular floats (whoever commits chooses them, as whoever commits to
floats chooses the floats); (2) the commitment shows the exponent of every weight tensor, i.e. the power of two above its largest
weight. A committer could commit integers with another exponent than the rounding gives: that is another model, with its own id.

**Why it is sound.** A committed value outside `-127 ..= 127` has no proof: its range lookup finds no row (the committer is
not trusted for the range; test below). The trace cannot differ from the commitment (the equality constraint), and the matmul
cannot read a weight that was not yielded (LogUp, as before). The place of a weight is below `2^28`, so the tuples of different
weights differ. The verifier compares the way of committing and every `kw` with the commitment before any cryptography.

**Measured** (2026-12-18, 32 threads, 503 GiB; one layer, batch 1, `r18_inputs.rs` `largest_weight` with `QUANTIZED=1`):

| layer | weights | float commitment | quantized commitment |
|---|---|---|---|
| 16,384 x 4096 | 2^26 | 321 s, 261 GiB, 49 MiB; verified in 30 s | 29 s, 18 GiB, 51 MiB; committed in 2 s, verified in 1 s |
| 25,088 x 4096 (VGG16 on ImageNet, first fully connected layer) | 2^26.6 | refused (the size) | 51 s, 31 GiB, 75 MiB |
| 32,768 x 8192 | 2^28 | refused | 118 s, 67 GiB, 98 MiB |

(The proof size is that of the matmul, whose columns follow `k`.) `MAX_QUANTIZED_WEIGHTS = 2^28` is the limit of the weights of
a layer of such a statement; the other tensors keep `MAX_TENSOR_ELEMENTS`.

**FOUND AND FIXED on the way: the source of a layer was not compared with the model.** `verify` compared the layers of the
statement with the commitment field by field, and `input_from` (the layer whose output a branch reads, added with the residual
projections) was not among the fields. The reads of the matmul follow the statement and the multiplicities of the tensors follow
the model, so most changes fail in the LogUp sum; but two layers of the same shapes can swap their sources with all counts
unchanged. `r20_qweights.rs`, `the_source_of_a_layer_is_the_models`: three layers 8 -> 8, the third reading the output of the
first; a proof whose statement says it reads the second is now refused as "not about this model" (without the comparison the
test fails: the statement was accepted as far as that check goes).

**Tests** (`r20_qweights.rs`, each with a weight per row and with components of 16 rows, 8 to 32 weights per row and a partly
empty last row):

* the same execution proves against either commitment, with the same output; ids and roots differ; neither proof verifies
  against the other commitment; a convolution network with padding and a max pooling; 7 and 10 bits; bias; table activation.
* another model (a weight changed), a commitment with another exponent, a statement with another exponent or another way of
  committing: refused.
* **a committed 128, -128, 255, 2^20** (a commitment built for the test with the integers given): no proof verifies; with
  100, 127, -127 in the same place it does.
* **a trace that leaves the commitment consistently** (another integer in the weights component and in every matmul row that
  holds it, for a weight no accumulator depends on, so every lookup agrees): refused.
* Mutations: without the range lookup, without the equality constraint, without the comparison of `kw`, without the comparison
  of `input_from`, with the place of a weight without its feature: each makes a test fail.
* On the device, through the CLI (128 -> 256 -> 128 -> 32, bias, skip connection, sigmoid, bf16): both proofs made from one
  run, each verified against its commitment and refused against the other.

**Not done.** The same packing of rows for the float commitment and for the other tall components (the quantization of a
large input, the requantization of a large feature map). The device differential suite (`r11_device`) proves against the float
commitment only. A whole VGG16: its matmul rows (15.5 G multiplications) are the next cost, not its weights.

## 36. The products of a layer are checked at random (Freivalds), not written out

2026-12-19. No independent review.

**What it removes.** The matmul component had a row per output element with the `k` inputs and the `k` weights it multiplies:
`positions * n * (2k + 1)` cells, about 15.5 billion products for VGG16 on ImageNet. That, not the weights, was what kept
large networks out of reach after section 35.

**The check** (`kind.rs`: `Rand`, `Kind::Dot`, `Kind::WRows`, `Kind::SkipAdd`, `Use::U`, `Use::BiasCoef`; `zk-circuits.typ`,
"The products of a layer"). For `A = X W + b` and coefficients `c_j` unknown to the prover when the trace is committed:
`sum_j c_j A[m][j] = sum_t X[m][t] u_t + beta` for every output position `m`, with `u_t = sum_j c_j W[t][j]` and
`beta = sum_j c_j b_j`. A row per position holds its `k` inputs (read from the input tensor exactly as a matmul row read them) and
its `n` values, and has this one constraint. The transcript: trace committed; `zeta` drawn, `c_j = 1 / (j - zeta)`; the prover sends
`u_0 .. u_{k-1}` and `beta` of every layer (`Proof::product_claims`), mixed into the transcript; the elements of the lookups drawn.

* The claims are tied to the committed weights: a row per input feature `t` holds the `n` weights of the feature (`WRows`, each
  read from the tensor relation where the quantization of the weights yields it; with the quantized commitment the committed rows
  themselves, `QWeights`) and adds the fraction `(sum_j c_j w[t][j]) / u(2l, t)`. The verifier adds `-u_t / u(2l, t)` with the
  claimed value. The elements of `u` are drawn after the claims.
* The bias: row `j` of the bias component adds `gamma * real * b_j / (j - zeta)`, `gamma = 1 / u(2l + 1, 0)`: over the rows
  `gamma * beta`, against `-gamma * beta_claimed` of the verifier.
* A skip connection: the row of the check yields `dot = x @ w + b`; `SkipAdd`, a row per output element, shows
  `acc = dot + a * 2^d` with the columns and the rounding a matmul row had.
* A depthwise convolution (the average pooling) keeps the old component: its rows multiply 4 values each.

**Why it is sound.** (1) The trace (inputs, outputs, weights, biases) is committed before `zeta`. If some output of a real row is
not the dot product modulo p, the row's equation with the TRUE `u_t`, `beta` is a non-zero sum `sum_j d_j / (j - zeta)`, zero for at
most `n` values of `zeta`: error at most `n / 2^124` per row. (2) The claims are the true values: they are fixed before the
elements of `u`, and the LogUp sum cancels only if the fraction of every weight row equals the claimed one (the tuples `(2l, t)`
are distinct; a padding row of the weights has its own index, for which there is no claim; relations have independent elements).
(3) Modulo p is enough: the integer bounds are those of section 31 and 32, unchanged: `dot` is the field element of `x @ w + b`,
and what reads it (the requantization, or `SkipAdd` and then the requantization) bounds the accumulator as before.
(4) Inputs are read by position rows with the multiplicities of the yielding tensors (`LayerSpec::reads`: once per position now,
not once per output feature).

**Measured** (2026-12-19, 32 threads, 503 GiB):

| statement | before | with the check |
|---|---|---|
| one layer 16,384 x 4096, quantized commitment | 29 s, 18 GiB, 51 MiB | 9 s, 6 GiB, 38 MiB |
| one layer 25,088 x 4096, quantized commitment | 51 s, 31 GiB | 16 s, 11 GiB, 51 MiB |
| one layer 32,768 x 8192, quantized commitment | 118 s, 67 GiB | 34 s, 23 GiB, 76 MiB |
| one layer 16,384 x 4096, float commitment | 321 s, 261 GiB | 284 s, 259 GiB (the quantization of the weights is the cost) |
| VGG11, CIFAR-10 size, one image (153 M products), float / quantized | did not fit 31 GiB | 56 s, 43 GiB / 7.5 s, 1.9 GiB (46 MiB) |
| VGG16, CIFAR-10 size, one image (314 M products), float / quantized | did not fit 31 GiB | 84 s, 63 GiB / 13 s, 3.2 GiB (71 MiB) |
| VGG16, ImageNet size, one image (138 M parameters, 15.5 G products), quantized | out of reach | 54 s, 63 GiB, 145 MiB; verified in 5.5 s (554 s before the two changes below) |

(Random weights of the right shapes; the forward pass is the CPU simulation of the device, 461 s on one thread for VGG16 on
ImageNet. The VGG rows of CIFAR-10 size are from before the two changes below; with them VGG16 takes 3.4 s.)

**Where the time went, and two changes to the prover's own work** (`TT_ZKML_PROFILE=1` prints the stages of a proof and the
time per kind of component: `profile.rs`). The first proof of VGG16 on ImageNet took 554 s, of which 461 s were the prover's
check of the witness: an exact re-execution of every product on one thread. Two changes, neither of which a verifier sees:

* `witness::products_hold`: the check of the accumulators of a layer is the same randomized check, over the integers modulo
  `2^61 - 1` with coefficients of the process, on all cores; only a layer that fails it (or a depthwise convolution) is
  computed again exactly, which names the wrong accumulator as before. An accumulator that is wrong and passes (about `2^-61`)
  gives a proof that cannot be made, not a wrong proof. 461 s -> 1.8 s.
* The columns of the components (trace, constants, the counts of the lookups, the lookup columns) are built in parallel, a
  component per task, and the tree of the constants takes the columns already built. 49 s -> 11 s.

| stage (VGG16, ImageNet size) | before | after |
|---|---|---|
| check of the witness | 461.2 s | 1.8 s |
| trace and constant columns, counting | 18.9 s | 4.2 s |
| lookup columns | 30.4 s | 7.0 s |
| the four trees committed | 23.9 s | 20.2 s |
| stwo: constraints, quotients, FRI, openings | 21.0 s | 20.3 s |
| total | 556 s | 54 s |

The requantization, with a row per output element, is now the largest component (567 M trace cells and 1062 M cells of lookup
columns of 1.6 G and 1.75 G).
A standalone prototype of the two designs with the same surroundings is `benchmarks/randomized_matmul`.

**Tests.**

* `r21_randomized.rs`: which layers have the check and what a proof carries; **a wrong accumulator** in a witness that is
  consistent otherwise: no proof with the honest claims, and with the claims FITTED to the rows (`trace::fit_claims`: the
  attacker's best claims, found by solving the rows' equations; the hook `CLAIMS_HOOK`) a proof that the verifier refuses (7 and
  10 bits, with and without a bias, both commitments, a convolution with padding); two accumulators of a row moved against
  each other; **other weights** in the rows the check reads, with consistent accumulators and claims; a term in a padding row
  of the weights; claims changed, exchanged within a layer and between layers, missing, extra; more rows than inputs.
* Adapted to the new rows: `r9_bias.rs` (a bias that is not the committed one, with fitted claims: `beta` is the claim with the
  fewest ties, and the fit puts a change that is the same in every row on it), `r9_skip.rs` (the added activation, forged
  consistently in `Dot` and `SkipAdd`), `r20_qweights.rs`, `cnn.rs` (the count of the reads), `row_exhaustive.rs`.
* Mutations: without the tie of the claims to the weights (the fraction and its public term), without the constraint of the
  row, without the tie of `beta`: each makes a test fail. NOT caught by a test: the factor `real` in the fraction of a bias row
  (a padding row of the bias has `q = 0` by its own constraints; the factor is a second guard).
* `r21_randomized.rs`, `the_check_of_a_witness_finds_every_wrong_accumulator`: every accumulator of four networks moved by 1,
  -1 and 2^20 is found by `products_hold`, and `check` names it.
* The whole suite (with the two changes above): 26 programs, no failure; the device differential suite as before (694 runs,
  657 proved and verified, 37 refused).

**Not done.** The same check for a depthwise convolution. The components with a row per output element that remain
(requantization, `SkipAdd`, the quantization of a large input) are not packed. A check that the transcript binds the claims
before the lookup elements has no adversarial test (it would need an adaptive prover). Proof size follows the number of columns
(a row of the check has `k + n` of them): a wide layer costs tens of MiB.

## 37. ReLU6

2026-12-19. No independent review.

**What it is.** `Activation::Relu6` (number 8 in the C ABI, the transcript and the model id; `"relu6"` in a model file): a table
activation like the leaky ReLU, `T_e[r] = 0` for `r <= 0`, else `min(r, RNE(6 * 2^e))` at the exponent `e` of the layer; the
output keeps the exponent. A table per exponent of the range of the generated tables (-3 ..= 15; 10 bits: -3 ..= 21), computed
from `relu6_level` in C++ (`common/activation.hpp`) and in Rust (`air/act.rs`), not generated. In the circuit nothing is new: the
`Act` lookup `(table 8, exponent index, r, T[r])` into an `ActTable` component, shared by the ReLU6 layers of a network.

**Decisions.**

* Below the range (`e <= -4`) the table is that of `e = -3`, level 1, where the formula gives 0: the clamp of the exponent that
  every table activation has (the device has one `E_MIN` for all of them). There one unit is 16 or more. Above the range nothing
  changes: from `e = 5` (8 with 10 bits) on the level is above every value and the table is the ReLU.
* The exponent of the layer is still chosen for the largest accumulator, before the cut: values far above 6 cost resolution
  below it (a layer that reaches 48 has 16 levels for `[0, 6]` with 7 bits). Not changed: it would be another rule for the
  scaler on the device, in the reference and in the circuit.
* **A limit of the device changed**: the word of a layer for the compute kernels had 3 bits for the activation, all eight
  values taken. It has 4 now, taken from the output tiles of a layer: at most 2047 tiles (65,504 output features) on the device,
  4095 before (`network_layout.hpp`, `layer_arg`; the plan refuses a wider layer).
* A model with convolutions on the device: at first ReLU6 ran layer by layer there (the host applied the table); since section
  40 the one program applies it, as every activation.

**Tests.** C++: `ActivationTables.Relu6` (every entry of both widths against the definition in long double); the device tests
that go over the table activations now have it (one layer, between layers, mixed, over the exponents, zeros, 10 bits): the
card's bytes are the reference's. Rust: `act.rs` `the_relu6_is_its_definition`; the device suites `proof.rs` (honest proofs,
forged traces, proofs and activations), `r11_device.rs` (every entry of every table at every exponent on the card against the
circuit's table, as the source of a skip connection, and in the random networks), `wide.rs`, `cnn_device.rs` (a small VGG with
ReLU6: the card's trace is the CPU's, proven and verified).

**Not done.** A depthwise 3 x 3 convolution with a stride on the device (the other half of a MobileNet block) has not been
run; the scaler rule above.

## 38. Names of the layers, and the weights of an average pooling

2026-12-19.

* `Layer::conv`, `Layer::max_pool2`, `Layer::pool2` are `Layer::conv2d`, `Layer::max_pool2d`, `Layer::avg_pool2d` (the names
  of PyTorch; the 2 of the old names of the poolings was their window, which is still 2 x 2 with the stride 2 and nothing
  else). The format of a model and of a commitment is the geometry of a layer, not these names: nothing changed there.
* **The weights of an average pooling are filled in** (`device::complete_weights`, `ModelFile::completed`). An average pooling
  is `Layer::is_avg_pool2d`: the depthwise convolution 2 x 2 with the stride 2, without padding, activation, bias or skip
  connection. Its tensor in a model may be empty, which stands for the weights 1/4; given, they must be 1/4. Where a model
  enters (the execution on the CPU, the witness of a trace, both commitments, the parameters loaded on the device) the tensor is
  completed first, so the commitment of a model is the same with and without them. **A restriction that is new**: a layer of
  exactly this shape with other weights is refused (before, it ran and was called a pooling); with an activation or a bias it
  is an ordinary depthwise convolution with weights of its own.
* **Found on the way: a model directory with a max pooling could not be read.** `load_model` expected `in * out` values in the
  file of every layer, and a max pooling has none (`save_model` wrote an empty file, which was then refused). A pooling has
  no file of weights now (`"weights"` is left out of its entry), and the expected size is that of the layer.

Tests: `cnn.rs`, `the_weights_of_an_average_pooling_are_filled_in` (the same execution, commitments and proof with the tensor
left out; other weights refused wherever a model enters; a layer with a bias keeps its weights; a model directory with an
average and with a max pooling written and read back, without a file for the poolings); `cnn_device.rs`, LeNet-5 with the
weights of its poolings left out, on the card in both ways of running it.

## 39. sqrt, rsqrt, exp and integer powers as activations

2026-12-19. No independent review.

**What they are.** Four more table activations on the requantized value `r` of a layer at its exponent `e` (`x = r * 2^-e`), with
the numbers 9 to 12: `Sqrt`, `Rsqrt`, `Exp`, `Pow(p)` (`"sqrt"`, `"rsqrt"`, `"exp"`, `{"pow": p}`). New against the other
tables: the exponent of the output is a function of `e` (`Activation::output_exponent_bits`), the largest one at which the
largest result fits; `b` is the bits of the activations, `Q = 2^b - 1`.

| activation | entry of `r` | exponent of the output | tables |
|---|---|---|---|
| sqrt | `RNE(sqrt(r * 2^(b-1-i)))` for `r > 0`, 0 otherwise | `floor((e + b - 1) / 2)` | 2 (`i`: the parity of `e + b - 1`) |
| rsqrt | `RNE(sqrt(2^(2b-1-i) / r))` for `r > 0`; `Q` for 0; 0 for `r < 0` | `floor((2b - 1 - e) / 2)` | 2 (`i`: the parity of `2b - 1 - e`) |
| exp | `RNE(exp(r * 2^-e) * 2^e')` | `e' = floor(log2(Q / exp(Q * 2^-e)))` | one per exponent of -3 ..= 15 (10 bits: 21), generated with `e'` |
| power `p` in 2 ..= 5 | `RNE(r^p / 2^((p-1) b))`, with the sign of `r^p` | `p e - (p - 1) b` | 1 |

sqrt, rsqrt and the powers are exact integer arithmetic (`act::round_sqrt`: the integer root and one comparison, which decides
the half step and the tie); exp comes from the generator (`bin/gen-act-tables`, 1400 bits, no entry within 1e-60 of a tie, the
floor of `e'` not within 1e-60 of an integer; above the range neither the table nor `e'` changes, checked up to 89 / 39).

**Decisions.**

* Values the functions do not have: sqrt and rsqrt of a negative value are 0; rsqrt of 0 is the largest value.
* `exp` below the range of its tables (`e < -3`): the table and the exponent of `e = -3`. There its results are 0 for all but
  the largest value, and its exponent, -1459, is far outside what a later layer or the float output can have (-121 ..= 126),
  so such a run is refused wherever it ends. The same holds for exponents below about 3: exp is for values below about 10.
* `keeps_zero`: an all-zero layer has an all-zero output for sqrt and the powers, not for exp (1) and rsqrt (the largest
  value); the three places that knew this of sigmoid and softmax ask the activation now.
* The parameter of an activation in the transcript and in the model id is `param_bits`: the bits of the slope of a leaky ReLU
  as before, the exponent of a power. A power has one table component per exponent `p` (id 4096 + p).
* The device: see section 40 (at first the host applied these four tables, between calls of the device for the layers; since
  2026-12-19 the kernels do, in both programs).
* In the circuit nothing is new: the `Act` lookup; the chain of exponents takes the exponent of the output from the activation.

**Tests.** `act.rs` `sqrt_rsqrt_exp_and_pow_are_their_definitions`: EVERY entry of every table of both widths, in units of
`2^-e_out`, is within half a unit of the function of `r * 2^-e` (sqrt, rsqrt and powers for `e` in -9 ..= 24; exp for the
exponents of its tables); the largest entry is in the upper half of the range (the exponent is the largest that fits); entries
by hand; ties of the root; the checksum of the generated tables. The generic tests of the table activations in the library
(`proof.rs`: honest proofs, an output that is not the table entry, the table of another exponent, the activation skipped,
all-zero layers; `witness.rs`) run for the four and two powers. `cnn_device.rs`: a fully connected model and a model with a
convolution with each of sqrt, rsqrt, exp, x^2 and x^3 on the card: the trace is the CPU's, proven and verified.

**Not done.** A power that is not an integer, or with a tensor as its exponent (the binary POW of TFLite); the tables of exp are
generated once, by the Rust generator, for the crate and for the device (no second, independent generator as the other
generated tables have in C++).

## 40. Every activation in the programs of the device; no execution layer by layer

2026-12-19. No independent review.

**What changed.** A model with convolutions ran as one program of the device only with ReLU or no activation, in f32, with
its max poolings behind a ReLU; everything else ran layer by layer (`device_cnn.rs`: a call of the device per layer, the host
requantizing, activating, pooling and building the windows in between). sqrt, rsqrt, exp and the powers ran that way even in a
fully connected model. Now the two programs of the device run every activation, and the layer-by-layer path is removed.

* **The kernels' rule for the exponent of an output** (`act_lut.hpp`, `select`; `network_layout.hpp`,
  `activation_output_exponent`, `activation_table_index`). The pack RISC-V follows the exponent of every layer. It knew two
  rules, "the same" and "the bits of the activations"; it takes the number of the layer's activation now and has the rules of
  section 39 (a table of 19, or 25, exponents for exp, tied to the generated ones by static assertions). sqrt and rsqrt choose
  one of two tables by a parity. The powers have a number each on the device (12 to 15 for the exponents 2 to 5), so the
  exponent of a power is 2 to 5 everywhere (it was 2 to 8 for a day, in the prover only).
* **The program of a fully connected model** (`execute_network`): the tables of the four in the bank (computed in C++ as in
  Rust; the tables of exp from the same generated numbers, `activation_tables_exp.hpp`; since 2026-12-19 that header is written by the C++
  generator `tt-core/bin/gen_activation_tables`, not by the Rust one any more, and `tests/r11_tables.rs` compares the two), 7 and 10 bits.
* **The one program of a model with convolutions** (`execute_conv_network`, `ConvModel`): the bank of tables as a resident
  buffer of every core (`c_lut`); after the requantization of a block the three RISC-Vs replace its bytes by their table
  entries, as in the other program; the activation of a layer is in a word of its arguments. The last layer's activation,
  and a softmax (which can only be there), is applied by the host, which computes the output of the network from the
  accumulators anyway. A max pooling compares sign-magnitude bytes with their sign (`conv_writer.cpp`, `max4`): it can follow
  any layer that is not a pooling. A bf16 model: its floats are rounded to bf16 on the host, where this program quantizes the
  weights and the input.
* **Removed**: `device_cnn.rs`, the switch `ZKML_CNN_ONE_PROGRAM`, the fall-back of a batch that did not fit. What the one
  program does not take is an error of the model or of the call now (`ConvUnsupported`): 10-bit activations with a
  convolution; a pooling as the first or the last layer, or behind a pooling or a branch; a depthwise convolution as the first
  layer; a window of more than 255 positions; a softmax that is not on the last layer; a layer whose weights, or the input,
  are all zero; sizes beyond the arguments of the kernels or the memory of a core (the messages name them).
  A fully connected model too wide for its own program still goes to the one program, now with any activation and in bf16.

**Tests.** C++ (`test_execute_network.cpp`): sqrt, rsqrt, x^2, x^3, x^5 in the tests that go over the table activations (one
layer, between layers, zeros, mixed, 10 bits), `ExpActivation` (small values; one layer, between layers, 10 bits): the card's
bytes are the reference's, which uses the same two functions for the index of a table and the exponent of an output.
Rust (`cnn_device.rs`, every case the card's trace against the CPU execution, proven and verified): a fully connected model
and a model with a convolution with each of sqrt, rsqrt, exp, x^2, x^3; six-layer networks of convolutions with a skip
connection and a max pooling with each of sigmoid, tanh, swish, gelu, leaky ReLU, ReLU6, x^3 and a softmax on the last layer
(the pooling behind tanh, swish, gelu, the leaky ReLU has negative values), in f32 and bf16; the VGG, LeNet and ResNet shapes
as before; what is refused. 45 cases.

**Found on the way.** The table count of the new activations for 10 bits was that of an activation with a table per exponent
(`tables_of_wide`), and the host built 25 tables of a square root with an index that is a shift amount: the test of the
10-bit tables did not return. Fixed, and a table of an index it does not have throws.

**Not done.** 10-bit activations in the one program of the convolutions. The one program's own limits above are errors now;
none of them was lifted here except the pooling behind a ReLU, the float type and the activations.

## 41. The committed quantized weights without a copy in the trace; a prover keeps the tree of its model

2026-12-19. No independent review.

**No copy in the trace.** `Kind::QWeights` had a trace column per committed weight with the constraint `q = Q_committed`
(section 35), because the lookups of a component read trace columns. They can read a committed column as well
(`Src::Model`): the range lookup of a weight, its place in the tensor relation (a depthwise convolution) and the
combination of a row for the product check take the column of tree 0 itself, and the component has no trace column and no
constraint. One cell of four per weight less. For soundness nothing is given up: there is no value a prover could write
that is not the committed one; the range lookup and the fraction of the product check are on the committed values.
(The test of a trace that leaves the commitment, and the mutation "without the equality", went with the constraint;
`r20_qweights.rs` has `the_weights_have_no_copy_in_the_trace` in their place.)

**A kept tree** (`proof::ProverModel`). The first tree of every proof of a model is the same: the columns of the model,
extended, and their Merkle tree. stwo takes a tree that was built before (`CommitmentSchemeProver::commit_tree`), so a prover
builds it once (`ProverModel::new`, `new_quantized`) and gives it to every proof (`prove`, `prove_witness`). The proofs are
the ones made without it, byte for byte (`a_kept_model_tree_gives_the_same_proofs`: three inputs, both commitments, both
layouts of the packed weights); a verifier sees no difference. A witness of another model, or a statement about the other
commitment, is refused before a proof is made (the layers, the way of committing, and a checksum of the floats of the
model; a wrong tree would give a proof that does not verify, not a wrong statement). **Found by the measurement:** the
checksum combined the chunks of a tensor in the order the threads finished and was not a function of the model for a large
tensor (a model of 2^26 weights was refused as "another model"); it is a sum of chunk hashes now, with a test.

**Measured** (one layer, batch 1, 32 threads):

| layer, commitment | before | without the copy | and the tree kept (built once in) |
|---|---|---|---|
| 16,384 x 4096, quantized | 9 s, 6 GiB | 7.7 s, 5 GiB | 7.3 s (1.9 s) |
| 32,768 x 8192, quantized | 34 s, 23 GiB | 28.9 s, 18 GiB | 27.7 s (8.5 s) |
| 16,384 x 4096, floats | 276 s, 259 GiB | (no change: the copy that was removed is of the quantized weights) | 269 s (11.9 s) |

The kept tree saves what building the first tree costs in a proof, which is small next to the rest; the model's columns
still take part in the openings and in FRI of every proof.

**Not done.** The range lookups of the committed weights are still made in every proof (two of the three cells per weight
that are left); they are a property of the commitment, and proving them once needs a second proof or recursion. The float
commitment has its copies (sign, significand, exponent) as before. The CLI makes one proof per run and does not keep a tree.

## 42. A certified commitment: the proofs read the quantized weights, the commitment names the float model

2026-12-18, per piece since 2026-12-19. No independent review.

**What was missing.** The commitment of the quantized weights (section 35) binds the integers the device computes with, not
the floats they were rounded from: two float models with the same integers have the same commitment, and its id is not the
id of the float commitment. The commitment of the floats binds the model, but every proof against it repeats the
quantization of every weight (about 95 % of its memory for a large layer).

**The change.** `ModelCommitment::new_certified` (`ProverModel::new_certified`, CLI `commit --certified`) is the quantized
commitment (the same `root` and `weight_exponents`, so the proofs of `prove_quantized` are its proofs, unchanged) with a
`certificate`: the root `float_root` of the float commitment of the model, and a proof of

> the committed integers are `RNE(w * 2^kw)` of the floats committed under `float_root`, `kw` is the exponent of every
> weight tensor, and the biases of the two commitments are the same floats.

`id()` of a certified commitment is the id of the float commitment (`ModelCommitment::new(model).id()`): it names the
model. `VerifyingKey::new` checks the certificate (so does `verify`, which builds a key) and refuses the commitment if it
does not hold; `ModelCommitment::verify_certificate` is the check on its own. A verifier of forward passes deals with one
commitment and one proof per input, as before.

**The float commitment in chunks** (`kind::float_chunks`). The floats of a weight tensor of more than `2^24` weights are
committed as several chunks, each a whole number of input features (`floor(2^24 / n)` rows of the `[k, n]` tensor) with its
own three columns; a tensor of up to `2^24` weights is one chunk and its commitment is what it always was. **This changes
the float commitment (root and id) of a model with a layer of more than 2^24 weights.** The quantization of a chunk is a
component of its own (`Kind::Tensor` with `part`: its rows start at its first input feature), in a proof against the float
commitment as well. A float commitment may now have the layers the quantized one may have (`2^28` weights); a PROOF against
the floats keeps its limit of `2^26` weights per layer.

**How it is proven.** A stwo proof has one tree for a committed model, and the constraint framework of the pinned
revision four trees in all (`MAX_N_INTERACTIONS`; a first version with the float model as a fifth tree failed there); and
the quantization of all the floats of a large model does not fit the memory of one proof. So the certificate is several
proofs with ONE set of lookups:

* a proof per **piece** over the float commitment (tree 0 = the kept tree of `ModelCommitment::new`, of which the piece
  reads its own columns; `kind::certificate_layout`). A piece is a weight tensor, or one chunk of it: the component
  `Tensor` of those rows, the same code as in a proof against the float commitment (the float of a row is the committed
  one; `q` is its rounding at `kw`; the row that justifies `kw` is in one of the chunks), yielding `(tag_w, i, j, q)` once;
  with the last chunk of a layer its bias, yielded as the committed triple at `(layer, 0, j)` of the float relation
  (`Kind::BiasSide`); the range table and the table of powers of two of the piece;
* one proof over the quantized commitment (tree 0 = its kept tree; `kind::certificate_integers`): per layer
  `Kind::QCert`, every committed integer consuming `(tag_w, i, j, Q)` at its place, in the rows and slots `Kind::QWeights`
  reads (one zero trace column: a proof has no empty tree), and per bias a row that consumes its committed triple.

The transcript: the statement (the id of the float commitment, `float_root`, the root of the integers, the stated
exponents, the number of proofs), then the root of the TRACE of every proof, in their order, and only then the elements of
the lookups, one draw for all the proofs. From there each proof continues on its own copy of the transcript (its number,
its claimed sums, its lookup columns, its constants) as an ordinary stwo proof. The prover therefore builds the trace of
every piece twice: once to commit it (and drop it), once to prove the piece; the second commitment is compared with the
first. The verifier checks every proof, the first tree of each against `float_root` or `root`, the constants of each
(recomputed from the shapes) and that all claimed sums and the public terms (one "largest float" row per tensor that is not
all zero) add up to zero.

**Why it is sound** (argument, not a proof). The claimed sums of a proof are the sums of its own fractions (stwo, per
component). The elements of the lookups are drawn after everything a fraction is made of is fixed: both committed models
(their roots are in the statement), the `q` of every trace (the trace roots), the constants (functions of the statement).
Every place `(i, j)` of a tensor is a constant on both sides and occurs once on each (the chunks of a tensor are disjoint
rows, by their constants), so no tuple can repeat `p` times, and the total is zero only if `Q = q` at every place (up to
the soundness of LogUp, as everywhere). The same for the bias triples. Exactly one row of all the pieces of a tensor has
the flag `h` (the public sum has one such term per tensor), so `kw` is justified by a float of the tensor. That `q` is the
rounding of the committed float at `kw` is section 9 (the float commitment), unchanged. What is NOT covered, as for a float
commitment: `zero_exponents`, `dtype`, `layers` and `activation_bits` are stated by the commitment and hashed into its id;
a committer who states others gets another id, not a false certificate for the model's id.

**A proof that reads some columns of its model tree.** New for stwo here: a piece reads three (or six) of the columns of
the float tree and the tree can be taller than the trace of the piece. stwo samples only the columns a component names
(`Components::mask_points`), maps the queries onto a taller first tree (`prepare_preprocessed_query_positions`), and every
column of the tree is still opened at the queries (the Merkle leaves need them). The verifier here gives stwo the sizes of
ALL the columns of the tree, from the layers. Exercised by every test with more than one layer or chunk.

**The id is a claim until the certificate is checked.** `id()` hashes `float_root` without checking anything. A verifier
must not compare ids of a certified commitment it has not built a key for (or called `verify_certificate` on).

**Tests** (`r22_certified.rs`, 11; the networks: three dense layers with biases at 7 and 10 bits, and a convolution with
padding and a bias, an average pooling (packed weights), a max pooling and a dense layer; with every tensor as one chunk
and with chunks of 128 and 64 weights, so that 24 x 16 weights are three or six pieces).

* The chunks of a tensor and the pieces of a certificate; a chunked float commitment is another root, and a proof against
  it verifies.
* The id of the certified commitment is the id of the float commitment, its root and exponents those of the quantized
  one; proofs of `prove_quantized` verify against it (`verify`, `verify_with_key`, a kept tree); a proof against the floats
  does not. Tensors of 6 weights, of zeros (exponent 127) and above the rows of the range table certify.
* One changed bit of one weight (the integers stay the same) or of one bias: another id. The certificate of the one
  model under the float root of the other: refused.
* A changed commitment is refused by `verify_certificate`, by `VerifyingKey::new` and by `verify` of a valid proof: either
  root, every exponent by +1 and -1, the layers, an activation, the bias flag, the dtype, the width, the zero exponents,
  six changed bytes of the certificate, a longer, shorter and empty one, the certificate of another model, a certificate on
  a float commitment.
* A malicious committer (`ModelCommitment::certified_unchecked`): an integer off by one at three places of every tensor,
  a sign, two weights swapped, 200, the quantization at another exponent (-1, -2, +1: consistent integers, wrong
  exponent), another exponent alone, another bias in the quantized commitment; each with the forged integers in the trace
  of the quantization and with the honest ones there. Per network 34 to 37 of these gave a certificate, all refused by the
  verifier (the others have no proof at all: the prover's constraints fail).
* A forged trace (the hook of the prover): another integer, another sign, significand or exponent of a float, a
  multiplicity of the range table.
* A committer who writes its own constants (the weights of one row with multiplicity 0 on both sides, a committed integer
  off by one there): every constraint holds and the lookups cancel; refused by the commitment of the constants.

* A committer who proves over the trees of its own model and STATES the roots of another (the integers of another model
  under this name; these integers under another name; both): the certificate is made, and refused by the comparison of
  the first tree of every proof with the stated roots.

**Mutations of the verifier** (each run against `r22_certified.rs`, on the code as it is now):

* without the sum of the lookups: caught;
* without the comparison of the constants: NOT caught at first (no test forged constants); the test of a committer with
  its own constants was written for it, and shows the attack works without the check;
* without the comparison of the first trees with the stated roots: NOT caught at first (a changed root also changes the
  transcript, which hid the missing check); the test of the stated roots was written for it, and shows the attack works
  without the check;
* without the count of the floats that justify an exponent (in the version with lookups per piece, which had a flag
  per piece): caught by "the quantization at another exponent". The final version has no flag: one public term per tensor;
* without the trace roots in the transcript: caught, but only because honest certificates then fail (prover and verifier
  disagree); a test that a prover gains from lookups it knows before its trace is not written;
* without the stated exponents in the transcript: not caught, and no test is known for it (the exponents are constants of
  the constraints of the quantization, which fail for another exponent: the mixing is defence in depth).

**Measured** (32 threads, 503 GiB machine).

| model | certificate (once) | size | its check | a forward pass against it |
|---|---|---|---|---|
| VGG16, CIFAR-10 (15.2 M parameters, 16 pieces) | 103 s, 21 GiB | 18.9 MiB | 5.4 s | 2.5 s |
| VGG16, ImageNet (138 M parameters, 22 pieces; 25,088 x 4096 in 7 chunks) | 620 s, 76 GiB | 38.4 MiB | 31.5 s | 49.5 s |

For VGG16 on ImageNet: 101 s to build and commit the trace of every piece (the first pass), 56 s per full chunk of 2^24
weights in the second, 10.5 s for the proof over the integers. The memory is that of a chunk and of the two kept trees,
whatever the size of the model. The first version (the whole model in one proof per side, no chunks) took 283 s and
246 GiB for one layer of 16,384 x 4096 weights, and could not certify a layer of more than 2^26.

**Limits, not done.**

* The pieces are proven one after the other, and each trace is built twice (about a sixth of the time). They are
  independent after the lookups are drawn and could run side by side where the memory allows.
* A proof per piece, however small the layer: 16 of the 22 proofs of VGG16 are of layers of less than 2^23 weights. The
  size of the certificate is mostly the number of proofs (about 1 MiB each) and the width of the proof over the integers.
* The certificate is stored in the commitment document (hexadecimal in JSON: twice its size).
* A depthwise convolution of more than 2^24 weights cannot be certified (its integers are not in rows of input features).
* `verify` without a key checks the certificate at every call.
* A float commitment of a layer of more than 2^24 weights made before 2026-12-19 is not the commitment of that model now.
