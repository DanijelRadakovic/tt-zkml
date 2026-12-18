//! Round 9, reviewer of the BIAS of a layer (`acc = b_q + x @ w`, `b_q = RNE(b * 2^kexp)`, `kexp` the exponent of the accumulator).
//!
//! Full proofs, no device: honest witnesses from `NetworkWitness::simulate_full`, forgeries through `air::trace::HOOK` and
//! `prove_unchecked`. What the row-level test (tests/row_exhaustive.rs) cannot see is here: the LogUp link between the `Bias` component
//! and the rows of the matmul, the equality with the committed model, the edges of the supported range in whole proofs, and the
//! verifier on hostile statements.
//!
//! Tests whose comment starts with "FINDING" assert the CURRENT behaviour, which the reviewer considers wrong or worth a decision.

use std::panic::{AssertUnwindSafe, catch_unwind};

use stwo::core::fields::m31::BaseField;
use stwo::prover::backend::Column;
use stwo::prover::backend::simd::column::BaseColumn;

use tt_zkml::air::Kind;
use tt_zkml::air::kind::BCols;
use tt_zkml::air::spec::*;
use tt_zkml::air::trace::{CLAIMS_HOOK, HOOK, bias_row, fit_claims};
use tt_zkml::device::{Dtype, Layer};
use tt_zkml::proof::{self, ModelCommitment, Proof, ProveError, prove_unchecked, prove_witness};
use tt_zkml::witness::*;

type Cols = Vec<BaseColumn>;

fn floats(len: usize, seed: u32, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            lo + ((s >> 8) as f32 / (1u32 << 24) as f32) * (hi - lo)
        })
        .collect()
}

fn set_hook(f: impl Fn(&Kind, &mut Cols) + 'static) {
    HOOK.with(|h| *h.borrow_mut() = Some(Box::new(f)));
}

fn clear_hook() {
    HOOK.with(|h| *h.borrow_mut() = None);
}

fn no_skips(layers: usize) -> Vec<Option<i32>> {
    vec![Option::None; layers]
}

/// A network of ReLU / plain layers with random floats: `bias[l]` says which layers have a bias.
fn network(m: usize, dims: &[usize], acts: &[Activation], bias: &[bool], seed: u32, bits: u32) -> NetworkWitness {
    let layers = dims.len() - 1;
    let x = floats(m * dims[0], seed, -1.0, 1.0);
    let w: Vec<Vec<f32>> = (0..layers).map(|l| floats(dims[l] * dims[l + 1], seed + 17 * (l as u32 + 1), -1.0, 1.0)).collect();
    let b: Vec<Vec<f32>> = (0..layers).map(|l| if bias[l] { floats(dims[l + 1], seed + 1000 + l as u32, -1.0, 1.0) } else { Vec::new() }).collect();
    NetworkWitness::simulate_full(m, dims, acts, &x, &w, Dtype::F32, bits, &b, &no_skips(layers)).unwrap()
}

/// Recomputes the layers from `from` on as an honest prover of the forged accumulators of layer `from` would (layers without a table
/// activation): the exponents, the biases of the later layers at their (possibly new) exponents, the outputs.
fn recompute(w: &mut NetworkWitness, from: usize, forge: &dyn Fn(usize, &NetworkWitness, Vec<i32>) -> Vec<i32>) {
    let bits = w.specs[0].bits;
    for l in from..w.specs.len() {
        if l > from && w.specs[l].bias {
            let k = acc_exponent(&w.specs, l);
            w.b_q[l] = w.b_float[l].iter().map(|v| quantize_float_bits(v.to_bits(), k).expect("the forgery keeps the later biases in range")).collect();
        }
        let sources: Vec<Vec<i32>> = std::iter::once(w.q_x0.clone()).chain(w.out.iter().cloned()).collect();
        let refs: Vec<&[i32]> = sources.iter().map(|s| s.as_slice()).collect();
        let acc = accumulate(&w.specs, l, refs[l], &w.q_w[l], &w.b_q[l], &refs);
        let acc = forge(l, w, acc);
        w.specs[l].ko = choose_ko_for(&acc, bits);
        let spec = w.specs[l];
        w.pre[l] = acc.iter().map(|&a| activate(a, &spec)).collect();
        w.out[l] = w.pre[l].clone();
        w.acc[l] = acc;
    }
}

/// A proof in which the rows of the matmul of `layer` add `newb[row]` instead of the bias of their column. Everything else is what an
/// honest prover of those accumulators writes: the `Bias` component holds the honest rows of the committed bias, the requantizations and
/// the later layers follow the forged accumulators. Only the lookup of the bias (tag, column index, value, count) stands in the way.
fn prove_with_matmul_bias(honest: &NetworkWitness, layer: usize, newb: Vec<i32>) -> (NetworkWitness, Result<Proof, ProveError>) {
    let n = honest.specs[layer].n;
    assert!(honest.specs[layer].bias && newb.len() == honest.specs[layer].m * n);
    let mut w = honest.clone();
    let nb = newb.clone();
    recompute(&mut w, layer, &|l, w, acc| if l == layer { acc.iter().enumerate().map(|(r, a)| a - w.b_q[l][r % n] + nb[r]).collect() } else { acc });
    // The rows of the product check hold the forged accumulators. The attacker claims the values that make the check of every
    // row hold (`fit_claims`: the claimed combinations of the weights and `beta` are its to choose), so that the proof is built.
    let _ = newb;
    CLAIMS_HOOK.with(|h| {
        *h.borrow_mut() = Some(Box::new(move |trace, rand, claims| {
            if let Some(fitted) = fit_claims(trace, rand, layer, &claims[layer]) {
                claims[layer] = fitted;
            }
        }))
    });
    let proof = prove_unchecked(&w);
    CLAIMS_HOOK.with(|h| *h.borrow_mut() = None);
    (w, proof)
}

/// A forgery that only breaks a LOOKUP gives a proof (the prover does not check that the sums cancel), and the verifier must refuse it.
fn assert_rejected(forged: Result<Proof, ProveError>, public: &PublicInputs, what: &str) {
    match forged {
        Err(e) => panic!("{what}: the forgery was not even proven ({e}): the test would be vacuous"),
        Ok(p) => assert!(proof::verify(&p, public).is_err(), "SOUNDNESS BUG: the verifier accepted {what}"),
    }
}

/// A forgery that breaks a polynomial CONSTRAINT of a row: stwo's prover notices it itself (`ConstraintsNotSatisfied`, the quotient is not
/// a polynomial) and gives no proof; if it gives one, the verifier must refuse it. No other error is expected.
fn assert_unprovable(forged: Result<Proof, ProveError>, public: &PublicInputs, what: &str) {
    match forged {
        Err(ProveError::Prover(e)) => assert!(e.contains("ConstraintsNotSatisfied"), "{what}: {e}"),
        Err(e) => panic!("{what}: refused for another reason ({e}): the test would be vacuous"),
        Ok(p) => assert!(proof::verify(&p, public).is_err(), "SOUNDNESS BUG: the verifier accepted {what}"),
    }
}

/// The float `(-1)^sign * m * 2^(ep - 150)` (a normal float: `m` has bit 23, `ep` in 1 ..= 254).
fn float_of(sign: u32, m: u32, ep: i64) -> f32 {
    assert!((1 << 23..1 << 24).contains(&m) && (1..=254).contains(&ep), "m {m} ep {ep}");
    f32::from_bits((sign << 31) | ((ep as u32) << 23) | (m & 0x007f_ffff))
}

/// `RNE(m / 2^raw)` in exact integers (independent of the code under review).
fn rne(m: u32, raw: i64) -> i64 {
    let (num, den) = (m as i128, 1i128 << raw.min(100));
    let (fl, rem) = (num / den, num % den);
    (fl + (2 * rem > den || (2 * rem == den && fl % 2 == 1)) as i128) as i64
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// Soundness: the link between the Bias component and the matmul, and between the Bias component and the committed model
// ---------------------------------------------------------------------------------------------------------------------------------------

/// The helper itself: with the honest values the hooked proof verifies (so a rejection below is due to the forged values, not to the hook
/// or to `recompute`), and `recompute` reproduces the honest witness.
#[test]
fn control_the_hooked_honest_proof_verifies() {
    for bits in [BITS_NARROW, BITS_WIDE] {
        let honest = network(3, &[6, 5, 5, 4], &[Activation::Relu, Activation::None, Activation::None], &[true, true, false], 7, bits);
        let mut again = honest.clone();
        recompute(&mut again, 0, &|_, _, acc| acc);
        assert_eq!((&again.specs, &again.acc, &again.out, &again.b_q), (&honest.specs, &honest.acc, &honest.out, &honest.b_q));
        for layer in [0, 1] {
            let n = honest.specs[layer].n;
            let same: Vec<i32> = (0..honest.specs[layer].m * n).map(|r| honest.b_q[layer][r % n]).collect();
            let (w, p) = prove_with_matmul_bias(&honest, layer, same);
            assert_eq!(w.output(), honest.output());
            proof::verify(&p.unwrap(), &honest.public_inputs()).unwrap();
        }
    }
}

/// A matmul row can only add the bias of ITS column of ITS layer, as often as the batch has rows: the bias of the next column, of another
/// layer (same width), no bias, twice the bias, one row of the batch with another value, a value that only differs on one row by the
/// modulus-sized step `2^30`.
#[test]
fn a_matmul_row_reads_the_bias_of_its_column_and_layer() {
    for bits in [BITS_NARROW, BITS_WIDE] {
        let honest = network(3, &[6, 5, 5, 4], &[Activation::Relu, Activation::None, Activation::None], &[true, true, false], 11, bits);
        let public = honest.public_inputs();
        proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
        for layer in [0usize, 1] {
            let other = 1 - layer;
            let (m, n) = (honest.specs[layer].m, honest.specs[layer].n);
            let bq = honest.b_q[layer].clone();
            let cases: Vec<(&str, Vec<i32>)> = vec![
                ("the bias of the next column", (0..m * n).map(|r| bq[(r % n + 1) % n]).collect()),
                ("the bias of another layer", (0..m * n).map(|r| honest.b_q[other][r % n]).collect()),
                ("no bias", vec![0; m * n]),
                ("twice the bias", (0..m * n).map(|r| 2 * bq[r % n]).collect()),
                ("the negated bias", (0..m * n).map(|r| -bq[r % n]).collect()),
                ("one row of the batch with another bias", (0..m * n).map(|r| bq[r % n] + if r == n + 2 { 3000 } else { 0 }).collect()),
                ("one row of the batch without its bias", (0..m * n).map(|r| if r == 2 * n { 0 } else { bq[r % n] }).collect()),
                ("a bias that is the same for the whole batch but not the committed one", (0..m * n).map(|r| bq[r % n] + 1).collect()),
            ];
            for (what, newb) in cases {
                let changed = newb.iter().enumerate().any(|(r, v)| *v != bq[r % n]);
                assert!(changed, "{what}: the forgery changes nothing");
                let (w, forged) = prove_with_matmul_bias(&honest, layer, newb);
                assert!(w.acc != honest.acc, "{what}: the accumulators did not change");
                assert!(w.check().is_err());
                assert_rejected(forged, &public, &format!("{what} (layer {layer}, {bits} bits)"));
            }
        }
    }
}

/// The rows of the `Bias` component are the committed floats, row by row: a prover who writes valid rows of OTHER floats (the bias of
/// another column, a float of its own choice) and lets the matmul read them consistently is refused by the equality with the model tree.
#[test]
fn a_bias_row_is_the_committed_float_of_its_row() {
    for bits in [BITS_NARROW, BITS_WIDE] {
        let honest = network(3, &[6, 5, 5, 4], &[Activation::Relu, Activation::None, Activation::None], &[true, true, false], 23, bits);
        let public = honest.public_inputs();
        let layer = 1usize;
        let n = honest.specs[layer].n;
        let kexp = acc_exponent(&honest.specs, layer);
        // (a, b): the rows a and b carry each other's float; (c): row 0 carries a float of the prover's choice; (d) the same on a padding
        // row AND on a real row at once
        let own = 0.337f32;
        let own_q = quantize_float_bits(own.to_bits(), kexp).unwrap();
        let variants: Vec<(&str, Vec<(usize, f32, i32)>)> = vec![
            ("two bias rows swapped", vec![(1, honest.b_float[layer][3], honest.b_q[layer][3]), (3, honest.b_float[layer][1], honest.b_q[layer][1])]),
            ("a bias row of another float", vec![(0, own, own_q)]),
            ("a real row and a padding row of another float", vec![(2, own, own_q), (n + 1, own, own_q)]),
        ];
        for (what, rows) in variants {
            let mut w = honest.clone();
            for &(r, _, q) in &rows {
                if r < n {
                    w.b_q[layer][r] = q;
                }
            }
            assert_ne!(w.b_q, honest.b_q, "{what}: the forgery changes nothing");
            recompute(&mut w, layer, &|_, _, acc| acc);
            assert_ne!(w.acc, honest.acc);
            let hook_rows = rows.clone();
            set_hook(move |kind, cols| {
                let Kind::Bias { layer: l, kexp, .. } = kind else { return };
                if *l != layer {
                    return;
                }
                for &(r, v, q) in &hook_rows {
                    let row = bias_row(*kexp, &BCols::new(), r, float_parts(v), q).expect("a valid row of the other float");
                    for (i, x) in row.into_iter().enumerate() {
                        cols[i].set(r, x);
                    }
                }
            });
            let forged = prove_unchecked(&w);
            clear_hook();
            assert_unprovable(forged, &public, &format!("{what} ({bits} bits)"));
        }
        // control: the same hook with the honest floats verifies
        let (bf, bq) = (honest.b_float[layer].clone(), honest.b_q[layer].clone());
        set_hook(move |kind, cols| {
            let Kind::Bias { layer: l, kexp, .. } = kind else { return };
            if *l != layer {
                return;
            }
            for r in 0..n {
                let row = bias_row(*kexp, &BCols::new(), r, float_parts(bf[r]), bq[r]).unwrap();
                for (i, x) in row.into_iter().enumerate() {
                    cols[i].set(r, x);
                }
            }
        });
        let p = prove_unchecked(&honest);
        clear_hook();
        proof::verify(&p.unwrap(), &public).unwrap();
    }
}

/// A padding row of the `Bias` component (rows `n ..`) is free of the model's real floats, but nothing reads it: a prover who writes a
/// non-zero quantity into the q of a padding row (leaving the row otherwise as it is) gains nothing, and a matmul cannot read index `j >= n`.
/// Here: the padding row holds the forged bias of column 0 (q only: the row constraints then fail; with q = 0 kept it is the honest row).
#[test]
fn a_padding_row_of_the_bias_is_not_a_source() {
    let honest = network(3, &[6, 5, 4], &[Activation::Relu, Activation::None], &[true, false], 31, BITS_NARROW);
    let public = honest.public_inputs();
    let (m, n) = (honest.specs[0].m, honest.specs[0].n);
    let forged_q = honest.b_q[0][0] + 777;
    let newb: Vec<i32> = (0..m * n).map(|r| if r % n == 0 { forged_q } else { honest.b_q[0][r % n] }).collect();
    let mut w = honest.clone();
    let nb = newb.clone();
    recompute(&mut w, 0, &|l, w, acc| if l == 0 { acc.iter().enumerate().map(|(r, a)| a - w.b_q[l][r % n] + nb[r]).collect() } else { acc });
    assert_ne!(w.output(), honest.output());
    let _ = newb;
    set_hook(move |kind, cols| match kind {
        // rows n .. 15 of the bias component: q = the forged value (the only column a consumer would read)
        Kind::Bias { layer: 0, spec, .. } => {
            for r in spec.n..16 {
                cols[BCols::new().q].set(r, BaseField::from(forged_q));
            }
        }
        _ => {}
    });
    let forged = prove_unchecked(&w);
    clear_hook();
    assert_unprovable(forged, &public, "a bias taken from a padding row");
}

/// A layer WITHOUT a bias has no bias column: an accumulator with a constant added is refused (the matmul constraint), also when another
/// layer of the network has a bias the prover would like to borrow.
#[test]
fn a_layer_without_a_bias_cannot_add_one() {
    let honest = network(3, &[6, 5, 5, 4], &[Activation::Relu, Activation::None, Activation::None], &[true, false, true], 37, BITS_NARROW);
    let public = honest.public_inputs();
    let mut w = honest.clone();
    recompute(&mut w, 1, &|l, w, acc| if l == 1 { acc.iter().enumerate().map(|(r, a)| a + w.b_q[0][r % 5]).collect() } else { acc });
    assert_ne!(w.output(), honest.output());
    assert_unprovable(prove_unchecked(&w), &public, "the bias of layer 0 added in layer 1, which has none");
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// Completeness at the edges of the bias quantization, in whole proofs
// ---------------------------------------------------------------------------------------------------------------------------------------

/// A one-layer network whose accumulator has the exponent `kx + kw` of inputs and weights of magnitude 1 (12 for 7 bits, 15 for 10), with
/// the given biases.
fn edge_net(bits: u32, biases: &dyn Fn(i64) -> Vec<f32>) -> (Result<NetworkWitness, WitnessError>, i64) {
    let (m, k) = (2usize, 4usize);
    let mut x = floats(m * k, 5, -1.0, 1.0);
    x[0] = 1.0;
    let probe = NetworkWitness::simulate_full(m, &[k, 1], &[Activation::None], &x, &[vec![1.0, 0.5, -0.25, 0.125]], Dtype::F32, bits, &[], &[]).unwrap();
    let kexp = acc_exponent(&probe.specs, 0);
    let b = biases(kexp);
    let n = b.len();
    let mut w = floats(k * n, 6, -1.0, 1.0);
    w[0] = 1.0;
    (NetworkWitness::simulate_full(m, &[k, n], &[Activation::None], &x, &[w], Dtype::F32, bits, &[b], &[Option::None]), kexp)
}

/// Every kind of bias float at every kind of shift proves and verifies, and the quantized value is the exact rounding: zero, negative
/// zero, denormals, floats far below one unit (shift above 25), the shifts 24 and 25, ties to even in both directions, both signs, the
/// largest supported magnitude below 2^23, with padding rows (13 biases in 16 rows).
#[test]
fn bias_edge_cases_prove_and_verify() {
    for bits in [BITS_NARROW, BITS_WIDE] {
        // (raw shift, significand)
        let cases: Vec<(i64, u32)> = vec![
            (1, (1 << 24) - 3), // 8388606.5: tie, to the even 8388606 (the largest magnitude below 2^23)
            (1, 1 << 23),
            (2, (1 << 23) + 2), // 2097152.5: tie down
            (2, (1 << 23) + 6), // 2097153.5: tie up
            (7, (1 << 23) + 64),
            (24, 1 << 23), // 0.5: tie to 0
            (24, (1 << 23) + 1), // just above 0.5: 1
            (24, (1 << 24) - 1),
            (25, (1 << 24) - 1), // below 0.5: 0 (the clamped shift)
            (60, (1 << 23) + 12345),
        ];
        let expected = std::cell::RefCell::new(Vec::new());
        let (w, kexp) = edge_net(bits, &|kexp| {
            let mut b = Vec::new();
            let mut e = Vec::new();
            for (i, &(raw, m)) in cases.iter().enumerate() {
                let sign = (i % 2) as u32;
                b.push(float_of(sign, m, 150 - kexp - raw));
                e.push(if sign == 1 { -rne(m, raw) } else { rne(m, raw) });
            }
            b.extend([0.0, -0.0, f32::from_bits(5), -f32::from_bits(0x007f_ffff)]);
            e.extend([0, 0, 0, 0]);
            *expected.borrow_mut() = e;
            b
        });
        let w = w.unwrap_or_else(|e| panic!("{bits} bits (kexp {kexp}): {e}"));
        w.check().unwrap();
        let got: Vec<i64> = w.b_q[0].iter().map(|&q| q as i64).collect();
        assert_eq!(got, *expected.borrow(), "{bits} bits");
        assert!(got.iter().all(|q| q.abs() < 1 << BIAS_BITS));
        let public = w.public_inputs();
        let p = prove_witness(&w).unwrap();
        proof::verify(&p, &public).unwrap();
        // and the output is not that of the network without the bias (the bias is really in the statement)
        let mut other = w.b_float.clone();
        other[0][1] = 0.0;
        let model = ModelCommitment::from_floats_full(Dtype::F32, public.model.layers.clone(), &w.w_float, &other, bits).unwrap();
        assert!(proof::verify(&p, &PublicInputs { model, input: public.input.clone() }).is_err());
    }
}

/// The accumulator's exponent at both ends of the range `validate_exponents` allows for a layer with a bias, -122 and 127: honest proofs
/// verify (the shift of a float is then as large as 271, resp. the padding rows have the shift 22), and one step outside is refused by the
/// prover, not proven wrongly. (Since 2026-12-16 the output of a statement is a float: a layer whose accumulators are at 2^122 cannot be
/// the last one, its outputs would pass the largest f32. Such a network is refused for the exponent of its output; with a second layer
/// that scales the values down it is proven.)
#[test]
fn bias_at_the_extreme_exponents_of_the_accumulator() {
    let (m, k, n) = (2usize, 3usize, 3usize);
    // (scale of the inputs, scale of the weights, biases, the expected exponent of the accumulator or None if unsupported)
    let two = |e: i32| 2f32.powi(e);
    let cases: Vec<(f32, f32, Vec<f32>, Option<i64>)> = vec![
        // inputs up to 2^68 (kx = -62), weights up to 2^66 (kw = -60): every finite float is a bias; f32::MAX has the shift 18
        (two(68), two(66), vec![f32::MAX, -1.0, f32::from_bits(1)], Some(-122)),
        (two(68), two(67), vec![f32::MAX, -1.0, f32::from_bits(1)], None), // -123
        // inputs up to 2^-114 (kx = 120), weights up to 0.5 (kw = 7): only tiny biases fit
        (two(-114), 0.5, vec![float_of(0, (1 << 23) + 77, 20), float_of(1, (1 << 24) - 1, 22 - 1), 0.0], Some(127)),
        (two(-114), 0.25, vec![0.0, 0.0, 0.0], None), // 128: refused even with a zero bias
    ];
    for (i, (sx, sw, b, want)) in cases.into_iter().enumerate() {
        let x: Vec<f32> = floats(m * k, 3, -1.0, 1.0).iter().enumerate().map(|(i, v)| if i == 0 { sx } else { v * sx }).collect();
        let w: Vec<f32> = floats(k * n, 4, -1.0, 1.0).iter().enumerate().map(|(i, v)| if i == 0 { sw } else { v * sw }).collect();
        let sim = NetworkWitness::simulate_full(m, &[k, n], &[Activation::None], &x, &[w.clone()], Dtype::F32, BITS_NARROW, &[b.clone()], &[Option::None]);
        match want {
            Some(kexp) => {
                let wit;
                if kexp < 0 {
                    // the outputs of this layer are beyond the floats: not a network, as its last layer
                    let e = sim.err().expect("outputs beyond the largest float are a statement").to_string();
                    assert!(e.contains("exponent of the output"), "case {i}: {e}");
                    let down: Vec<f32> = floats(n * n, 5, -1.0, 1.0).iter().map(|v| v * 2f32.powi(-64)).collect();
                    wit = NetworkWitness::simulate_full(m, &[k, n, n], &[Activation::None, Activation::None], &x, &[w, down], Dtype::F32, BITS_NARROW, &[b, vec![]], &[Option::None, Option::None])
                        .unwrap_or_else(|e| panic!("case {i}: {e}"));
                } else {
                    wit = sim.unwrap_or_else(|e| panic!("case {i}: {e}"));
                }
                assert_eq!(acc_exponent(&wit.specs, 0), kexp, "case {i}");
                wit.check().unwrap();
                proof::verify(&prove_witness(&wit).unwrap(), &wit.public_inputs()).unwrap();
            }
            Option::None => assert!(sim.is_err(), "case {i}: an accumulator exponent outside -122 ..= 127 has a witness"),
        }
    }
}

/// R9-B1, FIXED (2026-12-15): the range of a quantized bias is `|b_q| < 2^23` (spec.rs `BIAS_BITS`; the device host refuses a run with
/// `|b_q| >= 2^23`), and a float with the shift 1 and the significand `2^24 - 1` rounds UP (a tie, to even) to exactly `2^23`. Such a
/// bias had a witness and a proof; now `quantize_float_bits` returns `None` for it, there is no witness, and the bias row has the
/// range check `2^23 - 1 - qa >= 0` (`BCols::top`; the row test of `row_exhaustive.rs` offers the value to the constraints).
#[test]
fn a_bias_that_rounds_to_2_pow_23_is_refused() {
    for bits in [BITS_NARROW, BITS_WIDE] {
        for sign in [0u32, 1] {
            let (w, kexp) = edge_net(bits, &|kexp| vec![float_of(sign, (1 << 24) - 1, 150 - kexp - 1), 0.25]);
            assert!(w.is_err(), "{bits} bits, sign {sign}: a bias of 2^23 has a witness");
            let f = float_of(sign, (1 << 24) - 1, 150 - kexp - 1);
            assert_eq!(quantize_float_bits(f.to_bits(), kexp), Option::None);
            // and no row: neither with the correct rounding 2^23 nor with the value below it
            let q = if sign == 1 { -(1i32 << BIAS_BITS) } else { 1 << BIAS_BITS };
            assert!(bias_row(kexp as i32, &BCols::new(), 0, float_parts(f), q).is_err());
            assert!(bias_row(kexp as i32, &BCols::new(), 0, float_parts(f), q - q.signum()).is_err());
            // control: the largest magnitude below 2^23, from the significand 2^24 - 2, is proven
            let (w, kexp) = edge_net(bits, &|kexp| vec![float_of(sign, (1 << 24) - 2, 150 - kexp - 1), 0.25]);
            let w = w.unwrap();
            assert_eq!(w.b_q[0][0].unsigned_abs(), (1 << BIAS_BITS) - 1, "kexp {kexp}");
            w.check().unwrap();
            assert!(proof::verify(&prove_witness(&w).unwrap(), &w.public_inputs()).is_ok());
        }
    }
    // control: one unit in the last place more needs a left shift and has no witness
    let (w, _) = edge_net(BITS_NARROW, &|kexp| vec![float_of(0, 1 << 23, 150 - kexp), 0.25]);
    assert!(w.is_err());
}

/// R9-B2, FIXED (2026-12-15): with a bias the accumulator of a layer can exceed what the largest right shift of a plain layer covers
/// (`127 * 127 * 8192 < 127 * 2^20`; a bias adds up to 2^23 to that). An honest execution with K at its maximum, saturated inputs and
/// weights and a bias of 2^22 units needs the shift 21 (7 bits) or 19 (10 bits), which had no proof. `MAX_SHIFT` is 22 and
/// `MAX_SHIFT_WIDE` 20 now, and it is proven.
#[test]
fn a_saturated_layer_with_a_large_bias_is_proven() {
    // (8192 inputs: the limit of every 7-bit layer when this was found, and still the one of a layer with a skip connection)
    for (bits, k, plain_shift) in [(BITS_NARROW, MAX_K_SKIP, 20i32), (BITS_WIDE, MAX_K_WIDE, 18)] {
        let run = |bias_units: i64| {
            // inputs of qmax and weights of 127 everywhere: both exponents are 0, q_x = qmax, q_w = 127, and a bias float is its own value
            let (x, w) = (vec![((1 << bits) - 1) as f32; k], vec![127.0f32; k]);
            let sim = NetworkWitness::simulate_full(1, &[k, 1], &[Activation::None], &x, &[w], Dtype::F32, bits, &[vec![bias_units as f32]], &[Option::None]);
            if let Ok(w) = &sim {
                assert_eq!((acc_exponent(&w.specs, 0), w.q_x0[0], w.q_w[0][0]), (0, (1 << bits) - 1, 127));
            }
            sim
        };
        // control: a small bias is fine
        let small = run(1000).unwrap();
        small.check().unwrap();
        assert_eq!(small.specs[0].ko, -plain_shift);
        // 2^22 units (below the limit 2^23 of a bias), of either sign: the accumulator is above qmax * 2^plain_shift
        for sign in [1i64, -1] {
            let large = run(sign * (1 << 22)).unwrap();
            assert_eq!(large.b_q[0][0] as i64, sign * (1 << 22));
            assert_eq!(large.specs[0].ko, if sign > 0 { -plain_shift - 1 } else { -plain_shift }, "{bits} bits, sign {sign}");
            large.check().unwrap();
            let proof = prove_witness(&large).unwrap();
            proof::verify(&proof, &large.public_inputs()).unwrap();
            let mut forged = proof.clone();
            forged.bump_output(0, 1);
            assert!(proof::verify(&forged, &large.public_inputs()).is_err());
        }
    }
}

/// R9-B3, FIXED: a network whose first layer has a bias, on an all-zero input (a blank image). The exponent of an all-zero tensor is the
/// mark 127; in the chain of exponents an all-zero input counts as the nominal exponent of an input of the range [-1, 1)
/// (`input_exponent`: the bits of the activations; it counted as 0 until 2026-12-15): the accumulator has that exponent plus the
/// weights', the bias is quantized there, and the execution is proven. Before, the chain was 127 off and the statement was refused (as the device's
/// host refused the run).
#[test]
fn an_all_zero_input_of_a_layer_with_a_bias_is_proven() {
    let (m, k, n) = (2usize, 4usize, 3usize);
    let w = floats(k * n, 9, -1.0, 1.0);
    for bits in [BITS_NARROW, BITS_WIDE] {
        for b in [vec![0.1f32, -0.2, 0.3], vec![0.0; 3]] {
            let zero = NetworkWitness::simulate_full(m, &[k, n], &[Activation::None], &vec![0.0; m * k], &[w.clone()], Dtype::F32, bits, &[b.clone()], &[Option::None]).unwrap();
            zero.check().unwrap();
            let s = zero.specs[0];
            assert_eq!(s.kx, 127, "the input is all zero");
            assert_eq!(acc_exponent(&zero.specs, 0), bits as i64 + s.kw as i64, "the accumulator has the nominal exponent of the input plus the weights'");
            // the accumulator of every row is the bias at that exponent
            let want: Vec<i32> = b.iter().map(|v| quantize_float_bits(v.to_bits(), bits as i64 + s.kw as i64).unwrap()).collect();
            assert_eq!(zero.b_q[0], want);
            assert!(zero.acc[0].chunks(n).all(|row| row == want));
            let proof = prove_witness(&zero).unwrap();
            proof::verify(&proof, &zero.public_inputs()).unwrap();
            // and it is a statement like any other: another output is refused
            if want.iter().any(|&v| v != 0) {
                let mut forged = proof.clone();
                forged.bump_output(0, 1);
                assert!(proof::verify(&forged, &zero.public_inputs()).is_err());
            }
        }
        // a deeper network: the bias only on the last layer, so that the layers before it are all zero as well (their `ko` is the mark)
        let ws = vec![floats(k * k, 11, -1.0, 1.0), floats(k * k, 12, -1.0, 1.0), floats(k * n, 13, -1.0, 1.0)];
        let deep = NetworkWitness::simulate_full(m, &[k, k, k, n], &[Activation::Relu, Activation::None, Activation::None], &vec![0.0; m * k], &ws, Dtype::F32, bits,
            &[vec![], vec![], vec![0.25, -0.5, 0.125]], &[Option::None; 3]).unwrap();
        assert_eq!((deep.specs[0].ko, deep.specs[1].ko), (127, 127));
        assert!(deep.output().iter().any(|&v| v != 0), "the output is the bias");
        proof::verify(&prove_witness(&deep).unwrap(), &deep.public_inputs()).unwrap();
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// The statement and the verifier
// ---------------------------------------------------------------------------------------------------------------------------------------

/// Hostile statements: the exponents of a proof decide the exponent of the bias quantization, a constant of the constraints. Every
/// rewrite of the exponents or of the bias flags of an honest proof is refused, and never by a panic (also where the accumulator's
/// exponent leaves `-122 ..= 127`, which `layout` would only clamp).
#[test]
fn hostile_exponents_and_bias_flags_are_refused_without_a_panic() {
    let honest = network(3, &[6, 5, 5, 4], &[Activation::Relu, Activation::None, Activation::None], &[true, true, true], 43, BITS_NARROW);
    let public = honest.public_inputs();
    let proof = prove_witness(&honest).unwrap();
    proof::verify(&proof, &public).unwrap();
    let mut variants: Vec<(String, Proof)> = Vec::new();
    let mut push = |what: String, f: &dyn Fn(&mut Proof)| {
        let mut p = proof.clone();
        f(&mut p);
        variants.push((what, p));
    };
    for kx in [-122, -61, 0, 5, 7, 100, 127, -123, 128, i32::MIN, i32::MAX] {
        push(format!("kx = {kx}"), &|p| p.specs.iter_mut().for_each(|s| s.kx = kx));
    }
    for l in 0..3 {
        for kw in [-122, -61, -1, 0, 7, 100, 126, 127, -123, 128, i32::MIN, i32::MAX] {
            push(format!("kw[{l}] = {kw}"), &|p| p.specs[l].kw = kw);
        }
        for ko in [-20, -19, -1, 0, 6, 127, 40, 41, i32::MIN, i32::MAX] {
            push(format!("ko[{l}] = {ko}"), &|p| p.specs[l].ko = ko);
        }
        push(format!("layer {l} without its bias"), &|p| p.specs[l].bias = false);
    }
    push("every exponent at its smallest".into(), &|p| p.specs.iter_mut().for_each(|s| (s.kx, s.kw, s.ko) = (-122, -122, -20)));
    push("every exponent at its largest".into(), &|p| p.specs.iter_mut().for_each(|s| (s.kx, s.kw, s.ko) = (127, 127, 127)));
    push("accumulator exponents of -1000 and below".into(), &|p| p.specs.iter_mut().for_each(|s| (s.kx, s.kw, s.ko) = (-122, -122, -20)));
    drop(push);
    for (what, p) in variants {
        if p.specs == proof.specs {
            continue;
        }
        let result = catch_unwind(AssertUnwindSafe(|| proof::verify(&p, &public)));
        match result {
            Err(_) => panic!("ROBUSTNESS BUG: the verifier panics on {what}"),
            Ok(r) => assert!(r.is_err(), "SOUNDNESS BUG: the verifier accepts the statement with {what}"),
        }
        // and through the binary encoding
        if let Ok(q) = Proof::from_bytes(&p.to_bytes()) {
            assert!(catch_unwind(AssertUnwindSafe(|| proof::verify(&q, &public))).is_ok_and(|r| r.is_err()), "{what} (decoded)");
        }
    }
    // a plain model's proof with a bias flag added, and a model with a bias against a proof of the plain one
    let plain = network(3, &[6, 5, 5, 4], &[Activation::Relu, Activation::None, Activation::None], &[false; 3], 43, BITS_NARROW);
    let plain_proof = prove_witness(&plain).unwrap();
    proof::verify(&plain_proof, &plain.public_inputs()).unwrap();
    let mut p = plain_proof.clone();
    p.specs[1].bias = true;
    assert!(catch_unwind(AssertUnwindSafe(|| proof::verify(&p, &plain.public_inputs()))).is_ok_and(|r| r.is_err()));
    assert!(proof::verify(&plain_proof, &public).is_err());
    assert!(proof::verify(&proof, &plain.public_inputs()).is_err());
}

/// The root of the model tree does not say which columns are weights and which a bias: a layer `1 -> 16` with a bias and the two layers
/// `1 -> 16 -> 1` without one commit the same columns (documented: "the whole struct is the commitment"). The ids differ, and a proof of
/// one is not a proof of the other.
#[test]
fn weights_and_bias_share_a_root_but_not_an_id() {
    let w0 = floats(16, 71, -1.0, 1.0);
    let b0 = floats(16, 72, -1.0, 1.0);
    let layer = |i: u32, o: u32, bias: bool| Layer { in_features: i, out_features: o, activation: Activation::None, bias, skip_from: Option::None, geo: Default::default(), input_from: Option::None };
    let with_bias = ModelCommitment::from_floats_full(Dtype::F32, vec![layer(1, 16, true)], &[w0.clone()], &[b0.clone()], BITS_NARROW).unwrap();
    let two_layers = ModelCommitment::from_floats_full(Dtype::F32, vec![layer(1, 16, false), layer(16, 1, false)], &[w0.clone(), b0.clone()], &[], BITS_NARROW).unwrap();
    assert_eq!(with_bias.root, two_layers.root); // (as documented for shapes; here for weights against a bias)
    assert_ne!(with_bias.id(), two_layers.id());
    // the bias flag alone changes the id, with the root unchanged
    let mut flagged = two_layers.clone();
    flagged.layers[0].bias = true;
    assert_ne!(flagged.id(), two_layers.id());
    // a proof of the model with the bias does not verify against the other reading of the same root, and vice versa
    let x = floats(3, 73, -1.0, 1.0);
    let a = NetworkWitness::simulate_full(3, &[1, 16], &[Activation::None], &x, &[w0.clone()], Dtype::F32, BITS_NARROW, &[b0.clone()], &[Option::None]).unwrap();
    assert_eq!(a.public_inputs().model, with_bias);
    let pa = prove_witness(&a).unwrap();
    proof::verify(&pa, &a.public_inputs()).unwrap();
    assert!(catch_unwind(AssertUnwindSafe(|| proof::verify(&pa, &PublicInputs { model: two_layers.clone(), input: x.clone() }))).is_ok_and(|r| r.is_err()));
    let b = NetworkWitness::simulate_full(3, &[1, 16, 1], &[Activation::None, Activation::None], &x, &[w0, b0], Dtype::F32, BITS_NARROW, &[], &[]).unwrap();
    assert_eq!(b.public_inputs().model, two_layers);
    let pb = prove_witness(&b).unwrap();
    proof::verify(&pb, &b.public_inputs()).unwrap();
    assert!(catch_unwind(AssertUnwindSafe(|| proof::verify(&pb, &PublicInputs { model: with_bias, input: x }))).is_ok_and(|r| r.is_err()));
}
