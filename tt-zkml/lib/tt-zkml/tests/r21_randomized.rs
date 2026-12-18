//! The randomized product check (`Kind::Dot`, `Kind::WRows`, `Rand`): the products of a layer are not in the trace; a row per
//! output position shows one random combination of its outputs, with combinations of the weights that the prover claims and
//! the lookups tie to the committed weights. The tests play a prover with wrong accumulators, wrong weights or wrong claims.
#![cfg(feature = "forgery")]

use stwo::core::fields::m31::BaseField;
use stwo::core::fields::qm31::SecureField;
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::Column;
use tt_zkml::air::spec::*;
use tt_zkml::air::trace::{fit_claims, CLAIMS_HOOK, HOOK};
use tt_zkml::air::{layout, Kind, Rand};
use tt_zkml::device::{Activation, Dtype, Layer};
use tt_zkml::modelfile::ModelFile;
use tt_zkml::proof::{self, prove_unchecked, prove_witness, Proof, ProveError};
use tt_zkml::witness::*;

fn floats(len: usize, seed: u32, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            lo + ((s >> 8) as f32 / (1u32 << 24) as f32) * (hi - lo)
        })
        .collect()
}

/// A network of fully connected layers; `bias[l]` says which layers have a bias.
fn network(m: usize, dims: &[usize], acts: &[Activation], bias: &[bool], seed: u32, bits: u32) -> NetworkWitness {
    let layers = dims.len() - 1;
    let x = floats(m * dims[0], seed, -1.0, 1.0);
    let w: Vec<Vec<f32>> = (0..layers).map(|l| floats(dims[l] * dims[l + 1], seed + 17 * (l as u32 + 1), -1.0, 1.0)).collect();
    let b: Vec<Vec<f32>> = (0..layers).map(|l| if bias[l] { floats(dims[l + 1], seed + 1000 + l as u32, -1.0, 1.0) } else { Vec::new() }).collect();
    NetworkWitness::simulate_full(m, dims, acts, &x, &w, Dtype::F32, bits, &b, &vec![Option::None; layers]).unwrap()
}

/// The layers from `from` on as an honest prover of the forged accumulators of layer `from` writes them (and with the weights
/// `weights` in place of the committed ones, if given): the exponents, the later biases, the outputs.
fn recompute(w: &mut NetworkWitness, from: usize, weights: Option<&[i32]>, forge: &dyn Fn(Vec<i32>) -> Vec<i32>) {
    let bits = w.specs[0].bits;
    for l in from..w.specs.len() {
        if l > from && w.specs[l].bias {
            let k = acc_exponent(&w.specs, l);
            w.b_q[l] = w.b_float[l].iter().map(|v| quantize_float_bits(v.to_bits(), k).expect("the forgery keeps the later biases in range")).collect();
        }
        let sources: Vec<Vec<i32>> = std::iter::once(w.q_x0.clone()).chain(w.out.iter().cloned()).collect();
        let refs: Vec<&[i32]> = sources.iter().map(|s| s.as_slice()).collect();
        let q_w = if l == from { weights.unwrap_or(&w.q_w[l]) } else { &w.q_w[l] };
        let acc = accumulate(&w.specs, l, refs[l], q_w, &w.b_q[l], &refs);
        let acc = if l == from { forge(acc) } else { acc };
        w.specs[l].ko = choose_ko_for(&acc, bits);
        let spec = w.specs[l];
        w.pre[l] = acc.iter().map(|&a| activate(a, &spec)).collect();
        w.out[l] = w.pre[l].clone();
        w.acc[l] = acc;
    }
}

/// Proves with the claims of `layer` fitted to the rows of its product check as the trace holds them: the attacker's best claims.
fn prove_with_fitted_claims(w: &NetworkWitness, layer: usize) -> (Result<Proof, ProveError>, bool) {
    let fitted = std::rc::Rc::new(std::cell::Cell::new(false));
    let flag = fitted.clone();
    CLAIMS_HOOK.with(|h| {
        *h.borrow_mut() = Some(Box::new(move |trace, rand, claims| {
            if let Some(c) = fit_claims(trace, rand, layer, &claims[layer]) {
                flag.set(c != claims[layer]);
                claims[layer] = c;
            }
        }))
    });
    let proof = prove_unchecked(w);
    CLAIMS_HOOK.with(|h| *h.borrow_mut() = Option::None);
    (proof, fitted.get())
}

fn unprovable(r: &Result<Proof, ProveError>) -> bool {
    matches!(r, Err(ProveError::Prover(e)) if e.contains("ConstraintsNotSatisfied"))
}

fn lookups_fail(proof: &Proof, public: &PublicInputs) -> bool {
    matches!(proof::verify(proof, public), Err(e) if format!("{e:?}").contains("the lookups do not cancel"))
}

/// Which layers have the check: every layer with weights but a depthwise convolution; and what a proof carries for them.
#[test]
fn the_layers_with_the_check_and_their_claims() {
    let w = network(3, &[12, 9, 5], &[Activation::Relu, Activation::None], &[true, false], 3, BITS_NARROW);
    let kinds = layout(&w.specs);
    assert_eq!(kinds.iter().filter(|k| matches!(k, Kind::Dot { .. })).count(), 2);
    assert_eq!(kinds.iter().filter(|k| matches!(k, Kind::WRows { .. })).count(), 2);
    assert!(!kinds.iter().any(|k| matches!(k, Kind::Matmul { .. } | Kind::SkipAdd { .. })));
    // a row per row of the batch (3 -> 16 rows), k inputs and n outputs; a row per input feature with its n weights
    for k in &kinds {
        match k {
            Kind::Dot { layer: 0, .. } => assert_eq!((k.log_size(), k.n_cols()), (4, 12 + 9)),
            Kind::WRows { layer: 0, .. } => assert_eq!((k.log_size(), k.n_cols()), (4, 9)),
            Kind::WRows { layer: 1, .. } => assert_eq!((k.log_size(), k.n_cols()), (4, 5)),
            _ => {}
        }
    }
    let proof = prove_witness(&w).unwrap();
    proof::verify(&proof, &w.public_inputs()).unwrap();
    // u_t for every input feature, and beta for the layer with a bias
    assert_eq!(proof.product_claims.iter().map(|c| c.len()).collect::<Vec<_>>(), vec![12 + 1, 9]);
    assert_eq!((Rand::claims_of(&w.specs[0]), Rand::claims_of(&w.specs[1])), (13, 9));
    // a pooling as a depthwise convolution keeps the component with a row per output element, and has no claims
    let model = ModelFile {
        dtype: Dtype::F32,
        layers: vec![Layer::conv2d(6, 6, 1, 3, 2, Activation::Relu), Layer::avg_pool2d(4, 4, 2), Layer::flat(2, 2, 2, 3, Activation::None)],
        weights: vec![floats(18, 5, -0.5, 0.5), Layer::avg_pool_weights(2), floats(24, 6, -0.5, 0.5)],
        activation_bits: 7,
        biases: Vec::new(),
    };
    let w = NetworkWitness::simulate_model(&model, 2, &floats(72, 7, -1.0, 1.0)).unwrap();
    let kinds = layout(&w.specs);
    assert!(kinds.iter().any(|k| matches!(k, Kind::Matmul { layer: 1, .. })) && !kinds.iter().any(|k| matches!(k, Kind::Dot { layer: 1, .. })));
    let proof = prove_witness(&w).unwrap();
    proof::verify(&proof, &w.public_inputs()).unwrap();
    assert_eq!(proof.product_claims.iter().map(|c| c.len()).collect::<Vec<_>>(), vec![9, 0, 8]);
}

/// An accumulator that is not the dot product, in a witness that is consistent in everything else (the requantization and the
/// later layers follow it). With the honest claims the check of its row fails: no proof. With the claims fitted to the rows
/// (the batch has fewer rows than the layer has inputs, so claims that satisfy every row exist) the proof is built, and the
/// verifier refuses it: the claims are not the combinations of the committed weights.
#[test]
fn a_wrong_accumulator_is_refused_whatever_the_claims() {
    for bits in [BITS_NARROW, BITS_WIDE] {
        // (the last two: against the commitment of the quantized weights, whose rows are the rows of weights of the check)
        for (bias, layer, quantized) in [(false, 0usize, false), (true, 0, false), (false, 1, false), (true, 1, false), (true, 0, true), (false, 1, true)] {
            let honest = network(3, &[10, 8, 6], &[Activation::Relu, Activation::None], &[bias, bias], 11 + layer as u32, bits);
            let honest = if quantized { honest.for_quantized_commitment() } else { honest };
            let public = honest.public_inputs();
            proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
            for (what, at, delta) in [("one accumulator off by one", 5usize, 1i32), ("one accumulator off by a lot", 0, -40000), ("the last accumulator", 3 * honest.specs[layer].n - 1, 7)] {
                let mut w = honest.clone();
                recompute(&mut w, layer, Option::None, &|mut acc| {
                    acc[at] += delta;
                    acc
                });
                assert_ne!(w.acc, honest.acc);
                assert!(w.check().is_err());
                let ctx = format!("{what}, layer {layer}, bias {bias}, {bits} bits, quantized commitment {quantized}");
                assert!(unprovable(&prove_unchecked(&w)), "{ctx}: with the honest claims the row of the check does not hold");
                let (forged, fitted) = prove_with_fitted_claims(&w, layer);
                assert!(fitted, "{ctx}: the attacker has claims that fit");
                let forged = forged.unwrap_or_else(|e| panic!("{ctx}: the fitted claims satisfy every row, the proof is built ({e})"));
                assert!(lookups_fail(&forged, &public), "SOUNDNESS BUG: {ctx}: accepted with fitted claims");
            }
            // two accumulators of one row moved against each other (their plain sum is unchanged: the coefficients differ)
            let mut w = honest.clone();
            recompute(&mut w, layer, Option::None, &|mut acc| {
                acc[1] += 9;
                acc[2] -= 9;
                acc
            });
            assert!(unprovable(&prove_unchecked(&w)), "layer {layer}: two accumulators of a row moved against each other");
        }
    }
}

/// The same for a convolution (with padding) and for the layer on its feature map.
#[test]
fn a_wrong_accumulator_of_a_convolution_is_refused() {
    let model = ModelFile {
        dtype: Dtype::F32,
        layers: vec![Layer::conv2d(5, 5, 2, 3, 4, Activation::Relu).with_padding(1), Layer::flat(5, 5, 4, 6, Activation::None)],
        weights: vec![floats(18 * 4, 21, -0.5, 0.5), floats(100 * 6, 22, -0.5, 0.5)],
        activation_bits: 7,
        biases: Vec::new(),
    };
    let honest = NetworkWitness::simulate_model(&model, 1, &floats(50, 23, -1.0, 1.0)).unwrap();
    let public = honest.public_inputs();
    proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
    for layer in [0usize, 1] {
        let mut w = honest.clone();
        w.acc[layer][2] += 1;
        // (the requantization of the forged accumulator may no longer give the committed output: unchecked, the prover goes on)
        assert!(w.check().is_err());
        assert!(unprovable(&prove_unchecked(&w)), "layer {layer}: the honest claims");
        let (forged, _) = prove_with_fitted_claims(&w, layer);
        match forged {
            // (25 positions and 18 inputs: the rows of the convolution may have no common claims)
            Err(e) => assert!(unprovable(&Err(e))),
            Ok(p) => assert!(proof::verify(&p, &public).is_err(), "SOUNDNESS BUG: layer {layer}"),
        }
    }
}

/// A prover that computes with other weights than the committed ones, consistently: the rows of weights the check reads hold
/// the other weights, the claims are their combinations, the accumulators are their products. Every row constraint holds;
/// the weights of those rows are not the ones the quantization of the committed floats yields.
#[test]
fn the_weights_of_the_check_are_the_committed_ones() {
    let honest = network(3, &[10, 8, 6], &[Activation::Relu, Activation::None], &[true, false], 31, BITS_NARROW);
    let public = honest.public_inputs();
    for (layer, t, j) in [(0usize, 4usize, 2usize), (1, 0, 5)] {
        let n = honest.specs[layer].n;
        let mut other = honest.q_w[layer].clone();
        other[t * n + j] = if other[t * n + j] == 50 { 51 } else { 50 };
        let mut w = honest.clone();
        recompute(&mut w, layer, Some(&other), &|acc| acc);
        assert_ne!(w.acc, honest.acc, "the weight matters");
        let value = other[t * n + j];
        let done = std::rc::Rc::new(std::cell::Cell::new(false));
        let flag = done.clone();
        HOOK.with(|h| {
            *h.borrow_mut() = Some(Box::new(move |kind: &Kind, cols: &mut Vec<BaseColumn>| {
                if matches!(kind, Kind::WRows { layer: l, .. } if *l == layer) {
                    cols[j].set(t, BaseField::from(value as u32));
                    flag.set(true);
                }
            }))
        });
        let forged = prove_unchecked(&w);
        HOOK.with(|h| *h.borrow_mut() = Option::None);
        assert!(done.get());
        let forged = forged.unwrap_or_else(|e| panic!("layer {layer}: every row constraint holds, the proof is built ({e})"));
        assert!(lookups_fail(&forged, &public), "SOUNDNESS BUG: layer {layer}: other weights than the committed ones are accepted");
    }
}

/// A row of the weights component without weights (a padding row) is no place for a hidden term: what it holds would be
/// handed over at an index the statement has no claim for.
#[test]
fn a_padding_row_of_the_weights_adds_nothing() {
    let honest = network(2, &[10, 8, 6], &[Activation::Relu, Activation::None], &[false, false], 41, BITS_NARROW);
    let public = honest.public_inputs();
    HOOK.with(|h| {
        *h.borrow_mut() = Some(Box::new(move |kind: &Kind, cols: &mut Vec<BaseColumn>| {
            if matches!(kind, Kind::WRows { layer: 0, .. }) {
                assert_eq!(cols[0].len(), 16);
                cols[3].set(12, BaseField::from(9u32)); // rows 10 .. 15 are padding
            }
        }))
    });
    let forged = prove_unchecked(&honest);
    HOOK.with(|h| *h.borrow_mut() = Option::None);
    assert!(lookups_fail(&forged.expect("no row constraint is broken"), &public));
}

/// The claims are part of the proof: a changed one, claims of two layers exchanged, a missing or an extra one, a value that
/// is not a reduced field element.
#[test]
fn tampered_claims_are_refused() {
    let w = network(3, &[8, 8, 8], &[Activation::Relu, Activation::None], &[true, true], 51, BITS_NARROW);
    let public = w.public_inputs();
    let proof = prove_witness(&w).unwrap();
    proof::verify(&proof, &public).unwrap();
    assert_eq!(proof.product_claims.iter().map(|c| c.len()).collect::<Vec<_>>(), vec![9, 9]);
    let one = SecureField::from(BaseField::from(1u32));
    let refused = |p: &Proof, what: &str| assert!(proof::verify(p, &public).is_err(), "SOUNDNESS BUG: {what}");
    for layer in 0..2 {
        for t in [0usize, 3, 7, 8] {
            let mut p = proof.clone();
            p.product_claims[layer][t] += one;
            refused(&p, &format!("claim {t} of layer {layer} changed (8: the bias)"));
        }
        // two claims of a layer exchanged
        let mut p = proof.clone();
        p.product_claims[layer].swap(1, 2);
        refused(&p, "two claims of a layer exchanged");
        for len in [0usize, 8, 10] {
            let mut p = proof.clone();
            p.product_claims[layer].resize(len, one);
            let e = proof::verify(&p, &public).unwrap_err();
            assert!(matches!(e, ProveError::Decode(_)), "{e:?}");
        }
    }
    let mut p = proof.clone();
    p.product_claims.swap(0, 1);
    refused(&p, "the claims of two layers of the same shape exchanged");
    let mut p = proof.clone();
    p.product_claims.pop();
    assert!(matches!(proof::verify(&p, &public).unwrap_err(), ProveError::Decode(_)));
    // a proof survives its encoding with the claims in it
    let again = Proof::from_bytes(&proof.to_bytes()).unwrap();
    assert_eq!(again.product_claims, proof.product_claims);
    proof::verify(&again, &public).unwrap();
}

/// A batch with more rows than a layer has inputs: the claims are more than determined by the rows, and the honest ones hold.
#[test]
fn more_rows_than_inputs() {
    for bits in [BITS_NARROW, BITS_WIDE] {
        let w = network(40, &[4, 6, 3], &[Activation::Sigmoid, Activation::None], &[true, true], 61, bits);
        let public = w.public_inputs();
        proof::verify(&prove_witness(&w).unwrap(), &public).unwrap();
        let mut forged = w.clone();
        recompute(&mut forged, 1, Option::None, &|mut acc| {
            acc[17] -= 3;
            acc
        });
        assert!(unprovable(&prove_unchecked(&forged)));
        let (fitted, _) = prove_with_fitted_claims(&forged, 1);
        assert!(unprovable(&fitted), "40 rows, 7 unknowns: no claims fit a wrong accumulator");
    }
}

/// The prover's own check of a witness uses the same idea (`products_hold`: a random combination per output position instead
/// of every product). It says yes for the accumulators of an execution, no for any single wrong one, and a wrong accumulator
/// is still reported by its place and its true value.
#[test]
fn the_check_of_a_witness_finds_every_wrong_accumulator() {
    let conv = ModelFile {
        dtype: Dtype::F32,
        layers: vec![
            Layer::conv2d(6, 6, 2, 3, 4, Activation::Relu).with_padding(1).with_bias(),
            Layer::avg_pool2d(6, 6, 4),
            Layer::conv2d(3, 3, 4, 3, 4, Activation::Relu).with_padding(1),
            Layer::flat(3, 3, 4, 5, Activation::None).with_bias(),
        ],
        weights: vec![floats(18 * 4, 71, -0.5, 0.5), Layer::avg_pool_weights(4), floats(36 * 4, 72, -0.5, 0.5), floats(36 * 5, 73, -0.5, 0.5)],
        activation_bits: 7,
        biases: vec![floats(4, 74, -0.1, 0.1), Vec::new(), Vec::new(), floats(5, 75, -0.1, 0.1)],
    };
    let mut skip = conv.clone();
    skip.layers[2].skip_from = Some(1);
    let witnesses = vec![
        network(5, &[12, 9, 9, 4], &[Activation::Relu, Activation::Tanh, Activation::None], &[true, false, true], 81, BITS_NARROW),
        network(2, &[7, 3], &[Activation::None], &[true], 82, BITS_WIDE),
        NetworkWitness::simulate_model(&conv, 2, &floats(2 * 72, 83, -1.0, 1.0)).unwrap(),
        NetworkWitness::simulate_model(&skip, 2, &floats(2 * 72, 84, -1.0, 1.0)).unwrap(),
    ];
    let mut decided = 0;
    for w in &witnesses {
        w.check().unwrap();
        let sources: Vec<&[i32]> = std::iter::once(w.q_x0.as_slice()).chain(w.out.iter().map(|o| o.as_slice())).collect();
        for (l, s) in w.specs.iter().enumerate() {
            let hold = |acc: &[i32]| products_hold(&w.specs, l, w.x(l), &w.q_w[l], &w.b_q[l], &sources, acc);
            // (a depthwise convolution is not decided at random: `false` sends the caller to the exact computation)
            assert_eq!(hold(&w.acc[l]), s.randomized(), "layer {l}: the accumulators of the execution");
            if !s.randomized() {
                continue;
            }
            decided += 1;
            for at in 0..w.acc[l].len() {
                for delta in [1, -1, 1 << 20] {
                    let mut acc = w.acc[l].clone();
                    acc[at] += delta;
                    assert!(!hold(&acc), "layer {l}: accumulator {at} moved by {delta}");
                }
            }
            // two accumulators of a row moved against each other; a whole row; other sizes
            let mut acc = w.acc[l].clone();
            (acc[0], acc[1]) = (acc[0] + 5, acc[1] - 5);
            assert!(!hold(&acc));
            assert!(!hold(&w.acc[l][1..]));
            // the check of the witness names the accumulator and its value
            let mut forged = w.clone();
            let at = w.acc[l].len() - 1;
            forged.acc[l][at] += 3;
            match forged.check() {
                Err(WitnessError::Accumulator { layer, index, expected, found }) => assert_eq!((layer, index, expected, found), (l, at, w.acc[l][at], w.acc[l][at] + 3)),
                other => panic!("layer {l}: {other:?}"),
            }
        }
    }
    assert!(decided >= 9);
}
