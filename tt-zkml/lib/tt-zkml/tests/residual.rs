//! Bias and skip connections: `acc = b_q + a_s * 2^d + x @ w` (the bias quantized at the exponent of the accumulator, the output of an
//! earlier layer shifted to it). Honest proofs verify, both are part of the model and of the statement, and forged witnesses are rejected.
//! No device is needed: the witnesses are simulated on the CPU (`NetworkWitness::simulate_full`).

use tt_zkml::air::spec::*;
use tt_zkml::device::Dtype;
use tt_zkml::proof::{self, ModelCommitment, Proof, ProveError, prove_unchecked, prove_witness};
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

struct Net {
    m: usize,
    dims: Vec<usize>,
    acts: Vec<Activation>,
    skips: Vec<Option<i32>>,
    x: Vec<f32>,
    w: Vec<Vec<f32>>,
    b: Vec<Vec<f32>>,
}

impl Net {
    fn new(m: usize, dims: &[usize], acts: &[Activation], bias: &[bool], skips: &[Option<i32>], seed: u32) -> Self {
        let layers = dims.len() - 1;
        let x = floats(m * dims[0], seed, -1.0, 1.0);
        let w = (0..layers).map(|l| floats(dims[l] * dims[l + 1], seed + 17 * (l as u32 + 1), -1.0, 1.0)).collect();
        let b = (0..layers).map(|l| if bias[l] { floats(dims[l + 1], seed + 1000 + l as u32, -1.0, 1.0) } else { Vec::new() }).collect();
        Self { m, dims: dims.to_vec(), acts: acts.to_vec(), skips: skips.to_vec(), x, w, b }
    }

    fn witness(&self, dtype: Dtype, bits: u32) -> Result<NetworkWitness, WitnessError> {
        NetworkWitness::simulate_full(self.m, &self.dims, &self.acts, &self.x, &self.w, dtype, bits, &self.b, &self.skips)
    }
}

fn assert_rejected(forged: Result<Proof, ProveError>, public: &PublicInputs, what: &str) {
    match forged {
        Err(_) => {}
        Ok(p) => assert!(proof::verify(&p, public).is_err(), "SOUNDNESS BUG: the verifier accepted {what}"),
    }
}

/// The accumulators, in floats: the same sums at the exponent of the accumulator.
fn check_accumulators(w: &NetworkWitness) {
    let exps = exponents(&w.specs);
    for (l, s) in w.specs.iter().enumerate() {
        let d = skip_shift(&w.specs, l);
        for i in 0..s.m {
            for j in 0..s.n {
                let mut acc: i64 = (0..s.k).map(|k| w.x(l)[i * s.k + k] as i64 * w.q_w[l][k * s.n + j] as i64).sum();
                if s.bias {
                    // the quantized bias is the float at the exponent of the accumulator, to half a unit
                    let k = acc_exponent(&w.specs, l);
                    let want = w.b_float[l][j] as f64 * 2f64.powi(k as i32);
                    assert!((w.b_q[l][j] as f64 - want).abs() <= 0.5, "layer {l} bias {j}: {} for {want}", w.b_q[l][j]);
                    acc += w.b_q[l][j] as i64;
                }
                if let (Some(from), Some(d)) = (s.skip_from, d) {
                    let src = if from < 0 { &w.q_x0 } else { &w.out[from as usize] };
                    let e_src = if from < 0 { w.specs[0].kx as i64 } else { exps[from as usize].1 };
                    assert_eq!(d, acc_exponent(&w.specs, l) - e_src);
                    assert!((0..=MAX_SKIP_SHIFT).contains(&d));
                    acc += (src[i * s.n + j] as i64) << d;
                }
                assert_eq!(w.acc[l][i * s.n + j] as i64, acc, "layer {l} [{i}, {j}]");
            }
        }
    }
}

#[test]
fn networks_with_bias_and_skip_connections_prove_and_verify() {
    use Activation::*;
    let no = Option::None;
    let cases: Vec<(usize, Vec<usize>, Vec<Activation>, Vec<bool>, Vec<Option<i32>>)> = vec![
        // a bias; a layer that adds its own input; both
        (4, vec![8, 16], vec![None], vec![true], vec![no]),
        (4, vec![8, 8], vec![None], vec![false], vec![Some(-1)]),
        (4, vec![8, 8, 4], vec![Relu, None], vec![true, true], vec![Some(-1), no]),
        // two residual blocks with a ReLU after the sum (ResNet), biases everywhere
        (4, vec![8, 16, 16, 16, 16, 16, 8], vec![Relu, Relu, Relu, Relu, Relu, None], vec![true; 6], vec![no, no, Some(0), no, Some(2), no]),
        // no activation after the sum (ResMLP), a gelu inside the block, the input as a source, a softmax at the end
        (2, vec![16, 16, 16, 32, 16, 16], vec![None, None, Gelu, None, Softmax], vec![true, false, true, true, true], vec![no, Some(-1), no, Some(1), no]),
        // a source that several layers add; a table activation as the source of the next layer; a skip into a softmax layer
        (4, vec![8, 8, 8, 8, 8], vec![Tanh, None, Relu, Softmax], vec![false, true, false, true], vec![no, Some(0), Some(0), Some(0)]),
    ];
    for (i, (m, dims, acts, bias, skips)) in cases.into_iter().enumerate() {
        for bits in [BITS_NARROW, BITS_WIDE] {
            for dtype in [Dtype::F32, Dtype::Bf16] {
                let net = Net::new(m, &dims, &acts, &bias, &skips, 300 + i as u32);
                let w = net.witness(dtype, bits).unwrap_or_else(|e| panic!("case {i} {bits} bits {dtype:?}: {e}"));
                w.check().unwrap();
                check_accumulators(&w);
                for (l, s) in w.specs.iter().enumerate() {
                    assert_eq!((s.bias, s.skip_from), (bias[l], skips[l]));
                }
                let public = w.public_inputs();
                let proof = prove_witness(&w).unwrap();
                proof::verify(&proof, &public).unwrap();
                proof::verify(&Proof::from_bytes(&proof.to_bytes()).unwrap(), &public).unwrap();
            }
        }
    }
}

/// The bias and the skip connections are part of the model: of its commitment (the values of the bias, which layers have one, which layer
/// is added where) and of what a proof is about.
#[test]
fn bias_and_skip_connections_are_part_of_the_model() {
    use Activation::*;
    let no = Option::None;
    let dims = [8usize, 8, 8, 8];
    let acts = [Relu, Relu, None];
    let net = Net::new(4, &dims, &acts, &[true, false, true], &[no, no, Some(0)], 41);
    let w = net.witness(Dtype::F32, BITS_NARROW).unwrap();
    let public = w.public_inputs();
    let proof = prove_witness(&w).unwrap();
    proof::verify(&proof, &public).unwrap();
    let layers = public.model.layers.clone();
    assert!(layers[0].bias && !layers[1].bias && layers[2].skip_from == Some(0));
    let commit = |layers: Vec<tt_zkml::device::Layer>, b: &[Vec<f32>]| ModelCommitment::from_floats_full(Dtype::F32, layers, &w.w_float, b, BITS_NARROW);
    assert_eq!(commit(layers.clone(), &w.b_float).unwrap(), public.model);
    // another bias value, a bias moved to another layer, no bias, another source, no skip: other models, and the proof is of none of them
    let mut others = Vec::new();
    let mut b = w.b_float.clone();
    b[0][3] += 0.25;
    others.push(("another bias value", commit(layers.clone(), &b).unwrap()));
    let mut l = layers.clone();
    (l[0].bias, l[1].bias) = (false, true);
    others.push(("the bias on another layer", commit(l, &[vec![], w.b_float[0].clone(), w.b_float[2].clone()]).unwrap()));
    let mut l = layers.clone();
    l[2].bias = false;
    others.push(("a layer without its bias", commit(l, &[w.b_float[0].clone()]).unwrap()));
    let mut l = layers.clone();
    l[2].skip_from = Some(1);
    others.push(("another source of the skip connection", commit(l, &w.b_float).unwrap()));
    let mut l = layers.clone();
    l[2].skip_from = Some(-1);
    others.push(("the input as the source", commit(l, &w.b_float).unwrap()));
    let mut l = layers.clone();
    l[2].skip_from = no;
    others.push(("no skip connection", commit(l, &w.b_float).unwrap()));
    let mut ids = vec![public.model.id()];
    for (what, model) in others {
        assert!(!ids.contains(&model.id()), "{what}: the same model id");
        ids.push(model.id());
        assert!(proof::verify(&proof, &PublicInputs { model, input: public.input.clone() }).is_err(), "the proof verifies against {what}");
    }
    // the commitment round-trips through its JSON, and a plain model's JSON has no new fields
    let again = ModelCommitment::from_json(&public.model.to_json()).unwrap();
    assert_eq!(again, public.model);
    let plain = Net::new(4, &dims, &acts, &[false; 3], &[no; 3], 41).witness(Dtype::F32, BITS_NARROW).unwrap().public_inputs().model;
    assert!(!plain.to_json().contains("bias") && !plain.to_json().contains("skip"));
    // the shapes are checked: a bias of the wrong length, a bias for a layer without one, a skip from a later layer or another width
    assert!(commit(layers.clone(), &[w.b_float[0][1..].to_vec(), vec![], w.b_float[2].clone()]).is_err());
    assert!(commit(layers.clone(), &[w.b_float[0].clone(), w.b_float[0].clone(), w.b_float[2].clone()]).is_err());
    let mut l = layers.clone();
    l[0].skip_from = Some(1);
    assert!(commit(l, &w.b_float).is_err());
    let narrow_source = Net::new(4, &[8, 4, 8], &[Relu, None], &[false; 2], &[no, Some(0)], 42);
    assert!(narrow_source.witness(Dtype::F32, BITS_NARROW).is_err());
}

/// What is outside the supported ranges has no witness: a skip connection whose activations are finer than the accumulator, a bias that
/// is too large for the accumulator's scale.
#[test]
fn unsupported_executions_are_refused() {
    use Activation::*;
    let no = Option::None;
    // weights of up to 300: their exponent is negative, so the accumulator is coarser than the layer's own input, which it would add
    let mut net = Net::new(4, &[8, 8], &[None], &[false], &[Some(-1)], 51);
    net.w[0].iter_mut().for_each(|v| *v *= 300.0);
    assert!(net.witness(Dtype::F32, BITS_NARROW).is_err());
    assert!(net.witness(Dtype::F32, BITS_WIDE).is_err());
    // a bias of 1e6 on inputs and weights of at most 1: far above 2^23 units of the accumulator
    let mut net = Net::new(4, &[8, 8], &[Relu], &[true], &[no], 52);
    net.b[0][2] = 1.0e6;
    assert!(net.witness(Dtype::F32, BITS_NARROW).is_err());
    net.b[0][2] = 500.0; // (2^6 * 2^6 * 500 is about 2^21: supported)
    net.witness(Dtype::F32, BITS_NARROW).unwrap().check().unwrap();
    net.b[0][2] = f32::NAN;
    assert!(net.witness(Dtype::F32, BITS_NARROW).is_err());
}

/// Forged witnesses: another quantized bias, an accumulator without the bias or without the added activations, the activations of another
/// layer or shifted by another amount, are refused by the witness check and, written into a proof, by the verifier.
#[test]
fn forged_bias_and_skip_witnesses_are_rejected() {
    use Activation::*;
    let no = Option::None;
    for bits in [BITS_NARROW, BITS_WIDE] {
        let net = Net::new(4, &[8, 8, 8, 8, 8], &[Relu, Relu, None, None], &[true, false, true, false], &[no, no, Some(0), Some(-1)], 61);
        let honest = net.witness(Dtype::F32, bits).unwrap();
        let public = honest.public_inputs();
        proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
        // recompute the layers from `from` on as an honest prover of the forged values would: the accumulators with `term(l, plain acc)`
        let recompute = |w: &mut NetworkWitness, from: usize, forge: &dyn Fn(usize, &NetworkWitness, Vec<i32>) -> Vec<i32>| {
            for l in from..w.specs.len() {
                let sources: Vec<Vec<i32>> = std::iter::once(w.q_x0.clone()).chain(w.out.iter().cloned()).collect();
                let refs: Vec<&[i32]> = sources.iter().map(|s| s.as_slice()).collect();
                let acc = accumulate(&w.specs, l, &refs[l], &w.q_w[l], &w.b_q[l], &refs);
                let acc = forge(l, w, acc);
                w.specs[l].ko = choose_ko_for(&acc, bits);
                let spec = w.specs[l];
                w.pre[l] = acc.iter().map(|&a| activate(a, &spec)).collect();
                w.out[l] = w.pre[l].clone();
                w.acc[l] = acc;
            }
        };
        let try_forgery = |what: &str, f: &dyn Fn(&mut NetworkWitness)| {
            let mut w = honest.clone();
            f(&mut w);
            assert!(w.acc != honest.acc || w.b_q != honest.b_q, "{what}: the forgery changes nothing");
            assert!(w.check().is_err(), "{what} ({bits} bits): the forged witness passes the check");
            assert_rejected(prove_unchecked(&w), &public, what);
        };
        let keep = |_: usize, _: &NetworkWitness, acc: Vec<i32>| acc;
        try_forgery("a quantized bias that is off by one", &|w| {
            w.b_q[0][5] += 1;
            recompute(w, 0, &keep);
        });
        try_forgery("a quantized bias with the other sign", &|w| {
            let j = w.b_q[2].iter().position(|v| *v != 0).unwrap();
            w.b_q[2][j] = -w.b_q[2][j];
            recompute(w, 2, &keep);
        });
        try_forgery("an accumulator without its bias", &|w| {
            recompute(w, 0, &|l, w, acc| if l == 0 { acc.iter().enumerate().map(|(i, a)| a - w.b_q[0][i % 8]).collect() } else { acc });
        });
        try_forgery("an accumulator without the added activations", &|w| {
            let d = skip_shift(&honest.specs, 2).unwrap();
            recompute(w, 2, &|l, w, acc| if l == 2 { acc.iter().zip(&w.out[0]).map(|(a, s)| a - (s << d)).collect() } else { acc });
        });
        try_forgery("the activations of another layer", &|w| {
            let d = skip_shift(&honest.specs, 2).unwrap();
            recompute(w, 2, &|l, w, acc| if l == 2 { acc.iter().zip(&w.out[0]).zip(&w.out[1]).map(|((a, s), t)| a - (s << d) + (t << d)).collect() } else { acc });
        });
        try_forgery("the added activations shifted by one bit more", &|w| {
            let d = skip_shift(&honest.specs, 3).unwrap();
            recompute(w, 3, &|l, w, acc| if l == 3 { acc.iter().zip(&w.q_x0).map(|(a, s)| a + (s << d)).collect() } else { acc });
        });
        try_forgery("one accumulator with another row's added activation", &|w| {
            let d = skip_shift(&honest.specs, 2).unwrap();
            recompute(w, 2, &|l, w, acc| {
                let mut acc = acc;
                if l == 2 {
                    acc[3] += (w.out[0][11] - w.out[0][3]) << d;
                }
                acc
            });
        });
    }
}
