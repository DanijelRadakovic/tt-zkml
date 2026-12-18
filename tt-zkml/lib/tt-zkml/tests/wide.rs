//! The 10-bit option of the activations ("wide": the input of the network and the output of every layer in `[-1023, 1023]`, the weights in
//! `[-127, 127]` as always): honest proofs verify, the width is part of the statement, and a malicious prover cannot use what the wider range
//! opens up. No device is needed: the witnesses are simulated on the CPU (`NetworkWitness::simulate_bits`), the forgeries are written through
//! `air::trace::HOOK` as in tests/audit.rs.

use stwo::core::fields::m31::BaseField;
use stwo::prover::backend::Column;
use stwo::prover::backend::simd::column::BaseColumn;

use tt_zkml::air::spec::*;
use tt_zkml::air::trace::HOOK;
use tt_zkml::air::{Kind, Which};
use tt_zkml::device::Dtype;
use tt_zkml::proof::{self, Proof, ProveError, prove_unchecked, prove_witness};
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

fn network(m: usize, dims: &[usize], acts: &[Activation], seed: u32, dtype: Dtype, bits: u32) -> NetworkWitness {
    let x = floats(m * dims[0], seed, -2.0, 2.0);
    let w: Vec<Vec<f32>> = (0..dims.len() - 1).map(|l| floats(dims[l] * dims[l + 1], seed + 17 * (l as u32 + 1), -1.0, 1.0)).collect();
    NetworkWitness::simulate_bits(m, dims, acts, &x, &w, dtype, bits).unwrap()
}

fn set_hook(f: impl Fn(&Kind, &mut Cols) + 'static) {
    HOOK.with(|h| *h.borrow_mut() = Some(Box::new(f)));
}

fn clear_hook() {
    HOOK.with(|h| *h.borrow_mut() = None);
}

fn assert_rejected(forged: Result<Proof, ProveError>, public: &PublicInputs, what: &str) {
    clear_hook();
    match forged {
        Err(_) => {}
        Ok(p) => assert!(proof::verify(&p, public).is_err(), "SOUNDNESS BUG: the verifier accepted {what}"),
    }
}

/// Recomputes accumulators, exponents and outputs of the layers from `from` on, as an honest prover of the forged tensors would.
fn recompute(w: &mut NetworkWitness, from: usize) {
    for l in from..w.specs.len() {
        let s = w.specs[l];
        let acc = matmul(s.m, s.k, s.n, w.x(l), &w.q_w[l]);
        w.specs[l].ko = choose_ko_for(&acc, s.bits);
        let spec = w.specs[l];
        w.pre[l] = acc.iter().map(|&a| activate(a, &spec)).collect();
        w.out[l] = w.pre[l].clone();
        w.acc[l] = acc;
    }
}

#[test]
fn wide_networks_prove_and_verify() {
    use Activation::{None, Relu};
    let cases: [(usize, Vec<usize>, Vec<Activation>, Dtype); 6] = [
        (4, vec![8, 8], vec![None], Dtype::F32),
        (4, vec![8, 16, 4], vec![Relu, None], Dtype::F32),
        (8, vec![16, 32, 16, 8], vec![Relu, Relu, None], Dtype::Bf16),
        (3, vec![5, 7, 3], vec![None, Relu], Dtype::F32),
        (16, vec![64, 32], vec![Relu], Dtype::Bf16),
        (2, vec![4, 4, 4, 4, 4, 4], vec![Relu, None, Relu, None, Relu], Dtype::F32),
    ];
    for (i, (m, dims, acts, dtype)) in cases.iter().enumerate() {
        let w = network(*m, dims, acts, 100 + i as u32, *dtype, BITS_WIDE);
        w.check().unwrap();
        assert!(w.specs.iter().all(|s| s.bits == BITS_WIDE && s.qmax() == 1023));
        // the wider range is used: the input and some layer reach beyond what 7 bits hold, and never beyond 10
        let largest = |v: &[i32]| v.iter().map(|x| x.abs()).max().unwrap();
        assert!(largest(&w.q_x0) > 511 && largest(&w.q_x0) <= 1023, "{}", largest(&w.q_x0));
        assert!(w.out.iter().all(|o| largest(o) <= 1023) && w.out.iter().any(|o| largest(o) > 127));
        assert!(w.q_w.iter().all(|q| largest(q) <= 127));
        let proof = prove_witness(&w).unwrap();
        let public = w.public_inputs();
        assert_eq!(public.model.activation_bits, BITS_WIDE);
        proof::verify(&proof, &public).unwrap();
        // the proof survives its encoding
        proof::verify(&Proof::from_bytes(&proof.to_bytes()).unwrap(), &public).unwrap();
        // the same network with 7 bits is another computation, with another output
        let narrow = network(*m, dims, acts, 100 + i as u32, *dtype, BITS_NARROW);
        assert!(narrow.output() != w.output());
        proof::verify(&prove_witness(&narrow).unwrap(), &narrow.public_inputs()).unwrap();
    }
}

#[test]
fn small_and_zero_accumulators() {
    // a left shift (the accumulators are small: ko >= 0), with and without ReLU, and an all-zero layer
    for relu in [false, true] {
        let x = vec![1.0f32, -1.0, 0.0, 0.5];
        let wts = vec![vec![1.0f32, -1.0, 0.0, 1.0]];
        let mut w = NetworkWitness::simulate_bits(2, &[2, 2], &[relu.into()], &x, &wts, Dtype::F32, BITS_WIDE).unwrap();
        // make the accumulators small by hand: q_x0 of magnitude at most 3, q_w at most 1
        w.q_x0 = vec![3, -2, 0, 1];
        w.x0_float = vec![3.0, -2.0, 0.0, 1.0];
        w.specs[0].kx = pot_exponent_for(3.0, 1023);
        w.q_x0 = w.x0_float.iter().map(|&v| quantize(v, 2f32.powi(w.specs[0].kx), Dtype::F32)).collect();
        recompute(&mut w, 0);
        w.check().unwrap();
        proof::verify(&prove_witness(&w).unwrap(), &w.public_inputs()).unwrap();
    }
    let zero = NetworkWitness::simulate_bits(2, &[2, 2], &[Activation::None], &[0.0; 4], &[vec![1.0, 2.0, 3.0, 4.0]], Dtype::F32, BITS_WIDE).unwrap();
    assert_eq!(zero.specs[0].mode(), Mode::Zero);
    proof::verify(&prove_witness(&zero).unwrap(), &zero.public_inputs()).unwrap();
}

#[test]
fn the_width_is_part_of_the_statement() {
    let dims = [8, 16, 4];
    let acts = [Activation::Relu, Activation::None];
    let wide = network(4, &dims, &acts, 7, Dtype::F32, BITS_WIDE);
    let narrow = network(4, &dims, &acts, 7, Dtype::F32, BITS_NARROW);
    let (pw, pn) = (prove_witness(&wide).unwrap(), prove_witness(&narrow).unwrap());
    let (kw, kn) = (wide.public_inputs(), narrow.public_inputs());
    // the same weights, the same root, two models
    assert_eq!(kw.model.root, kn.model.root);
    assert_ne!(kw.model.id(), kn.model.id());
    proof::verify(&pw, &kw).unwrap();
    proof::verify(&pn, &kn).unwrap();
    assert!(proof::verify(&pw, &kn).is_err(), "a 10-bit proof verified against the 7-bit model");
    assert!(proof::verify(&pn, &kw).is_err(), "a 7-bit proof verified against the 10-bit model");
    // a proof that states the other width, or widths that differ between its layers
    for edit in [0usize, 1, 2] {
        let mut p = pw.clone();
        match edit {
            0 => p.specs.iter_mut().for_each(|s| s.bits = BITS_NARROW),
            1 => p.specs[1].bits = BITS_NARROW,
            _ => p.specs.iter_mut().for_each(|s| s.bits = 9),
        }
        assert!(proof::verify(&p, &kw).is_err() && proof::verify(&p, &kn).is_err(), "edit {edit}");
    }
    // the commitment keeps the width through its encoding; a 7-bit commitment is written as it always was
    let json = kw.model.to_json();
    assert!(json.contains("activation_bits") && !kn.model.to_json().contains("activation_bits"));
    assert_eq!(proof::ModelCommitment::from_json(&json).unwrap(), kw.model);
    assert_eq!(proof::ModelCommitment::from_json(&kn.model.to_json()).unwrap().activation_bits, BITS_NARROW);
}

#[test]
fn what_the_wide_option_does_not_support_is_refused() {
    let x = floats(4 * 8, 3, -1.0, 1.0);
    let w = vec![floats(8 * 8, 4, -1.0, 1.0)];
    // every activation is supported; a softmax of more than 1024 features and a bad slope are not
    for act in [Activation::Sigmoid, Activation::Tanh, Activation::Swish, Activation::Gelu, Activation::LeakyRelu(0.1), Activation::Softmax, Activation::Relu6] {
        let spec = LayerSpec { m: 4, k: 8, n: 8, act, ko: -5, kw: 0, kx: 0, bits: BITS_WIDE, bias: false, skip_from: Option::None, input_from: Option::None, zin: 10, geo: Default::default(), wq: false };
        assert!(spec.validate(0).is_ok(), "{act:?}");
    }
    let softmax = |n: usize| LayerSpec { m: 1, k: 8, n, act: Activation::Softmax, ko: -5, kw: 0, kx: 0, bits: BITS_WIDE, bias: false, skip_from: Option::None, input_from: Option::None, zin: 10, geo: Default::default(), wq: false };
    assert!(softmax(1024).validate(0).is_ok() && softmax(1025).validate(0).is_err());
    assert!(LayerSpec { act: Activation::LeakyRelu(1.5), ..softmax(8) }.validate(0).is_err());
    let spec = |k: usize, ko: i32| LayerSpec { m: 1, k, n: 1, act: Activation::None, ko, kw: 0, kx: 0, bits: BITS_WIDE, bias: false, skip_from: Option::None, input_from: Option::None, zin: 10, geo: Default::default(), wq: false };
    assert!(spec(MAX_K_WIDE, -5).validate(0).is_ok() && spec(MAX_K_WIDE + 1, -5).validate(0).is_err());
    assert!(spec(8, -(MAX_SHIFT_WIDE as i32)).validate(0).is_ok() && spec(8, -(MAX_SHIFT_WIDE as i32) - 1).validate(0).is_err());
    assert!(spec(8, 9).validate(0).is_ok() && spec(8, 10).validate(0).is_err());
    // the two widths in one network
    let wide = NetworkWitness::simulate_bits(4, &[8, 8], &[Activation::None], &x, &w, Dtype::F32, BITS_WIDE).unwrap();
    let mut mixed = vec![wide.specs[0], wide.specs[0]];
    mixed[1].bits = BITS_NARROW;
    assert!(validate(&mixed).is_err());
}

/// The table activations and the softmax with 10-bit activations: honest proofs verify, the outputs are the tables' (values beyond 7 bits
/// occur), and the exponent of a sigmoid, tanh or softmax output is 10.
#[test]
fn wide_table_activations_and_softmax_prove_and_verify() {
    use Activation::*;
    let cases: Vec<(usize, Vec<usize>, Vec<Activation>, Dtype)> = vec![
        (4, vec![8, 16], vec![Gelu], Dtype::F32),
        (4, vec![8, 16, 8], vec![Sigmoid, Tanh], Dtype::F32),
        (8, vec![16, 16, 8, 8], vec![Swish, LeakyRelu(0.2), Gelu], Dtype::Bf16),
        (4, vec![8, 16], vec![Softmax], Dtype::F32),
        (4, vec![8, 16, 8, 64], vec![Softmax, Relu, Softmax], Dtype::F32),
        (2, vec![16, 8, 16, 8, 8, 8, 8], vec![Tanh, Gelu, Softmax, Sigmoid, LeakyRelu(0.5), None], Dtype::Bf16),
    ];
    for (i, (m, dims, acts, dtype)) in cases.into_iter().enumerate() {
        let w = network(m, &dims, &acts, 200 + i as u32, dtype, BITS_WIDE);
        w.check().unwrap();
        let exps = exponents(&w.specs);
        for (l, spec) in w.specs.iter().enumerate() {
            assert_eq!(w.out[l], spec.act.apply_layer_bits(exps[l].0, spec.n, &w.pre[l], BITS_WIDE), "layer {l}");
            if matches!(spec.act, Sigmoid | Tanh | Softmax) {
                assert_eq!(exps[l].1, 10);
            }
            if spec.act == Softmax {
                for row in w.out[l].chunks(spec.n) {
                    assert!(row.iter().all(|v| (0..=1023).contains(v)));
                    let sum: i32 = row.iter().sum();
                    assert!((1024 - spec.n as i32 / 2 - 1..=1024 + spec.n as i32 / 2 + 1).contains(&sum), "{row:?}");
                }
            }
        }
        assert!(w.pre.iter().flatten().any(|v| v.abs() > 127), "{acts:?}: no value uses more than 7 bits");
        let proof = prove_witness(&w).unwrap();
        proof::verify(&proof, &w.public_inputs()).unwrap();
        proof::verify(&Proof::from_bytes(&proof.to_bytes()).unwrap(), &w.public_inputs()).unwrap();
        // the same network with 7-bit activations is another statement
        let narrow = network(m, &dims, &acts, 200 + i as u32, dtype, BITS_NARROW);
        assert!(proof::verify(&proof, &narrow.public_inputs()).is_err(), "{acts:?}");
    }
}

/// Forged outputs of a table activation and of a softmax with 10-bit activations are rejected: a neighbouring value, the entry of another
/// exponent's table, the 7-bit function, a softmax against the wrong maximum.
#[test]
fn forged_wide_table_outputs_are_rejected() {
    use Activation::*;
    for (acts, softmax_layer) in [(vec![Gelu, Tanh], usize::MAX), (vec![Sigmoid, Softmax], 1), (vec![Softmax, None], 0)] {
        let dims = [8, 16, 8];
        let honest = network(4, &dims, &acts, 77, Dtype::F32, BITS_WIDE);
        let public = honest.public_inputs();
        proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
        let exps = exponents(&honest.specs);
        let forge = |what: &str, f: &dyn Fn(&mut NetworkWitness)| {
            let mut w = honest.clone();
            f(&mut w);
            if w.out == honest.out {
                return; // (this forgery changes nothing on this data)
            }
            assert!(w.check().is_err(), "{what} ({acts:?}): the forged witness passes the check");
            assert_rejected(prove_unchecked(&w), &public, what);
        };
        for l in 0..2 {
            let spec = honest.specs[l];
            // one output off by one (the layers after it follow the forged value only for the last layer: the public output)
            if l == 1 {
                forge("an output next to the table entry", &|w| w.out[l][3] += if w.out[l][3] < 1023 { 1 } else { -1 });
                forge("the table of another exponent", &|w| w.out[l] = spec.act.apply_layer_bits(exps[l].0 + 2, spec.n, &w.pre[l], BITS_WIDE));
                forge("the table of another exponent", &|w| w.out[l] = spec.act.apply_layer_bits(exps[l].0 - 3, spec.n, &w.pre[l], BITS_WIDE));
                if l == softmax_layer {
                    // every row against a maximum that is one too large / the lone-maximum row
                    forge("a softmax against the wrong maximum", &|w| {
                        let n = spec.n;
                        for (o, r) in w.out[l].chunks_mut(n).zip(w.pre[l].chunks(n)) {
                            let top = *r.iter().max().unwrap();
                            o.iter_mut().zip(r).for_each(|(o, r)| *o = if *r == top { 1023 } else { 0 });
                        }
                    });
                } else {
                    forge("no activation at all", &|w| w.out[l] = w.pre[l].clone());
                }
            }
        }
    }
}

/// With 10-bit outputs the division of the softmax, `2048 E + S = 2 S q + rem`, could be satisfied modulo p by a wrong quotient when the sum
/// is large: a flat row of 512 features has S = 2^21 and the quotient 2, and `2 S * 514 + (2^21 - 1)` is the same number modulo p. The limbs
/// of `t = q * S_top` (`SmWide`) are what refuses 514. Four attackers: one writes the field element of t into a limb, one leaves the limbs
/// zero (the row a circuit without the constraint on t accepts), one also leaves the limbs of the sum zero (S_top = 0 and t = 0: the row a
/// circuit that does not tie the limbs to the sum accepts), one writes the whole sum into its lowest limb (again S_top = 0: the row a
/// circuit that does not range check the limbs of the sum accepts). Each was checked by removing its constraint, where the proof verifies.
#[test]
fn a_wide_softmax_quotient_cannot_wrap_around_the_modulus() {
    // all-zero weights: every accumulator is 0, every row of the softmax is flat
    let (m, k, n) = (2usize, 2usize, 512usize);
    let x = floats(m * k, 5, -1.0, 1.0);
    let honest = NetworkWitness::simulate_bits(m, &[k, n], &[Activation::Softmax], &x, &[vec![0.0; k * n]], Dtype::F32, BITS_WIDE).unwrap();
    assert!(honest.out[0].iter().all(|&v| v == 2), "{:?}", &honest.out[0][..4]);
    let public = honest.public_inputs();
    proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
    let (s, forged_q): (i64, i64) = (512 * 4096, 514);
    let p = (1i64 << 31) - 1;
    let rem = 2048 * 4096 + s + p - 2 * s * forged_q;
    assert!((0..2 * s).contains(&rem), "{rem}");
    let mut w = honest.clone();
    w.out[0][0] = forged_q as i32;
    for attacker in 0..4 {
        let write_t = attacker == 0;
        set_hook(move |kind, cols| {
            let Kind::Softmax { spec, .. } = kind else { return };
            let c = tt_zkml::air::kind::SmCols::of(spec);
            let f = c.feature(0);
            let wd = f.wide.as_ref().unwrap();
            let set = |cols: &mut Cols, i: usize, v: i64| cols[i].set(0, BaseField::from(v as i32));
            let digits = |v: i64, n: usize| (0..n).map(|i| (v >> (7 * i)) & 127).collect::<Vec<_>>();
            set(cols, f.out, forged_q);
            set(cols, f.c, 0);
            set(cols, f.g, 1023 - forged_q);
            for (idx, v) in [(&f.rem, rem), (&f.rb, 2 * s - 1 - rem)] {
                for (&i, d) in idx.iter().zip(digits(v, 4)) {
                    set(cols, i, d);
                }
            }
            for (&i, d) in wd.out.iter().zip(digits(forged_q, 2)) {
                set(cols, i, d);
            }
            for (&i, d) in wd.g.iter().zip(digits(1023 - forged_q, 2)) {
                set(cols, i, d);
            }
            // t = q * S_top = 514 * 128 does not fit its two limbs
            set(cols, wd.t[0], if write_t { forged_q * (s >> 14) } else { 0 });
            set(cols, wd.t[1], 0);
            if attacker >= 2 {
                // S_top = 0: every t of the row is 0 (both rows of the batch are flat rows of the same sum)
                for row in 0..2 {
                    for (k, &i) in c.s_limbs.unwrap().iter().enumerate() {
                        cols[i].set(row, BaseField::from(if attacker == 3 && k == 0 { s as u32 } else { 0 }));
                    }
                    for j in 0..c.n {
                        for &i in &c.feature(j).wide.as_ref().unwrap().t {
                            cols[i].set(row, BaseField::from(0u32));
                        }
                    }
                }
            }
        });
        assert_rejected(prove_unchecked(&w), &public, "a softmax quotient that is right only modulo p");
    }
}

#[test]
fn forged_wide_witnesses_are_rejected() {
    let dims = [8, 16, 8];
    let acts = [Activation::Relu, Activation::None];
    let honest = network(4, &dims, &acts, 11, Dtype::F32, BITS_WIDE);
    let public = honest.public_inputs();
    proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
    let forge = |what: &str, f: &dyn Fn(&mut NetworkWitness)| {
        let mut w = honest.clone();
        f(&mut w);
        assert!(w.check().is_err(), "{what}: the forged witness passes the check");
        assert_rejected(prove_unchecked(&w), &public, what);
    };
    // an output that is not the rounded quotient
    forge("an output off by one", &|w| w.out[1][3] += if w.out[1][3] < 1023 { 1 } else { -1 });
    forge("a hidden value off by one, the rest recomputed", &|w| {
        w.out[0][5] += 1;
        w.pre[0][5] += 1;
        recompute(w, 1);
    });
    // values beyond 10 bits: the output of a layer, and the input of the network
    forge("an output of 1024", &|w| {
        let i = (0..w.out[1].len()).max_by_key(|&i| w.out[1][i]).unwrap();
        w.out[1][i] = 1024;
        w.pre[1][i] = 1024;
    });
    forge("an input value of 1024, the rest recomputed", &|w| {
        let i = (0..w.q_x0.len()).max_by_key(|&i| w.q_x0[i]).unwrap();
        w.q_x0[i] = 1024;
        recompute(w, 0);
    });
    forge("an input value that is not the quantization of its float", &|w| {
        w.q_x0[2] += 1;
        recompute(w, 0);
    });
    // exponents that are not the largest ones: a coarser scale of the input, and of a layer
    forge("a smaller exponent of the input", &|w| {
        let kx = w.specs[0].kx - 1;
        w.specs.iter_mut().for_each(|s| s.kx = kx);
        w.q_x0 = w.x0_float.iter().map(|&v| quantize(v, 2f32.powi(kx), Dtype::F32)).collect();
        recompute(w, 0);
    });
    forge("a smaller exponent of a requantization", &|w| {
        w.specs[1].ko -= 1;
        let s = w.specs[1];
        w.pre[1] = w.acc[1].iter().map(|&a| activate(a, &s)).collect();
        w.out[1] = w.pre[1].clone();
    });
    forge("a larger exponent of a requantization (values beyond 1023)", &|w| {
        w.specs[0].ko += 1;
        let s = w.specs[0];
        w.pre[0] = w.acc[0].iter().map(|&a| activate(a, &s)).collect();
        w.out[0] = w.pre[0].clone();
        recompute(w, 1);
    });
    // the 7-bit exponents for a 10-bit statement
    forge("the exponents of the 7-bit network", &|w| {
        let narrow = network(4, &dims, &acts, 11, Dtype::F32, BITS_NARROW);
        w.q_x0 = narrow.q_x0.clone();
        w.acc = narrow.acc.clone();
        w.pre = narrow.pre.clone();
        w.out = narrow.out.clone();
        for (s, n) in w.specs.iter_mut().zip(&narrow.specs) {
            (s.ko, s.kx) = (n.ko, n.kx);
        }
    });
}

/// With 10-bit values `qa * 2^sh` can exceed the modulus (1023 * 2^24 is about 8 p; 127 * 2^24 is below p): a prover could then write, for a small
/// float whose shift is 22 to 24, a `qa` that is off by a multiple of `2^(31 - sh)` and still satisfy `m = qa * 2^sh + r` in the field. The
/// constraint `qa < 2^(31 - sh)` (the `nowrap` limbs of `QWide`) is what forbids it. Here: the largest input is 1.0 (shift 14) and one input is
/// 1.5 * 2^-10, whose shift is 24 and whose honest value is 1 (0.75 rounds to 1); the forged value is 129 = 1 + 2^7.
#[test]
fn a_wide_input_value_cannot_wrap_around_the_modulus() {
    let small = 1.5f32 * 2f32.powi(-10);
    let x = vec![1.0f32, small, 0.25, -0.5, 0.125, 0.75, -1.0, 0.0625];
    let wts = vec![floats(4 * 4, 21, -1.0, 1.0)];
    let honest = NetworkWitness::simulate_bits(2, &[4, 4], &[Activation::None], &x, &wts, Dtype::F32, BITS_WIDE).unwrap();
    let kx = honest.specs[0].kx;
    let (sign, m, ep) = float_parts(small);
    let sh = shift_of(ep, kx);
    assert_eq!((honest.q_x0[1], sh, sign), (1, 24, 0));
    let public = honest.public_inputs();
    proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();

    let forged_qa: i64 = 129;
    // the remainder the attacker claims: m - qa * 2^sh in the FIELD is m - (2^24 + 1), a small negative number
    let p = (1i64 << 31) - 1;
    let r = (m as i64 - (forged_qa << sh)).rem_euclid(p) - p;
    assert!(r.abs() < 1 << (sh - 1), "{r}");
    let mut w = honest.clone();
    w.q_x0[1] = forged_qa as i32;
    recompute(&mut w, 0);
    // two attackers: one writes the field element of the bound into a limb, the other leaves the limbs zero (the row a circuit without the
    // constraint would accept: checked by removing the constraint, where this proof verifies)
    for write_bound in [true, false] {
        set_hook(move |kind, cols| {
            let Kind::Tensor { which: Which::X, kexp, .. } = kind else { return };
            let c = kind.qcols(*kexp);
            let n = c.nz.as_ref().unwrap();
            let wd = n.wide.as_ref().unwrap();
            let row = 1;
            for i in 0..c.total {
                cols[i].set(row, BaseField::from(0u32));
            }
            let set = |cols: &mut Cols, i: usize, v: i64| cols[i].set(row, BaseField::from(v as i32));
            let digits = |v: i64, n: usize| (0..n).map(|i| (v >> (7 * i)) & 127).collect::<Vec<_>>();
            set(cols, c.q, forged_qa);
            set(cols, c.s, 0);
            set(cols, c.m, m as i64);
            set(cols, c.ep, ep as i64);
            set(cols, n.qa, forged_qa);
            set(cols, n.p2, 1 << sh);
            set(cols, n.sh, sh as i64);
            set(cols, n.diff, 24 - sh as i64);
            set(cols, n.r, r);
            let half = 1i64 << (sh - 1);
            for (&i, d) in n.v1.iter().zip(digits(half - 1 + r, 4)) {
                set(cols, i, d);
            }
            for (&i, d) in n.v2.iter().zip(digits(half - 1 - r, 4)) {
                set(cols, i, d);
            }
            let g = 1023 - forged_qa;
            set(cols, n.g, g);
            cols[n.ginv].set(row, BaseField::from(g as u32).inverse());
            for (&i, d) in n.ml.iter().zip(digits(m as i64, 4)) {
                set(cols, i, d);
            }
            for (&i, d) in wd.qa.iter().zip(digits(forged_qa, 2)) {
                set(cols, i, d);
            }
            for (&i, d) in wd.g.iter().zip(digits(g, 2)) {
                set(cols, i, d);
            }
            // everything else holds; what cannot hold is 32 * 2^(26 - sh) - 1 - qa >= 0 (here 127 - 129): the attacker writes the field element
            set(cols, wd.sh2, 26 - sh as i64);
            set(cols, wd.n2, 1 << (26 - sh));
            let slack = 32 * (1i64 << (26 - sh)) - 1 - forged_qa;
            if write_bound {
                set(cols, wd.nowrap[0], slack);
            }
        });
        assert_rejected(prove_unchecked(&w), &public, "an input value that wraps around the modulus");
    }
}

/// What the wider activations cost the prover: the same networks with 7 and with 10 bits (prove and verify times, proof size). Not a check:
/// `cargo test --release --test wide -- --ignored --nocapture proving_cost`.
#[test]
#[ignore]
fn proving_cost() {
    use Activation::Relu;
    // (hidden activation, last activation)
    let nets: [(usize, Vec<usize>, Activation, Activation); 7] = [
        (64, vec![256, 512, 256, 64], Relu, Activation::None),
        (256, vec![784, 256, 256, 32], Relu, Activation::None),
        (64, vec![1024, 1024, 1024, 1024], Relu, Activation::None),
        (32, [64usize; 65].to_vec(), Relu, Activation::None),
        (64, vec![256, 512, 256, 64], Activation::Gelu, Activation::None),
        (64, vec![256, 512, 256, 64], Relu, Activation::Softmax),
        (64, vec![256, 512, 256, 1024], Activation::Gelu, Activation::Softmax),
    ];
    for (m, dims, hidden, last) in nets {
        let acts: Vec<Activation> = (0..dims.len() - 1).map(|l| if l + 2 < dims.len() { hidden } else { last }).collect();
        let mut line = format!("batch {m} {:?}{} {hidden:?}/{last:?}:", &dims[..dims.len().min(5)], if dims.len() > 5 { format!(" ({} layers)", dims.len() - 1) } else { String::new() });
        for bits in [BITS_NARROW, BITS_WIDE] {
            let w = network(m, &dims, &acts, 77, Dtype::F32, bits);
            let public = w.public_inputs();
            let mut best = (f64::MAX, f64::MAX, 0usize);
            for _ in 0..3 {
                let t = std::time::Instant::now();
                let proof = prove_witness(&w).unwrap();
                let prove = t.elapsed().as_secs_f64();
                let t = std::time::Instant::now();
                proof::verify(&proof, &public).unwrap();
                best = (best.0.min(prove), best.1.min(t.elapsed().as_secs_f64()), proof.bytes.len());
            }
            line += &format!("  {bits} bits: prove {:.3} s, verify {:.3} s, {} bytes;", best.0, best.1, best.2);
        }
        println!("{line}");
    }
}
