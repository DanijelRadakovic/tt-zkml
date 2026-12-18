//! The public output of a statement is the FLOAT tensor (2026-12-16): the integers of the last layer times `2^-E`, `E` the exponent of
//! the output, and the conversion is a component of the proof (`Kind::Output`, `OutCols`). Before, the integers were the statement and
//! the floats came from a method on the proof.
//!
//! Here, with whole proofs: the floats of an honest proof are exactly the integers of the execution at that exponent; every other
//! float in their place is refused (the neighbours, the other zero, other signs, exponents and significands, floats that are no
//! output value at all, not finite ones); a prover whose output rows say other floats than the last layer computed has no proof that
//! verifies; and a network whose outputs would not be floats is refused. `row_exhaustive.rs` has the rows of the component.
#![cfg(feature = "forgery")]

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use stwo::core::fields::m31::BaseField;
use stwo::prover::backend::Column;
use stwo::prover::backend::simd::column::BaseColumn;

use tt_zkml::air::Kind;
use tt_zkml::air::kind::OutCols;
use tt_zkml::air::spec::*;
use tt_zkml::air::trace::{HOOK, output_row};
use tt_zkml::device::Dtype;
use tt_zkml::proof::{self, ProveError, prove_unchecked, prove_witness};
use tt_zkml::witness::*;

const NO: Option<i32> = Option::None;

fn floats(len: usize, seed: u32, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            lo + ((s >> 8) as f32 / (1u32 << 24) as f32) * (hi - lo)
        })
        .collect()
}

fn set_hook(f: impl Fn(&Kind, &mut Vec<BaseColumn>) + 'static) {
    HOOK.with(|h| *h.borrow_mut() = Some(Box::new(f)));
}
fn clear_hook() {
    HOOK.with(|h| *h.borrow_mut() = None);
}

/// A network of the given activations with random weights; `scale`: of the weights of the last layer (it moves the exponent of the output).
fn network(m: usize, dims: &[usize], acts: &[Activation], bits: u32, seed: u32, scale: f32, bias: bool) -> NetworkWitness {
    let layers = dims.len() - 1;
    let x = floats(m * dims[0], seed, -1.0, 1.0);
    let mut w: Vec<Vec<f32>> = (0..layers).map(|l| floats(dims[l] * dims[l + 1], seed + 17 * (l as u32 + 1), -1.0, 1.0)).collect();
    w[layers - 1].iter_mut().for_each(|v| *v *= scale);
    let b: Vec<Vec<f32>> = (0..layers).map(|l| if bias { floats(dims[l + 1], seed + 1000 + l as u32, -0.5, 0.5) } else { Vec::new() }).collect();
    NetworkWitness::simulate_full(m, dims, acts, &x, &w, Dtype::F32, bits, &b, &vec![NO; layers]).unwrap()
}

/// The honest proof: its floats are the integers of the execution at the exponent of the output, exactly, and it verifies.
#[test]
fn the_output_of_a_proof_is_the_float_of_every_integer() {
    use Activation::*;
    for bits in [BITS_NARROW, BITS_WIDE] {
        for (acts, scale) in [
            (vec![Relu, None], 1.0f32),
            (vec![None, Relu], 1.0),
            (vec![Relu, Sigmoid], 1.0),
            (vec![Tanh, Softmax], 1.0),
            (vec![Gelu, Tanh], 1.0),
            (vec![Relu, None], 1.0e-20), // tiny weights: a large exponent of the output, tiny floats
            (vec![Relu, None], 1.0e12),  // large weights: a negative exponent, large floats
            (vec![None], 3.0e-33),
        ] {
            let dims: Vec<usize> = std::iter::repeat_n(6, acts.len() + 1).collect();
            // (a bias where the weights are ordinary: with the scaled ones it would not be at the scale of the accumulator)
            let w = network(3, &dims, &acts, bits, 7 + bits, scale, scale == 1.0);
            w.check().unwrap();
            let e = exponents(&w.specs).last().unwrap().1;
            let proof = prove_witness(&w).unwrap();
            proof::verify(&proof, &w.public_inputs()).unwrap();
            let want: Vec<f32> = w.output().iter().map(|&o| (o as f64 * 2f64.powi(-(e as i32))) as f32).collect();
            assert_eq!(proof.output.iter().map(|f| f.to_bits()).collect::<Vec<_>>(), want.iter().map(|f| f.to_bits()).collect::<Vec<_>>(), "{bits} bits, {acts:?}, x {scale}");
            assert!(proof.output.iter().all(|f| f.is_finite() && (*f == 0.0 || f.is_normal())), "every output is a normal float or +0.0");
            assert_eq!(proof.quantized_output().as_deref(), Some(w.output()));
            assert_eq!(proof.output_step(), 2f32.powi(-(e as i32)));
            println!("{bits} bits, {acts:?}, weights x {scale}: exponent {e}, first outputs {:?}", &proof.output[..3]);
        }
    }
}

/// Every other float in the place of an output is refused. The statement is the floats: there is exactly one tensor of floats a
/// model gives for an input.
#[test]
fn another_float_is_not_the_output() {
    use Activation::*;
    let mut tried = 0;
    for bits in [BITS_NARROW, BITS_WIDE] {
        for (acts, scale) in [(vec![Relu, None], 1.0f32), (vec![Tanh, Softmax], 1.0), (vec![Relu, Relu], 1.0e-9), (vec![None], 1.0e9)] {
            let dims: Vec<usize> = std::iter::repeat_n(6, acts.len() + 1).collect();
            let w = network(2, &dims, &acts, bits, 31 + bits, scale, scale == 1.0);
            let public = w.public_inputs();
            let proof = prove_witness(&w).unwrap();
            proof::verify(&proof, &public).unwrap();
            let step = proof.output_step();
            for i in 0..proof.output.len() {
                let v = proof.output[i];
                let b = v.to_bits();
                let mut others: Vec<f32> = vec![
                    v + step,
                    v - step,
                    v + step / 2.0,          // between two output values
                    -v,                       // the other sign (for a zero: -0.0)
                    v * 2.0,                  // another exponent
                    v / 2.0,
                    f32::from_bits(b ^ 1),    // one unit in the last place
                    f32::from_bits(b ^ (1 << 22)),
                    f32::from_bits(b ^ 0x8000_0000),
                    f32::from_bits(b.wrapping_add(1 << 23)),
                    0.0,
                    -0.0,
                    f32::from_bits(1),        // a subnormal
                    f32::MIN_POSITIVE,
                    f32::MAX,
                    f32::NAN,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    proof.output[(i + 1) % proof.output.len()], // the output of another element
                ];
                others.retain(|o| o.to_bits() != b);
                for o in others {
                    let mut forged = proof.clone();
                    forged.output[i] = o;
                    assert!(proof::verify(&forged, &public).is_err(), "SOUNDNESS: {bits} bits, {acts:?}: output[{i}] = {v:e} ({b:#x}) accepted as {o:e} ({:#x})", o.to_bits());
                    tried += 1;
                }
            }
            // the size
            let mut forged = proof.clone();
            forged.output.pop();
            assert!(proof::verify(&forged, &public).is_err());
            let mut forged = proof.clone();
            forged.output.push(0.0);
            assert!(proof::verify(&forged, &public).is_err());
        }
    }
    println!("{tried} other floats refused");
    assert!(tried > 1500);
}

/// A zero output is +0.0: the proof of a network whose outputs are all zero has them all as +0.0, and -0.0 is refused for each.
#[test]
fn a_zero_output_is_positive_zero() {
    for bits in [BITS_NARROW, BITS_WIDE] {
        // a blank input and no bias: every accumulator and every output is zero
        let x = vec![0.0f32; 2 * 4];
        let w = vec![floats(4 * 4, 3, -1.0, 1.0), floats(4 * 3, 4, -1.0, 1.0)];
        let wit = NetworkWitness::simulate_bits(2, &[4, 4, 3], &[Activation::Relu, Activation::None], &x, &w, Dtype::F32, bits).unwrap();
        let public = wit.public_inputs();
        let proof = prove_witness(&wit).unwrap();
        proof::verify(&proof, &public).unwrap();
        assert!(proof.output.iter().all(|f| f.to_bits() == 0), "{:?}", proof.output);
        for i in 0..proof.output.len() {
            let mut forged = proof.clone();
            forged.output[i] = -0.0;
            assert!(proof::verify(&forged, &public).is_err(), "SOUNDNESS: {bits} bits: -0.0 accepted for the zero output {i}");
        }
    }
}

/// A prover whose output rows state other floats than the integers the last layer computed. Its statement (and so its transcript)
/// has the forged floats, its output rows are valid rows of the forged integers, and the rows of the last layer are the honest ones:
/// every constraint holds. What refuses it is the lookup between the two: the output rows read integers that nothing yields.
#[test]
fn output_rows_that_do_not_read_the_last_layer_are_refused() {
    use Activation::*;
    let mut refused_by_the_verifier = 0;
    for bits in [BITS_NARROW, BITS_WIDE] {
        for acts in [vec![Relu, None], vec![None, Relu], vec![Relu, Sigmoid]] {
            let w = network(2, &[6, 6, 6], &acts, bits, 51 + bits, 1.0, false);
            let public = w.public_inputs();
            // the honest columns of every component
            let honest: Rc<RefCell<HashMap<String, Vec<Vec<BaseField>>>>> = Rc::default();
            let record = honest.clone();
            set_hook(move |kind, cols| {
                record.borrow_mut().insert(format!("{kind:?}"), cols.iter().map(|c| c.to_cpu()).collect());
            });
            let proof = prove_unchecked(&w);
            clear_hook();
            proof::verify(&proof.unwrap(), &public).unwrap();
            let qmax = w.specs[0].qmax();
            for (i, delta) in [(0usize, 1i32), (0, -1), (5, 1), (11, 3)] {
                // the liar: another integer for one output, in the witness (so in the statement and in the output rows)
                let mut liar = w.clone();
                let last = liar.out.len() - 1;
                let o = liar.out[last][i];
                let forged = if (o + delta).abs() <= qmax { o + delta } else { o - delta };
                liar.out[last][i] = forged;
                // ... and the honest rows everywhere but in the output component
                let honest = honest.clone();
                set_hook(move |kind, cols| {
                    if matches!(kind, Kind::Output { .. }) {
                        return;
                    }
                    let h = honest.borrow();
                    let columns = &h[&format!("{kind:?}")];
                    for (c, values) in cols.iter_mut().zip(columns) {
                        values.iter().enumerate().for_each(|(r, v)| c.set(r, *v));
                    }
                });
                let result = prove_unchecked(&liar);
                clear_hook();
                match result {
                    Ok(p) => {
                        assert_eq!(p.quantized_output().unwrap()[i], forged, "the statement of the liar has the forged output");
                        assert!(proof::verify(&p, &public).is_err(), "SOUNDNESS: {bits} bits, {acts:?}: output {i} stated as {forged} instead of {o}");
                        refused_by_the_verifier += 1;
                    }
                    Err(ProveError::Prover(_)) => {}
                    Err(e) => panic!("refused for another reason: {e}"),
                }
            }
            // and output rows that are no rows: the honest integer with another significand, another exponent, another sign,
            // and with the float columns of another integer
            let c = OutCols::of(bits);
            let e = exponents(&w.specs).last().unwrap().1 as i32;
            let o = w.output()[0];
            let other = output_row(&c, e, if o.abs() < qmax / 2 { 2 * o + 1 } else { o / 4 }).unwrap();
            for which in ["m + 1", "ep + 1", "sg", "m, ep of another integer"] {
                let (other, c2) = (other.clone(), c.clone());
                set_hook(move |kind, cols| {
                    if matches!(kind, Kind::Output { .. }) {
                        let one = BaseField::from(1u32);
                        match which {
                            "m + 1" => { let v = cols[c2.m].at(0) + one; cols[c2.m].set(0, v) }
                            "ep + 1" => { let v = cols[c2.ep].at(0) + one; cols[c2.ep].set(0, v) }
                            "sg" => { let v = one - cols[c2.sg].at(0); cols[c2.sg].set(0, v) }
                            _ => { cols[c2.m].set(0, other[c2.m]); cols[c2.ep].set(0, other[c2.ep]) }
                        }
                    }
                });
                let result = prove_unchecked(&w);
                clear_hook();
                match result {
                    Ok(p) => assert!(proof::verify(&p, &public).is_err(), "SOUNDNESS: {bits} bits, {acts:?}: an output row with another {which} verifies"),
                    Err(ProveError::Prover(_)) => {}
                    Err(e) => panic!("refused for another reason: {e}"),
                }
            }
        }
    }
    assert!(refused_by_the_verifier > 0, "no forgery got as far as the verifier: the test would be vacuous");
}

/// The exponent of the output has to be one at which every output is a float: a network whose outputs would be below the smallest
/// normal float or above the largest is refused, by the simulation, by the check of a witness and by the verifier.
#[test]
fn outputs_that_are_not_floats_are_refused() {
    for bits in [BITS_NARROW, BITS_WIDE] {
        let min = out_exponent_min(bits);
        let spec = |ko: i32, kw: i32, kx: i32| LayerSpec { m: 1, k: 1, n: 1, act: Activation::None, ko, kw, kx, bits, bias: false, skip_from: NO, input_from: Option::None, zin: bits as i32, geo: Default::default(), wq: false };
        // (the exponent of the output is kx + kw + ko)
        for (e, ok) in [(min, true), (min - 1, false), (OUT_EXPONENT_MAX, true), (OUT_EXPONENT_MAX + 1, false), (0, true), (-200, false), (300, false)] {
            let (kx, kw) = ((e / 2).clamp(-122, 126) as i32, (e - e / 2 + 3).clamp(-122, 126) as i32);
            let ko = (e - kx as i64 - kw as i64) as i32;
            if !(-20..=6).contains(&ko) {
                continue;
            }
            let specs = [spec(ko, kw, kx)];
            assert_eq!(exponents(&specs)[0].1, e);
            assert_eq!(validate_output_exponent(&specs).is_ok(), ok, "{bits} bits: the exponent {e}");
        }
        // a network: weights so large that the outputs pass the largest float
        let x = floats(2 * 4, 9, -1.0, 1.0);
        // (inputs up to 2^12 times weights up to 2^120: outputs up to about 2^133)
        let large_x: Vec<f32> = x.iter().map(|v| v * 4096.0).collect();
        let huge = vec![floats(4 * 3, 10, -1.0, 1.0).iter().map(|v| v * 2f32.powi(120)).collect::<Vec<_>>()];
        let e = NetworkWitness::simulate_bits(2, &[4, 3], &[Activation::None], &large_x, &huge, Dtype::F32, bits).err().expect("outputs above the largest float").to_string();
        assert!(e.contains("exponent of the output"), "{e}");
        // and a statement that claims such an exponent, with whatever output
        let fine = vec![floats(4 * 3, 10, -1.0, 1.0)];
        let wit = NetworkWitness::simulate_bits(2, &[4, 3], &[Activation::None], &x, &fine, Dtype::F32, bits).unwrap();
        let public = wit.public_inputs();
        let proof = prove_witness(&wit).unwrap();
        for shift in [-140, 150] {
            let mut forged = proof.clone();
            forged.specs.iter_mut().for_each(|s| s.kx += shift);
            assert!(proof::verify(&forged, &public).is_err(), "{bits} bits: an exponent of the input moved by {shift} verifies");
        }
        // exponents that are each in their range, with a sum that is not: the verifier names the exponent of the output (before
        // it computes anything), and so does the check of a witness
        for shift in [100, -93] {
            let mut forged = proof.clone();
            forged.specs.iter_mut().for_each(|s| { s.kx += shift; s.kw += shift; });
            tt_zkml::air::spec::validate_exponents(&forged.specs).expect("each exponent is in its range");
            let e = proof::verify(&forged, &public).expect_err("an output exponent outside the range verifies").to_string();
            assert!(e.contains("exponent of the output"), "{bits} bits, {shift}: {e}");
            let mut other = wit.clone();
            other.specs = forged.specs.clone();
            let e = other.check().err().expect("a witness with an output exponent outside the range passes its check").to_string();
            assert!(e.contains("exponent of the output"), "{bits} bits, {shift}: {e}");
        }
        // an output of another size, or with values that are not finite: refused as such
        let edits: [fn(&mut Vec<f32>); 6] = [|o| o.push(0.0), |o| { o.pop(); }, |o| o.clear(), |o| o[0] = f32::INFINITY, |o| o[1] = f32::NEG_INFINITY, |o| o[2] = f32::NAN];
        for edit in edits {
            let mut forged = proof.clone();
            edit(&mut forged.output);
            let e = proof::verify(&forged, &public).expect_err("an output of another size or with a non-finite value verifies").to_string();
            assert!(e.contains("wrong size or values that are not finite"), "{bits} bits: {e}");
        }
    }
}
