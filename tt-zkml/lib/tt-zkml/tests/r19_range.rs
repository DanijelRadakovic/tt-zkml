//! The copies of the range table (2026-12-18). The range lookups of a statement are spread over copies of the table, a copy
//! for every 2^30 lookups, so that no tuple of the relation is used p times. A real statement with several copies has more
//! than a billion range lookups; here the size of a copy is set to 2^10 lookups (a switch of the test builds), so that small
//! networks have hundreds of copies and every path is run: the prover's and the verifier's choice of the copy of each lookup,
//! the table with its copies, the multiplicities.
//!
//! A program of its own, with one test: the switch is one value for the whole process.

use std::sync::atomic::Ordering;

use stwo::core::fields::m31::BaseField;
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::Column;
use tt_zkml::air::kind::{range_starts, RANGE_GROUP_LOG_TEST};
use tt_zkml::air::spec::*;
use tt_zkml::air::trace::HOOK;
use tt_zkml::air::{check_lookup_budget, layout, range_lookups, Kind};
use tt_zkml::device::Dtype;
use tt_zkml::proof::{self, prove_unchecked, prove_witness};
use tt_zkml::witness::NetworkWitness;

fn lcg(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            lo + ((s >> 40) as f32 / (1u64 << 24) as f32) * (hi - lo)
        })
        .collect()
}

fn net(dims: &[usize], acts: &[Activation], bits: u32, seed: u64, bias: bool, skips: &[Option<i32>]) -> NetworkWitness {
    let w: Vec<Vec<f32>> = (0..dims.len() - 1).map(|l| lcg(seed + l as u64, dims[l] * dims[l + 1], -1.0, 1.0)).collect();
    let b: Vec<Vec<f32>> = if bias { (0..dims.len() - 1).map(|l| lcg(seed + 50 + l as u64, dims[l + 1], -0.5, 0.5)).collect() } else { Vec::new() };
    NetworkWitness::simulate_full(3, dims, acts, &lcg(seed + 99, 3 * dims[0], -2.0, 2.0), &w, Dtype::F32, bits, &b, skips).unwrap()
}

fn copies(kinds: &[Kind]) -> u32 {
    kinds.iter().find_map(|k| if let Kind::Table { groups } = k { Some(*groups) } else { None }).unwrap()
}

#[test]
fn a_statement_with_many_copies_of_the_range_table() {
    use Activation::*;
    let no = Option::None;
    let nets = |_: ()| {
        vec![
            ("ReLU", net(&[8, 16, 8], &[Relu, None], 7, 1, false, &[no, no])),
            ("bias and a skip connection", net(&[8, 8, 8, 8], &[Relu, Relu, None], 7, 2, true, &[no, no, Some(0)])),
            ("table activations and a softmax, 10 bits", net(&[8, 12, 8, 6], &[Gelu, Tanh, Softmax], 10, 3, true, &[no, no, no])),
        ]
    };
    // ---- one copy (the size a statement really has): the proofs of the small networks ----
    let single: Vec<_> = nets(()).into_iter().map(|(name, w)| {
        assert_eq!(copies(&layout(&w.specs)), 1, "{name}");
        let p = prove_witness(&w).unwrap();
        proof::verify(&p, &w.public_inputs()).unwrap();
        (name, w, p)
    }).collect();

    // ---- copies of 2^10 lookups ----
    RANGE_GROUP_LOG_TEST.store(10, Ordering::Relaxed);
    for (name, w, one_copy) in &single {
        let kinds = layout(&w.specs);
        let n = copies(&kinds);
        assert!(n >= 5, "{name}: {n} copies");
        check_lookup_budget(&kinds).unwrap();
        // every range lookup has a copy the table has, and the copies of a component follow each other
        let starts = range_starts(&kinds);
        assert!(starts.windows(2).all(|s| s[0] <= s[1]));
        let public = w.public_inputs();
        let proof = prove_witness(w).unwrap();
        proof::verify(&proof, &public).unwrap();
        proof::verify(&proof::Proof::from_bytes(&proof.to_bytes()).unwrap(), &public).unwrap();
        assert_eq!(proof.output, one_copy.output);
        // the proof made with one copy is a proof of another circuit: its lookups all name copy 0, the table here has many
        assert!(proof::verify(one_copy, &public).is_err(), "{name}: a proof with one copy verifies against the statement with {n}");
        // another output is refused, as ever
        let mut forged = proof.clone();
        forged.bump_output(0, 1);
        assert!(proof::verify(&forged, &public).is_err());

        // A value outside the table in a range-checked column, with every row constraint kept: not possible in general, so the
        // forgery is of the table. The multiplicity of a value is moved to ANOTHER copy: every value is still in "the table", but
        // not in the copy its lookup names. The sums of the copies do not cancel.
        let moved = std::rc::Rc::new(std::cell::Cell::new(false));
        let flag = moved.clone();
        HOOK.with(|h| {
            *h.borrow_mut() = Some(Box::new(move |kind: &Kind, cols: &mut Vec<BaseColumn>| {
                if let Kind::Table { groups } = kind {
                    // the first booked row of copy 0 gives one of its uses to the same value of the last copy
                    let rows = cols[0].len();
                    let from = (0..256).find(|&r| cols[0].at(r).0 > 0).expect("copy 0 is used");
                    let to = (*groups as usize - 1) * 256 + from;
                    assert!(to < rows && to != from);
                    let (a, b) = (cols[0].at(from) - BaseField::from(1u32), cols[0].at(to) + BaseField::from(1u32));
                    cols[0].set(from, a);
                    cols[0].set(to, b);
                    flag.set(true);
                }
            }))
        });
        let made = prove_unchecked(w);
        HOOK.with(|h| *h.borrow_mut() = Option::None);
        assert!(moved.get());
        let forged = made.expect("the constraints of every row hold: the proof is made");
        assert!(proof::verify(&forged, &public).is_err(), "SOUNDNESS: {name}: a use booked on another copy of the range table verifies");
        println!("{name}: {} range lookups in {n} copies of the table: proven, verified; a use moved to another copy is refused", range_lookups(&kinds));
    }
    // a verifier with copies of another size has another circuit: the proofs made with 2^10 do not verify with 2^12, nor with one copy
    let (_, w, _) = &single[1];
    let proof = prove_witness(w).unwrap();
    RANGE_GROUP_LOG_TEST.store(12, Ordering::Relaxed);
    assert!(proof::verify(&proof, &w.public_inputs()).is_err());
    RANGE_GROUP_LOG_TEST.store(0, Ordering::Relaxed);
    assert!(proof::verify(&proof, &w.public_inputs()).is_err());
    proof::verify(&single[1].2, &w.public_inputs()).unwrap();
}
