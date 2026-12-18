//! Regression tests for the soundness audit (an integration test: it needs the `forgery` feature, which `cargo test` enables): a malicious prover (who is not bound by the honest trace generation) forges columns, and `verify` must reject
//! every forgery. Each test is one finding of the audit; before the fixes `verify` accepted all of them (see tt-zkml/docs/audit.md).
//!
//! The forgeries are written through `air::trace::HOOK`, which lets a test rewrite the columns of a component before they are committed.

use stwo::core::fields::m31::BaseField;
use stwo::prover::backend::Column;
use stwo::prover::backend::simd::column::BaseColumn;

use tt_zkml::air::kind::{QCols, RqCols};
use tt_zkml::air::{Kind, Which};
use tt_zkml::air::spec::*;
use tt_zkml::air::trace::{HOOK, quant_row, requant_row, requant_row_unbounded};
use tt_zkml::device::Dtype;
use tt_zkml::proof::{self, Proof, ProveError, prove_unchecked, prove_witness};
use tt_zkml::witness::*;

type Cols = Vec<BaseColumn>;

/// Pseudo-random floats in `[lo, hi)`.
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

fn digits(v: i64) -> [u32; 4] {
    assert!((0..1 << 28).contains(&v), "{v}");
    [(v & 127) as u32, ((v >> 7) & 127) as u32, ((v >> 14) & 127) as u32, ((v >> 21) & 127) as u32]
}

fn bf(v: i64) -> BaseField {
    BaseField::from(v as i32)
}

/// The forged proof must not exist or must not verify.
fn assert_rejected(forged: Result<Proof, ProveError>, public: &PublicInputs, what: &str) {
    clear_hook();
    match forged {
        Err(_) => {}
        Ok(p) => assert!(proof::verify(&p, public).is_err(), "SOUNDNESS BUG: the verifier accepted {what}"),
    }
}

/// Recomputes accumulators, exponents and outputs of the layers from `from` on, as an honest prover of the forged quantized tensors would.
fn recompute(w: &mut NetworkWitness, from: usize, keep_ko: bool) {
    for l in from..w.specs.len() {
        let s = w.specs[l];
        let acc = matmul(s.m, s.k, s.n, w.x(l), &w.q_w[l]);
        if !keep_ko {
            w.specs[l].ko = choose_ko(&acc);
        }
        let spec = w.specs[l];
        w.out[l] = acc.iter().map(|&a| activate(a, &spec)).collect();
        w.acc[l] = acc;
    }
}

/// Writes one complete, possibly malicious row of a float-tensor component: the quantization witness for the given values, with the field arithmetic of an
/// attacker (`r` is the remainder as the attacker claims it, `clamp`: the row says "tiny float").
#[allow(clippy::too_many_arguments)]
fn fill(cols: &mut Cols, c: &QCols, row: usize, kexp: i32, s: u32, m: BaseField, ep: u32, q: i32, qa: u32, sh: u32, r: i64, clamp: bool) {
    let n = c.nz.as_ref().unwrap();
    for i in 0..c.total {
        cols[i].set(row, BaseField::from(0u32));
    }
    let set = |cols: &mut Cols, i: usize, v: u32| cols[i].set(row, BaseField::from(v));
    cols[c.q].set(row, bf(q as i64));
    set(cols, c.s, s);
    cols[c.m].set(row, m);
    set(cols, c.ep, ep);
    let raw = 150 - ep as i64 - kexp as i64;
    set(cols, n.qa, qa);
    set(cols, n.p2, 1u32 << sh);
    set(cols, n.sh, sh);
    if clamp {
        set(cols, n.c, 1);
        set(cols, n.diff, (raw - 25).max(0) as u32);
    } else {
        set(cols, n.diff, (24 - raw).max(0) as u32);
    }
    cols[n.r].set(row, bf(r));
    let half = 1i64 << (sh - 1);
    for (&i, d) in n.v1.iter().zip(digits((half - 1 + r).max(0))) {
        set(cols, i, d);
    }
    for (&i, d) in n.v2.iter().zip(digits((half - 1 - r).max(0))) {
        set(cols, i, d);
    }
    let g = 127 - qa;
    set(cols, n.g, g);
    if g == 0 {
        set(cols, n.z, 1);
    } else {
        cols[n.ginv].set(row, BaseField::from(g).inverse());
    }
}

/// A 2 x 4 input and a 4 x 3 weight matrix with two exact zeros (they quantize to 0 with a tiny float: a clamped shift).
fn tiny_weight_setup() -> (NetworkWitness, NetworkWitness, PublicInputs) {
    let x = floats(2 * 4, 1, -2.0, 2.0);
    let mut w0 = floats(4 * 3, 2, -1.0, 1.0);
    w0[1] = 0.0;
    w0[5] = 0.0;
    let honest = NetworkWitness::simulate(2, &[4, 3], &[false], &x, &[w0], Dtype::F32).unwrap();
    honest.check().unwrap();
    let public = honest.public_inputs();
    (honest.clone(), honest, public)
}

/// F2: a clamped shift of 25 made `qa * 2^25` wrap (`64 * 2^25 = 2^31 = 1 mod p`): a zero weight was "quantized" to 64.
#[test]
fn f2_a_zero_weight_cannot_be_quantized_to_64() {
    let (honest, mut forged, public) = tiny_weight_setup();
    forged.q_w[0][1] = 64;
    recompute(&mut forged, 0, false);
    assert_ne!(forged.output(), honest.output());
    set_hook(|kind, cols| {
        if let Kind::Tensor { layer: 0, which: Which::W, kexp, .. } = kind {
            let c = QCols::new(*kexp);
            // 0.0: s = 0, m = 0, e' = 1; q = qa = 64 with sh = 25 and r = 0 - 64 * 2^25 = -1 (mod p)
            fill(cols, &c, 1, *kexp, 0, BaseField::from(0u32), 1, 64, 64, 25, -1, true);
        }
    });
    assert_rejected(prove_unchecked(&forged), &public, "a zero weight quantized to 64");
}

/// F1: `m` was only bound through `2m + s`, so `(s, m)` and `(1 - s, m + 2^30)` were the same float: the sign of a tiny float could be flipped.
#[test]
fn f1_the_mantissa_and_sign_of_a_float_are_pinned() {
    let (honest, mut forged, public) = tiny_weight_setup();
    forged.q_w[0][1] = -32;
    recompute(&mut forged, 0, false);
    assert_ne!(forged.output(), honest.output());
    set_hook(|kind, cols| {
        if let Kind::Tensor { layer: 0, which: Which::W, kexp, .. } = kind {
            let c = QCols::new(*kexp);
            let m = BaseField::from((1u32 << 30) - 1); // the other solution of 2m + s = 0
            fill(cols, &c, 1, *kexp, 1, m, 1, -32, 32, 25, -1, true);
        }
    });
    assert_rejected(prove_unchecked(&forged), &public, "a flipped sign through an unpinned mantissa");
}

/// F1, isolated from the clamped-shift fix (since the weights are a committed model, the pin is the equality of the row with the model's columns): a float with a raw shift of 24 (not clamped), whose sign and mantissa are replaced by the other solution of
/// `2m + s = sm` (`m + 2^30`, flipped sign). The row satisfies every constraint of the tensor component; only the pinning of `s` and `m` to the public
/// float rejects it.
#[test]
fn f1b_the_mantissa_is_pinned_even_when_every_constraint_holds() {
    // the weights have absmax just below 1, so kw = 7; a float with biased exponent 119 has a raw shift 150 - 119 - 7 = 24
    let x = floats(2 * 4, 1, -2.0, 2.0);
    let mut w0 = floats(4 * 3, 2, -1.0, 1.0);
    w0[1] = 0.0046875; // 2^-8 * 1.2: scaled by 2^7 it is 0.6 -> q = 1
    let honest = NetworkWitness::simulate(2, &[4, 3], &[false], &x, &[w0.clone()], Dtype::F32).unwrap();
    honest.check().unwrap();
    assert_eq!(honest.specs[0].kw, 7);
    assert_eq!(honest.q_w[0][1], 1);
    let (s, m, ep) = float_parts(w0[1]);
    assert_eq!((s, ep), (0, 119));
    let public = honest.public_inputs();
    let mut forged = honest.clone();
    forged.q_w[0][1] = -65; // sign flipped, qa + 64
    recompute(&mut forged, 0, false);
    assert_ne!(forged.output(), honest.output());
    set_hook(move |kind, cols| {
        if let Kind::Tensor { layer: 0, which: Which::W, kexp, .. } = kind {
            let c = QCols::new(*kexp);
            // s = 1 and m' = m + 2^30 - 1 give the same 2m + s; qa = 1 + 64 with sh = 24, r = m' - 65 * 2^24 = m - 2^24 - 1 (mod p)
            let m_alt = BaseField::from(m) + BaseField::from((1u32 << 30) - 1);
            let r = m as i64 - (1i64 << 24) - 1;
            fill(cols, &c, 1, *kexp, 1, m_alt, ep, -65, 65, 24, r, false);
        }
    });
    assert_rejected(prove_unchecked(&forged), &public, "a flipped sign and shifted mantissa that satisfy every constraint");
}

/// F3: left-shift requantization wrapped: acc = 2^25 with ko = 6 gave `2^31 mod p = 1` (the true exponent is -19 and the true output 64).
#[test]
fn f3_a_left_shift_cannot_wrap() {
    let k = 2200;
    let mut x = vec![0f32; k];
    let mut w = vec![0f32; k * 2];
    for i in 0..2080 {
        x[i] = 127.0;
        w[i * 2] = 127.0;
    }
    for i in 2080..2128 {
        x[i] = 1.0;
        w[i * 2] = 127.0;
    }
    x[2128] = 1.0;
    w[2128 * 2] = 16.0;
    w[2080 * 2 + 1] = 1.0;
    let honest = NetworkWitness::simulate(1, &[k, 2], &[false], &x, &[w], Dtype::F32).unwrap();
    honest.check().unwrap();
    assert_eq!(honest.acc[0], vec![1 << 25, 1]);
    let public = honest.public_inputs();
    let mut forged = honest.clone();
    forged.specs[0].ko = 6;
    forged.out[0] = vec![1, 64];
    set_hook(|kind, cols| {
        if let Kind::Requant { layer: 0, spec, .. } = kind {
            let c = RqCols::new(spec);
            let h = c.hit.as_ref().unwrap();
            let t = spec.hit_threshold() as i64;
            cols[h.hp].set(0, BaseField::from(1u32));
            for (&i, d) in h.limbs.iter().zip(digits((1i64 << 25) - t)) {
                cols[i].set(0, BaseField::from(d));
            }
        }
    });
    assert_rejected(prove_unchecked(&forged), &public, "a wrapped left shift");
}

/// F4a: the "largest accumulator" could be a padding row, so an exponent that is not the largest was accepted.
#[test]
fn f4a_the_largest_accumulator_cannot_be_a_padding_row() {
    let x = floats(3 * 4, 11, -2.0, 2.0);
    let w = floats(4 * 3, 12, -1.0, 1.0);
    let honest = NetworkWitness::simulate(3, &[4, 3], &[false], &x, &[w], Dtype::F32).unwrap();
    assert!(honest.specs[0].ko < -1);
    let public = honest.public_inputs();
    let mut forged = honest.clone();
    forged.specs[0].ko -= 1; // not the largest exponent
    recompute(&mut forged, 0, true);
    assert_ne!(forged.output(), honest.output());
    set_hook(|kind, cols| {
        if let Kind::Requant { layer: 0, spec, .. } = kind {
            let c = RqCols::new(spec);
            let row = spec.matmul_rows(); // the first padding row
            let acc = spec.hit_threshold() as i32;
            let out = activate(acc, spec);
            for (i, v) in requant_row(spec, &c, row, acc, out, 1).unwrap().into_iter().enumerate() {
                cols[i].set(row, v);
            }
        }
    });
    assert_rejected(prove_unchecked(&forged), &public, "a padding row as the largest accumulator");
}

/// F4b: the same for the scaler of a float tensor: `kw - 1` with a padding row as the largest element.
#[test]
fn f4b_the_largest_float_cannot_be_a_padding_row() {
    let x = floats(2 * 4, 21, -2.0, 2.0);
    let w = floats(4 * 3, 22, -1.0, 1.0);
    let honest = NetworkWitness::simulate(2, &[4, 3], &[false], &x, &[w.clone()], Dtype::F32).unwrap();
    let public = honest.public_inputs();
    let mut forged = honest.clone();
    forged.specs[0].kw -= 1;
    let kw = forged.specs[0].kw;
    forged.q_w[0] = w.iter().map(|&v| quantize(v, 2f32.powi(kw), Dtype::F32)).collect();
    recompute(&mut forged, 0, false);
    assert_ne!(forged.output(), honest.output());
    set_hook(|kind, cols| {
        if let Kind::Tensor { layer: 0, which: Which::W, kexp, spec, .. } = kind {
            let c = QCols::new(*kexp);
            let row = spec.k * spec.n;
            for (i, v) in quant_row(*kexp, &c, row, (0, 254, (149 - *kexp) as u32), 127, true).unwrap().into_iter().enumerate() {
                cols[i].set(row, v);
            }
        }
    });
    assert_rejected(prove_unchecked(&forged), &public, "a padding row as the largest float");
}

/// F5: a right-shift exponent one too large was accepted when `127 * 2^s < max|acc| < 127 * 2^s + 2^(s-1)` (the output rounds to 127).
#[test]
fn f5_a_requantization_exponent_that_overflows_127_is_rejected() {
    let honest = NetworkWitness::simulate(1, &[2, 2], &[false], &[127.0, 2.0], &[vec![127.0, 1.0, 64.0, 0.0]], Dtype::F32).unwrap();
    honest.check().unwrap();
    assert_eq!(honest.acc[0], vec![16257, 127]);
    assert_eq!(honest.specs[0].ko, -8);
    let public = honest.public_inputs();
    let mut forged = honest.clone();
    forged.specs[0].ko = -7;
    recompute(&mut forged, 0, true);
    // the row of 16257 is complete and consistent except that its bound limbs stay zero: only the bound `acc <= 127 * 2^s` can reject it
    set_hook(|kind, cols| {
        if let Kind::Requant { layer: 0, spec, .. } = kind {
            let c = RqCols::new(spec);
            for (i, v) in requant_row_unbounded(spec, &c, 0, 16257, 127, 1).unwrap().into_iter().enumerate() {
                cols[i].set(0, v);
            }
        }
    });
    assert_rejected(prove_unchecked(&forged), &public, "an exponent one too large (127 * 2^s < |acc|)");
}

/// F6: under a ReLU the raw negative accumulators were not bounded by the exponent.
#[test]
fn f6_a_relu_layer_bounds_its_negative_accumulators() {
    let honest = NetworkWitness::simulate(1, &[1, 2], &[true], &[127.0], &[vec![-127.0, 1.0]], Dtype::F32).unwrap();
    honest.check().unwrap();
    assert_eq!(honest.acc[0], vec![-16129, 127]);
    let public = honest.public_inputs();
    let mut forged = honest.clone();
    forged.specs[0].ko = -1;
    recompute(&mut forged, 0, true);
    // the row of -16129 is complete and consistent except that its bound limbs stay zero (hit on its magnitude)
    set_hook(|kind, cols| {
        if let Kind::Requant { layer: 0, spec, .. } = kind {
            let c = RqCols::new(spec);
            for (i, v) in requant_row_unbounded(spec, &c, 0, -16129, 0, -1).unwrap().into_iter().enumerate() {
                cols[i].set(0, v);
            }
        }
    });
    assert_rejected(prove_unchecked(&forged), &public, "a ReLU layer with an exponent too large for its negative accumulators");
}

/// F7: the verifier took the activations and the shapes of the layers from the proof.
#[test]
fn f7_the_statement_is_bound_to_the_verifiers_model() {
    let x = floats(4 * 8, 31, -2.0, 2.0);
    let w = floats(8 * 8, 32, -1.0, 1.0);
    let honest = NetworkWitness::simulate(4, &[8, 8], &[false], &x, &[w.clone()], Dtype::F32).unwrap();
    let public = honest.public_inputs();
    // another activation
    let relu = NetworkWitness::simulate(4, &[8, 8], &[true], &x, &[w.clone()], Dtype::F32).unwrap();
    let proof = prove_witness(&relu).unwrap();
    assert_ne!(proof.quantized_output().as_deref(), Some(honest.output()));
    assert!(proof::verify(&proof, &public).is_err(), "a proof with another activation was accepted");
    // another split of the same flat floats (2 x 16 @ 16 x 4)
    let reshaped = NetworkWitness::simulate(2, &[16, 4], &[false], &x, &[w], Dtype::F32).unwrap();
    let proof = prove_witness(&reshaped).unwrap();
    assert!(proof::verify(&proof, &public).is_err(), "a proof of a reshaped network was accepted");
    // the honest proof still verifies, and also its own model's description
    proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
}

/// The statement is part of the transcript: moving any piece of it (exponent, activation, output, claimed sums) invalidates the proof.
#[test]
fn the_statement_and_the_claimed_sums_are_bound_to_the_transcript() {
    let honest = NetworkWitness::simulate(4, &[8, 8], &[true], &floats(32, 5, -2.0, 2.0), &[floats(64, 6, -1.0, 1.0)], Dtype::F32).unwrap();
    let public = honest.public_inputs();
    let proof = prove_witness(&honest).unwrap();
    proof::verify(&proof, &public).unwrap();
    for edit in [|p: &mut Proof| p.bump_output(0, 1), |p: &mut Proof| p.specs[0].ko -= 1, |p: &mut Proof| p.specs[0].kx -= 1, |p: &mut Proof| p.specs[0].kw += 1] {
        let mut forged = proof.clone();
        edit(&mut forged);
        assert!(proof::verify(&forged, &public).is_err());
    }
}

/// Canonical statements and bounded work: one spelling of "all zero", no absurd shapes, no non-finite floats.
#[test]
fn statements_are_canonical_and_bounded() {
    let honest = NetworkWitness::simulate(2, &[2, 2], &[false], &[1.0, 1.0, 1.0, 1.0], &[vec![0.0; 4]], Dtype::F32).unwrap();
    assert_eq!(honest.specs[0].ko, 127);
    let public = honest.public_inputs();
    let proof = prove_witness(&honest).unwrap();
    proof::verify(&proof, &public).unwrap();
    // 41 ..= 126 also meant "all zero": only 127 is allowed
    let mut forged = proof.clone();
    forged.specs[0].ko = 100;
    assert!(proof::verify(&forged, &public).is_err());
    // shapes that would make the verifier allocate gigabytes
    let mut forged = proof.clone();
    forged.specs[0].m = 1 << 40;
    assert!(proof::verify(&forged, &public).is_err());
    let mut forged = proof.clone();
    forged.specs = vec![forged.specs[0]; 100];
    forged.claimed_sums = vec![forged.claimed_sums[0]; 100];
    assert!(proof::verify(&forged, &public).is_err());
    // a float that is finite in f32 but infinite in bf16
    let mut other = public.clone();
    other.model.dtype = Dtype::Bf16;
    other.input[0] = f32::MAX;
    assert!(proof::verify(&proof, &other).is_err());
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Second audit round (findings G1 to G6).

/// G1: a left-shift requantization under a ReLU bounded only `max(acc, 0)`: a negative accumulator could exceed `127 >> ko`, so an exponent one too
/// large was accepted (acc = [20, -100]: the true exponent is 0, the forged one 1 with output [40, 0] instead of [20, 0]).
#[test]
fn g1_a_relu_left_shift_bounds_its_negative_accumulators() {
    let honest = NetworkWitness::simulate(1, &[2, 2], &[true], &[1.0, 63.0 / 64.0], &[vec![20. / 64., -100. / 64., -20. / 64., 100. / 64.]], Dtype::F32).unwrap();
    honest.check().unwrap();
    assert_eq!(honest.acc[0], vec![20, -100]);
    assert_eq!(honest.specs[0].ko, 0);
    let public = honest.public_inputs();
    let mut forged = honest.clone();
    forged.specs[0].ko = 1; // 100 * 2 = 200 > 127
    forged.out[0] = vec![40, 0];
    // the attacker's row for acc = -100 is complete and consistent except for the raw bound: it is built as the row of -63 (which fits) and then
    // given acc = -100, its ReLU limbs (-acc = 100), its hit limbs (|acc| - T = 100 - 32) and the scaled value -200
    set_hook(|kind, cols| {
        if let Kind::Requant { layer: 0, spec, .. } = kind {
            let c = RqCols::new(spec);
            let mut row = requant_row(spec, &c, 1, -63, 0, -1).unwrap();
            row[c.acc] = BaseField::from(-100i32);
            let relu = c.relu.as_ref().unwrap();
            for (i, d) in relu.neg_limbs.iter().zip(digits(100)) {
                row[*i] = BaseField::from(d);
            }
            let hit = c.hit.as_ref().unwrap();
            for (i, d) in hit.limbs.iter().zip(digits(100 - spec.hit_threshold() as i64)) {
                row[*i] = BaseField::from(d);
            }
            row[c.left_scaled.unwrap()] = BaseField::from(-200i32);
            for (i, v) in row.into_iter().enumerate() {
                cols[i].set(1, v);
            }
        }
    });
    assert_rejected(prove_unchecked(&forged), &public, "a ReLU left shift with an exponent too large for a negative accumulator");
}

/// G2: `i32::MIN.abs()` wraps in a release build, and `i32::MIN` is `-1` in M31: a public output of `i32::MIN` passed the range check and matched -1.
#[test]
fn g2_the_public_output_is_range_checked_without_overflow() {
    let honest = NetworkWitness::simulate(1, &[2, 2], &[false], &[1.0, 0.0], &[vec![-1. / 64., -100. / 64., 1. / 64., 100. / 64.]], Dtype::F32).unwrap();
    honest.check().unwrap();
    assert_eq!(honest.output(), &[-1, -100]);
    let public = honest.public_inputs();
    let mut forged = honest.clone();
    forged.out[0][0] = i32::MIN; // the same field element as -1
    let spec = forged.specs[0];
    set_hook(move |kind, cols| {
        if let Kind::Requant { layer: 0, .. } = kind {
            let c = RqCols::new(&spec);
            for (i, v) in requant_row(&spec, &c, 0, -64, -1, 0).unwrap().into_iter().enumerate() {
                cols[i].set(0, v);
            }
        }
    });
    let forged_proof = prove_unchecked(&forged);
    if let Ok(p) = &forged_proof {
        assert!(p.quantized_output().is_none(), "i32::MIN is not an output value");
    }
    assert_rejected(forged_proof, &public, "a public output of i32::MIN");
}

/// G3: a structurally malformed stwo proof (inner vectors of the wrong length) made the verifier panic, and one case aborted the process. It must be
/// a plain rejection.
#[test]
fn g3_malformed_proofs_are_rejected_without_panicking() {
    let honest = NetworkWitness::simulate(2, &[4, 3], &[true], &floats(8, 1, -2.0, 2.0), &[floats(12, 2, -1.0, 1.0)], Dtype::F32).unwrap();
    let public = honest.public_inputs();
    let proof = prove_witness(&honest).unwrap();
    proof::verify(&proof, &public).unwrap();
    let edits: Vec<(&str, fn(&mut serde_json::Value))> = vec![
        ("a sampled column with one value missing", |v| { v["sampled_values"][1][0].as_array_mut().unwrap().pop(); }),
        ("an interaction column with one value too many", |v| { let x = v["sampled_values"][2][0][0].clone(); v["sampled_values"][2][0].as_array_mut().unwrap().push(x); }),
        ("an empty sampled column", |v| { v["sampled_values"][1][0] = serde_json::json!([]); }),
        ("one decommitment missing", |v| { v["decommitments"].as_array_mut().unwrap().pop(); }),
        ("one tree of queried values missing", |v| { v["queried_values"].as_array_mut().unwrap().pop(); }),
        ("a queried column missing", |v| { v["queried_values"][1].as_array_mut().unwrap().pop(); }),
        ("a queried value missing", |v| { v["queried_values"][1][0].as_array_mut().unwrap().pop(); }),
        ("all queried values of a tree one short", |v| { for c in v["queried_values"][2].as_array_mut().unwrap() { c.as_array_mut().unwrap().pop(); } }),
        ("a composition column missing", |v| { v["sampled_values"][4].as_array_mut().unwrap().pop(); }),
        ("a model column missing", |v| { v["sampled_values"][0].as_array_mut().unwrap().pop(); }),
        ("a tree missing", |v| { v["sampled_values"].as_array_mut().unwrap().pop(); }),
    ];
    for (what, edit) in edits {
        let forged = with_json(&proof, edit);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| proof::verify(&forged, &public)));
        match result {
            Ok(r) => assert!(r.is_err(), "the verifier accepted {what}"),
            Err(_) => panic!("the verifier panicked on {what}"),
        }
    }
}

/// G4: LogUp proves equality of counts modulo p only. Until 2026-12-18 a statement with p or more range lookups was refused (one
/// range table for all of them); since then the lookups are spread over copies of the table, none of which is used p times, and
/// such a statement is one.
#[test]
fn g4_statements_with_too_many_range_lookups_are_refused() {
    use tt_zkml::air::{check_lookup_budget, layout, range_lookups, Kind};
    let spec = |relu| LayerSpec { m: 2048, k: 1024, n: 1024, act: Activation::from(relu), ko: -18, kw: 7, kx: 5, bits: 7, bias: false, skip_from: Option::None, input_from: Option::None, zin: 7, geo: Default::default(), wq: false };
    let big: Vec<LayerSpec> = (0..64).map(|l| spec(l % 2 == 0)).collect();
    validate(&big).unwrap(); // every limit of a single layer is respected
    let kinds = layout(&big);
    assert!(range_lookups(&kinds) >= (1u128 << 31) - 1);
    let groups = kinds.iter().find_map(|k| if let Kind::Table { groups } = k { Some(*groups) } else { Option::None }).unwrap();
    assert!(groups >= 2, "more than 2^31 range lookups have one copy of the table");
    check_lookup_budget(&kinds).unwrap();
    // every copy is used less than p times (2^30 and the rows of one component at most)
    let starts = tt_zkml::air::kind::range_starts(&kinds);
    let mut per_copy = vec![0u64; groups as usize];
    for (k, start) in kinds.iter().zip(&starts) {
        if matches!(k, Kind::Table { .. } | Kind::Pow2Table | Kind::ActTable { .. }) {
            continue;
        }
        let slots = tt_zkml::air::range_lookups(std::slice::from_ref(k)) >> k.log_size();
        for s in 0..slots as u64 {
            per_copy[((start + (s << k.log_size())) >> 30) as usize] += 1u64 << k.log_size();
        }
    }
    assert!(per_copy.iter().all(|&n| n > 0 && n < (1 << 30) + (1 << 28)), "{per_copy:?}");
    assert_eq!(per_copy.iter().map(|&n| n as u128).sum::<u128>(), range_lookups(&kinds));
    // a statement with a table of fewer copies than its lookups use is refused
    let mut fewer = kinds.clone();
    fewer.iter_mut().for_each(|k| if let Kind::Table { groups } = k { *groups -= 1 });
    assert!(check_lookup_budget(&fewer).is_err());
    let small = vec![LayerSpec { m: 32, k: 64, n: 32, act: Activation::Relu, ko: -12, kw: 7, kx: 5, bits: 7, bias: false, skip_from: Option::None, input_from: Option::None, zin: 7, geo: Default::default(), wq: false }];
    assert!(check_lookup_budget(&layout(&small)).is_ok());
}

/// G5: absurd exponents in the proof are refused without an arithmetic overflow (a panic in a debug build).
#[test]
fn g5_absurd_exponents_are_refused_without_panicking() {
    let honest = NetworkWitness::simulate(2, &[2, 2], &[false], &[1.0, 0.5, -0.25, 2.0], &[vec![0.5, -1.0, 0.25, 1.0]], Dtype::F32).unwrap();
    let public = honest.public_inputs();
    let proof = prove_witness(&honest).unwrap();
    for ko in [i32::MIN, i32::MIN + 1, -21, 7, 40, 126, i32::MAX] {
        let mut forged = proof.clone();
        forged.specs[0].ko = ko;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| proof::verify(&forged, &public)));
        assert!(matches!(result, Ok(Err(_))), "ko = {ko}");
    }
    for k in [i32::MIN, -101, 128, i32::MAX] {
        let mut forged = proof.clone();
        forged.specs[0].kw = k;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| proof::verify(&forged, &public)));
        assert!(matches!(result, Ok(Err(_))), "kw = {k}");
    }
}

/// G6: a NaN in the public floats rounded to zero in bf16 and passed the finiteness check (which looked only at the rounded values).
#[test]
fn g6_non_finite_public_floats_are_refused_before_rounding() {
    // x[1] = -0.0: a NaN that bf16 rounds to -0.0 is the "same" float for the circuit, so only the finiteness check of the raw value rejects it
    let mut x = vec![1.0f32, -0.0, -0.25, 2.0];
    let honest = NetworkWitness::simulate(2, &[2, 2], &[false], &x, &[vec![0.5, -1.0, 0.25, 1.0]], Dtype::Bf16).unwrap();
    let mut public = honest.public_inputs();
    public.model.dtype = Dtype::Bf16;
    let proof = prove_witness(&honest).unwrap();
    proof::verify(&proof, &public).unwrap();
    x[1] = f32::from_bits(0x7fff_ffff); // a NaN that bf16 rounding turns into -0.0
    assert_eq!(round_bf16(x[1]).to_bits(), 0x8000_0000);
    public.input = x;
    assert!(proof::verify(&proof, &public).is_err());
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Third audit round.

type Stark = stwo::core::proof::StarkProof<stwo::core::vcs_lifted::blake2_merkle::Blake2sMerkleHasher>;

/// Edits the stwo proof inside `proof` as a JSON value (field names and nesting as in stwo's structs) and encodes it again: the result is a
/// well-encoded proof with other contents.
fn with_json(proof: &Proof, edit: impl Fn(&mut serde_json::Value)) -> Proof {
    let stark: Stark = bincode::deserialize(&proof.bytes).unwrap();
    let mut json = serde_json::to_value(&stark).unwrap();
    edit(&mut json);
    let stark: Stark = serde_json::from_value(json).expect("the edit keeps the types of the proof");
    let mut forged = proof.clone();
    forged.bytes = bincode::serialize(&stark).unwrap();
    forged
}

/// H1 (round 3): stwo deserializes a field element as a raw `u32` and computes with it as if it were below the modulus. A proof that encodes a value `v`
/// as `v + p` is "the same" value for the hashes of the transcript's inputs it is not part of, but not for the arithmetic: every field element of a proof
/// must be canonical, and the verifier says so (rather than failing later for another reason, or not at all).
#[test]
fn h1_non_canonical_field_elements_are_refused() {
    const P: u64 = (1 << 31) - 1;
    let honest = NetworkWitness::simulate(2, &[4, 3], &[true], &floats(8, 1, -2.0, 2.0), &[floats(12, 2, -1.0, 1.0)], Dtype::F32).unwrap();
    let public = honest.public_inputs();
    let proof = prove_witness(&honest).unwrap();
    proof::verify(&proof, &public).unwrap();
    let bump = |v: &mut serde_json::Value| *v = serde_json::json!(v.as_u64().unwrap() + P);
    let edits: Vec<(&str, Box<dyn Fn(&mut serde_json::Value)>)> = vec![
        ("a sampled base-trace value", Box::new(move |j| bump(&mut j["sampled_values"][1][0][0][0][0]))),
        ("a sampled interaction value", Box::new(move |j| bump(&mut j["sampled_values"][2][0][0][1][1]))),
        ("a sampled model value", Box::new(move |j| bump(&mut j["sampled_values"][0][0][0][0][0]))),
        ("a sampled constant", Box::new(move |j| bump(&mut j["sampled_values"][3][0][0][0][0]))),
        ("a sampled composition value", Box::new(move |j| bump(&mut j["sampled_values"][4][0][0][0][0]))),
        ("a queried value", Box::new(move |j| bump(&mut j["queried_values"][1][0][0]))),
        ("a FRI witness value", Box::new(move |j| bump(&mut j["fri_proof"]["first_layer"]["fri_witness"][0][0][0]))),
        ("an inner FRI witness value", Box::new(move |j| bump(&mut j["fri_proof"]["inner_layers"][0]["fri_witness"][0][1][0]))),
        ("the last layer's coefficient", Box::new(move |j| bump(&mut j["fri_proof"]["last_layer_poly"]["coeffs"][0][0][0]))),
        ("a value of 2^32 - 1", Box::new(|j| j["sampled_values"][1][0][0][0][0] = serde_json::json!(u32::MAX))),
    ];
    for (what, edit) in edits {
        let forged = with_json(&proof, edit);
        match proof::verify(&forged, &public) {
            Err(e) => assert!(e.to_string().contains("not reduced"), "{what}: rejected, but not as a non-canonical element: {e}"),
            Ok(()) => panic!("the verifier accepted {what} that is not canonical"),
        }
    }
    // the claimed sums are field elements of the proof as well
    let mut forged = proof.clone();
    let a = forged.claimed_sums[0].to_m31_array();
    forged.claimed_sums[0] = stwo::core::fields::qm31::SecureField::from_m31_array([BaseField::from_u32_unchecked(a[0].0 + P as u32), a[1], a[2], a[3]]);
    assert!(proof::verify(&forged, &public).unwrap_err().to_string().contains("not reduced"));
}

/// H2 (round 3): the `log_size` of the last FRI layer's polynomial is not covered by the transcript and stwo uses it as a loop bound and a shift amount:
/// a huge value made the verifier allocate and loop without end on an otherwise valid proof.
#[test]
fn h2_the_last_fri_layer_has_the_size_of_the_parameters() {
    let honest = NetworkWitness::simulate(2, &[4, 3], &[false], &floats(8, 3, -2.0, 2.0), &[floats(12, 4, -1.0, 1.0)], Dtype::F32).unwrap();
    let public = honest.public_inputs();
    let proof = prove_witness(&honest).unwrap();
    for log_size in [1u64, 64, 128, 1 << 20, (1 << 32) - 1] {
        let forged = with_json(&proof, |j| j["fri_proof"]["last_layer_poly"]["log_size"] = serde_json::json!(log_size));
        let started = std::time::Instant::now();
        let e = proof::verify(&forged, &public).expect_err("a wrong log_size must be refused");
        assert!(e.to_string().contains("last FRI layer"), "log_size {log_size}: {e}");
        assert!(started.elapsed().as_secs() < 5, "log_size {log_size}: the verifier worked for {:?}", started.elapsed());
    }
    let forged = with_json(&proof, |j| {
        let c = j["fri_proof"]["last_layer_poly"]["coeffs"][0].clone();
        j["fri_proof"]["last_layer_poly"]["coeffs"].as_array_mut().unwrap().push(c);
    });
    assert!(proof::verify(&forged, &public).is_err());
}

fn small_proof() -> (Proof, PublicInputs) {
    let honest = NetworkWitness::simulate(2, &[4, 3], &[true], &floats(8, 5, -2.0, 2.0), &[floats(12, 6, -1.0, 1.0)], Dtype::F32).unwrap();
    let public = honest.public_inputs();
    let proof = prove_witness(&honest).unwrap();
    proof::verify(&proof, &public).unwrap();
    (proof, public)
}

fn rejected_with(proof: &Proof, public: &PublicInputs, expected: &str, what: &str) {
    match proof::verify(proof, public) {
        Ok(()) => panic!("the verifier accepted {what}"),
        Err(e) => assert!(e.to_string().contains(expected), "{what}: expected an error about '{expected}', got: {e}"),
    }
}

/// H3 (round 3): the number of values of a queried column must be the number of distinct query positions; stwo asserts it. The verifier now derives that
/// number from the transcript and refuses the proof itself (before, only the `catch_unwind` backstop turned stwo's panic into a rejection).
#[test]
fn h3_queried_columns_have_one_value_per_query_position() {
    let (proof, public) = small_proof();
    for tree in 0..5 {
        for longer in [false, true] {
            let forged = with_json(&proof, |j| {
                for column in j["queried_values"][tree].as_array_mut().unwrap() {
                    let column = column.as_array_mut().unwrap();
                    if longer {
                        column.push(serde_json::json!(1));
                    } else {
                        column.pop();
                    }
                }
            });
            rejected_with(&forged, &public, "one queried value per query position", &format!("tree {tree} with every column one value {}", if longer { "longer" } else { "shorter" }));
        }
    }
    let forged = with_json(&proof, |j| j["queried_values"][1] = serde_json::json!(vec![Vec::<u32>::new(); j["queried_values"][1].as_array().unwrap().len()]));
    rejected_with(&forged, &public, "one queried value per query position", "empty queried columns");
}

/// H4 (round 3): the verifier's memory must not depend on the proof file, and a proof has exactly one encoding: no trailing data, no other spelling,
/// no parameters other than the verifier's.
#[test]
fn h4_proofs_are_bounded_and_canonical() {
    let (proof, public) = small_proof();
    // trailing bytes that the decoder would ignore
    let mut forged = proof.clone();
    forged.bytes.extend([0u8; 3]);
    rejected_with(&forged, &public, "canonical encoding", "trailing bytes");
    // megabytes of them: refused by its size, before anything is parsed
    let mut forged = proof.clone();
    forged.bytes.extend(vec![0u8; 4 << 20]);
    rejected_with(&forged, &public, "more than a proof of this statement can have", "a proof padded with megabytes");
    // a truncated proof, and an empty one
    let mut forged = proof.clone();
    forged.bytes.truncate(forged.bytes.len() - 1);
    assert!(proof::verify(&forged, &public).is_err());
    let mut forged = proof.clone();
    forged.bytes.clear();
    assert!(proof::verify(&forged, &public).is_err());
    // parameters written into the proof that are not the verifier's
    for (field, value) in [("n_queries", 1), ("pow_bits", 0), ("log_blowup_factor", 1)] {
        let forged = with_json(&proof, |j| j["config"]["fri_params"][field] = serde_json::json!(value));
        rejected_with(&forged, &public, "other commitment parameters", &format!("a proof stating {field} = {value}"));
    }
    let forged = with_json(&proof, |j| j["config"]["trace_lifting_log_size"] = serde_json::json!(40));
    rejected_with(&forged, &public, "other commitment parameters", "a proof stating another lifting size");
    // the whole proof file (statement and proof) has one encoding too
    let mut file = proof.to_bytes();
    assert_eq!(Proof::from_bytes(&file).unwrap().bytes, proof.bytes);
    file.push(0);
    assert!(Proof::from_bytes(&file).is_err());
}

/// Round 3, low: helpers on an unverified proof do not panic, and the float range of the scalers covers every finite f32.
#[test]
fn round3_low_items() {
    let (proof, _) = small_proof();
    let mut empty = proof.clone();
    empty.specs.clear();
    let _ = (empty.quantized_output(), empty.output_step()); // no panic
    let mut absurd = proof.clone();
    absurd.specs[0].ko = i32::MAX;
    absurd.specs[0].kw = i32::MIN;
    let _ = (absurd.quantized_output(), absurd.output_step()); // no panic

    // tensors with huge floats (the largest finite f32 needs the exponent -122) next to zeros, subnormals and ordinary values
    let x = vec![f32::MAX, 0.0, f32::from_bits(1), 1.0, -1e35, 3.0, 0.5, -f32::MAX];
    let w = vec![1e35, -1.0, 0.0, f32::MAX, 2.5, -1e30, 7.0, f32::from_bits(3), 1.0, -0.0, 1e20, 4.0];
    let honest = NetworkWitness::simulate(2, &[4, 3], &[false], &x, &[w], Dtype::F32).unwrap();
    honest.check().unwrap();
    assert_eq!((honest.specs[0].kx, honest.specs[0].kw), (-122, -122));
    let proof = prove_witness(&honest).unwrap();
    proof::verify(&proof, &honest.public_inputs()).unwrap();
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// The committed model (the verifier holds a commitment, not the weights).

/// The quantization rows of the weights must use the committed floats: a prover that keeps the model tree honest (so that the proof carries the right
/// commitment) but quantizes another float in the trace is refused. Only the equality of the row with the model's columns stands in its way.
#[test]
fn m1_the_trace_must_use_the_committed_weights() {
    let x = floats(2 * 4, 41, -2.0, 2.0);
    let w0 = floats(4 * 3, 42, -1.0, 1.0);
    let honest = NetworkWitness::simulate(2, &[4, 3], &[false], &x, &[w0.clone()], Dtype::F32).unwrap();
    let public = honest.public_inputs();
    // another weight at index 1: a complete, consistent execution of that other model
    let mut other_w = w0.clone();
    other_w[1] = -other_w[1] * 0.5 + 0.1;
    let other = NetworkWitness::simulate(2, &[4, 3], &[false], &x, &[other_w.clone()], Dtype::F32).unwrap();
    if other.specs[0].kw != honest.specs[0].kw {
        return; // the scaler changed: another statement altogether, rejected for that reason already
    }
    assert_ne!(other.output(), honest.output());
    // the forged witness: everything of the other model, but the float tensor that goes into the model tree is the committed one
    let mut forged = other.clone();
    forged.w_float = honest.w_float.clone();
    let kexp = forged.specs[0].kw;
    let (float, q) = (other_w[1], other.q_w[0][1]);
    set_hook(move |kind, cols| {
        if let Kind::Tensor { layer: 0, which: Which::W, .. } = kind {
            let c = QCols::new(kexp);
            for (i, v) in quant_row(kexp, &c, 1, float_parts(float), q, false).unwrap().into_iter().enumerate() {
                cols[i].set(1, v);
            }
        }
    });
    assert_rejected(prove_unchecked(&forged), &public, "a trace that quantizes other weights than the committed ones");
    // and proving the other model honestly gives a proof of ANOTHER commitment
    let proof = prove_witness(&other).unwrap();
    assert!(proof::verify(&proof, &public).unwrap_err().to_string().contains("committed model"));
    proof::verify(&proof, &other.public_inputs()).unwrap();
}

/// The model tree is smaller than the other trees, so several query positions fall on the same leaf and its row is sent once per query. stwo asserts that
/// the copies agree; the verifier must find a disagreement itself. No tampering of a single queried value may reach the panic backstop.
#[test]
fn m3_tampered_queried_values_are_rejected_by_the_verifier_itself() {
    // a small model with a large batch: the model tree is much smaller than the trace, so duplicates are certain
    let honest = NetworkWitness::simulate(64, &[4, 2], &[false], &floats(64 * 4, 61, -2.0, 2.0), &[floats(8, 62, -1.0, 1.0)], Dtype::F32).unwrap();
    let public = honest.public_inputs();
    let proof = prove_witness(&honest).unwrap();
    proof::verify(&proof, &public).unwrap();
    let mut saw_duplicate_rejection = false;
    for tree in 0..5usize {
        let queries = {
            let stark: Stark = bincode::deserialize(&proof.bytes).unwrap();
            stark.queried_values[tree][0].len()
        };
        for q in 0..queries {
            let forged = with_json(&proof, |j| {
                let v = &mut j["queried_values"][tree][0][q];
                *v = serde_json::json!((v.as_u64().unwrap() + 1) % 2147483647);
            });
            let e = proof::verify(&forged, &public).expect_err("a tampered queried value must be rejected").to_string();
            assert!(!e.contains("rejected its structure"), "tree {tree}, query {q}: a panic inside stwo was reached");
            saw_duplicate_rejection |= e.contains("two different rows");
        }
    }
    assert!(saw_duplicate_rejection, "the test did not exercise a repeated query position");
}

// ---- the table activations (written with the feature; reviewed by its author only, not by an independent audit) ----

/// A one-layer network whose output is a table activation, with its proof inputs.
fn activation_network(act: Activation) -> (NetworkWitness, PublicInputs) {
    let honest = NetworkWitness::simulate_with(3, &[6, 5], &[act], &floats(3 * 6, 71, -2.0, 2.0), &[floats(6 * 5, 72, -1.0, 1.0)], Dtype::F32).unwrap();
    honest.check().unwrap();
    let public = honest.public_inputs();
    proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
    (honest, public)
}

/// N1: every row of a requantization with a table activation is looked up in the table, padding rows included (15 real rows in 16 here). A padding row
/// yields nothing to the next layer, but a free cell is how the earlier audits were bitten: it must hold a table row (`r = 0`, `T[0]`) or the proof fails.
#[test]
fn n1_padding_rows_of_an_activation_are_table_rows() {
    for act in [Activation::Sigmoid, Activation::Tanh, Activation::LeakyRelu(0.25)] {
        let (honest, public) = activation_network(act);
        for (r, value) in [(0i32, 77i32), (5, 0), (5, 5)] {
            set_hook(move |kind, cols| {
                if let Kind::Requant { spec, .. } = kind {
                    let c = RqCols::new(spec);
                    cols[c.out].set(15, BaseField::from(r));
                    cols[c.act.unwrap()].set(15, BaseField::from(value));
                }
            });
            // (the tuple (0, 77) is in no table; (5, T[5]) would be, but r = 5 on a padding row breaks the rounding constraints of acc = 0)
            assert_rejected(prove_unchecked(&honest), &public, "a padding row that is not a table row");
        }
    }
}

/// N2: the output of the network is the activation column, not the requantized value: a prover that publishes the requantized values (the activation
/// skipped), or the entries of the table of another exponent, or of another activation, has no table rows for its tuples.
#[test]
fn n2_the_public_output_is_the_table_entry_of_the_layers_exponent() {
    for act in [Activation::Sigmoid, Activation::Tanh, Activation::Swish, Activation::Gelu, Activation::LeakyRelu(0.25)] {
        let (honest, public) = activation_network(act);
        let e = exponents(&honest.specs)[0].0;
        let mut variants: Vec<(Vec<i32>, &str)> = vec![(honest.pre[0].clone(), "the activation skipped")];
        for d in [-2i64, -1, 1, 2] {
            variants.push((honest.pre[0].iter().map(|&r| act.apply(e + d, r).unwrap()).collect(), "the table of another exponent"));
        }
        let other = if act == Activation::Tanh { Activation::Swish } else { Activation::Tanh };
        variants.push((honest.pre[0].iter().map(|&r| other.apply(e, r).unwrap()).collect(), "the table of another activation"));
        let mut one = honest.out[0].clone();
        one[7] = act.apply(e, (honest.pre[0][7] + 1).clamp(-127, 127)).unwrap() + if act.apply(e, (honest.pre[0][7] + 1).clamp(-127, 127)) == Some(one[7]) { 1 } else { 0 };
        variants.push((one, "one output that is the entry of a neighbouring r, or off by one"));
        let mut tried = 0;
        for (out, what) in variants {
            if out == honest.out[0] {
                continue; // (the leaky ReLU does not depend on the exponent)
            }
            let mut forged = honest.clone();
            forged.out[0] = out;
            assert_rejected(prove_unchecked(&forged), &public, what);
            tried += 1;
        }
        assert!(tried >= 3, "{act:?}: {tried} variants differ from the honest output");
    }
}

/// N3: a prover that controls the columns cannot repair a wrong output by booking multiplicities: it adds, to the table component, a multiplicity for
/// the row of its `r` (which holds the right output, not its own) and changes others; the tuple it needs is in no row.
#[test]
fn n3_table_multiplicities_cannot_cover_a_wrong_output() {
    let (honest, public) = activation_network(Activation::Tanh);
    let mut forged = honest.clone();
    forged.out[0][3] = if forged.out[0][3] == 9 { 10 } else { 9 };
    let e = Activation::Tanh.table_index(exponents(&honest.specs)[0].0);
    let r = honest.pre[0][3];
    for delta in [1i32, -1, 2] {
        set_hook(move |kind, cols| {
            if let Kind::ActTable { .. } = kind {
                let row = e * 255 + (r + 127) as usize;
                let v = cols[0].at(row) + BaseField::from(delta);
                cols[0].set(row, v);
                let v = cols[0].at(0) - BaseField::from(delta);
                cols[0].set(0, v);
            }
        });
        assert_rejected(prove_unchecked(&forged), &public, "a wrong activation output with adjusted multiplicities");
    }
    // the honest witness with a tampered multiplicity is rejected too
    set_hook(move |kind, cols| {
        if let Kind::ActTable { .. } = kind {
            let v = cols[0].at(1) + BaseField::from(1u32);
            cols[0].set(1, v);
        }
    });
    assert_rejected(prove_unchecked(&honest), &public, "a tampered multiplicity of an activation table");
}

/// N4: the exponent of the table is not the prover's choice: it follows from the exponents of the statement (`kx + kw + ko`), which the other
/// constraints pin. A statement with a requantization exponent one off (and outputs activated consistently with it) is rejected.
#[test]
fn n4_the_exponent_of_the_table_follows_the_statement() {
    for act in [Activation::Sigmoid, Activation::Gelu] {
        let (honest, public) = activation_network(act);
        for d in [-1i32, 1] {
            let mut forged = honest.clone();
            forged.specs[0].ko += d;
            let spec = forged.specs[0];
            let e = exponents(&forged.specs)[0].0;
            forged.pre[0] = forged.acc[0].iter().map(|&a| activate(a, &spec)).collect();
            forged.out[0] = forged.pre[0].iter().map(|&r| act.apply(e, r.clamp(-127, 127)).unwrap()).collect();
            assert_rejected(prove_unchecked(&forged), &public, "a table activation at an exponent that is not the largest");
        }
    }
    // the tables live in the tree of constants: the layout of a statement has one table component per activation, whatever the exponents
    let (honest, _) = activation_network(Activation::Sigmoid);
    let mut moved = honest.specs.clone();
    moved[0].kw -= 3;
    let tables = |specs: &[LayerSpec]| tt_zkml::air::layout(specs).iter().filter_map(|k| if let Kind::ActTable { .. } = k { Some(k.pre_cols().iter().map(|c| c.values.clone()).collect::<Vec<_>>()) } else { None }).collect::<Vec<_>>();
    assert_eq!(tables(&honest.specs), tables(&moved));
    assert_eq!(tables(&honest.specs).len(), 1);
}
