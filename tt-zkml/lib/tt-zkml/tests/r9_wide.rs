//! Review round 9, scope: the 10-bit ("wide") activations. Experiments of an independent reviewer; no device is needed.
//!
//! Tests named `finding_*` assert the CURRENT (wrong) behaviour and are commented "FINDING"; the others are negative tests / controls.

use std::panic::{AssertUnwindSafe, catch_unwind};

use stwo::core::fields::m31::BaseField;
use stwo::prover::backend::Column;
use stwo::prover::backend::simd::column::BaseColumn;

use tt_zkml::air::Kind;
use tt_zkml::air::act::wide_tables;
use tt_zkml::air::kind::RqCols;
use tt_zkml::air::spec::*;
use tt_zkml::air::trace::{HOOK, requant_row_unbounded};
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

fn set_hook(f: impl Fn(&Kind, &mut Cols) + 'static) {
    HOOK.with(|h| *h.borrow_mut() = Some(Box::new(f)));
}

fn clear_hook() {
    HOOK.with(|h| *h.borrow_mut() = None);
}

/// A saturated one-row layer: every input is 1023, every weight 127, so `acc = 1023 * 127 * K`.
fn saturated(k: usize, bits: u32) -> NetworkWitness {
    let x = vec![1023.0f32; k];
    let w = vec![vec![127.0f32; k]];
    NetworkWitness::simulate_bits(1, &[k, 1], &[Activation::None], &x, &w, Dtype::F32, bits).unwrap()
}

/// Limbs base 128 with digits up to 254 (what the range table allows), greedy from the top: every value up to `2^29 - 2` has them.
fn loose_limbs(mut v: u64, n: usize) -> Vec<u32> {
    let mut out = vec![0u32; n];
    for t in (0..n).rev() {
        let d = (v / 128u64.pow(t as u32)).min(254);
        out[t] = d as u32;
        v -= d * 128u64.pow(t as u32);
    }
    assert_eq!(v, 0);
    out
}

/// FINDING R9W-1 (completeness, prover side; trace.rs `limbs` :53 used by `requant_row_inner` :146-147).
///
/// With 10-bit activations the largest right shift is 18 and the bound check of the requantization, `u = 1023 * 2^18 -+ acc >= 0`, needs
/// values up to `2 * 1023 * 2^18 = 2^29 - 2^19`. spec.rs (MAX_SHIFT_WIDE) sizes that against the CAPACITY of four limbs with digits up to
/// 254 (`2^29 - 2`), but the honest trace generator writes canonical digits (`v % 128`), which stop at `2^28 - 1`. So every row of a layer
/// with `ko = -18` whose `|acc| >= 2^18` on the "far" side has no limbs, and `prove_witness` fails for an honest, valid witness inside the
/// documented range (`K <= 2048`, shift `<= 18`). The 7-bit bound `127 * 2^20 + 127^2 * 8192 < 2^28` never hits this.
///
/// The circuit itself accepts the statement: with the limbs of `u` written with digits up to 254 (through the hook) the proof verifies.
#[test]
fn r9w1_a_wide_layer_at_the_largest_shift_is_proven() {
    let w = saturated(2048, BITS_WIDE);
    w.check().unwrap();
    assert_eq!((w.specs[0].ko, w.acc[0][0], w.q_x0[0], w.q_w[0][0]), (-18, 1023 * 127 * 2048, 1023, 127));
    assert!(spec_ok(&w.specs));
    // FIXED (it failed with "a value does not fit its limbs" before): the honest prover writes limbs with digits up to 254
    proof::verify(&prove_witness(&w).expect("R9W-1: the honest shift-18 layer is proven"), &w.public_inputs()).unwrap();

    // the statement is true and the circuit accepts it: the same row, the limbs of u1/u2 with digits up to 254
    let public = w.public_inputs();
    let (acc, out) = (w.acc[0][0], w.out[0][0]);
    set_hook(move |kind, cols| {
        let Kind::Requant { spec, .. } = kind else { return };
        let c = RqCols::new(spec);
        let row = requant_row_unbounded(spec, &c, 0, acc, out, 1).expect("everything but the bound has canonical limbs");
        for (i, v) in row.into_iter().enumerate() {
            cols[i].set(0, v);
        }
        let r = c.right.as_ref().unwrap();
        let bound = 1023i64 << 18;
        for (idx, v) in [(&r.u1_limbs, bound - acc as i64), (&r.u2_limbs, bound + acc as i64)] {
            for (&i, d) in idx.iter().zip(loose_limbs(v as u64, 4)) {
                cols[i].set(0, BaseField::from(d));
            }
        }
    });
    let proof = prove_unchecked(&w);
    clear_hook();
    proof::verify(&proof.unwrap(), &public).expect("the circuit accepts the honest shift-18 row");

    // controls: one shift less (K = 1024: acc < 1023 * 2^17) is proven by the honest prover, and so is the 7-bit network at its largest shift
    let ok = saturated(1024, BITS_WIDE);
    assert_eq!(ok.specs[0].ko, -17);
    proof::verify(&prove_witness(&ok).unwrap(), &ok.public_inputs()).unwrap();
}

fn spec_ok(specs: &[LayerSpec]) -> bool {
    validate(specs).is_ok() && validate_exponents(specs).is_ok()
}

/// The 7-bit control of R9W-1: the largest accumulator a 7-bit layer can have (K = 8192, shift 20) is proven by the honest prover.
#[test]
fn control_narrow_largest_shift_is_proven() {
    let x = vec![127.0f32; 8192];
    let w = vec![vec![127.0f32; 8192]];
    let n = NetworkWitness::simulate_bits(1, &[8192, 1], &[Activation::None], &x, &w, Dtype::F32, BITS_NARROW).unwrap();
    assert_eq!((n.specs[0].ko, n.acc[0][0]), (-20, 127 * 127 * 8192));
    proof::verify(&prove_witness(&n).unwrap(), &n.public_inputs()).unwrap();
}

/// R9W-1 (fixed in round 9), the reachable form: a wide layer with a skip connection. The added activations enter as `a * 2^d`; with `d = 17` and a
/// full-scale activation the accumulator passes `1023 * 2^17`, the shift is 18 and the honest prover fails as above (K = 4 here: no large
/// layer is needed). The same network with 7-bit activations is proven.
///
/// And (info, R9W-2) `d >= 19` with a full-scale activation needs a shift above MAX_SHIFT_WIDE = 18 although MAX_SKIP_SHIFT = 20 calls it
/// supported: such an honest execution is refused by `validate` (prover and verifier), which is "refused, not unsound".
#[test]
fn r9w1_a_wide_skip_connection_at_the_largest_shift_is_proven() {
    let net = |d: i32, bits: u32| {
        let x = vec![1023.0f32; 4];
        let w = vec![vec![127.0f32 * 2f32.powi(-d); 16]];
        NetworkWitness::simulate_full(1, &[4, 4], &[Activation::None], &x, &w, Dtype::F32, bits, &[], &[Some(-1)])
    };
    let w = net(17, BITS_WIDE).unwrap();
    w.check().unwrap();
    assert_eq!((skip_shift(&w.specs, 0), w.specs[0].ko), (Some(17), -18));
    assert_eq!(w.acc[0][0] as i64, (1023i64 << 17) + 4 * 1023 * 127);
    // FIXED (it had no proof before)
    proof::verify(&prove_witness(&w).expect("R9W-1: proven"), &w.public_inputs()).unwrap();
    // control: 7 bits
    let n = net(17, BITS_NARROW).unwrap();
    n.check().unwrap();
    proof::verify(&prove_witness(&n).unwrap(), &n.public_inputs()).unwrap();
    // control: one bit less of the skip shift, wide
    let ok = net(16, BITS_WIDE).unwrap();
    assert_eq!(ok.specs[0].ko, -17);
    proof::verify(&prove_witness(&ok).unwrap(), &ok.public_inputs()).unwrap();
    // R9W-2, FIXED (2026-12-15): d = 18 and 19 with a source at full scale need the shifts 19 and 20, which the wide requantization
    // has now (the sign-and-magnitude form of its bound check)
    for (d, shift) in [(18, 19), (19, 20)] {
        let far = net(d, BITS_WIDE).unwrap();
        assert_eq!((skip_shift(&far.specs, 0), far.specs[0].ko), (Some(d as i64), -shift));
        far.check().unwrap();
        let proof = prove_witness(&far).unwrap();
        proof::verify(&proof, &far.public_inputs()).unwrap();
        let mut forged = proof.clone();
        forged.bump_output(0, -1);
        assert!(proof::verify(&forged, &far.public_inputs()).is_err());
    }
    // d = 20 is not a statement with 10 bits (2026-12-18; until then it was refused only when the accumulator needed the shift
    // 21, which left room for a wrapped accumulator: tests/r18_inputs.rs)
    let e = net(20, BITS_WIDE).err().expect("the shift 20 of a 10-bit skip connection runs").to_string();
    assert!(e.contains("at most 19"), "{e}");
}

/// Sanity of the generated tables that the soundness argument relies on: every entry of a wide table activation is a 10-bit activation
/// (the next matmul assumes `|x| <= 1023` and nothing else range checks the activation column), every entry of the table of exp is at
/// most 4096 with 4096 at distance 0 (the sum of a softmax row is then in `[4096, 2^22]`), and `|f(r)| <= |r|` where the exponent is kept.
#[test]
fn wide_tables_keep_the_ranges_the_constraints_assume() {
    assert_eq!((wide_tables::Q, wide_tables::ENTRIES, wide_tables::SOFTMAX_BITS), (1023, 2047, 12));
    for t in wide_tables::TABLES.iter().flatten() {
        assert!(t.iter().all(|v| (-1023..=1023).contains(&(*v as i32))));
    }
    for t in wide_tables::SOFTMAX_TABLES.iter() {
        assert!(t[0] == 4096 && t.iter().all(|&v| v <= 4096));
    }
    for act in [Activation::Sigmoid, Activation::Tanh, Activation::Swish, Activation::Gelu, Activation::LeakyRelu(1.0), Activation::LeakyRelu(0.3), Activation::LeakyRelu(0.0)] {
        for index in 0..act.n_tables_bits(BITS_WIDE) {
            let rows = act.table_rows_bits(index, BITS_WIDE).unwrap();
            assert_eq!(rows.len(), 2047);
            for (i, (r, v)) in rows.iter().enumerate() {
                assert_eq!(*r, i as i32 - 1023);
                assert!((-1023..=1023).contains(v), "{act:?} {index} {r} {v}");
                if !matches!(act, Activation::Sigmoid | Activation::Tanh) {
                    assert!(v.abs() <= r.abs(), "{act:?} {index} {r} {v}");
                }
            }
        }
        assert!(act.table_rows_bits(act.n_tables_bits(BITS_WIDE), BITS_WIDE).is_none());
    }
    // the softmax of the widest row: the sum and an honest t = q * S_top fit their limbs
    assert!(MAX_SOFTMAX_FEATURES * 4096 <= 32766 + (32766 << 14));
}

/// A statement or a commitment with a width other than 7 or 10 is refused, without a panic (`qmax()` shifts by `bits`).
#[test]
fn other_widths_are_refused_without_a_panic() {
    let x = floats(2 * 4, 3, -1.0, 1.0);
    let wts = vec![floats(4 * 4, 4, -1.0, 1.0)];
    let wide = NetworkWitness::simulate_bits(2, &[4, 4], &[Activation::Gelu], &x, &wts, Dtype::F32, BITS_WIDE).unwrap();
    let narrow = NetworkWitness::simulate_bits(2, &[4, 4], &[Activation::Gelu], &x, &wts, Dtype::F32, BITS_NARROW).unwrap();
    let (pw, pn) = (prove_witness(&wide).unwrap(), prove_witness(&narrow).unwrap());
    let (kw, kn) = (wide.public_inputs(), narrow.public_inputs());
    proof::verify(&pw, &kw).unwrap();
    proof::verify(&pn, &kn).unwrap();
    let refused = |p: &Proof, k: &PublicInputs, what: &str| {
        let r = catch_unwind(AssertUnwindSafe(|| proof::verify(p, k)));
        assert!(matches!(r, Ok(Err(_))), "{what}: {:?}", r.map(|v| v.is_ok()));
    };
    for bits in [0u32, 1, 6, 8, 9, 11, 16, 31, 32, 33, 40, 63, 64, 1 << 31, u32::MAX] {
        for (p, k) in [(&pw, &kw), (&pn, &kn)] {
            let mut q = p.clone();
            q.specs[0].bits = bits;
            refused(&q, k, "a proof with another width");
            let mut model = k.clone();
            model.model.activation_bits = bits;
            refused(p, &model, "a commitment with another width");
            refused(&q, &model, "both with another width");
            let r = catch_unwind(AssertUnwindSafe(|| proof::VerifyingKey::new(&model.model, 2)));
            assert!(matches!(r, Ok(Err(_))), "a key for {bits} bits");
        }
    }
    // each proof under the other model, and with the other model's statement
    refused(&pw, &kn, "wide proof, narrow model");
    refused(&pn, &kw, "narrow proof, wide model");
    for (p, other, k) in [(&pw, &pn, &kn), (&pn, &pw, &kw)] {
        let mut q = p.clone();
        q.specs = other.specs.clone();
        refused(&q, k, "the statement of the other width on this proof");
        q.output = other.output.clone();
        refused(&q, k, "the statement and output of the other width on this proof");
    }
}

/// The widest wide softmax end to end (1024 features, the existing tests stop at 512 flat rows / single rows): honest rows of mixed
/// values prove and verify, and a forged output (one off) does not.
#[test]
fn wide_softmax_of_1024_features_end_to_end() {
    let (m, k, n) = (2usize, 4usize, 1024usize);
    let x = floats(m * k, 9, -2.0, 2.0);
    let wts = vec![floats(k * n, 10, -1.0, 1.0)];
    let w = NetworkWitness::simulate_bits(m, &[k, n], &[Activation::Softmax], &x, &wts, Dtype::F32, BITS_WIDE).unwrap();
    w.check().unwrap();
    assert!(w.pre[0].iter().any(|v| v.abs() > 127) && w.out[0].iter().any(|&v| v > 0));
    let public = w.public_inputs();
    proof::verify(&prove_witness(&w).unwrap(), &public).unwrap();
    let mut f = w.clone();
    let i = (0..n).max_by_key(|&i| f.out[0][i]).unwrap();
    f.out[0][i] -= 1;
    assert!(f.check().is_err());
    if let Ok(p) = prove_unchecked(&f) {
        assert!(proof::verify(&p, &public).is_err(), "SOUNDNESS BUG: a forged wide softmax output is accepted");
    }
}

/// A small randomized forgery run on wide networks (tests/forgery_fuzz.rs only builds 7-bit networks): one value of the witness is changed
/// (an output, a requantized value, an input value, an exponent) and nothing else follows, or the layers after it are recomputed honestly;
/// no statement other than the honest one may verify.
#[test]
fn wide_forgery_fuzz_small() {
    use Activation::*;
    let acts_pool = [None, Relu, Sigmoid, Tanh, Swish, Gelu, LeakyRelu(0.25), Softmax];
    let mut s = 0x9E37_79B9u32;
    let mut rnd = |n: u32| {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        (s >> 8) % n
    };
    let (mut tried, mut proven) = (0, 0);
    for round in 0..10u32 {
        let dims = [4 + rnd(5) as usize, 4 + rnd(9) as usize, 2 + rnd(7) as usize];
        let acts = [acts_pool[rnd(8) as usize], acts_pool[rnd(8) as usize]];
        let m = 1 + rnd(4) as usize;
        let x = floats(m * dims[0], 500 + round, -3.0, 3.0);
        let wts: Vec<Vec<f32>> = (0..2).map(|l| floats(dims[l] * dims[l + 1], 900 + 7 * round + l as u32, -1.0, 1.0)).collect();
        let honest = NetworkWitness::simulate_bits(m, &dims, &acts, &x, &wts, Dtype::F32, BITS_WIDE).unwrap();
        honest.check().unwrap();
        let public = honest.public_inputs();
        if round < 3 {
            proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
        }
        for _ in 0..4 {
            let mut w = honest.clone();
            let l = rnd(2) as usize;
            let delta = [1, -1, 2, 1024, -1024, 2047][rnd(6) as usize];
            match rnd(5) {
                0 => {
                    let i = rnd(w.out[l].len() as u32) as usize;
                    w.out[l][i] += delta;
                }
                1 => {
                    let i = rnd(w.pre[l].len() as u32) as usize;
                    w.pre[l][i] += delta;
                    let e = exponents(&w.specs)[l].0;
                    w.out[l] = w.specs[l].act.apply_layer_bits(e, w.specs[l].n, &w.pre[l], BITS_WIDE);
                }
                2 => {
                    let i = rnd(w.q_x0.len() as u32) as usize;
                    w.q_x0[i] += delta;
                }
                3 => w.specs[l].ko += if rnd(2) == 0 { 1 } else { -1 },
                _ => {
                    let d = if rnd(2) == 0 { 1 } else { -1 };
                    w.specs.iter_mut().for_each(|s| s.kx += d);
                    w.q_x0 = w.x0_float.iter().map(|&v| quantize(v, 2f32.powi(w.specs[0].kx), Dtype::F32)).collect();
                }
            }
            // half of the time the layers after the change follow it honestly
            if rnd(2) == 0 {
                for l in 0..2 {
                    let sp = w.specs[l];
                    let acc = matmul(sp.m, sp.k, sp.n, w.x(l), &w.q_w[l]);
                    if acc != w.acc[l] {
                        w.specs[l].ko = choose_ko_for(&acc, BITS_WIDE);
                        let sp = w.specs[l];
                        w.pre[l] = acc.iter().map(|&a| activate(a, &sp)).collect();
                        w.acc[l] = acc;
                        let e = exponents(&w.specs)[l].0;
                        w.out[l] = sp.act.apply_layer_bits(e, sp.n, &w.pre[l], BITS_WIDE);
                    }
                }
            }
            if w.check().is_ok() {
                continue; // (the change gave an honest witness again)
            }
            tried += 1;
            let forged: Result<Proof, ProveError> = match catch_unwind(AssertUnwindSafe(|| prove_unchecked(&w))) {
                Ok(p) => p,
                Err(_) => continue, // (the forging prover itself gave up on values far out of range)
            };
            if let Ok(p) = forged {
                proven += 1;
                assert!(proof::verify(&p, &public).is_err(), "SOUNDNESS BUG (round {round}): a forged wide witness is accepted: {acts:?} {dims:?}");
            }
        }
    }
    // (stwo's prover refuses a trace whose polynomial constraints fail, `ConstraintsNotSatisfied`: only the forgeries that break lookups
    // alone reach the verifier. This run is breadth, not a proof.)
    println!("wide forgery fuzz: {tried} forged witnesses, {proven} with a proof, none accepted");
    assert!(tried > 20 && proven > 0);
}

/// The width of the activations is part of the model's id: the same weights (the same root) with 7 and with 10 bits are two models.
/// (The mutation run of round 9 found no test that notices the width missing from the id.)
#[test]
fn the_width_is_part_of_the_model_id() {
    let (narrow, wide) = (saturated(64, BITS_NARROW).public_inputs().model, saturated(64, BITS_WIDE).public_inputs().model);
    assert_eq!(narrow.root, wide.root, "the same floats: the same root");
    assert_eq!((narrow.activation_bits, wide.activation_bits), (BITS_NARROW, BITS_WIDE));
    assert_ne!(narrow.id(), wide.id());
}
