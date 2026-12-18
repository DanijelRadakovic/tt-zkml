//! Round 9 review, scope: SKIP CONNECTIONS (`acc_l = x @ w + b + a_s * 2^d`).
//!
//! The forgeries here are CONSISTENT ones: the accumulator of the layer, its exponent, its requantization and every later layer are
//! recomputed from the forged added activations, and the column `a` of the matmul is rewritten (through `air::trace::HOOK`) to hold
//! them, so that the constraint `acc = dot + b + a * 2^d` and everything downstream hold. What is left to reject the proof is the
//! lookup of `a` in the tensor of the source layer (and, for the statement tests, the checks of `verify` on the exponents).
//! Every forgery has a control: the same pipeline with the honest activations gives a proof that verifies.
//!
//! No soundness finding was confirmed. The tests marked FINDING document completeness limits (honest executions inside the
//! documented range of the shift that have no proof).

use stwo::core::fields::m31::BaseField;
use stwo::prover::backend::Column;
use stwo::prover::backend::simd::column::BaseColumn;

use tt_zkml::air::Kind;
use tt_zkml::air::spec::*;
use tt_zkml::air::trace::HOOK;
use tt_zkml::device::Dtype;
use tt_zkml::proof::{self, Proof, ProveError, prove_unchecked, prove_witness};
use tt_zkml::witness::*;

type Cols = Vec<BaseColumn>;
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

fn set_hook(f: impl Fn(&Kind, &mut Cols) + 'static) {
    HOOK.with(|h| *h.borrow_mut() = Some(Box::new(f)));
}

fn clear_hook() {
    HOOK.with(|h| *h.borrow_mut() = None);
}

fn fe(v: i64) -> BaseField {
    BaseField::from(v.rem_euclid((1i64 << 31) - 1) as u32)
}

/// The witness an attacker would build who makes layer `target` add `term[r]` to its accumulator `r` instead of `a_s * 2^d`: the
/// accumulators of the layer, then its exponent, its output and every later layer as an honest prover would compute them from there.
/// The layers from `target` on must have no table activation, and the later ones no bias (kept simple: their exponents move).
fn consistent(honest: &NetworkWitness, target: usize, term: &[i64]) -> NetworkWitness {
    let mut w = honest.clone();
    let bits = w.specs[0].bits;
    for l in target..w.specs.len() {
        assert!(!w.specs[l].act.is_table() && w.specs[l].act != Activation::Softmax && (l == target || !w.specs[l].bias));
        let s = w.specs[l];
        let acc: Vec<i32> = if l == target {
            let mut acc = matmul(s.m, s.k, s.n, w.x(l), &w.q_w[l]);
            for (r, a) in acc.iter_mut().enumerate() {
                let b = if s.bias { w.b_q[l][r % s.n] as i64 } else { 0 };
                *a = i32::try_from(*a as i64 + b + term[r]).expect("the forged accumulator is an i32");
            }
            acc
        } else {
            let sources: Vec<Vec<i32>> = std::iter::once(w.q_x0.clone()).chain(w.out.iter().cloned()).collect();
            let refs: Vec<&[i32]> = sources.iter().map(|s| s.as_slice()).collect();
            accumulate(&w.specs, l, refs[l], &w.q_w[l], &w.b_q[l], &refs)
        };
        w.specs[l].ko = choose_ko_for(&acc, bits);
        let spec = w.specs[l];
        w.pre[l] = acc.iter().map(|&a| activate(a, &spec)).collect();
        w.out[l] = w.pre[l].clone();
        w.acc[l] = acc;
    }
    w
}

/// Proves `w` with the column of the added activations of layer `target` rewritten to `a_col` (the real rows), consistently:
/// the dot products of the layer (what its `Dot` rows hold and `SkipAdd` reads) are the accumulators of `w` minus `a_col * 2^d`,
/// so that every row constraint holds and only the lookup of the added activation can refuse the proof.
fn prove_with_a(w: &NetworkWitness, target: usize, a_col: Vec<BaseField>) -> Result<Proof, ProveError> {
    let acc: Vec<BaseField> = w.acc[target].iter().map(|&a| fe(a as i64)).collect();
    set_hook(move |kind, cols| match kind {
        Kind::Dot { layer, spec, skip: Some((_, d)) } if *layer == target => {
            for (r, v) in a_col.iter().enumerate() {
                cols[spec.k + r % spec.n].set(r / spec.n, acc[r] - *v * fe(1i64 << (*d).max(0)));
            }
        }
        Kind::SkipAdd { layer, skip: (_, d), .. } if *layer == target => {
            assert_eq!(cols.len(), 3, "the columns of a shift that is not negative: dot, acc, the added activation");
            for (r, v) in a_col.iter().enumerate() {
                cols[0].set(r, acc[r] - *v * fe(1i64 << (*d).max(0)));
                cols[2].set(r, *v);
            }
        }
        _ => {}
    });
    let proof = prove_unchecked(w);
    clear_hook();
    proof
}

fn is_lookup_error(e: &ProveError) -> bool {
    format!("{e:?}").contains("the lookups do not cancel")
}

/// Layer `target` adds the integer activations `a` (shifted by the layer's true `d`) instead of its source: a consistent forgery.
/// Returns the proof and the forged witness.
fn forge_with(honest: &NetworkWitness, target: usize, a: &[i32]) -> (Result<Proof, ProveError>, NetworkWitness) {
    let d = skip_shift(&honest.specs, target).expect("the target has a skip connection");
    assert!((0..=MAX_SKIP_SHIFT).contains(&d));
    let term: Vec<i64> = a.iter().map(|&v| (v as i64) << d).collect();
    let w = consistent(honest, target, &term);
    let proof = prove_with_a(&w, target, a.iter().map(|&v| fe(v as i64)).collect());
    (proof, w)
}

fn source_of(w: &NetworkWitness, s: i32) -> Vec<i32> {
    if s < 0 { w.q_x0.clone() } else { w.out[s as usize].clone() }
}

fn rotate_cols(v: &[i32], n: usize) -> Vec<i32> {
    v.chunks(n).flat_map(|row| row.iter().cycle().skip(1).take(n).copied().collect::<Vec<_>>()).collect()
}

fn rotate_rows(v: &[i32], n: usize) -> Vec<i32> {
    let mut out = v[n..].to_vec();
    out.extend_from_slice(&v[..n]);
    out
}

/// One network, one target layer: the control and a list of forged activations.
fn attack(what: &str, net: &Net, bits: u32, target: usize, extra: &dyn Fn(&NetworkWitness) -> Vec<(&'static str, Vec<i32>)>) {
    let honest = net.witness(Dtype::F32, bits).unwrap_or_else(|e| panic!("{what} ({bits} bits): {e}"));
    honest.check().unwrap();
    let public = honest.public_inputs();
    let s = honest.specs[target].skip_from.unwrap();
    let n = honest.specs[target].n;
    let truth = source_of(&honest, s);
    let d = skip_shift(&honest.specs, target).unwrap();
    // control: the pipeline of the forgeries with the honest activations is the honest proof
    let (proof, w) = forge_with(&honest, target, &truth);
    assert_eq!(w.acc, honest.acc, "{what}: the recomputation reproduces the honest witness");
    assert_eq!(w.specs, honest.specs);
    proof::verify(&proof.unwrap(), &public).unwrap_or_else(|e| panic!("{what} ({bits} bits): the control does not verify: {e:?}"));

    let mut forgeries: Vec<(&str, Vec<i32>)> = vec![
        ("no activations added (zeros)", vec![0; truth.len()]),
        ("the activations of the next feature (element (i, j + 1) for (i, j))", rotate_cols(&truth, n)),
        ("the activations of the next row of the batch", rotate_rows(&truth, n)),
        ("the activations negated", truth.iter().map(|v| -v).collect()),
    ];
    let mut one = truth.clone();
    one[5] += if one[5] < 0 { 1 } else { -1 };
    forgeries.push(("one activation off by one", one));
    forgeries.extend(extra(&honest));
    let mut built = 0;
    for (name, a) in forgeries {
        if a == truth {
            continue; // (not a forgery for these values)
        }
        let (proof, w) = forge_with(&honest, target, &a);
        assert_ne!(w.acc[target], honest.acc[target], "{what}: {name}: nothing forged");
        match proof {
            Err(e) => println!("{what} ({bits} bits, d = {d}): {name}: no proof could be built ({e:?})"),
            Ok(p) => {
                built += 1;
                match proof::verify(&p, &public) {
                    Ok(()) => panic!("SOUNDNESS BUG: {what} ({bits} bits): the verifier accepted: {name}; output {:?} for {:?}", w.output(), honest.output()),
                    // everything but the lookup of `a` holds in these proofs: the LogUp sum is what refuses them
                    Err(e) => assert!(is_lookup_error(&e), "{what}: {name}: rejected, but not by the lookups: {e:?}"),
                }
            }
        }
    }
    assert!(built >= 4, "{what} ({bits} bits): only {built} forged proofs were built");
    println!("{what} ({bits} bits, d = {d}): control accepted, {built} consistent forgeries rejected by the lookups");
}

/// The lookup of the added activation pins element (i, j) of the output of the source layer: after a tanh (fixed output exponent),
/// with a bias in the target, with the next matmul as a second consumer of the same tensor.
#[test]
fn the_added_activation_is_the_source_element_after_a_table_activation() {
    use Activation::*;
    for bits in [BITS_NARROW, BITS_WIDE] {
        let net = Net::new(4, &[8, 8, 8, 8, 8], &[Tanh, Relu, None, Relu], &[false, true, true, false], &[NO, NO, Some(0), NO], 901);
        attack("tanh source, layer 2 adds layer 0", &net, bits, 2, &|w| {
            vec![
                ("the values before the activation (the requantized values of the source)", w.pre[0].clone()),
                ("the output of another layer (the layer's own input)", w.out[1].clone()),
                ("the input of the network", w.q_x0.clone()),
            ]
        });
    }
}

/// The source is a softmax layer (its output comes from the softmax component, its requantized values travel under another tag),
/// and two layers add it.
#[test]
fn the_added_activation_is_the_source_element_after_a_softmax() {
    use Activation::*;
    for bits in [BITS_NARROW, BITS_WIDE] {
        let net = Net::new(4, &[8, 8, 8, 8, 8], &[Softmax, Relu, None, None], &[true, false, false, false], &[NO, NO, Some(0), Some(0)], 911);
        for target in [2, 3] {
            attack("softmax source, layers 2 and 3 add layer 0", &net, bits, target, &|w| {
                vec![("the requantized values the softmax is computed from", w.pre[0].clone()), ("the output of layer 1", w.out[1].clone())]
            });
        }
    }
}

/// The source is the input of the network (s = -1), added by layer 0 and by layer 1: the input tensor has three kinds of readers.
#[test]
fn the_added_activation_is_the_input_of_the_network() {
    use Activation::*;
    for bits in [BITS_NARROW, BITS_WIDE] {
        let net = Net::new(4, &[8, 8, 8, 8], &[Relu, None, None], &[false, false, false], &[Some(-1), Some(-1), NO], 921);
        attack("input source, layer 1", &net, bits, 1, &|w| vec![("the layer's own input (the output of layer 0)", w.out[0].clone())]);
        attack("input source, layer 0", &net, bits, 0, &|_| vec![]);
        // a ReLU source, added by the layer after the next one and by the last layer
        let net = Net::new(3, &[8, 8, 8, 8], &[Relu, Relu, Relu], &[true, false, false], &[NO, NO, Some(0)], 931);
        attack("relu source, the last layer adds layer 0", &net, bits, 2, &|w| vec![("the output of layer 1", w.out[1].clone()), ("the input", w.q_x0.clone())]);
    }
}

/// The column `a` is a field element: an attacker can write `a + delta / 2^d` (not a small integer), which moves the accumulator by
/// `delta` in the constraint. Only the lookup refuses it.
#[test]
fn a_fractional_field_element_as_the_added_activation_is_rejected() {
    use Activation::*;
    for bits in [BITS_NARROW, BITS_WIDE] {
        let net = Net::new(4, &[8, 8, 8, 8], &[Relu, Relu, None], &[false, false, true], &[NO, NO, Some(0)], 941);
        let honest = net.witness(Dtype::F32, bits).unwrap();
        let public = honest.public_inputs();
        let d = skip_shift(&honest.specs, 2).unwrap();
        assert!(d >= 1, "the test needs a shift (d = {d})");
        let truth = source_of(&honest, 0);
        let inv = BaseField::from(1u32 << d).inverse();
        for delta in [1i64, -1, 3] {
            // every accumulator moved by delta: a_r + delta / 2^d in the field
            let term: Vec<i64> = truth.iter().map(|&v| ((v as i64) << d) + delta).collect();
            let w = consistent(&honest, 2, &term);
            let a_col = truth.iter().map(|&v| fe(v as i64) + fe(delta) * inv).collect();
            let proof = prove_with_a(&w, 2, a_col).expect("the forged proof is built");
            let e = proof::verify(&proof, &public).expect_err("SOUNDNESS BUG: a fractional added activation is accepted");
            assert!(is_lookup_error(&e), "{e:?}");
        }
        // control: delta = 0
        let term: Vec<i64> = truth.iter().map(|&v| (v as i64) << d).collect();
        let proof = prove_with_a(&consistent(&honest, 2, &term), 2, truth.iter().map(|&v| fe(v as i64)).collect()).unwrap();
        proof::verify(&proof, &public).unwrap();
    }
}

/// A statement whose true shift is outside `0 ..= 20` is REFUSED by the verifier, not proven with the clamped shift of `layout`:
/// the witness below is exactly what the clamp would prove (`acc = x @ w + a * 2^clamp(d)`, every constraint satisfied).
#[test]
fn a_statement_with_a_shift_out_of_range_is_refused_not_clamped() {
    use Activation::*;
    for bits in [BITS_NARROW, BITS_WIDE] {
        for (scale, range) in [(300.0f32, i64::MIN..0), (1.0e-6, 21..i64::MAX)] {
            // a plain network first (the simulation refuses the skip connection), then the skip connection as the clamp sees it
            let mut net = Net::new(4, &[8, 8, 8], &[None, None], &[false, false], &[NO, NO], 951);
            net.w[0].iter_mut().for_each(|v| *v *= scale);
            let plain = net.witness(Dtype::F32, bits).unwrap();
            let mut w = plain.clone();
            w.specs[0].skip_from = Some(-1);
            let d = skip_shift(&w.specs, 0).unwrap();
            assert!(range.contains(&d), "d = {d}");
            let clamped = d.clamp(0, MAX_SKIP_SHIFT);
            let term: Vec<i64> = w.q_x0.iter().map(|&v| (v as i64) << clamped).collect();
            let w = consistent(&w, 0, &term);
            assert!(w.check().is_err());
            let public = w.public_inputs();
            assert_eq!(public.model.layers[0].skip_from, Some(-1));
            match prove_unchecked(&w) {
                Err(e) => println!("d = {d} ({bits} bits): no proof could be built: {e:?}"),
                Ok(proof) => {
                    let e = proof::verify(&proof, &public).expect_err("SOUNDNESS BUG: a statement with a clamped shift is accepted");
                    assert!(format!("{e:?}").contains("would be shifted by"), "{e:?}");
                    println!("d = {d} ({bits} bits): the proof with the clamped shift {clamped} is refused: {e:?}");
                }
            }
        }
    }
}

/// Hostile statements: the skip connection or the exponents of an honest proof rewritten. Every one is refused, without a panic.
#[test]
fn hostile_statements_are_refused() {
    use Activation::*;
    let net = Net::new(4, &[8, 8, 8, 8, 8], &[Relu, Tanh, None, Relu], &[false, true, false, false], &[NO, NO, Some(0), Some(-1)], 961);
    for bits in [BITS_NARROW, BITS_WIDE] {
        let honest = net.witness(Dtype::F32, bits).unwrap();
        let public = honest.public_inputs();
        let proof = prove_witness(&honest).unwrap();
        proof::verify(&proof, &public).unwrap();
        let refused = |what: &str, p: &Proof, public: &PublicInputs| {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| proof::verify(p, public)));
            match r {
                Err(_) => panic!("ROBUSTNESS BUG: the verifier panics on: {what}"),
                Ok(Ok(())) => panic!("SOUNDNESS BUG: the verifier accepts: {what}"),
                Ok(Err(_)) => {}
            }
        };
        // the source of the proof's statement alone, and of the statement and the model together (a model the verifier would not
        // build, but the verifier must not panic on it either)
        for src in [NO, Some(-1), Some(1), Some(2), Some(3), Some(4), Some(-2), Some(i32::MIN), Some(i32::MAX), Some(1024)] {
            for l in 0..4 {
                if honest.specs[l].skip_from == src {
                    continue;
                }
                let mut p = proof.clone();
                p.specs[l].skip_from = src;
                refused(&format!("layer {l}: skip_from {src:?} in the proof"), &p, &public);
                let mut both = PublicInputs { model: public.model.clone(), input: public.input.clone() };
                both.model.layers[l].skip_from = src;
                refused(&format!("layer {l}: skip_from {src:?} in the proof and in the model"), &p, &both);
                refused(&format!("layer {l}: skip_from {src:?} in the model"), &proof, &both);
            }
        }
        // exponents that change the shift of a skip connection (or put it out of its range)
        for l in 0..4 {
            for delta in [-40, -21, -1, 1, 21, 40] {
                for field in 0..3 {
                    let mut p = proof.clone();
                    match field {
                        0 => p.specs[l].kw += delta,
                        1 => p.specs[l].ko += delta,
                        _ => p.specs.iter_mut().for_each(|s| s.kx += delta),
                    }
                    refused(&format!("layer {l}: exponent {field} moved by {delta}"), &p, &public);
                }
            }
        }
        // a source of another width, in the statement and the model: refused by the shape check of the verifier itself
        let narrow = Net::new(4, &[8, 4, 8], &[Relu, None], &[false; 2], &[NO, NO], 962).witness(Dtype::F32, bits).unwrap();
        let mut public = narrow.public_inputs();
        let mut p = prove_witness(&narrow).unwrap();
        proof::verify(&p, &public).unwrap();
        p.specs[1].skip_from = Some(0);
        public.model.layers[1].skip_from = Some(0);
        let e = proof::verify(&p, &public).unwrap_err();
        assert!(format!("{e:?}").contains("adds 4 features to 8 outputs"), "{e:?}");
    }
}

/// The largest shift proves and verifies when the sum fits the requantization (narrow: d = 20 with |a| below 127; wide: d = 17,
/// the largest that an honest prover can prove: see findings C1 and C3).
#[test]
fn the_largest_shifts_that_fit_verify() {
    use Activation::*;
    for (bits, kw, xmax) in [(BITS_NARROW, 20, 0.6f32), (BITS_WIDE, 17, 0.6)] {
        let mut net = Net::new(4, &[8, 8, 4], &[None, Relu], &[false, false], &[Some(-1), NO], 971);
        net.x.iter_mut().for_each(|v| *v *= xmax);
        // weights whose largest magnitude is 100 * 2^-kw: their exponent is kw, which is the shift of a layer that adds its own input
        net.w[0].iter_mut().for_each(|v| *v *= 100.0 * 2f32.powi(-kw));
        net.w[0][0] = 100.0 * 2f32.powi(-kw);
        let w = net.witness(Dtype::F32, bits).unwrap();
        assert_eq!(skip_shift(&w.specs, 0), Some(kw as i64));
        let public = w.public_inputs();
        proof::verify(&prove_witness(&w).unwrap(), &public).unwrap();
        // and a consistent forgery at this shift
        let truth = w.q_x0.clone();
        let (forged, fw) = forge_with(&w, 0, &rotate_cols(&truth, 8));
        assert_ne!(fw.output(), w.output());
        assert!(proof::verify(&forged.unwrap(), &public).is_err());
        println!("{bits} bits: d = {kw}, ko = {} verifies", w.specs[0].ko);
    }
}

/// C1, FIXED (2026-12-15): a shift inside the range `0 ..= MAX_SKIP_SHIFT` could need a requantization shift above the largest one
/// ("no honest layer needs more" was derived for `acc = x @ w` alone; `|a| * 2^d` alone reaches `127 * 2^20`, and `1023 * 2^19`).
/// `MAX_SHIFT` is 22 and `MAX_SHIFT_WIDE` 20 now: every 7-bit execution with `d <= 20` and every 10-bit one with `d <= 19` has a
/// proof. What is left is 10 bits with `d = 20` and added values so near 1023 that the accumulator passes `1023 * 2^20`: the bound of
/// an accumulator has to stay below half the modulus of the field (2^30), so that one is refused for good.
#[test]
fn c1_a_shift_in_range_has_its_requantization() {
    use Activation::*;
    for (bits, kw, top) in [(BITS_NARROW, 20, 127.0 / 128.0), (BITS_WIDE, 19, 1023.0 / 1024.0), (BITS_WIDE, 20, 0.9), (BITS_WIDE, 20, 1023.0 / 1024.0)] {
        let mut net = Net::new(4, &[8, 8], &[None], &[false], &[Some(-1)], 981);
        // positive input and weights: the largest input gets a positive dot product on top
        net.x.iter_mut().for_each(|v| *v = v.abs().clamp(0.01, 0.85));
        net.x[3] = top;
        net.w[0].iter_mut().for_each(|v| *v = (v.abs() * 100.0).max(1.0) * 2f32.powi(-kw));
        net.w[0][0] = 100.0 * 2f32.powi(-kw);
        if bits == BITS_WIDE && kw == 20 {
            // 10 bits, d = 20: not a statement since 2026-12-18, whatever the added values are (until then the run with a source at
            // 0.9 was proven and the one at full scale refused; in between, a wrapped accumulator had a proof: tests/r18_inputs.rs)
            let e = net.witness(Dtype::F32, bits).err().expect("the shift 20 of a 10-bit skip connection runs").to_string();
            assert!(e.contains("at most 19"), "{e} (source {top})");
            continue;
        }
        let w = net.witness(Dtype::F32, bits).unwrap();
        let d = skip_shift(&w.specs, 0).unwrap();
        assert_eq!(d, kw as i64);
        validate_exponents(&w.specs).unwrap(); // the shift is in its supported range
        let need = -w.specs[0].ko;
        let max = if bits == BITS_WIDE { MAX_SHIFT_WIDE as i32 } else { MAX_SHIFT as i32 };
        if bits == BITS_WIDE && kw == 20 && top > 0.99 {
            // the one case that is left: 10 bits, d = 20, a source at full scale
            assert_eq!(need, 21);
            assert!(w.check().is_err() && prove_witness(&w).is_err());
        } else {
            assert!(need > if bits == BITS_WIDE { 18 } else { 20 } && need <= max, "{bits} bits, d = {d}: shift {need}");
            w.check().unwrap();
            let proof = prove_witness(&w).unwrap_or_else(|e| panic!("{bits} bits, d = {d}, shift {need}: {e:?}"));
            proof::verify(&proof, &w.public_inputs()).unwrap();
            let mut forged = proof.clone();
            forged.bump_output(0, 1);
            assert!(proof::verify(&forged, &w.public_inputs()).is_err());
        }
    }
}

/// C2, FIXED: an all-zero input through a network with skip connections. The exponent of an all-zero tensor is the mark 127, which now
/// counts as 0 in the chain of exponents (`chain_exponent`), so the shift of a skip connection after an all-zero layer is an ordinary
/// one. Before, a skip over two layers had `d = kw_1 + 127 + kw_2`, and a skip from the input `d = kw - 127`: both refused.
#[test]
fn c2_an_all_zero_input_with_skip_connections_is_proven() {
    use Activation::*;
    for bits in [BITS_NARROW, BITS_WIDE] {
        // a skip over two layers; a skip from the input; both with a bias behind them, so that the output is not zero
        for (skips, bias) in [([NO, NO, Some(0)], [false; 3]), ([Some(-1), NO, NO], [false; 3]), ([NO, Some(-1), Some(0)], [true, false, true]), ([Some(-1), NO, Some(0)], [false, true, false])] {
            let mut net = Net::new(2, &[8, 8, 8, 8], &[Relu, Relu, None], &bias, &skips, 991);
            net.witness(Dtype::F32, bits).unwrap().check().unwrap(); // (a non-zero input: fine)
            net.x.iter_mut().for_each(|v| *v = 0.0);
            let w = net.witness(Dtype::F32, bits).unwrap_or_else(|e| panic!("{bits} bits, skips {skips:?}, bias {bias:?}: {e}"));
            w.check().unwrap();
            assert_eq!(w.specs[0].kx, 127);
            assert_eq!(w.output().iter().any(|&v| v != 0), bias.iter().any(|&b| b), "the output is zero exactly without a bias");
            for l in 0..3 {
                if let Some(d) = skip_shift(&w.specs, l) {
                    assert!((0..=20).contains(&d), "layer {l}: shift {d}");
                }
            }
            let proof = prove_witness(&w).unwrap();
            proof::verify(&proof, &w.public_inputs()).unwrap();
            let mut forged = proof.clone();
            forged.bump_output(0, 1);
            assert!(proof::verify(&forged, &w.public_inputs()).is_err());
        }
    }
}

/// FINDING (completeness, medium): with 10-bit activations NO layer whose requantization shift is 18 (`MAX_SHIFT_WIDE`, inside the
/// supported range: `validate` and `check` accept it) can be proven by the honest prover. The bound check needs the limbs of
/// `1023 * 2^18 -+ acc`, up to `2 * 1023 * 2^18 = 2^29 - 2^19`; the constraints allow limbs up to 254 (four of them reach `2^29 - 2`,
/// spec.rs:18-22), but the witness generator writes base-128 digits only (`limbs`, trace.rs:53-60: below `2^28`), so
/// `requant_row` fails ("a value does not fit its limbs", trace.rs:82, :147-148) as soon as one `|acc|` exceeds `2^28 - 1023 * 2^18 =
/// 262144`, and a layer with shift 18 always has one above `1023 * 2^17`. A plain layer needs K > 1032 to get there; a skip
/// connection with d = 18 (or 17 plus a carry) gets there with any K. Not a soundness issue: nothing false is accepted.
#[test]
fn c3_wide_layers_with_the_largest_shift_are_proven() {
    use Activation::*;
    // (a) a skip connection with d = 18: every exponent in its range, the witness passes its check, no proof
    let mut net = Net::new(4, &[8, 8, 4], &[None, Relu], &[false, false], &[Some(-1), NO], 971);
    net.x.iter_mut().for_each(|v| *v *= 0.6);
    net.w[0].iter_mut().for_each(|v| *v *= 100.0 * 2f32.powi(-18));
    net.w[0][0] = 100.0 * 2f32.powi(-18);
    let w = net.witness(Dtype::F32, BITS_WIDE).unwrap();
    assert_eq!((skip_shift(&w.specs, 0), w.specs[0].ko), (Some(18), -18));
    w.check().unwrap();
    // FIXED in round 9 (no proof before: "a value does not fit its limbs")
    proof::verify(&prove_witness(&w).expect("C3: proven"), &w.public_inputs()).unwrap();
    // (b) the same without any skip connection: one row of 2048 inputs at full scale
    let (x, wt) = (vec![1023.0f32 / 1024.0; 2048], vec![vec![127.0f32 / 128.0; 2048]]);
    let w = NetworkWitness::simulate_bits(1, &[2048, 1], &[None], &x, &wt, Dtype::F32, BITS_WIDE).unwrap();
    assert_eq!((w.acc[0][0], w.specs[0].ko), (1023 * 127 * 2048, -18));
    w.check().unwrap();
    proof::verify(&prove_witness(&w).expect("C3: proven"), &w.public_inputs()).unwrap();
    // control: the same layer one bit below (K = 1024, shift 17) proves and verifies
    let (x, wt) = (vec![1023.0f32 / 1024.0; 1024], vec![vec![127.0f32 / 128.0; 1024]]);
    let w = NetworkWitness::simulate_bits(1, &[1024, 1], &[None], &x, &wt, Dtype::F32, BITS_WIDE).unwrap();
    assert_eq!(w.specs[0].ko, -17);
    proof::verify(&prove_witness(&w).unwrap(), &w.public_inputs()).unwrap();
}

/// The verifier compares the source of every skip connection with its model (`proof.rs`, `l.skip_from != s.skip_from`). In most cases
/// the commitment of the constants refuses a proof with other sources as well (the multiplicities of the source tensors differ), but
/// not when two layers exchange their sources: layers 2 and 3 adding the outputs of layers 0 and 1, against 1 and 0. Every source is
/// read as often as before, the constants are the same, the weights (and so the root of the model) are the same, and the proof of the
/// exchanged network is an honest proof of ANOTHER function. Only the comparison refuses it. (Found by the mutation run of round 9:
/// no test noticed that comparison missing.)
#[test]
fn a_proof_with_exchanged_skip_sources_is_not_a_proof_of_the_model() {
    use Activation::*;
    for bits in [BITS_NARROW, BITS_WIDE] {
        let model = Net::new(4, &[8, 8, 8, 8, 8], &[Relu, Relu, Relu, None], &[false; 4], &[NO, NO, Some(0), Some(1)], 977);
        let mut other = Net::new(4, &[8, 8, 8, 8, 8], &[Relu, Relu, Relu, None], &[false; 4], &[NO, NO, Some(1), Some(0)], 977);
        other.x = model.x.clone();
        other.w = model.w.clone();
        let (a, b) = (model.witness(Dtype::F32, bits).unwrap(), other.witness(Dtype::F32, bits).unwrap());
        let (pa, pb) = (a.public_inputs(), b.public_inputs());
        assert_eq!(pa.model.root, pb.model.root, "the same weights");
        assert_ne!(pa.model.id(), pb.model.id(), "two models");
        assert_ne!(a.out.last(), b.out.last(), "two functions: the outputs differ");
        let proof_b = prove_witness(&b).unwrap();
        proof::verify(&proof_b, &pb).expect("control: the honest proof of the exchanged network verifies against its own model");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| proof::verify(&proof_b, &pa)));
        match r {
            Err(_) => panic!("ROBUSTNESS BUG: the verifier panics"),
            Ok(Ok(())) => panic!("SOUNDNESS BUG: a proof of the network with exchanged skip sources is accepted for the model ({bits} bits)"),
            Ok(Err(e)) => assert!(format!("{e:?}").contains("not about this model"), "{e:?}"),
        }
    }
}

/// The largest shifts of the requantization (2026-12-15: 22 with 7-bit activations, 19 and 20 with 10 bits), whose bound check is the
/// sign-and-magnitude one (`RqBig`): accumulators of either sign, with and without a ReLU (whose range checks are the sign bit there).
/// Each is proven, verified, and a forged output is refused.
///
/// 7 bits needs every term at its largest to get to 22: `acc = b_q + a * 2^20 + x @ w` with a bias just below 2^23, added values of 126
/// at the shift 20 and 8192 products of 125 * 127 (`127 * 2^21 < 270,557,183 <= 127 * 2^22`). Layer 0 makes the added values, layer 1
/// the 8192 inputs, layer 2 is the one.
#[test]
fn the_largest_requantization_shifts_are_proven() {
    use Activation::*;
    let proven = |w: &NetworkWitness, what: &str| {
        w.check().unwrap_or_else(|e| panic!("{what}: {e}"));
        let proof = prove_witness(w).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        proof::verify(&proof, &w.public_inputs()).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        let mut forged = proof.clone();
        forged.bump_output(0, 1);
        assert!(proof::verify(&forged, &w.public_inputs()).is_err(), "{what}: a forged output verifies");
    };
    // 7 bits, shift 22
    for sign in [1.0f32, -1.0] {
        for act in [None, Relu] {
            let x = vec![sign * 127.0 / 128.0; 4];
            let w0: Vec<f32> = (0..16).map(|i| if i / 4 == i % 4 { 127.0 / 128.0 } else { 0.0 }).collect();
            let w1 = vec![127.0f32 / 128.0; 4 * 8192];
            let w2 = vec![127.0f32 * 2f32.powi(-22); 8192 * 4];
            let b2 = vec![sign * ((1 << 23) - 1) as f32 * 2f32.powi(-27); 4];
            let w = NetworkWitness::simulate_full(
                1, &[4, 4, 8192, 4], &[None, None, act], &x, &[w0, w1, w2], Dtype::F32, BITS_NARROW, &[vec![], vec![], b2], &[NO, NO, Some(0)],
            )
            .unwrap();
            let s = sign as i32;
            assert_eq!((w.out[0][0], w.out[1][0], skip_shift(&w.specs, 2), w.b_q[2][0]), (s * 126, s * 125, Some(20), s * ((1 << 23) - 1)));
            assert_eq!(w.acc[2][0], s * 270_557_183);
            assert_eq!(w.specs[2].ko, -(MAX_SHIFT as i32));
            assert!(tt_zkml::air::kind::RqCols::new(&w.specs[2]).right.unwrap().big.is_some());
            proven(&w, &format!("7 bits, shift 22, sign {sign}, {act:?}"));
        }
    }
    // 10 bits, shifts 19 and 20: a skip from the input at full scale, shifted by 18 or 19, plus a dot product of the same sign
    for (d, shift) in [(18, 19), (19, 20)] {
        for sign in [1.0f32, -1.0] {
            for act in [None, Relu] {
                let (x, wt) = (vec![sign * 1023.0; 4], vec![vec![127.0f32 * 2f32.powi(-d); 16]]);
                let w = NetworkWitness::simulate_full(1, &[4, 4], &[act], &x, &wt, Dtype::F32, BITS_WIDE, &[], &[Some(-1)]).unwrap();
                assert_eq!((skip_shift(&w.specs, 0), w.specs[0].ko), (Some(d as i64), -shift));
                assert_eq!(w.acc[0][0] as i64, sign as i64 * ((1023i64 << d) + 4 * 1023 * 127));
                assert!(tt_zkml::air::kind::RqCols::new(&w.specs[0]).right.unwrap().big.is_some());
                proven(&w, &format!("10 bits, shift {shift}, sign {sign}, {act:?}"));
            }
        }
    }
}
