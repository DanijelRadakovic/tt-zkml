//! Round 10, independent review of ONE change: an all-zero tensor (mark 127 in `kx`, `kw`, `ko`) counts as the exponent 0 in the
//! chain of exponents (`spec::chain_exponent`).
//!
//! Full proofs, no device. Honest witnesses from `NetworkWitness::simulate_full`; forgeries through `prove_unchecked` and by rewriting
//! the statement (`specs`) of an honest proof.
//!
//! Tests whose comment starts with "FINDING" assert the CURRENT behaviour, which the reviewer considers worth a decision.

use std::panic::{AssertUnwindSafe, catch_unwind};

use tt_zkml::air::spec::*;
use tt_zkml::device::{Dtype, Layer};
use tt_zkml::proof::{self, ModelCommitment, Proof, ProveError, prove_unchecked, prove_witness};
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

#[derive(Clone)]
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

/// The rule under review, written again here (not the library's functions): the mark 127 of all-zero WEIGHTS is 0 in the chain; an
/// all-zero tensor of ACTIVATIONS (the input, `kx = 127`; the requantized values of a layer, `ko = 127`) has the nominal exponent, the
/// bits of the activations, as an ordinary input of the range [-1, 1) would (2026-12-15; before, they counted as 0 too).
fn chain_ref(k: i32) -> i64 {
    if k == 127 { 0 } else { k as i64 }
}
fn nominal_ref(k: i32, bits: u32, otherwise: i64) -> i64 {
    if k == 127 { bits as i64 } else { otherwise }
}
/// The exponent an all-zero tensor of activations counts as for the layer that reads it (2026-12-16), written again here: the bits
/// of the activations, or, when the layer's bias does not fit at that scale, the largest exponent below them at which every
/// `|RNE(b * 2^(z + kw))|` is below 2^23 (at most 64 below).
fn zin_ref(bias: &[f32], kw: i32, bits: u32) -> i64 {
    let mut z = bits as i64;
    while z > bits as i64 - 64 && bias.iter().any(|&b| rne_ref(b, z + chain_ref(kw)).abs() >= 1 << 23) {
        z -= 1;
    }
    z
}

/// `RNE(b * 2^k)` in f64 (exact: a float times a power of two; independent of `quantize_float_bits`).
fn rne_ref(b: f32, k: i64) -> i64 {
    (b as f64 * 2f64.powi(k as i32)).round_ties_even() as i64
}

/// Everything that is derived from the exponents of an honest witness, recomputed from the definition with `chain_ref`: the exponent of
/// every layer (its table), of every accumulator (the bias), the shift of every skip connection, and the values that follow.
fn check_against_definition(w: &NetworkWitness, what: &str) {
    let bits = w.specs[0].bits;
    let fixed = |a: &Activation| matches!(a, Activation::Sigmoid | Activation::Tanh | Activation::Softmax);
    let zins: Vec<i64> = w.specs.iter().enumerate().map(|(l, s)| zin_ref(&w.b_float[l], s.kw, bits)).collect();
    assert_eq!(w.specs.iter().map(|s| s.zin as i64).collect::<Vec<_>>(), zins, "{what}: the exponents of all-zero input tensors");
    let mut e_in = if w.specs[0].kx == 127 { zins[0] } else { w.specs[0].kx as i64 };
    let mut e_outs = vec![e_in]; // index 0: the input
    for (l, s) in w.specs.iter().enumerate() {
        let e_acc = e_in + chain_ref(s.kw);
        assert_eq!(acc_exponent(&w.specs, l), e_acc, "{what}: layer {l}: the exponent of the accumulator");
        let mut acc = matmul(s.m, s.k, s.n, w.x(l), &w.q_w[l]);
        if s.bias {
            let bq: Vec<i64> = w.b_float[l].iter().map(|&b| rne_ref(b, e_acc)).collect();
            assert_eq!(w.b_q[l].iter().map(|&v| v as i64).collect::<Vec<_>>(), bq, "{what}: layer {l}: the bias at 2^{e_acc}");
            acc.iter_mut().enumerate().for_each(|(i, a)| *a += bq[i % s.n] as i32);
        }
        if let Some(src) = s.skip_from {
            // (a source that is all zero by its mark is added with the shift 0: the rule of round 12, written again here)
            let marked = if src < 0 { w.specs[0].kx == 127 } else { w.specs[src as usize].ko == 127 && !matches!(w.specs[src as usize].act, Activation::Sigmoid | Activation::Softmax) };
            let d = if marked { 0 } else { e_acc - e_outs[(src + 1) as usize] };
            if marked {
                let a: &[i32] = if src < 0 { &w.q_x0 } else { &w.out[src as usize] };
                assert!(a.iter().all(|&v| v == 0), "{what}: layer {l}: a marked source that is not zero");
            }
            assert_eq!(skip_shift(&w.specs, l), Some(d), "{what}: layer {l}: the shift of the skip connection");
            assert!((0..=20).contains(&d), "{what}: layer {l}: d = {d}");
            let a: &[i32] = if src < 0 { &w.q_x0 } else { &w.out[src as usize] };
            acc.iter_mut().zip(a).for_each(|(acc, a)| *acc += a << d);
        }
        assert_eq!(w.acc[l], acc, "{what}: layer {l}: the accumulators");
        assert_eq!(s.ko == 127, acc.iter().all(|&a| a == 0), "{what}: layer {l}: ko is the mark exactly for zero accumulators");
        let e = nominal_ref(s.ko, bits, e_acc + s.ko as i64);
        assert_eq!(exponents(&w.specs)[l].0, e, "{what}: layer {l}: the exponent of the requantized values");
        let pre: Vec<i32> = acc.iter().map(|&a| activate(a, s)).collect();
        assert_eq!(w.out[l], s.act.apply_layer_bits(e, s.n, &pre, bits), "{what}: layer {l}: the output at the table of e = {e}");
        // (an all-zero tensor of activations has the exponent the next layer gives it; behind the last layer, the bits)
        let zero = s.ko == 127 && !matches!(s.act, Activation::Sigmoid | Activation::Softmax);
        e_in = if zero { zins.get(l + 1).copied().unwrap_or(bits as i64) } else if fixed(&s.act) { bits as i64 } else { e };
        assert_eq!(exponents(&w.specs)[l].1, e_in, "{what}: layer {l}: the exponent of the output");
        e_outs.push(e_in);
    }
}

/// Simulates, checks against the definition, proves and verifies; one wrong output value is refused.
fn proven(net: &Net, dtype: Dtype, bits: u32, what: &str) -> NetworkWitness {
    let w = net.witness(dtype, bits).unwrap_or_else(|e| panic!("COMPLETENESS: {what}: no witness: {e}"));
    w.check().unwrap_or_else(|e| panic!("COMPLETENESS: {what}: the witness fails its check: {e}"));
    check_against_definition(&w, what);
    let proof = prove_witness(&w).unwrap_or_else(|e| panic!("COMPLETENESS: {what}: no proof: {e}"));
    let public = w.public_inputs();
    proof::verify(&proof, &public).unwrap_or_else(|e| panic!("COMPLETENESS: {what}: the honest proof is refused: {e}"));
    let mut forged = proof.clone();
    let q = w.specs[0].qmax();
    let o = forged.quantized_output().expect("the output of an honest proof")[0];
    forged.bump_output(0, if o < q { 1 } else { -1 });
    assert!(proof::verify(&forged, &public).is_err(), "SOUNDNESS BUG: {what}: another output is accepted");
    w
}

/// The witness an honest prover would compute from the (forged) exponents and quantized tensors of `w`, from layer 0 on. `force_ko`:
/// the requantization exponent of one layer is claimed instead of chosen.
fn rebuild(w: &mut NetworkWitness, force_ko: Option<(usize, i32)>) {
    let bits = w.specs[0].bits;
    for l in 0..w.specs.len() {
        if w.specs[l].bias {
            let k = acc_exponent(&w.specs, l);
            w.b_q[l] = w.b_float[l].iter().map(|v| quantize_float_bits(v.to_bits(), k).unwrap_or(0)).collect();
        }
        let sources: Vec<Vec<i32>> = std::iter::once(w.q_x0.clone()).chain(w.out.iter().cloned()).collect();
        let refs: Vec<&[i32]> = sources.iter().map(|s| s.as_slice()).collect();
        let acc = accumulate(&w.specs, l, refs[l], &w.q_w[l], &w.b_q[l], &refs);
        w.specs[l].ko = match force_ko {
            Some((fl, ko)) if fl == l => ko,
            _ => choose_ko_for(&acc, bits),
        };
        let spec = w.specs[l];
        w.pre[l] = acc.iter().map(|&a| activate(a, &spec)).collect();
        w.out[l] = spec.act.apply_layer_bits(exponents(&w.specs)[l].0, spec.n, &w.pre[l], bits);
        w.acc[l] = acc;
    }
}

/// A forgery must not verify. Returns whether a proof was produced at all (a forgery that breaks a row constraint stops in the prover).
fn refused(forged: Result<Proof, ProveError>, public: &PublicInputs, what: &str) -> bool {
    match forged {
        Err(ProveError::Prover(e)) => {
            assert!(e.contains("ConstraintsNotSatisfied"), "{what}: {e}");
            false
        }
        Err(e) => panic!("{what}: refused for another reason ({e}): the test would be vacuous"),
        Ok(p) => {
            match catch_unwind(AssertUnwindSafe(|| proof::verify(&p, public))) {
                Err(_) => panic!("ROBUSTNESS BUG: the verifier panics on {what}"),
                Ok(r) => assert!(r.is_err(), "SOUNDNESS BUG: the verifier accepted {what}"),
            }
            true
        }
    }
}

/// Every rewrite of one exponent of an honest proof is refused, without a panic. Returns the number of rewrites tried.
fn every_other_exponent_is_refused(proof: &Proof, public: &PublicInputs, what: &str) -> usize {
    let candidates = [-122, -20, -1, 0, 1, 6, 7, 9, 10, 40, 41, 100, 126, 127, 128, 254, i32::MAX];
    let mut tried = 0;
    let mut one = |p: Proof, name: String| {
        match catch_unwind(AssertUnwindSafe(|| proof::verify(&p, public))) {
            Err(_) => panic!("ROBUSTNESS BUG: {what}: the verifier panics on {name}"),
            Ok(r) => assert!(r.is_err(), "SOUNDNESS BUG: {what}: the verifier accepts the statement with {name}"),
        }
        tried += 1;
    };
    for &c in &candidates {
        if c != proof.specs[0].kx {
            let mut p = proof.clone();
            p.specs.iter_mut().for_each(|s| s.kx = c);
            one(p, format!("kx = {c} (was {})", proof.specs[0].kx));
        }
        for l in 0..proof.specs.len() {
            if c != proof.specs[l].kw {
                let mut p = proof.clone();
                p.specs[l].kw = c;
                one(p, format!("kw[{l}] = {c} (was {})", proof.specs[l].kw));
            }
            if c != proof.specs[l].ko {
                let mut p = proof.clone();
                p.specs[l].ko = c;
                one(p, format!("ko[{l}] = {c} (was {})", proof.specs[l].ko));
            }
        }
    }
    tried
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// The statement: which exponents are a statement at all
// ---------------------------------------------------------------------------------------------------------------------------------------

/// The mark has ONE spelling for each of the three exponents: `validate` refuses `kx`, `kw` above 127 and `ko` in 41 ..= 126 and above
/// 127, so `chain_exponent` maps nothing but 127 to 0 on a statement that reaches the constraints (its `>= 127` is never more than
/// `== 127` there).
#[test]
fn the_mark_has_one_spelling() {
    let spec = |ko, kw, kx| LayerSpec { m: 2, k: 3, n: 3, act: Activation::None, ko, kw, kx, bits: 7, bias: true, skip_from: Some(-1), input_from: Option::None, zin: 7, geo: Default::default(), wq: false };
    assert!(validate(&[spec(127, 127, 127)]).is_ok());
    assert!(validate_exponents(&[spec(127, 127, 127)]).is_ok());
    assert_eq!((acc_exponent(&[spec(127, 127, 127)], 0), skip_shift(&[spec(127, 127, 127)], 0), exponents(&[spec(127, 127, 127)])), (7, Some(0), vec![(7, 7)]));
    for k in (128..300).chain([i32::MAX]) {
        assert!(validate(&[spec(-3, k, 5)]).is_err(), "kw = {k}");
        assert!(validate(&[spec(-3, 5, k)]).is_err(), "kx = {k}");
        assert!(validate(&[spec(k, 5, 5)]).is_err(), "ko = {k}");
    }
    for ko in 7..127 {
        assert!(validate(&[spec(ko, 5, 5)]).is_err(), "ko = {ko}");
    }
    for ko in 10..127 {
        assert!(validate(&[LayerSpec { bits: 10, zin: 10, ..spec(ko, 5, 5) }]).is_err(), "wide ko = {ko}");
    }
    // 126 is a real exponent: it stays one in the chain (and, with the weights at 6, puts a bias out of its range: refused, no panic)
    assert_eq!(acc_exponent(&[spec(-3, 6, 126)], 0), 132);
    assert!(validate_exponents(&[spec(-3, 6, 126)]).is_err());
    // the functions of the chain take any statement without a panic (a proof's `dequantized_output` calls them before any validation)
    let wild = [spec(i32::MAX, i32::MIN, i32::MAX), spec(i32::MIN, i32::MAX, i32::MIN)];
    let _ = (exponents(&wild), acc_exponent(&wild, 1), skip_shift(&wild, 1), validate_exponents(&wild));
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// Completeness: zero tensors in front of a bias, a skip connection, a table
// ---------------------------------------------------------------------------------------------------------------------------------------

fn all_acts() -> Vec<Activation> {
    use Activation::*;
    vec![None, Relu, Sigmoid, Tanh, Swish, Gelu, LeakyRelu(0.125), Softmax]
}

/// All-zero WEIGHTS on a layer with a bias (`kw = 127` with a real `ko`: the accumulator is the bias, at the exponent of the layer's
/// input), under every activation, then a layer with a bias, then a layer that adds the output of the first one. 7 and 10 bits, fp32 and
/// bf16. The existing tests have `kw = 127` only without a bias or a skip connection behind it.
#[test]
fn zero_weights_with_a_bias_under_every_activation_are_proven() {
    for bits in [BITS_NARROW, BITS_WIDE] {
        for dtype in [Dtype::F32, Dtype::Bf16] {
            for act in all_acts() {
                let what = format!("zero weights + bias, {act:?}, {bits} bits, {dtype:?}");
                let mut net = Net::new(2, &[4, 4, 4, 4], &[act, Activation::None, Activation::None], &[true, true, false], &[NO, NO, Some(0)], 31);
                net.w[0].iter_mut().for_each(|v| *v = 0.0);
                let w = proven(&net, dtype, bits, &what);
                assert_eq!(w.specs[0].kw, 127, "{what}");
                assert!(w.specs[0].kx < 127 && w.specs[0].ko < 41, "{what}: the input and the accumulators are not zero");
                assert_eq!(acc_exponent(&w.specs, 0), w.specs[0].kx as i64, "{what}");
                assert!(w.output().iter().any(|&v| v != 0), "{what}");
            }
        }
    }
}

/// An all-zero INPUT through a layer without a bias (an all-zero layer: `kx = 127`, `ko = 127`) under every activation, then a layer
/// with a bias and the same activation (its table is selected by the chain), then a layer that adds the output of the all-zero layer.
#[test]
fn an_all_zero_layer_under_every_activation_then_a_bias_is_proven() {
    for bits in [BITS_NARROW, BITS_WIDE] {
        for act in all_acts() {
            let what = format!("zero input, {act:?}, {bits} bits");
            let mut net = Net::new(2, &[4, 4, 4, 4], &[act, act, Activation::None], &[false, true, false], &[NO, NO, Some(0)], 37);
            net.x.iter_mut().for_each(|v| *v = 0.0);
            let w = proven(&net, Dtype::F32, bits, &what);
            assert_eq!((w.specs[0].kx, w.specs[0].ko), (127, 127), "{what}");
            assert!(w.specs[0].kw < 127 && w.specs[1].ko < 41, "{what}");
            // the source of the skip connection is all zero, or the constant of a sigmoid / a softmax at zero
            assert!(w.out[0].iter().all(|&v| v == w.out[0][0]), "{what}");
            assert!(w.output().iter().any(|&v| v != 0), "{what}");
        }
    }
}

/// `ko = 127` ALONE (input and weights are not zero, the accumulators cancel), then a bias and a skip connection from the all-zero
/// layer and from the input; and all three marks at once in front of a bias.
#[test]
fn accumulators_that_cancel_and_all_three_marks_are_proven() {
    use Activation::*;
    for bits in [BITS_NARROW, BITS_WIDE] {
        for act in [None, Swish, Tanh] {
            let what = format!("cancelling accumulators, {act:?}, {bits} bits");
            let mut net = Net::new(2, &[4, 4, 4, 4], &[act, None, None], &[false, true, true], &[NO, Some(-1), Some(0)], 41);
            net.x = vec![1.0, -1.0, 0.5, -0.5, 0.25, -0.25, 1.0, -1.0];
            net.w[0] = vec![0.75; 16]; // every column the same: x @ w = (sum of the row of x) * 0.75 = 0
            let w = proven(&net, Dtype::F32, bits, &what);
            assert_eq!(w.specs[0].ko, 127, "{what}");
            assert!(w.specs[0].kx < 127 && w.specs[0].kw < 127, "{what}");
        }
        // zero input, zero weights everywhere, a bias on the last layer only: kx, every kw and the first two ko are the mark
        let mut net = Net::new(3, &[4, 4, 4, 3], &[Relu, Gelu, None], &[false, false, true], &[Some(-1), NO, NO], 43);
        net.x.iter_mut().for_each(|v| *v = 0.0);
        net.w.iter_mut().for_each(|w| w.iter_mut().for_each(|v| *v = 0.0));
        let w = proven(&net, Dtype::F32, bits, "all marks");
        assert!(w.specs.iter().all(|s| s.kx == 127 && s.kw == 127) && w.specs[0].ko == 127 && w.specs[1].ko == 127 && w.specs[2].ko < 41);
        // (the all-zero output of layer 1 has the nominal exponent, the bits of the activations; the all-zero weights add 0)
        assert_eq!(acc_exponent(&w.specs, 2), bits as i64);
        assert_eq!(w.b_q[2], net.b[2].iter().map(|&b| rne_ref(b, bits as i64) as i32).collect::<Vec<_>>(), "the bias in units of 2^-bits");
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// Soundness: the mark is proven, also next to a bias and a skip connection; a statement has one reading
// ---------------------------------------------------------------------------------------------------------------------------------------

/// The chain value of the mark, 0, is also a real exponent. A statement with a zero tensor and the same statement with the exponent 0
/// written instead of the mark have the SAME derived constants (bias exponents, skip shifts, tables), so nothing of the change tells
/// them apart: only the zero mode of the tensor / the requantization and the "largest element" rows do. Both directions, for each of
/// `kx`, `kw`, `ko`, in networks with a bias and a skip connection on the layers concerned: by rewriting the statement of an honest
/// proof, and by proving again as the liar would.
#[test]
fn the_mark_and_the_exponent_zero_are_not_interchangeable() {
    use Activation::*;
    let mut tried = 0;
    let mut proofs = 0;
    for bits in [BITS_NARROW, BITS_WIDE] {
        // ---- the mark claimed as 0 ----
        // kx = 127 (zero input), bias and skip from the input on layer 0
        let mut zx = Net::new(2, &[4, 4, 3], &[None, Relu], &[true, true], &[Some(-1), NO], 51);
        zx.x.iter_mut().for_each(|v| *v = 0.0);
        // kw = 127 on a layer with a bias and a skip connection
        let mut zw = Net::new(2, &[4, 4, 3], &[None, Relu], &[true, true], &[Some(-1), NO], 52);
        zw.w[0].iter_mut().for_each(|v| *v = 0.0);
        // ko = 127 on a layer with a bias (a zero bias) and a skip connection from a zero input
        let mut zo = Net::new(2, &[4, 4, 3], &[None, Relu], &[true, true], &[Some(-1), NO], 53);
        zo.x.iter_mut().for_each(|v| *v = 0.0);
        zo.b[0].iter_mut().for_each(|v| *v = 0.0);
        for (name, net) in [("zero input", &zx), ("zero weights", &zw), ("zero accumulators", &zo)] {
            let what = format!("{name}, {bits} bits");
            let w = proven(net, Dtype::F32, bits, &what);
            let public = w.public_inputs();
            let proof = prove_witness(&w).unwrap();
            tried += every_other_exponent_is_refused(&proof, &public, &what);
            // proving again with the mark written as the exponent it counts as in the chain: 0 for weights, the nominal exponent (the
            // bits of the activations) for the input, and for a layer the `ko` that gives its values that exponent (every derived
            // constant is the same; the values are the same)
            let marks: Vec<(usize, u8)> = (0..w.specs.len())
                .flat_map(|l| [(l, 0u8), (l, 1), (l, 2)])
                .filter(|&(l, f)| [w.specs[l].kx, w.specs[l].kw, w.specs[l].ko][f as usize] == 127 && (f != 0 || l == 0))
                .collect();
            assert!(!marks.is_empty());
            for (l, f) in marks {
                let mut liar = w.clone();
                match f {
                    0 => liar.specs.iter_mut().for_each(|s| s.kx = bits as i32),
                    1 => liar.specs[l].kw = 0,
                    _ => liar.specs[l].ko = (bits as i64 - acc_exponent(&w.specs, l)) as i32,
                }
                assert_eq!(exponents(&liar.specs), exponents(&w.specs), "the chain does not tell the two statements apart");
                let field = ["kx", "kw", "ko"][f as usize];
                proofs += refused(prove_unchecked(&liar), &public, &format!("{what}: {field}[{l}] an ordinary exponent for an all-zero tensor")) as usize;
            }
        }
        // ---- the exponent 0 claimed as the mark ----
        // kx = 0 (largest input 100; with 10 bits 800), kw = 0 (largest weight 100), and ko = 0 on layer 0 for the third network
        let big = if bits == BITS_WIDE { 800.0 } else { 100.0 };
        let mut rx = Net::new(2, &[4, 4, 3], &[None, Relu], &[true, true], &[Some(-1), NO], 54);
        rx.x.iter_mut().for_each(|v| *v *= big);
        rx.x[0] = big;
        let mut rw = Net::new(2, &[4, 4, 3], &[None, Relu], &[true, true], &[Some(-1), NO], 55);
        rw.w[0].iter_mut().for_each(|v| *v *= 100.0);
        rw.w[0][0] = 100.0;
        // (x = [1, 0] is [64, 0] or [512, 0]; the weights [1/64, 1] are [1, 64]: the accumulator is 64 or 512, the largest that needs no shift)
        let ro = Net {
            m: 1,
            dims: vec![2, 1, 1],
            acts: vec![None, None],
            skips: vec![NO, NO],
            x: vec![1.0, 0.0],
            w: vec![vec![1.0 / 64.0, 1.0], vec![0.5]],
            b: vec![vec![], vec![0.25]],
        };
        for (name, net, f) in [("kx = 0", &rx, 0u8), ("kw = 0", &rw, 1), ("ko = 0", &ro, 2)] {
            let what = format!("{name}, {bits} bits");
            let w = proven(net, Dtype::F32, bits, &what);
            let s0 = w.specs[0];
            assert_eq!([s0.kx, s0.kw, s0.ko][f as usize], 0, "{what}: the tensor has the real exponent 0");
            let public = w.public_inputs();
            let proof = prove_witness(&w).unwrap();
            tried += every_other_exponent_is_refused(&proof, &public, &what);
            // the liar: the mark in the statement; (a) the true values, (b) zeros where the mark says zero and an honest rest,
            // (c) for kx and kw also the floats zeroed (a correct proof of ANOTHER input or model)
            let claim = |liar: &mut NetworkWitness| match f {
                0 => liar.specs.iter_mut().for_each(|s| s.kx = 127),
                1 => liar.specs[0].kw = 127,
                _ => liar.specs[0].ko = 127,
            };
            let mut a = w.clone();
            claim(&mut a);
            proofs += refused(prove_unchecked(&a), &public, &format!("{what}: the mark for a tensor that is not zero (a)")) as usize;
            let mut b = w.clone();
            claim(&mut b);
            match f {
                0 => b.q_x0.iter_mut().for_each(|v| *v = 0),
                1 => b.q_w[0].iter_mut().for_each(|v| *v = 0),
                _ => {}
            }
            rebuild(&mut b, (f == 2).then_some((0, 127)));
            assert_ne!(b.output(), w.output(), "{what}: the lie changes the output");
            proofs += refused(prove_unchecked(&b), &public, &format!("{what}: the mark for a tensor that is not zero (b)")) as usize;
            if f == 2 {
                // the accumulators written as zero too: the requantization is content, the matmul is not
                let mut c = b.clone();
                c.acc[0].iter_mut().for_each(|v| *v = 0);
                proofs += refused(prove_unchecked(&c), &public, &format!("{what}: zero accumulators claimed (c)")) as usize;
            } else {
                let mut c = b.clone();
                if f == 0 {
                    c.x0_float.iter_mut().for_each(|v| *v = 0.0);
                } else {
                    c.w_float[0].iter_mut().for_each(|v| *v = 0.0);
                }
                let p = prove_unchecked(&c).expect("an honest proof of another statement");
                proof::verify(&p, &c.public_inputs()).expect("control: it verifies for the zeroed input / model");
                proofs += refused(Ok(p), &public, &format!("{what}: a proof for the zeroed tensor (c)")) as usize;
            }
        }
    }
    println!("{tried} rewritten statements refused; {proofs} forged proofs reached the verifier and were refused");
    assert!(proofs >= 4, "too few forgeries reached the verifier: {proofs}");
}

/// `ko = 127` on a layer whose input or weights are all zero but which has a BIAS (or a skip connection): the accumulators are not
/// zero any more, and the mark must not be accepted for them (the output would be forced to zero).
#[test]
fn the_requantization_mark_is_refused_when_a_bias_or_a_skip_makes_the_accumulator_non_zero() {
    use Activation::*;
    let mut reached = 0;
    for bits in [BITS_NARROW, BITS_WIDE] {
        // zero weights + bias; zero input + bias; zero weights + skip from the input
        let mut a = Net::new(2, &[4, 4, 3], &[None, None], &[true, false], &[NO, NO], 61);
        a.w[0].iter_mut().for_each(|v| *v = 0.0);
        let mut b = Net::new(2, &[4, 4, 3], &[Relu, None], &[true, false], &[NO, NO], 62);
        b.x.iter_mut().for_each(|v| *v = 0.0);
        let mut c = Net::new(2, &[4, 4, 3], &[None, None], &[false, false], &[Some(-1), NO], 63);
        c.w[0].iter_mut().for_each(|v| *v = 0.0);
        for (name, net) in [("zero weights + bias", &a), ("zero input + bias", &b), ("zero weights + skip", &c)] {
            let what = format!("{name}, {bits} bits");
            let w = proven(net, Dtype::F32, bits, &what);
            assert!(w.specs[0].ko < 41 && w.acc[0].iter().any(|&v| v != 0), "{what}: the accumulators are not zero");
            let public = w.public_inputs();
            // the statement alone
            let mut p = prove_witness(&w).unwrap();
            p.specs[0].ko = 127;
            assert!(proof::verify(&p, &public).is_err(), "SOUNDNESS BUG: {what}: ko = 127 accepted");
            // the liar's witness: ko = 127, outputs zero, the rest honest; with the true accumulators, and with zero accumulators
            let mut liar = w.clone();
            rebuild(&mut liar, Some((0, 127)));
            assert!(liar.out[0].iter().all(|&v| v == 0));
            reached += refused(prove_unchecked(&liar), &public, &format!("{what}: ko = 127 with the true accumulators")) as usize;
            let mut liar2 = liar.clone();
            liar2.acc[0].iter_mut().for_each(|v| *v = 0);
            reached += refused(prove_unchecked(&liar2), &public, &format!("{what}: ko = 127 with zero accumulators")) as usize;
            // and with the bias dropped from the witness as well
            if w.specs[0].bias {
                let mut liar3 = liar2.clone();
                liar3.b_q[0].iter_mut().for_each(|v| *v = 0);
                reached += refused(prove_unchecked(&liar3), &public, &format!("{what}: ko = 127, no bias added")) as usize;
            }
        }
    }
    println!("{reached} forged proofs reached the verifier");
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// Limits (current behaviour)
// ---------------------------------------------------------------------------------------------------------------------------------------

/// FINDING (info, limit; not new): a tensor of tiny NON-zero floats (largest below `127 * 2^-127`) has the capped exponent 127 on the
/// device and in `pot_exponent`, which is the mark. It was not provable before and is not now (the zero mode needs every float to be
/// zero). What the change adds: the device and its host now count such a tensor as exponent 0 in the chain while they quantize it at
/// `2^127` (before, 127 was a true exponent of it), so the `output_exponent` of such a run is 127 off. Refused by prover and verifier.
#[test]
fn finding_tiny_non_zero_tensors_carry_the_mark_and_are_refused() {
    let tiny = 2f32.powi(-125);
    assert_eq!(pot_exponent(tiny), 127);
    let x = vec![1.0f32, -0.5, 0.25, 1.0];
    let w0 = vec![tiny, -tiny, tiny, tiny];
    let honest = NetworkWitness::simulate_full(2, &[2, 2], &[Activation::None], &x, &[w0.clone()], Dtype::F32, BITS_NARROW, &[vec![0.5, 0.25]], &[NO]).unwrap();
    assert_eq!(honest.specs[0].kw, 127);
    assert!(honest.q_w[0].iter().all(|&q| q.abs() == 4), "the device's values: tiny * 2^127 = 4, not 0");
    // the chain says 0 for the weights although they were quantized at 2^127: the accumulator is NOT at the exponent `acc_exponent`
    assert_eq!(acc_exponent(&honest.specs, 0), honest.specs[0].kx as i64);
    assert!(honest.check().is_err());
    assert!(prove_witness(&honest).is_err());
    assert!(prove_unchecked(&honest).is_err());
    // the verifier's side cannot even commit to such a model
    let layer = Layer { in_features: 2, out_features: 2, activation: Activation::None, bias: true, skip_from: NO, geo: Default::default(), input_from: Option::None };
    assert!(ModelCommitment::from_floats_full(Dtype::F32, vec![layer], &[w0.clone()], &[vec![0.5, 0.25]], BITS_NARROW).is_err());
    // bf16 rounds nothing of this size to zero either (2^-125 is a bf16 value)
    let bf = NetworkWitness::simulate_full(2, &[2, 2], &[Activation::None], &x, &[w0], Dtype::Bf16, BITS_NARROW, &[vec![0.5, 0.25]], &[NO]).unwrap();
    assert!(bf.check().is_err());
}

/// Z1, FIXED: a skip connection that adds a tensor the statement marks as all zero has the shift 0 (`source_is_zero`): `0 * 2^d` is the
/// same for every `d`. Before, its shift was held to `0 ..= 20` like any other, and a network that is proven for an ordinary input
/// (`d = 12` here) was refused for the blank input (`d = 21`: the chain of the blank input has no `kx` to subtract).
#[test]
fn a_skip_from_an_all_zero_source_has_the_shift_zero() {
    use Activation::*;
    let mut seen = 0;
    for j in 0..24 {
        let mut net = Net::new(2, &[4, 4, 4], &[None, None], &[true, false], &[NO, Some(-1)], 71);
        net.w[1].iter_mut().for_each(|v| *v *= 2f32.powi(-j));
        let ordinary = net.witness(Dtype::F32, BITS_NARROW);
        let mut blank = net.clone();
        blank.x.iter_mut().for_each(|v| *v = 0.0);
        // the blank input is a supported execution whatever the exponents are, and the shift of its skip connection is 0
        let w = blank.witness(Dtype::F32, BITS_NARROW).unwrap_or_else(|e| panic!("weights 2^-{j}: the blank input is refused: {e}"));
        assert!(source_is_zero(&w.specs, -1));
        assert_eq!(skip_shift(&w.specs, 1), Some(0));
        if j % 6 == 0 || ordinary.is_err() {
            let proof = prove_witness(&w).unwrap();
            proof::verify(&proof, &w.public_inputs()).unwrap();
            let mut forged = proof.clone();
            forged.bump_output(0, 1);
            assert!(proof::verify(&forged, &w.public_inputs()).is_err());
        }
        // the ordinary input keeps its rule: a shift outside 0 ..= 20 is refused
        match &ordinary {
            Ok(o) => assert!((0..=20).contains(&skip_shift(&o.specs, 1).unwrap())),
            Err(e) => {
                assert!(e.to_string().contains("would be shifted by"), "{e}");
                seen += 1;
            }
        }
    }
    assert!(seen > 0, "no network whose ordinary input is refused for its shift: the test does not show the difference");
    // a layer as the source: all zero by its mark under an activation that keeps 0 (tanh), not under a sigmoid (1/2: a real tensor)
    for (act, zero) in [(Tanh, true), (Relu, true), (Gelu, true), (Sigmoid, false)] {
        let mut net = Net::new(2, &[4, 4, 4, 4], &[act, None, None], &[false, false, false], &[NO, NO, Some(0)], 72);
        net.x.iter_mut().for_each(|v| *v = 0.0);
        net.w[2].iter_mut().for_each(|v| *v *= 2f32.powi(-20));
        match net.witness(Dtype::F32, BITS_NARROW) {
            Ok(w) => {
                assert_eq!((source_is_zero(&w.specs, 0), skip_shift(&w.specs, 2) == Some(0)), (zero, zero), "{act:?}");
                proof::verify(&prove_witness(&w).unwrap(), &w.public_inputs()).unwrap();
            }
            Err(e) => assert!(!zero && e.to_string().contains("would be shifted by"), "{act:?}: {e}"),
        }
    }
}

/// A statement cannot claim the mark of a source to get the shift 0 for a source that is not zero: the mark is proven. The honest
/// proof of an ordinary input, its statement rewritten to the blank input's exponent, is refused.
#[test]
fn the_mark_of_a_source_cannot_be_claimed_for_the_shift() {
    use Activation::*;
    let net = Net::new(2, &[4, 4, 4], &[None, None], &[true, false], &[NO, Some(-1)], 71);
    let w = net.witness(Dtype::F32, BITS_NARROW).unwrap();
    let public = w.public_inputs();
    let proof = prove_witness(&w).unwrap();
    proof::verify(&proof, &public).unwrap();
    let mut claimed = proof.clone();
    claimed.specs.iter_mut().for_each(|s| s.kx = 127);
    assert!(source_is_zero(&claimed.specs, -1));
    assert!(proof::verify(&claimed, &public).is_err(), "SOUNDNESS: the mark of the input was claimed for an input that is not zero");
    // and a witness that lies the same way has no proof that verifies
    let mut liar = w.clone();
    liar.specs.iter_mut().for_each(|s| s.kx = 127);
    if let Ok(p) = prove_unchecked(&liar) {
        assert!(proof::verify(&p, &public).is_err(), "SOUNDNESS: a proof with the claimed mark verifies");
    }
}

/// Z2, FIXED (2026-12-15): after an all-zero input the bias of the first layer was quantized at `2^kw` alone (the input counted as the
/// exponent 0). With weights of magnitude 100 (`kw = 0`) the unit of the bias was 1: a bias of 0.4 was proven as 0 and the proven
/// output of the blank input was all zero, where the network's own answer is 0.4. Now an all-zero input has the nominal exponent of
/// an ordinary input of the range [-1, 1) (7, or 10 with 10-bit activations), and the bias is what it is for such an input.
#[test]
fn the_bias_after_an_all_zero_input_has_the_precision_of_an_ordinary_input() {
    let (m, k, n) = (2usize, 4usize, 3usize);
    let mut w0 = floats(k * n, 81, -100.0, 100.0);
    w0[0] = 100.0;
    let b = vec![0.4f32, -0.4, 0.3];
    for (bits, want) in [(BITS_NARROW, vec![51, -51, 38]), (BITS_WIDE, vec![410, -410, 307])] {
        let run = |x: &[f32]| NetworkWitness::simulate_full(m, &[k, n], &[Activation::None], x, &[w0.clone()], Dtype::F32, bits, &[b.clone()], &[NO]).unwrap();
        let blank = run(&vec![0.0; m * k]);
        assert_eq!((blank.specs[0].kx, blank.specs[0].kw), (127, 0));
        assert_eq!(acc_exponent(&blank.specs, 0), bits as i64);
        assert_eq!(blank.b_q[0], want, "{bits} bits: RNE(b * 2^bits)");
        assert!(blank.acc[0].chunks(n).all(|row| row == want), "the accumulators of a blank input are the bias");
        assert!(blank.output().iter().all(|&v| v != 0));
        check_against_definition(&blank, "blank input, weights of 100");
        let proof = prove_witness(&blank).unwrap();
        proof::verify(&proof, &blank.public_inputs()).unwrap();
        let mut forged = proof.clone();
        forged.bump_output(0, 1);
        assert!(proof::verify(&forged, &blank.public_inputs()).is_err());
        // the same bias for an ordinary input of the range [-1, 1)
        let ordinary = run(&floats(m * k, 82, -1.0, 1.0));
        assert_eq!((ordinary.specs[0].kx, ordinary.specs[0].kw), (bits as i32, 0));
        assert_eq!(ordinary.b_q[0], want);
    }
}

/// Z3 (it was refused between rounds 10 and 13): a statement that the OLD rule proved and the rule of the zero tensors refused. Layer 0 has non-zero input and weights and
/// accumulators that cancel (`ko = 127` alone); layer 1 adds the input of the network. With weights of magnitude 2^54 and 2^66 the old
/// chain gave `d = kw0 + 127 + kw1 = 19`; the rule of round 10 gave `d = kw0 + kw1 = -108`, and with the nominal exponent of an
/// all-zero layer (2026-12-15: its output has the exponent 7, not `kx + kw0`) it is `d = 7 + kw1 - kx = -59`. (Such weights are not a network anyone runs; the
/// case shows that "only statements with a zero tensor change, and they only gain" is not exact: the mark used to stand for +127.)
#[test]
fn a_statement_of_the_old_rule_with_a_negative_shift_is_proven_by_rounding() {
    let x = vec![1.0f32, -1.0];
    let w0 = vec![2f32.powi(54); 4]; // [2, 2]: both outputs are (1 - 1) * 2^54 = 0
    let w1 = vec![2f32.powi(66), 2f32.powi(65), -(2f32.powi(66)), 2f32.powi(64)];
    let acts = [Activation::None, Activation::None];
    // without the skip connection: fine, and the exponents are what the comment says
    let plain = NetworkWitness::simulate_full(1, &[2, 2, 2], &acts, &x, &[w0.clone(), w1.clone()], Dtype::F32, BITS_NARROW, &[], &[NO, NO]).unwrap();
    let s = &plain.specs;
    assert_eq!((s[0].kx, s[0].kw, s[0].ko, s[1].kw), (6, -48, 127, -60));
    let old_d = (s[0].kx + s[0].kw + s[0].ko + s[1].kw - s[0].kx) as i64;
    assert_eq!(old_d, 19, "the old chain: a supported shift");
    // Since round 13 a negative shift is a rounding, so the statement has a proof again: the added activations, 59 bits finer than
    // the accumulator, round to 0 (the shift of the rounding is capped at 11 bits, where every activation rounds to 0).
    let w = NetworkWitness::simulate_full(1, &[2, 2, 2], &acts, &x, &[w0, w1], Dtype::F32, BITS_NARROW, &[], &[NO, Some(-1)]).unwrap();
    assert_eq!(skip_shift(&w.specs, 1), Some(-59));
    assert_eq!(w.acc[1], vec![0, 0], "0 @ w + RNE(a / 2^11) = 0");
    proof::verify(&prove_witness(&w).unwrap(), &w.public_inputs()).unwrap();
}

/// 2026-12-16: an all-zero tensor of activations counts as the largest exponent, up to the bits of the activations, at which the bias
/// of the layer that reads it fits. With the bits alone (the rule of the day before) a blank batch of a model with a large bias was
/// refused where its ordinary batches ran: the case seen on the device, inputs up to 2 and a bias of 250.5 with 10-bit activations.
/// Here that case and larger biases, on the first layer and behind an all-zero layer: each is proven, the bias is the rounding at the
/// exponent the definition gives, the commitment of the model carries the exponents, and the verifier takes them from there.
#[test]
fn a_blank_batch_is_not_refused_for_a_large_bias() {
    use Activation::*;
    for bits in [BITS_NARROW, BITS_WIDE] {
        for (largest, kw_scale) in [(250.5f32, 1.0f32), (4000.0, 1.0), (1.0e6, 1.0), (3.0e9, 1.0), (250.5, 1.0 / 64.0), (0.75, 4096.0)] {
            // a bias on the first layer; and only on the third, behind two layers that are all zero for a blank input
            for (bias, acts) in [([true, false, false], [Relu, Tanh, None]), ([false, false, true], [Relu, Tanh, None]), ([true, true, true], [None, Gelu, None])] {
                let what = format!("{bits} bits, bias up to {largest}, weights x {kw_scale}, bias on {bias:?}");
                let mut net = Net::new(2, &[4, 4, 4, 3], &acts, &bias, &[NO, NO, NO], 91);
                net.w.iter_mut().for_each(|w| w.iter_mut().for_each(|v| *v *= kw_scale));
                net.b.iter_mut().filter(|b| !b.is_empty()).for_each(|b| {
                    b.iter_mut().for_each(|v| *v *= largest);
                    b[0] = -largest;
                });
                // the ordinary input of this model: up to 2 in magnitude
                net.x.iter_mut().for_each(|v| *v *= 2.0);
                let ordinary = net.witness(Dtype::F32, bits);
                net.x.iter_mut().for_each(|v| *v = 0.0);
                let w = proven(&net, Dtype::F32, bits, &what);
                assert_eq!(w.specs[0].kx, 127, "{what}");
                // the exponents are the model's: the same for the ordinary input (where they are not used), and in the commitment
                let public = w.public_inputs();
                let zins: Vec<i32> = w.specs.iter().map(|s| s.zin).collect();
                assert_eq!((0..3).map(|l| public.model.zero_exponent(l)).collect::<Vec<_>>(), zins, "{what}: the commitment");
                if let Ok(o) = &ordinary {
                    assert_eq!(o.specs.iter().map(|s| s.zin).collect::<Vec<_>>(), zins, "{what}: the exponents do not depend on the input");
                    assert_eq!(o.public_inputs().model.id(), public.model.id(), "{what}: one model, one commitment");
                }
                // a bias at the bits of the activations would not fit: the exponent is lower exactly then
                for l in (0..3).filter(|&l| bias[l]) {
                    let fits = |z: i64| net.b[l].iter().all(|&b| rne_ref(b, z + chain_ref(w.specs[l].kw)).abs() < 1 << 23);
                    let z = zins[l] as i64;
                    assert!(fits(z), "{what}: layer {l}");
                    assert!(z == bits as i64 || !fits(z + 1), "{what}: layer {l}: {z} is not the largest exponent");
                }
                // the statement is like any other: another output, and another exponent of the zero tensors, are refused
                let proof = prove_witness(&w).unwrap();
                let mut forged = proof.clone();
                forged.bump_output(0, 1);
                assert!(proof::verify(&forged, &public).is_err(), "{what}: a forged output verifies");
                for l in 0..3 {
                    for dz in [-1, 1] {
                        let mut other = proof.clone();
                        other.specs[l].zin += dz;
                        assert!(proof::verify(&other, &public).is_err(), "{what}: the exponent of layer {l} moved by {dz} verifies");
                        // a prover that works with another exponent has no proof for this model either
                        let mut liar = w.clone();
                        liar.specs[l].zin += dz;
                        if let Ok(p) = prove_unchecked(&liar) {
                            assert!(proof::verify(&p, &public).is_err(), "SOUNDNESS: {what}: a proof with the exponent of layer {l} moved by {dz} verifies");
                        }
                    }
                }
                // and a commitment with other exponents is another model: another id, and the honest proof is not a proof of it
                let mut other_model = public.clone();
                other_model.model.zero_exponents = zins.iter().map(|z| z - 1).collect();
                assert_ne!(other_model.model.id(), public.model.id(), "{what}");
                assert!(proof::verify(&proof, &other_model).is_err(), "{what}: verified against a commitment with other exponents");
                let json = public.model.to_json();
                assert_eq!(ModelCommitment::from_json(&json).unwrap().id(), public.model.id(), "{what}: the commitment through JSON");
                assert_eq!(json.contains("zero_exponents"), zins.iter().any(|&z| z != bits as i32), "{what}: written only when it says something");
            }
        }
    }
}


/// Zero accumulators under a sigmoid or a softmax do NOT give an all-zero tensor (sigmoid(0) is a half, a softmax of zeros is
/// uniform): the next layer reads values at the fixed exponent, the bits of the activations, like after any other input. So a bias
/// of the next layer that does not fit at that exponent is refused there, although the layer's own exponent of a zero input tensor
/// (`zin`, which the commitment carries) is lower and would hold it. After a tanh or a ReLU, which keep the zero, it is used.
/// (Found by the mutation run of 2026-12-16: no test told the two apart.)
#[test]
fn zero_accumulators_under_a_sigmoid_or_a_softmax_are_not_a_zero_tensor() {
    use Activation::*;
    for bits in [BITS_NARROW, BITS_WIDE] {
        for (act, keeps_zero) in [(Sigmoid, false), (Softmax, false), (Tanh, true), (Relu, true), (None, true), (Gelu, true)] {
            let what = format!("{bits} bits, {act:?}");
            let mut net = Net::new(2, &[4, 4, 3], &[act, None], &[false, true], &[NO, NO], 95);
            net.b[1] = vec![4000.0, -3000.0, 2500.0]; // too large at the bits of the activations
            net.x.iter_mut().for_each(|v| *v = 0.0);
            let w = net.witness(Dtype::F32, bits);
            if keeps_zero {
                let w = w.unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(w.specs[0].ko == 127 && (w.specs[1].zin as u32) < bits, "{what}");
                assert_eq!(acc_exponent(&w.specs, 1), w.specs[1].zin as i64 + w.specs[1].kw as i64, "{what}: the layer's exponent of a zero input");
                proven(&net, Dtype::F32, bits, &what);
            } else {
                let e = w.err().unwrap_or_else(|| panic!("{what}: a bias that does not fit behind non-zero activations has a witness")).to_string();
                assert!(e.contains("bias"), "{what}: {e}");
                // with a bias that fits at the bits of the activations the same network is proven, at that exponent
                net.b[1] = vec![0.5, -0.25, 0.125];
                let w = proven(&net, Dtype::F32, bits, &what);
                assert_eq!(acc_exponent(&w.specs, 1), bits as i64 + w.specs[1].kw as i64, "{what}");
                assert!(w.out[0].iter().all(|&v| v != 0), "{what}: the activations are not zero");
                // and the chain of a statement does not take the next layer's exponent of a ZERO input for them, whatever it is
                // (here: a statement in which layer 1 has a lower one, as a model with a large bias there would)
                let mut lower = w.specs.clone();
                lower[1].bias = true;
                lower[1].zin = bits as i32 - 5;
                assert_eq!(lower[0].ko, 127, "{what}: the accumulators of layer 0 are zero");
                assert_eq!(exponents(&lower)[0].1, bits as i64, "{what}: the exponent of the activations after layer 0");
                assert_eq!(acc_exponent(&lower, 1), bits as i64 + lower[1].kw as i64, "{what}: the exponent of the accumulator of layer 1");
            }
        }
    }
}

/// The exponent of an all-zero input tensor has a range: at most the bits of the activations, at most 64 below them, and exactly
/// the bits for a layer without a bias. A commitment with a value outside it (a statement with the same value agrees with it) is
/// not a model a proof can be about: without the range, a layer without a bias could be given any exponent for a blank input, and
/// with it any shift of a skip connection that adds a source that is not zero.
#[test]
fn an_exponent_of_a_zero_tensor_outside_its_range_is_refused() {
    use Activation::*;
    for bits in [BITS_NARROW, BITS_WIDE] {
        let mut net = Net::new(2, &[4, 4, 3], &[Relu, None], &[true, false], &[NO, NO], 96);
        net.x.iter_mut().for_each(|v| *v = 0.0);
        let w = proven(&net, Dtype::F32, bits, "blank input");
        let public = w.public_inputs();
        let proof = prove_witness(&w).unwrap();
        assert!(public.model.zero_exponents.is_empty(), "the default everywhere");
        let b = bits as i32;
        // (layer, the exponent): above the bits; too far below; a layer without a bias with another exponent than the bits
        for (l, z) in [(0usize, b + 1), (0, b - 65), (0, i32::MIN), (0, i32::MAX), (1, b - 1), (1, b + 1), (1, 0)] {
            let mut model = public.clone();
            model.model.zero_exponents = vec![b, b];
            model.model.zero_exponents[l] = z;
            let mut stated = proof.clone();
            stated.specs[l].zin = z;
            assert!(proof::verify(&stated, &model).is_err(), "{bits} bits: layer {l} with the exponent {z} verifies");
            let mut liar = w.clone();
            liar.specs[l].zin = z;
            assert!(liar.check().is_err(), "{bits} bits: a witness with layer {l} at {z} passes its check");
            if let Ok(Ok(p)) = catch_unwind(AssertUnwindSafe(|| prove_unchecked(&liar))) {
                assert!(proof::verify(&p, &model).is_err(), "SOUNDNESS: {bits} bits: a proof with layer {l} at the exponent {z} verifies");
            }
        }
        // control: inside the range, for the layer with a bias, the commitment and the statement agree and it is another model
        let mut model = public.clone();
        model.model.zero_exponents = vec![b - 3, b];
        assert_ne!(model.model.id(), public.model.id());
        assert!(proof::verify(&proof, &model).is_err(), "the honest proof is not about the other model");
    }
}
