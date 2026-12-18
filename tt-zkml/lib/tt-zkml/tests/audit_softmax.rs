//! Independent review of the softmax (audit round 6, the change 06c227e..5cf21c8): tests written by the reviewer, not by the author of the feature
//! (A13 was adapted after its finding was fixed). Tests that read `TTZK_MUT` were run by the reviewer against mutated sources, where the forged
//! row must be ACCEPTED (the attack is real); without the variable they assert that the real code rejects it.
//! `cargo test --release -p tt-zkml --test audit_softmax -- --nocapture`

use stwo::core::fields::m31::BaseField;
use stwo::prover::backend::Column;
use stwo::prover::backend::simd::column::BaseColumn;

use tt_zkml::air::act::softmax_row;
use tt_zkml::air::act::tables::{SOFTMAX_E_MAX, SOFTMAX_E_MIN, SOFTMAX_TABLES};
use tt_zkml::air::kind::{tag_acc, tag_fhit, tag_hit, tag_pre, tag_w, tag_x};
use tt_zkml::air::spec::*;
use tt_zkml::air::trace::{HOOK, softmax_columns};
use tt_zkml::air::{Kind, SmCols};
use tt_zkml::device::{Dtype, Layer};
use tt_zkml::proof::{self, ModelCommitment, Proof, ProveError, VerifyingKey, prove_unchecked, prove_witness};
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

fn net(m: usize, dims: &[usize], acts: &[Activation], seed: u32) -> NetworkWitness {
    let x = floats(m * dims[0], seed, -2.0, 2.0);
    let w: Vec<Vec<f32>> = (0..dims.len() - 1).map(|l| floats(dims[l] * dims[l + 1], seed + 1 + l as u32, -1.0, 1.0)).collect();
    NetworkWitness::simulate_with(m, dims, acts, &x, &w, Dtype::F32).unwrap()
}

fn set_hook(f: impl Fn(&Kind, &mut Vec<BaseColumn>) + 'static) {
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

fn assert_accepted(forged: Result<Proof, ProveError>, public: &PublicInputs, what: &str) {
    clear_hook();
    proof::verify(&forged.unwrap_or_else(|e| panic!("{what}: {e}")), public).unwrap_or_else(|e| panic!("{what}: {e}"));
}

/// Honest recomputation of the layers from `from` on (as a prover that cheats in one place only).
fn recompute_from(w: &mut NetworkWitness, from: usize) {
    for l in from..w.specs.len() {
        let s = w.specs[l];
        let acc = matmul(s.m, s.k, s.n, w.x(l), &w.q_w[l]);
        w.specs[l].ko = choose_ko(&acc);
        let e = exponents(&w.specs)[l].0;
        let spec = w.specs[l];
        w.pre[l] = acc.iter().map(|&a| activate(a, &spec)).collect();
        w.out[l] = spec.act.apply_layer(e, spec.n, &w.pre[l]);
        w.acc[l] = acc;
    }
}

/// A1: `softmax_row` against exact rational arithmetic on tables recomputed with mpmath (120 digits), by a script that shares no code with the
/// generator: 1664 rows (ties, dominant elements, N = 1, all equal, the extremes, N = 1024) at every table.
#[test]
fn a1_softmax_row_matches_exact_rationals() {
    let mut n = 0;
    for line in include_str!("data/softmax_cases.txt").lines() {
        let mut parts = line.split(';');
        let idx: usize = parts.next().unwrap().parse().unwrap();
        let r: Vec<i32> = parts.next().unwrap().split(',').map(|v| v.parse().unwrap()).collect();
        let want: Vec<i32> = parts.next().unwrap().split(',').map(|v| v.parse().unwrap()).collect();
        assert_eq!(softmax_row(idx, &r).unwrap(), want, "table {idx} row {r:?}");
        // and the honest columns are the same outputs
        let c = SmCols::new(r.len());
        let cols = softmax_columns(&c, idx, &r, None).unwrap();
        for (j, o) in want.iter().enumerate() {
            assert_eq!(cols[c.feature(j).out], BaseField::from(*o));
        }
        n += 1;
    }
    assert_eq!(n, 1664);
    assert_eq!((SOFTMAX_E_MIN, SOFTMAX_E_MAX, SOFTMAX_TABLES.len()), (-4, 21, 26));
}

/// A2: wide and degenerate shapes prove and verify: 1024 classes (the limit) at batch 1, 3 and inside the network, twice in a row; one class; a
/// batch that is not a power of two and above 16.
#[test]
fn a2_wide_and_degenerate_softmax_layers_verify() {
    use Activation::*;
    for (m, dims, acts) in [
        (1usize, vec![4usize, 1024], vec![Softmax]),
        (3, vec![8, 1024], vec![Softmax]),
        (2, vec![4, 1024, 3], vec![Softmax, None]),
        (1, vec![2, 1024, 1024], vec![Softmax, Softmax]),
        (1, vec![3, 1], vec![Softmax]),
        (17, vec![3, 1, 2], vec![Softmax, None]),
        (33, vec![3, 2, 1], vec![Softmax, Softmax]),
    ] {
        let w = net(m, &dims, &acts, 21);
        w.check().unwrap();
        let t = std::time::Instant::now();
        let proof = prove_witness(&w).unwrap();
        let proving = t.elapsed();
        let t = std::time::Instant::now();
        let public = w.public_inputs();
        proof::verify(&proof, &public).unwrap();
        let key = VerifyingKey::new(&public.model, m).unwrap();
        proof::verify_with_key(&proof, &key, &public.input).unwrap();
        println!("m {m} dims {dims:?}: proof {} bytes, proving {proving:?}, verifying twice {:?}", proof.bytes.len(), t.elapsed());
        // one probability off by one, the rest honest
        let l = acts.iter().position(|a| *a == Softmax).unwrap();
        let mut forged = w.clone();
        let j = forged.out[l].len() / 2;
        forged.out[l][j] += if forged.out[l][j] < 127 { 1 } else { -1 };
        recompute_from(&mut forged, l + 1);
        assert_rejected(prove_unchecked(&forged), &public, "a wrong probability of a wide softmax");
    }
}

/// A3: the padding rows of a softmax component are free cells: a padding row may hold the softmax of any values (also values outside the int8
/// range). That is accepted, and harmless: the row consumes and yields nothing. A padding row that is NOT a softmax row is still rejected.
#[test]
fn a3_padding_rows_are_free_and_harmless() {
    let honest = net(5, &[7, 6], &[Activation::Softmax], 81);
    let public = honest.public_inputs();
    let e = Activation::Softmax.table_index(exponents(&honest.specs)[0].0);
    let c = SmCols::new(6);
    // another softmax row in a padding row
    let other = [5, -9, 127, 0, 126, -127];
    let row = softmax_columns(&c, e, &other, None).unwrap();
    set_hook(move |kind, cols| {
        if let Kind::Softmax { .. } = kind {
            for (i, v) in row.iter().enumerate() {
                cols[i].set(6, *v);
            }
        }
    });
    assert_accepted(prove_unchecked(&honest), &public, "a padding row with the softmax of other values");
    // values far outside the int8 range (mx and every r_j shifted by the same field element)
    let cc = c.clone();
    set_hook(move |kind, cols| {
        if let Kind::Softmax { .. } = kind {
            let shift = BaseField::from(1_000_000_007u32);
            let v = cols[cc.mx].at(7) + shift;
            cols[cc.mx].set(7, v);
            for j in 0..6 {
                let v = cols[cc.feature(j).r].at(7) + shift;
                cols[cc.feature(j).r].set(7, v);
            }
        }
    });
    assert_accepted(prove_unchecked(&honest), &public, "a padding row of values outside the int8 range");
    // the same two edits on a REAL row are rejected
    let row = softmax_columns(&c, e, &other, None).unwrap();
    set_hook(move |kind, cols| {
        if let Kind::Softmax { .. } = kind {
            for (i, v) in row.iter().enumerate() {
                cols[i].set(2, *v);
            }
        }
    });
    assert_rejected(prove_unchecked(&honest), &public, "a real row with the softmax of other values");
    let cc = c.clone();
    set_hook(move |kind, cols| {
        if let Kind::Softmax { .. } = kind {
            let shift = BaseField::from(1_000_000_007u32);
            let v = cols[cc.mx].at(2) + shift;
            cols[cc.mx].set(2, v);
            for j in 0..6 {
                let v = cols[cc.feature(j).r].at(2) + shift;
                cols[cc.feature(j).r].set(2, v);
            }
        }
    });
    assert_rejected(prove_unchecked(&honest), &public, "a real row of shifted values");
    // a padding row whose outputs are not the softmax of its values
    let wrong = softmax_columns(&c, e, &other, Some(&[1, 1, 100, 1, 20, 5])).unwrap();
    set_hook(move |kind, cols| {
        if let Kind::Softmax { .. } = kind {
            for (i, v) in wrong.iter().enumerate() {
                cols[i].set(6, *v);
            }
        }
    });
    assert_rejected(prove_unchecked(&honest), &public, "a padding row that is not a softmax row");
}

/// A network whose softmax rows have a tie at the maximum (features 0 and 1 are equal and the largest).
fn tie_network() -> NetworkWitness {
    let w = NetworkWitness::simulate_with(2, &[2, 4], &[Activation::Softmax], &[1.0, 1.0, 0.5, 0.25], &[vec![1.0, 1.0, 0.25, -0.5, 1.0, 1.0, 0.5, 0.125]], Dtype::F32).unwrap();
    for row in w.pre[0].chunks(4) {
        assert!(row[0] == row[1] && row[0] > row[2] && row[0] > row[3], "{row:?}");
    }
    w
}

/// A4: ties. The selector may mark either of the tied maxima (same output); it cannot mark an element that is not a maximum, mark none, or mark
/// two; non-bit selectors summing to one (2 and -1 on the tie) are rejected by the bit check. With the mutant `S1` (bit check removed) that last
/// row is accepted, and the public output is still the honest one: the bit check is redundant for the statement.
#[test]
fn a4_ties_and_selectors() {
    let honest = tie_network();
    let public = honest.public_inputs();
    proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
    let c = SmCols::new(4);
    let z = |j: usize| c.feature(j).z;
    let edit = |values: [(usize, i64); 2]| {
        set_hook(move |kind, cols| {
            if let Kind::Softmax { .. } = kind {
                for (col, v) in values {
                    cols[col].set(0, BaseField::from(v.rem_euclid((1i64 << 31) - 1) as u32));
                }
            }
        });
        prove_unchecked(&tie_network())
    };
    assert_accepted(edit([(z(0), 0), (z(1), 1)]), &public, "the other maximum of a tie marked");
    assert_rejected(edit([(z(0), 0), (z(2), 1)]), &public, "an element that is not the largest marked");
    assert_rejected(edit([(z(0), 0), (z(1), 0)]), &public, "no element marked");
    assert_rejected(edit([(z(0), 1), (z(1), 1)]), &public, "two elements marked");
    let mutant = std::env::var("TTZK_MUT").unwrap_or_default();
    if mutant == "S1" {
        assert_accepted(edit([(z(0), 2), (z(1), -1)]), &public, "(mutant S1) selectors 2 and -1 on a tie: accepted, with the honest output");
        assert_rejected(edit([(z(0), 2), (z(2), -1)]), &public, "(mutant S1) a non-zero selector on a non-maximum");
    } else {
        assert_rejected(edit([(z(0), 2), (z(1), -1)]), &public, "selectors 2 and -1 on a tie");
    }
}

/// A5: more than 1024 softmax features are refused by every entry point of the verifier, without a panic.
#[test]
fn a5_too_many_features_are_refused() {
    let honest = net(2, &[3, 4], &[Activation::Softmax], 5);
    let public = honest.public_inputs();
    let proof = prove_witness(&honest).unwrap();
    for n in [1025u32, 2048, 4096, 1 << 20] {
        let mut model = public.model.clone();
        model.layers[0].out_features = n;
        assert!(VerifyingKey::new(&model, 2).is_err());
        assert!(VerifyingKey::new(&model, 1).is_err());
        let mut forged = proof.clone();
        forged.specs[0].n = n as usize;
        forged.output = vec![0.0; 2 * n as usize];
        let inputs = PublicInputs { model: model.clone(), input: public.input.clone() };
        assert!(proof::verify(&forged, &inputs).is_err());
        assert!(proof::verify(&proof, &inputs).is_err());
        assert!(proof::verify(&forged, &public).is_err());
        if n <= 4096 {
            assert!(ModelCommitment::from_floats(Dtype::F32, vec![Layer { in_features: 3, out_features: n, activation: Activation::Softmax, bias: false, skip_from: Option::None, geo: Default::default(), input_from: Option::None }], &[vec![0.5; 3 * n as usize]]).is_err());
        }
    }
    // (the limit is on the softmax layer's own features: a wide layer in front of a softmax is fine for `validate`)
    assert!(validate(&[LayerSpec { m: 1, k: 2, n: 1025, act: Activation::None, ko: -1, kw: 0, kx: 0, bits: 7, bias: false, skip_from: Option::None, input_from: Option::None, zin: 7, geo: Default::default(), wq: false }, LayerSpec { m: 1, k: 1025, n: 3, act: Activation::Softmax, ko: -1, kw: 0, kx: 0, bits: 7, bias: false, skip_from: Option::None, input_from: Option::None, zin: 7, geo: Default::default(), wq: false }]).is_ok());
}

/// A6: the exponents of a softmax layer (which select its table of exp) are pinned: no exponent of the statement can be moved, by editing the
/// proof's statement or by a prover who builds everything consistently with the moved exponent.
#[test]
fn a6_the_exponents_of_a_softmax_layer_are_pinned() {
    use Activation::*;
    for (dims, acts) in [(vec![6usize, 5], vec![Softmax]), (vec![6, 5, 4], vec![Softmax, Tanh]), (vec![6, 5, 4], vec![Softmax, Softmax]), (vec![6, 5, 4], vec![Sigmoid, Softmax])] {
        let honest = net(3, &dims, &acts, 31);
        let public = honest.public_inputs();
        let proof = prove_witness(&honest).unwrap();
        proof::verify(&proof, &public).unwrap();
        for l in 0..acts.len() {
            for d in [-2i32, -1, 1, 2] {
                for field in 0..3 {
                    let mut forged = proof.clone();
                    match field {
                        0 => forged.specs[l].ko += d,
                        1 => forged.specs[l].kw += d,
                        _ => forged.specs.iter_mut().for_each(|s| s.kx += d),
                    }
                    assert!(proof::verify(&forged, &public).is_err(), "{acts:?} layer {l} field {field} moved by {d}");
                    // the prover's side: the witness with the moved exponent, everything else derived from it honestly
                    let mut w = honest.clone();
                    match field {
                        0 => w.specs[l].ko += d,
                        1 => w.specs[l].kw += d,
                        _ => w.specs.iter_mut().for_each(|s| s.kx += d),
                    }
                    if validate(&w.specs).is_err() {
                        continue;
                    }
                    let spec = w.specs[l];
                    if field == 0 {
                        w.pre[l] = w.acc[l].iter().map(|&a| activate(a, &spec)).collect();
                    }
                    let e = exponents(&w.specs)[l].0;
                    w.out[l] = spec.act.apply_layer(e, spec.n, &w.pre[l]);
                    recompute_from(&mut w, l + 1);
                    assert_rejected(prove_unchecked(&w), &public, "a moved exponent of a softmax network");
                }
            }
        }
    }
}

/// A8: the tags of the tensor relation are distinct for every allowed number of layers: `tag_pre` collides with nothing.
#[test]
fn a8_tags_are_distinct() {
    let mut seen = std::collections::HashSet::new();
    for l in 0..=MAX_LAYERS {
        for t in [tag_x(l), tag_w(l), tag_acc(l), tag_hit(l), tag_pre(l), tag_fhit(l as u32)] {
            assert!(seen.insert(t), "tag {t} of layer {l} is used twice");
        }
    }
}

/// A9: two softmax layers share the table component at different exponent indices. The last layer computed entirely with the other layer's table
/// of exp (a complete, internally consistent softmax row), with the multiplicities of the table booked on the rows of that other exponent.
#[test]
fn a9_the_table_of_exp_of_another_softmax_layer() {
    let x: Vec<f32> = floats(3 * 6, 3, -40.0, 40.0);
    let w = vec![floats(6 * 5, 4, -1.0, 1.0), floats(5 * 4, 5, -0.02, 0.02)];
    let honest = NetworkWitness::simulate_with(3, &[6, 5, 4], &[Activation::Softmax, Activation::Softmax], &x, &w, Dtype::F32).unwrap();
    let public = honest.public_inputs();
    proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
    let exps = exponents(&honest.specs);
    let (i0, i1) = (Activation::Softmax.table_index(exps[0].0), Activation::Softmax.table_index(exps[1].0));
    assert_ne!(i0, i1, "{exps:?}");
    for other in [i0, i1 + 1, i1 - 1] {
        let mut forged = honest.clone();
        forged.out[1] = forged.pre[1].chunks(4).flat_map(|r| softmax_row(other, r).unwrap()).collect();
        if forged.out[1] == honest.out[1] {
            println!("table {other} gives the same outputs as table {i1}: skipped");
            continue;
        }
        let pre = forged.pre[1].clone();
        set_hook(move |kind, cols| {
            let c = SmCols::new(4);
            match kind {
                Kind::Softmax { layer: 1, .. } => {
                    for (i, r) in pre.chunks(4).enumerate() {
                        for (k, v) in softmax_columns(&c, other, r, None).unwrap().into_iter().enumerate() {
                            cols[k].set(i, v);
                        }
                    }
                }
                Kind::ActTable { aid: 7, .. } => {
                    for r in pre.chunks(4) {
                        let mx = *r.iter().max().unwrap();
                        for v in r {
                            let d = (mx - v) as usize;
                            let (own, alien) = (i1 * 255 + d, other * 255 + d);
                            let v = cols[0].at(own) - BaseField::from(1u32);
                            cols[0].set(own, v);
                            let v = cols[0].at(alien) + BaseField::from(1u32);
                            cols[0].set(alien, v);
                        }
                    }
                }
                _ => {}
            }
        });
        assert_rejected(prove_unchecked(&forged), &public, "a softmax with the table of exp of another exponent index");
    }
}

/// A10: the output exponent of a softmax (7) is what the next layer and the dequantized output use: the dequantized output of a network with a
/// softmax inside approximates the float network.
#[test]
fn a10_the_exponent_after_a_softmax() {
    let w = net(8, &[16, 8, 4], &[Activation::Softmax, Activation::None], 12);
    let exps = exponents(&w.specs);
    assert_eq!(exps[0].1, 7);
    assert_eq!(exps[1].0, 7 + w.specs[1].kw as i64 + w.specs[1].ko as i64);
    let proof = prove_witness(&w).unwrap();
    let got = proof.output.clone();
    // the float network
    let (s0, s1) = (w.specs[0], w.specs[1]);
    let mut want = Vec::new();
    for i in 0..8 {
        let mut y = vec![0f64; s0.n];
        for k in 0..s0.k {
            for j in 0..s0.n {
                y[j] += w.x0_float[i * s0.k + k] as f64 * w.w_float[0][k * s0.n + j] as f64;
            }
        }
        let top = y.iter().cloned().fold(f64::MIN, f64::max);
        let z: f64 = y.iter().map(|v| (v - top).exp()).sum();
        let p: Vec<f64> = y.iter().map(|v| (v - top).exp() / z).collect();
        for j in 0..s1.n {
            want.push((0..s1.k).map(|k| p[k] * w.w_float[1][k * s1.n + j] as f64).sum::<f64>());
        }
    }
    let scale = want.iter().fold(0f64, |a, v| a.max(v.abs()));
    let worst = got.iter().zip(&want).fold(0f64, |a, (g, w)| a.max((*g as f64 - w).abs()));
    println!("softmax inside: largest output {scale}, worst error {worst}");
    assert!(worst <= 0.25 * scale, "worst error {worst}, largest output {scale}");
}

/// A11: the clamp. A row with a dominant element (quotient 128): the output 127 needs the clamp bit; no other output or bit is accepted there, and
/// the bit cannot be set where the quotient is not 128.
#[test]
fn a11_the_clamp() {
    let honest = NetworkWitness::simulate_with(2, &[2, 3], &[Activation::Softmax], &[4.0, 0.0, 0.0, 4.0], &[vec![4.0, -4.0, 0.0, -4.0, 4.0, 0.0]], Dtype::F32).unwrap();
    let public = honest.public_inputs();
    proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
    let n = 3;
    let c = SmCols::new(n);
    let e = Activation::Softmax.table_index(exponents(&honest.specs)[0].0);
    let (row, j) = (0..2).flat_map(|i| (0..n).map(move |j| (i, j))).find(|&(i, j)| softmax_columns(&SmCols::new(3), e, &honest.pre[0][i * n..(i + 1) * n], None).unwrap()[SmCols::new(3).feature(j).c] == BaseField::from(1u32)).expect("a clamped quotient");
    let small = (0..n).find(|&k| honest.out[0][row * n + k] < 100).unwrap();
    let p = (1i64 << 31) - 1;
    let s_val = softmax_columns(&c, e, &honest.pre[0][row * n..(row + 1) * n], None).unwrap()[c.s].0 as i64;
    let e_val = |k: usize| softmax_columns(&SmCols::new(3), e, &honest.pre[0][row * n..(row + 1) * n], None).unwrap()[SmCols::new(3).feature(k).e].0 as i64;
    // (feature, out, c): the remainder limbs are written for the claimed quotient out + c as far as they have a decomposition
    for (k, out, cl) in [(j, 128i64, 0i64), (j, 127, 0), (j, 126, 1), (j, 126, 2), (j, 0, 128), (j, 127, 2), (small, honest.out[0][row * n + small] as i64 - 1, 1), (small, 127, 1), (small, honest.out[0][row * n + small] as i64, 1)] {
        let f = c.feature(k);
        let rem = (256 * e_val(k) + s_val - 2 * s_val * (out + cl)).rem_euclid(p);
        let rb = (2 * s_val - 1 - rem).rem_euclid(p);
        let mut forged = honest.clone();
        forged.out[0][row * n + k] = out as i32;
        let honest2 = honest.clone();
        for public_forged in [true, false] {
            let f = f.clone();
            set_hook(move |kind, cols| {
                if let Kind::Softmax { .. } = kind {
                    let set = |cols: &mut Vec<BaseColumn>, col: usize, v: i64| cols[col].set(row, BaseField::from(v.rem_euclid(p) as u32));
                    set(cols, f.out, out);
                    set(cols, f.c, cl);
                    set(cols, f.g, 127 - out);
                    for (idx, mut v) in [(&f.rem, rem), (&f.rb, rb)] {
                        for (t, &i) in idx.iter().enumerate() {
                            // base 128 digits; whatever does not fit goes into the top limb
                            let digit = if t == 3 { v } else { v % 128 };
                            v /= 128;
                            set(cols, i, digit);
                        }
                    }
                }
            });
            let wit = if public_forged { &forged } else { &honest2 };
            assert_rejected(prove_unchecked(wit), &public, &format!("feature {k}: out {out} with clamp value {cl}"));
        }
    }
}

// ---- A12: one complete forged row per constraint / lookup ----

const P: i64 = (1 << 31) - 1;

/// The values of one softmax row as a prover writes them (remainders as field elements; how they are spread over the limbs is `raw`).
#[derive(Clone, Debug)]
struct RowVals {
    mx: i64,
    s: i64,
    r: Vec<i64>,
    d: Vec<i64>,
    z: Vec<i64>,
    e: Vec<i64>,
    c: Vec<i64>,
    out: Vec<i64>,
    g: Vec<i64>,
    rem: Vec<i64>,
    rb: Vec<i64>,
    /// per feature, for (rem, rb): 0 = base-128 digits (the value must be in [0, 2^28)), 1 = the whole field element in limb 0, 2 = in the top limb
    raw: Vec<(u8, u8)>,
}

impl RowVals {
    fn honest(eidx: usize, r: &[i32]) -> Self {
        let t = &SOFTMAX_TABLES[eidx];
        let r: Vec<i64> = r.iter().map(|&v| v as i64).collect();
        let mx = *r.iter().max().unwrap();
        let first = r.iter().position(|&v| v == mx).unwrap();
        let d: Vec<i64> = r.iter().map(|v| mx - v).collect();
        let e: Vec<i64> = d.iter().map(|&d| t[d as usize] as i64).collect();
        let mut v = Self { mx, s: 0, z: (0..r.len()).map(|j| (j == first) as i64).collect(), r, d, e, c: vec![], out: vec![], g: vec![], rem: vec![], rb: vec![], raw: vec![] };
        v.divide();
        v
    }

    /// The sum, the outputs and the remainders that follow honestly from the written `e`.
    fn divide(&mut self) {
        self.s = self.e.iter().sum();
        self.divide_by_s();
    }

    fn divide_by_s(&mut self) {
        let s = self.s;
        let q: Vec<i64> = self.e.iter().map(|e| (256 * e + s) / (2 * s)).collect();
        self.out = q.iter().map(|&q| q.min(127)).collect();
        self.c = q.iter().map(|&q| (q == 128) as i64).collect();
        self.finish();
    }

    /// g and the remainders that belong to the written out, c, e and s.
    fn finish(&mut self) {
        let s = self.s;
        self.g = self.out.iter().map(|o| 127 - o).collect();
        self.rem = (0..self.r.len()).map(|j| 256 * self.e[j] + s - 2 * s * (self.out[j] + self.c[j])).collect();
        self.rb = self.rem.iter().map(|rem| 2 * s - 1 - rem).collect();
        self.raw = vec![(0, 0); self.r.len()];
    }

    fn columns(&self, c: &SmCols) -> Vec<(usize, BaseField)> {
        let fe = |v: i64| BaseField::from(v.rem_euclid(P) as u32);
        let mut cols = vec![(c.mx, fe(self.mx)), (c.s, fe(self.s))];
        for j in 0..self.r.len() {
            let f = c.feature(j);
            cols.extend([(f.r, fe(self.r[j])), (f.d, fe(self.d[j])), (f.z, fe(self.z[j])), (f.e, fe(self.e[j])), (f.c, fe(self.c[j])), (f.out, fe(self.out[j])), (f.g, fe(self.g[j]))]);
            for (idx, v, raw) in [(&f.rem, self.rem[j], self.raw[j].0), (&f.rb, self.rb[j], self.raw[j].1)] {
                let limbs: [i64; 4] = match raw {
                    0 => {
                        assert!((0..1 << 28).contains(&v), "a value without digits: {v}");
                        [v & 127, (v >> 7) & 127, (v >> 14) & 127, v >> 21]
                    }
                    1 => [v, 0, 0, 0],
                    // 128^3 = 2^21, whose inverse is 2^10 (2^31 = 1)
                    _ => [0, 0, 0, (v.rem_euclid(P) as i128 * 1024 % P as i128) as i64],
                };
                cols.extend(idx.iter().zip(limbs).map(|(&i, l)| (i, fe(l))));
            }
        }
        cols
    }
}

/// The row with a claimed "maximum" above every element (the smallest shift that changes an output); sum and outputs follow from the entries.
fn shift_maximum(v: &mut RowVals, t: &[u16; 255]) {
    let honest = v.clone();
    for shift in 1..=254 - honest.d.iter().max().unwrap() {
        v.mx = honest.mx + shift;
        v.d = honest.d.iter().map(|d| d + shift).collect();
        v.e = v.d.iter().map(|&d| t[d as usize] as i64).collect();
        if v.e.iter().sum::<i64>() == 0 {
            break;
        }
        v.divide();
        if v.out != honest.out {
            return;
        }
    }
    panic!("no shift of the maximum changes the output");
}

/// A12: for every constraint and lookup of the softmax component, a complete row that violates exactly that one and gives the layer another
/// output (the next layer is computed honestly from the forged output). Every one must be rejected. Under the mutant that removes the constraint
/// (`TTZK_MUT=<name>`) the same row must be ACCEPTED: that shows the attack is real and the constraint is not redundant. (No such row exists for
/// the bit check of z and the lower range check of out: see `a4` and `row_exhaustive::audit_softmax_nonbit_selectors_and_signed_outputs`.)
#[test]
fn a12_one_forged_row_per_constraint() {
    use Activation::*;
    let mutant = std::env::var("TTZK_MUT").unwrap_or_default();
    // a general network, and one whose first layer has rows with a dominant element (quotient 128)
    let general = net(5, &[7, 6, 3], &[Softmax, None], 81);
    let dominant = NetworkWitness::simulate_with(2, &[2, 3, 2], &[Softmax, None], &[4.0, 0.0, 0.0, 4.0], &[vec![4.0, -4.0, 0.0, -4.0, 4.0, 0.0], floats(6, 9, -1.0, 1.0)], Dtype::F32).unwrap();
    type Edit = Box<dyn Fn(&mut RowVals, &[u16; 255])>;
    let attacks: Vec<(&str, &[&str], bool, Edit)> = vec![
        ("S0", &["S0"], false, Box::new(|v, _| {
            // every distance 0: the uniform distribution
            v.d.iter_mut().for_each(|d| *d = 0);
            v.e.iter_mut().for_each(|e| *e = 4096);
            v.divide();
        })),
        ("S2", &["S2"], false, Box::new(|v, t| {
            // a "maximum" above every element, the largest one still marked
            shift_maximum(v, t);
            v.divide();
        })),
        ("S3", &["S3"], false, Box::new(|v, t| {
            // the same, no element marked
            shift_maximum(v, t);
            v.z.iter_mut().for_each(|z| *z = 0);
            v.divide();
        })),
        ("S4", &["S4"], false, Box::new(|v, _| {
            // twice the sum: every probability halved
            v.s *= 2;
            v.divide_by_s();
        })),
        ("S5", &["S5"], false, Box::new(|v, _| {
            // another output, the honest remainders
            let (rem, rb) = (v.rem.clone(), v.rb.clone());
            v.out[0] += if v.out[0] < 127 { 1 } else { -1 };
            v.finish();
            (v.rem, v.rb) = (rem, rb);
        })),
        ("S5B", &["S5B"], false, Box::new(|v, _| {
            // one less: the remainder is 2S too large, its complement (negative) is not written
            let j = (0..v.out.len()).find(|&j| v.out[j] >= 1 && v.c[j] == 0).unwrap();
            v.out[j] -= 1;
            v.finish();
            v.rb[j] = 0;
        })),
        ("S6", &["S6"], true, Box::new(|v, _| {
            // quotient 128 spelled 126 + 2
            let j = v.c.iter().position(|&c| c == 1).unwrap();
            (v.out[j], v.c[j]) = (126, 2);
            v.finish();
        })),
        ("S7", &["S7"], false, Box::new(|v, _| {
            // the clamp bit set where the quotient is not 128
            let j = (0..v.out.len()).find(|&j| v.out[j] >= 1 && v.c[j] == 0).unwrap();
            (v.out[j], v.c[j]) = (v.out[j] - 1, 1);
            v.finish();
        })),
        ("S8", &["S8"], true, Box::new(|v, _| {
            // the quotient 128 unclamped, with g = 0
            let j = v.c.iter().position(|&c| c == 1).unwrap();
            (v.out[j], v.c[j]) = (128, 0);
            v.finish();
            v.g[j] = 0;
        })),
        ("L_G", &["L_G"], true, Box::new(|v, _| {
            // the quotient 128 unclamped, with g = -1
            let j = v.c.iter().position(|&c| c == 1).unwrap();
            (v.out[j], v.c[j]) = (128, 0);
            v.finish();
        })),
        ("L_ACT", &["L_ACT"], false, Box::new(|v, _| {
            // entries of exp that are not the table's
            v.e.iter_mut().for_each(|e| *e = 4096);
            v.divide();
        })),
        ("L_REM", &["L_REM"], false, Box::new(|v, _| {
            // one more: a negative remainder, as a field element in the first limb
            let j = (0..v.out.len()).find(|&j| v.out[j] < 127 && v.c[j] == 0).unwrap();
            v.out[j] += 1;
            v.finish();
            v.raw[j].0 = 1;
        })),
        ("L_REM_TOP", &["L_REM_TOP", "L_REM"], false, Box::new(|v, _| {
            // the same, in the top limb
            let j = (0..v.out.len()).find(|&j| v.out[j] < 127 && v.c[j] == 0).unwrap();
            v.out[j] += 1;
            v.finish();
            v.raw[j].0 = 2;
        })),
        ("L_RB", &["L_RB"], false, Box::new(|v, _| {
            // one less: the complement of the remainder is negative, as a field element in the first limb
            let j = (0..v.out.len()).find(|&j| v.out[j] >= 1 && v.c[j] == 0).unwrap();
            v.out[j] -= 1;
            v.finish();
            v.raw[j].1 = 1;
        })),
        ("L_RB_TOP", &["L_RB_TOP", "L_RB"], false, Box::new(|v, _| {
            let j = (0..v.out.len()).find(|&j| v.out[j] >= 1 && v.c[j] == 0).unwrap();
            v.out[j] -= 1;
            v.finish();
            v.raw[j].1 = 2;
        })),
        ("L_LINK", &["L_LINK"], false, Box::new(|v, t| {
            // the softmax of other values than the requantization's
            v.r[1] += if v.r[1] < 100 { 20 } else { -20 };
            *v = RowVals::honest(SOFTMAX_TABLES.iter().position(|x| x == t).unwrap(), &v.r.iter().map(|&x| x as i32).collect::<Vec<_>>());
        })),
    ];
    for (name, accepted_under, on_dominant, edit) in attacks {
        let honest = if on_dominant { &dominant } else { &general };
        let public = honest.public_inputs();
        let n = honest.specs[0].n;
        let eidx = Softmax.table_index(exponents(&honest.specs)[0].0);
        let c = SmCols::new(n);
        let row = if on_dominant { 0 } else { 1 };
        let mut vals = RowVals::honest(eidx, &honest.pre[0][row * n..(row + 1) * n]);
        assert_eq!(vals.out.iter().map(|&o| o as i32).collect::<Vec<_>>(), honest.out[0][row * n..(row + 1) * n], "the model of the row is the honest row");
        edit(&mut vals, &SOFTMAX_TABLES[eidx]);
        let mut forged = honest.clone();
        for j in 0..n {
            forged.out[0][row * n + j] = vals.out[j] as i32;
        }
        assert_ne!(forged.out[0], honest.out[0], "{name}: the forgery changes the output of the layer");
        recompute_from(&mut forged, 1);
        let cols = vals.columns(&c);
        set_hook(move |kind, columns| {
            if let Kind::Softmax { layer: 0, .. } = kind {
                for (col, v) in &cols {
                    columns[*col].set(row, *v);
                }
            }
        });
        let proof = prove_unchecked(&forged);
        if accepted_under.contains(&mutant.as_str()) {
            assert_accepted(proof, &public, &format!("(mutant {mutant}) the forged row {name}: only this constraint stands against it"));
            println!("mutant {mutant}: the forged row {name} is accepted (the attack is real)");
        } else if mutant.is_empty() {
            assert_rejected(proof, &public, &format!("the forged row {name}"));
        } else {
            clear_hook();
        }
    }
}

/// A13 (finding of the review, prover side only, fixed): `softmax_row` / `apply_layer` summed in `u32` without bounding the number of features, and
/// the witness builders call them before the specs are validated. A row of 2^20 equal values has the sum 2^32, which wrapped to 0: a division by
/// zero (a panic, also in release builds). A row wider than a softmax layer may be now has no softmax (it is kept as it is, and the witness is
/// refused by the validation of its specs).
#[test]
fn a13_softmax_row_of_an_unvalidated_width_does_not_panic() {
    let wide = vec![0i32; 1 << 20];
    assert_eq!(tt_zkml::air::act::softmax_row(0, &wide), None);
    assert_eq!(Activation::Softmax.apply_layer(0, 1 << 20, &wide), wide);
    assert_eq!(tt_zkml::air::act::softmax_row(0, &vec![0i32; 1025]), None);
    let x = vec![1.0f32; 2];
    let w = vec![vec![0.5f32; 2 * 2000]];
    let witness = NetworkWitness::simulate_with(1, &[2, 2000], &[Activation::Softmax], &x, &w, Dtype::F32).unwrap();
    assert!(witness.check().is_err() && prove_witness(&witness).is_err());
    // at the limit of the statement nothing wraps
    assert_eq!(Activation::Softmax.apply_layer(0, 1024, &vec![0i32; 1024]), vec![0; 1024]);
}

/// A14: a softmax on a layer whose requantization is a left shift (tiny accumulators), as the output and inside the network.
#[test]
fn a14_softmax_after_a_left_shift() {
    for (dims, acts, w) in [
        (vec![2usize, 2], vec![Activation::Softmax], vec![vec![1.0f32, 1.0, -0.984375, -1.0]]),
        (vec![2, 2, 3], vec![Activation::Softmax, Activation::Softmax], vec![vec![1.0, 1.0, -0.984375, -1.0], floats(6, 3, -1.0, 1.0)]),
    ] {
        let honest = NetworkWitness::simulate_with(1, &dims, &acts, &[1.0, 1.0], &w, Dtype::F32).unwrap();
        assert!(matches!(honest.specs[0].mode(), Mode::Left(_)), "{:?}", honest.specs[0]);
        assert_eq!(honest.acc[0], vec![64, 0]);
        let public = honest.public_inputs();
        proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
        let mut forged = honest.clone();
        forged.out[0][1] += 1;
        recompute_from(&mut forged, 1);
        assert_rejected(prove_unchecked(&forged), &public, "a wrong probability after a left shift");
    }
}
