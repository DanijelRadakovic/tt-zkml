//! Independent review of the table activations (audit round 5): tests written by the reviewer, not by the author of the feature. R3 and R5 were
//! adapted after the fixes (they first demonstrated the findings).
//! `cargo test --release -p tt-zkml --test review_act`

use stwo::core::fields::m31::BaseField;
use stwo::prover::backend::Column;
use stwo::prover::backend::simd::column::BaseColumn;

use tt_zkml::air::kind::RqCols;
use tt_zkml::air::spec::*;
use tt_zkml::air::trace::HOOK;
use tt_zkml::air::Kind;
use tt_zkml::device::Dtype;
use tt_zkml::proof::{self, prove_unchecked, prove_witness, ModelCommitment, Proof, ProveError};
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

const ACTS: [Activation; 5] = [Activation::Sigmoid, Activation::Tanh, Activation::Swish, Activation::Gelu, Activation::LeakyRelu(0.25)];

/// R1: an all-zero layer (requantization mode Zero) with a table activation: the activation column is not free. No test of the author forges this
/// mode (the column layout of Zero mode is a separate code path: `RqCols::new` returns early).
#[test]
fn r1_zero_mode_activation_column_is_bound() {
    for act in ACTS {
        // zero input: layer 0 is in Zero mode; as the only (public) layer and as an intermediate layer
        for dims in [vec![2usize, 3], vec![2, 3, 2]] {
            let acts = vec![act; dims.len() - 1];
            let w: Vec<Vec<f32>> = (0..dims.len() - 1).map(|l| floats(dims[l] * dims[l + 1], 5 + l as u32, -1.0, 1.0)).collect();
            let honest = NetworkWitness::simulate_with(2, &dims, &acts, &[0.0; 4], &w, Dtype::F32).unwrap();
            assert_eq!(honest.specs[0].mode(), Mode::Zero);
            let public = honest.public_inputs();
            proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
            let t0 = act.apply(0, 0).unwrap();
            for wrong in [t0 + 1, t0 - 1, 5, 127] {
                // through the witness (public output / next layer's input changed, later layers left as they are)
                let mut forged = honest.clone();
                forged.out[0][1] = wrong;
                assert_rejected(prove_unchecked(&forged), &public, "a forged activation of an all-zero layer (witness)");
                // through the column, on a real row and on a padding row (2 * 3 = 6 real rows of 16)
                for row in [0usize, 9] {
                    set_hook(move |kind, cols| {
                        if let Kind::Requant { layer: 0, spec, .. } = kind {
                            let c = RqCols::new(spec);
                            cols[c.act.unwrap()].set(row, BaseField::from(wrong));
                        }
                    });
                    assert_rejected(prove_unchecked(&honest), &public, "a forged activation column of an all-zero layer");
                }
            }
        }
    }
}

/// R2: two layers share one table component (same activation) at different exponent indices: the entries of the other layer's exponent, with the
/// multiplicities booked on the rows of that other exponent, do not help.
#[test]
fn r2_the_table_of_another_layers_exponent() {
    for act in [Activation::Sigmoid, Activation::Tanh, Activation::Swish, Activation::Gelu] {
        // a large input and small weights give different exponents to the two layers
        let x: Vec<f32> = floats(3 * 6, 3, -40.0, 40.0);
        let w = vec![floats(6 * 5, 4, -1.0, 1.0), floats(5 * 4, 5, -0.01, 0.01)];
        let honest = NetworkWitness::simulate_with(3, &[6, 5, 4], &[act, act], &x, &w, Dtype::F32).unwrap();
        let public = honest.public_inputs();
        proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
        let exps = exponents(&honest.specs);
        let (i0, i1) = (act.table_index(exps[0].0), act.table_index(exps[1].0));
        assert_ne!(i0, i1, "{act:?}: exponents {exps:?}");
        // the last (public) layer with the table of layer 0
        let mut forged = honest.clone();
        forged.out[1] = forged.pre[1].iter().map(|&r| act.apply(exps[0].0, r).unwrap()).collect();
        assert_ne!(forged.out[1], honest.out[1]);
        let pre = forged.pre[1].clone();
        set_hook(move |kind, cols| {
            if let Kind::ActTable { .. } = kind {
                // book the rows of the other exponent instead of the layer's own
                for &r in &pre {
                    let (own, other) = (i1 * 255 + (r + 127) as usize, i0 * 255 + (r + 127) as usize);
                    let v = cols[0].at(own) - BaseField::from(1u32);
                    cols[0].set(own, v);
                    let v = cols[0].at(other) + BaseField::from(1u32);
                    cols[0].set(other, v);
                }
            }
        });
        assert_rejected(prove_unchecked(&forged), &public, "the table of another layer's exponent");
    }
}

/// R3 (finding of the review, fixed): a model commitment written before the activations spells a ReLU layer `"relu": true`. It was read without an
/// error as a model with NO activation (unknown field ignored, `activation` defaulted), and since the Merkle root does not bind the activations a
/// proof of the network without the ReLU verified against it. A layer with an unknown or a missing field is now refused.
#[test]
fn r3_a_legacy_commitment_json_is_refused() {
    let x = floats(4 * 8, 1, -2.0, 2.0);
    let w = vec![floats(8 * 8, 2, -1.0, 1.0), floats(8 * 4, 3, -1.0, 1.0)];
    let with_relu = NetworkWitness::simulate_with(4, &[8, 8, 4], &[Activation::Relu, Activation::None], &x, &w, Dtype::F32).unwrap();
    let commitment = with_relu.public_inputs().model;
    let edit = |f: &dyn Fn(&mut serde_json::Map<String, serde_json::Value>)| {
        let mut doc: serde_json::Value = serde_json::from_str(&commitment.to_json()).unwrap();
        f(doc["layers"][0].as_object_mut().unwrap());
        serde_json::to_string(&doc).unwrap()
    };
    // the document as the previous version wrote it; a layer without an activation; an unknown field next to a valid layer; an unknown top-level field
    let legacy = edit(&|layer| {
        layer.remove("activation");
        layer.insert("relu".into(), serde_json::Value::Bool(true));
    });
    assert!(legacy.contains(r#""relu":true"#));
    assert!(ModelCommitment::from_json(&legacy).is_err());
    assert!(ModelCommitment::from_json(&edit(&|layer| drop(layer.remove("activation")))).is_err());
    assert!(ModelCommitment::from_json(&edit(&|layer| drop(layer.insert("relu".into(), serde_json::Value::Bool(true))))).is_err());
    let mut doc: serde_json::Value = serde_json::from_str(&commitment.to_json()).unwrap();
    doc.as_object_mut().unwrap().insert("version".into(), serde_json::json!(1));
    assert!(ModelCommitment::from_json(&serde_json::to_string(&doc).unwrap()).is_err());
    assert_eq!(ModelCommitment::from_json(&commitment.to_json()).unwrap(), commitment);
}

/// R4: the JSON spelling of a slope round-trips bit for bit (f32 -> shortest decimal -> f64 -> f32).
#[test]
fn r4_json_slopes_round_trip() {
    let mut s = 0x1234_5678u32;
    let mut bits: Vec<u32> = vec![0, 1, 0x007f_ffff, 0x0080_0000, 0x3f80_0000, 0x3f7f_ffff, 0.1f32.to_bits(), 0.01f32.to_bits(), 0.3f32.to_bits()];
    for _ in 0..2_000_000 {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        bits.push(s % 0x3f80_0001);
    }
    for b in bits {
        let a = Activation::LeakyRelu(f32::from_bits(b));
        assert!(a.validate().is_ok());
        let text = serde_json::to_string(&a).unwrap();
        let back: Activation = serde_json::from_str(&text).unwrap();
        assert_eq!(back.slope().to_bits(), b, "{text}");
    }
    // a slope that is not valid has no JSON spelling that reads back
    assert!(serde_json::from_str::<Activation>(&serde_json::to_string(&Activation::LeakyRelu(f32::NAN)).unwrap()).is_err());
}

/// R5 (info of the review; `-0.0` is refused since): `-0.0` was a valid slope, the same function as `0.0` but another statement and another model
/// id. Many slopes still give one table (one ulp apart), which is harmless: the bits of the slope are compared, hashed and in the transcript.
#[test]
fn r5_negative_zero_and_equal_tables() {
    let (pz, nz) = (Activation::LeakyRelu(0.0), Activation::LeakyRelu(-0.0));
    assert!(nz.validate().is_err());
    assert_ne!(pz, nz);
    assert_eq!(nz.table(0), None); // an invalid slope has no table (and does not panic)
    for bad in [f32::NAN, f32::INFINITY, 2.0, 1e30, -1.0] {
        assert_eq!(Activation::LeakyRelu(bad).table(0), None);
        assert_eq!(Activation::LeakyRelu(bad).apply(0, -5), None);
    }
    let honest = NetworkWitness::simulate_with(3, &[6, 5], &[pz], &floats(18, 71, -2.0, 2.0), &[floats(30, 72, -1.0, 1.0)], Dtype::F32).unwrap();
    let public = honest.public_inputs();
    let proof = prove_witness(&honest).unwrap();
    proof::verify(&proof, &public).unwrap();
    let mut other = public.clone();
    other.model.layers[0].activation = nz;
    assert_ne!(other.model.id(), public.model.id());
    assert!(proof::verify(&proof, &other).is_err());
    // out-of-range and odd slopes never reach the table code of the verifier (no panic, an error)
    for bad in [f32::NAN, f32::INFINITY, -1.0, 1.0000001, 2.0, -0.0, f32::from_bits(0xffc0_0001)] {
        let mut m = public.clone();
        m.model.layers[0].activation = Activation::LeakyRelu(bad);
        let mut p = proof.clone();
        assert!(proof::verify(&p, &m).is_err());
        p.specs[0].act = Activation::LeakyRelu(bad);
        assert!(proof::verify(&p, &m).is_err());
        assert!(proof::VerifyingKey::new(&m.model, 3).is_err());
        let bytes = p.to_bytes();
        let q = Proof::from_bytes(&bytes).unwrap();
        assert!(proof::verify(&q, &m).is_err());
    }
}

/// Mutation gaps the review found (the code was right, no test noticed a wrong version): every row of every activation table component, padding
/// included, is a row of the table; and the lookups into the activation tables are part of the lookup budget.
#[test]
fn r6_activation_table_constants_and_budget() {
    for act in ACTS {
        let spec = LayerSpec { m: 3, k: 4, n: 5, act, ko: -3, kw: 0, kx: 0, bits: 7, bias: false, skip_from: Option::None, input_from: Option::None, zin: 7, geo: Default::default(), wq: false };
        let kinds = tt_zkml::air::layout(&[spec]);
        let table = kinds.iter().find(|k| matches!(k, Kind::ActTable { .. })).expect("a table component");
        let cols = table.pre_cols();
        let rows = cols[0].values.len();
        assert!(rows.is_power_of_two() && rows >= act.n_tables() * 255);
        let signed = |v: u32| if v > 1 << 30 { v as i64 - ((1i64 << 31) - 1) } else { v as i64 };
        let mut seen = std::collections::HashSet::new();
        for row in 0..rows {
            let (e, r, t) = (cols[0].values[row] as usize, signed(cols[1].values[row]), signed(cols[2].values[row]));
            assert!((-127..=127).contains(&r) && e < act.n_tables(), "{act:?} row {row}");
            assert_eq!(t, act.table(e).unwrap()[(r + 127) as usize] as i64, "{act:?} row {row}: not a row of the table");
            seen.insert((e, r));
        }
        assert_eq!(seen.len(), act.n_tables() * 255, "{act:?}: every entry of every table is a row");
        // the budget: the same layer without the activation has exactly one lookup per requantization row less
        let plain = tt_zkml::air::layout(&[LayerSpec { act: Activation::None, ..spec }]);
        assert_eq!(tt_zkml::air::range_lookups(&kinds), tt_zkml::air::range_lookups(&plain) + 16);
    }
}

// ---- the softmax (added after the review above; written by the author of the feature) ----

/// A softmax network whose output is the softmax of its only layer: 5 rows of 6 classes (8 rows in the component, 3 of them padding).
fn softmax_network() -> (NetworkWitness, PublicInputs) {
    let honest = NetworkWitness::simulate_with(5, &[7, 6], &[Activation::Softmax], &floats(5 * 7, 81, -2.0, 2.0), &[floats(7 * 6, 82, -1.0, 1.0)], Dtype::F32).unwrap();
    honest.check().unwrap();
    let public = honest.public_inputs();
    proof::verify(&prove_witness(&honest).unwrap(), &public).unwrap();
    (honest, public)
}

/// S1: a prover that controls the columns of the softmax component: every single column of a real row and of a padding row moved by one (the
/// maximum, the sum, a selector, a distance, an entry of exp, a clamp bit, an output, a remainder limb) is rejected, with the public output as the
/// honest one and as the forged one.
#[test]
fn s1_every_column_of_a_softmax_row_is_bound() {
    use tt_zkml::air::SmCols;
    let (honest, public) = softmax_network();
    let c = SmCols::new(6);
    let f = c.feature(2);
    for row in [1usize, 6] {
        for col in [c.mx, c.s, f.r, f.d, f.z, f.e, f.c, f.out, f.g, f.rem[0], f.rb[0], c.feature(0).z, c.feature(5).out] {
            for delta in [1u32, 2147483646] {
                set_hook(move |kind, cols| {
                    if let Kind::Softmax { .. } = kind {
                        let v = cols[col].at(row) + BaseField::from(delta);
                        cols[col].set(row, v);
                    }
                });
                assert_rejected(prove_unchecked(&honest), &public, "a changed column of a softmax row");
                if row == 1 && col == f.out {
                    // with the public output changed to match
                    let mut forged = honest.clone();
                    forged.out[0][6 + 2] += if delta == 1 { 1 } else { -1 };
                    set_hook(move |kind, cols| {
                        if let Kind::Softmax { .. } = kind {
                            let g = cols[f.g].at(row) - BaseField::from(delta);
                            cols[f.g].set(row, g);
                        }
                    });
                    assert_rejected(prove_unchecked(&forged), &public, "a changed probability with a consistent public output");
                }
            }
        }
    }
}

/// S2: the softmax of other values than the requantization's: a complete, internally consistent softmax row for requantized values that the
/// requantization component did not produce (the link between the two components is the tuple of the requantized value).
#[test]
fn s2_the_softmax_is_of_the_requantized_values() {
    use tt_zkml::air::trace::softmax_columns;
    use tt_zkml::air::SmCols;
    let (honest, public) = softmax_network();
    let e = Activation::Softmax.table_index(exponents(&honest.specs)[0].0);
    let mut other: Vec<i32> = honest.pre[0][6..12].to_vec();
    other[3] = if other[3] > 0 { other[3] - 9 } else { other[3] + 9 };
    let outs = tt_zkml::air::act::softmax_row(e, &other).unwrap();
    assert_ne!(outs, honest.out[0][6..12]);
    let mut forged = honest.clone();
    forged.out[0][6..12].copy_from_slice(&outs);
    let row = softmax_columns(&SmCols::new(6), e, &other, None).unwrap();
    set_hook(move |kind, cols| {
        if let Kind::Softmax { .. } = kind {
            for (i, v) in row.iter().enumerate() {
                cols[i].set(1, *v);
            }
        }
    });
    assert_rejected(prove_unchecked(&forged), &public, "the softmax of other values than the requantized ones");
    // and the honest row written the same way is accepted (the hook itself is not what is rejected)
    let row = softmax_columns(&SmCols::new(6), e, &honest.pre[0][6..12], None).unwrap();
    set_hook(move |kind, cols| {
        if let Kind::Softmax { .. } = kind {
            for (i, v) in row.iter().enumerate() {
                cols[i].set(1, *v);
            }
        }
    });
    let proof = prove_unchecked(&honest).unwrap();
    clear_hook();
    proof::verify(&proof, &public).unwrap();
}
