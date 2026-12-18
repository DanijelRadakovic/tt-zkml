//! The commitment that holds the QUANTIZED weights (`ModelCommitment::new_quantized`): a proof reads the weights from it and does
//! not repeat their quantization. The same executions, the same outputs; another commitment, a much smaller proof to make.
#![cfg(feature = "forgery")]

use tt_zkml::air::kind::{qweight_slots, Kind, Which, QWEIGHT_ROWS_LOG_TEST};
use tt_zkml::air::spec::Geo;
use stwo::core::fields::m31::BaseField;
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::Column;
use tt_zkml::air::trace::HOOK;
use tt_zkml::device::{Activation, Dtype, Layer};
use tt_zkml::modelfile::ModelFile;
use tt_zkml::proof::{prove_unchecked, prove_witness, verify, ModelCommitment, Proof};
use tt_zkml::witness::{NetworkWitness, PublicInputs};

fn floats(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).max(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale
        })
        .collect()
}

fn dense(i: u32, o: u32, activation: Activation, bias: bool) -> Layer {
    Layer { in_features: i, out_features: o, activation, bias, skip_from: None, geo: Geo::Dense, input_from: None }
}

struct Net {
    layers: Vec<Layer>,
    weights: Vec<Vec<f32>>,
    biases: Vec<Vec<f32>>,
    bits: u32,
}

impl Net {
    fn new(layers: Vec<Layer>, bits: u32, seed: u32) -> Self {
        let weights = layers.iter().enumerate().map(|(l, y)| floats(y.weights(), seed + l as u32, 0.2 + 0.1 * l as f32)).collect();
        let biases = layers.iter().enumerate().map(|(l, y)| if y.bias { floats(y.out_features as usize, seed + 100 + l as u32, 0.05) } else { Vec::new() }).collect();
        Self { layers, weights, biases, bits }
    }
    fn file(&self) -> ModelFile {
        ModelFile { dtype: Dtype::F32, layers: self.layers.clone(), weights: self.weights.clone(), activation_bits: self.bits, biases: self.biases.clone() }
    }
    fn witness(&self, input: &[f32], batch: usize) -> NetworkWitness {
        NetworkWitness::simulate_model(&self.file(), batch, input).expect("the network simulates")
    }
    fn float_commitment(&self) -> ModelCommitment {
        ModelCommitment::from_floats_full(Dtype::F32, self.layers.clone(), &self.weights, &self.biases, self.bits).unwrap()
    }
    fn quantized_commitment(&self) -> ModelCommitment {
        ModelCommitment::from_floats_quantized(Dtype::F32, self.layers.clone(), &self.weights, &self.biases, self.bits).unwrap()
    }
}

/// 24 x 16, 16 x 15 and 15 x 5 weights.
fn mlp(bits: u32) -> Net {
    Net::new(vec![dense(24, 16, Activation::Relu, true), dense(16, 15, Activation::Sigmoid, false), dense(15, 5, Activation::None, true)], bits, 7)
}

/// Runs a test with the packed rows of a small tensor (a weight per row) and with packed components of 16 rows. (Packed: the
/// weights of a depthwise convolution. The other layers have a row per input feature, whatever this says.)
fn in_both_layouts(test: impl Fn()) {
    for rows_log in [0, 4] {
        QWEIGHT_ROWS_LOG_TEST.with(|t| t.set(rows_log));
        test();
    }
    QWEIGHT_ROWS_LOG_TEST.with(|t| t.set(0));
}

#[test]
fn the_weights_of_a_row() {
    assert_eq!([1, 65536, 65537, 1 << 20, 1 << 26, 1 << 27, 1 << 30].map(qweight_slots), [1, 1, 2, 16, 1024, 1024, 1024]);
    QWEIGHT_ROWS_LOG_TEST.with(|t| t.set(4));
    assert_eq!([24 * 16, 16 * 15, 15 * 5, 16, 17].map(qweight_slots), [32, 16, 8, 1, 2]);
    QWEIGHT_ROWS_LOG_TEST.with(|t| t.set(0));
}

fn both(net: &Net, input: &[f32], batch: usize) -> (Proof, Proof) {
    let float = prove_witness(&net.witness(input, batch)).expect("the float statement proves");
    let quant = prove_witness(&net.witness(input, batch).for_quantized_commitment()).expect("the quantized statement proves");
    (float, quant)
}

#[test]
fn the_same_execution_proves_against_either_commitment() {
    in_both_layouts(|| {
        for bits in [7, 10] {
            let net = mlp(bits);
            let input = floats(3 * 24, 3, 2.0);
            let (float, quant) = both(&net, &input, 3);
            assert_eq!(float.output, quant.output, "the two statements are about one execution");
            let (cf, cq) = (net.float_commitment(), net.quantized_commitment());
            assert_ne!(cf.root, cq.root);
            assert_ne!(cf.id(), cq.id());
            assert!(cf.weight_exponents.is_empty() && cq.weight_exponents.len() == 3);
            assert_eq!(cq.weight_exponents, quant.specs.iter().map(|s| s.kw).collect::<Vec<_>>());
            verify(&float, &PublicInputs { model: cf.clone(), input: input.clone() }).expect("float proof, float commitment");
            verify(&quant, &PublicInputs { model: cq.clone(), input: input.clone() }).expect("quantized proof, quantized commitment");
            // (a witness names the commitment its statement is about)
            assert_eq!(net.witness(&input, 3).public_inputs().model, cf);
            assert_eq!(net.witness(&input, 3).for_quantized_commitment().public_inputs().model, cq);
            // neither proof is one of the other commitment
            assert!(verify(&float, &PublicInputs { model: cq.clone(), input: input.clone() }).is_err());
            assert!(verify(&quant, &PublicInputs { model: cf.clone(), input: input.clone() }).is_err());
            // a commitment round-trips through its JSON, and the float one is written as it always was
            assert_eq!(ModelCommitment::from_json(&cq.to_json()).unwrap(), cq);
            assert!(!cf.to_json().contains("weight_exponents"));
        }
    });
}

#[test]
fn a_convolution_network_proves_with_quantized_weights() {
    in_both_layouts(|| {
        let layers = vec![
            Layer::conv2d(8, 8, 2, 3, 4, Activation::Relu).with_padding(1),
            Layer::max_pool2d(8, 8, 4),
            Layer::flat(4, 4, 4, 10, Activation::None),
        ];
        let net = Net::new(layers, 7, 21);
        let input = floats(2 * 8 * 8 * 2, 5, 2.0);
        let (float, quant) = both(&net, &input, 2);
        assert_eq!(float.output, quant.output);
        let cq = net.quantized_commitment();
        assert_eq!(cq.weight_exponents[1], 0, "a max pooling has no weights");
        verify(&quant, &PublicInputs { model: cq, input: input.clone() }).expect("verifies");
        // an average pooling (a depthwise convolution): the layer whose weights are read one by one by the rows of its matmul,
        // and are packed into rows; with a forged weight of the pooling in the trace there is no proof
        let layers = vec![Layer::conv2d(8, 8, 2, 3, 4, Activation::Relu).with_padding(1), Layer::avg_pool2d(8, 8, 4), Layer::flat(4, 4, 4, 10, Activation::None)];
        let mut net = Net::new(layers, 7, 23);
        net.weights[1] = Layer::avg_pool_weights(4);
        let (float, quant) = both(&net, &input, 2);
        assert_eq!(float.output, quant.output);
        let kinds = tt_zkml::air::kind::layout(&quant.specs);
        assert!(kinds.iter().any(|k| matches!(k, Kind::Matmul { layer: 1, .. })));
        let pooling = kinds.iter().find(|k| matches!(k, Kind::QWeights { layer: 1, .. })).unwrap();
        assert_eq!(pooling.n_cols(), qweight_slots(16), "the weights of the pooling: packed, 16 of them");
        let cq = net.quantized_commitment();
        verify(&quant, &PublicInputs { model: cq.clone(), input: input.clone() }).expect("verifies");
        assert!(verify(&float, &PublicInputs { model: cq.clone(), input: input.clone() }).is_err());
        // (a pooling with another weight is not a model any more: its weights are 1/4, filled in or checked where a model enters)
        let mut other = Net { weights: net.weights.clone(), layers: net.layers.clone(), biases: net.biases.clone(), bits: 7 };
        other.weights[1][5] = 0.5;
        assert!(NetworkWitness::simulate_model(&other.file(), 2, &input).is_err());
        // the same layer with a bias is a depthwise convolution with weights of its own (packed into rows like the pooling's):
        // another model, whose proof is not one of this commitment
        other.layers[1].bias = true;
        other.biases[1] = vec![0.0; 4];
        let cheat = prove_witness(&other.witness(&input, 2).for_quantized_commitment()).unwrap();
        verify(&cheat, &PublicInputs { model: other.quantized_commitment(), input: input.clone() }).expect("its own commitment");
        assert!(verify(&cheat, &PublicInputs { model: cq, input: input.clone() }).is_err(), "a layer with other weights is another model");
    });
}

#[test]
fn another_model_is_refused() {
    in_both_layouts(|| {
        let net = mlp(7);
        let input = floats(2 * 24, 9, 2.0);
        let (_, quant) = both(&net, &input, 2);
        let good = net.quantized_commitment();
        verify(&quant, &PublicInputs { model: good.clone(), input: input.clone() }).unwrap();
        // one weight changed by enough to change its integer: another root
        let mut other = Net { weights: net.weights.clone(), layers: net.layers.clone(), biases: net.biases.clone(), bits: 7 };
        other.weights[1][3] += 0.05;
        let c = other.quantized_commitment();
        assert_ne!(c.root, good.root);
        assert!(verify(&quant, &PublicInputs { model: c, input: input.clone() }).is_err());
        // the exponent of a weight tensor is the commitment's: a commitment that states another one is another model
        for d in [-1, 1] {
            let mut c = good.clone();
            c.weight_exponents[0] += d;
            assert_ne!(c.id(), good.id());
            assert!(verify(&quant, &PublicInputs { model: c, input: input.clone() }).is_err());
        }
        // a statement with another exponent than the commitment's is refused before any cryptography
        let mut forged = quant.clone();
        forged.specs[2].kw -= 1;
        assert!(verify(&forged, &PublicInputs { model: good.clone(), input: input.clone() }).is_err());
        // a statement that says "floats" for one layer, or for all
        let mut forged = quant.clone();
        forged.specs[1].wq = false;
        assert!(verify(&forged, &PublicInputs { model: good.clone(), input: input.clone() }).is_err());
        let mut forged = quant.clone();
        forged.specs.iter_mut().for_each(|s| s.wq = false);
        assert!(verify(&forged, &PublicInputs { model: good, input }).is_err());
    });
}

/// A prover that computes with weights that are not the committed ones: a witness with other integers (and the accumulators
/// that follow from them) gives no proof that the commitment's verifier accepts.
#[test]
fn other_weights_than_the_committed_ones_are_refused() {
    in_both_layouts(|| {
        let net = mlp(7);
        let input = floats(2 * 24, 11, 2.0);
        let good = net.quantized_commitment();
        let mut cheat = Net { weights: net.weights.clone(), layers: net.layers.clone(), biases: net.biases.clone(), bits: 7 };
        cheat.weights[0][5] = -cheat.weights[0][5] + 0.03;
        let proof = prove_witness(&cheat.witness(&input, 2).for_quantized_commitment()).expect("an honest proof of the other model");
        verify(&proof, &PublicInputs { model: cheat.quantized_commitment(), input: input.clone() }).unwrap();
        assert!(verify(&proof, &PublicInputs { model: good, input }).is_err(), "the weights of a proof are the committed ones");
    });
}

/// The trace column of a weight is tied to the committed column: a trace with another value in it has no proof.
#[test]
fn the_trace_cannot_leave_the_commitment() {
    in_both_layouts(|| {
        let net = mlp(7);
        let input = floats(2 * 24, 13, 2.0);
        let witness = net.witness(&input, 2).for_quantized_commitment();
        for value in [5u32, 127, 128, (1 << 31) - 1 - 128] {
            let done = std::rc::Rc::new(std::cell::Cell::new(false));
            let flag = done.clone();
            HOOK.with(|h| {
                *h.borrow_mut() = Some(Box::new(move |kind: &Kind, columns: &mut Vec<BaseColumn>| {
                    if matches!(kind, Kind::QWeights { layer: 1, .. }) {
                        // (weight 7 of the tensor: in row 7, or, with 16 weights per row, in slot 7 of row 0)
                        let (column, row) = if columns.len() == 1 { (0, 7) } else { (7, 0) };
                        let old = columns[column].at(row);
                        columns[column].set(row, BaseField::from(if old.0 == value { value ^ 1 } else { value }));
                        flag.set(true);
                    }
                }))
            });
            let result = prove_unchecked(&witness);
            HOOK.with(|h| *h.borrow_mut() = Option::None);
            assert!(done.get());
            match result {
                Err(_) => {}
                Ok(proof) => assert!(verify(&proof, &PublicInputs { model: net.quantized_commitment(), input: input.clone() }).is_err()),
            }
        }
    });
}

/// The components of the two statements: the quantized one has no quantization circuit for the weights (and keeps the one
/// of the public input).
#[test]
fn the_weight_quantization_is_gone() {
    let net = mlp(7);
    let input = floats(24, 15, 2.0);
    let w = net.witness(&input, 1);
    let cols = |specs: &[tt_zkml::air::spec::LayerSpec]| -> (usize, usize, usize) {
        let kinds = tt_zkml::air::kind::layout(specs);
        let weights = kinds.iter().filter(|k| matches!(k, Kind::Tensor { which: Which::W, .. } | Kind::QWeights { .. }));
        let columns: usize = weights.clone().map(|k| k.n_cols() + k.pre_ids().len() + k.model_ids().len()).sum();
        (weights.count(), columns, kinds.iter().filter(|k| matches!(k, Kind::Tensor { which: Which::X, .. })).count())
    };
    let (n_f, c_f, x_f) = cols(&w.specs);
    let (n_q, c_q, x_q) = cols(&w.clone().for_quantized_commitment().specs);
    assert_eq!((n_f, x_f), (3, 1));
    assert_eq!((n_q, x_q), (3, 1));
    // (a row per input feature with the n weights of the feature: a trace column and a committed column per output, one constant)
    assert_eq!(c_q, 2 * (16 + 15 + 5) + 3);
    assert!(c_f >= 3 * 40, "{c_f}");
}

/// The layer a branch reads is the model's: a statement in which two layers have swapped their sources is not about the model
/// (the numbers of reads of the two tensors are the same, so only the comparison with the commitment tells them apart).
#[test]
fn the_source_of_a_layer_is_the_models() {
    in_both_layouts(|| {
        let mut layers = vec![dense(8, 8, Activation::Relu, false), dense(8, 8, Activation::Relu, false), dense(8, 8, Activation::None, false)];
        layers[2].input_from = Some(0);
        let net = Net::new(layers, 7, 31);
        let input = floats(2 * 8, 17, 2.0);
        for quantized in [false, true] {
            let w = net.witness(&input, 2);
            let (w, c) = if quantized { (w.for_quantized_commitment(), net.quantized_commitment()) } else { (w, net.float_commitment()) };
            let proof = prove_witness(&w).unwrap();
            verify(&proof, &PublicInputs { model: c.clone(), input: input.clone() }).unwrap();
            let mut forged = proof.clone();
            forged.specs[2].input_from = None;
            let e = verify(&forged, &PublicInputs { model: c, input: input.clone() }).unwrap_err();
            assert!(format!("{e}").contains("not about this model"), "{e}");
        }
    });
}

/// An input whose feature 2 is zero in every row: no accumulator depends on the weights of that feature, so a test can change
/// weight (2, 3) of layer 0 (place 2 * 16 + 3) and nothing else of the execution.
fn input_without_feature_2(batch: usize) -> Vec<f32> {
    let mut input = floats(batch * 24, 19, 2.0);
    (0..batch).for_each(|r| input[r * 24 + 2] = 0.0);
    input
}
const PLACE: usize = 2 * 16 + 3;

/// A committer that puts an integer that is not a weight (128) into its commitment: no proof about that commitment verifies
/// (the range lookup of the weight finds no row). The same test with 100 in place of 128 verifies: only the range decides.
#[test]
fn a_commitment_with_a_value_outside_the_range_has_no_proof() {
    in_both_layouts(|| {
        let net = mlp(7);
        let input = input_without_feature_2(2);
        for (value, accepted) in [(100, true), (127, true), (-127, true), (128, false), (-128, false), (255, false), (1 << 20, false)] {
            let mut w = net.witness(&input, 2).for_quantized_commitment();
            w.q_w[0][PLACE] = value;
            let c = ModelCommitment::from_integers_unchecked(Dtype::F32, net.layers.clone(), &net.weights, &net.biases, 7, &w.q_w).unwrap();
            let verdict = prove_unchecked(&w).and_then(|p| verify(&p, &PublicInputs { model: c, input: input.clone() }));
            assert_eq!(verdict.is_ok(), accepted, "a committed {value}: {verdict:?}");
        }
    });
}

/// A prover that uses another integer than the committed one for a weight that no accumulator depends on, consistently in
/// every place of the trace that holds it (the weights component and the row of weights the product check reads): the lookups all agree, and only the
/// equality with the committed column stands in the way.
#[test]
fn a_consistent_trace_with_another_weight_is_refused() {
    in_both_layouts(|| {
        let net = mlp(7);
        let input = input_without_feature_2(2);
        let honest = net.witness(&input, 2).for_quantized_commitment();
        let committed = honest.q_w[0][PLACE];
        let other = if committed == 5 { 6 } else { 5 };
        // (the control: the other integer, in the commitment too, is an accepted statement)
        let mut w = honest.clone();
        w.q_w[0][PLACE] = other;
        let c = ModelCommitment::from_integers_unchecked(Dtype::F32, net.layers.clone(), &net.weights, &net.biases, 7, &w.q_w).unwrap();
        verify(&prove_unchecked(&w).unwrap(), &PublicInputs { model: c, input: input.clone() }).expect("the control verifies");
        // the forgery: the commitment is the honest one, the trace columns hold the other integer
        let touched = std::rc::Rc::new(std::cell::Cell::new(0));
        let flag = touched.clone();
        HOOK.with(|h| {
            *h.borrow_mut() = Some(Box::new(move |kind: &Kind, columns: &mut Vec<BaseColumn>| match kind {
                Kind::QWeights { layer: 0, .. } => {
                    let (column, row) = (PLACE % columns.len(), PLACE / columns.len());
                    assert_eq!(columns[column].at(row), BaseField::from(committed.rem_euclid(i32::MAX) as u32));
                    columns[column].set(row, BaseField::from(other as u32));
                    flag.set(flag.get() + 1);
                }
                _ => {}
            }))
        });
        let result = prove_unchecked(&honest);
        HOOK.with(|h| *h.borrow_mut() = Option::None);
        assert_eq!(touched.get(), 1);
        let verdict = result.and_then(|p| verify(&p, &PublicInputs { model: net.quantized_commitment(), input: input.clone() }));
        assert!(verdict.is_err(), "the trace left the commitment");
    });
}
