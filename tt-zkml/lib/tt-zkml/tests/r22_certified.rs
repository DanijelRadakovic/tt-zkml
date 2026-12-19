//! The CERTIFIED commitment (`ModelCommitment::new_certified`): the commitment of the quantized weights, which the proofs of
//! forward passes read as they are, with a certificate that those integers are the quantization of the floats of a model.
//! It names the float model (its id is the id of `ModelCommitment::new`), and nothing but the quantization of that model
//! can be certified under that name.
#![cfg(feature = "forgery")]

use stwo::core::fields::m31::BaseField;
use stwo::prover::backend::Column;
use tt_zkml::air::kind::{certificate_pieces, float_chunks, Kind, Which, FLOAT_CHUNK_LOG_TEST, QWEIGHT_ROWS_LOG_TEST};
use tt_zkml::air::spec::Geo;
use tt_zkml::air::trace::{CERTIFICATE_CONSTANTS_HOOK, HOOK};
use tt_zkml::device::{Activation, Dtype, Layer};
use tt_zkml::modelfile::ModelFile;
use tt_zkml::proof::{prove_witness, verify, verify_with_key, Forged, ModelCommitment, ProverModel, VerifyingKey};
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

#[derive(Clone)]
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
    fn float(&self) -> ModelCommitment {
        ModelCommitment::from_floats_full(Dtype::F32, self.layers.clone(), &self.weights, &self.biases, self.bits).unwrap()
    }
    fn quantized(&self) -> ModelCommitment {
        ModelCommitment::from_floats_quantized(Dtype::F32, self.layers.clone(), &self.weights, &self.biases, self.bits).unwrap()
    }
    fn certified(&self) -> ModelCommitment {
        ModelCommitment::from_floats_certified(Dtype::F32, self.layers.clone(), &self.weights, &self.biases, self.bits).expect("the model certifies")
    }
    /// What a malicious committer gets, with the forged integers in the trace of the quantization and with the honest ones
    /// there: no certificate at all, or one that must not verify.
    fn forged(&self, forged: Forged) -> [Option<ModelCommitment>; 2] {
        [false, true].map(|honest_trace| ModelCommitment::certified_unchecked(Dtype::F32, self.layers.clone(), &self.weights, &self.biases, self.bits, Forged { honest_trace, ..forged }).ok())
    }
    /// The integers of the weights and their exponents, as the honest commitment has them.
    fn integers(&self) -> (Vec<Vec<i32>>, Vec<i32>) {
        let w = self.witness(&floats(self.layers[0].input_per_image(), 1, 1.0), 1);
        (w.q_w.clone(), self.quantized().weight_exponents)
    }
}

/// 24 x 16, 16 x 15 and 15 x 5 weights.
fn mlp(bits: u32) -> Net {
    Net::new(vec![dense(24, 16, Activation::Relu, true), dense(16, 15, Activation::Sigmoid, false), dense(15, 5, Activation::None, true)], bits, 7)
}

fn cnn() -> Net {
    let layers = vec![Layer::conv2d(8, 8, 2, 3, 4, Activation::Relu).with_padding(1), Layer::avg_pool2d(8, 8, 4), Layer::max_pool2d(4, 4, 4), Layer::flat(2, 2, 4, 10, Activation::None)];
    let mut net = Net::new(layers, 7, 23);
    net.weights[1] = Layer::avg_pool_weights(4);
    net.biases[0] = floats(4, 9, 0.05);
    net.layers[0].bias = true;
    net
}

/// With a weight per row of the packed weights (of a depthwise convolution) and with packed rows; with every weight
/// tensor as one chunk of the float commitment (one piece of the certificate) and with chunks of 128 and of 64 weights
/// (24 x 16 weights: three and six pieces).
fn in_both_layouts(test: impl Fn()) {
    for (rows_log, chunk_log) in [(0, 0), (4, 0), (0, 7), (4, 6)] {
        QWEIGHT_ROWS_LOG_TEST.with(|t| t.set(rows_log));
        FLOAT_CHUNK_LOG_TEST.with(|t| t.set(chunk_log));
        test();
    }
    QWEIGHT_ROWS_LOG_TEST.with(|t| t.set(0));
    FLOAT_CHUNK_LOG_TEST.with(|t| t.set(0));
}

/// Chunks of 128 weights.
fn chunked(test: impl Fn()) {
    FLOAT_CHUNK_LOG_TEST.with(|t| t.set(7));
    test();
    FLOAT_CHUNK_LOG_TEST.with(|t| t.set(0));
}

#[test]
fn the_chunks_of_a_float_tensor_and_the_pieces_of_a_certificate() {
    // (up to 2^24 weights: one chunk, the commitment every such model always had)
    assert_eq!(float_chunks(4096, 4096), vec![(0, 4096)]);
    assert_eq!(float_chunks(16384, 4096), vec![(0, 4096), (4096, 4096), (8192, 4096), (12288, 4096)]);
    let vgg = float_chunks(25088, 4096);
    assert_eq!((vgg.len(), vgg[6]), (7, (24576, 512)));
    assert_eq!(float_chunks(3, 1 << 25), vec![(0, 1), (1, 1), (2, 1)], "a row wider than a chunk is a chunk");
    chunked(|| {
        let net = mlp(7);
        assert_eq!(float_chunks(24, 16), vec![(0, 8), (8, 8), (16, 8)]);
        // the commitment of the floats is another one (other columns), with the same layers; the integers are the same
        let chunked_root = net.float().root;
        FLOAT_CHUNK_LOG_TEST.with(|t| t.set(0));
        assert_ne!(net.float().root, chunked_root);
        FLOAT_CHUNK_LOG_TEST.with(|t| t.set(7));
        let w = net.witness(&floats(24, 1, 1.0), 1);
        let pieces = certificate_pieces(&w.specs);
        // 24 x 16 in three chunks, 16 x 15 in two (8 and 8 features), 15 x 5 in one; the bias with the last chunk of its layer
        assert_eq!(pieces.iter().map(|p| (p.layer, p.part.map(|c| (c.1, c.2)), p.bias)).collect::<Vec<_>>(), vec![
            (0, Some((0, 8)), false), (0, Some((8, 8)), false), (0, Some((16, 8)), true),
            (1, Some((0, 8)), false), (1, Some((8, 8)), false),
            (2, None, true),
        ]);
        // a proof against the float commitment reads the chunks
        let input = floats(2 * 24, 3, 2.0);
        let proof = prove_witness(&net.witness(&input, 2)).expect("proves against the chunked floats");
        verify(&proof, &PublicInputs { model: net.float(), input }).expect("verifies");
    });
}

#[test]
fn a_certified_commitment_names_the_float_model_and_takes_the_quantized_proofs() {
    for (bits, chunk_log) in [(7, 0), (10, 0), (7, 7), (10, 6)] {
        FLOAT_CHUNK_LOG_TEST.with(|t| t.set(chunk_log));
        let net = mlp(bits);
        let (cf, cq, cc) = (net.float(), net.quantized(), net.certified());
        assert_eq!(cc.id(), cf.id(), "the id of the certified commitment is the id of the commitment of the floats");
        assert_ne!(cc.id(), cq.id());
        assert_eq!((cc.root, &cc.weight_exponents), (cq.root, &cq.weight_exponents), "the proofs are those of the quantized commitment");
        assert_eq!(cc.certificate.as_ref().unwrap().float_root, cf.root);
        cc.verify_certificate().expect("the certificate verifies");
        assert!(cq.verify_certificate().is_err() && cf.verify_certificate().is_err(), "no certificate");
        // one proof per input, made against the integers, verified against the certified commitment
        let input = floats(3 * 24, 3, 2.0);
        let proof = prove_witness(&net.witness(&input, 3).for_quantized_commitment()).expect("proves");
        verify(&proof, &PublicInputs { model: cc.clone(), input: input.clone() }).expect("verifies against the certified commitment");
        let key = VerifyingKey::new(&cc, 3).expect("the key checks the certificate");
        verify_with_key(&proof, &key, &input).expect("verifies with the key");
        // a proof against the floats is not one of this commitment
        let float = prove_witness(&net.witness(&input, 3)).unwrap();
        assert!(verify(&float, &PublicInputs { model: cc.clone(), input: input.clone() }).is_err());
        // the commitment is a document: it round-trips, with the certificate as a hexadecimal string
        let json = cc.to_json();
        assert!(json.contains("\"certificate\"") && json.contains("\"float_root\""));
        let back = ModelCommitment::from_json(&json).unwrap();
        assert_eq!(back, cc);
        back.verify_certificate().unwrap();
        assert!(!cq.to_json().contains("certificate"));
        println!("{bits} bits, chunks of 2^{chunk_log}: certificate {} bytes, commitment document {} bytes", cc.certificate.as_ref().unwrap().proof.len(), json.len());
    }
    FLOAT_CHUNK_LOG_TEST.with(|t| t.set(0));
}

#[test]
fn a_prover_keeps_the_tree_of_a_certified_model() {
    let net = mlp(7);
    let kept = ProverModel::new_certified(&net.file()).expect("certifies");
    assert_eq!(kept.commitment.id(), net.float().id());
    assert_eq!(kept.commitment.root, net.quantized().root);
    let input = floats(2 * 24, 5, 2.0);
    let proof = kept.prove_witness(&net.witness(&input, 2).for_quantized_commitment()).expect("proves with the kept tree");
    verify(&proof, &PublicInputs { model: kept.commitment.clone(), input }).expect("verifies");
    assert_eq!(ModelCommitment::new_certified(&net.file()).unwrap().id(), ModelCommitment::new(&net.file()).unwrap().id());
}

#[test]
fn convolutions_poolings_and_packed_weights_certify() {
    in_both_layouts(|| {
        let net = cnn();
        let cc = net.certified();
        assert_eq!(cc.id(), net.float().id());
        cc.verify_certificate().expect("verifies");
        let input = floats(2 * 8 * 8 * 2, 5, 2.0);
        let proof = prove_witness(&net.witness(&input, 2).for_quantized_commitment()).expect("proves");
        verify(&proof, &PublicInputs { model: cc, input }).expect("verifies");
    });
}

#[test]
fn small_large_and_all_zero_tensors_certify() {
    small_large_and_all_zero_tensors_certify_with();
    chunked(small_large_and_all_zero_tensors_certify_with);
}

fn small_large_and_all_zero_tensors_certify_with() {
    // (a model below the rows of the range table; one above; a layer of zeros, which has no exponent to justify)
    for (k, n) in [(3usize, 2usize), (40, 30)] {
        let mut net = Net::new(vec![dense(k as u32, n as u32, Activation::Relu, true), dense(n as u32, 4, Activation::None, false)], 7, 31);
        let cc = net.certified();
        assert_eq!(cc.id(), net.float().id());
        cc.verify_certificate().expect("verifies");
        net.weights[1] = vec![0.0; n * 4];
        let cc = net.certified();
        assert_eq!((cc.id(), cc.weight_exponents[1]), (net.float().id(), 127));
        cc.verify_certificate().expect("a tensor of zeros verifies");
        let input = floats(k, 5, 2.0);
        let proof = prove_witness(&net.witness(&input, 1).for_quantized_commitment()).expect("proves");
        verify(&proof, &PublicInputs { model: cc, input }).expect("verifies");
    }
}

#[test]
fn one_changed_bit_of_one_weight_is_another_model() {
    one_changed_bit_of_one_weight_is_another_model_with();
    chunked(one_changed_bit_of_one_weight_is_another_model_with);
}

fn one_changed_bit_of_one_weight_is_another_model_with() {
    let net = mlp(7);
    let cc = net.certified();
    for (l, i) in [(0usize, 0usize), (1, 77), (2, 74)] {
        let mut other = net.clone();
        other.weights[l][i] = f32::from_bits(other.weights[l][i].to_bits() ^ 1);
        // (the last bit of a float: the integers of the two models are the same)
        assert_eq!(other.quantized().root, cc.root, "weight {i} of layer {l}: the same integers");
        let oc = other.certified();
        oc.verify_certificate().unwrap();
        assert_ne!(oc.id(), cc.id(), "weight {i} of layer {l}: another model, another id");
        // and the certificate of the one is not a certificate of the other's floats
        let mut swapped = cc.clone();
        swapped.certificate.as_mut().unwrap().float_root = oc.certificate.as_ref().unwrap().float_root;
        assert_eq!(swapped.id(), oc.id());
        assert!(swapped.verify_certificate().is_err(), "the claimed float root is not the one that was certified");
        let mut swapped = oc.clone();
        swapped.certificate = cc.certificate.clone();
        assert!(swapped.verify_certificate().is_ok() && swapped.id() == cc.id(), "(the same integers: it is the commitment of the first model)");
    }
    let mut other = net.clone();
    other.biases[0][3] = f32::from_bits(other.biases[0][3].to_bits() ^ 1);
    assert_ne!(other.certified().id(), cc.id(), "a bias");
}

#[test]
fn a_tampered_certified_commitment_is_refused() {
    a_tampered_certified_commitment_is_refused_with();
    chunked(a_tampered_certified_commitment_is_refused_with);
}

fn a_tampered_certified_commitment_is_refused_with() {
    let net = mlp(7);
    let cc = net.certified();
    let input = floats(24, 3, 2.0);
    let proof = prove_witness(&net.witness(&input, 1).for_quantized_commitment()).unwrap();
    let refused = |c: &ModelCommitment, what: &str| {
        assert!(c.verify_certificate().is_err(), "{what}: the certificate");
        assert!(VerifyingKey::new(c, 1).is_err(), "{what}: the key");
        assert!(verify(&proof, &PublicInputs { model: c.clone(), input: input.clone() }).is_err(), "{what}: a proof");
    };
    let with = |f: &dyn Fn(&mut ModelCommitment)| {
        let mut c = cc.clone();
        f(&mut c);
        c
    };
    refused(&with(&|c| c.root[5] ^= 1), "another root of the integers");
    refused(&with(&|c| c.certificate.as_mut().unwrap().float_root[5] ^= 1), "another root of the floats");
    for l in 0..3 {
        refused(&with(&|c| c.weight_exponents[l] += 1), "a larger exponent");
        refused(&with(&|c| c.weight_exponents[l] -= 1), "a smaller exponent");
    }
    refused(&with(&|c| c.weight_exponents[0] = 4000), "an exponent no tensor has");
    refused(&with(&|c| c.layers.swap(0, 1)), "other layers");
    refused(&with(&|c| c.layers[1].activation = Activation::Tanh), "another activation");
    refused(&with(&|c| c.layers[0].bias = false), "no bias");
    refused(&with(&|c| c.dtype = Dtype::Bf16), "another dtype");
    refused(&with(&|c| c.activation_bits = 10), "another width");
    refused(&with(&|c| c.zero_exponents = vec![7, 7, 6]), "other exponents of the zeros");
    let len = cc.certificate.as_ref().unwrap().proof.len();
    for at in [0, 9, 40, len / 3, len / 2, len - 1] {
        refused(&with(&|c| c.certificate.as_mut().unwrap().proof[at] ^= 4), "a changed byte of the certificate");
    }
    refused(&with(&|c| c.certificate.as_mut().unwrap().proof.push(0)), "a longer certificate");
    refused(&with(&|c| c.certificate.as_mut().unwrap().proof.truncate(len - 1)), "a shorter certificate");
    refused(&with(&|c| c.certificate.as_mut().unwrap().proof.clear()), "an empty certificate");
    // the certificate of another model
    let other = Net::new(net.layers.clone(), 7, 8).certified();
    refused(&with(&|c| c.certificate = other.certificate.clone()), "the certificate of another model");
    // a certificate on the commitment of the floats
    let mut cf = net.float();
    cf.certificate = cc.certificate.clone();
    assert!(cf.verify_certificate().is_err() && VerifyingKey::new(&cf, 1).is_err());
    cc.verify_certificate().expect("(the untouched one still verifies)");
}

#[test]
fn other_integers_than_the_quantization_do_not_certify() {
    // (packed rows with one piece per tensor; a weight per row with chunks of 128 weights)
    for (rows_log, chunk_log) in [(4, 0), (0, 7)] {
        QWEIGHT_ROWS_LOG_TEST.with(|t| t.set(rows_log));
        FLOAT_CHUNK_LOG_TEST.with(|t| t.set(chunk_log));
        forgeries();
    }
    QWEIGHT_ROWS_LOG_TEST.with(|t| t.set(0));
    FLOAT_CHUNK_LOG_TEST.with(|t| t.set(0));
}

fn forgeries() {
    (|| {
        for net in [mlp(7), cnn()] {
            let (q, exps) = net.integers();
            // (a forged commitment either has no certificate at all, or one the verifier refuses: both are counted)
            let made = std::cell::Cell::new((0, 0));
            let none = |both: [Option<ModelCommitment>; 2], what: &str| {
                for c in both {
                    let (with, without) = made.get();
                    match c {
                        Some(c) => {
                            let refusal = c.verify_certificate().expect_err(&format!("{what}: a certificate that verifies"));
                            assert!(VerifyingKey::new(&c, 1).is_err(), "{what}: a key");
                            made.set((with + 1, without));
                            if with == 0 {
                                println!("  e.g. {what}: {refusal}");
                            }
                        }
                        None => made.set((with, without + 1)),
                    }
                }
            };
            // (the unchecked path itself: with the right integers it is the honest certificate)
            for honest in net.forged(Forged { q: Some(&q), ..Default::default() }) {
                let honest = honest.expect("the right integers certify");
                honest.verify_certificate().expect("verifies");
                assert_eq!(honest.id(), net.float().id());
            }
            // one integer off by one, anywhere; a sign; a swap of two weights; a value outside the range
            let layers: Vec<usize> = (0..net.layers.len()).filter(|&l| net.layers[l].weights() > 0).collect();
            for &l in &layers {
                let last = q[l].len() - 1;
                for at in [0, last / 2, last] {
                    for d in [1, -1] {
                        let mut f = q.clone();
                        f[l][at] += d;
                        none(net.forged(Forged { q: Some(&f), ..Default::default() }), "an integer off by one");
                    }
                }
                let mut f = q.clone();
                let at = (0..=last).find(|&i| f[l][i] != 0).unwrap();
                f[l][at] = -f[l][at];
                none(net.forged(Forged { q: Some(&f), ..Default::default() }), "a sign");
                // (the weights of an average pooling are all the same)
                if let Some(other) = (0..=last).find(|&i| q[l][i] != q[l][at]) {
                    let mut f = q.clone();
                    f[l].swap(at, other);
                    none(net.forged(Forged { q: Some(&f), ..Default::default() }), "two weights swapped");
                }
                let mut f = q.clone();
                f[l][at] = 200;
                none(net.forged(Forged { q: Some(&f), ..Default::default() }), "an integer outside the range");
                // another exponent with ITS quantization: consistent integers, but not at the exponent of the tensor
                for d in [-1i32, -2, 1] {
                    let mut e = exps.clone();
                    e[l] += d;
                    let mut f = q.clone();
                    f[l] = net.weights[l].iter().map(|&w| ((w as f64) * 2f64.powi(e[l])).round_ties_even() as i32).collect();
                    none(net.forged(Forged { q: Some(&f), exponents: Some(&e), ..Default::default() }), "the quantization at another exponent");
                    none(net.forged(Forged { exponents: Some(&e), ..Default::default() }), "another exponent");
                }
            }
            // another bias in the commitment of the integers
            for l in (0..net.layers.len()).filter(|&l| net.layers[l].bias) {
                let mut b = net.biases.clone();
                b[l][1] = f32::from_bits(b[l][1].to_bits() ^ 1);
                none(net.forged(Forged { biases: Some(&b), ..Default::default() }), "another bias");
            }
            let (with, without) = made.get();
            println!("{} layers: {with} forged commitments with a certificate (all refused), {without} for which no certificate could be made", net.layers.len());
            assert!(with > 0, "the verifier itself is what the forgeries are tried against");
        }
    })();
}

#[test]
fn a_forged_trace_of_the_certificate_is_refused() {
    a_forged_trace_of_the_certificate_is_refused_with();
    chunked(a_forged_trace_of_the_certificate_is_refused_with);
}

fn a_forged_trace_of_the_certificate_is_refused_with() {
    let net = mlp(7);
    let set = |f: Option<Box<dyn Fn(&Kind, &mut Vec<stwo::prover::backend::simd::column::BaseColumn>)>>| HOOK.with(|h| *h.borrow_mut() = f);
    let made = std::cell::Cell::new(0);
    let attempt = |what: &str| {
        let c = ModelCommitment::from_floats_certified(Dtype::F32, net.layers.clone(), &net.weights, &net.biases, net.bits);
        set(None);
        if let Ok(c) = c {
            made.set(made.get() + 1);
            assert!(c.verify_certificate().is_err(), "{what}: a certificate that verifies");
        }
    };
    // (the hook is reached: an untouched trace certifies)
    let seen = std::rc::Rc::new(std::cell::Cell::new(0));
    let s = seen.clone();
    set(Some(Box::new(move |_, _| s.set(s.get() + 1))));
    let c = net.certified();
    set(None);
    c.verify_certificate().unwrap();
    assert!(seen.get() >= 3 * 2 + 2, "every component with trace columns passes the hook");
    // the integer the quantization of a float yields (column 0 of its row), in the trace only
    for layer in 0..3 {
        for row in [0usize, 5] {
            set(Some(Box::new(move |kind, cols| {
                if matches!(kind, Kind::Tensor { which: Which::W, layer: l, .. } if *l == layer) {
                    let v = cols[0].at(row);
                    cols[0].set(row, v + BaseField::from(1u32));
                }
            })));
            attempt("another integer in the trace");
        }
    }
    // the float the quantization is of (columns 1 to 3: sign, significand, exponent): it is the committed one, or nothing
    for col in 1..4 {
        set(Some(Box::new(move |kind, cols| {
            if matches!(kind, Kind::Tensor { which: Which::W, layer: 1, .. }) {
                let v = cols[col].at(3);
                cols[col].set(3, v + BaseField::from(1u32));
            }
        })));
        attempt("another float in the trace");
    }
    // the multiplicities of the range table
    set(Some(Box::new(|kind, cols| {
        if matches!(kind, Kind::Table { .. }) {
            let v = cols[0].at(7);
            cols[0].set(7, v + BaseField::from(1u32));
        }
    })));
    attempt("a multiplicity of the range table");
    println!("{} forged traces gave a certificate (all refused)", made.get());
    assert!(made.get() > 0);
}

/// A committer who also writes the constants of the certificate: the weights of one input feature are "not there" on both
/// sides (their multiplicities are 0), so nothing ties the committed integers of that row to the floats. Every constraint
/// holds and the lookups cancel; the verifier knows the commitment of the true constants and refuses.
#[test]
fn other_constants_of_the_certificate_are_refused() {
    let net = mlp(7);
    let (mut q, _) = net.integers();
    let (layer, t, n) = (1usize, 2usize, 15usize);
    q[layer][t * n + 4] += 1; // a committed integer that is not the quantization of its float
    let zero = BaseField::from(0u32);
    CERTIFICATE_CONSTANTS_HOOK.with(|h| {
        *h.borrow_mut() = Some(Box::new(move |kind, pre| match kind {
            // (the float side: the multiplicity of every weight of the row; the integer side: the flag of the row)
            Kind::Tensor { layer: l, .. } if *l == layer => (0..n).for_each(|j| pre[2].set(t * n + j, zero)),
            Kind::QCert { layer: l, .. } if *l == layer => pre[1].set(t, zero),
            _ => {}
        }))
    });
    let forged = ModelCommitment::certified_unchecked(Dtype::F32, net.layers.clone(), &net.weights, &net.biases, net.bits, Forged { q: Some(&q), honest_trace: true, ..Default::default() });
    CERTIFICATE_CONSTANTS_HOOK.with(|h| *h.borrow_mut() = None);
    let forged = forged.expect("with its own constants the committer has a certificate");
    assert_ne!(forged.root, net.quantized().root, "(other integers)");
    assert_eq!(forged.id(), net.float().id(), "(under the name of the model)");
    let refusal = forged.verify_certificate().expect_err("the constants are the verifier's, not the committer's");
    assert!(refusal.to_string().contains("constants"), "{refusal}");
    assert!(VerifyingKey::new(&forged, 1).is_err());
}

/// A committer who proves a certificate over the trees of ITS model and states the roots of others: the integers of
/// another model under the name of this one, or these integers under the name of another model. The statement of the
/// certificate (and so its transcript) is the stated one; the trees in the proofs are not the stated ones.
#[test]
fn a_certificate_over_other_trees_than_the_stated_ones_is_refused() {
    let net = mlp(7);
    let other = Net::new(net.layers.clone(), 7, 8);
    let (honest, theirs) = (net.certified(), other.certified());
    let (q, f) = (honest.root, honest.certificate.as_ref().unwrap().float_root);
    let (oq, of) = (theirs.root, theirs.certificate.as_ref().unwrap().float_root);
    for (what, stated) in [("the integers of another model", (oq, f)), ("the name of another model", (q, of)), ("both of another model", (oq, of))] {
        let forged = ModelCommitment::certified_unchecked(Dtype::F32, net.layers.clone(), &net.weights, &net.biases, net.bits, Forged { stated_roots: Some(stated), ..Default::default() }).expect("a certificate is made");
        assert_eq!((forged.root, forged.certificate.as_ref().unwrap().float_root), stated);
        let refusal = forged.verify_certificate().expect_err(what);
        assert!(refusal.to_string().contains("not about the committed integers"), "{what}: {refusal}");
        assert!(VerifyingKey::new(&forged, 1).is_err(), "{what}");
    }
    // (stating its own roots, the same call is the honest certificate)
    let same = ModelCommitment::certified_unchecked(Dtype::F32, net.layers.clone(), &net.weights, &net.biases, net.bits, Forged { stated_roots: Some((q, f)), ..Default::default() }).unwrap();
    same.verify_certificate().expect("verifies");
}

fn peak_gib() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status.lines().find(|l| l.starts_with("VmHWM")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<f64>().ok()).map_or(0.0, |kb| kb / 1048576.0)
}

/// The cost of a certificate of one large layer: `K=16384 N=4096 cargo test --release --features forgery --test r22_certified
/// large -- --ignored --nocapture` (and `PROVE=1` for one proof of a forward pass against it).
#[test]
#[ignore]
fn the_certificate_of_a_large_layer() {
    let get = |name: &str, default: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    let (k, n) = (get("K", 1024), get("N", 1024));
    let net = Net::new(vec![dense(k as u32, n as u32, Activation::Relu, true)], 7, 3);
    let t = std::time::Instant::now();
    let kept = ProverModel::new_certified(&net.file()).expect("certifies");
    let cc = kept.commitment.clone();
    println!("{k} x {n} ({} weights): certified in {:.1} s, peak memory {:.1} GiB, certificate {} KiB", k * n, t.elapsed().as_secs_f64(), peak_gib(), cc.certificate.as_ref().unwrap().proof.len() / 1024);
    let t = std::time::Instant::now();
    cc.verify_certificate().expect("verifies");
    println!("certificate verified in {:.2} s (with the commitment of its constants), peak memory {:.1} GiB", t.elapsed().as_secs_f64(), peak_gib());
    let t = std::time::Instant::now();
    assert_eq!(cc.id(), net.float().id());
    println!("the id is the id of the float commitment (which took {:.1} s to make)", t.elapsed().as_secs_f64());
    if std::env::var("PROVE").is_ok() {
        let input = floats(k, 5, 2.0);
        let witness = net.witness(&input, 1).for_quantized_commitment();
        let t = std::time::Instant::now();
        let proof = kept.prove_witness(&witness).expect("proves");
        println!("a forward pass proven in {:.1} s against the kept tree, peak memory {:.1} GiB", t.elapsed().as_secs_f64(), peak_gib());
        let t = std::time::Instant::now();
        verify(&proof, &PublicInputs { model: cc, input }).expect("verifies");
        println!("verified (certificate and proof) in {:.2} s", t.elapsed().as_secs_f64());
    }
}
