//! Proof generation and verification with stwo.
//!
//! [`prove`] takes the model, the float input and the device [`Trace`], rebuilds the witness on the CPU ([`NetworkWitness::from_trace`]), converts it to
//! M31 columns and proves the constraints of [`crate::air`].
//!
//! The verifier does not need the model's weights: the model is a [`ModelCommitment`] (the architecture and a 32-byte Merkle root of the weights'
//! floats, computed once by whoever holds the model). [`verify`] checks a [`Proof`] against the commitment, the float input and the proof's public
//! statement (the exponents and the output). A [`VerifyingKey`] caches what depends only on the architecture and the batch size, so that verifying
//! many proofs of one model costs no work proportional to the model.
//!
//! The proof is not zero knowledge (stwo does not blind the trace): every proof opens the committed columns at the query positions and at one random
//! point, so the weights are hidden from a verifier only in the sense that it is never given them; enough proofs of one model reveal them.

use std::panic::{AssertUnwindSafe, catch_unwind};

use itertools::Itertools;
use num_traits::Zero;
use stwo::core::air::Component;
use stwo::core::channel::{Blake2sChannel, Channel, MerkleChannel};
use stwo::core::fields::qm31::SecureField;
use stwo::core::fri::FriParams;
use stwo::core::pcs::{CommitmentSchemeVerifier, PcsConfig, TreeVec};
use stwo::core::poly::circle::CanonicCoset;
use stwo::core::proof::StarkProof;
use stwo::core::vcs_lifted::blake2_merkle::{Blake2sMerkleChannel, Blake2sMerkleHasher};
use stwo::core::verifier::verify as stwo_verify;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::poly::circle::PolyOps;
use stwo::prover::{CommitmentSchemeProver, ComponentProver, prove as stwo_prove};
use stwo_constraint_framework::TraceLocationAllocator;
use stwo_constraint_framework::preprocessed_columns::PreProcessedColumnId;

use crate::air::spec::{self, LayerSpec};
use crate::air::kind::{CONSTANTS_TREE, log_rows};
use crate::air::trace::{model_columns, quantized_columns};
use crate::air::trace::product_claims;
use crate::air::{Kind, Lookups, NetEval, Rand, build, build_certificate_integers, build_certificate_piece, certificate_integers, certificate_layout, certificate_pieces, certificate_public_sum, check_lookup_budget, interaction_traces, layout, public_sum};
use crate::device::{Dtype, Layer};
use crate::device::Trace;
use crate::modelfile::ModelFile;
use crate::witness::{NetworkWitness, PublicInputs, WitnessError, effective};

type NetComponent = stwo_constraint_framework::FrameworkComponent<NetEval>;

/// A proof of one forward pass with its public statement.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Proof {
    /// The layers: shapes, ReLU, requantization exponent.
    pub specs: Vec<LayerSpec>,
    /// The output of the network, `[m, n_last]` floats: the values the integers of the last layer stand for, `o * 2^-e` at the
    /// exponent `e` of the output. The conversion is part of the proof (`Kind::Output`): the floats are the public statement, the
    /// integers stay inside. (Until 2026-12-16 the integers were the statement and the floats were derived from them by a method.)
    pub output: Vec<f32>,
    /// The LogUp claimed sums, one per component of [`layout`].
    pub claimed_sums: Vec<SecureField>,
    /// The claimed values of the randomized product check ([`Rand`]): per layer, `u_t = sum_j c_j w[t][j]` for every input
    /// feature and, for a layer with a bias, `beta = sum_j c_j b_j`; empty for a layer without the check (a max pooling, a
    /// depthwise convolution). Sent after the coefficients `c_j` are drawn; tied to the committed weights by the lookups.
    pub product_claims: Vec<Vec<SecureField>>,
    /// The stwo proof in its compact binary encoding (bincode); it has exactly one valid encoding.
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProveError {
    /// The witness is not a valid execution.
    Witness(String),
    /// stwo failed to prove.
    Prover(String),
    /// The proof is not valid.
    Verification(String),
    /// The proof could not be decoded.
    Decode(String),
}

impl std::fmt::Display for ProveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProveError::Witness(e) => write!(f, "invalid witness: {e}"),
            ProveError::Prover(e) => write!(f, "proving failed: {e}"),
            ProveError::Verification(e) => write!(f, "the proof is not valid: {e}"),
            ProveError::Decode(e) => write!(f, "cannot decode the proof: {e}"),
        }
    }
}

impl std::error::Error for ProveError {}

impl From<WitnessError> for ProveError {
    fn from(e: WitnessError) -> Self {
        ProveError::Witness(e.to_string())
    }
}

const LOG_BLOWUP_FACTOR: u32 = 2;
/// log2 of the number of coefficients of the last FRI layer.
const LOG_LAST_LAYER_DEGREE_BOUND: u32 = 0;

const POW_BITS: u32 = 16;
const N_QUERIES: usize = 118;
const FOLD_STEP: u32 = 1;

/// The commitment parameters for traces of at most `2^max_log_size` rows: blowup 4, 118 queries and 16 bits of proof of work.
///
/// Security (docs/audit.md, section 22). The queries are chosen for the PROVEN analysis in the unique-decoding regime: a query catches a
/// word that is farther than (1 - 1/4) / 2 from the code with probability 3/8, so 118 queries give 118 * log2(8/5) = 80 bits, and
/// 96 with the proof of work. (64 queries, the setting until 2026-12-10, gave 59.) The other terms of that analysis do not depend on
/// the queries but on the field, which has 124 bits: the lookups about 2^-93, the out-of-domain point about 2^-97, and the commit
/// phase, which is ESTIMATED, not derived, at (columns * domain) / 2^124: about 2^-89 for an ordinary statement, less for a larger
/// one. So the proof as a whole has about 89 proven bits at best, and more queries would not raise it. Under the conjectured
/// (capacity-level) soundness of FRI, which is disputed, the queries alone would be 118 * 2 + 16 bits.
/// What 118 queries cost against 64 (measured, docs/security_cost.txt): proofs 1.7 times larger, verification 1.3 to 1.5 times slower,
/// the prover's time and memory unchanged. A blow-up of 8 with 97 queries gives the same level with proofs 15 % smaller, but nearly
/// twice the prover's memory, which is what limits the size of a network.
///
/// The model tree (tree 0, stwo's "preprocessed" tree) is lifted to the size of the largest weight tensor only, so that the model commitment does not
/// depend on the batch size or on anything else of a particular proof.
fn pcs_config(max_log_size: u32, model_log_size: u32) -> PcsConfig {
    PcsConfig {
        fri_params: FriParams::new(POW_BITS, LOG_LAST_LAYER_DEGREE_BOUND, LOG_BLOWUP_FACTOR, N_QUERIES, FOLD_STEP),
        trace_lifting_log_size: max_log_size + LOG_BLOWUP_FACTOR,
        preprocessed_lifting_log_size: model_log_size + LOG_BLOWUP_FACTOR,
    }
}

/// The weights of one row of the committed quantized weights of a layer (`kind::qweight_row`: the columns of `Kind::QWeights`).
fn quantized_row(l: &Layer) -> usize {
    let randomized = !matches!(l.geo, spec::Geo::Conv { depthwise: true, .. } | spec::Geo::MaxPool { .. });
    crate::air::kind::qweight_row(l.in_features as usize, l.out_features as usize, randomized)
}

/// log2 of the rows of the largest weight tensor of `layers`.
fn model_log_size(layers: &[Layer], quantized: bool) -> u32 {
    // (the weights, a row each, and never fewer than the bias of the layer has; committed quantized they share rows
    // (`qweight_slots`), and the bias, with a row per output feature, can be the taller one)
    layers
        .iter()
        .filter(|l| l.weights() > 0)
        .map(|l| {
            // (the floats: the largest chunk of the tensor, `kind::float_chunks`)
            let rows = if quantized {
                l.weights().div_ceil(quantized_row(l))
            } else {
                crate::air::kind::float_chunks(l.in_features as usize, l.out_features as usize).iter().map(|c| c.1 * l.out_features as usize).max().unwrap_or(0)
            };
            log_rows(rows).max(if l.bias { log_rows(l.out_features as usize) } else { 0 })
        })
        .max()
        .unwrap_or(4)
}

/// A model as a verifier knows it: the architecture (public) and the commitment to the weights. `root` is the Merkle root of the columns
/// `(sign, significand, exponent)` of the floats of every weight tensor, as the device sees them (rounded to bf16 for a bf16 model), in the commitment
/// scheme of the proofs. It depends on the weights, the architecture and the parameters of the proof system, and on nothing else (not on the batch size
/// or the input), so it is computed once, by whoever holds the weights, and published.
///
/// A commitment made from other values than proper floats is still a commitment to one fixed quantized model: the constraints make every committed
/// triple a well-formed number themselves.
///
/// **The whole struct is the commitment, not `root` alone.** The Merkle root binds the values of the columns, not what they mean: the same root fits
/// other shapes, activations, layer orders and dtypes (16 weights can be a 4x4, a 2x8 or an 8x2 layer). A verifier must take `dtype` and `layers` from
/// the same trusted source as `root`. To name or compare models use [`ModelCommitment::id`], which hashes all of it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelCommitment {
    /// How the device treats floats: decides the rounding of the input.
    pub dtype: Dtype,
    pub layers: Vec<Layer>,
    pub root: [u8; 32],
    /// The bits of magnitude of the quantized activations: 7 (the default, not written then), or 10. Part of the model: it decides the
    /// arithmetic that is proven (`[-127, 127]` or `[-1023, 1023]` for the input of the network and the output of every layer).
    #[serde(default = "bits_narrow", skip_serializing_if = "is_bits_narrow")]
    pub activation_bits: u32,
    /// Per layer, the exponent an all-zero input tensor of the layer counts as (`spec::zero_input_exponent`: it depends on the bias
    /// and on the exponent of the weights, which a verifier does not have). Empty (and not written): the bits of the activations
    /// for every layer, which is what every layer without a bias has, and every layer whose bias fits at that scale.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zero_exponents: Vec<i32>,
    /// Empty (and not written): the commitment holds the FLOAT weights, and every proof shows their quantization. Otherwise the
    /// commitment holds the QUANTIZED weights (the integers `q = RNE(w * 2^kw)` in `-127 ..= 127`, one per weight) and this is
    /// the exponent `kw` of every layer (0 for a layer without weights): the model is then, by definition, these integers at
    /// these exponents, and a proof reads them as they are. Proofs of such a model are much smaller in memory (a weight costs
    /// one committed value and one range lookup, not a quantization circuit); what is given up is that the commitment no
    /// longer binds the floats the integers came from, and that it shows the exponent of every weight tensor (the power of
    /// two above its largest weight). The biases are committed as floats in both cases.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub weight_exponents: Vec<i32>,
    /// Of a commitment of quantized weights only: the proof that they ARE the quantization of the floats of a model
    /// ([`Certificate`], [`ModelCommitment::new_certified`]). With it the commitment binds the floats again: its
    /// [`ModelCommitment::id`] is the id of the commitment of the floats ([`ModelCommitment::new`]), and a verifier checks the
    /// certificate once, when it builds its [`VerifyingKey`]. The proofs are those of the quantized commitment, unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub certificate: Option<Certificate>,
}

/// The certificate of a commitment of quantized weights: "the committed integers are `RNE(w * 2^kw)` of the floats `w` committed
/// under `float_root`, `kw` is the exponent of every weight tensor (the largest with `|w| * 2^kw <= 127`), and the biases of
/// the two commitments are the same floats". Made once by whoever commits to the model; its cost is that of one proof
/// against the commitment of the floats (the quantization of every weight), which the proofs of forward passes then do not pay.
///
/// Inside it is two STARKs with one set of lookups (`air::certificate_layout`): one over the commitment of the floats, which
/// quantizes every float and yields the integers, and one over the commitment of the integers, which consumes them. (A stwo
/// proof has one tree for a committed model.) Both are in `proof`, and [`ModelCommitment::verify_certificate`] checks them
/// together: nothing outside deals with two proofs.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Certificate {
    /// The root of the commitment of the floats: `ModelCommitment::new(model).root`.
    pub float_root: [u8; 32],
    /// The claimed sums of the lookups and the stwo proof of each of the two parts (bincode; hexadecimal in JSON). One valid encoding.
    #[serde(with = "hex_bytes")]
    pub proof: Vec<u8>,
}

/// Bytes as a hexadecimal string in a readable format (JSON), as they are in a binary one.
mod hex_bytes {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8], s: S) -> Result<S::Ok, S::Error> {
        if s.is_human_readable() {
            const DIGITS: &[u8; 16] = b"0123456789abcdef";
            let mut text = String::with_capacity(2 * bytes.len());
            for b in bytes {
                text.push(DIGITS[(b >> 4) as usize] as char);
                text.push(DIGITS[(b & 15) as usize] as char);
            }
            s.serialize_str(&text)
        } else {
            s.serialize_bytes(bytes)
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        use serde::de::Error;
        if !d.is_human_readable() {
            return Ok(serde_bytes_vec(d)?);
        }
        let text = String::deserialize(d)?;
        // (lower case only: one spelling per value)
        let digit = |c: u8| match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            _ => Err(D::Error::custom("not a lower-case hexadecimal string")),
        };
        if text.len() % 2 != 0 {
            return Err(D::Error::custom("a hexadecimal string of odd length"));
        }
        text.as_bytes().chunks(2).map(|p| Ok(digit(p[0])? << 4 | digit(p[1])?)).collect()
    }

    fn serde_bytes_vec<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = Vec<u8>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("bytes")
            }
            fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Vec<u8>, E> {
                Ok(v.to_vec())
            }
            fn visit_byte_buf<E: serde::de::Error>(self, v: Vec<u8>) -> Result<Vec<u8>, E> {
                Ok(v)
            }
        }
        d.deserialize_byte_buf(V)
    }
}

fn bits_narrow() -> u32 {
    spec::BITS_NARROW
}
fn is_bits_narrow(bits: &u32) -> bool {
    *bits == spec::BITS_NARROW
}

impl ModelCommitment {
    /// Commits to a model. Needs the weights; the cost is that of committing them once (an FFT and a Merkle tree over the weight tensors).
    pub fn new(model: &ModelFile) -> Result<Self, ProveError> {
        let model = model.completed().map_err(ProveError::Witness)?;
        let weights: Vec<Vec<f32>> = model.weights.iter().map(|w| effective(w, model.dtype)).collect();
        let biases: Vec<Vec<f32>> = (0..model.layers.len()).map(|l| effective(model.bias(l), model.dtype)).collect();
        Self::from_floats_full(model.dtype, model.layers.clone(), &weights, &biases, model.activation_bits)
    }

    /// One 32-byte identifier of the model: a hash of the proof-system parameters, the dtype, the architecture and the root. Two commitments are the
    /// same model exactly if their ids are equal; this, not `root`, is what to publish or compare when a single value is wanted.
    ///
    /// A CERTIFIED commitment ([`ModelCommitment::new_certified`]) has the id of the commitment of the floats of its model,
    /// `ModelCommitment::new(model).id()`: it names the model, not the integers. That id is the model's only for a
    /// certificate that verifies ([`ModelCommitment::verify_certificate`], which [`VerifyingKey::new`] and [`verify`] run).
    pub fn id(&self) -> [u8; 32] {
        if let Some(c) = &self.certificate {
            return Self { root: c.float_root, weight_exponents: Vec::new(), certificate: None, ..self.clone() }.id();
        }
        let mut hasher = stwo::core::vcs::blake2_hash::Blake2sHasher::default();
        hasher.update(b"tt-zkml model commitment v2");
        for v in [POW_BITS, LOG_LAST_LAYER_DEGREE_BOUND, LOG_BLOWUP_FACTOR, N_QUERIES as u32, FOLD_STEP, self.dtype as u32, self.layers.len() as u32] {
            hasher.update(&v.to_le_bytes());
        }
        for l in &self.layers {
            for v in [l.in_features, l.out_features, l.activation.id(), l.activation.param_bits()] {
                hasher.update(&v.to_le_bytes());
            }
        }
        hasher.update(&self.root);
        // (a model without a bias or a skip connection has the id it always had)
        if self.layers.iter().any(|l| l.bias || l.skip_from.is_some()) {
            hasher.update(b"bias and skip connections");
            for l in &self.layers {
                hasher.update(&(l.bias as u32).to_le_bytes());
                hasher.update(&l.skip_from.map_or(i32::MIN, |s| s).to_le_bytes());
            }
        }
        // (a model of fully connected layers has the id it always had)
        if self.layers.iter().any(|l| l.geo != spec::Geo::Dense) {
            hasher.update(b"geometry");
            for l in &self.layers {
                let words: [u32; 8] = match l.geo {
                    spec::Geo::Dense => [0; 8],
                    spec::Geo::Conv { h, w, c, kh, kw, stride, depthwise, pad } => [1, h, w, c, kh, kw, stride, depthwise as u32 | pad << 1],
                    spec::Geo::Flat { h, w, c } => [2, h, w, c, 0, 0, 0, 0],
                    spec::Geo::MaxPool { h, w, c } => [3, h, w, c, 0, 0, 0, 0],
                };
                words.iter().for_each(|v| hasher.update(&v.to_le_bytes()));
            }
        }
        // (a model without branches has the id it always had)
        if self.layers.iter().any(|l| l.input_from.is_some()) {
            hasher.update(b"inputs");
            for l in &self.layers {
                hasher.update(&l.input_from.map_or(i32::MIN, |s| s).to_le_bytes());
            }
        }
        // (a model with the default width has the id it always had)
        if self.activation_bits != spec::BITS_NARROW {
            hasher.update(b"activation bits");
            hasher.update(&self.activation_bits.to_le_bytes());
        }
        // (and so has a model whose all-zero tensors have the exponent of the bits everywhere)
        if !self.zero_exponents.is_empty() {
            hasher.update(b"zero exponents");
            for z in &self.zero_exponents {
                hasher.update(&z.to_le_bytes());
            }
        }
        // (and so has a model whose commitment holds the floats of the weights)
        if self.quantized() {
            hasher.update(b"quantized weights");
            for k in &self.weight_exponents {
                hasher.update(&k.to_le_bytes());
            }
        }
        hasher.finalize().0
    }

    /// The commitment holds the quantized weights, not their floats ([`ModelCommitment::weight_exponents`]).
    pub fn quantized(&self) -> bool {
        !self.weight_exponents.is_empty()
    }

    /// [`ModelCommitment::new`] with the weights committed quantized ([`ModelCommitment::weight_exponents`]): a different
    /// commitment of the same model file, for proofs that do not repeat the quantization of the weights.
    pub fn new_quantized(model: &ModelFile) -> Result<Self, ProveError> {
        let model = model.completed().map_err(ProveError::Witness)?;
        let weights: Vec<Vec<f32>> = model.weights.iter().map(|w| effective(w, model.dtype)).collect();
        let biases: Vec<Vec<f32>> = (0..model.layers.len()).map(|l| effective(model.bias(l), model.dtype)).collect();
        Self::from_floats_quantized(model.dtype, model.layers.clone(), &weights, &biases, model.activation_bits)
    }

    /// [`ModelCommitment::from_floats_full`] with the weights committed quantized ([`ModelCommitment::weight_exponents`]).
    pub fn from_floats_quantized(dtype: Dtype, layers: Vec<Layer>, weights: &[Vec<f32>], biases: &[Vec<f32>], activation_bits: u32) -> Result<Self, ProveError> {
        Self::commit(dtype, layers, weights, biases, activation_bits, true, None)
    }

    /// [`ModelCommitment::commit_tree`] without the tree.
    fn commit(dtype: Dtype, layers: Vec<Layer>, weights: &[Vec<f32>], biases: &[Vec<f32>], activation_bits: u32, quantized: bool, forced: Option<&[Vec<i32>]>) -> Result<Self, ProveError> {
        Self::commit_tree(dtype, layers, weights, biases, activation_bits, quantized, forced).map(|(commitment, _)| commitment)
    }

    /// A quantized commitment whose integers are given, whatever they are (also outside `-127 ..= 127`): for the tests of a
    /// malicious committer (feature `forgery`). `weights` gives the exponents.
    #[cfg(feature = "forgery")]
    #[doc(hidden)]
    pub fn from_integers_unchecked(dtype: Dtype, layers: Vec<Layer>, weights: &[Vec<f32>], biases: &[Vec<f32>], activation_bits: u32, q: &[Vec<i32>]) -> Result<Self, ProveError> {
        Self::commit(dtype, layers, weights, biases, activation_bits, true, Some(q))
    }

    /// The exponent an all-zero input tensor of layer `l` counts as (`LayerSpec::zin`).
    pub fn zero_exponent(&self, l: usize) -> i32 {
        self.zero_exponents.get(l).copied().unwrap_or(self.activation_bits as i32)
    }

    /// The commitment as a small JSON document (the architecture and the root).
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("a commitment serializes")
    }

    pub fn from_json(text: &str) -> Result<Self, ProveError> {
        serde_json::from_str(text).map_err(|e| ProveError::Decode(e.to_string()))
    }

    /// Commits to weights that are already the floats the device sees.
    pub fn from_floats(dtype: Dtype, layers: Vec<Layer>, weights: &[Vec<f32>]) -> Result<Self, ProveError> {
        Self::from_floats_with(dtype, layers, weights, spec::BITS_NARROW)
    }

    /// [`ModelCommitment::from_floats`] for a model whose activations have `activation_bits` bits of magnitude (7 or 10).
    pub fn from_floats_with(dtype: Dtype, layers: Vec<Layer>, weights: &[Vec<f32>], activation_bits: u32) -> Result<Self, ProveError> {
        Self::from_floats_full(dtype, layers, weights, &[], activation_bits)
    }

    /// [`ModelCommitment::from_floats_with`] with the biases (as the device sees them): `biases[l]` for a layer with a bias, empty for
    /// the others (the slice may be shorter than the layers). The bias of a layer is committed right after its weights.
    pub fn from_floats_full(dtype: Dtype, layers: Vec<Layer>, weights: &[Vec<f32>], biases: &[Vec<f32>], activation_bits: u32) -> Result<Self, ProveError> {
        Self::commit(dtype, layers, weights, biases, activation_bits, false, None)
    }

    /// The commitment and the committed tree itself (the columns of the model extended, and their Merkle tree: what every
    /// proof of the model has as its first tree, [`ProverModel`]).
    /// `forced`: the integers to commit instead of the quantization of the weights (the tests of the feature `forgery`).
    fn commit_tree(dtype: Dtype, layers: Vec<Layer>, weights: &[Vec<f32>], biases: &[Vec<f32>], activation_bits: u32, quantized: bool, forced: Option<&[Vec<i32>]>) -> Result<(Self, ModelTree), ProveError> {
        let bad = |s: &str| Err(ProveError::Witness(s.to_string()));
        let bias_of = |l: usize| biases.get(l).map_or(&[][..], |b| b.as_slice());
        if layers.iter().enumerate().any(|(l, y)| bias_of(l).len() != if y.bias { y.out_features as usize } else { 0 }) || biases.len() > layers.len() {
            return bad("the biases do not have the shapes of the layers (one value per output feature of a layer with a bias, none for the others)");
        }
        if biases.iter().flatten().any(|v| !v.is_finite()) {
            return bad("the biases must be finite");
        }
        if layers.is_empty() || layers.len() != weights.len() {
            return bad("a model needs at least one layer, and one weight tensor per layer");
        }
        if layers.iter().zip(weights).any(|(l, w)| l.in_features == 0 || l.out_features == 0 || w.len() != l.weights()) {
            return bad("the weights do not have the shapes of the layers");
        }
        if weights.iter().flatten().any(|v| !v.is_finite()) {
            return bad("the weights must be finite");
        }
        // A model that no proof can exist for is refused here, not at the first proof: the layers must chain and respect the limits, and every weight
        // tensor must be quantizable (not made of only tiny non-zero values, and with a quantization shift of at least 1 for every element).
        // (a commitment of the floats may have the layers the quantized one may have: a large tensor is committed in chunks,
        // and can be certified chunk by chunk; a PROOF against the floats has the smaller limit, `spec::validate`)
        spec::validate(&shape_specs(&layers, 1, activation_bits, true)).map_err(|e| ProveError::Witness(e.to_string()))?;
        for (l, w) in weights.iter().enumerate() {
            if layers[l].weights() == 0 {
                continue; // (a max pooling)
            }
            let k = spec::pot_exponent(w.iter().fold(0.0f32, |a, v| a.max(v.abs())));
            let unquantizable = w.iter().any(|&v| {
                let (_, m, ep) = crate::witness::float_parts(v);
                m != 0 && (k >= 127 || crate::witness::shift_of(ep, k) < 1)
            });
            if unquantizable || !(-122..=127).contains(&k) {
                return Err(ProveError::Witness(format!("the weights of layer {l} cannot be quantized by the circuit (only tiny non-zero values, or a range of values that is too wide)")));
            }
        }
        let model_log = model_log_size(&layers, quantized);
        let twiddles = twiddles(model_log);
        let mut scheme = CommitmentSchemeProver::<SimdBackend, Blake2sMerkleChannel>::new(pcs_config(model_log, model_log), &twiddles);
        let mut tree = scheme.tree_builder();
        // per layer: the columns of its weights, then (a layer with a bias) the columns of its bias: the order in which the components of
        // the proofs read them (`Kind::model_ids` over `layout`)
        tree.extend_evals(layers.iter().zip(weights).enumerate().filter(|(_, (y, _))| y.weights() > 0).flat_map(|(l, (y, w))| {
            // (the floats of the weights, a row each; or their integers, `slots` to a row: what the witness of a proof has,
            // `NetworkWitness::q_w`, in the columns of `Kind::QWeights`)
            let eval = |log: u32, c| stwo::prover::poly::circle::CircleEvaluation::new(CanonicCoset::new(log).circle_domain(), c);
            let mut columns = if quantized {
                let slots = quantized_row(y);
                let log = log_rows(y.weights().div_ceil(slots));
                let scaler = 2f32.powi(spec::pot_exponent(w.iter().fold(0.0f32, |a, v| a.max(v.abs()))));
                let q: Vec<i32> = forced.map_or_else(|| w.iter().map(|&v| crate::witness::quantize(v, scaler, Dtype::F32)).collect(), |f| f[l].clone());
                quantized_columns(&q, slots, 1 << log).into_iter().map(|c| eval(log, c)).collect_vec()
            } else {
                // (a chunk of input features at a time, each its own three columns: `kind::float_chunks`)
                let n = y.out_features as usize;
                crate::air::kind::float_chunks(y.in_features as usize, n)
                    .into_iter()
                    .flat_map(|(first, features)| {
                        let log = log_rows(features * n);
                        model_columns(&w[first * n..(first + features) * n], 1 << log).into_iter().map(move |c| eval(log, c))
                    })
                    .collect_vec()
            };
            if y.bias {
                let log = log_rows(y.out_features as usize);
                let domain = CanonicCoset::new(log).circle_domain();
                columns.extend(model_columns(bias_of(l), 1 << log).into_iter().map(move |c| stwo::prover::poly::circle::CircleEvaluation::new(domain, c)));
            }
            columns
        }).collect_vec());
        tree.commit(&mut Blake2sChannel::default());
        // the exponent an all-zero input tensor of each layer counts as: from its bias and the exponent of its weights
        let zs: Vec<i32> = (0..layers.len())
            .map(|l| if layers[l].weights() == 0 { activation_bits as i32 } else { spec::zero_input_exponent(bias_of(l), spec::pot_exponent(weights[l].iter().fold(0.0f32, |a, v| a.max(v.abs()))), activation_bits) })
            .collect();
        let zero_exponents = if zs.iter().all(|&z| z == activation_bits as i32) { Vec::new() } else { zs };
        let weight_exponents = if quantized {
            (0..layers.len()).map(|l| if layers[l].weights() == 0 { 0 } else { spec::pot_exponent(weights[l].iter().fold(0.0f32, |a, v| a.max(v.abs()))) }).collect()
        } else {
            Vec::new()
        };
        let root = scheme.roots()[0].0;
        let Some(stwo::core::utils::MaybeOwned::Owned(tree)) = scheme.trees.0.pop() else { unreachable!("the tree committed above") };
        Ok((Self { dtype, layers, root, activation_bits, zero_exponents, weight_exponents, certificate: None }, tree))
    }

    /// Commits to a model for proofs that read the QUANTIZED weights ([`ModelCommitment::new_quantized`]: the same root,
    /// the same proofs) and certifies that those integers are the quantization of the model's floats ([`Certificate`]).
    /// The result names the float model: its [`ModelCommitment::id`] is `ModelCommitment::new(model).id()`.
    ///
    /// The cost, once per model: about that of one proof against the commitment of the floats (time and memory follow the
    /// number of weights; the whole model is certified in one proof).
    pub fn new_certified(model: &ModelFile) -> Result<Self, ProveError> {
        let model = model.completed().map_err(ProveError::Witness)?;
        let weights: Vec<Vec<f32>> = model.weights.iter().map(|w| effective(w, model.dtype)).collect();
        let biases: Vec<Vec<f32>> = (0..model.layers.len()).map(|l| effective(model.bias(l), model.dtype)).collect();
        Self::from_floats_certified(model.dtype, model.layers.clone(), &weights, &biases, model.activation_bits)
    }

    /// [`ModelCommitment::new_certified`] from the floats as the device sees them.
    pub fn from_floats_certified(dtype: Dtype, layers: Vec<Layer>, weights: &[Vec<f32>], biases: &[Vec<f32>], activation_bits: u32) -> Result<Self, ProveError> {
        Self::certify(dtype, layers, weights, biases, activation_bits, None).map(|(commitment, _)| commitment)
    }

    /// A certified commitment by a malicious committer (the tests of the feature `forgery`): the integers, the stated
    /// exponents or the biases of the quantized commitment are the given ones, whatever they are, and the certificate is
    /// made without the consistency checks. It does not verify unless they are the right ones.
    #[cfg(feature = "forgery")]
    #[doc(hidden)]
    pub fn certified_unchecked(dtype: Dtype, layers: Vec<Layer>, weights: &[Vec<f32>], biases: &[Vec<f32>], activation_bits: u32, forged: Forged) -> Result<Self, ProveError> {
        Self::certify(dtype, layers, weights, biases, activation_bits, Some(forged)).map(|(commitment, _)| commitment)
    }

    /// The certified commitment and the tree of the quantized weights (what a prover keeps: [`ProverModel::new_certified`]).
    fn certify(dtype: Dtype, layers: Vec<Layer>, weights: &[Vec<f32>], biases: &[Vec<f32>], activation_bits: u32, forged: Option<Forged>) -> Result<(Self, ModelTree), ProveError> {
        let forged = forged.unwrap_or_default();
        let checked = forged.q.is_none() && forged.exponents.is_none() && forged.biases.is_none();
        let stated = forged.stated_roots;
        let q_biases = forged.biases.unwrap_or(biases);
        let (mut commitment, qtree) = Self::commit_tree(dtype, layers.clone(), weights, q_biases, activation_bits, true, forged.q)?;
        let (float, ftree) = Self::commit_tree(dtype, layers, weights, biases, activation_bits, false, None)?;
        if let Some(exponents) = forged.exponents {
            commitment.weight_exponents = exponents.to_vec();
        }
        // (the float commitment states what an all-zero tensor counts as; a forged bias does not change the statement)
        commitment.zero_exponents = float.zero_exponents.clone();
        let honest: Vec<Vec<i32>> = weights.iter().map(|w| quantized_weights(w)).collect();
        let committed = forged.q.unwrap_or(&honest);
        // (the integers in the trace of the quantization: the committed ones, or those the floats do quantize to)
        let traced = if forged.honest_trace { &honest } else { committed };
        let float_root = stated.map_or(float.root, |r| r.1);
        if let Some((root, _)) = stated {
            commitment.root = root;
        }
        let proof = prove_certificate(&commitment, float_root, &qtree, &ftree, weights, [q_biases, biases], [committed, traced], checked)?;
        commitment.certificate = Some(Certificate { float_root, proof });
        Ok((commitment, qtree))
    }

    /// The layers of the statement of the certificate: the shapes, and the stated exponent of every weight tensor.
    fn certificate_specs(&self) -> Result<Vec<LayerSpec>, ProveError> {
        let bad = |s: &str| Err(ProveError::Verification(s.to_string()));
        if self.weight_exponents.len() != self.layers.len() {
            return bad("a certificate is of a commitment of quantized weights, which states the exponent of every weight tensor");
        }
        if self.layers.iter().all(|l| l.weights() == 0) {
            return bad("a model without weights has nothing to certify");
        }
        let mut specs = shape_specs(&self.layers, 1, self.activation_bits, true);
        spec::validate(&specs).map_err(|e| ProveError::Verification(e.to_string()))?;
        // (the weights that are read one by one are not in rows of input features: such a tensor is one piece)
        if specs.iter().any(|s| !s.is_max_pool() && !s.randomized() && crate::air::kind::float_chunks(s.k, s.n).len() > 1) {
            return bad("a depthwise convolution of more weights than one chunk of the float commitment cannot be certified");
        }
        for ((s, l), &k) in specs.iter_mut().zip(&self.layers).zip(&self.weight_exponents) {
            if l.weights() == 0 {
                continue;
            }
            // (the exponents a quantizable tensor has, `commit_tree`; 127: an all-zero tensor)
            if !(-122..=127).contains(&k) {
                return bad("the commitment states an exponent of the weights that no weight tensor has");
            }
            s.kw = k;
        }
        Ok(specs)
    }

    /// Checks the certificate of the commitment: the committed integers (`root`) are the quantization of the floats committed
    /// under `certificate.float_root`, at the stated exponents. Needs no weights. [`VerifyingKey::new`] runs it (so does
    /// [`verify`]); the cost is a STARK verification per piece (a layer, or a chunk of a large one) and one for the
    /// integers, and, like every key of a commitment of floats, a commitment of the constants of the statement (index
    /// columns of the size of the model).
    pub fn verify_certificate(&self) -> Result<(), ProveError> {
        let fail = |s: &str| Err(ProveError::Verification(s.to_string()));
        let Some(cert) = &self.certificate else { return fail("the commitment has no certificate") };
        let specs = self.certificate_specs()?;
        let pieces = certificate_pieces(&specs);
        // the proofs: a piece after the other over the commitment of the floats, then the one over the commitment of the integers
        let (float_ids, float_logs) = model_columns_of(&self.layers, self.activation_bits, false);
        let (integer_ids, integer_logs) = model_columns_of(&self.layers, self.activation_bits, true);
        let (float_model_log, integer_model_log) = (model_log_size(&self.layers, false), model_log_size(&self.layers, true));
        let mut sides = Vec::with_capacity(pieces.len() + 1);
        let all = pieces.iter().map(|piece| (certificate_layout(&specs, piece), false)).chain([(certificate_integers(&specs), true)]);
        for (kinds, quantized) in all {
            let (ids, logs, model_log, root) = if quantized { (&integer_ids, &integer_logs, integer_model_log, self.root) } else { (&float_ids, &float_logs, float_model_log, cert.float_root) };
            check_lookup_budget(&kinds).map_err(ProveError::Verification)?;
            let max_log = max_log_size(&kinds);
            let shape_comps = components_of(&kinds, ids, &Lookups::dummy(), &Rand::dummy(&[]), &vec![SecureField::zero(); kinds.len()]);
            let mut sizes = TreeVec::concat_cols(shape_comps.iter().map(|c| c.trace_log_degree_bounds()));
            // (the first tree is the whole committed model, of which the proof reads its own columns)
            sizes[0] = logs.clone();
            sides.push(CertificateSide { kinds, ids, max_log, model_log, root, shape_comps, sizes });
        }
        let limit: usize = sides.iter().map(|s| max_proof_bytes(s.sizes.iter().map(|t| t.len()).sum(), s.max_log.max(s.model_log)) + 16 * s.kinds.len() + 64).sum::<usize>() + 64;
        if cert.proof.len() > limit {
            return Err(ProveError::Decode(format!("the certificate has {} bytes, more than a certificate of this model can have ({limit})", cert.proof.len())));
        }
        let parts: Vec<CertificatePart> = bincode::deserialize(&cert.proof).map_err(|e| ProveError::Decode(e.to_string()))?;
        if bincode::serialize(&parts).map_err(|e| ProveError::Decode(e.to_string()))? != cert.proof {
            return Err(ProveError::Decode("the certificate is not in its canonical encoding".into()));
        }
        if parts.len() != sides.len() {
            return Err(ProveError::Decode("the certificate does not have the proofs of the pieces of this model".into()));
        }
        for (side, (sums, stark)) in sides.iter().zip(&parts) {
            if sums.len() != side.kinds.len() || !sums.iter().all(canonical) {
                return Err(ProveError::Decode("the certificate does not have one reduced claimed sum per component".into()));
            }
            if stark.config != side.config() {
                return Err(ProveError::Decode("the certificate states other commitment parameters than the verifier's".into()));
            }
            check_last_layer(stark).map_err(ProveError::Decode)?;
            check_structure(stark, &side.shape_comps, &side.sizes, side.sizes[0].len(), side.max_log).map_err(ProveError::Verification)?;
            // the two trees the verifier knows: the commitment (of the floats, of the integers) and the constants of the statement
            if stark.commitments[0].0 != side.root {
                return fail("the certificate is not about the committed integers and the float commitment it names");
            }
            if stark.commitments[CONSTANTS_TREE].0 != constants_root(&side.kinds, side.max_log, side.model_log) {
                return fail("the commitment of the constants of the certificate is not the one of this model");
            }
        }
        // one transcript up to the lookups: the statement (with both committed models), then the trace of every proof
        let channel = &mut Blake2sChannel::default();
        mix_certificate(channel, self, &cert.float_root, parts.len());
        for (_, stark) in &parts {
            Blake2sMerkleChannel::mix_hash(channel, stark.commitments[1]);
        }
        let lookups = Lookups::draw(channel);
        // every integer the quantization of a float yields is consumed by the committed integer at its place, and every bias
        let total: SecureField = parts.iter().flat_map(|(sums, _)| sums.iter().copied()).sum::<SecureField>() + certificate_public_sum(&specs, &lookups);
        if total != SecureField::zero() {
            return fail("the lookups of the certificate do not cancel: the committed integers are not the quantization of the committed floats");
        }
        for (number, (side, (sums, stark))) in sides.iter().zip(parts).enumerate() {
            // (from here each proof has its own transcript: its number, its claimed sums, its lookup columns, its constants)
            let channel = &mut channel.clone();
            channel.mix_u32s(&[number as u32 + 1]);
            channel.mix_felts(&sums);
            let scratch = &mut Blake2sChannel::default();
            let mut scheme = CommitmentSchemeVerifier::<Blake2sMerkleChannel>::new(side.config());
            scheme.commit(stark.commitments[0], &side.sizes[0], scratch);
            scheme.commit(stark.commitments[1], &side.sizes[1], scratch);
            scheme.commit(stark.commitments[2], &side.sizes[2], channel);
            scheme.commit(stark.commitments[CONSTANTS_TREE], &side.sizes[CONSTANTS_TREE], channel);
            let comps = components_of(&side.kinds, side.ids, &lookups, &Rand::dummy(&[]), &sums);
            let refs = comps.iter().map(|c| c as &dyn Component).collect_vec();
            let (pre_positions, positions) = query_positions(&stark, &side.sizes, side.config(), side.max_log, channel.clone()).map_err(ProveError::Verification)?;
            check_queried_rows(&stark, &pre_positions, &positions)?;
            match catch_unwind(AssertUnwindSafe(|| stwo_verify(&refs, channel, &mut scheme, stark))) {
                Ok(result) => result.map_err(|e| ProveError::Verification(format!("the certificate: {e:?}")))?,
                Err(_) => return fail("the certificate is malformed (the stwo verifier rejected its structure)"),
            }
        }
        Ok(())
    }
}

/// The claimed sums and the stwo proof of one proof of a certificate (a piece over the floats, or the integers).
type CertificatePart = (Vec<SecureField>, StarkProof<Blake2sMerkleHasher>);

/// One proof of a certificate as its verifier prepares it: its components, their sizes, and its committed model.
struct CertificateSide<'a> {
    kinds: Vec<Kind>,
    /// all the columns of the committed model
    ids: &'a [String],
    max_log: u32,
    model_log: u32,
    root: [u8; 32],
    shape_comps: Vec<NetComponent>,
    sizes: TreeVec<Vec<u32>>,
}

impl CertificateSide<'_> {
    fn config(&self) -> PcsConfig {
        pcs_config(self.max_log, self.model_log)
    }
}

/// What a malicious committer commits to instead of the quantization of the model (the tests of the feature `forgery`):
/// the integers of every weight tensor, the exponents it states, the biases of the quantized commitment.
#[doc(hidden)]
#[derive(Default, Clone, Copy)]
pub struct Forged<'a> {
    pub q: Option<&'a [Vec<i32>]>,
    pub exponents: Option<&'a [i32]>,
    pub biases: Option<&'a [Vec<f32>]>,
    /// The trace of the quantization holds the integers the floats do quantize to (a certificate can then be made: every
    /// constraint holds; only the committed integers differ), not the forged ones.
    pub honest_trace: bool,
    /// The roots the commitment STATES (of the integers, of the floats), while the certificate is proven over the trees
    /// of the model: a certificate "of" commitments the committer has no proof about.
    pub stated_roots: Option<([u8; 32], [u8; 32])>,
}

/// The integers of a weight tensor: `RNE(w * 2^k)` at the exponent of the tensor.
fn quantized_weights(w: &[f32]) -> Vec<i32> {
    let scaler = 2f32.powi(spec::pot_exponent(w.iter().fold(0.0f32, |a, v| a.max(v.abs()))));
    w.iter().map(|&v| crate::witness::quantize(v, scaler, Dtype::F32)).collect()
}

/// Binds the statement of a certificate to its transcript: the model (as the id of its float commitment: the architecture,
/// the dtype, the root of the floats), the root of the integers, the stated exponents and the number of its proofs.
fn mix_certificate(channel: &mut Blake2sChannel, model: &ModelCommitment, float_root: &[u8; 32], proofs: usize) {
    let float_id = ModelCommitment { root: *float_root, weight_exponents: Vec::new(), certificate: None, ..model.clone() }.id();
    let mut words: Vec<u32> = b"tt-zkml cert v3 ".chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    words.extend([POW_BITS, LOG_LAST_LAYER_DEGREE_BOUND, LOG_BLOWUP_FACTOR, N_QUERIES as u32, FOLD_STEP]);
    words.extend(float_id.chunks(4).chain(float_root.chunks(4)).chain(model.root.chunks(4)).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    words.push(model.weight_exponents.len() as u32);
    words.extend(model.weight_exponents.iter().map(|&k| k as u32));
    words.push(proofs as u32);
    channel.mix_u32s(&words);
}

/// Proves the certificate of the quantized commitment `model` (not yet certified) from the two committed trees.
/// `biases`, `q`: of the quantized commitment and of the part over the floats (the same, unless a test forges one).
///
/// The quantization of the floats is proven a piece (a layer, or a chunk of a large one) after the other, so the memory is
/// that of the largest piece. All the proofs have the same lookups, which are drawn after the trace of every one of them
/// is committed: the trace of a piece is therefore built and committed first (and dropped), and built again when the piece
/// is proven.
#[allow(clippy::too_many_arguments)]
fn prove_certificate(model: &ModelCommitment, float_root: [u8; 32], qtree: &ModelTree, ftree: &ModelTree, weights: &[Vec<f32>], biases: [&[Vec<f32>]; 2], q: [&[Vec<i32>]; 2], checked: bool) -> Result<Vec<u8>, ProveError> {
    use crate::profile::stage;
    use stwo::core::utils::MaybeOwned::Borrowed;
    crate::profile::start();
    let specs = model.certificate_specs().map_err(|e| ProveError::Witness(e.to_string()))?;
    let pieces = certificate_pieces(&specs);
    let (float_ids, _) = model_columns_of(&model.layers, model.activation_bits, false);
    let (integer_ids, _) = model_columns_of(&model.layers, model.activation_bits, true);
    let (float_model_log, integer_model_log) = (model_log_size(&model.layers, false), model_log_size(&model.layers, true));
    let rand = Rand::dummy(&[]);
    let scratch = &mut Blake2sChannel::default();
    let channel = &mut Blake2sChannel::default();
    mix_certificate(channel, model, &float_root, pieces.len() + 1);

    // ---- the trace of every proof, committed on the one transcript ----
    let mut roots = Vec::with_capacity(pieces.len());
    for piece in &pieces {
        let kinds = certificate_layout(&specs, piece);
        check_lookup_budget(&kinds).map_err(ProveError::Witness)?;
        let trace = build_certificate_piece(&specs, piece, weights, biases[1], q[1], checked)?;
        let log = max_log_size(&kinds);
        let twiddles = twiddles(log);
        let mut scheme = CommitmentSchemeProver::<SimdBackend, Blake2sMerkleChannel>::new(pcs_config(log, float_model_log), &twiddles);
        scheme.commit_tree(Borrowed(ftree), scratch);
        let mut tree = scheme.tree_builder();
        tree.extend_evals(trace.components.iter().flat_map(|c| c.base_evals()).collect_vec());
        tree.commit(channel);
        roots.push(scheme.roots()[1]);
    }
    stage("certificate: the trace of every piece committed");
    let integer_kinds = certificate_integers(&specs);
    check_lookup_budget(&integer_kinds).map_err(ProveError::Witness)?;
    let integer_trace = build_certificate_integers(&specs, biases[0], q[0]);
    let integer_log = max_log_size(&integer_kinds);
    let integer_twiddles = twiddles(integer_log);
    let mut integer_scheme = CommitmentSchemeProver::<SimdBackend, Blake2sMerkleChannel>::new(pcs_config(integer_log, integer_model_log), &integer_twiddles);
    integer_scheme.commit_tree(Borrowed(qtree), scratch);
    let mut tree = integer_scheme.tree_builder();
    tree.extend_evals(integer_trace.components.iter().flat_map(|c| c.base_evals()).collect_vec());
    tree.commit(channel);
    let lookups = Lookups::draw(channel);

    // ---- every proof, from there on its own transcript: its number, its claimed sums, its lookup columns, its constants ----
    let finish = |number: usize, kinds: &[Kind], ids: &[String], trace: crate::air::NetworkTrace, mut scheme: CommitmentSchemeProver<'_, SimdBackend, Blake2sMerkleChannel>| -> Result<CertificatePart, ProveError> {
        let (interaction, sums) = interaction_traces(&trace, &lookups, &rand);
        let channel = &mut channel.clone();
        channel.mix_u32s(&[number as u32 + 1]);
        channel.mix_felts(&sums);
        let mut tree = scheme.tree_builder();
        tree.extend_evals(interaction);
        tree.commit(channel);
        let mut tree = scheme.tree_builder();
        tree.extend_evals(trace.components.iter().flat_map(|c| c.pre_evals()).collect_vec());
        tree.commit(channel);
        drop(trace);
        let comps = components_of(kinds, ids, &lookups, &rand, &sums);
        let refs = comps.iter().map(|c| c as &dyn ComponentProver<SimdBackend>).collect_vec();
        let proof = stwo_prove::<SimdBackend, Blake2sMerkleChannel>(&refs, channel, scheme).map_err(|e| ProveError::Prover(format!("{e:?}")))?;
        Ok((sums, proof))
    };
    let mut parts: Vec<CertificatePart> = Vec::with_capacity(pieces.len() + 1);
    for (number, piece) in pieces.iter().enumerate() {
        let kinds = certificate_layout(&specs, piece);
        let trace = build_certificate_piece(&specs, piece, weights, biases[1], q[1], checked)?;
        let log = max_log_size(&kinds);
        let twiddles = twiddles(log);
        let mut scheme = CommitmentSchemeProver::<SimdBackend, Blake2sMerkleChannel>::new(pcs_config(log, float_model_log), &twiddles);
        scheme.commit_tree(Borrowed(ftree), scratch);
        let mut tree = scheme.tree_builder();
        tree.extend_evals(trace.components.iter().flat_map(|c| c.base_evals()).collect_vec());
        tree.commit(scratch);
        if scheme.roots()[1] != roots[number] {
            return Err(ProveError::Prover("the trace of a piece of the certificate is not the one that was committed".into()));
        }
        parts.push(finish(number, &kinds, &float_ids, trace, scheme)?);
        stage(&format!("certificate: piece {} of {} (layer {}{})", number + 1, pieces.len(), piece.layer, piece.part.map_or(String::new(), |p| format!(", chunk {}", p.0))));
    }
    parts.push(finish(pieces.len(), &integer_kinds, &integer_ids, integer_trace, integer_scheme)?);
    stage("certificate: the integers");
    bincode::serialize(&parts).map_err(|e| ProveError::Prover(e.to_string()))
}

/// The root of the tree of the constants of the statement of `kinds`, as a proof has it: not its first tree (that is the
/// model), and only the first tree has its own lifting size: an empty first tree (which must have lifting size 0), then the
/// constants at the lifting size of the trace.
fn constants_root(kinds: &[Kind], max_log: u32, model_log: u32) -> [u8; 32] {
    let twiddles = twiddles(max_log);
    let config = PcsConfig { preprocessed_lifting_log_size: 0, ..pcs_config(max_log, model_log) };
    let mut scheme = CommitmentSchemeProver::<SimdBackend, Blake2sMerkleChannel>::new(config, &twiddles);
    let scratch = &mut Blake2sChannel::default();
    let mut tree = scheme.tree_builder();
    tree.extend_evals(vec![]);
    tree.commit(scratch);
    let mut tree = scheme.tree_builder();
    tree.extend_evals(constants_evals(kinds));
    tree.commit(scratch);
    scheme.roots()[1].0
}

/// Every column of a tree of a proof is given at the query positions, and where several queries fall on one leaf of the
/// smaller first tree, the copies of the row agree (stwo asserts it).
fn check_queried_rows(stark: &StarkProof<Blake2sMerkleHasher>, pre_positions: &[usize], positions: &[usize]) -> Result<(), ProveError> {
    let fail = |s: &str| Err(ProveError::Verification(s.to_string()));
    for (tree, columns) in stark.queried_values.iter().enumerate() {
        let tree_positions = if tree == 0 { pre_positions } else { positions };
        if columns.iter().any(|c| c.len() != tree_positions.len()) {
            return fail("the proof does not have one queried value per query position");
        }
        let mut first: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for (idx, &pos) in tree_positions.iter().enumerate() {
            let seen = *first.entry(pos).or_insert(idx);
            if seen != idx && columns.iter().any(|c| c[seen] != c[idx]) {
                return fail("the proof gives two different rows for one query position");
            }
        }
    }
    Ok(())
}

type ModelTree = stwo::prover::pcs::CommitmentTreeProver<SimdBackend, Blake2sMerkleChannel>;

/// What a PROVER keeps of a model between proofs: its commitment, and the committed tree itself. Every proof of a model has
/// the same first tree (the columns of the model, extended, and their Merkle tree; its root is the commitment). Built here
/// once, it is handed to every proof as it is ([`ProverModel::prove`], [`ProverModel::prove_witness`]) instead of being
/// built again. Nothing changes for a verifier: the proofs are the ones [`prove`] makes, byte for byte.
///
/// It holds the extended columns of the model in memory (four field elements per committed value, and the hashes).
pub struct ProverModel {
    pub commitment: ModelCommitment,
    tree: ModelTree,
    /// of the floats of the model as the device sees them: a witness of another model is refused before a proof is made
    fingerprint: u64,
}

/// A checksum of the weights and biases of a model as the device sees them (not cryptographic: it tells a prover's own mistake).
fn model_fingerprint(weights: &[Vec<f32>], biases: &[Vec<f32>]) -> u64 {
    use rayon::prelude::*;
    let tensor = |t: &Vec<f32>| -> u64 {
        t.par_chunks(1 << 16)
            .enumerate()
            .map(|(c, chunk)| chunk.iter().fold(0xCBF2_9CE4_8422_2325u64 ^ c as u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x0100_0000_01B3)))
            // (a sum: the chunks are combined in whatever order the threads finish, and each has its own number in it)
            .reduce(|| 0, |a, b| a.wrapping_add(b))
    };
    weights.iter().chain(biases).fold(weights.len() as u64, |h, t| (h ^ tensor(t) ^ t.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

impl ProverModel {
    /// For proofs against the commitment of the floats ([`ModelCommitment::new`]).
    pub fn new(model: &ModelFile) -> Result<Self, ProveError> {
        Self::build(model, false)
    }

    /// For proofs against the commitment of the quantized weights ([`ModelCommitment::new_quantized`]).
    pub fn new_quantized(model: &ModelFile) -> Result<Self, ProveError> {
        Self::build(model, true)
    }

    /// For proofs against the certified commitment ([`ModelCommitment::new_certified`]): makes the certificate (once; the
    /// cost of one proof against the commitment of the floats) and keeps the tree of the quantized weights.
    pub fn new_certified(model: &ModelFile) -> Result<Self, ProveError> {
        let model = model.completed().map_err(ProveError::Witness)?;
        let weights: Vec<Vec<f32>> = model.weights.iter().map(|w| effective(w, model.dtype)).collect();
        let biases: Vec<Vec<f32>> = (0..model.layers.len()).map(|l| effective(model.bias(l), model.dtype)).collect();
        let fingerprint = model_fingerprint(&weights, &biases);
        let (commitment, tree) = ModelCommitment::certify(model.dtype, model.layers.clone(), &weights, &biases, model.activation_bits, None)?;
        Ok(Self { commitment, tree, fingerprint })
    }

    fn build(model: &ModelFile, quantized: bool) -> Result<Self, ProveError> {
        let model = model.completed().map_err(ProveError::Witness)?;
        let weights: Vec<Vec<f32>> = model.weights.iter().map(|w| effective(w, model.dtype)).collect();
        let biases: Vec<Vec<f32>> = (0..model.layers.len()).map(|l| effective(model.bias(l), model.dtype)).collect();
        let fingerprint = model_fingerprint(&weights, &biases);
        let (commitment, tree) = ModelCommitment::commit_tree(model.dtype, model.layers.clone(), &weights, &biases, model.activation_bits, quantized, None)?;
        Ok(Self { commitment, tree, fingerprint })
    }

    /// [`prove`] (or [`prove_quantized`], by the commitment this was built for) with the committed tree kept here.
    pub fn prove(&self, model: &ModelFile, input: &[f32], trace: &Trace) -> Result<Proof, ProveError> {
        let witness = NetworkWitness::from_trace(model, input, trace)?;
        self.prove_witness(&if self.commitment.quantized() { witness.for_quantized_commitment() } else { witness })
    }

    /// [`prove_witness`] with the committed tree kept here. The witness must be an execution of this model, as a statement
    /// about the commitment this was built for.
    pub fn prove_witness(&self, witness: &NetworkWitness) -> Result<Proof, ProveError> {
        prove_impl(witness, true, Some(self))
    }

    /// The witness is an execution of the model of this tree, and a statement about its commitment.
    fn check(&self, witness: &NetworkWitness) -> Result<(), ProveError> {
        let bad = |what: &str| Err(ProveError::Witness(format!("the witness is not one of the model this prover keeps: {what}")));
        let layers = &self.commitment.layers;
        if witness.specs.len() != layers.len() || witness.specs.iter().zip(layers).any(|(s, l)| s.k != l.in_features as usize || s.n != l.out_features as usize || s.act != l.activation || s.geo != l.geo) {
            return bad("the layers differ");
        }
        if witness.specs.iter().any(|s| s.wq != self.commitment.quantized() || s.bits != self.commitment.activation_bits) {
            return bad("it is a statement about the other commitment of the model, or has another width of the activations");
        }
        if model_fingerprint(&witness.w_float, &witness.b_float) != self.fingerprint {
            return bad("the weights or the biases differ");
        }
        Ok(())
    }
}

/// What a verifier can prepare once per model and batch size: the root of the tree of constants (index columns, flags, multiplicities, the tables),
/// which follows from the shapes alone. Building it costs a commitment of those columns; verifying with it costs nothing proportional to the model.
///
/// A key is trusted as much as the verifier itself: whoever chooses `constants_root` chooses the constants of the circuit. It is therefore built here,
/// by [`VerifyingKey::new`], and deliberately cannot be deserialized: cache it in memory, or rebuild it from the commitment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyingKey {
    pub model: ModelCommitment,
    pub batch: usize,
    constants_root: [u8; 32],
}

/// The statement's layers with placeholder exponents: the constants and the shapes of the columns do not depend on the exponents.
fn shape_specs(layers: &[Layer], batch: usize, bits: u32, wq: bool) -> Vec<LayerSpec> {
    layers
        .iter()
        .map(|l| {
            // (the placeholder of the exponent of the requantization; a max pooling has none: its `ko` is 0)
            let ko = if matches!(l.geo, spec::Geo::MaxPool { .. }) { 0 } else { -1 };
            let s = LayerSpec { m: batch, k: l.in_features as usize, n: l.out_features as usize, act: l.activation, ko, kw: 0, kx: 0, bits, bias: l.bias, skip_from: l.skip_from, input_from: l.input_from, zin: bits as i32, geo: l.geo, wq };
            // (a convolution has a row for every output position of every image of the batch)
            let (oh, ow) = s.out_positions();
            LayerSpec { m: batch * oh * ow, ..s }
        })
        .collect()
}

impl VerifyingKey {
    pub fn new(model: &ModelCommitment, batch: usize) -> Result<Self, ProveError> {
        // (a certified commitment is the model its id names only if its certificate holds: checked once, here)
        if model.certificate.is_some() {
            model.verify_certificate()?;
        }
        let specs = shape_specs(&model.layers, batch, model.activation_bits, model.quantized());
        spec::validate(&specs).map_err(|e| ProveError::Verification(e.to_string()))?;
        let kinds = layout(&specs);
        check_lookup_budget(&kinds).map_err(ProveError::Verification)?;
        let constants_root = constants_root(&kinds, max_log_size(&kinds), model_log_size(&model.layers, model.quantized()));
        Ok(Self { model: model.clone(), batch, constants_root })
    }
}

fn twiddles(max_log_size: u32) -> stwo::prover::poly::twiddles::TwiddleTree<SimdBackend> {
    SimdBackend::precompute_twiddles(CanonicCoset::new(max_log_size + 1 + LOG_BLOWUP_FACTOR).circle_domain().half_coset)
}

fn max_log_size(kinds: &[Kind]) -> u32 {
    kinds.iter().map(|k| k.log_size()).max().unwrap()
}

/// The stwo components of `kinds`; their columns follow the order of `kinds` in every tree.
fn components(kinds: &[Kind], lookups: &Lookups, rand: &Rand, claimed_sums: &[SecureField]) -> Vec<NetComponent> {
    let ids = kinds.iter().flat_map(|k| k.model_ids()).collect_vec();
    components_of(kinds, &ids, lookups, rand, claimed_sums)
}

/// The columns of the committed model of `layers` (tree 0 of a proof), in their order: their ids and the logarithms of their sizes.
fn model_columns_of(layers: &[Layer], bits: u32, quantized: bool) -> (Vec<String>, Vec<u32>) {
    layout(&shape_specs(layers, 1, bits, quantized)).iter().flat_map(|k| k.model_ids().into_iter().map(|id| (id, k.log_size()))).unzip()
}

/// [`components`] for components that read only some of the columns of the committed model (a piece of a certificate):
/// `model_ids` are all the columns of the tree.
fn components_of(kinds: &[Kind], model_ids: &[String], lookups: &Lookups, rand: &Rand, claimed_sums: &[SecureField]) -> Vec<NetComponent> {
    // stwo's preprocessed columns (tree 0) are the columns of the committed model
    let ids = model_ids.iter().map(|id| PreProcessedColumnId { id: id.clone() }).collect_vec();
    let mut allocator = TraceLocationAllocator::new_with_preprocessed_columns(&ids);
    let starts = crate::air::kind::range_starts(kinds);
    kinds.iter().zip(claimed_sums).zip(starts).map(|((k, &sum), range_start)| NetComponent::new(&mut allocator, NetEval { kind: k.clone(), lookups: lookups.clone(), range_start, rand: rand.clone() }, sum)).collect()
}

/// Binds the public statement to the Fiat-Shamir transcript before anything else: the layers (shapes, activation, all exponents), the output and the
/// float input as the device sees it. The model's weights enter right after, as the root of the first committed tree; the constants follow from the
/// shapes mixed here.
fn mix_statement(channel: &mut Blake2sChannel, specs: &[LayerSpec], output: &[f32], input: &[f32]) {
    // (a statement with wide activations has a header of its own: the transcript of the default width is what it always was)
    let wide = specs.first().is_some_and(|s| s.wide());
    let header: &[u8; 16] = if wide { b"tt-zkml proof W2" } else { b"tt-zkml proof v6" };
    let mut words: Vec<u32> = header.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if wide {
        words.push(specs[0].bits);
    }
    // the parameters of the proof system are part of what is proven with
    words.extend([POW_BITS, LOG_LAST_LAYER_DEGREE_BOUND, LOG_BLOWUP_FACTOR, N_QUERIES as u32, FOLD_STEP]);
    words.push(specs.len() as u32);
    for s in specs {
        words.extend([s.m as u32, s.k as u32, s.n as u32, s.act.id(), s.act.param_bits(), s.ko as u32, s.kw as u32, s.kx as u32]);
    }
    // (a statement without a bias or a skip connection has the transcript it always had)
    if specs.iter().any(|s| s.bias || s.skip_from.is_some()) {
        words.extend(b"bias+skip v1    ".chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        for s in specs {
            words.extend([s.bias as u32, s.skip_from.map_or(i32::MIN, |v| v) as u32]);
        }
    }
    // (and so has a statement whose weights are committed as floats)
    if specs.iter().any(|s| s.wq) {
        words.extend(b"quantized w v1  ".chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        words.extend(specs.iter().map(|s| s.wq as u32));
    }
    words.push(output.len() as u32);
    words.extend(output.iter().map(|&v| v.to_bits()));
    words.push(input.len() as u32);
    words.extend(input.iter().map(|v| v.to_bits()));
    channel.mix_u32s(&words);
}

/// The tree of the constants of the statement of `kinds`.
fn constants_evals(kinds: &[Kind]) -> Vec<stwo::prover::poly::circle::CircleEvaluation<SimdBackend, stwo::core::fields::m31::BaseField, stwo::prover::poly::BitReversedOrder>> {
    use stwo::core::fields::m31::BaseField;
    use stwo::prover::poly::circle::CircleEvaluation;
    kinds
        .iter()
        .flat_map(|k| {
            let domain = CanonicCoset::new(k.log_size()).circle_domain();
            k.pre_cols().into_iter().map(move |p| CircleEvaluation::new(domain, p.values.into_iter().map(BaseField::from).collect()))
        })
        .collect()
}

impl Proof {
    /// The integers the floats of the output stand for at the exponent of the output (the values of the device's trace): `None` if a
    /// float is not such a value, which a proof that [`verify`] accepted cannot have. For tools and tests; the statement is the floats.
    pub fn quantized_output(&self) -> Option<Vec<i32>> {
        spec::output_integers(&self.specs, &self.output)
    }

    /// The step between two neighbouring output values: `2^-e`, the exponent of the output.
    pub fn output_step(&self) -> f32 {
        spec::output_floats(&self.specs, &[1])[0]
    }

    /// Moves one output by `steps` of its steps (for the tests of forged statements: the nearest other outputs a network could have).
    pub fn bump_output(&mut self, index: usize, steps: i32) {
        let step = self.output_step();
        self.output[index] += steps as f32 * step;
    }

    /// The proof and its statement as one compact binary document (bincode).
    pub fn to_bytes(&self) -> Vec<u8> {
        bincode::serialize(self).expect("a proof serializes")
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ProveError> {
        let proof: Self = bincode::deserialize(bytes).map_err(|e| ProveError::Decode(e.to_string()))?;
        if proof.to_bytes() != bytes {
            return Err(ProveError::Decode("the proof file is not in its canonical encoding".into()));
        }
        Ok(proof)
    }
}

/// Rebuilds the witness of the device forward pass on the CPU and proves it.
pub fn prove(model: &ModelFile, input: &[f32], trace: &Trace) -> Result<Proof, ProveError> {
    let witness = NetworkWitness::from_trace(model, input, trace)?;
    prove_witness(&witness)
}

/// [`prove`] against the commitment that holds the quantized weights ([`ModelCommitment::new_quantized`]): the proof reads the
/// weights from the commitment and does not repeat their quantization.
pub fn prove_quantized(model: &ModelFile, input: &[f32], trace: &Trace) -> Result<Proof, ProveError> {
    prove_witness(&NetworkWitness::from_trace(model, input, trace)?.for_quantized_commitment())
}

/// Proves a witness: every constraint of the network.
pub fn prove_witness(witness: &NetworkWitness) -> Result<Proof, ProveError> {
    prove_impl(witness, true, None)
}

/// A proof of a witness that is not checked for consistency: for the tests of a malicious prover (feature `forgery`).
#[cfg(feature = "forgery")]
#[doc(hidden)]
pub fn prove_unchecked(witness: &NetworkWitness) -> Result<Proof, ProveError> {
    prove_impl(witness, false, None)
}


/// `checked = false` skips the consistency checks of the witness: for the tests that a forged witness cannot be proven or verified.
/// `kept`: the committed tree of the model, built before ([`ProverModel`]); without it the tree is built here.
pub(crate) fn prove_impl(witness: &NetworkWitness, checked: bool, kept: Option<&ProverModel>) -> Result<Proof, ProveError> {
    if let Some(kept) = kept {
        kept.check(witness)?;
    }
    use crate::profile::{report, stage};
    crate::profile::start();
    check_lookup_budget(&layout(&witness.specs)).map_err(ProveError::Witness)?;
    let trace = build(witness, checked)?;
    stage("trace built (columns of every component)");
    report("trace columns");
    report("constant columns");
    report("counting lookups");
    let kinds = trace.components.iter().map(|c| c.kind.clone()).collect_vec();
    let max_log = max_log_size(&kinds);
    let model_log = kinds.iter().filter(|k| !k.model_ids().is_empty()).map(|k| k.log_size()).max().unwrap();
    let config = pcs_config(max_log, model_log);
    let twiddles = twiddles(max_log);

    let channel = &mut Blake2sChannel::default();
    let output = spec::output_floats(&witness.specs, witness.output());
    mix_statement(channel, &witness.specs, &output, &witness.x0_float);
    let mut scheme = CommitmentSchemeProver::<SimdBackend, Blake2sMerkleChannel>::new(config, &twiddles);
    stage("twiddles");

    // tree 0: the committed model (its root is the model commitment): the tree a prover has kept, or built here
    match kept {
        Some(kept) => scheme.commit_tree(stwo::core::utils::MaybeOwned::Borrowed(&kept.tree), channel),
        None => {
            let mut tree = scheme.tree_builder();
            tree.extend_evals(trace.components.iter().flat_map(|c| c.model_evals()).collect_vec());
            tree.commit(channel);
        }
    }
    stage("tree 0 committed (model)");

    // tree 1: the trace
    let mut tree = scheme.tree_builder();
    tree.extend_evals(trace.components.iter().flat_map(|c| c.base_evals()).collect_vec());
    tree.commit(channel);
    stage("tree 1 committed (trace)");

    // the randomized product check: the coefficients after the trace, then the claimed combinations of the weights and biases,
    // and only then the elements of the lookups that tie the claims to the trace
    let rand = Rand::draw(channel, &witness.specs);
    #[allow(unused_mut)]
    let mut product_claims = product_claims(&trace, &witness.specs, &rand);
    #[cfg(any(test, feature = "forgery"))]
    crate::air::trace::CLAIMS_HOOK.with(|h| {
        if let Some(f) = h.borrow().as_ref() {
            f(&trace, &rand, &mut product_claims)
        }
    });
    channel.mix_felts(&product_claims.iter().flatten().copied().collect_vec());
    let rand = rand.with_claims(product_claims.clone());
    stage("claims of the product check");

    // tree 2: the LogUp interaction trace
    let lookups = Lookups::draw(channel);
    let (interaction, claimed_sums) = interaction_traces(&trace, &lookups, &rand);
    channel.mix_felts(&claimed_sums);
    stage("lookup columns built");
    report("lookup columns");
    let mut tree = scheme.tree_builder();
    tree.extend_evals(interaction);
    tree.commit(channel);
    stage("tree 2 committed (lookup columns)");

    // tree 3: the constants of the statement (the verifier knows their root from the shapes)
    let mut tree = scheme.tree_builder();
    // (the columns the trace was built with: the same as `constants_evals`, which a verifier's key is made of)
    tree.extend_evals(trace.components.iter().flat_map(|c| c.pre_evals()).collect_vec());
    tree.commit(channel);
    stage("tree 3 committed (constants)");

    let comps = components(&kinds, &lookups, &rand, &claimed_sums);
    let refs = comps.iter().map(|c| c as &dyn ComponentProver<SimdBackend>).collect_vec();
    let proof = stwo_prove::<SimdBackend, Blake2sMerkleChannel>(&refs, channel, scheme).map_err(|e| ProveError::Prover(format!("{e:?}")))?;
    stage("stwo: constraints, quotients, FRI, openings");
    let bytes = bincode::serialize(&proof).map_err(|e| ProveError::Prover(e.to_string()))?;
    Ok(Proof { specs: witness.specs.clone(), output, claimed_sums, product_claims, bytes })
}

/// Verifies a proof that the committed model `inputs.model`, on the float input `inputs.input`, gives `proof.output`. Builds the [`VerifyingKey`] for
/// the batch size first; use [`verify_with_key`] to verify many proofs of one model.
pub fn verify(proof: &Proof, inputs: &PublicInputs) -> Result<(), ProveError> {
    let in0 = inputs.model.layers.first().map_or(0, |l| l.input_per_image());
    if in0 == 0 || inputs.input.is_empty() || inputs.input.len() % in0 != 0 {
        return Err(ProveError::Verification("the input is not a whole number of rows of the model's input size".into()));
    }
    let batch = inputs.input.len() / in0;
    // the key (a commitment of all the constants) is built only once the proof has passed every check that does not need it
    verify_inner(proof, &inputs.model, batch, &inputs.input, &mut || Ok(VerifyingKey::new(&inputs.model, batch)?.constants_root))
}

/// Verifies a proof against a prepared key (the model commitment and the batch size) and the float input.
pub fn verify_with_key(proof: &Proof, key: &VerifyingKey, input: &[f32]) -> Result<(), ProveError> {
    verify_inner(proof, &key.model, key.batch, input, &mut || Ok(key.constants_root))
}

fn verify_inner(proof: &Proof, model: &ModelCommitment, batch: usize, input: &[f32], constants_root: &mut dyn FnMut() -> Result<[u8; 32], ProveError>) -> Result<(), ProveError> {
    let fail = |s: &str| Err(ProveError::Verification(s.to_string()));
    // ---- cheap checks first: the statement against the verifier's model ----
    spec::validate(&proof.specs).map_err(|e| ProveError::Verification(e.to_string()))?;
    // (the exponents of the proof decide the shift of a skip connection, a constant of the constraints: it must be in its range)
    spec::validate_exponents(&proof.specs).map_err(|e| ProveError::Verification(e.to_string()))?;
    spec::validate_output_exponent(&proof.specs).map_err(|e| ProveError::Verification(e.to_string()))?;
    // The statement is about the verifier's model, not the proof's claim: layers, activations and shapes come from the commitment and the key; only
    // the exponents (which the constraints prove to be the largest ones) are taken from the proof.
    let first = &proof.specs[0];
    let layers = &model.layers;
    if layers.len() != proof.specs.len()
        // (every layer has the rows of this batch: one per image, or one per output position of every image)
        || proof.specs.iter().any(|s| {
            let (oh, ow) = s.out_positions();
            s.m != batch * oh * ow
        })
        || input.len() != first.input_dims().0 * first.input_dims().1
        || layers.iter().zip(&proof.specs).any(|(l, s)| {
            l.in_features as usize != s.k || l.out_features as usize != s.n || l.activation != s.act || l.bias != s.bias || l.skip_from != s.skip_from || l.geo != s.geo || l.input_from != s.input_from
        })
        // how the weights are committed is the commitment's; and where it holds the quantized weights, so is their exponent
        // (nothing in the proof shows it: there is no float it could be the scaler of)
        || proof.specs.iter().any(|s| s.wq != model.quantized())
        || (model.quantized() && (model.weight_exponents.len() != layers.len() || proof.specs.iter().zip(&model.weight_exponents).zip(layers).any(|((s, &k), l)| l.weights() > 0 && s.kw != k)))
        // the exponent of an all-zero input tensor of every layer is the model's (a prover does not choose it)
        || proof.specs.iter().enumerate().any(|(l, s)| s.zin != model.zero_exponent(l))
        // the width of the activations is the model's (every layer states it; `validate` made them agree)
        || first.bits != model.activation_bits
    {
        return fail("the statement is not about this model: the layers, their activations, the batch size or the shapes differ");
    }
    // finite as given (a NaN would round to zero in bf16) and after the dtype's rounding (a large f32 rounds to infinity in bf16)
    let eff_input = effective(input, model.dtype);
    if input.iter().chain(eff_input.iter()).any(|v| !v.is_finite()) {
        return fail("the public input must be finite");
    }
    let last = proof.specs.last().unwrap();
    // (not `v.abs()`: i32::MIN.abs() overflows, and i32::MIN is -1 in M31)
    // (that every float is an output integer at the exponent of the output is what the output component proves)
    if proof.output.len() != last.m * last.n || proof.output.iter().any(|v| !v.is_finite()) {
        return fail("the public output has the wrong size or values that are not finite");
    }
    let kinds = layout(&proof.specs);
    check_lookup_budget(&kinds).map_err(ProveError::Verification)?;
    if proof.claimed_sums.len() != kinds.len() {
        return Err(ProveError::Decode("one claimed sum per component is expected".into()));
    }
    if !proof.claimed_sums.iter().all(canonical) {
        return Err(ProveError::Decode("a claimed sum is a field element that is not reduced (not below the modulus)".into()));
    }
    let max_log = max_log_size(&kinds);
    let config = pcs_config(max_log, model_log_size(layers, model.quantized()));
    // the claims of the randomized product check: the number of values of every layer, each a reduced field element
    if proof.product_claims.len() != proof.specs.len() || proof.product_claims.iter().zip(&proof.specs).any(|(c, s)| c.len() != Rand::claims_of(s)) {
        return Err(ProveError::Decode("the claimed values of the product check do not have the sizes of the layers".into()));
    }
    if !proof.product_claims.iter().flatten().all(canonical) {
        return Err(ProveError::Decode("a claimed value of the product check is a field element that is not reduced (not below the modulus)".into()));
    }
    let shape_comps = components(&kinds, &Lookups::dummy(), &Rand::dummy(&proof.specs), &proof.claimed_sums);
    let sizes = TreeVec::concat_cols(shape_comps.iter().map(|c| c.trace_log_degree_bounds()));
    // The size of a proof is bounded by its statement: nothing larger is parsed (the verifier's memory must not depend on the proof file).
    let limit = max_proof_bytes(sizes.iter().map(|t| t.len()).sum(), max_log);
    if proof.bytes.len() > limit {
        return Err(ProveError::Decode(format!("the proof has {} bytes, more than a proof of this statement can have ({limit})", proof.bytes.len())));
    }
    let stark: StarkProof<Blake2sMerkleHasher> = bincode::deserialize(&proof.bytes).map_err(|e| ProveError::Decode(e.to_string()))?;
    // One encoding per proof: no trailing bytes, no other spelling of the same values (the bytes are exactly what the prover's serializer writes).
    if bincode::serialize(&stark).map_err(|e| ProveError::Decode(e.to_string()))? != proof.bytes {
        return Err(ProveError::Decode("the proof is not in its canonical encoding".into()));
    }
    // The parameters written into the proof are not used (the verifier's own are), but a proof that states others is refused rather than misread.
    if stark.config != config {
        return Err(ProveError::Decode("the proof states other commitment parameters than the verifier's".into()));
    }
    check_last_layer(&stark).map_err(ProveError::Decode)?;

    // ---- the structure of the stwo proof, so that stwo never meets a shape it would assert on ----
    check_structure(&stark, &shape_comps, &sizes, sizes[0].len(), max_log).map_err(ProveError::Verification)?;

    // ---- the two trees the verifier knows: the model (its commitment) and the constants of the statement (from the key) ----
    if stark.commitments[0].0 != model.root {
        return fail("the proof is not about the committed model");
    }
    if stark.commitments[CONSTANTS_TREE].0 != constants_root()? {
        return fail("the commitment of the constants is not the one of this statement");
    }

    let channel = &mut Blake2sChannel::default();
    mix_statement(channel, &proof.specs, &proof.output, &eff_input);
    let scheme = &mut CommitmentSchemeVerifier::<Blake2sMerkleChannel>::new(config);
    scheme.commit(stark.commitments[0], &sizes[0], channel);
    scheme.commit(stark.commitments[1], &sizes[1], channel);
    // (the coefficients of the product check, then the claims, then the elements of the lookups: the order of the prover)
    let rand = Rand::draw(channel, &proof.specs).with_claims(proof.product_claims.clone());
    channel.mix_felts(&proof.product_claims.iter().flatten().copied().collect_vec());
    let lookups = Lookups::draw(channel);
    // Every lookup is answered: the LogUp sums of all components and of the public part (the input, the output, the largest rows) cancel.
    let total: SecureField = proof.claimed_sums.iter().copied().sum::<SecureField>() + public_sum(&proof.specs, &proof.output, &eff_input, &lookups, &rand);
    if total != SecureField::zero() {
        return fail("the lookups do not cancel: the tensors do not match the matmuls, the requantizations, the quantization of the public input or the public output");
    }
    channel.mix_felts(&proof.claimed_sums);
    scheme.commit(stark.commitments[2], &sizes[2], channel);
    scheme.commit(stark.commitments[CONSTANTS_TREE], &sizes[CONSTANTS_TREE], channel);

    let comps = components(&kinds, &lookups, &rand, &proof.claimed_sums);
    let refs = comps.iter().map(|c| c as &dyn Component).collect_vec();
    // The number of values per queried column must be the number of distinct query positions, which only the transcript gives: replay it on a copy.
    let (pre_positions, positions) = query_positions(&stark, &sizes, config, max_log, channel.clone()).map_err(ProveError::Verification)?;
    // (the model tree is smaller than the others, so several queries can fall on one of its leaves: the row is then sent
    // once per query, and the copies must agree)
    check_queried_rows(&stark, &pre_positions, &positions)?;
    // Defense in depth: the structure was checked above, but a panic inside stwo on attacker data must be a rejection, not a crash.
    match catch_unwind(AssertUnwindSafe(|| stwo_verify(&refs, channel, scheme, stark))) {
        Ok(result) => result.map_err(|e| ProveError::Verification(format!("{e:?}"))),
        Err(_) => fail("the proof is malformed (the stwo verifier rejected its structure)"),
    }
}

/// A field element of a proof must be given by its canonical representative: stwo deserializes M31 as a raw `u32` and its arithmetic assumes values below
/// the modulus (an addition of two raw values would otherwise wrap modulo 2^32, which is not field arithmetic). Every field element of an untrusted proof is
/// therefore checked before anything is computed with it.
fn canonical(v: &SecureField) -> bool {
    v.to_m31_array().iter().all(|c| c.0 < stwo::core::fields::m31::P)
}

/// The last FRI layer's polynomial: its `log_size` is a field of the proof that the transcript does not cover (only the coefficients are hashed) and that
/// stwo uses as a loop bound and a shift amount. Its fields are private, so they are read through its serialization: exactly
/// `2^LOG_LAST_LAYER_DEGREE_BOUND` coefficients and the matching `log_size`.
fn check_last_layer(stark: &StarkProof<Blake2sMerkleHasher>) -> Result<(), String> {
    let poly = serde_json::to_value(&stark.fri_proof.last_layer_poly).map_err(|e| e.to_string())?;
    let coeffs = poly["coeffs"].as_array().map(|c| c.len());
    if coeffs != Some(1 << LOG_LAST_LAYER_DEGREE_BOUND) || poly["log_size"].as_u64() != Some(LOG_LAST_LAYER_DEGREE_BOUND as u64) {
        return Err("the last FRI layer of the proof does not have the size of the parameters".into());
    }
    Ok(())
}

/// An upper bound of the size of the serialized stwo proof of a statement with `columns` committed columns and traces of at most `2^max_log` rows
/// (16 bytes per extension-field element, 32 per hash, 8 per length).
fn max_proof_bytes(columns: usize, max_log: u32) -> usize {
    let height = (max_log + LOG_BLOWUP_FACTOR + 2) as usize;
    let columns = columns + 8; // + the composition polynomial
    let field_elements = columns * 2 * 4 + columns * N_QUERIES + (height + 2) * N_QUERIES * 2 * 4 + 16;
    let hashes = (5 + height + 2) * N_QUERIES * (height + 1) + 64;
    field_elements * 16 + hashes * 32 + (columns * 4 + height * 8 + 64) * 8 + 4096
}

/// The query positions of the model tree (tree 0, which has its own size) and of the other trees. They follow from the transcript only after stwo has absorbed
/// the composition commitment, the sampled values and the FRI layers, so this replays those steps of stwo's verifier (`verify_ex`, `verify_values`) on a
/// copy of the channel, with a second commitment-scheme verifier that only carries the trees' sizes. stwo then does the real work on the original.
fn query_positions(stark: &StarkProof<Blake2sMerkleHasher>, sizes: &TreeVec<Vec<u32>>, config: PcsConfig, max_log: u32, mut channel: Blake2sChannel) -> Result<(Vec<usize>, Vec<usize>), String> {
    use stwo::core::circle::CirclePoint;
    use stwo::core::fri::{CirclePolyDegreeBound, FriVerifier};
    use stwo::core::pcs::utils::prepare_preprocessed_query_positions;
    use stwo::core::proof_of_work::OODS_POW_BITS;
    let mut scheme = CommitmentSchemeVerifier::<Blake2sMerkleChannel>::new(config);
    let scratch = &mut Blake2sChannel::default();
    for tree in 0..4 {
        scheme.commit(stark.commitments[tree], &sizes[tree], scratch);
    }
    let _random_coeff = channel.draw_secure_felt();
    scheme.commit(stark.commitments[4], &[max_log; 8], &mut channel);
    if !channel.verify_pow_nonce(OODS_POW_BITS, stark.oods_proof_of_work) {
        return Err("the proof of work before the out-of-domain point is wrong".into());
    }
    channel.mix_u64(stark.oods_proof_of_work);
    let _oods_point = CirclePoint::<SecureField>::get_random_point(&mut channel);
    channel.mix_felts(&stark.sampled_values.clone().flatten_cols());
    let _random_coeff = channel.draw_secure_felt();
    let lifting_log_size = scheme.trees.last().unwrap().height;
    let bound = CirclePolyDegreeBound::new(lifting_log_size - config.fri_params.log_blowup_factor);
    let mut fri = FriVerifier::<Blake2sMerkleChannel>::commit(&mut channel, config.fri_params, stark.fri_proof.clone(), bound).map_err(|e| format!("{e:?}"))?;
    fri.verify_proof_of_work(&mut channel).map_err(|e| format!("{e:?}"))?;
    let positions = fri.sample_query_positions(&mut channel);
    let pre_positions = prepare_preprocessed_query_positions(&positions, lifting_log_size, scheme.trees[0].height);
    Ok((pre_positions, positions))
}

/// Checks the shapes of a stwo proof against the statement before stwo reads it: the number of trees, the sampled values per column (the number of
/// mask points of each column; a mismatch makes the constraint framework panic during an unwinding, which aborts the process), the decommitments and
/// the queried values per tree and column.
fn check_structure(stark: &StarkProof<Blake2sMerkleHasher>, comps: &[NetComponent], sizes: &TreeVec<Vec<u32>>, n_preprocessed: usize, max_log: u32) -> Result<(), String> {
    use stwo::core::air::Components;
    use stwo::core::circle::CirclePoint;
    const COMPOSITION_COLUMNS: usize = 8; // 2 * SECURE_EXTENSION_DEGREE
    let p = &stark.0;
    // every field element is canonical (see `canonical`)
    let base_ok = p.queried_values.iter().flatten().flatten().all(|v| v.0 < stwo::core::fields::m31::P);
    let fri = &p.fri_proof;
    let secure_ok = p
        .sampled_values
        .iter()
        .flatten()
        .flatten()
        .chain(&fri.first_layer.fri_witness)
        .chain(fri.inner_layers.iter().flat_map(|l| &l.fri_witness))
        .chain(fri.last_layer_poly.clone().into_ordered_coefficients().iter())
        .all(canonical);
    if !base_ok || !secure_ok {
        return Err("the proof contains a field element that is not reduced (not below the modulus)".into());
    }
    // the model, the trace, the interaction trace, the constants, the composition polynomial
    if p.commitments.len() != 5 || p.sampled_values.len() != 5 || p.decommitments.len() != 5 || p.queried_values.len() != 5 || sizes.len() != 4 {
        return Err("the proof does not have the five trees of this statement".into());
    }
    let refs = comps.iter().map(|c| c as &dyn Component).collect_vec();
    // The number of points per column does not depend on the point itself.
    let masks = Components { components: refs, n_preprocessed_columns: n_preprocessed }.mask_points(CirclePoint::<SecureField>::zero(), max_log + 1, false);
    for tree in 0..4 {
        let expected: Vec<usize> = masks[tree].iter().map(|points| points.len()).collect();
        let found: Vec<usize> = p.sampled_values[tree].iter().map(|values| values.len()).collect();
        if expected != found || sizes[tree].len() != p.queried_values[tree].len() {
            return Err(format!("tree {tree} of the proof does not have the columns or samples of this statement"));
        }
    }
    if p.sampled_values[4].len() != COMPOSITION_COLUMNS || p.sampled_values[4].iter().any(|v| v.len() != 1) || p.queried_values[4].len() != COMPOSITION_COLUMNS {
        return Err("the composition tree of the proof has the wrong shape".into());
    }
    // every column of a tree is queried at the same positions
    for tree in 0..5 {
        let lens: Vec<usize> = p.queried_values[tree].iter().map(|c| c.len()).collect();
        if lens.windows(2).any(|w| w[0] != w[1]) {
            return Err(format!("the queried values of tree {tree} are ragged"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Dtype;
    use crate::Activation;
    use crate::witness::tests::{TABLE_ACTIVATIONS, floats, network, network_with, recompute_from};

    /// The Fiat-Shamir transcript depends on every float of the output (and on its length), on every float of the input and on the
    /// exponents: the challenges of the lookups are drawn after the statement. Without the output in the transcript a prover could
    /// look for another tensor of floats with the same LogUp sum AFTER seeing the challenges (a many-list birthday search over 2^32
    /// floats per element), which no test that only edits a proof would notice: so the transcript itself is compared here.
    #[test]
    fn every_part_of_the_statement_moves_the_transcript() {
        let wit = network(4, &[6, 5], &[false], 91);
        let proof = prove_witness(&wit).unwrap();
        let input = wit.public_inputs().input;
        let draw = |specs: &[LayerSpec], output: &[f32], input: &[f32]| {
            let mut channel = Blake2sChannel::default();
            mix_statement(&mut channel, specs, output, input);
            channel.draw_secure_felt()
        };
        let honest = draw(&proof.specs, &proof.output, &input);
        assert_eq!(honest, draw(&proof.specs, &proof.output, &input));
        for i in 0..proof.output.len() {
            let mut other = proof.output.clone();
            other[i] = f32::from_bits(other[i].to_bits() ^ 1);
            assert_ne!(honest, draw(&proof.specs, &other, &input), "output {i} is not in the transcript");
            other[i] = -proof.output[i];
            if other[i].to_bits() != proof.output[i].to_bits() {
                assert_ne!(honest, draw(&proof.specs, &other, &input), "the sign of output {i} is not in the transcript");
            }
        }
        assert_ne!(honest, draw(&proof.specs, &proof.output[1..], &input));
        // (the lengths are in it: moving a float from the end of the output to the front of the input is another statement)
        let (head, last) = proof.output.split_at(proof.output.len() - 1);
        assert_ne!(honest, draw(&proof.specs, head, &[last, &input[..]].concat()));
        for i in 0..input.len() {
            let mut other = input.clone();
            other[i] = f32::from_bits(other[i].to_bits() ^ 1);
            assert_ne!(honest, draw(&proof.specs, &proof.output, &other), "input {i} is not in the transcript");
        }
        let mut specs = proof.specs.clone();
        specs[0].ko -= 1;
        assert_ne!(honest, draw(&specs, &proof.output, &input));
    }

    fn check(original: &NetworkWitness) -> Proof {
        let proof = prove_witness(original).unwrap();
        assert_eq!(proof.quantized_output().as_deref(), Some(original.output()));
        verify(&proof, &original.public_inputs()).unwrap();
        proof
    }

    /// The float network on the CPU: `relu?(x @ w)` per layer.
    fn float_reference(w: &NetworkWitness) -> Vec<f32> {
        let mut x = w.x0_float.clone();
        for (l, s) in w.specs.iter().enumerate() {
            let mut y = vec![0f32; s.m * s.n];
            for i in 0..s.m {
                for k in 0..s.k {
                    for j in 0..s.n {
                        y[i * s.n + j] += x[i * s.k + k] * w.w_float[l][k * s.n + j];
                    }
                }
            }
            let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
            y.iter_mut().for_each(|v| {
                *v = match s.act {
                    Activation::None => *v,
                    Activation::Relu => v.max(0.0),
                    Activation::Sigmoid => sig(*v),
                    Activation::Tanh => v.tanh(),
                    Activation::Swish => *v * sig(*v),
                    Activation::Gelu => 0.5 * *v * (1.0 + (0.797_884_6 * *v * (1.0 + 0.044715 * *v * *v)).tanh()),
                    Activation::LeakyRelu(slope) => if *v >= 0.0 { *v } else { slope * *v },
                    Activation::Relu6 => v.clamp(0.0, 6.0),
                    Activation::Sqrt => v.max(0.0).sqrt(),
                    Activation::Rsqrt => if *v > 0.0 { 1.0 / v.sqrt() } else { 0.0 },
                    Activation::Exp => v.exp(),
                    Activation::Pow(p) => v.powi(p as i32),
                    Activation::Softmax => *v, // row-wise: below
                }
            });
            if s.act == Activation::Softmax {
                for row in y.chunks_mut(s.n) {
                    let top = row.iter().fold(f32::MIN, |a, v| a.max(*v));
                    let z: f32 = row.iter().map(|v| (v - top).exp()).sum();
                    row.iter_mut().for_each(|v| *v = (*v - top).exp() / z);
                }
            }
            x = y;
        }
        x
    }

    #[test]
    fn the_dequantized_output_approximates_the_float_network() {
        for (m, dims, relu, seed) in [(8, vec![32, 64, 16], vec![true, false], 3), (8, vec![64, 32], vec![false], 5), (4, vec![16, 32, 32, 8], vec![true, true, false], 7)] {
            let original = network(m, &dims, &relu, seed);
            let proof = prove_witness(&original).unwrap();
            let got = proof.output.clone();
            let want = float_reference(&original);
            let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            let worst = got.iter().zip(&want).fold(0f32, |a, (g, w)| a.max((g - w).abs()));
            assert!(worst <= 0.1 * scale, "dims {dims:?}: the worst error {worst} is more than 10% of the largest output {scale}");
        }
    }

    #[test]
    fn prove_and_verify_table_activations() {
        // every table activation, as the only layer, between the layers and on the output; several sizes
        for act in TABLE_ACTIVATIONS {
            for (m, dims) in [(3, vec![5, 7]), (4, vec![8, 16, 8]), (2, vec![6, 4, 9, 3])] {
                let original = network_with(m, &dims, &vec![act; dims.len() - 1], 11);
                assert!(original.pre.iter().zip(&original.out).all(|(r, o)| r != o), "{act:?}: the activation changes the values");
                check(&original);
            }
        }
        // all of them in one network; an activation used twice (one table component); two leaky ReLUs with different slopes (two)
        use Activation::*;
        check(&network_with(4, &[8, 12, 6, 10, 5, 7, 4], &[Relu, Sigmoid, Swish, LeakyRelu(0.2), Tanh, Gelu], 5));
        check(&network_with(3, &[6, 6, 6, 6, 6], &[Tanh, LeakyRelu(0.5), Tanh, LeakyRelu(0.01)], 6));
        let kinds = layout(&network_with(3, &[6, 6, 6, 6, 6], &[Tanh, LeakyRelu(0.5), Tanh, LeakyRelu(0.01)], 6).specs);
        assert_eq!(kinds.iter().filter(|k| matches!(k, Kind::ActTable { .. })).count(), 3);
        // bf16
        let x = floats(4 * 8, 1, -2.0, 2.0);
        let w = vec![floats(8 * 16, 2, -1.0, 1.0), floats(16 * 4, 3, -1.0, 1.0)];
        check(&NetworkWitness::simulate_with(4, &[8, 16, 4], &[Gelu, Sigmoid], &x, &w, Dtype::Bf16).unwrap());
    }

    #[test]
    fn prove_and_verify_softmax() {
        use Activation::*;
        // as the output of the network: 1 to 40 classes, batches that are and are not a power of two, one and several layers
        for (m, dims) in [(1, vec![3, 1]), (3, vec![5, 2]), (4, vec![8, 5]), (5, vec![6, 9, 16]), (2, vec![7, 6, 40]), (16, vec![8, 32])] {
            let mut acts = vec![Relu; dims.len() - 1];
            *acts.last_mut().unwrap() = Softmax;
            let original = network_with(m, &dims, &acts, 13);
            let n = *dims.last().unwrap();
            for row in original.output().chunks(n) {
                assert!(row.iter().all(|v| (0..=127).contains(v)));
                assert!(if n == 1 { row == [127] } else { (128 - n as i32 / 2 - 1..=128 + n as i32 / 2 + 1).contains(&row.iter().sum::<i32>()) }, "{row:?}");
            }
            let proof = check(&original);
            assert_eq!(spec::exponents(&proof.specs).last().unwrap().1, 7);
        }
        // inside the network (the next layer reads probabilities), twice, next to table activations, and in bf16
        check(&network_with(4, &[8, 12, 6], &[Softmax, None], 5));
        check(&network_with(3, &[6, 6, 6, 6, 4], &[Softmax, Tanh, Softmax, Softmax], 6));
        check(&network_with(3, &[6, 8, 5], &[Gelu, Softmax], 7));
        let kinds = layout(&network_with(3, &[6, 6, 6, 6, 4], &[Softmax, Tanh, Softmax, Softmax], 6).specs);
        assert_eq!(kinds.iter().filter(|k| matches!(k, Kind::Softmax { .. })).count(), 3);
        assert_eq!(kinds.iter().filter(|k| matches!(k, Kind::ActTable { .. })).count(), 2, "one table of exp for all the softmax layers, one for the tanh");
        let x = floats(4 * 8, 1, -2.0, 2.0);
        let w = vec![floats(8 * 16, 2, -1.0, 1.0), floats(16 * 4, 3, -1.0, 1.0)];
        check(&NetworkWitness::simulate_with(4, &[8, 16, 4], &[Sigmoid, Softmax], &x, &w, Dtype::Bf16).unwrap());
        // rows with a dominant element (the quotient is 128, clamped to 127), with equal elements, and of an all-zero layer (128 / n everywhere)
        let dominant = NetworkWitness::simulate_with(2, &[2, 3], &[Softmax], &[4.0, 0.0, 0.0, 4.0], &[vec![4.0, -4.0, 0.0, -4.0, 4.0, 0.0]], Dtype::F32).unwrap();
        assert!(dominant.output().contains(&127), "{:?}", dominant.output());
        check(&dominant);
        let equal = NetworkWitness::simulate_with(2, &[2, 4], &[Softmax], &[1.0, 1.0, 0.5, 0.5], &[vec![1.0; 8]], Dtype::F32).unwrap();
        assert_eq!(equal.output(), &[32; 8]);
        check(&equal);
        let zero = NetworkWitness::simulate_with(2, &[2, 4, 2], &[Softmax, Softmax], &[0.0; 4], &[vec![0.5; 8], vec![0.25; 8]], Dtype::F32).unwrap();
        assert_eq!((zero.specs[0].ko, &zero.out[0]), (127, &vec![32; 8]));
        check(&zero);
    }

    #[test]
    fn softmax_verifies_at_every_exponent() {
        use crate::air::act::tables::{SOFTMAX_E_MAX, SOFTMAX_E_MIN, SOFTMAX_N_E};
        let w = vec![floats(6 * 5, 2, -1.0, 1.0)];
        let mut seen = vec![false; SOFTMAX_N_E];
        let (mut below, mut above) = (false, false);
        for p in -30..=14 {
            let x: Vec<f32> = floats(3 * 6, 40, -1.0, 1.0).iter().map(|v| v * 2f32.powi(p)).collect();
            let original = NetworkWitness::simulate_with(3, &[6, 5], &[Activation::Softmax], &x, &w, Dtype::F32).unwrap();
            let e = spec::exponents(&original.specs)[0].0;
            below |= e < SOFTMAX_E_MIN as i64;
            above |= e > SOFTMAX_E_MAX as i64;
            seen[Activation::Softmax.table_index(e)] = true;
            check(&original);
        }
        assert!(below && above && seen.iter().all(|s| *s), "below {below} above {above} seen {seen:?}");
    }

    #[test]
    fn reject_forged_softmax() {
        use Activation::*;
        for (dims, acts) in [(vec![8usize, 6], vec![Softmax]), (vec![8, 6, 5], vec![Softmax, None]), (vec![8, 6, 5], vec![Relu, Softmax])] {
            let original = network_with(4, &dims, &acts, 9);
            let public = original.public_inputs();
            let l = acts.iter().position(|a| *a == Softmax).unwrap();
            let n = original.specs[l].n;
            let e = spec::exponents(&original.specs)[l].0;
            let forge = |edit: &dyn Fn(&mut NetworkWitness)| {
                let mut forged = original.clone();
                edit(&mut forged);
                assert_ne!(forged.out[l], original.out[l], "the forgery changes the output");
                recompute_from(&mut forged, l + 1);
                refuse(&forged, &public);
            };
            // one probability off by one, in either direction, with everything after it recomputed honestly
            forge(&|w| w.out[l][2] += if w.out[l][2] < 127 { 1 } else { -1 });
            forge(&|w| w.out[l][n + 1] = (w.out[l][n + 1] - 1).max(0) + if w.out[l][n + 1] == 0 { 2 } else { 0 });
            // two probabilities of a row exchanged (the sum of the row is unchanged)
            forge(&|w| {
                let row = &mut w.out[l][0..n];
                let (a, b) = (0, (1..n).find(|&j| row[j] != row[0]).expect("a row with two different probabilities"));
                row.swap(a, b);
            });
            // the softmax with the table of exp of another exponent; a "hard" maximum; the uniform distribution; the activation skipped
            for d in [-3i64, -1, 1, 3] {
                let mut forged = original.clone();
                forged.out[l] = Softmax.apply_layer(e + d, n, &forged.pre[l]);
                if forged.out[l] != original.out[l] {
                    recompute_from(&mut forged, l + 1);
                    refuse(&forged, &public);
                }
            }
            forge(&|w| {
                for (r, o) in w.pre[l].chunks(n).zip(w.out[l].chunks_mut(n)) {
                    let top = *r.iter().max().unwrap();
                    o.iter_mut().zip(r).for_each(|(o, r)| *o = if *r == top { 127 } else { 0 });
                }
            });
            forge(&|w| w.out[l].iter_mut().for_each(|o| *o = (128 / n) as i32));
            forge(&|w| w.out[l] = w.pre[l].clone());
            // the requantized values changed, their softmax computed honestly
            forge(&|w| {
                w.pre[l][1] = if w.pre[l][1] == 20 { 21 } else { 20 };
                w.out[l] = Softmax.apply_layer(e, n, &w.pre[l]);
            });
            // the statement or the commitment with another activation
            let proof = prove_witness(&original).unwrap();
            for other in [None, Relu, Sigmoid, LeakyRelu(0.5)] {
                let mut forged = proof.clone();
                forged.specs[l].act = other;
                assert!(verify(&forged, &public).is_err());
                let mut model = public.clone();
                model.model.layers[l].activation = other;
                assert_ne!(model.model.id(), public.model.id());
                assert!(verify(&proof, &model).is_err());
                assert!(verify(&forged, &model).is_err());
            }
        }
        // a softmax over more features than the constraints allow is refused when the model is committed and when a statement names it
        let wide = vec![Layer { in_features: 2, out_features: 1025, activation: Softmax, bias: false, skip_from: Option::None, geo: Default::default(), input_from: Option::None }];
        assert!(ModelCommitment::from_floats(Dtype::F32, wide, &[vec![0.5; 2 * 1025]]).is_err());
    }

    #[test]
    fn table_activations_verify_at_every_exponent() {
        // The table of a layer follows its exponent e = kx + kw + ko, i.e. the magnitudes of the input and the weights. Scale the input over many
        // orders of magnitude: every table of the generated range must be used, and the exponents below and above it (which are clamped).
        use crate::air::act::tables::{E_MAX, E_MIN, N_E};
        let w = vec![floats(6 * 5, 2, -1.0, 1.0)];
        let mut seen = vec![false; N_E];
        let (mut below, mut above) = (false, false);
        for p in -24..=14 {
            let x: Vec<f32> = floats(3 * 6, 40, -1.0, 1.0).iter().map(|v| v * 2f32.powi(p)).collect(); // the same values: e moves by one per step
            for act in &TABLE_ACTIVATIONS[..4] {
                let original = NetworkWitness::simulate_with(3, &[6, 5], &[*act], &x, &w, Dtype::F32).unwrap();
                let e = spec::exponents(&original.specs)[0].0;
                below |= e < E_MIN as i64;
                above |= e > E_MAX as i64;
                seen[act.table_index(e)] = true;
                check(&original);
            }
        }
        assert!(below && above && seen.iter().all(|s| *s), "below {below} above {above} seen {seen:?}");
    }

    #[test]
    fn table_activations_of_all_zero_layers_verify() {
        // zero input: every accumulator is 0, the requantized values are 0 and the output is T[0] (64 for the sigmoid, 0 for the others)
        for act in TABLE_ACTIVATIONS {
            let zero_x = NetworkWitness::simulate_with(2, &[2, 3, 2], &[act, act], &[0.0; 4], &[vec![0.5, 0.25, 0.125, 1.0, -1.0, 0.75], vec![0.5; 6]], Dtype::F32).unwrap();
            assert_eq!(zero_x.specs[0].ko, 127);
            // (at the exponent of the layer: exp and 1 / sqrt give 0 a value that depends on it)
            let t0 = act.apply(spec::exponents(&zero_x.specs)[0].0, 0).unwrap();
            assert!(zero_x.out[0].iter().all(|&v| v == t0));
            assert_eq!(t0 == 0, act.keeps_zero(), "{act:?}");
            check(&zero_x);
            let zero_w = NetworkWitness::simulate_with(2, &[2, 2], &[act], &[0.5, 1.5, -2.0, 0.25], &[vec![0.0; 4]], Dtype::F32).unwrap();
            check(&zero_w);
        }
    }

    #[test]
    fn the_dequantized_output_follows_the_activations() {
        use Activation::*;
        for (m, dims, acts, seed) in [
            (8, vec![32, 64, 16], vec![Tanh, None], 3),
            (8, vec![64, 32], vec![Sigmoid], 5),
            (8, vec![64, 32], vec![Tanh], 6),
            (4, vec![16, 32, 32, 8], vec![Swish, Gelu, LeakyRelu(0.1)], 7),
            (4, vec![16, 32, 8], vec![Sigmoid, Swish], 8),
            (8, vec![32, 16], vec![Softmax], 9),
            (8, vec![32, 64, 16], vec![Relu, Softmax], 10),
        ] {
            let original = network_with(m, &dims, &acts, seed);
            let proof = prove_witness(&original).unwrap();
            let got = proof.output.clone();
            let want = float_reference(&original);
            let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            let worst = got.iter().zip(&want).fold(0f32, |a, (g, w)| a.max((g - w).abs()));
            let mean = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).sum::<f32>() / got.len() as f32;
            println!("{acts:?}: largest output {scale}, mean error {mean}, worst error {worst}");
            // The requantized value in front of a table activation has 7 bits for the whole range of the accumulators (its step is max|acc| / 127),
            // which is coarse where a saturating function is steep: the worst element is far off, the mean is not.
            assert!(mean <= 0.06 * scale && worst <= 0.4 * scale, "{acts:?}: mean error {mean}, worst error {worst}, largest output {scale}");
        }
    }

    /// The checksum a prover's kept model is recognized by does not depend on how the threads divide a tensor (a tensor of
    /// 32 chunks, many times), and it tells one changed value, two values exchanged within a chunk and across chunks, and a
    /// value moved from the weights to the bias.
    #[test]
    fn the_fingerprint_of_a_model_is_a_function_of_the_model() {
        let w: Vec<f32> = (0..(1u32 << 21)).map(|i| (i.wrapping_mul(2654435761) >> 8) as f32 * 1e-6).collect();
        let b = vec![0.5f32, -0.25, 3.0];
        let base = model_fingerprint(&[w.clone()], &[b.clone()]);
        assert!((0..50).all(|_| model_fingerprint(&[w.clone()], &[b.clone()]) == base));
        let mut changed = w.clone();
        changed[1_500_000] = f32::from_bits(changed[1_500_000].to_bits() ^ 1);
        assert_ne!(model_fingerprint(&[changed], &[b.clone()]), base);
        for (i, j) in [(10usize, 11usize), (10, 70_000), (0, (1 << 21) - 1)] {
            let mut swapped = w.clone();
            swapped.swap(i, j);
            assert_ne!(model_fingerprint(&[swapped], &[b.clone()]), base, "{i} and {j} exchanged");
        }
        assert_ne!(model_fingerprint(&[w.clone()], &[vec![0.5, -0.25]]), base);
        assert_ne!(model_fingerprint(&[w.clone(), b.clone()], &[]), base);
    }

    #[test]
    fn reject_forged_table_activations() {
        for act in TABLE_ACTIVATIONS {
            let original = network_with(4, &[8, 16, 8, 4], &[act, act, Activation::None], 9);
            let public = original.public_inputs();
            let exps = spec::exponents(&original.specs);

            // one output of an activation layer is not its table entry; everything after it is computed honestly from the forged value, so only
            // the activation lookup can tell
            for l in [0, 1] {
                let mut forged = original.clone();
                forged.out[l][5] = if forged.out[l][5] == 3 { 4 } else { 3 };
                recompute_from(&mut forged, l + 1);
                refuse(&forged, &public);
            }
            // the whole layer activated with the table of another exponent
            let mut forged = original.clone();
            // (a ReLU6 at a large exponent is the ReLU, at this one and three above it: take one at which it cuts, 12 or 24)
            let other = if act == Activation::Relu6 { if exps[0].0 == 1 { 2 } else { 1 } } else { exps[0].0 + 3 };
            forged.out[0] = forged.pre[0].iter().map(|&r| act.apply(other, r).unwrap()).collect();
            if forged.out[0] != original.out[0] {
                recompute_from(&mut forged, 1);
                refuse(&forged, &public);
            } else {
                assert!(matches!(act, Activation::LeakyRelu(_) | Activation::Pow(_)), "{act:?}: the tables of two exponents should differ");
            }
            // the activation skipped
            let mut forged = original.clone();
            forged.out[1] = forged.pre[1].clone();
            recompute_from(&mut forged, 2);
            refuse(&forged, &public);
            // the requantized value changed with its activation applied honestly
            let mut forged = original.clone();
            forged.pre[0][2] = if forged.pre[0][2] == 9 { 10 } else { 9 };
            forged.out[0][2] = act.apply(exps[0].0, forged.pre[0][2]).unwrap();
            recompute_from(&mut forged, 1);
            refuse(&forged, &public);

            // a statement with another activation, and the model commitments of other activations: the proof is about this one only
            let proof = prove_witness(&original).unwrap();
            verify(&proof, &public).unwrap();
            for other in [Activation::None, Activation::Relu, Activation::LeakyRelu(0.25), if act == Activation::Tanh { Activation::Sigmoid } else { Activation::Tanh }] {
                let mut forged = proof.clone();
                forged.specs[0].act = other;
                assert!(verify(&forged, &public).is_err(), "{act:?} -> {other:?} in the statement");
                let mut model = public.clone();
                model.model.layers[0].activation = other;
                assert_ne!(model.model.id(), public.model.id());
                assert!(verify(&proof, &model).is_err(), "{act:?} -> {other:?} in the commitment");
                forged.specs[0].act = other; // both changed: another network, which this proof is not about
                assert!(verify(&forged, &model).is_err(), "{act:?} -> {other:?} in both");
            }
        }
        // a leaky ReLU with another slope is another model
        let original = network_with(4, &[8, 8], &[Activation::LeakyRelu(0.1)], 2);
        let proof = prove_witness(&original).unwrap();
        let mut other = original.public_inputs();
        other.model.layers[0].activation = Activation::LeakyRelu(f32::from_bits(0.1f32.to_bits() + 1));
        assert!(verify(&proof, &other).is_err());
        let mut forged = proof.clone();
        forged.specs[0].act = other.model.layers[0].activation;
        assert!(verify(&forged, &other).is_err());
        // a slope outside [0, 1] is refused wherever it appears
        other.model.layers[0].activation = Activation::LeakyRelu(1.5);
        forged.specs[0].act = Activation::LeakyRelu(1.5);
        assert!(verify(&forged, &other).is_err());
        assert!(ModelCommitment::from_floats(Dtype::F32, other.model.layers.clone(), &original.w_float).is_err());
    }

    #[test]
    fn prove_and_verify_one_layer() {
        check(&network(4, &[8, 8], &[false], 1));
    }

    #[test]
    fn prove_and_verify_relu_networks() {
        for (m, dims, relu) in [(4, vec![8, 16, 8], vec![true, false]), (8, vec![32, 16, 32, 8], vec![true, true, false]), (3, vec![5, 7, 3], vec![false, true])] {
            check(&network(m, &dims, &relu, 3));
        }
    }

    #[test]
    fn prove_and_verify_a_bf16_network() {
        let x = floats(4 * 8, 1, -2.0, 2.0);
        let w = vec![floats(8 * 16, 2, -1.0, 1.0), floats(16 * 4, 3, -1.0, 1.0)];
        check(&NetworkWitness::simulate(4, &[8, 16, 4], &[true, false], &x, &w, Dtype::Bf16).unwrap());
    }

    #[test]
    fn small_requantization_and_zero_modes_verify() {
        // x = 1.0 (q 64), w = [1.0, -0.984375] (q 64, -63): acc = 64, the requantization is a left shift
        let original = NetworkWitness::simulate(1, &[2, 1], &[false], &[1.0, 1.0], &[vec![1.0, -0.984375]], Dtype::F32).unwrap();
        assert_eq!(original.acc[0], vec![64]);
        assert!(original.specs[0].ko >= 0 && original.specs[0].ko < 41);
        check(&original);
        // the ReLU of negatives
        check(&NetworkWitness::simulate(2, &[2, 2], &[true], &[1.0, 1.0, 1.0, 1.0], &[vec![-1.0, -1.0, -1.0, -1.0]], Dtype::F32).unwrap());
        // all-zero input and all-zero weights
        let zero_x = NetworkWitness::simulate(2, &[2, 2], &[false], &[0.0; 4], &[vec![0.5, 0.25, 0.125, 1.0]], Dtype::F32).unwrap();
        assert_eq!((zero_x.specs[0].kx, zero_x.specs[0].ko), (127, 127));
        check(&zero_x);
        let zero_w = NetworkWitness::simulate(2, &[2, 2], &[false], &[0.5, 1.5, -2.0, 0.25], &[vec![0.0; 4]], Dtype::F32).unwrap();
        assert_eq!(zero_w.specs[0].kw, 127);
        check(&zero_w);
    }

    #[test]
    fn extremes_and_ties_verify() {
        // the largest value is 127, so the scaler is 1 and the others are quantized with ties: 2.5 -> 2, -3.5 -> -4, 126.5 -> 126, 0.5 -> 0
        let tied = NetworkWitness::simulate(2, &[4, 2], &[false], &[127.0, 2.5, -3.5, 0.5, -127.0, 126.5, 1.5, -0.5], &[vec![127.0, 2.5, -3.5, 0.5, 1.5, -126.5, 5.5, -127.0]], Dtype::F32).unwrap();
        assert_eq!(&tied.q_x0, &[127, 2, -4, 0, -127, 126, 2, 0]);
        check(&tied);
        // tiny floats (a large shift) next to large ones, subnormals and zeros
        let wide = NetworkWitness::simulate(2, &[4, 2], &[false], &[1.0, 1e-30, 0.0, 1e-45, -1.0, 2e-20, 0.25, -1e-10], &[vec![1.0, -1e-38, 0.5, 0.0, 3e-5, 1e-3, -1.0, 1e-45]], Dtype::F32).unwrap();
        check(&wide);
        for seed in 0..10 {
            check(&network(2, &[4, 4, 2], &[seed % 2 == 0, true], seed));
        }
    }

    #[test]
    fn a_tampered_proof_does_not_verify() {
        let original = network(4, &[8, 8], &[false], 1);
        let mut forged = prove_witness(&original).unwrap();
        let mid = forged.bytes.len() / 2;
        forged.bytes[mid] = if forged.bytes[mid] == b'1' { b'2' } else { b'1' };
        assert!(verify(&forged, &original.public_inputs()).is_err());
    }

    #[test]
    fn a_wrong_public_output_does_not_verify() {
        let original = network(4, &[8, 8], &[false], 1);
        let mut forged = prove_witness(&original).unwrap();
        forged.bump_output(0, 1);
        assert!(verify(&forged, &original.public_inputs()).is_err());
    }

    #[test]
    fn a_wrong_statement_does_not_verify() {
        let original = network(4, &[8, 8], &[false], 1);
        let public = original.public_inputs();
        let proof = prove_witness(&original).unwrap();
        for edit in [
            |s: &mut LayerSpec| s.ko -= 1,
            |s: &mut LayerSpec| s.act = crate::Activation::Relu,
            |s: &mut LayerSpec| s.act = crate::Activation::Tanh,
            |s: &mut LayerSpec| s.act = crate::Activation::LeakyRelu(0.5),
            |s: &mut LayerSpec| s.k = 16,
            |s: &mut LayerSpec| s.kw -= 1,
            |s: &mut LayerSpec| s.kx += 1,
        ] {
            let mut forged = proof.clone();
            edit(&mut forged.specs[0]);
            assert!(verify(&forged, &public).is_err());
        }
        let mut forged = proof;
        forged.claimed_sums[0] += SecureField::from_u32_unchecked(1, 0, 0, 0);
        assert!(verify(&forged, &public).is_err());
    }

    #[test]
    fn a_proof_does_not_verify_for_another_input_or_model() {
        let original = network(4, &[8, 16, 8], &[true, false], 6);
        let proof = prove_witness(&original).unwrap();
        let public = original.public_inputs();
        verify(&proof, &public).unwrap();
        // another input
        let mut forged = public.clone();
        forged.input[0] += 0.001;
        assert!(verify(&proof, &forged).is_err());
        let mut forged = public.clone();
        forged.input.pop();
        assert!(verify(&proof, &forged).is_err());
        // the commitment of another model: one weight differs by one ulp, in either layer
        for (l, i) in [(0, 0), (0, 77), (1, 5)] {
            let mut weights = original.w_float.clone();
            weights[l][i] = f32::from_bits(weights[l][i].to_bits() + 1);
            let other = ModelCommitment::from_floats(public.model.dtype, public.model.layers.clone(), &weights).unwrap();
            assert_ne!(other.root, public.model.root, "weight {l}/{i}");
            assert!(verify(&proof, &PublicInputs { model: other, input: public.input.clone() }).is_err(), "weight {l}/{i}");
        }
        // a commitment with the same weights but another architecture (activation), and one with a made-up root
        let mut forged = public.clone();
        forged.model.layers[0].activation = (forged.model.layers[0].activation != crate::Activation::Relu).into();
        assert!(verify(&proof, &forged).is_err());
        let mut forged = public.clone();
        forged.model.root[0] ^= 1;
        assert!(verify(&proof, &forged).is_err());
        // weights that are not finite cannot be committed
        let mut weights = original.w_float.clone();
        weights[1][0] = f32::INFINITY;
        assert!(ModelCommitment::from_floats(public.model.dtype, public.model.layers.clone(), &weights).is_err());
    }

    #[test]
    fn a_model_commitment_depends_on_the_model_only() {
        // the same model with two batch sizes and two inputs: one commitment, and a proof of each verifies against it
        let dims = [8usize, 16, 8];
        let w: Vec<Vec<f32>> = vec![floats(8 * 16, 21, -1.0, 1.0), floats(16 * 8, 22, -1.0, 1.0)];
        let small = NetworkWitness::simulate(2, &dims, &[true, false], &floats(2 * 8, 1, -2.0, 2.0), &w, Dtype::F32).unwrap();
        let large = NetworkWitness::simulate(64, &dims, &[true, false], &floats(64 * 8, 2, -3.0, 3.0), &w, Dtype::F32).unwrap();
        let commitment = small.public_inputs().model;
        assert_eq!(commitment, large.public_inputs().model);
        for witness in [&small, &large] {
            let proof = prove_witness(witness).unwrap();
            verify(&proof, &PublicInputs { model: commitment.clone(), input: witness.x0_float.clone() }).unwrap();
        }
        // a key is reused for every proof of its model and batch size; it does not fit another batch size
        let key = VerifyingKey::new(&commitment, 2).unwrap();
        let other_input = NetworkWitness::simulate(2, &dims, &[true, false], &floats(2 * 8, 9, -2.0, 2.0), &w, Dtype::F32).unwrap();
        for witness in [&small, &other_input] {
            verify_with_key(&prove_witness(witness).unwrap(), &key, &witness.x0_float).unwrap();
        }
        assert!(verify_with_key(&prove_witness(&large).unwrap(), &key, &large.x0_float).is_err());
        // the commitment is small and serializable (the key is not: it is rebuilt from the commitment, never loaded)
        let json = commitment.to_json();
        assert_eq!(ModelCommitment::from_json(&json).unwrap(), commitment);
        assert!(json.len() < 1000);
        // a commitment written before the activations existed ("relu": true) is refused, not read as "no activation" (audit round 5)
        let old = json.replacen("\"activation\": \"relu\"", "\"relu\": true", 1);
        assert_ne!(old, json);
        assert!(ModelCommitment::from_json(&old).is_err());
        // the id names the whole commitment: the architecture and the dtype change it, not only the root
        let mut other = commitment.clone();
        other.layers[0].activation = (other.layers[0].activation != crate::Activation::Relu).into();
        assert_ne!(other.id(), commitment.id());
        let mut other = commitment.clone();
        other.dtype = Dtype::Bf16;
        assert_ne!(other.id(), commitment.id());
        let mut other = commitment.clone();
        (other.layers[0].in_features, other.layers[0].out_features) = (16, 8);
        (other.layers[1].in_features, other.layers[1].out_features) = (8, 16);
        assert_ne!(other.id(), commitment.id());
        // models no proof can exist for are refused when they are committed
        let layers = commitment.layers.clone();
        assert!(ModelCommitment::from_floats(Dtype::F32, layers.clone(), &[vec![1e-40; 8 * 16], w[1].clone()]).is_err());
        assert!(ModelCommitment::from_floats(Dtype::F32, vec![layers[0], layers[0]], &[w[0].clone(), w[0].clone()]).is_err());
    }

    /// A forged witness is refused by the consistency checks, and if it is forced past them stwo's prover refuses it or the verifier rejects it.
    fn refuse(forged: &NetworkWitness, public: &PublicInputs) {
        assert!(matches!(prove_witness(forged), Err(ProveError::Witness(_))));
        match prove_impl(forged, false, None) {
            Err(_) => {}
            Ok(proof) => assert!(verify(&proof, public).is_err(), "the verifier accepted a forged witness"),
        }
    }

    #[test]
    fn reject_forged_witnesses() {
        let original = network(4, &[8, 16, 8], &[true, false], 2);
        let public = original.public_inputs();

        let mut forged = original.clone();
        forged.acc[0][5] += 1;
        refuse(&forged, &public);

        let mut forged = original.clone();
        forged.q_w[0][3] = 200; // outside the range, with a consistent accumulator
        forged.acc[0] = crate::witness::matmul(forged.specs[0].m, forged.specs[0].k, forged.specs[0].n, &forged.q_x0, &forged.q_w[0]);
        refuse(&forged, &public);

        let mut forged = original.clone();
        forged.out[0][1] = forged.out[0][1].wrapping_add(1); // not the requantization of acc
        refuse(&forged, &public);

        let mut forged = original.clone();
        forged.specs[1].ko -= 1; // an exponent that is not the largest
        refuse(&forged, &public);

        // a quantized weight that is not the quantization of its float, with a consistent accumulator
        let mut forged = original.clone();
        forged.q_w[1][4] += 1;
        forged.acc[1] = crate::witness::matmul(forged.specs[1].m, forged.specs[1].k, forged.specs[1].n, forged.x(1), &forged.q_w[1]);
        refuse(&forged, &public);

        // the same for the input
        let mut forged = original.clone();
        forged.q_x0[2] -= 1;
        refuse(&forged, &public);

        // a scaler that is not the largest, and one that is too large
        let mut forged = original.clone();
        forged.specs.iter_mut().for_each(|s| s.kx -= 1);
        refuse(&forged, &public);
        let mut forged = original.clone();
        forged.specs[0].kw += 1;
        refuse(&forged, &public);

        // a float that does not match its quantization
        let mut forged = original.clone();
        forged.w_float[0][5] = -forged.w_float[0][5];
        refuse(&forged, &public);
    }

    #[test]
    fn a_mismatched_tensor_is_not_provable() {
        // the matmul rows must read the committed weights: other weights than the ones the accumulators come from
        let original = network(4, &[8, 8, 8], &[false, false], 4);
        let mut forged = original.clone();
        forged.q_w[1][0] += 1;
        refuse(&forged, &original.public_inputs());
    }

    #[test]
    fn a_proof_of_one_model_is_not_a_proof_of_another() {
        let first = network(4, &[8, 8], &[false], 1);
        let second = network(4, &[8, 8], &[false], 2);
        let proof = prove_witness(&first).unwrap();
        assert!(verify(&proof, &second.public_inputs()).is_err());
    }
}
