//! The witness of a forward pass: the floats, the int8 tensors and the int32 accumulators of every layer, reconstructed on the CPU.
//!
//! The device returns, per layer, the accumulator and the power-of-two scalers; the quantized input `q_x0` and weights `q_w` follow from the float
//! input / weights and `scaler_x` / `scaler_w` (`round_half_even(v * scaler)`), and the quantized input of every next layer from the previous
//! accumulator (the requantization of [`crate::air::spec`]). So the device does not export `q_x` / `q_w`; the CPU rebuilds them, and
//! [`NetworkWitness::check`] verifies that they reproduce the device's accumulators and output.
//!
//! The floats are the values the device quantizes: for a bf16 model the f32 values rounded to bf16. In the proof they are public inputs
//! ([`PublicInputs`]): the verifier supplies them, and the constraints tie every quantized value to its float.

use crate::air::spec::{self, Activation, BITS_NARROW, LayerSpec, QMAX, SpecError, activate, choose_ko_for, exponent_of, exponents, pot_exponent_for};
#[cfg(test)]
use crate::air::spec::choose_ko;
use crate::device::{Dtype, Layer, Trace};
use crate::modelfile::ModelFile;
use crate::proof::{ModelCommitment, ProveError};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WitnessError {
    Spec(SpecError),
    Size { what: String, expected: usize, found: usize },
    Range { what: String, index: usize, value: i32 },
    /// `acc` is not `q_x @ q_w`.
    Accumulator { layer: usize, index: usize, expected: i32, found: i32 },
    /// `out` is not the requantization of `acc`.
    Output { layer: usize, index: usize, expected: i32, found: i32 },
    /// The requantization exponent is not the one for these accumulators.
    Exponent { layer: usize, expected: i32, found: i32 },
    /// No accumulator is large enough to justify the exponent.
    NoLargestAccumulator { layer: usize },
    /// A row of the requantization does not satisfy its constraints.
    Requant { row: usize, what: String },
    /// A quantized value is not the quantization of its float with the declared exponent.
    Quantization { what: String, index: usize, expected: i32, found: i32 },
    /// The quantization exponent is not the one for these floats.
    ScalerExponent { what: String, expected: i32, found: i32 },
    /// A float cannot be represented by the constraints (not finite, or its scaled magnitude is out of the supported range).
    Float { what: String, index: usize },
    /// The trace has something this version cannot handle (a scaler that is not a power of two, ...).
    Trace(String),
}

impl std::fmt::Display for WitnessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WitnessError::Spec(e) => write!(f, "{e}"),
            WitnessError::Size { what, expected, found } => write!(f, "{what} has {found} elements, expected {expected}"),
            WitnessError::Range { what, index, value } => write!(f, "{what}[{index}] = {value} is outside the range of its quantization"),
            WitnessError::Accumulator { layer, index, expected, found } => {
                write!(f, "layer {layer}: accumulator[{index}] = {found}, but q_x * q_w = {expected}")
            }
            WitnessError::Output { layer, index, expected, found } => write!(f, "layer {layer}: output[{index}] = {found}, but the requantization gives {expected}"),
            WitnessError::Exponent { layer, expected, found } => write!(f, "layer {layer}: the requantization exponent is {found}, the largest that fits is {expected}"),
            WitnessError::NoLargestAccumulator { layer } => write!(f, "layer {layer}: no accumulator justifies the requantization exponent"),
            WitnessError::Quantization { what, index, expected, found } => write!(f, "{what}[{index}] = {found}, but the quantization of its float is {expected}"),
            WitnessError::ScalerExponent { what, expected, found } => write!(f, "{what}: the quantization exponent is {found}, the largest that fits is {expected}"),
            WitnessError::Float { what, index } => write!(f, "{what}[{index}]: this float cannot be handled (not finite, or its quantization shift is out of range)"),
            WitnessError::Requant { row, what } => write!(f, "requantization row {row}: {what}"),
            WitnessError::Trace(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for WitnessError {}

impl From<SpecError> for WitnessError {
    fn from(e: SpecError) -> Self {
        WitnessError::Spec(e)
    }
}

/// The values of every layer of a forward pass.
#[derive(Debug, Clone)]
pub struct NetworkWitness {
    pub specs: Vec<LayerSpec>,
    /// The float input as the device sees it (bf16 rounded for a bf16 model), `[m, k_0]`.
    pub x0_float: Vec<f32>,
    /// The float weights as the device sees them, `[k, n]` each.
    pub w_float: Vec<Vec<f32>>,
    /// The quantized input, `[m, k_0]`.
    pub q_x0: Vec<i32>,
    /// The quantized weights of each layer, `[k, n]`.
    pub q_w: Vec<Vec<i32>>,
    /// The accumulators of each layer, `[m, n]`.
    pub acc: Vec<Vec<i32>>,
    /// The requantized values of each layer (`requant(relu?(acc))`), `[m, n]`: what a table activation is applied to. Without a table activation
    /// they are the output of the layer (the same values as `out`).
    pub pre: Vec<Vec<i32>>,
    /// The output of each layer (`pre`, or `T[pre]` with a table activation), `[m, n]`: the quantized input of the next layer; the last one is the
    /// output of the network.
    pub out: Vec<Vec<i32>>,
    /// The float bias of each layer as the device sees it (`n` values; empty for a layer without one).
    pub b_float: Vec<Vec<f32>>,
    /// The bias of each layer at the exponent of its accumulator (`n` values; empty for a layer without one).
    pub b_q: Vec<Vec<i32>>,
}

/// Whether `acc` is the accumulator of layer `l` ([`accumulate`]), by a randomized check (Freivalds): with random `r_j` modulo
/// the prime `2^61 - 1`, `sum_j r_j acc[m][j] = sum_t x[m][t] u_t + sum_j r_j (b_j + skip[m][j])` for every output position
/// `m`, where `u_t = sum_j r_j w[t][j]`. It costs `m (k + n) + k n` multiplications instead of `m k n`, on all cores.
///
/// `true`: every accumulator is right, up to an error of about `2^-61` per position (then the proof of the witness fails:
/// this is the prover's own check, a verifier never relies on it). `false`: some accumulator is wrong, OR the layer is not
/// one this function decides (a depthwise convolution, sizes that do not match): the caller computes the layer exactly.
pub fn products_hold(specs: &[LayerSpec], l: usize, x: &[i32], q_w: &[i32], b_q: &[i32], sources: &[&[i32]], acc: &[i32]) -> bool {
    use rayon::prelude::*;
    use std::hash::{BuildHasher, Hasher};
    const P: i128 = (1 << 61) - 1;
    let s = &specs[l];
    let (m, k, n) = (s.m, s.k, s.n);
    if !s.randomized() || q_w.len() != k * n || acc.len() != m * n || (s.bias && b_q.len() != n) {
        return false;
    }
    // (a seed of the process: the errors this check is for do not depend on it)
    let seed = std::collections::hash_map::RandomState::new();
    let r: Vec<i128> = (0..n)
        .map(|j| {
            let mut h = seed.build_hasher();
            h.write_usize(j);
            (h.finish() % P as u64) as i128
        })
        .collect();
    let u: Vec<i128> = (0..k).into_par_iter().map(|t| (0..n).map(|j| r[j] * q_w[t * n + j] as i128).sum::<i128>().rem_euclid(P)).collect();
    let bias: i128 = if s.bias { (0..n).map(|j| r[j] * b_q[j] as i128).sum::<i128>().rem_euclid(P) } else { 0 };
    // the skip connection, as `accumulate` adds it
    let skip = match (s.skip_from, spec::skip_shift(specs, l)) {
        (Some(from), Some(d)) => usize::try_from(from + 1).ok().and_then(|i| sources.get(i)).filter(|src| src.len() == acc.len()).map(|src| (*src, d.clamp(-spec::MAX_SKIP_ROUND, spec::MAX_SKIP_SHIFT))),
        _ => None,
    };
    let dense = s.geo == spec::Geo::Dense;
    (0..m).into_par_iter().all(|mi| {
        let mut lhs: i128 = bias;
        for t in 0..k {
            let xv = if dense { x.get(mi * k + t) } else { x.get(s.read_index(mi, 0, t)) }.copied().unwrap_or(0);
            lhs += xv as i128 * u[t];
        }
        let mut rhs: i128 = 0;
        for j in 0..n {
            let e = mi * n + j;
            rhs += r[j] * acc[e] as i128;
            if let Some((src, d)) = skip {
                let v = src[e];
                lhs += r[j] * if d < 0 { spec::skip_round(v, (-d) as u32) as i128 } else { (v as i128) << d };
            }
        }
        (lhs - rhs).rem_euclid(P) == 0
    })
}

/// The accumulator of layer `l`: `q_x @ q_w`, plus the bias of every column, plus the activations of the skip connection shifted to the
/// accumulator's exponent (`sources[s + 1]` is the output of layer `s`, `sources[0]` the input of the network). Wraps instead of
/// panicking on forged values.
pub fn accumulate(specs: &[LayerSpec], l: usize, x: &[i32], q_w: &[i32], b_q: &[i32], sources: &[&[i32]]) -> Vec<i32> {
    let s = &specs[l];
    let mut acc = if s.geo == spec::Geo::Dense {
        matmul(s.m, s.k, s.n, x, q_w)
    } else {
        // a convolution, or a layer on a feature map: every output row reads its features where the geometry says
        let mut acc = vec![0i32; s.m * s.n];
        for mi in 0..s.m {
            for ni in 0..s.n {
                let mut a = 0i32;
                for kk in 0..s.k {
                    let xv = x.get(s.read_index(mi, ni, kk)).copied().unwrap_or(0);
                    a = a.wrapping_add(xv.wrapping_mul(q_w.get(kk * s.n + ni).copied().unwrap_or(0)));
                }
                acc[mi * s.n + ni] = a;
            }
        }
        acc
    };
    if s.bias && b_q.len() == s.n {
        for (i, a) in acc.iter_mut().enumerate() {
            *a = a.wrapping_add(b_q[i % s.n]);
        }
    }
    if let (Some(from), Some(d)) = (s.skip_from, spec::skip_shift(specs, l)) {
        if let Some(src) = usize::try_from(from + 1).ok().and_then(|i| sources.get(i)).filter(|src| src.len() == acc.len()) {
            // (a source finer than the accumulator is rounded to it: `skip_round`)
            let d = d.clamp(-spec::MAX_SKIP_ROUND, spec::MAX_SKIP_SHIFT);
            for (a, v) in acc.iter_mut().zip(src.iter()) {
                *a = a.wrapping_add(if d < 0 { spec::skip_round(*v, (-d) as u32) } else { v.wrapping_shl(d as u32) });
            }
        }
    }
    acc
}

/// The output of a max pooling layer: for every output element the largest of the inputs its window reads.
pub fn max_pool(s: &LayerSpec, x: &[i32]) -> Vec<i32> {
    (0..s.m * s.n).map(|r| (0..s.k).map(|kk| x.get(s.read_index(r / s.n, r % s.n, kk)).copied().unwrap_or(0)).max().unwrap_or(0)).collect()
}

/// The bias of a layer at the exponent `k` of its accumulator: [`spec::quantize_float_bits`] of every float.
fn quantize_bias(floats: &[f32], k: i64, layer: usize) -> Result<Vec<i32>, WitnessError> {
    floats
        .iter()
        .enumerate()
        .map(|(index, v)| {
            if !v.is_finite() {
                return Err(WitnessError::Float { what: format!("bias[{layer}]"), index });
            }
            spec::quantize_float_bits(v.to_bits(), k).ok_or(WitnessError::Float { what: format!("bias[{layer}]"), index })
        })
        .collect()
}

/// The output of a layer from its requantized values at the exponent `e`: see [`Activation::apply_layer`].
fn apply_activation(spec: &LayerSpec, e: i64, pre: &[i32]) -> Vec<i32> {
    spec.act.apply_layer_bits(e, spec.n, pre, spec.bits)
}

/// The reference matmul `[m, k] @ [k, n]` of int8 values in int32.
pub fn matmul(m: usize, k: usize, n: usize, x: &[i32], w: &[i32]) -> Vec<i32> {
    let mut acc = vec![0i32; m * n];
    for i in 0..m {
        for kk in 0..k {
            let xv = x[i * k + kk];
            for j in 0..n {
                acc[i * n + j] = acc[i * n + j].wrapping_add(xv.wrapping_mul(w[kk * n + j])); // exact for int8 inputs; wraps (never panics) for forged values
            }
        }
    }
    acc
}

/// `value` rounded to bf16 (round half to even), as a float.
pub fn round_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) & 0xffff_0000)
}

/// The PoT quantization of one float: `round_half_even(value * scaler)`; bf16 devices round the float to bf16 first.
pub fn quantize(value: f32, scaler: f32, dtype: Dtype) -> i32 {
    let v = if dtype == Dtype::Bf16 { round_bf16(value) } else { value };
    (v * scaler).round_ties_even() as i32
}

/// The value of a float tensor as the device sees it.
pub fn effective(values: &[f32], dtype: Dtype) -> Vec<f32> {
    values.iter().map(|&v| if dtype == Dtype::Bf16 { round_bf16(v) } else { v }).collect()
}

/// A finite float as `(-1)^s * m * 2^(ep - 150)`: `m` is the 24-bit significand (0 for zero), `ep` the biased exponent (at least 1: subnormals and zero use 1).
pub fn float_parts(v: f32) -> (u32, u32, u32) {
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xff;
    let frac = bits & 0x007f_ffff;
    let m = if exp == 0 { frac } else { frac | 0x0080_0000 };
    (bits >> 31, m, exp.max(1))
}

/// The quantization shift of a float: `v * 2^k = m * 2^-sh` with `sh = 150 - ep - k`.
pub fn shift_of(ep: u32, k: i32) -> i32 {
    150 - ep as i32 - k
}

/// What a verifier knows: the model as a commitment (its architecture and the root of its weights, not the weights themselves) and the float input.
/// The proof is about exactly this committed model on exactly this input; nothing about the network's structure is taken from the proof.
#[derive(Debug, Clone)]
pub struct PublicInputs {
    pub model: ModelCommitment,
    pub input: Vec<f32>,
}

impl PublicInputs {
    /// From the model itself (computes its commitment, which needs the weights). A verifier that only holds a commitment builds the struct directly.
    pub fn new(model: &ModelFile, input: &[f32]) -> Result<Self, ProveError> {
        Ok(Self { model: ModelCommitment::new(model)?, input: input.to_vec() })
    }

    /// [`PublicInputs::new`] for the commitment that holds the quantized weights ([`ModelCommitment::new_quantized`]).
    pub fn new_quantized(model: &ModelFile, input: &[f32]) -> Result<Self, ProveError> {
        Ok(Self { model: ModelCommitment::new_quantized(model)?, input: input.to_vec() })
    }
}

fn absmax(values: &[f32]) -> f32 {
    values.iter().fold(0.0f32, |a, v| a.max(v.abs()))
}

impl NetworkWitness {
    /// The `q_x` of layer `l`: the input for layer 0, else the output of the layer it reads (the previous one, or the earlier
    /// one it names).
    pub fn x(&self, l: usize) -> &[i32] {
        match spec::source(&self.specs, l) {
            s if s < 0 => &self.q_x0,
            s => self.out.get(s as usize).map_or(&[][..], |o| o.as_slice()),
        }
    }

    /// The public inputs of this witness: the commitment of its model (the floats the device saw, already rounded to the dtype, so the dtype is
    /// irrelevant here) and its input.
    pub fn public_inputs(&self) -> PublicInputs {
        let layers = self.specs.iter().map(|s| Layer { in_features: s.k as u32, out_features: s.n as u32, activation: s.act, bias: s.bias, skip_from: s.skip_from, geo: s.geo, input_from: s.input_from }).collect();
        let bits = self.specs.first().map_or(BITS_NARROW, |s| s.bits);
        // (the commitment the statement of the witness is about: the floats of the weights, or their integers)
        let model = if self.specs.first().is_some_and(|s| s.wq) {
            ModelCommitment::from_floats_quantized(Dtype::F32, layers, &self.w_float, &self.b_float, bits)
        } else {
            ModelCommitment::from_floats_full(Dtype::F32, layers, &self.w_float, &self.b_float, bits)
        }
        .expect("the weights of a witness have the shapes of its layers");
        PublicInputs { model, input: self.x0_float.clone() }
    }

    /// The output of the network (public).
    pub fn output(&self) -> &[i32] {
        self.out.last().expect("at least one layer")
    }

    /// Runs the network on the CPU the way the device does: the PoT quantization of the floats, integer layers, the exponent the device would choose.
    /// `relu[l]` says whether layer `l` has a ReLU.
    pub fn simulate(m: usize, dims: &[usize], relu: &[bool], x: &[f32], w: &[Vec<f32>], dtype: Dtype) -> Result<Self, WitnessError> {
        let acts: Vec<Activation> = relu.iter().map(|&r| r.into()).collect();
        Self::simulate_with(m, dims, &acts, x, w, dtype)
    }

    /// As [`NetworkWitness::simulate`] with any activation per layer.
    pub fn simulate_with(m: usize, dims: &[usize], acts: &[Activation], x: &[f32], w: &[Vec<f32>], dtype: Dtype) -> Result<Self, WitnessError> {
        Self::simulate_bits(m, dims, acts, x, w, dtype, BITS_NARROW)
    }

    /// As [`NetworkWitness::simulate_with`] with activations of `bits` bits of magnitude (7 or 10): the input and the output of every layer are
    /// quantized to `[-(2^bits - 1), 2^bits - 1]`, the weights to `[-127, 127]`.
    pub fn simulate_bits(m: usize, dims: &[usize], acts: &[Activation], x: &[f32], w: &[Vec<f32>], dtype: Dtype, bits: u32) -> Result<Self, WitnessError> {
        Self::simulate_full(m, dims, acts, x, w, dtype, bits, &[], &[])
    }

    /// As [`NetworkWitness::simulate_bits`] with biases and skip connections: `biases[l]` is the bias of layer `l` (empty: none; the
    /// slice may be shorter than the layers), `skips[l]` the layer whose output layer `l` adds (-1: the input of the network).
    #[allow(clippy::too_many_arguments)]
    pub fn simulate_full(
        m: usize,
        dims: &[usize],
        acts: &[Activation],
        x: &[f32],
        w: &[Vec<f32>],
        dtype: Dtype,
        bits: u32,
        biases: &[Vec<f32>],
        skips: &[Option<i32>],
    ) -> Result<Self, WitnessError> {
        let layers: Vec<Layer> = (0..dims.len() - 1)
            .map(|l| Layer {
                bias: biases.get(l).is_some_and(|b| !b.is_empty()),
                skip_from: skips.get(l).copied().flatten(),
                ..Layer::new(dims[l] as u32, dims[l + 1] as u32, acts[l])
            })
            .collect();
        Self::simulate_layers(m, &layers, x, w, dtype, bits, biases)
    }

    /// Runs a model on the CPU, as [`NetworkWitness::simulate_full`] does, for `batch` inputs (images, for a model with
    /// convolutions: `x` is then `[batch, h, w, c]` row-major). The only execution of a model with a convolution: the device
    /// runs fully connected layers.
    pub fn simulate_model(model: &ModelFile, batch: usize, x: &[f32]) -> Result<Self, WitnessError> {
        let model = model.completed().map_err(|e| WitnessError::Spec(spec::SpecError::Shape(e)))?;
        Self::simulate_layers(batch, &model.layers, x, &model.weights, model.dtype, model.activation_bits, &model.biases)
    }

    fn simulate_layers(batch: usize, layers: &[Layer], x: &[f32], w: &[Vec<f32>], dtype: Dtype, bits: u32, biases: &[Vec<f32>]) -> Result<Self, WitnessError> {
        if layers.is_empty() || w.len() != layers.len() {
            return Err(WitnessError::Size { what: "weights".into(), expected: layers.len(), found: w.len() });
        }
        if x.len() != batch * layers[0].input_per_image() {
            return Err(WitnessError::Size { what: "input".into(), expected: batch * layers[0].input_per_image(), found: x.len() });
        }
        let x0_float = effective(x, dtype);
        let w_float: Vec<Vec<f32>> = w.iter().map(|v| effective(v, dtype)).collect();
        let pot_exponent = |a: f32| pot_exponent_for(a, QMAX);
        let kx = pot_exponent_for(absmax(&x0_float), (1 << bits) - 1);
        let q_x0: Vec<i32> = x0_float.iter().map(|&v| quantize(v, 2f32.powi(kx), Dtype::F32)).collect();
        let mut specs = Vec::new();
        let (mut q_w, mut acc, mut pre, mut out): (Vec<Vec<i32>>, Vec<Vec<i32>>, Vec<Vec<i32>>, Vec<Vec<i32>>) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut b_float, mut b_q) = (Vec::new(), Vec::new());
        let mut cur = q_x0.clone();
        // the exponent of the activations layer l reads, and whether they are an all-zero tensor (the exponent is then the one the
        // layer gives it: `zero_input_exponent`)
        let (mut e_in, mut zero) = (kx as i64, kx >= 127);
        // (of the output of every layer, for a layer that reads an earlier one than the layer in front of it)
        let mut behind: Vec<(i64, bool)> = Vec::new();
        for (l, layer) in layers.iter().enumerate() {
            let (k, n) = (layer.in_features as usize, layer.out_features as usize);
            if l > 0 {
                behind.push((e_in, zero));
            }
            if let Some(from) = layer.input_from {
                // a branch: the layer reads the output of an earlier layer
                if from < 0 || from as usize + 1 >= l {
                    return Err(WitnessError::Spec(SpecError::Shape(format!("layer {l}: it reads the output of an earlier layer that is not the one in front of it, not of {from}"))));
                }
                cur = out[from as usize].clone();
                (e_in, zero) = behind[from as usize];
                if zero {
                    // (the exponent of an all-zero tensor is the one the layer BEHIND it gives it, which this layer is not)
                    return Err(WitnessError::Spec(SpecError::Shape(format!("layer {l}: the output of layer {from}, which it reads, is all zero in this run: not supported for a layer that reads an earlier layer"))));
                }
            }
            if matches!(layer.geo, spec::Geo::MaxPool { .. }) {
                // a max pooling: no weights, no accumulator, no change of scale; what the layer "accumulates" and "requantizes"
                // is its output. An all-zero tensor stays the all-zero tensor it was (with the exponent it had).
                let shape = LayerSpec { m: batch, k, n, act: layer.activation, ko: 0, kw: 0, kx, bits, bias: false, skip_from: layer.skip_from, input_from: layer.input_from, zin: bits as i32, geo: layer.geo, wq: false };
                let (oh, ow) = shape.out_positions();
                specs.push(LayerSpec { m: batch * oh * ow, ..shape });
                spec::validate_execution(&specs)?;
                if !w_float[l].is_empty() || biases.get(l).is_some_and(|b| !b.is_empty()) {
                    return Err(WitnessError::Size { what: format!("weights[{l}] of a max pooling"), expected: 0, found: w_float[l].len() });
                }
                // (the chain of exponents, as `spec::exponents` has it: an all-zero tensor in front of the pooling counts as the bits of
                // the activations, the pooling's `zin`, and behind it the tensor is an ordinary one at that exponent)
                if zero {
                    e_in = bits as i64;
                    zero = false;
                }
                cur = max_pool(&specs[l], &cur);
                q_w.push(Vec::new());
                b_float.push(Vec::new());
                b_q.push(Vec::new());
                acc.push(cur.clone());
                pre.push(cur.clone());
                out.push(cur.clone());
                continue;
            }
            if w_float[l].len() != k * n {
                return Err(WitnessError::Size { what: format!("weights[{l}]"), expected: k * n, found: w_float[l].len() });
            }
            let kw = pot_exponent(absmax(&w_float[l]));
            let qw: Vec<i32> = w_float[l].iter().map(|&v| quantize(v, 2f32.powi(kw), Dtype::F32)).collect();
            // the bias at the exponent of the accumulator, and the skip connection (the exponent of the layer itself is not known yet: the
            // spec has a placeholder until the accumulator is)
            let bf = effective(biases.get(l).map_or(&[][..], |b| b.as_slice()), dtype);
            let zin = spec::zero_input_exponent(&bf, kw, bits);
            if zero {
                e_in = zin as i64;
            }
            let bq = quantize_bias(&bf, e_in + spec::chain_exponent(kw), l)?;
            // (a convolution has a row for every output position of every image)
            let shape = LayerSpec { m: batch, k, n, act: layer.activation, ko: 0, kw, kx, bits, bias: !bf.is_empty(), skip_from: layer.skip_from, input_from: layer.input_from, zin, geo: layer.geo, wq: false };
            let (oh, ow) = shape.out_positions();
            specs.push(LayerSpec { m: batch * oh * ow, ..shape });
            // (only where the new terms need it: the simulation of a plain layer has never validated its shape)
            if specs[l].bias || specs[l].skip_from.is_some() || specs[l].geo != spec::Geo::Dense {
                spec::validate_execution(&specs)?;
                spec::validate_exponents(&specs)?;
            }
            let sources: Vec<&[i32]> = std::iter::once(q_x0.as_slice()).chain(out.iter().map(|o| o.as_slice())).collect();
            let a = accumulate(&specs, l, &cur, &qw, &bq, &sources);
            specs[l].ko = choose_ko_for(&a, bits);
            let spec = specs.pop().expect("pushed above");
            b_float.push(bf);
            b_q.push(bq);
            let r: Vec<i32> = a.iter().map(|&v| activate(v, &spec)).collect();
            let e = spec::layer_exponent(e_in, spec.kw, spec.ko, spec.bits);
            cur = apply_activation(&spec, e, &r);
            zero = spec.ko >= 127 && spec.act.keeps_zero();
            e_in = spec.act.output_exponent_bits(e, spec.bits);
            specs.push(spec);
            q_w.push(qw);
            acc.push(a);
            pre.push(r);
            out.push(cur.clone());
        }
        // the output of the network is a float in the statement: its exponent has to be one a float has
        spec::validate_output_exponent(&specs)?;
        Ok(Self { specs, x0_float, w_float, q_x0, q_w, acc, pre, out, b_float, b_q })
    }

    /// Rebuilds the witness of a device forward pass from the model, the float input and the device trace.
    pub fn from_trace(model: &ModelFile, input: &[f32], trace: &Trace) -> Result<Self, WitnessError> {
        let model = model.completed().map_err(|e| WitnessError::Spec(spec::SpecError::Shape(e)))?;
        let model: &ModelFile = &model;
        let layers = &model.layers;
        if trace.layers.len() != layers.len() {
            return Err(WitnessError::Trace(format!("the trace has {} layers, the model {}", trace.layers.len(), layers.len())));
        }
        if trace.activation_bits != model.activation_bits {
            return Err(WitnessError::Trace(format!("the trace has {}-bit activations, the model {}", trace.activation_bits, model.activation_bits)));
        }
        let bits = model.activation_bits;
        // (for a model with convolutions `batch` counts the images, and a layer has a row for every output position of every image)
        let m = trace.batch as usize;
        let k0 = layers[0].input_per_image();
        if input.len() != m * k0 {
            return Err(WitnessError::Size { what: "input".into(), expected: m * k0, found: input.len() });
        }
        if let Some(index) = input.iter().position(|v| !v.is_finite()) {
            return Err(WitnessError::Float { what: "input".into(), index });
        }
        for (l, w) in model.weights.iter().enumerate() {
            if let Some(index) = w.iter().position(|v| !v.is_finite()) {
                return Err(WitnessError::Float { what: format!("weights[{l}]"), index });
            }
        }
        let x0_float = effective(input, model.dtype);
        let kx = exponent_of(trace.scaler_x).ok_or_else(|| WitnessError::Trace(format!("scaler_x {} is not a power of two", trace.scaler_x)))?;
        let q_x0 = x0_float.iter().map(|&v| quantize(v, trace.scaler_x, Dtype::F32)).collect();
        let mut specs = Vec::new();
        let (mut w_float, mut q_w, mut acc, mut pre) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (l, (layer, lt)) in layers.iter().zip(&trace.layers).enumerate() {
            let ko = exponent_of(lt.scaler_out).ok_or_else(|| WitnessError::Trace(format!("layer {l}: scaler_out {} is not a power of two", lt.scaler_out)))?;
            let kw = exponent_of(lt.scaler_w).ok_or_else(|| WitnessError::Trace(format!("layer {l}: scaler_w {} is not a power of two", lt.scaler_w)))?;
            let rows = {
                let shape = LayerSpec { m, k: layer.in_features as usize, n: layer.out_features as usize, act: layer.activation, ko: 0, kw: 0, kx, bits, bias: false, skip_from: None, input_from: Option::None, zin: bits as i32, geo: layer.geo, wq: false };
                let (oh, ow) = shape.out_positions();
                m * oh * ow
            };
            if lt.acc.len() != rows * layer.out_features as usize {
                return Err(WitnessError::Size { what: format!("the accumulators of layer {l} in the trace"), expected: rows * layer.out_features as usize, found: lt.acc.len() });
            }
            if matches!(layer.geo, spec::Geo::MaxPool { .. }) {
                // a max pooling: no weights and no scalers; what the trace has as its accumulators is its output (as `simulate_model` has it)
                if ko != 0 || kw != 0 {
                    return Err(WitnessError::Trace(format!("layer {l}: a max pooling has the scalers 1, the trace has 2^{kw} and 2^{ko}")));
                }
                if !model.weights[l].is_empty() || !model.bias(l).is_empty() {
                    return Err(WitnessError::Size { what: format!("weights[{l}] of a max pooling"), expected: 0, found: model.weights[l].len() + model.bias(l).len() });
                }
                specs.push(LayerSpec { m: rows, k: layer.in_features as usize, n: layer.out_features as usize, act: layer.activation, ko: 0, kw: 0, kx, bits, bias: false, skip_from: layer.skip_from, input_from: layer.input_from, zin: bits as i32, geo: layer.geo, wq: false });
                let a = lt.acc_values();
                q_w.push(Vec::new());
                w_float.push(Vec::new());
                pre.push(a.clone());
                acc.push(a);
                continue;
            }
            let spec = LayerSpec {
                m: rows,
                k: layer.in_features as usize,
                n: layer.out_features as usize,
                act: layer.activation,
                ko,
                kw,
                kx,
                bits,
                bias: layer.bias,
                skip_from: layer.skip_from,
                // (from the model alone, as the commitment has it: the bias and the exponent of the weights as the device has them)
                zin: spec::zero_input_exponent(&effective(model.bias(l), model.dtype), spec::pot_exponent(effective(&model.weights[l], model.dtype).iter().fold(0.0f32, |a, v| a.max(v.abs()))), bits),
                geo: layer.geo,
                input_from: layer.input_from, wq: false,
            };
            if layer.bias != !model.bias(l).is_empty() || (layer.bias && model.bias(l).len() != layer.out_features as usize) {
                return Err(WitnessError::Size { what: format!("bias[{l}]"), expected: if layer.bias { layer.out_features as usize } else { 0 }, found: model.bias(l).len() });
            }
            let wf = effective(&model.weights[l], model.dtype);
            q_w.push(wf.iter().map(|&v| quantize(v, lt.scaler_w, Dtype::F32)).collect::<Vec<_>>());
            w_float.push(wf);
            let a = lt.acc_values();
            pre.push(a.iter().map(|&v| activate(v, &spec)).collect::<Vec<_>>());
            acc.push(a);
            specs.push(spec);
        }
        // the table activations, at the exponents that follow from the device's scalers
        let out = specs.iter().zip(exponents(&specs)).zip(&pre).map(|((s, (e, _)), r)| apply_activation(s, e, r)).collect();
        // the biases at the exponents of the accumulators, which follow from the device's scalers (a run outside the supported ranges is
        // refused here: the device computed something, but not an execution that can be proven)
        spec::validate_execution(&specs)?;
        spec::validate_exponents(&specs)?;
        spec::validate_output_exponent(&specs)?;
        let b_float: Vec<Vec<f32>> = (0..layers.len()).map(|l| effective(model.bias(l), model.dtype)).collect();
        let b_q = b_float.iter().enumerate().map(|(l, b)| quantize_bias(b, spec::acc_exponent(&specs, l), l)).collect::<Result<Vec<_>, _>>()?;
        let w = Self { specs, x0_float, w_float, q_x0, q_w, acc, pre, out, b_float, b_q };
        // the CPU's requantization must reproduce the device's output
        let device_out = trace.output_values();
        if let Some(index) = device_out.iter().zip(w.output()).position(|(d, c)| d != c).or((device_out.len() != w.output().len()).then_some(0)) {
            let last = w.specs.len() - 1;
            return Err(WitnessError::Output { layer: last, index, expected: *w.output().get(index).unwrap_or(&0), found: *device_out.get(index).unwrap_or(&0) });
        }
        Ok(w)
    }

    /// The quantized values are the quantization of their floats with the exponent the device chooses for them.
    fn check_quantization(&self, what: &str, floats: &[f32], q: &[i32], k: i32, qmax: i32) -> Result<(), WitnessError> {
        if let Some(index) = floats.iter().position(|v| !v.is_finite()) {
            return Err(WitnessError::Float { what: what.into(), index });
        }
        let expected = pot_exponent_for(absmax(floats), qmax);
        if expected >= 127 && floats.iter().any(|&v| v != 0.0) {
            // the exponent is capped at 127, which the constraints reserve for "all zero": a tensor of only tiny non-zero floats is not supported
            let index = floats.iter().position(|&v| v != 0.0).unwrap();
            return Err(WitnessError::Float { what: what.into(), index });
        }
        if expected != k {
            return Err(WitnessError::ScalerExponent { what: what.into(), expected, found: k });
        }
        for (index, (&v, &found)) in floats.iter().zip(q).enumerate() {
            let want = quantize(v, 2f32.powi(k.min(126)), Dtype::F32);
            let (_, m, ep) = float_parts(v);
            if k < 127 && m != 0 && shift_of(ep, k) < 1 {
                return Err(WitnessError::Float { what: what.into(), index });
            }
            if want != found {
                return Err(WitnessError::Quantization { what: what.into(), index, expected: want, found });
            }
        }
        Ok(())
    }

    /// The same execution as a statement about the commitment that holds the QUANTIZED weights
    /// ([`ModelCommitment::new_quantized`]): its proof reads the weights from the commitment and does not repeat their
    /// quantization. (A witness is about the float commitment until this is called.)
    pub fn for_quantized_commitment(mut self) -> Self {
        self.specs.iter_mut().for_each(|s| s.wq = true);
        self
    }

    /// Checks that the witness is a valid execution: shapes, ranges, `acc = q_x @ q_w`, `out = requant(acc)` and the exponents.
    pub fn check(&self) -> Result<(), WitnessError> {
        spec::validate(&self.specs)?;
        spec::validate_exponents(&self.specs)?;
        spec::validate_output_exponent(&self.specs)?;
        let l_count = self.specs.len();
        if self.b_float.len() != l_count || self.b_q.len() != l_count {
            return Err(WitnessError::Size { what: "biases".into(), expected: l_count, found: self.b_float.len().min(self.b_q.len()) });
        }
        if self.q_w.len() != l_count || self.acc.len() != l_count || self.out.len() != l_count || self.pre.len() != l_count {
            return Err(WitnessError::Size { what: "layers".into(), expected: l_count, found: self.q_w.len().min(self.acc.len()).min(self.out.len()).min(self.pre.len()) });
        }
        let exps = exponents(&self.specs);
        let size = |what: String, expected: usize, found: usize| if expected == found { Ok(()) } else { Err(WitnessError::Size { what, expected, found }) };
        // the activations are in [-qa, qa] (127, or 1023 with wide activations), the weights in [-127, 127]
        let qa = self.specs[0].qmax();
        let range = |what: String, values: &[i32], q: i32| match values.iter().position(|v| v.unsigned_abs() > q as u32) {
            Some(index) => Err(WitnessError::Range { what, index, value: values[index] }),
            None => Ok(()),
        };
        size("q_x0".into(), self.specs[0].input_dims().0 * self.specs[0].input_dims().1, self.q_x0.len())?;
        size("x0_float".into(), self.q_x0.len(), self.x0_float.len())?;
        range("q_x0".into(), &self.q_x0, qa)?;
        self.check_quantization("q_x0", &self.x0_float, &self.q_x0, self.specs[0].kx, qa)?;
        for (l, s) in self.specs.iter().enumerate() {
            if s.is_max_pool() {
                // no weights and no bias; the output is the maximum of every window (and what stands for the accumulator and the
                // requantized values is the output)
                size(format!("q_w[{l}]"), 0, self.q_w[l].len())?;
                size(format!("w_float[{l}]"), 0, self.w_float[l].len())?;
                size(format!("b_q[{l}]"), 0, self.b_q[l].len() + self.b_float[l].len())?;
                let expected = max_pool(s, self.x(l));
                for (what, got) in [("out", &self.out[l]), ("acc", &self.acc[l]), ("pre", &self.pre[l])] {
                    size(format!("{what}[{l}]"), expected.len(), got.len())?;
                    if let Some(index) = expected.iter().zip(got.iter()).position(|(e, o)| e != o) {
                        return Err(WitnessError::Output { layer: l, index, expected: expected[index], found: got[index] });
                    }
                }
                continue;
            }
            size(format!("q_w[{l}]"), s.k * s.n, self.q_w[l].len())?;
            size(format!("acc[{l}]"), s.m * s.n, self.acc[l].len())?;
            size(format!("out[{l}]"), s.m * s.n, self.out[l].len())?;
            range(format!("q_w[{l}]"), &self.q_w[l], QMAX)?;
            size(format!("w_float[{l}]"), s.k * s.n, self.w_float[l].len())?;
            self.check_quantization(&format!("q_w[{l}]"), &self.w_float[l], &self.q_w[l], s.kw, QMAX)?;
            range(format!("out[{l}]"), &self.out[l], qa)?;
            // the bias: the quantization of its floats at the exponent of the accumulator
            let b_len = if s.bias { s.n } else { 0 };
            size(format!("b_float[{l}]"), b_len, self.b_float[l].len())?;
            size(format!("b_q[{l}]"), b_len, self.b_q[l].len())?;
            let want_b = quantize_bias(&self.b_float[l], spec::acc_exponent(&self.specs, l), l)?;
            if let Some(index) = want_b.iter().zip(&self.b_q[l]).position(|(e, b)| e != b) {
                return Err(WitnessError::Quantization { what: format!("b_q[{l}]"), index, expected: want_b[index], found: self.b_q[l][index] });
            }
            let sources: Vec<&[i32]> = std::iter::once(self.q_x0.as_slice()).chain(self.out.iter().map(|o| o.as_slice())).collect();
            // acc = x @ w + b + the skip connection. Checked at random first (`products_hold`: the cost of the layer's inputs and
            // outputs, not of its products); only a layer that fails it, or has no such check, is computed again, which also says
            // which accumulator is wrong.
            if !products_hold(&self.specs, l, self.x(l), &self.q_w[l], &self.b_q[l], &sources, &self.acc[l]) {
                let expected = accumulate(&self.specs, l, self.x(l), &self.q_w[l], &self.b_q[l], &sources);
                if let Some(index) = expected.iter().zip(&self.acc[l]).position(|(e, a)| e != a) {
                    return Err(WitnessError::Accumulator { layer: l, index, expected: expected[index], found: self.acc[l][index] });
                }
            }
            // out = the activation of requant(relu?(acc)) at the exponent of the layer: the value itself, its table entry, or the softmax of its row
            let requantized: Vec<i32> = self.acc[l].iter().map(|&a| activate(a, s)).collect();
            let expected = apply_activation(s, exps[l].0, &requantized);
            if let Some(index) = expected.iter().zip(&self.out[l]).position(|(e, o)| e != o) {
                return Err(WitnessError::Output { layer: l, index, expected: expected[index], found: self.out[l][index] });
            }
            size(format!("pre[{l}]"), s.m * s.n, self.pre[l].len())?;
            if let Some(index) = self.acc[l].iter().zip(&self.pre[l]).position(|(&a, &r)| activate(a, s) != r) {
                return Err(WitnessError::Output { layer: l, index, expected: activate(self.acc[l][index], s), found: self.pre[l][index] });
            }
            let ko = choose_ko_for(&self.acc[l], s.bits);
            if ko != s.ko {
                return Err(WitnessError::Exponent { layer: l, expected: ko, found: s.ko });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Pseudo-random floats in `[lo, hi)`.
    pub fn floats(len: usize, seed: u32, lo: f32, hi: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                lo + ((s >> 8) as f32 / (1u32 << 24) as f32) * (hi - lo)
            })
            .collect()
    }

    /// A network `dims[0] -> dims[1] -> ...` of batch `m` with pseudo-random float input and weights.
    pub fn network(m: usize, dims: &[usize], relu: &[bool], seed: u32) -> NetworkWitness {
        let x = floats(m * dims[0], seed, -2.0, 2.0);
        let w: Vec<Vec<f32>> = (0..dims.len() - 1).map(|l| floats(dims[l] * dims[l + 1], seed + 1 + l as u32, -1.0, 1.0)).collect();
        NetworkWitness::simulate(m, dims, relu, &x, &w, Dtype::F32).unwrap()
    }

    /// As [`network`] with any activation per layer.
    pub fn network_with(m: usize, dims: &[usize], acts: &[Activation], seed: u32) -> NetworkWitness {
        // (a network with an exp has small values: exp of a value of 10 or more leaves the exponents a later layer, or the
        // float output, can have, and such a run is refused)
        let (xs, ws) = if acts.contains(&Activation::Exp) { (0.05, 0.1) } else { (2.0, 1.0) };
        let x = floats(m * dims[0], seed, -xs, xs);
        let w: Vec<Vec<f32>> = (0..dims.len() - 1).map(|l| floats(dims[l] * dims[l + 1], seed + 1 + l as u32, -ws, ws)).collect();
        NetworkWitness::simulate_with(m, dims, acts, &x, &w, Dtype::F32).unwrap()
    }

    /// Recomputes the layers from `from` on honestly from the (possibly forged) output of the layer before: what a prover does that cheats in one
    /// place only.
    pub fn recompute_from(w: &mut NetworkWitness, from: usize) {
        for l in from..w.specs.len() {
            let s = w.specs[l];
            let acc = matmul(s.m, s.k, s.n, w.x(l), &w.q_w[l]);
            w.specs[l].ko = choose_ko(&acc);
            let e = exponents(&w.specs)[l].0;
            let spec = w.specs[l];
            w.pre[l] = acc.iter().map(|&a| activate(a, &spec)).collect();
            w.out[l] = apply_activation(&spec, e, &w.pre[l]);
            w.acc[l] = acc;
        }
    }

    #[test]
    fn the_softmax_is_applied_row_by_row() {
        let w = network_with(4, &[8, 16, 8], &[Activation::Softmax, Activation::Softmax], 3);
        w.check().unwrap();
        let exps = exponents(&w.specs);
        for l in 0..2 {
            let n = w.specs[l].n;
            for (r, o) in w.pre[l].chunks(n).zip(w.out[l].chunks(n)) {
                assert_eq!(crate::air::act::softmax_row(Activation::Softmax.table_index(exps[l].0), r).unwrap(), o);
                assert!(o.iter().all(|v| (0..=127).contains(v)) && (120..=136).contains(&o.iter().sum::<i32>()), "{o:?}");
            }
            assert_eq!(exps[l].1, 7);
        }
        let mut forged = w.clone();
        forged.out[1][5] += 1;
        assert!(matches!(forged.check(), Err(WitnessError::Output { layer: 1, index: 5, .. })));
        let mut forged = w.clone();
        forged.specs[0].n = 2000; // more features than a softmax may have (the shapes no longer chain either)
        assert!(forged.check().is_err());
        let wide = LayerSpec { m: 1, k: 1, n: 1025, act: Activation::Softmax, ko: -1, kw: 0, kx: 0, bits: 7, bias: false, skip_from: Option::None, input_from: Option::None, zin: 7, geo: Default::default(), wq: false };
        assert!(wide.validate(0).is_err());
        assert!(LayerSpec { n: 1024, ..wide }.validate(0).is_ok());
    }

    pub const TABLE_ACTIVATIONS: [Activation; 11] = [
        Activation::Sigmoid,
        Activation::Tanh,
        Activation::Swish,
        Activation::Gelu,
        Activation::LeakyRelu(0.1),
        Activation::Relu6,
        Activation::Sqrt,
        Activation::Rsqrt,
        Activation::Exp,
        Activation::Pow(2),
        Activation::Pow(3),
    ];

    #[test]
    fn table_activations_are_applied_to_the_requantized_values() {
        for act in TABLE_ACTIVATIONS {
            let w = network_with(4, &[8, 16, 8], &[act, act], 3);
            w.check().unwrap();
            let exps = exponents(&w.specs);
            for l in 0..2 {
                assert_ne!(w.pre[l], w.out[l], "{act:?}");
                for (r, o) in w.pre[l].iter().zip(&w.out[l]) {
                    assert_eq!(act.apply(exps[l].0, *r), Some(*o));
                }
            }
            // the next layer reads the activated values
            assert_eq!(w.acc[1], matmul(4, 16, 8, &w.out[0], &w.q_w[1]));
            // forged: an output that is not the table entry, a requantized value that is not the requantization
            let mut forged = w.clone();
            forged.out[0][3] += 1;
            assert!(matches!(forged.check(), Err(WitnessError::Output { layer: 0, .. } | WitnessError::Range { .. } | WitnessError::Accumulator { .. })));
            let mut forged = w.clone();
            forged.pre[1][2] += 1;
            assert!(matches!(forged.check(), Err(WitnessError::Output { layer: 1, index: 2, .. })));
            let mut forged = w.clone();
            forged.specs[0].act = Activation::None;
            assert!(forged.check().is_err());
        }
        // without a table activation the requantized values are the output
        let w = network(4, &[8, 16, 8], &[true, false], 3);
        assert_eq!(w.pre, w.out);
    }

    #[test]
    fn simulated_networks_are_valid() {
        for (m, dims, relu) in [(2, vec![3, 5], vec![false]), (4, vec![8, 16, 8], vec![true, false]), (3, vec![5, 4, 6, 2], vec![true, true, true])] {
            network(m, &dims, &relu, 5).check().unwrap();
        }
        let x = floats(6, 1, -2.0, 2.0);
        let w = vec![floats(12, 2, -1.0, 1.0)];
        NetworkWitness::simulate(2, &[3, 4], &[false], &x, &w, Dtype::Bf16).unwrap().check().unwrap();
    }

    #[test]
    fn reject_forged_witnesses() {
        let original = network(4, &[8, 16, 8], &[true, false], 9);
        let mut forged = original.clone();
        forged.acc[0][3] += 1;
        assert!(matches!(forged.check(), Err(WitnessError::Accumulator { layer: 0, index: 3, .. })));
        let mut forged = original.clone();
        forged.q_w[1][0] = 128;
        assert!(matches!(forged.check(), Err(WitnessError::Range { .. })));
        let mut forged = original.clone();
        forged.out[0][2] = if forged.out[0][2] == 5 { 6 } else { 5 };
        assert!(matches!(forged.check(), Err(WitnessError::Output { layer: 0, index: 2, .. })));
        let mut forged = original.clone();
        forged.specs[1].ko -= 1;
        assert!(matches!(forged.check(), Err(WitnessError::Output { layer: 1, .. } | WitnessError::Exponent { layer: 1, .. })));
        // a quantized value that is not the quantization of its float
        let mut forged = original.clone();
        forged.q_x0[0] += 1;
        assert!(matches!(forged.check(), Err(WitnessError::Quantization { .. } | WitnessError::Accumulator { .. })));
        let mut forged = original.clone();
        forged.w_float[0][5] = -forged.w_float[0][5];
        assert!(matches!(forged.check(), Err(WitnessError::Quantization { .. })));
        // an exponent that is not the largest one that fits
        let mut forged = original.clone();
        forged.specs.iter_mut().for_each(|s| s.kx -= 1);
        assert!(matches!(forged.check(), Err(WitnessError::ScalerExponent { .. })));
        let mut forged = original.clone();
        forged.specs[1].kx -= 1; // the layers must agree on the scaler of the input
        assert!(matches!(forged.check(), Err(WitnessError::Spec(_))));
        let mut forged = original.clone();
        forged.specs[1].kw += 1;
        assert!(matches!(forged.check(), Err(WitnessError::ScalerExponent { .. })));
        // a float that is not finite
        let mut forged = original;
        forged.x0_float[1] = f32::NAN;
        assert!(matches!(forged.check(), Err(WitnessError::Float { .. })));
    }

    #[test]
    fn float_parts_and_shifts() {
        assert_eq!(float_parts(1.0), (0, 1 << 23, 127));
        assert_eq!(float_parts(-0.5), (1, 1 << 23, 126));
        assert_eq!(float_parts(0.0), (0, 0, 1));
        assert_eq!(float_parts(f32::from_bits(1)), (0, 1, 1)); // the smallest subnormal
        // 1.0 * 2^6 = 64 = m * 2^-sh with m = 2^23: sh = 17
        assert_eq!(shift_of(127, 6), 17);
    }

    #[test]
    fn bf16_rounding_and_quantization() {
        assert_eq!(round_bf16(1.0), 1.0);
        assert_eq!(round_bf16(1.0 + 1.0 / 256.0), 1.0); // a tie rounds to even
        assert_eq!(round_bf16(1.0 + 3.0 / 256.0), 1.0 + 2.0 / 128.0);
        assert_eq!(quantize(0.5, 64.0, Dtype::F32), 32);
        assert_eq!(quantize(2.5 / 64.0, 64.0, Dtype::F32), 2); // 2.5 rounds to even
        assert_eq!(quantize(-3.5 / 64.0, 64.0, Dtype::F32), -4);
    }
}
