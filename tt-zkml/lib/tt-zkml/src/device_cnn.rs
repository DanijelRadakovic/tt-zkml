//! A model with convolutions on the device, LAYER BY LAYER ([`super::Model`] of layers that are not all fully connected, where
//! the one-program path of the device, `ttzk_conv_model_*`, does not take the model or the batch).
//!
//! The device runs fully connected layers. A convolution is one: the rows are the output positions of every image, the columns
//! the window (`c * kh * kw` values, zeros where the window is in the padding). So the HOST builds that matrix for every
//! convolution from the output of the layer in front (im2col), the DEVICE quantizes the input and the weights and computes the
//! accumulators (the matmul and the bias), and the host requantizes them (the ReLU, the scaler, the rounding: integers, as the
//! device does it) and does the 2 x 2 max pooling. Only the scalers and the accumulators of a call are read from the device. Every layer is a call of the device, or several:
//!
//! * a layer whose weights and input do not fit the memory of the cores in one call ([`plan_calls`]: in f32, more than about
//!   3000 input features) is run in parts of its input features; the host adds the accumulators of the parts and requantizes
//!   the sum;
//! * a layer with more rows than a call takes ([`CALL_ROWS`]: many images, or a large feature map) is run in slices of its
//!   rows; the host requantizes all of them with the one scaler of the layer.
//!
//! The result is the trace of the MODEL (one entry per layer, its real rows and columns), with the integers of
//! [`crate::witness::NetworkWitness::simulate_model`]: what a call is given is padded so that the device chooses the scalers of
//! the whole layer.
//!
//! * A column of the input with zero weights holds the largest value of the input's scale (`127 * 2^-e`; for the input of the
//!   network its largest magnitude): every call quantizes its part of the input at the scale of the whole tensor, also when
//!   no value of it is above 63 (the scale of a layer's output follows its accumulators, and the ReLU can remove the largest).
//! * A part of a layer has, in a row of the weights whose input column is zero, the largest weight of the layer: the parts
//!   quantize their weights at the scale of the layer's.
//! * The rows are filled up to the tiles of the device with copies of the first row (a copy changes no maximum), the output
//!   features with zero weights and a zero bias.

use super::{Activation, Device, Dtype, Error, Geo, Layer, LayerTrace, Model, Result, Trace};
use crate::air::spec::{activate, choose_ko_for, skip_round, LayerSpec, MAX_SKIP_ROUND, MAX_SKIP_SHIFT};
use tt_zkml_sys as sys;

/// The rows of one call, at most.
const CALL_ROWS: usize = 1024;
/// What the buffers of a call may take of the memory of a core (1.46 MB are free; the rest is for the small buffers).
const L1_BUDGET: usize = 1_300_000;

/// Whether a call of `kt` tile columns of input features and `mt_all` tile rows fits the cores of some grid: `r` grid rows
/// (slices of the rows) times `c` grid columns (slices of the output features), as the operation places them on the 11 x 10
/// worker cores (a grid row of more than 10 cores takes two rows of them). A core holds the floats of its rows of the input
/// and of its columns of the weights, their bytes (two buffers of activations), and its part of the accumulator and the bias.
fn call_fits(kt: usize, np: usize, mt_all: usize, dtype: Dtype) -> bool {
    let float = if dtype == Dtype::F32 { 4096 } else { 2048 };
    let nt_all = np / 32;
    (1..=nt_all.min(16)).filter(|c| nt_all % c == 0).any(|c| {
        let r_max = 11 / c.div_ceil(10);
        (1..=mt_all.min(r_max)).filter(|r| mt_all % r == 0).any(|r| {
            let (mt, nt) = (mt_all / r, nt_all / c);
            mt * kt * float + (kt + 1) * nt * (float + 1024) + 2 * mt * kt * 1024 + (mt + 1) * nt * 4096 <= L1_BUDGET
        })
    })
}

/// How a layer of `k` input features is run: the number of parts of its input features and the rows of a call. The fewest
/// parts, and for them the most rows, that fit the cores.
fn plan_calls(k: usize, np: usize, dtype: Dtype) -> (usize, usize) {
    for count in 1..=k {
        // (a part has the column of the input's scale and, if there are several, the one of the weights' scale)
        let kt = (k.div_ceil(count) + 1 + (count > 1) as usize).div_ceil(32);
        let mut rows = CALL_ROWS;
        while rows >= 32 {
            if call_fits(kt, np, rows / 32, dtype) {
                return (count, rows);
            }
            rows /= 2;
        }
    }
    (k, 32)
}

fn invalid(message: String) -> Error {
    Error { status: sys::TTZK_ERR_INVALID_ARGUMENT, message }
}

fn up32(n: usize) -> usize {
    n.div_ceil(32) * 32
}

fn exponent_of(scaler: f32, what: &str, l: usize) -> Result<i32> {
    let e = scaler.log2();
    // (127: the device's "this tensor is all zero"; the chain of scales of such a run is not one this path rebuilds)
    if !(scaler > 0.0) || e.fract() != 0.0 || e.abs() >= 100.0 {
        return Err(invalid(format!("layer {l}: {what} is {scaler} (an all-zero tensor?): not supported in a model with convolutions on the device")));
    }
    Ok(e as i32)
}

/// A call of the device for the input features `lo .. hi` of a layer.
struct Part<'d> {
    model: Model<'d>,
    lo: usize,
    hi: usize,
    /// (the input features of the call: `hi - lo`, the column of the input's scale, for a part the column of the weights' scale,
    /// filled up to 32)
    kp: usize,
}

struct Stage<'d> {
    /// Empty: a max pooling (the host's).
    parts: Vec<Part<'d>>,
    /// The input features of the layer as a fully connected one (`c * kh * kw` for a convolution, also a depthwise one).
    k: usize,
    np: usize,
    /// The rows of one call.
    call_rows: usize,
}

pub(super) struct Cnn<'d> {
    stages: Vec<Stage<'d>>,
}

/// `f(i, row)` for every row of `out` (`[.., len]`). (On one thread: starting threads for the largest of these copies, about
/// 600,000 floats, took longer than the copy, 2026-12-17.)
fn each_row(out: &mut [f32], len: usize, f: impl Fn(usize, &mut [f32])) {
    out.chunks_mut(len).enumerate().for_each(|(i, row)| f(i, row));
}

fn dense_k(layer: &Layer) -> usize {
    match layer.geo {
        Geo::Conv { c, kh, kw, .. } => (c * kh * kw) as usize,
        _ => layer.in_features as usize,
    }
}

/// The matrix `[rows, k]` a layer reads from the tensor in front of it (`[images * h * w, c]`, or `[images, k]` for a fully
/// connected layer): a row per image, or per output position of every image.
fn gather(layer: &Layer, src: &[f32], images: usize) -> (usize, Vec<f32>) {
    match layer.geo {
        Geo::Dense => (images, src.to_vec()),
        Geo::Flat { h, w, c } => {
            // feature `ch * (h * w) + p` is channel `ch` of position `p`
            let (hw, c) = ((h * w) as usize, c as usize);
            let mut out = vec![0f32; images * hw * c];
            for b in 0..images {
                for p in 0..hw {
                    for ch in 0..c {
                        out[b * hw * c + ch * hw + p] = src[(b * hw + p) * c + ch];
                    }
                }
            }
            (images, out)
        }
        Geo::Conv { h, w, c, kh, kw, stride, pad, .. } => {
            let (h, w, c, kh, kw, stride, pad) = (h as usize, w as usize, c as usize, kh as usize, kw as usize, stride as usize, pad as usize);
            let (oh, ow) = ((h + 2 * pad - kh) / stride + 1, (w + 2 * pad - kw) / stride + 1);
            let k = c * kh * kw;
            let mut out = vec![0f32; images * oh * ow * k];
            each_row(&mut out, k, |r, row| {
                let (b, oy, ox) = (r / (oh * ow), r / ow % oh, r % ow);
                for ky in 0..kh {
                    let y = oy * stride + ky;
                    if y < pad || y >= h + pad {
                        continue;
                    }
                    for kx in 0..kw {
                        let x = ox * stride + kx;
                        if x < pad || x >= w + pad {
                            continue;
                        }
                        let px = &src[((b * h + y - pad) * w + x - pad) * c..][..c];
                        let at = ky * kw + kx;
                        for (ci, &v) in px.iter().enumerate() {
                            row[ci * kh * kw + at] = v;
                        }
                    }
                }
            });
            (images * oh * ow, out)
        }
        Geo::MaxPool { .. } => unreachable!("a pooling has no stage of the device"),
    }
}

/// The weights of a layer as those of a fully connected one, `[k, n]`: a depthwise convolution has its window in the rows of
/// its own channel and zeros elsewhere.
fn dense_weights(layer: &Layer, w: &[f32]) -> Vec<f32> {
    match layer.geo {
        Geo::Conv { c, kh, kw, depthwise: true, .. } => {
            let (c, taps, n) = (c as usize, (kh * kw) as usize, layer.out_features as usize);
            let mut out = vec![0f32; c * taps * n];
            for j in 0..n.min(c) {
                for t in 0..taps {
                    out[(j * taps + t) * n + j] = w[t * n + j];
                }
            }
            out
        }
        _ => w.to_vec(),
    }
}

fn sign_magnitude(v: i32) -> u32 {
    if v < 0 { 0x8000_0000 | v.unsigned_abs() } else { v as u32 }
}

impl<'d> Cnn<'d> {
    pub(super) fn new(device: &'d Device, layers: &[Layer], dtype: Dtype, activation_bits: u32) -> Result<Cnn<'d>> {
        if activation_bits != 7 {
            return Err(invalid("a model with convolutions has 7-bit activations on the device".into()));
        }
        if matches!(layers.first().map(|l| l.geo), Some(Geo::MaxPool { .. })) {
            return Err(invalid("the first layer of a model on the device is not a max pooling".into()));
        }
        let mut stages = Vec::new();
        for (l, layer) in layers.iter().enumerate() {
            if layer.input_from.is_some_and(|s| s < 0 || s as usize + 1 >= l) {
                return Err(invalid(format!("layer {l}: it reads the output of an earlier layer that is not the one in front of it")));
            }
            // (a skip connection: the host adds the output of the earlier layer to the accumulators it has summed, `forward`)
            if layer.skip_from.is_some_and(|s| s < 0 || s as usize >= l) || (layer.skip_from.is_some() && !matches!(layer.geo, Geo::Dense | Geo::Conv { depthwise: false, .. })) {
                return Err(invalid(format!("layer {l}: a skip connection of a convolution or a fully connected layer comes from an earlier layer")));
            }
            // (the host requantizes the accumulators of a layer: a ReLU6, which keeps the exponent, is its table on the result)
            if !matches!(layer.activation, Activation::None | Activation::Relu | Activation::Relu6) {
                return Err(invalid(format!("layer {l}: a model with convolutions has ReLU, ReLU6 or no activation on the device")));
            }
            let (k, np) = (dense_k(layer), up32(layer.out_features as usize));
            let mut parts = Vec::new();
            let mut call_rows = CALL_ROWS;
            if !matches!(layer.geo, Geo::MaxPool { .. }) {
                let (count, rows) = plan_calls(k, np, dtype);
                call_rows = rows;
                for p in 0..count {
                    let (lo, hi) = (p * k / count, (p + 1) * k / count);
                    let kp = up32(hi - lo + 1 + (count > 1) as usize);
                    // A call has no activation: only its accumulators are read, and the host requantizes those of the whole layer.
                    // Every call has a bias (zeros, if it is not the first part of a layer with one): a network with a bias has
                    // the integer requantizer of the device for every layer, on a grid of cores too, which is what takes more
                    // than 1024 input features in one call.
                    let part = Layer::new(kp as u32, np as u32, Activation::None).with_bias();
                    parts.push(Part { model: Model::new(device, &[part], dtype)?, lo, hi, kp });
                }
            }
            stages.push(Stage { parts, k, np, call_rows });
        }
        Ok(Cnn { stages })
    }

    pub(super) fn load(&mut self, layers: &[Layer], weights: &[Vec<f32>], biases: &[Vec<f32>]) -> Result<()> {
        if weights.len() != layers.len() {
            return Err(invalid(format!("{} weight tensors for {} layers", weights.len(), layers.len())));
        }
        for (l, (layer, stage)) in layers.iter().zip(&mut self.stages).enumerate() {
            let bias = biases.get(l).map_or(&[][..], |b| b.as_slice());
            if stage.parts.is_empty() {
                if !weights[l].is_empty() || !bias.is_empty() {
                    return Err(invalid(format!("layer {l}: a max pooling has no weights and no bias")));
                }
                continue;
            }
            let n = layer.out_features as usize;
            if weights[l].len() != layer.weights() || bias.len() != if layer.bias { n } else { 0 } {
                return Err(invalid(format!("layer {l}: {} weights and {} bias values, expected {} and {}", weights[l].len(), bias.len(), layer.weights(), if layer.bias { n } else { 0 })));
            }
            let w = dense_weights(layer, &weights[l]);
            let wmax = w.iter().fold(0f32, |a, b| a.max(b.abs()));
            let split = stage.parts.len() > 1;
            for (p, part) in stage.parts.iter_mut().enumerate() {
                let mut wp = vec![0f32; part.kp * stage.np];
                for i in 0..part.hi - part.lo {
                    wp[i * stage.np..i * stage.np + n].copy_from_slice(&w[(part.lo + i) * n..(part.lo + i + 1) * n]);
                }
                if split {
                    // (the row behind the column of the input's scale: its input column is zero)
                    wp[(part.hi - part.lo + 1) * stage.np] = wmax;
                }
                let mut bp = if p == 0 { bias.to_vec() } else { Vec::new() };
                bp.resize(stage.np, 0.0);
                part.model.load_parameters_with(&[wp], &[bp])?;
            }
        }
        Ok(())
    }

    /// `x`: `[images, h, w, c]` row-major (`[images, in_features]` if the first layer is fully connected).
    pub(super) fn forward(&self, layers: &[Layer], x: &[f32], images: u32) -> Result<Trace> {
        let images = images as usize;
        if images == 0 || x.len() != images * layers[0].input_per_image() {
            return Err(invalid(format!("the input has {} values, {} images of {} are expected", x.len(), images, layers[0].input_per_image())));
        }
        let mut trace_layers = Vec::with_capacity(layers.len());
        // the tensor in front of the layer: floats (the input of the network), then integers times 2^-exponent
        let mut floats = x.to_vec();
        let mut cur: Vec<i32> = Vec::new();
        let mut exponent: Option<i32> = None;
        let mut scaler_x = 0f32;
        // the outputs that a later layer adds through a skip connection, with their exponents
        // (and those that a layer other than the next one reads: a branch)
        let is_source = |l: usize| layers.iter().any(|y| y.skip_from == Some(l as i32) || y.input_from == Some(l as i32));
        let mut sources: Vec<Option<(Vec<i32>, i32)>> = vec![None; layers.len()];
        for (l, (layer, stage)) in layers.iter().zip(&self.stages).enumerate() {
            let n = layer.out_features as usize;
            if let Some(from) = layer.input_from {
                // a branch: the layer reads the output of an earlier layer, at the scale of that output
                let (tensor, e) = sources[from as usize].as_ref().expect("an earlier layer, kept");
                cur = tensor.clone();
                exponent = Some(*e);
            }
            if let Geo::MaxPool { h, w, c } = layer.geo {
                let (h, w, c) = (h as usize, w as usize, c as usize);
                if cur.len() != images * h * w * c {
                    return Err(invalid(format!("layer {l}: the max pooling reads {} x {h} x {w} x {c} values, the layer in front gives {}", images, cur.len())));
                }
                let mut out = Vec::with_capacity(cur.len() / 4);
                for b in 0..images {
                    for y in 0..h / 2 {
                        for px in 0..w / 2 {
                            for ch in 0..c {
                                let at = |yy: usize, xx: usize| cur[((b * h + yy) * w + xx) * c + ch];
                                out.push(at(2 * y, 2 * px).max(at(2 * y, 2 * px + 1)).max(at(2 * y + 1, 2 * px)).max(at(2 * y + 1, 2 * px + 1)));
                            }
                        }
                    }
                }
                // in the trace: the scalers 1, and the output of the pooling where a layer has its accumulators
                trace_layers.push(LayerTrace { out_features: n as u32, scaler_w: 1.0, scaler_out: 1.0, acc: out.iter().map(|&v| sign_magnitude(v)).collect() });
                if is_source(l) {
                    sources[l] = Some((out.clone(), exponent.expect("a pooling behind a layer")));
                }
                cur = out;
                continue;
            }
            if let Some(e) = exponent {
                let scale = 2f64.powi(-e);
                floats = cur.iter().map(|&v| (v as f64 * scale) as f32).collect();
            }
            if floats.len() != images * layer.input_per_image() {
                return Err(invalid(format!("layer {l}: reads {} values per image, the layer in front gives {}", layer.input_per_image(), floats.len() / images)));
            }
            let (rows, matrix) = gather(layer, &floats, images);
            let k = stage.k;
            // the value that holds the scale of the input in every call
            let pin = match exponent {
                Some(e) => (127.0 * 2f64.powi(-e)) as f32,
                None => floats.iter().fold(0f32, |a, b| a.max(b.abs())),
            };
            let mut acc = vec![0i32; rows * n];
            let (mut kx, mut kw): (Option<i32>, Option<i32>) = (None, None);
            for first in (0..rows).step_by(stage.call_rows) {
                let count = stage.call_rows.min(rows - first);
                let mp = up32(count);
                for part in &stage.parts {
                    let (lo, hi, kp, kc) = (part.lo, part.hi, part.kp, part.hi - part.lo);
                    let mut xp = vec![0f32; mp * kp];
                    each_row(&mut xp, kp, |i, row| {
                        let src = first + if i < count { i } else { 0 };
                        row[..kc].copy_from_slice(&matrix[src * k + lo..src * k + hi]);
                        row[kc] = pin;
                    });
                    let t = part.model.forward_accumulators(&xp, mp as u32)?;
                    // every call has the scalers of the layer
                    let (cx, cw) = (exponent_of(t.scaler_x, "the scaler of the input", l)?, exponent_of(t.layers[0].scaler_w, "the scaler of the weights", l)?);
                    if *kx.get_or_insert(cx) != cx || *kw.get_or_insert(cw) != cw || exponent.is_some_and(|e| e != cx) {
                        return Err(Error { status: sys::TTZK_ERR_INTERNAL, message: format!("layer {l}: a call of the device has the scalers 2^{cx} and 2^{cw}, the layer 2^{} and 2^{}", exponent.or(kx).unwrap_or(cx), kw.unwrap_or(cw)) });
                    }
                    // (the accumulators of the device: bit 31 the sign, the rest the magnitude)
                    let a = &t.layers[0].acc;
                    for i in 0..count {
                        for (s, &v) in acc[(first + i) * n..][..n].iter_mut().zip(&a[i * stage.np..][..n]) {
                            *s += if v >> 31 != 0 { -((v & 0x7FFF_FFFF) as i32) } else { v as i32 };
                        }
                    }
                }
            }
            let (kx, kw) = (kx.expect("a call"), kw.expect("a call"));
            // The skip connection: the output of the earlier layer at the scale of the accumulators, `a * 2^d`, or rounded to it
            // (half to even) where it is finer. The device has computed `x @ w + b`; the sum is what the layer requantizes.
            if let Some(from) = layer.skip_from {
                let (src, e_src) = sources[from as usize].as_ref().expect("an earlier layer, kept");
                if src.len() != acc.len() {
                    return Err(invalid(format!("layer {l}: its skip connection adds a tensor of {} values to {} accumulators", src.len(), acc.len())));
                }
                let d = (kx + kw) as i64 - *e_src as i64;
                if d > MAX_SKIP_SHIFT {
                    return Err(invalid(format!("layer {l}: its skip connection is not supported for this input: the added values have the exponent {e_src}, the accumulator {} (the difference must be at most {MAX_SKIP_SHIFT})", kx + kw)));
                }
                let d = d.max(-MAX_SKIP_ROUND);
                for (a, &v) in acc.iter_mut().zip(src) {
                    *a += if d < 0 { skip_round(v, (-d) as u32) } else { v << d };
                }
            }
            // the requantization of the whole layer, as the device does it: the scaler of the largest accumulator, the ReLU, the rounding
            let ko = choose_ko_for(&acc, 7);
            if ko >= 41 {
                return Err(invalid(format!("layer {l}: all its accumulators are zero: not supported in a model with convolutions on the device")));
            }
            let spec = LayerSpec { m: rows, k, n, act: layer.activation, ko, kw: 0, kx: 0, bits: 7, bias: layer.bias, skip_from: None, input_from: Option::None, zin: 7, geo: layer.geo, wq: false };
            let out: Vec<i32> = acc.iter().map(|&a| activate(a, &spec)).collect();
            let out = if spec.act.is_table() { spec.act.apply_layer_bits((kx + kw + ko) as i64, n, &out, 7) } else { out };
            if exponent.is_none() {
                scaler_x = 2f32.powi(kx);
            }
            trace_layers.push(LayerTrace { out_features: n as u32, scaler_w: 2f32.powi(kw), scaler_out: 2f32.powi(ko), acc: acc.iter().map(|&v| sign_magnitude(v)).collect() });
            exponent = Some(kx + kw + ko);
            if is_source(l) {
                sources[l] = Some((out.clone(), kx + kw + ko));
            }
            cur = out;
        }
        Ok(Trace {
            batch: images as u32,
            in_features: layers[0].in_features,
            scaler_x,
            layers: trace_layers,
            output: cur.iter().map(|&v| if v < 0 { 0x80 | v.unsigned_abs() as u8 } else { v as u8 }).collect(),
            activation_bits: 7,
            output16: Vec::new(),
            output_exponent: exponent.expect("a layer that is not a pooling"),
        })
    }
}
