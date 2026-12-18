//! The on-disk format of a model and of an input.
//!
//! A model is a directory:
//!
//! ```text
//! model/
//!   model.json     {"dtype": "bf16", "layers": [{"in": 64, "out": 128, "activation": "relu", "weights": "w0.f32"}, ...]}
//!                  "activation": "none" (default), "relu", "relu6", "sigmoid", "tanh", "swish", "gelu", {"leaky_relu": 0.01},
//!                  "softmax", "sqrt", "rsqrt", "exp" or {"pow": 2}
//!                  ("relu": true is still read, as "activation": "relu")
//!                  a layer may also have "bias": "b0.f32" (its bias, `out` values) and "skip_from": 0 (the layer whose output is added
//!                  before its activation; -1 is the input of the network)
//!                  "activation_bits": 10 next to "dtype" gives the activations 10 bits of magnitude instead of 7
//!   w0.f32 ...     the W of a layer, [in, out] row-major, little-endian f32
//! ```
//!
//! An input is a little-endian f32 file, `[batch, in]` row-major; `batch` follows from its size.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::device::{Activation, Dtype, Layer};

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct LayerEntry {
    #[serde(rename = "in")]
    pub in_features: u32,
    #[serde(rename = "out")]
    pub out_features: u32,
    /// Older spelling of `"activation": "relu"`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub relu: bool,
    #[serde(default)]
    pub activation: Activation,
    /// File name of the weights, relative to the model directory. Not there for a layer without weights of its own: a max
    /// pooling, and an average pooling (whose weights are 1/4).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub weights: String,
    /// File name of the bias (`out` values), if the layer has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bias: Option<String>,
    /// The layer whose output is added before the activation of this layer (-1: the input of the network).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skip_from: Option<i32>,
    /// The earlier layer whose output this layer reads, if it is not the layer in front of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_from: Option<i32>,
    /// A convolution or a layer on a feature map (`crate::air::spec::Geo`); a fully connected layer has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometry: Option<crate::air::spec::Geo>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Manifest {
    pub dtype: String,
    pub layers: Vec<LayerEntry>,
    /// The bits of magnitude of the activations: 7 (the default; not written then) or 10.
    #[serde(default = "narrow", skip_serializing_if = "is_narrow")]
    pub activation_bits: u32,
}

fn narrow() -> u32 {
    crate::air::spec::BITS_NARROW
}
fn is_narrow(bits: &u32) -> bool {
    *bits == crate::air::spec::BITS_NARROW
}

/// A model read from disk.
#[derive(Debug, Clone)]
pub struct ModelFile {
    pub dtype: Dtype,
    pub layers: Vec<Layer>,
    pub weights: Vec<Vec<f32>>,
    /// The bits of magnitude of the quantized activations (the input of the network and the output of every layer): 7, or 10 (values in
    /// `[-1023, 1023]`: 8 times finer steps, for a slower device run and a larger proof; at most 2048 inputs per layer). The weights
    /// have 7 bits in both cases. It is part of the model: of its commitment and of what a proof is about.
    pub activation_bits: u32,
    /// The biases: `biases[l]` for a layer with `bias` (`out_features` values), empty for the others; the whole vector may be empty if no
    /// layer has one.
    pub biases: Vec<Vec<f32>>,
}

impl ModelFile {
    /// The model with the weights of its average poolings filled in ([`crate::device::complete_weights`]): itself where they are
    /// there. What the library computes with; a model may leave those tensors empty.
    pub fn completed(&self) -> Result<std::borrow::Cow<'_, ModelFile>, String> {
        use std::borrow::Cow;
        Ok(match crate::device::complete_weights(&self.layers, &self.weights)? {
            Cow::Borrowed(_) => Cow::Borrowed(self),
            Cow::Owned(weights) => Cow::Owned(ModelFile { weights, ..self.clone() }),
        })
    }

    /// The bias of layer `l`: empty if the layer has none.
    pub fn bias(&self, l: usize) -> &[f32] {
        self.biases.get(l).map_or(&[], |b| b.as_slice())
    }
}

pub fn parse_dtype(s: &str) -> Result<Dtype, String> {
    match s {
        "f32" | "float32" => Ok(Dtype::F32),
        "bf16" | "bfloat16" => Ok(Dtype::Bf16),
        other => Err(format!("unknown dtype '{other}' (use f32 or bf16)")),
    }
}

pub fn dtype_name(d: Dtype) -> &'static str {
    match d {
        Dtype::F32 => "f32",
        Dtype::Bf16 => "bf16",
    }
}

pub fn read_f32(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() % 4 != 0 {
        return Err(format!("{}: the size is not a multiple of 4 bytes", path.display()));
    }
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

pub fn write_f32(path: &Path, values: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// Reads `model.json` and the weights of the model directory `dir`; checks the sizes.
pub fn load_model(dir: &Path) -> Result<ModelFile, String> {
    let manifest_path = dir.join("model.json");
    let text = fs::read_to_string(&manifest_path).map_err(|e| format!("{}: {e}", manifest_path.display()))?;
    let m: Manifest = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", manifest_path.display()))?;
    let dtype = parse_dtype(&m.dtype)?;
    let mut layers = Vec::new();
    let mut weights = Vec::new();
    let mut biases = Vec::new();
    for (i, l) in m.layers.iter().enumerate() {
        if l.in_features == 0 || l.out_features == 0 {
            return Err(format!("layer {i}: a layer needs at least one input and one output feature"));
        }
        if l.relu && !matches!(l.activation, Activation::None | Activation::Relu) {
            return Err(format!("layer {i}: \"relu\": true and another activation"));
        }
        let activation = if l.relu { Activation::Relu } else { l.activation };
        activation.validate().map_err(|e| format!("layer {i}: {e}"))?;
        let bias = match &l.bias {
            Some(name) => {
                if name.is_empty() || name.contains(['/', '\\']) || name == ".." {
                    return Err(format!("layer {i}: the bias must be a file name in the model directory, not '{name}'"));
                }
                let b = read_f32(&dir.join(name))?;
                if b.len() != l.out_features as usize {
                    return Err(format!("layer {i}: {name} has {} values, expected {} (one per output feature)", b.len(), l.out_features));
                }
                b
            }
            None => Vec::new(),
        };
        let layer = Layer { in_features: l.in_features, out_features: l.out_features, activation, bias: l.bias.is_some(), skip_from: l.skip_from, geo: l.geometry.unwrap_or_default(), input_from: l.input_from };
        // the weights are a file of the model directory, not a path out of it; a pooling needs none (a max pooling has no
        // weights, those of an average pooling are filled in below)
        let w = if l.weights.is_empty() && (layer.weights() == 0 || layer.is_avg_pool2d()) {
            Vec::new()
        } else {
            if l.weights.is_empty() || l.weights.contains(['/', '\\']) || l.weights == ".." {
                return Err(format!("layer {i}: the weights must be a file name in the model directory, not '{}'", l.weights));
            }
            let w = read_f32(&dir.join(&l.weights))?;
            if w.len() != layer.weights() {
                return Err(format!("layer {i}: {} has {} values, expected {} ({} x {})", l.weights, w.len(), layer.weights(), l.in_features, l.out_features));
            }
            w
        };
        layers.push(layer);
        weights.push(w);
        biases.push(bias);
    }
    if layers.is_empty() {
        return Err("the model has no layers".into());
    }
    if m.activation_bits != crate::air::spec::BITS_NARROW && m.activation_bits != crate::air::spec::BITS_WIDE {
        return Err(format!("activation_bits must be 7 or 10, not {}", m.activation_bits));
    }
    let weights = crate::device::complete_weights(&layers, &weights)?.into_owned();
    Ok(ModelFile { dtype, layers, weights, activation_bits: m.activation_bits, biases })
}

/// Writes a model directory (`model.json` and the weights).
pub fn save_model(dir: &Path, model: &ModelFile) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut entries = Vec::new();
    for (i, (l, w)) in model.layers.iter().zip(&model.weights).enumerate() {
        // (a pooling has no file of weights)
        let name = if l.weights() == 0 || l.is_avg_pool2d() { String::new() } else { format!("w{i}.f32") };
        if !name.is_empty() {
            write_f32(&dir.join(&name), w)?;
        }
        let bias = if l.bias {
            let name = format!("b{i}.f32");
            write_f32(&dir.join(&name), model.bias(i))?;
            Some(name)
        } else {
            None
        };
        entries.push(LayerEntry { in_features: l.in_features, out_features: l.out_features, relu: false, activation: l.activation, weights: name, bias, skip_from: l.skip_from, input_from: l.input_from, geometry: (l.geo != crate::air::spec::Geo::Dense).then_some(l.geo) });
    }
    let manifest = Manifest { dtype: dtype_name(model.dtype).to_string(), layers: entries, activation_bits: model.activation_bits };
    let text = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(dir.join("model.json"), text).map_err(|e| format!("model.json: {e}"))
}
