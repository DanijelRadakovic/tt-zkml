//! Safe wrappers over the C ABI of tt-zkml (the `abi` project of the repository).
//!
//! The device context of tt-metal is thread-affine: open the [`Device`], create and run the [`Model`]s and drop them all on ONE thread, before the
//! process exits. The types here are therefore `!Send` and `!Sync`, and a [`Model`] borrows its device so it cannot outlive it.

use std::ffi::CStr;
use std::fmt;
use std::marker::PhantomData;
use std::os::raw::c_char;
use std::ptr;

use tt_zkml_sys as sys;

/// A call into the library failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub status: i32,
    pub message: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (status {})", self.message, self.status)
    }
}

impl std::error::Error for Error {}

type Result<T> = std::result::Result<T, Error>;

fn cstr(p: *const c_char) -> String {
    // SAFETY: the library returns NUL-terminated strings; they are copied at once.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

fn check(status: sys::ttzk_status) -> Result<()> {
    if status == sys::TTZK_OK {
        Ok(())
    } else {
        // SAFETY: no arguments; the string is valid until the next call on this thread.
        Err(Error { status, message: cstr(unsafe { sys::ttzk_last_error() }) })
    }
}

/// The ABI version of the loaded library.
pub fn abi_version() -> u32 {
    // SAFETY: no arguments.
    unsafe { sys::ttzk_abi_version() }
}

/// Fails if the library was built against another ABI than these bindings.
pub fn check_abi() -> Result<()> {
    let found = abi_version();
    if found == sys::TTZK_ABI_VERSION {
        Ok(())
    } else {
        Err(Error { status: sys::TTZK_ERR_INTERNAL, message: format!("ABI mismatch: the library has {found}, these bindings expect {}", sys::TTZK_ABI_VERSION) })
    }
}

/// The version of the library ("major.minor.patch").
pub fn version() -> String {
    // SAFETY: a static NUL-terminated string.
    cstr(unsafe { sys::ttzk_version() })
}

/// Number of Tenstorrent devices on the PCIe bus (does not open one).
pub fn num_devices() -> Result<u32> {
    let mut n = 0u32;
    // SAFETY: `n` is a valid out pointer.
    check(unsafe { sys::ttzk_num_devices(&mut n) })?;
    Ok(n)
}

/// The power-of-two quantization exponent: the largest `k` with `absmax * 2^k <= 2^(bits - 1) - 1` (at most 127). `bits`: 8, 11 (the 10-bit
/// activations), 16 or 32.
pub fn pot_k(absmax: f32, bits: u32) -> Result<i32> {
    let mut k = 0i32;
    // SAFETY: `k` is a valid out pointer.
    check(unsafe { sys::ttzk_pot_k(absmax, bits, &mut k) })?;
    Ok(k)
}

/// The type of the floats on the device (the arithmetic is int8 either way).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Dtype {
    F32,
    Bf16,
}

impl Dtype {
    fn raw(self) -> sys::ttzk_dtype {
        match self {
            Dtype::F32 => sys::TTZK_FLOAT32,
            Dtype::Bf16 => sys::TTZK_BFLOAT16,
        }
    }
}

pub use crate::air::spec::Activation;

/// A fully connected layer `y = activation(x @ W + b + skip)`, `W` of shape `[in_features, out_features]`.
///
/// Unknown fields are an error when a layer is read (a commitment written before the activations had `"relu": true`, which must not be read as "no
/// activation").
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub in_features: u32,
    pub out_features: u32,
    /// None, ReLU (exact, on the accumulator), a table activation on the requantized int8 output (sigmoid, tanh, swish, gelu, leaky ReLU), or the
    /// softmax of every row of the batch (at most 1024 features).
    pub activation: Activation,
    /// The layer has a bias of `out_features` values, added to the accumulator at the accumulator's scale. A run in which it is not
    /// below 2^23 at that scale is not supported (the device run fails, and no proof exists).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bias: bool,
    /// A skip connection: the output of this layer (after its activation; -1: the input of the network) is added before the layer's own
    /// activation. An earlier layer with as many output features. `relu(F(x) + x)` is a ReLU layer with it, `F(x) + x` a layer without
    /// activation. On the device a layer that is added by a layer other than the next one may have ReLU or no activation only, and at
    /// most two such outputs are kept at a time. Added values that are finer than the accumulator are rounded to it (round half to even).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skip_from: Option<i32>,
}

impl Layer {
    pub fn new(in_features: u32, out_features: u32, activation: Activation) -> Self {
        Self { in_features, out_features, activation, bias: false, skip_from: Option::None }
    }

    /// The same layer with a bias.
    pub fn with_bias(mut self) -> Self {
        self.bias = true;
        self
    }

    /// The same layer with a skip connection from the output of layer `from` (-1: the input of the network).
    pub fn with_skip(mut self, from: i32) -> Self {
        self.skip_from = Some(from);
        self
    }
}

/// An open device.
pub struct Device {
    raw: *mut sys::ttzk_device,
    _not_send: PhantomData<*const ()>,
}

impl Device {
    /// Opens device `id` (0 for the first).
    pub fn open(id: u32) -> Result<Device> {
        let mut raw = ptr::null_mut();
        // SAFETY: `raw` is a valid out pointer.
        check(unsafe { sys::ttzk_device_open(id, &mut raw) })?;
        Ok(Device { raw, _not_send: PhantomData })
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: `raw` came from ttzk_device_open and is closed once; its models borrow it, so they are gone.
        unsafe { sys::ttzk_device_close(self.raw) }
    }
}

/// A chain of quantized layers on a device.
pub struct Model<'d> {
    raw: *mut sys::ttzk_model,
    layers: Vec<Layer>,
    _device: PhantomData<&'d Device>,
}

impl<'d> Model<'d> {
    /// The layers must chain (`in_features` of a layer is `out_features` of the previous one); all sizes are multiples of 32.
    pub fn new(device: &'d Device, layers: &[Layer], dtype: Dtype) -> Result<Model<'d>> {
        Self::with_activation_bits(device, layers, dtype, 7)
    }

    /// A model with a chosen width of the quantized activations: 7 bits of magnitude (what [`Model::new`] gives: values in `[-127, 127]`) or
    /// 10 (`[-1023, 1023]`; the weights stay at `[-127, 127]`). Ten bits give 8 times finer steps, which deep networks need, for more device
    /// memory (the activations, and 4 KB per table of a table activation). Every activation is supported; the results of a sigmoid, a tanh or
    /// a softmax are then in units of 1/1024 (output exponent 10). At most 2048 input features per layer.
    pub fn with_activation_bits(device: &'d Device, layers: &[Layer], dtype: Dtype, activation_bits: u32) -> Result<Model<'d>> {
        let raw_layers: Vec<sys::ttzk_layer> =
            layers
                .iter()
                .map(|l| sys::ttzk_layer { in_features: l.in_features, out_features: l.out_features, activation: l.activation.id(), leaky_slope: l.activation.slope() })
                .collect();
        let options: Vec<sys::ttzk_layer_options> =
            layers.iter().map(|l| sys::ttzk_layer_options { bias: l.bias as u32, skip_from: l.skip_from.unwrap_or(sys::TTZK_NO_SKIP) }).collect();
        let mut raw = ptr::null_mut();
        // SAFETY: the pointers are valid for the call; the library copies the layer descriptions.
        check(unsafe {
            sys::ttzk_model_create_with(device.raw, raw_layers.as_ptr(), options.as_ptr(), raw_layers.len(), dtype.raw(), activation_bits, &mut raw)
        })?;
        Ok(Model { raw, layers: layers.to_vec(), _device: PhantomData })
    }

    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// Copies the weights to the device: `weights[l]` is the `W` of layer `l`, `[in_features, out_features]` row-major.
    pub fn load_parameters(&mut self, weights: &[Vec<f32>]) -> Result<()> {
        self.load_parameters_with(weights, &[])
    }

    /// [`Model::load_parameters`] with the biases: `biases[l]` is the bias of layer `l` (`out_features` values) if the layer has one,
    /// empty otherwise (`biases` may be empty if no layer has one).
    pub fn load_parameters_with(&mut self, weights: &[Vec<f32>], biases: &[Vec<f32>]) -> Result<()> {
        // per layer: its weights, then its bias (the library checks the count against the layers)
        let flat: Vec<f32> =
            weights.iter().enumerate().flat_map(|(l, w)| w.iter().chain(biases.get(l).into_iter().flatten())).copied().collect();
        // SAFETY: `flat` is valid for `flat.len()` floats; the library copies it.
        check(unsafe { sys::ttzk_model_load_parameters(self.raw, flat.as_ptr(), flat.len()) })
    }

    /// Runs the forward pass on `x` (`[batch, in_features]` row-major, `batch` a multiple of 32) and returns the execution trace.
    pub fn forward(&self, x: &[f32], batch: u32) -> Result<Trace> {
        let mut t = ptr::null_mut();
        // SAFETY: `x` is valid for `x.len()` floats; `t` is a valid out pointer.
        check(unsafe { sys::ttzk_model_forward(self.raw, x.as_ptr(), x.len(), batch, &mut t) })?;
        let trace = read_trace(t);
        // SAFETY: the trace was created above and is released once, after it was copied.
        unsafe { sys::ttzk_trace_destroy(t) };
        trace
    }
}

impl Drop for Model<'_> {
    fn drop(&mut self) {
        // SAFETY: `raw` came from ttzk_model_create and is destroyed once.
        unsafe { sys::ttzk_model_destroy(self.raw) }
    }
}

/// The values of one layer of a [`Trace`].
#[derive(Clone, Debug, PartialEq)]
pub struct LayerTrace {
    pub out_features: u32,
    /// `2^kw`, the quantization scaler of the weights.
    pub scaler_w: f32,
    /// `2^k` of the requantization; its output is the quantized input of the next layer.
    pub scaler_out: f32,
    /// `[batch, out_features]` row-major: the raw sign-magnitude bits of the int32 accumulator (bit 31 = sign).
    pub acc: Vec<u32>,
}

impl LayerTrace {
    /// The accumulator as signed integers.
    pub fn acc_values(&self) -> Vec<i32> {
        self.acc.iter().map(|&a| if a >> 31 != 0 { -((a & 0x7FFF_FFFF) as i32) } else { a as i32 }).collect()
    }
}

/// The execution trace of one forward pass, copied out of the library.
#[derive(Clone, Debug, PartialEq)]
pub struct Trace {
    pub batch: u32,
    pub in_features: u32,
    /// `2^kx`, the quantization scaler of the input.
    pub scaler_x: f32,
    pub layers: Vec<LayerTrace>,
    /// `[batch, out_features of the last layer]`: sign-magnitude int8 bytes (bit 7 = sign). Empty with 10-bit activations: see `output16`.
    pub output: Vec<u8>,
    /// The bits of magnitude of the activations (the input of layer 0 and the output of every layer): 7, or 10.
    pub activation_bits: u32,
    /// With 10-bit activations, the output as sign-magnitude 16-bit values (bit 15 = sign, bits 0..9 = magnitude). Empty otherwise.
    pub output16: Vec<u16>,
    /// An output value `v` stands for the real `v * 2^-output_exponent`: `kx + sum(kw + ko)` over the layers, restarted at 7 after a sigmoid or a
    /// tanh layer (whose results are in units of 1/128; 10 with 10-bit activations).
    pub output_exponent: i32,
}

impl Trace {
    /// The output as signed integers.
    pub fn output_values(&self) -> Vec<i32> {
        if self.activation_bits == 10 {
            return self.output16.iter().map(|&h| if h & 0x8000 != 0 { -((h & 0x3FF) as i32) } else { (h & 0x3FF) as i32 }).collect();
        }
        self.output.iter().map(|&b| if b & 0x80 != 0 { -((b & 0x7F) as i32) } else { b as i32 }).collect()
    }

    /// The output as floats, approximately what the unquantized network computes: the int8 output times `2^-output_exponent` (a power of two, so
    /// the scaling is exact). The quantization error stays in it.
    pub fn dequantized_output(&self) -> Vec<f32> {
        let scale = 2f64.powi(self.output_exponent.clamp(-2000, 2000));
        self.output_values().iter().map(|&v| (v as f64 / scale) as f32).collect()
    }
}

fn read_trace(t: *const sys::ttzk_trace) -> Result<Trace> {
    let mut info = sys::ttzk_trace_info { batch: 0, in_features: 0, layers: 0, scaler_x: 0.0, output_exponent: 0 };
    // SAFETY: `t` is a live trace, `info` a valid out pointer.
    check(unsafe { sys::ttzk_trace_get_info(t, &mut info) })?;
    let mut layers = Vec::new();
    for l in 0..info.layers {
        let mut v = sys::ttzk_trace_layer { out_features: 0, scaler_w: 0.0, scaler_out: 0.0, acc: ptr::null(), acc_len: 0 };
        // SAFETY: as above.
        check(unsafe { sys::ttzk_trace_get_layer(t, l, &mut v) })?;
        // SAFETY: `acc` points to `acc_len` values that live as long as the trace; they are copied.
        let acc = unsafe { std::slice::from_raw_parts(v.acc, v.acc_len) }.to_vec();
        layers.push(LayerTrace { out_features: v.out_features, scaler_w: v.scaler_w, scaler_out: v.scaler_out, acc });
    }
    let mut data = ptr::null();
    let mut len = 0usize;
    // SAFETY: as above.
    check(unsafe { sys::ttzk_trace_get_output(t, &mut data, &mut len) })?;
    // SAFETY: `data` points to `len` bytes that live as long as the trace; they are copied (none with 10-bit activations: not read).
    let output = if len == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(data, len) }.to_vec() };
    let mut activation_bits = 0u32;
    // SAFETY: as above.
    check(unsafe { sys::ttzk_trace_get_activation_bits(t, &mut activation_bits) })?;
    let mut data16 = ptr::null();
    let mut len16 = 0usize;
    // SAFETY: as above.
    check(unsafe { sys::ttzk_trace_get_output16(t, &mut data16, &mut len16) })?;
    // SAFETY: `data16` points to `len16` values that live as long as the trace (none: a dangling but aligned pointer is not read); copied.
    let output16 = if len16 == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(data16, len16) }.to_vec() };
    Ok(Trace {
        batch: info.batch,
        in_features: info.in_features,
        scaler_x: info.scaler_x,
        layers,
        output,
        activation_bits,
        output16,
        output_exponent: info.output_exponent,
    })
}
