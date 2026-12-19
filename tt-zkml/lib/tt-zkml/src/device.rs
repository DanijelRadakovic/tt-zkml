//! Safe wrappers over the C ABI of tt-zkml (the `abi` project of the repository).
//!
//! The device context of tt-metal is thread-affine: open the [`Device`], create and run the [`Model`]s and drop them all on ONE thread, before the
//! process exits. The types here are therefore `!Send` and `!Sync`, and a [`Model`] borrows its device so it cannot outlive it.

pub use crate::air::spec::Geo;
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
    /// How the layer reads its input: fully connected (the default), a convolution, or fully connected on a feature map
    /// ([`Geo`]). `in_features` is then what follows from it (`c * kh * kw`, `kh * kw` for a depthwise convolution, `h * w * c`).
    /// The device runs every layer as a fully connected one; for the others the host builds what the layer reads (see [`Model`]).
    #[serde(default, skip_serializing_if = "geo_is_dense")]
    pub geo: Geo,
    /// The layer whose output this layer READS, if it is not the layer in front of it: an earlier layer. It makes a branch: the
    /// projection of a residual block reads what the block's first convolution reads, and the block's last layer adds it
    /// (`skip_from`): `relu(conv(conv(x)) + proj(x))`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_from: Option<i32>,
}

/// The weight tensors of a model with those of its average poolings filled in: an average pooling ([`Layer::is_avg_pool2d`])
/// may have an empty tensor in `weights`, which stands for its weights of 1/4; given, they must be exactly that (a layer
/// of this shape with other weights is refused: it would be called a pooling and compute something else).
/// Borrowed where nothing was missing. A list of another length than the layers is returned as it is (its user reports it).
pub fn complete_weights<'a>(layers: &[Layer], weights: &'a [Vec<f32>]) -> std::result::Result<std::borrow::Cow<'a, [Vec<f32>]>, String> {
    use std::borrow::Cow;
    if weights.len() != layers.len() {
        return Ok(Cow::Borrowed(weights));
    }
    let mut out = Cow::Borrowed(weights);
    for (l, layer) in layers.iter().enumerate().filter(|(_, y)| y.is_avg_pool2d()) {
        if weights[l].is_empty() {
            out.to_mut()[l] = Layer::avg_pool_weights(layer.out_features);
        } else if weights[l].len() == layer.weights() && weights[l].iter().any(|&v| v != 0.25) {
            return Err(format!("layer {l}: an average pooling has the weights 1/4 (leave them out); a 2 x 2 depthwise convolution with other weights needs an activation or a bias to be told apart from it"));
        }
    }
    Ok(out)
}

fn geo_is_dense(g: &Geo) -> bool {
    *g == Geo::Dense
}

impl Layer {
    pub fn new(in_features: u32, out_features: u32, activation: Activation) -> Self {
        Self { in_features, out_features, activation, bias: false, skip_from: Option::None, geo: Geo::Dense, input_from: Option::None }
    }

    /// A 2-D convolution (PyTorch `Conv2d`) of a feature map `h x w` with `c` channels: `out_channels` filters of `kernel x kernel`, stride 1, no padding
    /// (the output is `(h - kernel + 1) x (w - kernel + 1)` with `out_channels` channels). The weights are `[c * kernel * kernel,
    /// out_channels]`, row `(ci * kernel + ky) * kernel + kx`: a PyTorch `Conv2d` weight `[out][c][ky][kx]`, transposed.
    pub fn conv2d(h: u32, w: u32, c: u32, kernel: u32, out_channels: u32, activation: Activation) -> Self {
        Self { geo: Geo::Conv { h, w, c, kh: kernel, kw: kernel, stride: 1, depthwise: false, pad: 0 }, ..Self::new(c * kernel * kernel, out_channels, activation) }
    }

    /// A 2-D average pooling (PyTorch `AvgPool2d(2)`): a 2 x 2 pooling with stride 2 of a feature map `h x w` with `c` channels, as a
    /// depthwise convolution (the only window it has): the weights are
    /// `[4, c]`. With every weight 0.25 it is the average pooling ([`Layer::avg_pool_weights`]).
    pub fn avg_pool2d(h: u32, w: u32, c: u32) -> Self {
        Self { geo: Geo::Conv { h, w, c, kh: 2, kw: 2, stride: 2, depthwise: true, pad: 0 }, ..Self::new(4, c, Activation::None) }
    }

    /// A 2-D max pooling (PyTorch `MaxPool2d(2)`): 2 x 2 with stride 2, the only window it has, of a feature map `h x w` with `c` channels. It has no weights (an empty tensor in the
    /// model), and its output has the scale of its input.
    pub fn max_pool2d(h: u32, w: u32, c: u32) -> Self {
        Self { geo: Geo::MaxPool { h, w, c }, ..Self::new(4, c, Activation::None) }
    }

    /// The number of weights of the layer: `in_features * out_features`, none for a max pooling.
    pub fn weights(&self) -> usize {
        if matches!(self.geo, Geo::MaxPool { .. }) { 0 } else { self.in_features as usize * self.out_features as usize }
    }

    /// The weights of [`Layer::avg_pool2d`]: 1/4 each. A model need not give them ([`complete_weights`]).
    pub fn avg_pool_weights(c: u32) -> Vec<f32> {
        vec![0.25; 4 * c as usize]
    }

    /// Whether the layer is the 2-D average pooling of [`Layer::avg_pool2d`]: the depthwise convolution 2 x 2 with stride 2,
    /// without padding, activation, bias or skip connection. Its weights are not parameters of a model: they are 1/4.
    pub fn is_avg_pool2d(&self) -> bool {
        matches!(self.geo, Geo::Conv { kh: 2, kw: 2, stride: 2, depthwise: true, pad: 0, .. }) && self.activation == Activation::None && !self.bias && self.skip_from.is_none()
    }

    /// A fully connected layer on a feature map `h x w` with `c` channels (a flatten in front of it): the weights are
    /// `[h * w * c, out_features]`, row `ci * h * w + y * w + x` (a PyTorch `Linear` after `flatten` of `[c][h][w]`, transposed).
    pub fn flat(h: u32, w: u32, c: u32, out_features: u32, activation: Activation) -> Self {
        Self { geo: Geo::Flat { h, w, c }, ..Self::new(h * w * c, out_features, activation) }
    }

    /// The values of the float input one image (one row of the batch) has: `in_features`, or the feature map `h * w * c` of a
    /// convolution or of a layer on a feature map.
    pub fn input_per_image(&self) -> usize {
        match self.geo {
            Geo::Dense => self.in_features as usize,
            Geo::Conv { h, w, c, .. } | Geo::Flat { h, w, c } | Geo::MaxPool { h, w, c } => h as usize * w as usize * c as usize,
        }
    }

    /// The same convolution with `pad` rows and columns of zeros around its feature map (`Layer::conv2d(..).with_padding(1)` for a
    /// 3 x 3 window keeps the size of the map; 2 for 5 x 5). Smaller than the window. No effect on a layer that is not a convolution.
    pub fn with_padding(mut self, pad: u32) -> Self {
        if let Geo::Conv { pad: p, .. } = &mut self.geo {
            *p = pad;
        }
        self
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

    /// The same layer reading the output of the earlier layer `from` instead of the layer in front of it.
    pub fn with_input(mut self, from: i32) -> Self {
        self.input_from = Some(from);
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

/// The layers of a model for the one program of the device that runs convolutions (`ttzk_conv_model`).
fn conv_layers(layers: &[Layer]) -> Vec<sys::ttzk_conv_layer> {
    layers
        .iter()
        .map(|l| {
            let base = sys::ttzk_conv_layer {
                in_features: l.in_features,
                out_features: l.out_features,
                activation: l.activation.abi_id(),
                leaky_slope: l.activation.slope(),
                bias: l.bias as u32,
                stride: 1,
                skip_from: l.skip_from.unwrap_or(sys::TTZK_NO_SKIP),
                input_from: l.input_from.unwrap_or(sys::TTZK_NO_SKIP),
                ..Default::default()
            };
            match l.geo {
                Geo::Dense => sys::ttzk_conv_layer { kind: sys::TTZK_LAYER_DENSE, ..base },
                Geo::Conv { h, w, c, kh, kw, stride, pad, depthwise } => sys::ttzk_conv_layer { kind: sys::TTZK_LAYER_CONV, h, w, c, kh, kw, stride, pad, depthwise: depthwise as u32, ..base },
                Geo::Flat { h, w, c } => sys::ttzk_conv_layer { kind: sys::TTZK_LAYER_FLAT, h, w, c, ..base },
                Geo::MaxPool { h, w, c } => sys::ttzk_conv_layer { kind: sys::TTZK_LAYER_MAX_POOL, h, w, c, ..base },
            }
        })
        .collect()
}

/// A chain of quantized layers on a device.
///
/// A model with convolutions or max pooling runs too. An f32 model of convolutions, max poolings and fully connected layers is
/// ONE program of the device, in which the cores build the windows of the convolutions and pool themselves; the output of every
/// layer is in DRAM and a layer is run in pieces that fit a core, so the sizes of the tensors and the number of images do not
/// matter, and a layer can read ([`Layer::with_input`]) or add ([`Layer::with_skip`]) the output of any earlier layer. A fully
/// connected model whose tensors do not fit the cores of the ordinary program goes to that program too. Any other model with
/// convolutions (bf16) runs layer by layer: the device runs every layer as a fully connected one, in a call of its own, and the
/// host builds the windows and does the pooling between them. Either way the trace is that of the whole model, with the
/// integers of [`crate::witness::NetworkWitness::simulate_model`], and a proof is made from it as from any other. Such a model
/// has ReLU or no activation and 7-bit activations.
pub struct Model<'d> {
    /// (null for a model with convolutions: `conv`)
    raw: *mut sys::ttzk_model,
    /// A model with convolutions as ONE program of the device (the cores build the windows and pool themselves), if the program
    /// takes the model (a model, or a number of images, that it does not take is an error: until 2026-12-19 such a model ran
    /// layer by layer, with the host between the layers).
    conv: std::cell::Cell<*mut sys::ttzk_conv_model>,
    /// A fully connected model that the one program can run if its tensors do not fit the cores of the ordinary program
    /// (7-bit activations, no skip connection from the input, a softmax only on the last layer): its parameters are kept for that.
    spill_ok: bool,
    kept: Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>,
    /// How often the parameters were quantized and copied to the device ([`Model::parameter_uploads`]).
    uploads: u32,
    device: &'d Device,
    dtype: Dtype,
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
        if layers.iter().any(|l| l.geo != Geo::Dense || l.input_from.is_some()) {
            // one program of the device: the cores build the windows of the convolutions, pool, and apply the activations
            if activation_bits != 7 {
                return Err(Error { status: sys::TTZK_ERR_INVALID_ARGUMENT, message: "a model with convolutions has 7-bit activations on the device".into() });
            }
            let model = Model { raw: ptr::null_mut(), conv: std::cell::Cell::new(ptr::null_mut()), spill_ok: false, kept: None, uploads: 0, device, dtype, layers: layers.to_vec(), _device: PhantomData };
            let raw_layers = conv_layers(layers);
            let mut conv = ptr::null_mut();
            // SAFETY: the pointers are valid for the call; the library copies the layer descriptions.
            check(unsafe { sys::ttzk_conv_model_create(device.raw, raw_layers.as_ptr(), raw_layers.len(), dtype.raw(), &mut conv) })?;
            model.conv.set(conv);
            return Ok(model);
        }
        let raw_layers: Vec<sys::ttzk_layer> =
            layers
                .iter()
                .map(|l| sys::ttzk_layer { in_features: l.in_features, out_features: l.out_features, activation: l.activation.abi_id(), leaky_slope: l.activation.slope() })
                .collect();
        let options: Vec<sys::ttzk_layer_options> =
            layers.iter().map(|l| sys::ttzk_layer_options { bias: l.bias as u32, skip_from: l.skip_from.unwrap_or(sys::TTZK_NO_SKIP) }).collect();
        let mut raw = ptr::null_mut();
        // SAFETY: the pointers are valid for the call; the library copies the layer descriptions.
        check(unsafe {
            sys::ttzk_model_create_with(device.raw, raw_layers.as_ptr(), options.as_ptr(), raw_layers.len(), dtype.raw(), activation_bits, &mut raw)
        })?;
        let last = layers.len() - 1;
        let spill_ok = activation_bits == 7 && layers.iter().enumerate().all(|(l, y)| y.skip_from != Some(-1) && (y.activation != Activation::Softmax || l == last));
        Ok(Model { raw, conv: std::cell::Cell::new(ptr::null_mut()), spill_ok, kept: None, uploads: 0, device, dtype, layers: layers.to_vec(), _device: PhantomData })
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
        // (the weights of an average pooling need not be given)
        let weights = complete_weights(&self.layers, weights).map_err(|message| Error { status: sys::TTZK_ERR_INVALID_ARGUMENT, message })?;
        let weights: &[Vec<f32>] = &weights;
        if !self.conv.get().is_null() {
            // The same parameters as those on the device, bit for bit: the quantized weights in the memory of the device are the
            // ones of this model, and they are used as they are (nothing is quantized or copied again).
            if self.kept.as_ref().is_some_and(|(w, b)| same_bits(w, weights) && same_bits(b, biases)) {
                return Ok(());
            }
            let flat: Vec<f32> = weights.iter().enumerate().flat_map(|(l, w)| w.iter().chain(biases.get(l).into_iter().flatten())).copied().collect();
            // SAFETY: `flat` is valid for `flat.len()` floats; the library copies it.
            check(unsafe { sys::ttzk_conv_model_load_parameters(self.conv.get(), flat.as_ptr(), flat.len()) })?;
            self.kept = Some((weights.to_vec(), biases.to_vec()));
            self.uploads += 1;
            return Ok(());
        }
        if self.spill_ok {
            self.kept = Some((weights.to_vec(), biases.to_vec()));
        }
        // per layer: its weights, then its bias (the library checks the count against the layers)
        let flat: Vec<f32> =
            weights.iter().enumerate().flat_map(|(l, w)| w.iter().chain(biases.get(l).into_iter().flatten())).copied().collect();
        // SAFETY: `flat` is valid for `flat.len()` floats; the library copies it.
        check(unsafe { sys::ttzk_model_load_parameters(self.raw, flat.as_ptr(), flat.len()) })
    }

    /// Runs the forward pass on `x` (`[batch, in_features]` row-major, `batch` a multiple of 32) and returns the execution trace.
    /// A model with convolutions: `x` is `[batch, h, w, c]` row-major, `batch` any number of images.
    pub fn forward(&self, x: &[f32], batch: u32) -> Result<Trace> {
        if !self.conv.get().is_null() {
            let mut t = ptr::null_mut();
            // (ZKML_CONV_PROFILE=1: the time of the steps of this call, a line on stderr, as the C++ side prints its own)
            let profile = std::env::var_os("ZKML_CONV_PROFILE").is_some();
            let t0 = std::time::Instant::now();
            // The accumulators of the trace: memory of this side, which the library fills straight out of the tiles of the device
            // (no trace of the library that is copied afterwards). The memory is not zeroed first (zeroing 40 MiB costs more than
            // the copy this saves): the library writes every word of every layer, and the vectors get their length after it has.
            let mut words = vec![0usize; self.layers.len()];
            // SAFETY: `words` has an entry per layer of the model.
            check(unsafe { sys::ttzk_conv_model_trace_sizes(self.conv.get(), batch, words.as_mut_ptr(), words.len()) })?;
            let mut acc: Vec<Vec<u32>> = words.iter().map(|&n| Vec::with_capacity(n)).collect();
            let to: Vec<*mut u32> = acc.iter_mut().map(|a| a.as_mut_ptr()).collect();
            // SAFETY: `x` is valid for `x.len()` floats; `to[l]` for `words[l]` words (the capacity of `acc[l]`), which the
            // library writes during the call only; `t` is a valid out pointer.
            check(unsafe { sys::ttzk_conv_model_forward_into(self.conv.get(), x.as_ptr(), x.len(), batch, to.as_ptr(), words.as_ptr(), words.len(), &mut t) })?;
            for (a, &n) in acc.iter_mut().zip(&words) {
                // SAFETY: the call succeeded: the library has written all `n` words of the layer (`ttzk_conv_model_forward_into`),
                // and `n` is the capacity.
                unsafe { a.set_len(n) };
            }
            let t1 = std::time::Instant::now();
            let trace = read_trace(t, Some(acc));
            let t2 = std::time::Instant::now();
            // SAFETY: the trace was created above and is released once, after it was copied.
            unsafe { sys::ttzk_trace_destroy(t) };
            if profile {
                let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3;
                eprintln!("zkml_conv_profile_rust library_call={:.6} copy_trace={:.6} release_trace={:.6}", ms(t0, t1), ms(t1, t2), ms(t2, std::time::Instant::now()));
            }
            return trace;
        }
        let mut t = ptr::null_mut();
        // SAFETY: `x` is valid for `x.len()` floats; `t` is a valid out pointer.
        if let Err(e) = check(unsafe { sys::ttzk_model_forward(self.raw, x.as_ptr(), x.len(), batch, &mut t) }) {
            // The tensors do not fit the L1 of the cores of the ordinary program: the model runs as the one program of a
            // network of convolutions, which keeps the output of every layer in DRAM and takes a layer in pieces (a fully
            // connected layer is a convolution of a 1 x 1 map). From here on every forward pass of this model goes there.
            let Some((weights, biases)) = self.kept.as_ref().filter(|_| self.spill_ok && e.message.contains("of L1")) else { return Err(e) };
            let raw_layers = conv_layers(&self.layers);
            let mut conv = ptr::null_mut();
            // SAFETY: the pointers are valid for the call; the library copies the layer descriptions.
            if unsafe { sys::ttzk_conv_model_create(self.device.raw, raw_layers.as_ptr(), raw_layers.len(), self.dtype.raw(), &mut conv) } != sys::TTZK_OK {
                return Err(e);
            }
            let flat: Vec<f32> = weights.iter().enumerate().flat_map(|(l, w)| w.iter().chain(biases.get(l).into_iter().flatten())).copied().collect();
            // SAFETY: `flat` is valid for `flat.len()` floats; the library copies it.
            let loaded = check(unsafe { sys::ttzk_conv_model_load_parameters(conv, flat.as_ptr(), flat.len()) });
            self.conv.set(conv);
            loaded?;
            return self.forward(x, batch);
        }
        let trace = read_trace(t, None);
        // SAFETY: the trace was created above and is released once, after it was copied.
        unsafe { sys::ttzk_trace_destroy(t) };
        trace
    }
}

/// The same floats, bit for bit (0.0 and -0.0 are not the same; a NaN is the same as itself).
fn same_bits(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()))
}

impl Model<'_> {
    /// Where the time of the last forward pass went; `None` if the model does not run as one program (see
    /// [`Model::parameter_uploads`]).
    pub fn last_timing(&self) -> Option<ForwardTiming> {
        if self.conv.get().is_null() {
            return None;
        }
        let mut t = sys::ttzk_conv_timing::default();
        // SAFETY: the model is live, `t` a valid out pointer.
        check(unsafe { sys::ttzk_conv_model_last_timing(self.conv.get(), &mut t) }).ok()?;
        Some(ForwardTiming { input_ms: t.input_ms, program_ms: t.program_ms, read_ms: t.read_ms, copy_ms: t.copy_ms, host_ms: t.host_ms, cores: t.cores })
    }

    /// How often the parameters of a model that runs as one program (a model with convolutions, see [`Model`]) were quantized
    /// and copied to the memory of the device. [`Model::load_parameters_with`] does that for the first parameters and for
    /// parameters that differ from the ones on the device in any bit; for the same ones it does nothing, and the forward passes
    /// keep reading the quantized weights that are there. `None`: the model does not run that way (its float parameters are
    /// copied by every call).
    pub fn parameter_uploads(&self) -> Option<u32> {
        (!self.conv.get().is_null()).then_some(self.uploads)
    }
}

impl Drop for Model<'_> {
    fn drop(&mut self) {
        if !self.conv.get().is_null() {
            // SAFETY: `conv` came from ttzk_conv_model_create and is destroyed once.
            unsafe { sys::ttzk_conv_model_destroy(self.conv.get()) }
        }
        if self.raw.is_null() {
            return; // (a model with convolutions: its parts are dropped as models of their own)
        }
        // SAFETY: `raw` came from ttzk_model_create and is destroyed once.
        unsafe { sys::ttzk_model_destroy(self.raw) }
    }
}

/// Where the time of a forward pass of a model that runs as one program went ([`Model::last_timing`]), in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ForwardTiming {
    /// The input: quantized, laid out as the device reads it, sent to the device.
    pub input_ms: f64,
    /// The program on the device: started, and waited for.
    pub program_ms: f64,
    /// The accumulators of every layer read from the device into the memory of the host.
    pub read_ms: f64,
    /// Their copy out of the tiles of the device into the trace.
    pub copy_ms: f64,
    /// What the host computes itself: the poolings, the output of the network.
    pub host_ms: f64,
    /// The cores of the card the program ran on.
    pub cores: u32,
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

/// Independent batches on several cards at once: one worker process per card, started by the library (`zkml_card_worker`, or
/// `$ZKML_CARD_WORKER`). Every card runs whole forward passes of its own, as [`Model::forward`] does on one, and gives the same trace;
/// a proof is made from each as from any other.
///
/// The process must NOT have a [`Device`] open: a card belongs to one process, and the workers open them. A pool is used by one
/// thread; it is stopped when it is dropped.
///
/// ```no_run
/// # use tt_zkml::{CardPool, Layer, Activation, Dtype};
/// # let (layers, weights, inputs): (Vec<Layer>, Vec<Vec<f32>>, Vec<Vec<f32>>) = todo!();
/// let mut pool = CardPool::new(&layers, Dtype::F32, 7, &[])?;   // every card of the machine
/// pool.load_parameters(&weights)?;
/// let traces = pool.forward(&inputs, 32)?;                       // one batch per input, `pool.cards()` at a time
/// # Ok::<(), tt_zkml::device::Error>(())
/// ```
pub struct CardPool {
    raw: *mut sys::ttzk_pool,
    layers: Vec<Layer>,
    cards: usize,
}

impl CardPool {
    /// A pool on the cards `device_ids` (every card on the PCIe bus if empty), with the model on each. `activation_bits` is 7 or 10.
    /// Returns when every worker has its card open (some seconds).
    pub fn new(layers: &[Layer], dtype: Dtype, activation_bits: u32, device_ids: &[u32]) -> Result<CardPool> {
        let raw_layers: Vec<sys::ttzk_layer> =
            layers
                .iter()
                .map(|l| sys::ttzk_layer { in_features: l.in_features, out_features: l.out_features, activation: l.activation.abi_id(), leaky_slope: l.activation.slope() })
                .collect();
        let options: Vec<sys::ttzk_layer_options> =
            layers.iter().map(|l| sys::ttzk_layer_options { bias: l.bias as u32, skip_from: l.skip_from.unwrap_or(sys::TTZK_NO_SKIP) }).collect();
        let mut raw = ptr::null_mut();
        // SAFETY: the pointers are valid for the call; the library copies what they point to.
        check(unsafe {
            sys::ttzk_pool_create(
                raw_layers.as_ptr(),
                options.as_ptr(),
                raw_layers.len(),
                dtype.raw(),
                activation_bits,
                if device_ids.is_empty() { ptr::null() } else { device_ids.as_ptr() },
                device_ids.len(),
                &mut raw,
            )
        })?;
        let mut pool = CardPool { raw, layers: layers.to_vec(), cards: 0 };
        let mut n = 0u32;
        // SAFETY: `raw` is the live pool, `n` a valid out pointer.
        check(unsafe { sys::ttzk_pool_cards(pool.raw, &mut n) })?;
        pool.cards = n as usize;
        Ok(pool)
    }

    /// The number of cards.
    pub fn cards(&self) -> usize {
        self.cards
    }
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// The weights of every layer (`[in_features, out_features]` row-major), to every card.
    pub fn load_parameters(&mut self, weights: &[Vec<f32>]) -> Result<()> {
        self.load_parameters_with(weights, &[])
    }
    /// The weights, and the bias of every layer that has one (`biases[l]`; empty for a layer without, or leave `biases` empty).
    pub fn load_parameters_with(&mut self, weights: &[Vec<f32>], biases: &[Vec<f32>]) -> Result<()> {
        let flat: Vec<f32> =
            weights.iter().enumerate().flat_map(|(l, w)| w.iter().chain(biases.get(l).into_iter().flatten())).copied().collect();
        // SAFETY: `flat` is valid for `flat.len()` floats; the library copies it.
        check(unsafe { sys::ttzk_pool_load_parameters(self.raw, flat.as_ptr(), flat.len()) })
    }

    /// Gives card `card` a batch (`[batch, in_features]` row-major, `batch` a multiple of 32) and returns at once. A card takes one
    /// batch at a time: [`CardPool::wait`] for it before the next.
    pub fn submit(&mut self, card: usize, x: &[f32], batch: u32) -> Result<()> {
        // SAFETY: `x` is valid for `x.len()` floats; the library copies it before it returns.
        check(unsafe { sys::ttzk_pool_submit(self.raw, card as u32, x.as_ptr(), x.len(), batch) })
    }

    /// Waits for the batch of card `card` and returns its trace (copied out of the memory shared with the worker). An error of the
    /// run itself (one the device refuses) is returned here.
    pub fn wait(&mut self, card: usize) -> Result<Trace> {
        let mut t = sys::ttzk_pool_trace {
            batch: 0,
            in_features: 0,
            layers: 0,
            activation_bits: 0,
            scaler_x: 0.0,
            output_exponent: 0,
            widths: ptr::null(),
            scaler_w: ptr::null(),
            scaler_out: ptr::null(),
            output: ptr::null(),
            output_len: 0,
            output16: ptr::null(),
            output16_len: 0,
            acc: ptr::null(),
            worker_us: 0.0,
        };
        // SAFETY: `raw` is the live pool, `t` a valid out pointer.
        check(unsafe { sys::ttzk_pool_wait(self.raw, card as u32, &mut t) })?;
        let n = t.layers as usize;
        // SAFETY: the library filled `t`: `widths`, `scaler_w`, `scaler_out` and `acc` have `layers` entries, `acc[l]` has
        // `batch * widths[l]` values, the outputs their lengths; all live until the next submit to this card, and are copied here.
        unsafe {
            let widths = std::slice::from_raw_parts(t.widths, n);
            let (sw, so, acc) = (std::slice::from_raw_parts(t.scaler_w, n), std::slice::from_raw_parts(t.scaler_out, n), std::slice::from_raw_parts(t.acc, n));
            let layers = (0..n)
                .map(|l| LayerTrace {
                    out_features: widths[l],
                    scaler_w: sw[l],
                    scaler_out: so[l],
                    acc: std::slice::from_raw_parts(acc[l], t.batch as usize * widths[l] as usize).to_vec(),
                })
                .collect();
            Ok(Trace {
                batch: t.batch,
                in_features: t.in_features,
                scaler_x: t.scaler_x,
                layers,
                output: if t.output_len == 0 { Vec::new() } else { std::slice::from_raw_parts(t.output, t.output_len).to_vec() },
                activation_bits: t.activation_bits,
                output16: if t.output16_len == 0 { Vec::new() } else { std::slice::from_raw_parts(t.output16, t.output16_len).to_vec() },
                output_exponent: t.output_exponent,
            })
        }
    }

    /// One forward pass per input (the same `batch` for all): input `i` on card `i % cards()`, `cards()` at a time. The traces are in
    /// the order of the inputs.
    pub fn forward(&mut self, inputs: &[Vec<f32>], batch: u32) -> Result<Vec<Trace>> {
        let mut traces = Vec::with_capacity(inputs.len());
        for round in inputs.chunks(self.cards.max(1)) {
            let mut submitted = 0;
            let mut first_error = None;
            for (card, x) in round.iter().enumerate() {
                match self.submit(card, x, batch) {
                    Ok(()) => submitted += 1,
                    Err(e) => {
                        first_error = Some(e);
                        break;
                    }
                }
            }
            // every submitted card is waited for, also after an error: a card left busy would refuse the next batch
            for card in 0..submitted {
                match self.wait(card) {
                    Ok(t) => traces.push(t),
                    Err(e) => first_error = first_error.or(Some(e)),
                }
            }
            if let Some(e) = first_error {
                return Err(e);
            }
        }
        Ok(traces)
    }
}

impl Drop for CardPool {
    fn drop(&mut self) {
        // SAFETY: `raw` came from `ttzk_pool_create` and is destroyed once.
        unsafe { sys::ttzk_pool_destroy(self.raw) }
    }
}

/// The trace of the library as a [`Trace`]. `given`: the accumulators of the layers, which the library wrote into memory of this
/// side (`ttzk_conv_model_forward_into`); without, they are copied out of the trace.
fn read_trace(t: *const sys::ttzk_trace, given: Option<Vec<Vec<u32>>>) -> Result<Trace> {
    let mut info = sys::ttzk_trace_info { batch: 0, in_features: 0, layers: 0, scaler_x: 0.0, output_exponent: 0 };
    // SAFETY: `t` is a live trace, `info` a valid out pointer.
    check(unsafe { sys::ttzk_trace_get_info(t, &mut info) })?;
    let mut views = Vec::new();
    for l in 0..info.layers {
        let mut v = sys::ttzk_trace_layer { out_features: 0, scaler_w: 0.0, scaler_out: 0.0, acc: ptr::null(), acc_len: 0 };
        // SAFETY: as above.
        check(unsafe { sys::ttzk_trace_get_layer(t, l, &mut v) })?;
        views.push((v.out_features, v.scaler_w, v.scaler_out, v.acc as usize, v.acc_len));
    }
    // The accumulators are copied: the layers on the threads of the pool (the trace of a large network is tens of megabytes
    // of memory that is touched here for the first time).
    let copy = |(out_features, scaler_w, scaler_out, acc, len): (u32, f32, f32, usize, usize)| {
        // SAFETY: `acc` points to `len` values that live as long as the trace (it is released by the caller, after this).
        let acc = unsafe { std::slice::from_raw_parts(acc as *const u32, len) }.to_vec();
        LayerTrace { out_features, scaler_w, scaler_out, acc }
    };
    // (the trace of a small network: on this thread, which is faster than waking the pool)
    let layers: Vec<LayerTrace> = if let Some(given) = given {
        views.into_iter().zip(given).map(|((out_features, scaler_w, scaler_out, _, _), acc)| LayerTrace { out_features, scaler_w, scaler_out, acc }).collect()
    } else if views.iter().map(|v| v.4).sum::<usize>() < 1 << 20 {
        views.into_iter().map(copy).collect()
    } else {
        use rayon::prelude::*;
        views.into_par_iter().map(copy).collect()
    };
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
