//! Raw bindings to the C ABI of tt-zkml (`tt-abi/include/tt_zkml/tt_zkml.h`).
//!
//! Hand-written for now (the surface is small); generate them with `bindgen` once the header grows. Keep `TTZK_ABI_VERSION` in step with the
//! header: `tt-zkml` checks it at start-up.
#![allow(non_camel_case_types)]

use std::os::raw::{c_char, c_void};

/// The ABI version these declarations were written against.
pub const TTZK_ABI_VERSION: u32 = 2;

pub type ttzk_status = i32;
pub const TTZK_OK: ttzk_status = 0;
pub const TTZK_ERR_INVALID_ARGUMENT: ttzk_status = 1;
pub const TTZK_ERR_DEVICE: ttzk_status = 2;
pub const TTZK_ERR_INTERNAL: ttzk_status = 3;
pub const TTZK_ERR_UNSUPPORTED: ttzk_status = 4;

pub type ttzk_dtype = i32;
pub const TTZK_FLOAT32: ttzk_dtype = 0;
pub const TTZK_BFLOAT16: ttzk_dtype = 1;

/// Opaque handles.
#[repr(C)]
pub struct ttzk_device {
    _private: [u8; 0],
}
#[repr(C)]
pub struct ttzk_model {
    _private: [u8; 0],
}
#[repr(C)]
pub struct ttzk_trace {
    _private: [u8; 0],
}
#[repr(C)]
pub struct ttzk_conv_model {
    _private: [u8; 0],
}

pub const TTZK_LAYER_DENSE: u32 = 0;
pub const TTZK_LAYER_CONV: u32 = 1;
pub const TTZK_LAYER_FLAT: u32 = 2;
pub const TTZK_LAYER_MAX_POOL: u32 = 3;

/// One layer of a `ttzk_conv_model` (the header has the fields).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ttzk_conv_layer {
    pub kind: u32,
    pub in_features: u32,
    pub out_features: u32,
    /// A `ttzk_activation` (a softmax only on the last layer).
    pub activation: u32,
    pub bias: u32,
    pub h: u32,
    pub w: u32,
    pub c: u32,
    pub kh: u32,
    pub kw: u32,
    pub stride: u32,
    pub pad: u32,
    /// The earlier layer whose output is added, or `TTZK_NO_SKIP` (NOT the default 0).
    pub skip_from: i32,
    /// The earlier layer whose output the layer reads, or `TTZK_NO_SKIP` for the layer in front (NOT the default 0).
    pub input_from: i32,
    /// 1: a depthwise convolution.
    pub depthwise: u32,
    /// The slope of a leaky ReLU, in [0, 1]; ignored for the other activations.
    pub leaky_slope: f32,
}

/// `ttzk_layer_options::skip_from` of a layer without a skip connection.
pub const TTZK_NO_SKIP: i32 = -2;

/// What a layer has besides `ttzk_layer`: a bias (its values follow the layer's weights in `ttzk_model_load_parameters`), and the layer
/// whose output is added before the activation (-1: the input of the network, `TTZK_NO_SKIP`: none).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ttzk_layer_options {
    pub bias: u32,
    pub skip_from: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ttzk_layer {
    pub in_features: u32,
    pub out_features: u32,
    /// A `ttzk_activation`: 0 none, 1 ReLU, 2 sigmoid, 3 tanh, 4 swish, 5 gelu, 6 leaky ReLU, 7 softmax, 8 ReLU6, 9 sqrt, 10 rsqrt, 11 exp,
    /// 12 .. 15 the powers 2 .. 5.
    pub activation: u32,
    /// The slope of a leaky ReLU, in [0, 1]; ignored for the other activations.
    pub leaky_slope: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ttzk_trace_info {
    pub batch: u32,
    pub in_features: u32,
    pub layers: u32,
    pub scaler_x: f32,
    pub output_exponent: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ttzk_trace_layer {
    pub out_features: u32,
    pub scaler_w: f32,
    pub scaler_out: f32,
    pub acc: *const u32,
    pub acc_len: usize,
}

/// A pool of cards (one worker process per card).
#[repr(C)]
pub struct ttzk_pool {
    _private: [u8; 0],
}

/// The trace of the pass of one card of a pool, in memory shared with its worker: valid until the next `ttzk_pool_submit` to that card.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ttzk_pool_trace {
    pub batch: u32,
    pub in_features: u32,
    pub layers: u32,
    pub activation_bits: u32,
    pub scaler_x: f32,
    pub output_exponent: i32,
    pub widths: *const u32,
    pub scaler_w: *const f32,
    pub scaler_out: *const f32,
    pub output: *const u8,
    pub output_len: usize,
    pub output16: *const u16,
    pub output16_len: usize,
    pub acc: *const *const u32,
    pub worker_us: f64,
}

/// `ttzk_conv_timing`: where the time of the last forward pass of a model with convolutions went, in milliseconds.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ttzk_conv_timing {
    pub input_ms: f64,
    pub program_ms: f64,
    pub read_ms: f64,
    pub copy_ms: f64,
    pub host_ms: f64,
    pub cores: u32,
}

extern "C" {
    pub fn ttzk_pool_create(
        layers: *const ttzk_layer,
        options: *const ttzk_layer_options,
        n_layers: usize,
        dtype: ttzk_dtype,
        activation_bits: u32,
        device_ids: *const u32,
        n_device_ids: usize,
        out_pool: *mut *mut ttzk_pool,
    ) -> ttzk_status;
    pub fn ttzk_pool_destroy(pool: *mut ttzk_pool);
    pub fn ttzk_pool_cards(pool: *const ttzk_pool, out_cards: *mut u32) -> ttzk_status;
    pub fn ttzk_pool_load_parameters(pool: *mut ttzk_pool, weights: *const f32, count: usize) -> ttzk_status;
    pub fn ttzk_pool_submit(pool: *mut ttzk_pool, card: u32, x: *const f32, count: usize, batch: u32) -> ttzk_status;
    pub fn ttzk_pool_wait(pool: *mut ttzk_pool, card: u32, out_trace: *mut ttzk_pool_trace) -> ttzk_status;

    pub fn ttzk_abi_version() -> u32;
    pub fn ttzk_version() -> *const c_char;
    pub fn ttzk_last_error() -> *const c_char;
    pub fn ttzk_num_devices(out_count: *mut u32) -> ttzk_status;
    pub fn ttzk_pot_k(absmax: f32, bits: u32, out_k: *mut i32) -> ttzk_status;

    pub fn ttzk_device_open(id: u32, out_device: *mut *mut ttzk_device) -> ttzk_status;
    pub fn ttzk_device_close(device: *mut ttzk_device);
    pub fn ttzk_model_create(
        device: *mut ttzk_device,
        layers: *const ttzk_layer,
        n_layers: usize,
        dtype: ttzk_dtype,
        out_model: *mut *mut ttzk_model,
    ) -> ttzk_status;
    pub fn ttzk_model_destroy(model: *mut ttzk_model);
    pub fn ttzk_model_load_parameters(model: *mut ttzk_model, weights: *const f32, count: usize) -> ttzk_status;
    pub fn ttzk_model_forward(
        model: *mut ttzk_model,
        x: *const f32,
        count: usize,
        batch: u32,
        out_trace: *mut *mut ttzk_trace,
    ) -> ttzk_status;
    pub fn ttzk_conv_model_create(device: *mut ttzk_device, layers: *const ttzk_conv_layer, n_layers: usize, dtype: ttzk_dtype, out_model: *mut *mut ttzk_conv_model) -> ttzk_status;
    pub fn ttzk_conv_model_destroy(model: *mut ttzk_conv_model);
    pub fn ttzk_conv_model_load_parameters(model: *mut ttzk_conv_model, weights: *const f32, count: usize) -> ttzk_status;
    pub fn ttzk_conv_model_forward(model: *mut ttzk_conv_model, x: *const f32, count: usize, images: u32, out_trace: *mut *mut ttzk_trace) -> ttzk_status;
    pub fn ttzk_conv_model_last_timing(model: *const ttzk_conv_model, out_timing: *mut ttzk_conv_timing) -> ttzk_status;
    pub fn ttzk_conv_model_trace_sizes(model: *mut ttzk_conv_model, images: u32, out_words: *mut usize, layers: usize) -> ttzk_status;
    pub fn ttzk_conv_model_forward_into(
        model: *mut ttzk_conv_model,
        x: *const f32,
        count: usize,
        images: u32,
        acc: *const *mut u32,
        acc_words: *const usize,
        layers: usize,
        out_trace: *mut *mut ttzk_trace,
    ) -> ttzk_status;
    pub fn ttzk_model_forward_accumulators(
        model: *mut ttzk_model,
        x: *const f32,
        count: usize,
        batch: u32,
        out_trace: *mut *mut ttzk_trace,
    ) -> ttzk_status;
    pub fn ttzk_trace_get_info(trace: *const ttzk_trace, out_info: *mut ttzk_trace_info) -> ttzk_status;
    pub fn ttzk_trace_get_layer(trace: *const ttzk_trace, layer: u32, out_layer: *mut ttzk_trace_layer) -> ttzk_status;
    pub fn ttzk_trace_get_output(trace: *const ttzk_trace, out_data: *mut *const u8, out_len: *mut usize) -> ttzk_status;
    pub fn ttzk_model_create_ex(
        device: *mut ttzk_device,
        layers: *const ttzk_layer,
        n_layers: usize,
        dtype: ttzk_dtype,
        activation_bits: u32,
        out_model: *mut *mut ttzk_model,
    ) -> ttzk_status;
    pub fn ttzk_model_create_with(
        device: *mut ttzk_device,
        layers: *const ttzk_layer,
        options: *const ttzk_layer_options,
        n_layers: usize,
        dtype: ttzk_dtype,
        activation_bits: u32,
        out_model: *mut *mut ttzk_model,
    ) -> ttzk_status;
    pub fn ttzk_trace_get_activation_bits(trace: *const ttzk_trace, out_bits: *mut u32) -> ttzk_status;
    pub fn ttzk_trace_get_output16(trace: *const ttzk_trace, out_data: *mut *const u16, out_len: *mut usize) -> ttzk_status;
    pub fn ttzk_trace_destroy(trace: *mut ttzk_trace);
}

// keep the unused import quiet when the declarations above change
const _: Option<*const c_void> = None;
