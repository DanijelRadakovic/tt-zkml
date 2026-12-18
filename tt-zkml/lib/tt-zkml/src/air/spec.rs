//! The public description of a quantized network (the statement a proof is about) and the CPU reference of its integer arithmetic.
//!
//! A layer is `acc = q_x @ q_w` (int32, exact), then `out = relu?(requant(acc))` or, for a table activation, `out = T[requant(acc)]` (see
//! [`super::act`]), and `out` is the `q_x` of the next layer. The requantization is the
//! one of the device: `out = round_half_even(acc / 2^shift)` (or `acc * 2^ko` when `ko >= 0`) with `ko` chosen as the largest exponent for which
//! `max|acc| * 2^ko <= 127`. `ko` is the exponent of `scaler_out` of the device trace.

use serde::{Deserialize, Serialize};

/// Largest `|q|` of an int8 value of the PoT quantization.
pub const QMAX: i32 = 127;
/// The bits of magnitude of the quantized activations (the input of layer 0 and the output of every layer) of a network: 7, the default
/// (`[-127, 127]`), or 10 (`[-1023, 1023]`, "wide"). The weights have 7 bits in both cases.
pub const BITS_NARROW: u32 = 7;
pub const BITS_WIDE: u32 = 10;
/// Wide activations: `1023 * 127 * K < 2^28` keeps every accumulator-sized value inside the limbs, as [`MAX_K`] does for 7 bits.
pub const MAX_K_WIDE: usize = 2048;
/// Wide activations: the largest right shift of the requantization. The bound `1023 * 2^s` of the accumulators has to stay below half
/// the modulus (`2^30`), so that a signed accumulator is one field element without doubt: `s <= 20` (`1023 * 2^20 < 2^30`). That
/// covers every layer with a bias and a skip connection whose shift is at most 19: `1023 * 2^19 + 1023 * 127 * MAX_K_WIDE + 2^23 <
/// 1023 * 2^20`. (A skip connection with the shift 20 and added values near 1023 would need `s = 21`, which a field of 31 bits cannot
/// hold: it is refused.) Until 2026-12-15 the limit was 18, what the four limbs of the two-sided bound check hold; shifts of 19 and 20
/// use the sign-and-magnitude form of the check (`RqBig` in kind.rs).
pub const MAX_SHIFT_WIDE: u32 = 20;
const _: () = assert!(1023 * 127 * (MAX_K_WIDE as u64) < 1 << 28);
const _: () = assert!((1023u64 << MAX_SHIFT_WIDE) < 1 << 30);
const _: () = assert!((1023u64 << 19) + 1023 * 127 * (MAX_K_WIDE as u64) + (1 << 23) <= 1023 << MAX_SHIFT_WIDE);
fn bits_narrow() -> u32 {
    BITS_NARROW
}
/// Bits of a range-check limb: limbs are looked up in the table `0 ..= 254`, so `value = sum limb_i * 128^i` with `limb_i` in `[0, 254]`.
pub const LIMB_BITS: u32 = 7;
pub const LIMB_BASE: u32 = 1 << LIMB_BITS;
/// Limbs of a non-negative accumulator-sized value (`< 2^28`).
pub const ACC_LIMBS: usize = 4;
/// The largest number of input features of a layer with 7-bit activations (8192 until 2026-12-18).
///
/// What bounds it is the field, in two places, and neither is the number of limbs of a range check (the checks of the
/// requantization depend on its shift, not on `K`):
/// * the accumulator of a plain layer must be one the largest shift covers, so that every such layer has a proof:
///   `127 * 127 * K <= 127 * 2^MAX_SHIFT` (`528,515,072 <= 532,676,608`);
/// * the matmul constraint `a = x @ w + b` must not wrap: `|x @ w| + |b| + |a| < p` with `|x @ w| <= 127 * 127 * K`, `|b| < 2^23`
///   (the bias row) and `|a| <= 127 * 2^MAX_SHIFT` (the requantization that reads `a`): `1,069,580,288 < 2,147,483,647`. So an
///   accumulator that is equal to the dot product in the field is equal to it.
///
/// With a bias a layer of more than 32,505 inputs, all of them and all weights at their largest, can pass `127 * 2^22`: such a run
/// is refused (the shift 23 is not supported), not proven wrongly. A layer with a skip connection keeps [`MAX_K_SKIP`].
pub const MAX_K: usize = 32768;
/// The largest number of input features of a layer WITH a skip connection: the added activations (up to `127 * 2^20`) take room
/// of their own in the accumulator, and with them the bounds are the ones that always held (see [`MAX_SHIFT`]).
pub const MAX_K_SKIP: usize = 8192;
const _: () = assert!(127 * 127 * (MAX_K as u64) <= 127 << MAX_SHIFT);
const _: () = assert!(127 * 127 * (MAX_K as u64) + (1 << 23) + (127u64 << MAX_SHIFT) < (1 << 31) - 1);
const _: () = assert!(127 * 127 * (MAX_K_SKIP as u64) + (1 << 23) + (1023u64 << MAX_SKIP_SHIFT) + (127u64 << MAX_SHIFT) < (1 << 31) - 1);
/// The largest side of a feature map.
pub const MAX_SIDE: u32 = 1024;
/// Largest right shift of the requantization: what the largest accumulator of a layer with a bias and a skip connection needs,
/// `127 * 2^20 + 127 * 127 * MAX_K_SKIP + 2^23 <= 127 * 2^22` (a plain layer of 8192 inputs, `127 * 127 * 8192 < 127 * 2^20`, needs 20, the limit until
/// 2026-12-15). Up to 21 the bound check is the two-sided one in four limbs (`254 * 2^21 <= 2^29 - 2`); 22 uses the sign-and-magnitude
/// form (`RqBig` in kind.rs). `127 * 2^22 < 2^30`: no wrap-around in M31.
pub const MAX_SHIFT: u32 = 22;
const _: () = assert!((127u64 << MAX_SKIP_SHIFT) + 127 * 127 * (MAX_K_SKIP as u64) + (1 << 23) <= 127 << MAX_SHIFT);
const _: () = assert!((127u64 << MAX_SHIFT) < 1 << 30);
/// Limits that keep a verifier's work and memory bounded by the statement it is given.
///
/// `MAX_LAYERS` is the depth the device runs (`max_layers` of tt-core, set by the run-time arguments of its kernels). Nothing in the
/// constraints depends on the number: the LogUp counts are bounded by `check_lookup_budget` (rows, whatever the number of layers), the tags of
/// the tensor relation are distinct for every layer up to it (`4 * l + 3 < 2^20`, the float counters `2^20 + tensor`, the pre-activations
/// `2^21 + l`), a leaky ReLU's table id is `16 + l`, and the sums of exponents are in `i64`. It was 64 until 2026-12-04, then 584.
pub const MAX_LAYERS: usize = 1024;
/// The elements of a tensor of a layer (`m * k`, `k * n`, `m * n`, and the tensor a convolution reads): `2^26` since 2026-12-18
/// (`2^24` before). It bounds the rows of a component, and so what a verifier commits to for its key.
///
/// It is the largest size that has been proven here: a layer of 16,384 x 4096 weights took 321 s and 261 GiB (2026-12-18, 32
/// threads). The range lookups do not limit it any more (they are spread over copies of the range table, `kind::range_starts`);
/// `check_lookup_budget` allows components of up to `2^28` rows. The next power of two would need about twice the memory, which
/// no machine this ran on has; 25,088 x 4096, the widest layer of VGG16 on ImageNet, is `2^27` rows. (That layer is within reach
/// of the commitment that holds the quantized weights: [`MAX_QUANTIZED_WEIGHTS`].)
pub const MAX_TENSOR_ELEMENTS: usize = 1 << 26;
/// The weights of a layer whose commitment holds them quantized ([`LayerSpec::wq`]): `2^28`. Such a tensor is not a component
/// of a row per element (`Kind::QWeights` has up to 1024 weights in a row, `2^18` rows at this size), and a weight costs a
/// committed value and a range lookup: 2^28 weights (32,768 x 8192) were proven here in 118 s with 67 GiB, and the 25,088 x 4096
/// of VGG16 in 51 s with 31 GiB (2026-12-18, 32 threads; audit section 35).
pub const MAX_QUANTIZED_WEIGHTS: usize = 1 << 28;

/// The activation of a layer. The ReLU is exact on the integer accumulator, before the requantization. The others are lookup tables on the
/// requantized int8 value ([`super::act`] has their definitions): the constraints prove `out = T[r]` with a lookup.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    #[default]
    None,
    Relu,
    Sigmoid,
    Tanh,
    /// `x * sigmoid(x)` (SiLU).
    Swish,
    /// The tanh approximation.
    Gelu,
    /// `x` for `x >= 0`, `slope * x` otherwise; the slope is in `[0, 1]`.
    LeakyRelu(f32),
    /// `exp(x_j) / sum_k exp(x_k)` over the output features of every row of the batch (at most [`MAX_SOFTMAX_FEATURES`]): not a table on one value
    /// but a table of `exp`, a sum and a division per row ([`super::act`]).
    Softmax,
    /// `min(max(x, 0), 6)`: a table on the requantized value like the others, `T[r] = 0` for `r <= 0`, else `min(r, RNE(6 * 2^e))`
    /// at the exponent `e` of the layer ([`super::act::relu6_level`]); the output keeps the exponent.
    Relu6,
    /// `sqrt(x)`, 0 for a negative `x`. A table like the others ([`super::act`]); the exponent of its output is half that of
    /// its input: `floor((e + bits - 1) / 2)`.
    Sqrt,
    /// `1 / sqrt(x)`: the largest value for `x = 0`, 0 for a negative `x`. The exponent of its output is
    /// `floor((2 bits - 1 - e) / 2)`.
    Rsqrt,
    /// `exp(x)`. The exponent of its output is the largest one at which `exp` of the largest value of the layer fits
    /// (`floor(log2(Q / exp(Q * 2^-e)))`: generated with the table of every exponent).
    Exp,
    /// `x^p` for the integer `p` in `2 ..= 5`: `RNE(r^p / 2^((p - 1) bits))`, at the exponent `p e - (p - 1) bits`.
    Pow(u32),
}

/// The exponents of [`Activation::Pow`].
pub const POW_RANGE: std::ops::RangeInclusive<u32> = 2..=5;

/// The largest number of output features of a softmax layer: the sum of a row, at most `1024 * 4096 = 2^22`, keeps every product of the division
/// constraint below the modulus.
pub const MAX_SOFTMAX_FEATURES: usize = 1024;
// The exact condition (audit round 6): with S <= MAX_SOFTMAX_FEATURES * 4096 the division `256 E + S = 2 S q + rem`, q in [-127, 128], holds in the
// integers as long as 257 * S stays below the modulus (S < 8,355,968, i.e. 2039 features). 2048 features, or a table scale of 2^13, would be
// silently unsound; this assertion fails first.
const _: () = assert!(257 * (MAX_SOFTMAX_FEATURES as u64) * (1u64 << super::act::tables::SOFTMAX_BITS) < (1u64 << 31) - 1);
// With 10-bit activations (q up to 1024) that condition would allow 255 features only. There the constraints bound the product by limbs
// instead (`SmWide` in kind.rs): with S = S_low + 2^14 S_top, S_low and S_top at most 32766 by their limbs, and t = q S_top at most 32766 by
// its limbs, `2 S q + rem = 2 q S_low + 2^15 t + rem` stays below the modulus; and the sum itself, and an honest t, must fit those limbs.
const _: () = {
    let s_max = (MAX_SOFTMAX_FEATURES as u64) * (1u64 << super::act::wide_tables::SOFTMAX_BITS);
    assert!(2 * 1024 * 32766 + (1 << 15) * 32766 + (1u64 << 29) < (1u64 << 31) - 1); // no wrap, whatever the prover writes
    assert!(s_max <= 32766 + (1 << 14) * 32766 && 1024 * (s_max >> 14) < (1 << 25)); // the sum has limbs; q * S_top itself does not wrap
    assert!((1024 * 4096 + s_max / 2) >> 14 <= 32766); // an honest t fits its limbs
};

/// Two activations are the same if they are the same function bit for bit (the slope is compared by its bits).
impl PartialEq for Activation {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id() && self.param_bits() == other.param_bits()
    }
}
impl Eq for Activation {}

impl From<bool> for Activation {
    /// `true`: ReLU, `false`: none.
    fn from(relu: bool) -> Self {
        if relu { Activation::Relu } else { Activation::None }
    }
}

impl Activation {
    /// The number of the activation in the C ABI (`ttzk_activation`), in the transcript and in the model id.
    pub fn id(&self) -> u32 {
        match self {
            Activation::None => 0,
            Activation::Relu => 1,
            Activation::Sigmoid => 2,
            Activation::Tanh => 3,
            Activation::Swish => 4,
            Activation::Gelu => 5,
            Activation::LeakyRelu(_) => 6,
            Activation::Softmax => 7,
            Activation::Relu6 => 8,
            Activation::Sqrt => 9,
            Activation::Rsqrt => 10,
            Activation::Exp => 11,
            Activation::Pow(_) => 12,
        }
    }

    /// The number of the activation for the device (the C ABI, `ttzk_activation`): [`Activation::id`], except that there
    /// every power has a number of its own (12 ..= 15 for the exponents 2 ..= 5).
    pub fn abi_id(&self) -> u32 {
        match self {
            Activation::Pow(p) => 10 + p,
            other => other.id(),
        }
    }

    /// The slope of a leaky ReLU (0 for the others).
    pub fn slope(&self) -> f32 {
        if let Activation::LeakyRelu(s) = self { *s } else { 0.0 }
    }

    /// The parameter of the activation as it is in the transcript and in the model id: the bits of the slope of a leaky ReLU,
    /// the exponent of a power, 0 for the others.
    pub fn param_bits(&self) -> u32 {
        match self {
            Activation::Pow(p) => *p,
            other => other.slope().to_bits(),
        }
    }

    /// Whether the activation gives 0 for 0: then a layer whose accumulators are all zero has an all-zero output tensor.
    /// (Not a sigmoid or a softmax, whose result for 0 is a half or a share; nor `exp`, which gives 1, nor `1 / sqrt`.)
    pub fn keeps_zero(&self) -> bool {
        !matches!(self, Activation::Sigmoid | Activation::Softmax | Activation::Exp | Activation::Rsqrt)
    }

    pub fn validate(&self) -> Result<(), String> {
        match self {
            Activation::Pow(p) if !POW_RANGE.contains(p) => Err(format!("the exponent of a power is in 2 ..= 5, not {p}")),
            // (`-0.0` is refused: it would be a second spelling of the slope 0, with another model id)
            Activation::LeakyRelu(s) if !(*s >= 0.0 && *s <= 1.0) || s.is_sign_negative() => Err(format!("the slope of a leaky ReLU must be in [0, 1], not {s}")),
            _ => Ok(()),
        }
    }
}

/// How a layer reads its input tensor. Every tensor of activations is a matrix `[rows, columns]`; a FEATURE MAP of `h x w`
/// positions and `c` channels of a batch of images is the matrix `[images * h * w, c]`, row `(image * h + y) * w + x` (so the
/// float input of a network that starts with a convolution is given image by image, row by row, the channels of a pixel
/// together: NHWC).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Geo {
    /// A fully connected layer: row `i` of the output is `x[i, ..] @ w`. `m` rows, `k` input features.
    #[default]
    Dense,
    /// A convolution over a feature map `h x w x c`: windows of `kh x kw`, the stride `stride` in both directions, and `pad`
    /// rows and columns of zeros around the feature map (0: no padding; `(kh - 1) / 2` keeps the size of the map at stride 1).
    /// The output is the feature map `oh x ow x n` (`oh = (h + 2 pad - kh) / stride + 1`), so `m = images * oh * ow`.
    ///
    /// Not `depthwise`: every output channel reads every input channel; `k = c * kh * kw`, and the weight of input channel
    /// `ci` at the window position `(ky, kx)` is row `(ci * kh + ky) * kw + kx` of `w` (the order of a PyTorch `Conv2d`
    /// weight `[n][c][kh][kw]`, transposed to `[k, n]`).
    /// `depthwise`: output channel `j` reads input channel `j` only (`n = c`); `k = kh * kw`, row `ky * kw + kx` of `w`.
    /// An average pooling 2 x 2 is the depthwise convolution with `kh = kw = stride = 2` and every weight 1/4.
    Conv {
        h: u32,
        w: u32,
        c: u32,
        kh: u32,
        kw: u32,
        stride: u32,
        depthwise: bool,
        #[serde(default)]
        pad: u32,
    },
    /// A fully connected layer on a feature map `h x w x c` (a "flatten" in front of it): `m = images`, `k = h * w * c`, and
    /// input feature `ci * (h * w) + y * w + x` is channel `ci` at `(y, x)` (the order of a PyTorch flatten of `[c][h][w]`).
    Flat { h: u32, w: u32, c: u32 },
    /// A 2 x 2 max pooling with stride 2 of a feature map `h x w x c`: every output is the largest of its four inputs. The layer
    /// has no weights, no bias and no activation, and it changes no scale: `k = 4`, `n = c`, `kw = 0`, `ko = 0`, and its output
    /// has the exponent of its input. `m = images * (h / 2) * (w / 2)`.
    MaxPool { h: u32, w: u32, c: u32 },
}

/// A layer of the statement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerSpec {
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub act: Activation,
    /// The exponent of `scaler_out`: `out` is `acc * 2^ko` rounded. `ko >= 41` stands for "all accumulators are zero" (the device writes 127).
    /// (An all-zero tensor, here or by `kw`, counts as the exponent 0 in the chain of exponents: [`chain_exponent`]; an all-zero
    /// input, `kx`, as the nominal one of [`input_exponent`].)
    pub ko: i32,
    /// The exponent of `scaler_w`: `q_w = round_half_even(w * 2^kw)`. `kw >= 127` stands for "all weights are zero".
    pub kw: i32,
    /// The exponent of `scaler_x`, the quantization of the network input (every layer carries the same value; only layer 0's input is quantized from
    /// floats). `kx >= 127` stands for "the input is all zero".
    pub kx: i32,
    /// The bits of magnitude of the activations of the network, [`BITS_NARROW`] or [`BITS_WIDE`]: the same value in every layer. It is the
    /// range of the quantized input of layer 0 and of the output of every layer (`qmax`); the weights are always in `[-127, 127]`.
    #[serde(default = "bits_narrow")]
    pub bits: u32,
    /// The layer has a bias: `acc = b_q + x @ w` with `b_q = RNE(b * 2^(e_in + kw))`, the bias at the exponent of the accumulator
    /// ([`quantize_float_bits`]).
    #[serde(default)]
    pub bias: bool,
    /// A skip connection: the output of layer `s` (after its activation; -1: the quantized input of the network) is added to the
    /// accumulator, `acc = b_q + a_s * 2^d + x @ w`, with `d` the exponent of the accumulator minus the exponent of `a_s`
    /// ([`skip_shift`]; `d <=` [`MAX_SKIP_SHIFT`]; for `d < 0` the added value is the rounded `RNE(a_s / 2^-d)`, [`skip_round`]).
    /// (Both fields are always written: a proof is serialized in a format that has no field names.)
    #[serde(default)]
    pub skip_from: Option<i32>,
    /// The exponent an all-zero INPUT tensor of this layer counts as in the chain of exponents ([`zero_input_exponent`]): the bits of
    /// the activations, or, for a layer with a bias that would not fit there, the largest exponent below them at which it does. A
    /// property of the model (the verifier has it from the commitment), used only in an execution in which that tensor is all zero.
    pub zin: i32,
    /// How the layer reads its input ([`Geo`]): `Dense` for a fully connected layer.
    #[serde(default)]
    pub geo: Geo,
    /// The layer whose OUTPUT this layer reads, if it is not the layer in front of it: an earlier one (`None`: layer `l - 1`,
    /// the input of the network for layer 0). It makes a branch: the projection of a residual block reads the tensor the
    /// block's first convolution reads, `relu(conv(conv(x)) + proj(x))`. ([`source`].)
    #[serde(default)]
    pub input_from: Option<i32>,
    /// The model commitment holds the QUANTIZED weights of the layer (one integer per weight) and not its floats: the weights
    /// are then read from the commitment as they are (`Kind::QWeights`), their quantization is not part of the proof, and `kw`
    /// is the exponent the commitment states. The same value in every layer: it is a property of the commitment.
    #[serde(default)]
    pub wq: bool,
}

/// The layer whose output layer `l` reads: -1 is the input of the network.
pub fn source(specs: &[LayerSpec], l: usize) -> i32 {
    specs[l].input_from.unwrap_or(l as i32 - 1)
}

/// The largest shift of the activations a skip connection adds: `1023 * 2^20` stays below `2^30`, so the sum in the matmul constraint
/// (the dot product below `2^28`, the bias below `2^24`) cannot reach the modulus. The device has the same limit.
///
/// This is the limit of the CONSTRAINT, not what always has a proof: a large `a * 2^d` can make the accumulator need a requantization
/// shift above the largest one (18 with 10-bit activations, 20 with 7), and that run is refused. Always provable: `d <= 18` with 10-bit
/// activations (19 and 20 are refused when the source is near +-1023) and `d <= 19` with 7 bits (20 is refused when an added +-127
/// meets a dot product of the same sign). Audit finding C1 / R9W-2; `d` near 19 means a source about a million times coarser than
/// the accumulator, which a residual network does not have.
pub const MAX_SKIP_SHIFT: i64 = 20;
/// With 10-bit activations the largest shift of a skip connection is 19, and this one is a limit of SOUNDNESS (2026-12-18).
/// The matmul constraint `a = x @ w + b + a_s * 2^d` holds in the field, so the accumulator the requantization reads is the sum
/// only if the sum and the accumulator cannot differ by the modulus: `|sum| + |a| < p`. With `d = 20` the added activations
/// alone reach `1023 * 2^20 = 2^30 - 2^20`; a dot product on top passes `2^30`, and the same field element is then also a
/// negative number within the bound of the requantization (`1023 * 2^20` at its largest shift): a prover could present the run
/// with it, with a wrong output. (Found with a forged proof that verified: `tests/r18_inputs.rs`. The shift 20 of the
/// requantization came on 2026-12-15; before, the bound `1023 * 2^18` left no room for it.) With `d <= 19`:
/// `1023 * 2^19 + 1023 * 127 * 2048 + 2^23 + 1023 * 2^20 < p`.
pub const MAX_SKIP_SHIFT_WIDE: i64 = 19;
/// The largest shift of a skip connection for activations of `bits` bits: [`MAX_SKIP_SHIFT`], or [`MAX_SKIP_SHIFT_WIDE`].
pub const fn max_skip_shift(bits: u32) -> i64 {
    if bits == BITS_WIDE { MAX_SKIP_SHIFT_WIDE } else { MAX_SKIP_SHIFT }
}
// The sums of the matmul constraint and the accumulators cannot differ by the modulus (7 bits: at `MAX_K`).
const _: () = assert!((1023u64 << MAX_SKIP_SHIFT_WIDE) + 1023 * 127 * (MAX_K_WIDE as u64) + (1 << 23) + (1023u64 << MAX_SHIFT_WIDE) < (1 << 31) - 1);
const _: () = assert!((127u64 << MAX_SKIP_SHIFT) + 127 * 127 * (MAX_K_SKIP as u64) + (1 << 23) + (127u64 << MAX_SHIFT) < (1 << 31) - 1);
/// A skip connection whose source is FINER than the accumulator (`d < 0`) is rounded to the accumulator's exponent: the added value is
/// `RNE(a / 2^s)` with `s = min(-d, MAX_SKIP_ROUND)` ([`skip_round`]). Beyond 11 bits every activation (at most 1023) rounds to 0, so
/// the shift is capped there: any negative `d` is supported.
pub const MAX_SKIP_ROUND: i64 = 11;
const _: () = assert!(1023 < 1 << (MAX_SKIP_ROUND - 1));

/// `RNE(a / 2^s)`: round half to even (of the magnitude, the sign kept: the same as rounding the signed value). The value a skip
/// connection adds when its source is `s` bits finer than the accumulator. The same integer code on the device (the vector unit, when
/// it writes the start value of the accumulator), in its reference and in the proofs.
pub fn skip_round(a: i32, s: u32) -> i32 {
    if s == 0 {
        return a;
    }
    let (mag, s) = (a.unsigned_abs() as u64, s.min(40));
    let (q, rem, half) = (mag >> s, mag & ((1u64 << s) - 1), 1u64 << (s - 1));
    let q = (q + (rem > half || (rem == half && q & 1 == 1)) as u64) as i32;
    if a < 0 { -q } else { q }
}
/// A quantized bias is below `2^BIAS_BITS` in magnitude: its float is shifted right (by at least one bit), never left.
pub const BIAS_BITS: u32 = 23;

/// `RNE(f * 2^k)` from the bits of the float `f`, or `None` if the result would not be below `2^BIAS_BITS` in magnitude (the float would
/// have to be shifted left). The integer code of the device (`quantize_float_bits` in network_layout.hpp), which quantizes the bias of a
/// layer at the exponent of its accumulator.
pub fn quantize_float_bits(bits: u32, k: i64) -> Option<i32> {
    let (exp, frac) = ((bits >> 23) & 0xff, bits & 0x007f_ffff);
    let m = if exp == 0 { frac } else { frac | 0x0080_0000 };
    let raw = 150 - exp.max(1) as i64 - k;
    let q = if m == 0 || raw >= 25 {
        0
    } else if raw >= 1 {
        (m + (1 << (raw - 1)) - 1 + ((m >> raw) & 1)) >> raw
    } else {
        return None;
    };
    // (a tie at the shift 1 rounds the largest significand up to exactly 2^BIAS_BITS: not below it, so not a supported bias)
    if q >> BIAS_BITS != 0 {
        return None;
    }
    Some(if bits >> 31 != 0 { -(q as i32) } else { q as i32 })
}

/// The exponent of the accumulator of layer `l`: of its input plus of its weights (a bias and a skip connection are added at this scale).
pub fn acc_exponent(specs: &[LayerSpec], l: usize) -> i64 {
    let src = source(specs, l);
    let e_in = if src < 0 { input_exponent(&specs[0]) } else { exponents(specs)[src as usize].1 };
    e_in + chain_exponent(specs[l].kw)
}

/// The exponent a tensor has in the CHAIN of exponents (of a layer's output `e_in + kw + ko`, of its accumulator `e_in + kw`): its own,
/// or 0 for a tensor that is all zero. The exponent of such a tensor is the mark 127 (`kx`, `kw` at 127 and above, `ko = 127`: every
/// exponent fits a zero), which is not a scale: counted as it is, it put every layer after an all-zero input or an all-zero layer 127
/// off, and no bias could be quantized and no skip connection shifted there. The device and its host use the same rule
/// (`zkml::network::chain_exponent`).
pub fn chain_exponent(k: i32) -> i64 {
    if k >= 127 { 0 } else { k as i64 }
}

/// How far below the bits of the activations [`zero_input_exponent`] goes: a bias that does not fit there is refused.
pub const ZERO_EXPONENT_SPAN: i32 = 64;

/// The exponent an all-zero tensor of ACTIVATIONS counts as for the layer that reads it (the input of the network; the results of a
/// layer whose accumulators are all zero, under an activation that keeps a zero). Such a tensor has no scale of its own, and the
/// layer needs one for its bias. It is the bits of the activations (7, or 10), the exponent of an input whose largest magnitude is in
/// `[1/2, 1)`, so that a batch of zeros is treated like an ordinary input of the range `[-1, 1)`; or, when the bias of the layer
/// would not fit at that scale (`|b_q| < 2^23`), the largest exponent below it at which it does: a batch of zeros is never refused for
/// a bias that a coarser scale holds. (2026-12-16. It counted as 0 until 2026-12-15: a small bias under large weights was proven as
/// 0, audit Z2; then as the bits alone: a blank batch of a model with larger inputs and a large bias was refused, section 25.)
///
/// `bias`: the bias of the layer as the device has it (empty: none); `kw`: the exponent of its weights. Both are the model's: the
/// value does not depend on the execution, the commitment of a model carries it (`ModelCommitment::zero_exponents`), and the device's
/// host computes the same (`zkml::network::zero_input_exponent`).
pub fn zero_input_exponent(bias: &[f32], kw: i32, bits: u32) -> i32 {
    let mut z = bits as i32;
    let Some(largest) = bias.iter().map(|b| b.to_bits() & 0x7fff_ffff).max() else { return z };
    let z_min = z - ZERO_EXPONENT_SPAN;
    while z > z_min && quantize_float_bits(largest, z as i64 + chain_exponent(kw)).is_none() {
        z -= 1;
    }
    z
}

/// The exponent of the INPUT of the network in the chain: its own, `kx`, or, for an input that is all zero (the mark 127), the one
/// layer 0 gives it ([`zero_input_exponent`], `zin`).
pub fn input_exponent(first: &LayerSpec) -> i64 {
    if first.kx >= 127 { first.zin as i64 } else { first.kx as i64 }
}

/// The exponent of the requantized values of a layer: `e_in + kw + ko`, or, for a layer whose accumulators are all zero (`ko` is the
/// mark 127), the bits of the activations (it selects the table of a table activation, and every table has the same entry for 0).
/// Whether the OUTPUT of the layer is an all-zero tensor, with the exponent the next layer gives it: [`exponents`].
pub fn layer_exponent(e_in: i64, kw: i32, ko: i32, bits: u32) -> i64 {
    if ko >= 127 { bits as i64 } else { e_in + chain_exponent(kw) + ko as i64 }
}

/// The shift `d` of the skip connection of layer `l` (`None`: the layer has none): the added activations `a` enter the accumulator as
/// `a * 2^d`. A supported execution has `d <=` [`MAX_SKIP_SHIFT`] ([`validate_exponents`]); for `d < 0` the source is finer than the
/// accumulator and the added value is rounded, `RNE(a / 2^-d)` ([`skip_round`], [`MAX_SKIP_ROUND`]).
///
/// A source that the statement marks as all zero ([`source_is_zero`]) is added with the shift 0: `0 * 2^d` is the same for every `d`,
/// and its exponent in the chain is a convention, not a scale, so the difference of the exponents says nothing there. (Held to the
/// range like any other, a network that is proven for an ordinary input was refused for a blank one: audit round 10, Z1.)
pub fn skip_shift(specs: &[LayerSpec], l: usize) -> Option<i64> {
    let s = specs[l].skip_from?;
    if source_is_zero(specs, s) {
        return Some(0);
    }
    let e_src = if s < 0 { input_exponent(&specs[0]) } else { exponents(specs).get(s as usize)?.1 };
    Some(acc_exponent(specs, l) - e_src)
}

/// Does the statement mark the output of layer `s` (-1: the input of the network) as all zero? The input: its exponent is the mark
/// (`kx >= 127`, the tensor component then forces every value to 0). A layer: its requantization is in the zero mode (`ko = 127`:
/// every accumulator and requantized value is 0) and its activation maps 0 to 0, which all do but the sigmoid (1/2) and the softmax
/// (a uniform row). An output that is zero without the mark (a ReLU of negative values only) is not meant: it has a real exponent.
pub fn source_is_zero(specs: &[LayerSpec], s: i32) -> bool {
    if s < 0 {
        return specs.first().is_some_and(|f| f.kx >= 127);
    }
    specs.get(s as usize).is_some_and(|t| t.mode() == Mode::Zero && t.act.keeps_zero())
}

/// What [`validate`] cannot check on the shapes alone, because it depends on the exponents of an execution: the shift of every skip
/// connection is in `0 ..=` [`MAX_SKIP_SHIFT`] (the constraints multiply by `2^d`), and the exponent of the accumulator of a layer with a
/// bias is one the quantization of the bias can be proven at.
pub fn validate_exponents(specs: &[LayerSpec]) -> Result<(), SpecError> {
    for (l, s) in specs.iter().enumerate() {
        if let Some(d) = skip_shift(specs, l) {
            // (a negative shift is a rounding, of any size: see MAX_SKIP_ROUND)
            let most = max_skip_shift(s.bits);
            if d > most {
                return Err(SpecError::Shape(format!(
                    "layer {l}: the activations of its skip connection would be shifted by {d} bits into the accumulator (supported: at most {most})"
                )));
            }
        }
        if s.bias && !(-122..=127).contains(&acc_exponent(specs, l)) {
            return Err(SpecError::Shape(format!("layer {l}: the exponent of its accumulator, {}, is outside the range a bias can be proven at", acc_exponent(specs, l))));
        }
    }
    Ok(())
}

/// The exponents of the output of a network for which every output integer, of 1 to `bits` bits, is a NORMAL f32 as `o * 2^-E`: the
/// biased exponent `126 + k - E` of a value of `k` bits stays in `1 ..= 254`. The public output of a statement is that float
/// (`Kind::Output`); outside the range (outputs with a step below `2^-126`, or whose largest value could pass the largest f32) a
/// statement is refused: `-121 ..= 126` with 7-bit activations, `-118 ..= 126` with 10 bits.
pub const OUT_EXPONENT_MAX: i64 = 126;
pub const fn out_exponent_min(bits: u32) -> i64 {
    bits as i64 - 128
}
const _: () = assert!(126 + 1 - OUT_EXPONENT_MAX >= 1 && 126 + 10 - out_exponent_min(10) <= 254 && 126 + 7 - out_exponent_min(7) <= 254);

/// The exponent of the output of the network is one at which its integers are normal floats. Of a COMPLETE statement (every
/// exponent is the execution's): next to [`validate_exponents`], which also holds for the layers so far of a network that is being
/// simulated.
pub fn validate_output_exponent(specs: &[LayerSpec]) -> Result<(), SpecError> {
    let Some(&(_, e)) = exponents(specs).last() else { return Ok(()) };
    let min = out_exponent_min(specs[0].bits);
    if !(min..=OUT_EXPONENT_MAX).contains(&e) {
        return Err(SpecError::Shape(format!("the exponent of the output, {e}, is outside the range in which the output is a float ({min} ..= {OUT_EXPONENT_MAX})")));
    }
    Ok(())
}

/// The output of the network as floats: the integer `o` at the exponent `e` of the output is `o * 2^-e`, exactly (a power of two,
/// and at most 10 bits of magnitude). What a proof states ([`validate_output_exponent`] holds for it).
pub fn output_floats(specs: &[LayerSpec], output: &[i32]) -> Vec<f32> {
    let e = exponents(specs).last().map_or(0, |&(_, e)| e).clamp(-1000, 1000) as i32;
    output.iter().map(|&v| (v as f64 * 2f64.powi(-e)) as f32).collect()
}

/// The integers of an output given as floats (the inverse of [`output_floats`]), or `None` if a float is not such a value.
pub fn output_integers(specs: &[LayerSpec], output: &[f32]) -> Option<Vec<i32>> {
    let e = exponents(specs).last().map_or(0, |&(_, e)| e).clamp(-1000, 1000) as i32;
    let qmax = specs.last().map_or(QMAX, |s| s.qmax()) as f64;
    output.iter().map(|&f| { let v = f as f64 * 2f64.powi(e); (v.fract() == 0.0 && v.abs() <= qmax).then_some(v as i32) }).collect()
}

/// How the requantization of a layer is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// `max|acc| = 0`: every accumulator and output is zero.
    Zero,
    /// `out = acc * 2^ko`, `ko` in `0 ..= 6` (`0 ..= 9` with wide activations).
    Left(u32),
    /// `out = round_half_even(acc / 2^shift)`, `shift` in `1 ..= MAX_SHIFT` (`MAX_SHIFT_WIDE` with wide activations).
    Right(u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpecError {
    Shape(String),
    Ko { layer: usize, ko: i32 },
    TooLarge { layer: usize, k: usize },
    Chain { layer: usize },
}

impl std::fmt::Display for SpecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SpecError::Shape(s) => write!(f, "{s}"),
            SpecError::Ko { layer, ko } => write!(f, "layer {layer}: the requantization exponent {ko} is outside what the constraints support"),
            SpecError::TooLarge { layer, k } => write!(f, "layer {layer}: K = {k} exceeds {MAX_K} ({MAX_K_WIDE} with {BITS_WIDE}-bit activations)"),
            SpecError::Chain { layer } => write!(f, "layer {layer}: its input is not the output of the previous layer"),
        }
    }
}

impl std::error::Error for SpecError {}

impl LayerSpec {
    /// Whether the layer has a ReLU (on the accumulator).
    pub fn relu(&self) -> bool {
        self.act == Activation::Relu
    }

    /// The largest magnitude of an activation: 127, or 1023 with wide activations.
    pub fn qmax(&self) -> i32 {
        (1i32 << self.bits) - 1
    }

    pub fn wide(&self) -> bool {
        self.bits == BITS_WIDE
    }

    pub fn mode(&self) -> Mode {
        match self.ko {
            ko if ko >= 41 => Mode::Zero,
            ko if ko >= 0 => Mode::Left(ko as u32),
            ko => Mode::Right(ko.unsigned_abs()), // no overflow for i32::MIN; validate refuses shifts above MAX_SHIFT
        }
    }

    /// Smallest `|acc|` for which `ko` is the largest allowed exponent: `|acc| * 2^(ko + 1) > qmax`. The layer must have one such accumulator.
    pub fn hit_threshold(&self) -> u32 {
        let s = self.ko + 1;
        let q = self.qmax() as u32;
        if s >= 0 { (q >> s.min(31)) + 1 } else { (q << (-s)) + 1 }
    }

    pub fn matmul_rows(&self) -> usize {
        self.m * self.n
    }

    /// Whether the products of the layer are proven by the randomized check (`Kind::Dot`): every layer with weights but a
    /// depthwise convolution, whose rows multiply a handful of values each and keep the component with a row per output element.
    pub fn randomized(&self) -> bool {
        !self.is_max_pool() && !matches!(self.geo, Geo::Conv { depthwise: true, .. })
    }

    /// How often a weight (and a bias) of the layer is read through the tensor relation: by the `m` matmul rows of its column, or
    /// once, by the row that holds the weights of its input feature (`Kind::WRows`) when the products are checked at random.
    pub fn weight_reads(&self) -> u32 {
        if self.randomized() { 1 } else { self.m as u32 }
    }

    /// Whether the layer is a max pooling: it has no weights and no accumulator of its own.
    pub fn is_max_pool(&self) -> bool {
        matches!(self.geo, Geo::MaxPool { .. })
    }

    /// The output positions per image of a convolution `(oh, ow)`; `(1, 1)` for the other layers.
    pub fn out_positions(&self) -> (usize, usize) {
        match self.geo {
            Geo::MaxPool { h, w, .. } if h >= 2 && w >= 2 => ((h / 2) as usize, (w / 2) as usize),
            Geo::Conv { h, w, kh, kw, stride, pad, .. } if stride > 0 && pad <= MAX_SIDE && kh <= h + 2 * pad && kw <= w + 2 * pad => {
                (((h + 2 * pad - kh) / stride + 1) as usize, ((w + 2 * pad - kw) / stride + 1) as usize)
            }
            _ => (1, 1),
        }
    }

    /// The images of the batch: `m` for a fully connected layer, `m / (oh * ow)` for a convolution.
    pub fn images(&self) -> usize {
        let (oh, ow) = self.out_positions();
        self.m / (oh * ow)
    }

    /// The shape `[rows, columns]` of the tensor the layer reads: `[m, k]`, or the feature map `[images * h * w, c]`.
    pub fn input_dims(&self) -> (usize, usize) {
        match self.geo {
            Geo::Dense => (self.m, self.k),
            Geo::Conv { h, w, c, .. } | Geo::MaxPool { h, w, c } => (self.images() * (h * w) as usize, c as usize),
            Geo::Flat { h, w, c } => (self.m * (h * w) as usize, c as usize),
        }
    }

    /// The row of the input tensor that the matmul row of output row `mi` starts from: its reads are at `base + offset` of
    /// [`LayerSpec::read`]. With padding the window of a row may start above or left of the image: the base is then negative (a
    /// row of the tensor that does not exist), and only the reads that are inside the image are made ([`LayerSpec::tap_inside`]).
    pub fn base(&self, mi: usize) -> i64 {
        match self.geo {
            Geo::Dense => mi as i64,
            Geo::Conv { h, w, stride, pad, .. } => {
                let (oh, ow) = self.out_positions();
                let (img, p) = (mi / (oh * ow), mi % (oh * ow));
                let (y, x) = ((p / ow) as i64 * stride as i64 - pad as i64, (p % ow) as i64 * stride as i64 - pad as i64);
                img as i64 * (h * w) as i64 + y * w as i64 + x
            }
            Geo::Flat { h, w, .. } => (mi * (h * w) as usize) as i64,
            Geo::MaxPool { h, w, .. } => {
                let (oh, ow) = self.out_positions();
                let (img, p) = (mi / (oh * ow), mi % (oh * ow));
                (img * (h * w) as usize + (p / ow) * 2 * w as usize + (p % ow) * 2) as i64
            }
        }
    }

    /// The positions of the window of a convolution (`kh * kw`); 1 for the other layers.
    pub fn taps(&self) -> usize {
        match self.geo {
            Geo::Conv { kh, kw, .. } => (kh * kw) as usize,
            _ => 1,
        }
    }

    /// Whether the convolution has padding: its matmul rows then have a flag per window position.
    pub fn padded(&self) -> bool {
        matches!(self.geo, Geo::Conv { pad, .. } if pad > 0)
    }

    /// Whether window position `tap` (`ky * kw + kx`) of output row `mi` is inside the image. A position in the padding reads
    /// nothing: its value is 0.
    pub fn tap_inside(&self, mi: usize, tap: usize) -> bool {
        match self.geo {
            Geo::Conv { h, w, kw, stride, pad, .. } => {
                let (oh, ow) = self.out_positions();
                let p = mi % (oh * ow);
                let y = (p / ow) as i64 * stride as i64 + (tap / kw as usize) as i64 - pad as i64;
                let x = (p % ow) as i64 * stride as i64 + (tap % kw as usize) as i64 - pad as i64;
                (0..h as i64).contains(&y) && (0..w as i64).contains(&x)
            }
            _ => true,
        }
    }

    /// What input feature `kk` of a matmul row is: the element `(base + offset, column)` of the input tensor. `column` is `None`
    /// for a depthwise convolution: the row's own output channel.
    pub fn read(&self, kk: usize) -> (usize, Option<usize>) {
        match self.geo {
            Geo::Dense => (0, Some(kk)),
            Geo::Conv { w, kh, kw, depthwise, .. } => {
                let taps = (kh * kw) as usize;
                let (ci, tap) = (kk / taps, kk % taps);
                ((tap / kw as usize) * w as usize + tap % kw as usize, (!depthwise).then_some(ci))
            }
            Geo::Flat { h, w, .. } => (kk % (h * w) as usize, Some(kk / (h * w) as usize)),
            // (the window: (0, 0), (0, 1), (1, 0), (1, 1), in the row's own channel)
            Geo::MaxPool { w, .. } => ((kk / 2) * w as usize + kk % 2, None),
        }
    }

    /// The element of the input tensor (row-major index into [`LayerSpec::input_dims`]) that matmul row `(mi, ni)` reads as its
    /// input feature `kk`.
    /// `usize::MAX` (an index no tensor has) for a window position in the padding: see [`LayerSpec::read_at`].
    pub fn read_index(&self, mi: usize, ni: usize, kk: usize) -> usize {
        self.read_at(mi, ni, kk).unwrap_or(usize::MAX)
    }

    /// [`LayerSpec::read_index`], or `None` for a window position in the padding of a convolution (its value is 0).
    pub fn read_at(&self, mi: usize, ni: usize, kk: usize) -> Option<usize> {
        if !self.tap_inside(mi, kk % self.taps()) {
            return None;
        }
        let (offset, column) = self.read(kk);
        Some((self.base(mi) + offset as i64) as usize * self.input_dims().1 + column.unwrap_or(ni))
    }

    /// How many rows of this layer read element `(i, j)` of its input tensor: what whoever yields that element (the
    /// quantized input, or the layer in front) has as its multiplicity. A row of the randomized product check is an output
    /// POSITION, which reads each of its inputs once (a matmul row per output element read them once per output feature;
    /// the rows of a depthwise convolution, one per output element, read the element of their own channel).
    pub fn reads(&self, i: usize, j: usize) -> u32 {
        let _ = j;
        match self.geo {
            Geo::Dense | Geo::Flat { .. } => 1,
            Geo::Conv { h, w, kh, kw, stride, depthwise, pad, .. } => {
                let (oh, ow) = self.out_positions();
                let p = i % (h * w) as usize;
                // the windows `o` of one direction that cover the coordinate `v` (`v + pad` in the padded map):
                // o * stride <= v + pad <= o * stride + size - 1
                let cover = |v: usize, size: u32, outs: usize| {
                    (0..outs).filter(|o| o * stride as usize <= v + pad as usize && v + (pad as usize) < o * stride as usize + size as usize).count() as u32
                };
                let _ = depthwise;
                cover(p / w as usize, kh, oh) * cover(p % w as usize, kw, ow)
            }
            Geo::MaxPool { h, w, .. } => {
                // once, by the window it is in (the last row and column of an odd side: by none)
                let (oh, ow) = self.out_positions();
                let p = i % (h * w) as usize;
                (p / (w as usize) < 2 * oh && p % (w as usize) < 2 * ow) as u32
            }
        }
    }

    /// The geometry is one a layer of these sizes can have.
    fn validate_geo(&self, layer: usize) -> Result<(), SpecError> {
        let bad = |what: &str| Err(SpecError::Shape(format!("layer {layer}: {what}")));
        match self.geo {
            Geo::Dense => Ok(()),
            Geo::Conv { h, w, c, kh, kw, stride, depthwise, pad } => {
                // (a padding below the size of the window: every window has a position inside the image)
                if h == 0 || w == 0 || c == 0 || kh == 0 || kw == 0 || stride == 0 || pad >= kh || pad >= kw || kh > h + 2 * pad || kw > w + 2 * pad || h > MAX_SIDE || w > MAX_SIDE || c as usize > MAX_K
                {
                    return bad("a convolution needs a feature map, a window inside the padded map, a padding smaller than the window and a stride, each within the limits");
                }
                let (oh, ow) = self.out_positions();
                if self.m == 0 || self.m % (oh * ow) != 0 {
                    return bad("the rows of a convolution are images * output positions");
                }
                if depthwise && (self.n != c as usize || self.k != (kh * kw) as usize) || !depthwise && self.k != (c * kh * kw) as usize {
                    return bad("the features of a convolution do not follow from its geometry");
                }
                // (a skip connection adds the output of an earlier layer with the same rows and channels: `validate`)
                Ok(())
            }
            Geo::MaxPool { h, w, c } => {
                if h < 2 || w < 2 || c == 0 || h > MAX_SIDE || w > MAX_SIDE || self.k != 4 || self.n != c as usize {
                    return bad("a max pooling reads 2 x 2 windows of a feature map and keeps its channels");
                }
                let (oh, ow) = self.out_positions();
                if self.m == 0 || self.m % (oh * ow) != 0 {
                    return bad("the rows of a max pooling are images * output positions");
                }
                if self.bias || self.skip_from.is_some() || self.act != Activation::None || self.kw != 0 || self.ko != 0 {
                    return bad("a max pooling has no weights, no bias, no skip connection and no activation, and changes no scale (kw = ko = 0)");
                }
                Ok(())
            }
            Geo::Flat { h, w, c } => {
                if h == 0 || w == 0 || c == 0 || h > MAX_SIDE || w > MAX_SIDE || (h as usize * w as usize).checked_mul(c as usize) != Some(self.k) {
                    return bad("the input features of a layer on a feature map are its positions times its channels");
                }
                if self.skip_from.is_some() {
                    return bad("a layer on a feature map has no skip connection");
                }
                Ok(())
            }
        }
    }

    pub fn validate(&self, layer: usize) -> Result<(), SpecError> {
        if self.m == 0 || self.k == 0 || self.n == 0 {
            return Err(SpecError::Shape(format!("layer {layer}: empty shape")));
        }
        // the exponent of an all-zero input tensor: the bits of the activations, or (only for a layer with a bias) at most
        // ZERO_EXPONENT_SPAN below them
        let top = self.bits as i64;
        if self.zin as i64 > top || (self.zin as i64) < top - ZERO_EXPONENT_SPAN as i64 || (!self.bias && self.zin as i64 != top) {
            return Err(SpecError::Shape(format!("layer {layer}: {} is not an exponent of an all-zero input tensor", self.zin)));
        }
        // (the weights have a limit of their own where the commitment holds them quantized)
        let max_weights = if self.wq { MAX_QUANTIZED_WEIGHTS } else { MAX_TENSOR_ELEMENTS };
        for (a, b, max) in [(self.m, self.k, MAX_TENSOR_ELEMENTS), (self.k, self.n, max_weights), (self.m, self.n, MAX_TENSOR_ELEMENTS)] {
            if a.checked_mul(b).is_none_or(|e| e > max) {
                return Err(SpecError::Shape(format!("layer {layer}: a tensor has more than {max} elements")));
            }
        }
        if self.ko >= 41 && self.ko != 127 {
            return Err(SpecError::Ko { layer, ko: self.ko }); // "all zero" has one spelling
        }
        if self.bits != BITS_NARROW && self.bits != BITS_WIDE {
            return Err(SpecError::Shape(format!("layer {layer}: the activations have {BITS_NARROW} or {BITS_WIDE} bits of magnitude, not {}", self.bits)));
        }
        if self.k > if self.wide() { MAX_K_WIDE } else { MAX_K } {
            return Err(SpecError::TooLarge { layer, k: self.k });
        }
        // (a layer that adds a skip connection: the bounds of the accumulator have room for the added activations up to here)
        if self.skip_from.is_some() && self.k > MAX_K_SKIP {
            return Err(SpecError::Shape(format!("layer {layer}: a layer with a skip connection has at most {MAX_K_SKIP} input features, not {}", self.k)));
        }
        self.validate_geo(layer)?;
        let (rows_in, cols_in) = self.input_dims();
        if rows_in.checked_mul(cols_in).is_none_or(|e| e > MAX_TENSOR_ELEMENTS) {
            return Err(SpecError::Shape(format!("layer {layer}: a tensor has more than {MAX_TENSOR_ELEMENTS} elements")));
        }
        self.act.validate().map_err(|e| SpecError::Shape(format!("layer {layer}: {e}")))?;
        if self.act == Activation::Softmax && self.n > MAX_SOFTMAX_FEATURES {
            return Err(SpecError::Shape(format!("layer {layer}: a softmax layer has at most {MAX_SOFTMAX_FEATURES} output features")));
        }
        for (what, k) in [("kw", self.kw), ("kx", self.kx)] {
            // -122 is the exponent of the largest finite f32 (127 * 2^-122 < f32::MAX < 127 * 2^-121); the shift of every float then stays in the range the
            // constraints check (`diff = raw - 25 <= 254`)
            if !(-122..=127).contains(&k) {
                return Err(SpecError::Shape(format!("layer {layer}: the quantization exponent {what} = {k} is not supported")));
            }
        }
        match self.mode() {
            Mode::Right(s) if s > if self.wide() { MAX_SHIFT_WIDE } else { MAX_SHIFT } => Err(SpecError::Ko { layer, ko: self.ko }),
            Mode::Left(k) if k >= self.bits => Err(SpecError::Ko { layer, ko: self.ko }),
            _ => Ok(()),
        }
    }
}

/// [`validate`] for an execution that is not yet a statement about one of the two commitments of its model (a witness as it
/// is built): the weights may have the size that the commitment of the quantized weights allows ([`MAX_QUANTIZED_WEIGHTS`]). The
/// statement itself is validated when it is proven ([`validate`]: a witness about the float commitment has the smaller limit).
pub fn validate_execution(specs: &[LayerSpec]) -> Result<(), SpecError> {
    validate(&specs.iter().map(|s| LayerSpec { wq: true, ..*s }).collect::<Vec<_>>())
}

/// Checks every layer and that the layers chain.
pub fn validate(specs: &[LayerSpec]) -> Result<(), SpecError> {
    if specs.is_empty() || specs.len() > MAX_LAYERS {
        return Err(SpecError::Shape(format!("the number of layers must be in 1..={MAX_LAYERS}")));
    }
    for (l, s) in specs.iter().enumerate() {
        s.validate(l)?;
        if s.kx != specs[0].kx {
            return Err(SpecError::Shape(format!("layer {l}: kx differs from layer 0")));
        }
        if s.bits != specs[0].bits {
            return Err(SpecError::Shape(format!("layer {l}: the width of the activations differs from layer 0")));
        }
        if s.wq != specs[0].wq {
            return Err(SpecError::Shape(format!("layer {l}: the weights are committed in another way than those of layer 0 (quantized, or as floats)")));
        }
        // the tensor the layer reads is the output of the layer in front, or of the earlier layer it names: `[m, n]` of that layer
        if let Some(from) = s.input_from {
            if from < 0 || from as usize + 1 >= l {
                return Err(SpecError::Shape(format!("layer {l}: it reads the output of an earlier layer that is not the one in front of it, not of {from}")));
            }
        }
        let src = source(specs, l);
        if src >= 0 && (specs[src as usize].m, specs[src as usize].n) != s.input_dims() {
            return Err(SpecError::Chain { layer: l });
        }
        // (a requantization counts the reads of at most two layers with a geometry)
        if specs.iter().enumerate().filter(|(r, t)| *r > l && source(specs, *r) == l as i32 && t.geo != Geo::Dense).count() > 2 {
            return Err(SpecError::Shape(format!("layer {l}: more than two convolutions, poolings or layers on a feature map read its output")));
        }
        if l > 0 && s.geo != Geo::Dense {
            // (what such a layer reads is yielded with a multiplicity per element by a requantization or a max pooling, which
            // also counts the layers that add the tensor through a skip connection; a softmax yields every element as often)
            if src >= 0 && specs[src as usize].act == Activation::Softmax {
                return Err(SpecError::Shape(format!("layer {l}: a convolution or a layer on a feature map cannot follow a softmax")));
            }
        }
        if s.geo != Geo::Dense && specs.iter().any(|t| t.skip_from == Some(-1)) && l == 0 {
            return Err(SpecError::Shape("a network that starts with a convolution has no skip connection from its input".into()));
        }
        // a skip connection: an earlier layer (or the input) with as many features as this layer has outputs
        if let Some(src) = s.skip_from {
            if src < -1 || src >= l as i32 {
                return Err(SpecError::Shape(format!("layer {l}: its skip connection must come from an earlier layer (or -1, the input), not {src}")));
            }
            // (element (i, j) of the source is added to accumulator (i, j): the same rows, the output positions of every image for
            // a convolution, and the same columns)
            let (rows, width) = if src < 0 { specs[0].input_dims() } else { (specs[src as usize].m, specs[src as usize].n) };
            if width != s.n {
                return Err(SpecError::Shape(format!("layer {l}: its skip connection adds {width} features to {} outputs", s.n)));
            }
            if rows != s.m {
                return Err(SpecError::Shape(format!("layer {l}: its skip connection adds a tensor of {rows} rows to {} rows of accumulators", s.m)));
            }
        }
    }
    Ok(())
}

/// Per layer `(e, e_out)`: the exponent of its requantized values (`e_in + kw + ko`, a value `r` stands for `r * 2^-e`; it selects the table of a
/// table activation) and the exponent of its output, which is the `e_in` of the next layer (`kx` for layer 0). `e_out` is `e`, or 7 after a sigmoid
/// a tanh or a softmax (10 with 10-bit activations). The sums cannot overflow (at most [`MAX_LAYERS`] layers of exponents that [`validate`] bounds; `i64` holds any `i32` chain).
pub fn exponents(specs: &[LayerSpec]) -> Vec<(i64, i64)> {
    let mut all: Vec<(i64, i64)> = Vec::with_capacity(specs.len());
    for (l, s) in specs.iter().enumerate() {
        // the exponent of what the layer reads: of the input of the network, or of the output of its source (the layer in front,
        // or the earlier one it names; an index that is not an earlier layer is refused by `validate`: the input stands in)
        let src = source(specs, l);
        let e_in = if src < 0 || src as usize >= l { specs.first().map_or(0, input_exponent) } else { all[src as usize].1 };
        let e = layer_exponent(e_in, s.kw, s.ko, s.bits);
        // an all-zero tensor of activations (zero accumulators, an activation that keeps a zero) has the exponent the next layer
        // gives it (the bits of the activations behind the last layer: it is the output of the network then)
        let zero = s.ko >= 127 && s.act.keeps_zero();
        let e_out = if zero { specs.get(l + 1).map_or(s.bits as i64, |n| n.zin as i64) } else { s.act.output_exponent_bits(e, s.bits) };
        all.push((e, e_out));
    }
    all
}

/// The exponent of a power-of-two float (`scaler_out` of the device).
pub fn exponent_of(scaler: f32) -> Option<i32> {
    let bits = scaler.to_bits();
    if bits >> 31 != 0 || bits & 0x007f_ffff != 0 || bits >> 23 == 0 || bits >> 23 == 0xff {
        return None;
    }
    Some((bits >> 23) as i32 - 127)
}

/// The exponent `k` of the PoT quantization of floats: the largest `k` with `absmax * 2^k <= 127` (at most 127). Exact: scaling by a power of two is
/// exact in f64.
pub fn pot_exponent(absmax: f32) -> i32 {
    pot_exponent_for(absmax, QMAX)
}

/// [`pot_exponent`] for values up to `qmax` in magnitude (127, or 1023 for the input of a network with wide activations).
pub fn pot_exponent_for(absmax: f32, qmax: i32) -> i32 {
    if absmax == 0.0 {
        return 127;
    }
    let (a, q) = (absmax as f64, qmax as f64);
    let mut k = (q / a).log2().floor() as i32;
    while a * 2f64.powi(k + 1) <= q {
        k += 1;
    }
    while a * 2f64.powi(k) > q {
        k -= 1;
    }
    k.min(127)
}

/// The requantization of one accumulator, as the device does it (before the ReLU is applied: see [`activate`]).
pub fn requant(acc: i32, mode: Mode) -> i32 {
    match mode {
        Mode::Zero => 0,
        Mode::Left(ko) => acc << ko,
        Mode::Right(sh) => {
            let mag = acc.unsigned_abs() as i64;
            let q = (mag + (1i64 << (sh - 1)) - 1 + ((mag >> sh) & 1)) >> sh;
            if acc < 0 { -(q as i32) } else { q as i32 }
        }
    }
}

/// The requantized value of a layer for the accumulator `acc`: the ReLU (if the layer has one), then the requantization. This is the output of the
/// layer unless it has a table activation, which is then applied to it ([`Activation::apply`]).
pub fn activate(acc: i32, spec: &LayerSpec) -> i32 {
    let a = if spec.relu() { acc.max(0) } else { acc };
    requant(a, spec.mode())
}

/// The accumulator exponent `ko` the device chooses for these accumulators: the largest with `max|acc| * 2^ko <= 127`.
pub fn choose_ko(accs: &[i32]) -> i32 {
    choose_ko_for(accs, BITS_NARROW)
}

/// [`choose_ko`] for activations of `bits` bits of magnitude: the largest `ko` with `max|acc| * 2^ko <= 2^bits - 1`.
pub fn choose_ko_for(accs: &[i32], bits: u32) -> i32 {
    let amax = accs.iter().map(|a| a.unsigned_abs() as i64).max().unwrap_or(0);
    if amax == 0 {
        return 127;
    }
    let t = 64 - amax.leading_zeros() as i32;
    let mut ko = bits as i32 - t;
    if ko < 0 && amax > (((1i64 << bits) - 1) << -ko) {
        ko -= 1;
    }
    ko
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponent_of_powers_of_two() {
        assert_eq!(exponent_of(1.0), Some(0));
        assert_eq!(exponent_of(0.125), Some(-3));
        assert_eq!(exponent_of(64.0), Some(6));
        assert_eq!(exponent_of(2f32.powi(127)), Some(127));
        assert_eq!(exponent_of(3.0), None);
        assert_eq!(exponent_of(-1.0), None);
        assert_eq!(exponent_of(0.0), None);
    }

    #[test]
    fn pot_exponent_is_the_largest_that_fits() {
        assert_eq!(pot_exponent(1.0), 6);
        assert_eq!(pot_exponent(127.0), 0);
        assert_eq!(pot_exponent(128.0), -1);
        assert_eq!(pot_exponent(0.0), 127);
        assert_eq!(pot_exponent(0.5), 7);
        for a in [0.001f32, 0.3, 1.7, 63.9, 64.0, 100.0, 12345.0] {
            let k = pot_exponent(a);
            assert!(a as f64 * 2f64.powi(k) <= 127.0 && a as f64 * 2f64.powi(k + 1) > 127.0, "{a}: {k}");
        }
    }

    #[test]
    fn requant_rounds_half_to_even() {
        let m = Mode::Right(2);
        assert_eq!([0, 1, 2, 3, 4, 5, 6].map(|a| requant(a, m)), [0, 0, 0, 1, 1, 1, 2]);
        assert_eq!(requant(-6, m), -2);
        assert_eq!(requant(-2, m), 0);
        assert_eq!(requant(-3, m), -1);
        assert_eq!(requant(5, Mode::Left(2)), 20);
    }

    #[test]
    fn chosen_ko_is_the_largest_that_fits() {
        for amax in [1, 2, 63, 64, 126, 127, 128, 200, 1000, 12345, 16_000_000] {
            let ko = choose_ko(&[amax, -amax / 2]);
            let fits = |k: i32| if k >= 0 { (amax as i64) << k <= 127 } else { amax as i64 <= 127i64 << -k };
            assert!(fits(ko), "amax {amax}: ko {ko} does not fit");
            assert!(!fits(ko + 1), "amax {amax}: ko {ko} is not the largest");
            let spec = LayerSpec { m: 1, k: 1, n: 1, act: Activation::None, ko, kw: 0, kx: 0, bits: 7, bias: false, skip_from: Option::None, input_from: Option::None, zin: 7, geo: Default::default(), wq: false };
            assert!(amax as u32 >= spec.hit_threshold(), "amax {amax} ko {ko} threshold {}", spec.hit_threshold());
        }
        assert_eq!(choose_ko(&[0, 0]), 127);
    }
}

#[cfg(test)]
mod activation_tests {
    use super::*;

    #[test]
    fn exponents_follow_the_layers() {
        let spec = |act, ko, kw| LayerSpec { m: 1, k: 1, n: 1, act, ko, kw, kx: 5, bits: 7, bias: false, skip_from: Option::None, input_from: Option::None, zin: 7, geo: Default::default(), wq: false };
        let specs = [spec(Activation::Relu, -8, 6), spec(Activation::Tanh, -9, 7), spec(Activation::Swish, -7, 6), spec(Activation::None, 127, 127)];
        // (the last layer has zero accumulators: an all-zero tensor of activations, which has the nominal exponent, the 7 bits)
        assert_eq!(exponents(&specs), vec![(3, 3), (1, 7), (6, 6), (7, 7)]);
        assert_eq!(acc_exponent(&specs, 3), 6, "all-zero weights count as the exponent 0: the accumulator keeps the exponent of its input");
        assert_eq!((chain_exponent(126), chain_exponent(127), chain_exponent(200), chain_exponent(-122)), (126, 0, 0, -122));
        assert_eq!((input_exponent(&specs[0]), input_exponent(&LayerSpec { kx: 127, ..specs[0] }), input_exponent(&LayerSpec { kx: 127, zin: 3, ..specs[0] })), (5, 7, 3));
        // the exponent an all-zero input tensor counts as: the bits, or the largest below them at which the largest bias fits
        assert_eq!((zero_input_exponent(&[], 6, 7), zero_input_exponent(&[0.5, -250.0], 6, 7), zero_input_exponent(&[0.5, -250.0], 6, 10)), (7, 7, 9));
        assert_eq!((zero_input_exponent(&[1.0e6], 7, 7), zero_input_exponent(&[1.0e6], 7, 10), zero_input_exponent(&[0.0], 7, 10)), (-4, -4, 10));
        assert_eq!(zero_input_exponent(&[f32::MAX], 0, 7), 7 - ZERO_EXPONENT_SPAN, "a bias that fits nowhere: the lowest exponent (and the run is refused)");
        // (the largest magnitude decides: RNE(250 * 2^(9 + 6)) = 8,192,000 < 2^23 <= RNE(250 * 2^16))
        assert_eq!((quantize_float_bits(250.0f32.to_bits(), 15), quantize_float_bits(250.0f32.to_bits(), 16)), (Some(8_192_000), Option::None));
        assert_eq!((layer_exponent(5, 6, -8, 7), layer_exponent(5, 6, 127, 7), layer_exponent(5, 127, 127, 10), layer_exponent(5, 127, -2, 10)), (3, 7, 10, 3));
        // an all-zero input: as if it were an ordinary input of the range [-1, 1), the nominal exponent 7 (10 with 10-bit activations)
        let zero_x = [LayerSpec { kx: 127, ..spec(Activation::Relu, -8, 6) }];
        assert_eq!((acc_exponent(&zero_x, 0), exponents(&zero_x)), (13, vec![(5, 5)]));
        let zero_wide = [LayerSpec { kx: 127, bits: 10, zin: 10, ..spec(Activation::Relu, -8, 6) }];
        assert_eq!((acc_exponent(&zero_wide, 0), exponents(&zero_wide)), (16, vec![(8, 8)]));
    }

    #[test]
    fn activations_compare_by_bits_and_validate() {
        assert_eq!(Activation::LeakyRelu(0.1), Activation::LeakyRelu(0.1));
        assert_ne!(Activation::LeakyRelu(0.1), Activation::LeakyRelu(f32::from_bits(0.1f32.to_bits() + 1)));
        assert_ne!(Activation::LeakyRelu(0.0), Activation::LeakyRelu(-0.0));
        assert_ne!(Activation::LeakyRelu(0.0), Activation::Relu);
        for bad in [-0.5f32, 1.5, f32::NAN, f32::INFINITY, -0.0] {
            assert!(Activation::LeakyRelu(bad).validate().is_err(), "{bad}");
        }
        assert!(Activation::LeakyRelu(1.0).validate().is_ok() && Activation::LeakyRelu(0.0).validate().is_ok());
        let spec = LayerSpec { m: 1, k: 1, n: 1, act: Activation::LeakyRelu(2.0), ko: -1, kw: 0, kx: 0, bits: 7, bias: false, skip_from: Option::None, input_from: Option::None, zin: 7, geo: Default::default(), wq: false };
        assert!(spec.validate(0).is_err());
        assert_eq!(serde_json::to_string(&Activation::LeakyRelu(0.25)).unwrap(), r#"{"leaky_relu":0.25}"#);
        assert_eq!(serde_json::from_str::<Activation>(r#""gelu""#).unwrap(), Activation::Gelu);
    }
}
