//! The public description of a quantized network (the statement a proof is about) and the CPU reference of its integer arithmetic.
//!
//! A layer is `acc = q_x @ q_w` (int32, exact), then `out = relu?(requant(acc))` or, for a table activation, `out = T[requant(acc)]` (see
//! [`super::act`]), and `out` is the `q_x` of the next layer. The requantization is the
//! one of the device: `out = round_half_even(acc / 2^shift)` (or `acc * 2^ko` when `ko >= 0`) with `ko` chosen as the largest exponent for which
//! `max|acc| * 2^ko <= 127`. `ko` is the exponent of `scaler_out` of the device trace.

use serde::{Deserialize, Serialize};

/// Largest `|q|` of an int8 value of the PoT quantization.
pub const QMAX: i32 = 127;
/// Bits of a range-check limb: limbs are looked up in the table `0 ..= 254`, so `value = sum limb_i * 128^i` with `limb_i` in `[0, 254]`.
pub const LIMB_BITS: u32 = 7;
pub const LIMB_BASE: u32 = 1 << LIMB_BITS;
/// Limbs of a non-negative accumulator-sized value (`< 2^28`).
pub const ACC_LIMBS: usize = 4;
/// `127 * 127 * K < 2^28` keeps every accumulator-sized value inside the limbs (and far below the M31 modulus).
pub const MAX_K: usize = 8192;
/// Largest right shift of the requantization. `max|acc| <= 127 * 127 * MAX_K < 127 * 2^20`, so no honest layer needs more, and `254 * 2^20` fits the
/// four limbs of the bound check (`< 2^29`) with no wrap-around in M31.
pub const MAX_SHIFT: u32 = 20;
/// Limits that keep a verifier's work and memory bounded by the statement it is given.
///
/// `MAX_LAYERS` is the depth the device runs (`max_layers` of tt-zkml-core, set by the run-time arguments of its kernels). Nothing in the
/// constraints depends on the number: the LogUp counts are bounded by `check_lookup_budget` (rows, whatever the number of layers), the tags of
/// the tensor relation are distinct for every layer up to it (`4 * l + 3 < 2^20`, the float counters `2^20 + tensor`, the pre-activations
/// `2^21 + l`), a leaky ReLU's table id is `16 + l`, and the sums of exponents are in `i64`. It was 64 until 2026-12-04, then 584.
pub const MAX_LAYERS: usize = 1024;
pub const MAX_TENSOR_ELEMENTS: usize = 1 << 24;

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
}

/// The largest number of output features of a softmax layer: the sum of a row, at most `1024 * 4096 = 2^22`, keeps every product of the division
/// constraint below the modulus.
pub const MAX_SOFTMAX_FEATURES: usize = 1024;
// The exact condition (audit round 6): with S <= MAX_SOFTMAX_FEATURES * 4096 the division `256 E + S = 2 S q + rem`, q in [-127, 128], holds in the
// integers as long as 257 * S stays below the modulus (S < 8,355,968, i.e. 2039 features). 2048 features, or a table scale of 2^13, would be
// silently unsound; this assertion fails first.
const _: () = assert!(257 * (MAX_SOFTMAX_FEATURES as u64) * (1u64 << super::act::tables::SOFTMAX_BITS) < (1u64 << 31) - 1);

/// Two activations are the same if they are the same function bit for bit (the slope is compared by its bits).
impl PartialEq for Activation {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id() && self.slope().to_bits() == other.slope().to_bits()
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
        }
    }

    /// The slope of a leaky ReLU (0 for the others).
    pub fn slope(&self) -> f32 {
        if let Activation::LeakyRelu(s) = self { *s } else { 0.0 }
    }

    pub fn validate(&self) -> Result<(), String> {
        match self {
            // (`-0.0` is refused: it would be a second spelling of the slope 0, with another model id)
            Activation::LeakyRelu(s) if !(*s >= 0.0 && *s <= 1.0) || s.is_sign_negative() => Err(format!("the slope of a leaky ReLU must be in [0, 1], not {s}")),
            _ => Ok(()),
        }
    }
}

/// A layer of the statement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerSpec {
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub act: Activation,
    /// The exponent of `scaler_out`: `out` is `acc * 2^ko` rounded. `ko >= 41` stands for "all accumulators are zero" (the device writes 127).
    pub ko: i32,
    /// The exponent of `scaler_w`: `q_w = round_half_even(w * 2^kw)`. `kw >= 127` stands for "all weights are zero".
    pub kw: i32,
    /// The exponent of `scaler_x`, the quantization of the network input (every layer carries the same value; only layer 0's input is quantized from
    /// floats). `kx >= 127` stands for "the input is all zero".
    pub kx: i32,
}

/// How the requantization of a layer is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// `max|acc| = 0`: every accumulator and output is zero.
    Zero,
    /// `out = acc * 2^ko`, `ko` in `0 ..= 6`.
    Left(u32),
    /// `out = round_half_even(acc / 2^shift)`, `shift` in `1 ..= MAX_SHIFT`.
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
            SpecError::TooLarge { layer, k } => write!(f, "layer {layer}: K = {k} exceeds {MAX_K}"),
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

    pub fn mode(&self) -> Mode {
        match self.ko {
            ko if ko >= 41 => Mode::Zero,
            ko if ko >= 0 => Mode::Left(ko as u32),
            ko => Mode::Right(ko.unsigned_abs()), // no overflow for i32::MIN; validate refuses shifts above MAX_SHIFT
        }
    }

    /// Smallest `|acc|` for which `ko` is the largest allowed exponent: `|acc| * 2^(ko + 1) > 127`. The layer must have one such accumulator.
    pub fn hit_threshold(&self) -> u32 {
        let s = self.ko + 1;
        if s >= 0 { (QMAX as u32 >> s.min(31)) + 1 } else { ((QMAX as u32) << (-s)) + 1 }
    }

    pub fn matmul_rows(&self) -> usize {
        self.m * self.n
    }

    pub fn validate(&self, layer: usize) -> Result<(), SpecError> {
        if self.m == 0 || self.k == 0 || self.n == 0 {
            return Err(SpecError::Shape(format!("layer {layer}: empty shape")));
        }
        for (a, b) in [(self.m, self.k), (self.k, self.n), (self.m, self.n)] {
            if a.checked_mul(b).is_none_or(|e| e > MAX_TENSOR_ELEMENTS) {
                return Err(SpecError::Shape(format!("layer {layer}: a tensor has more than {MAX_TENSOR_ELEMENTS} elements")));
            }
        }
        if self.ko >= 41 && self.ko != 127 {
            return Err(SpecError::Ko { layer, ko: self.ko }); // "all zero" has one spelling
        }
        if self.k > MAX_K {
            return Err(SpecError::TooLarge { layer, k: self.k });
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
            Mode::Right(s) if s > MAX_SHIFT => Err(SpecError::Ko { layer, ko: self.ko }),
            Mode::Left(k) if k > 6 => Err(SpecError::Ko { layer, ko: self.ko }),
            _ => Ok(()),
        }
    }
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
        if l > 0 && (specs[l - 1].n != s.k || specs[l - 1].m != s.m) {
            return Err(SpecError::Chain { layer: l });
        }
    }
    Ok(())
}

/// Per layer `(e, e_out)`: the exponent of its requantized values (`e_in + kw + ko`, a value `r` stands for `r * 2^-e`; it selects the table of a
/// table activation) and the exponent of its output, which is the `e_in` of the next layer (`kx` for layer 0). `e_out` is `e`, or 7 after a sigmoid
/// a tanh or a softmax. The sums cannot overflow (at most [`MAX_LAYERS`] layers of exponents that [`validate`] bounds; `i64` holds any `i32` chain).
pub fn exponents(specs: &[LayerSpec]) -> Vec<(i64, i64)> {
    let mut e_in = specs.first().map_or(0, |s| s.kx as i64);
    specs
        .iter()
        .map(|s| {
            let e = e_in + s.kw as i64 + s.ko as i64;
            e_in = s.act.output_exponent(e);
            (e, e_in)
        })
        .collect()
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
    if absmax == 0.0 {
        return 127;
    }
    let a = absmax as f64;
    let mut k = (127.0 / a).log2().floor() as i32;
    while a * 2f64.powi(k + 1) <= 127.0 {
        k += 1;
    }
    while a * 2f64.powi(k) > 127.0 {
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
    let amax = accs.iter().map(|a| a.unsigned_abs() as i64).max().unwrap_or(0);
    if amax == 0 {
        return 127;
    }
    let t = 64 - amax.leading_zeros() as i32;
    let mut ko = 7 - t;
    if ko < 0 && amax > (127i64 << -ko) {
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
            let spec = LayerSpec { m: 1, k: 1, n: 1, act: Activation::None, ko, kw: 0, kx: 0 };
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
        let spec = |act, ko, kw| LayerSpec { m: 1, k: 1, n: 1, act, ko, kw, kx: 5 };
        let specs = [spec(Activation::Relu, -8, 6), spec(Activation::Tanh, -9, 7), spec(Activation::Swish, -7, 6), spec(Activation::None, 127, 127)];
        assert_eq!(exponents(&specs), vec![(3, 3), (1, 7), (6, 6), (260, 260)]);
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
        let spec = LayerSpec { m: 1, k: 1, n: 1, act: Activation::LeakyRelu(2.0), ko: -1, kw: 0, kx: 0 };
        assert!(spec.validate(0).is_err());
        assert_eq!(serde_json::to_string(&Activation::LeakyRelu(0.25)).unwrap(), r#"{"leaky_relu":0.25}"#);
        assert_eq!(serde_json::from_str::<Activation>(r#""gelu""#).unwrap(), Activation::Gelu);
    }
}
