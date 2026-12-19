//! The components of the AIR: what each one is, its preprocessed columns, its lookups and its constraints.

use itertools::Itertools;
use num_traits::{One, Zero};
use stwo::core::fields::FieldExpOps;
use stwo::core::fields::m31::BaseField;
use stwo::core::fields::qm31::SecureField;
use stwo_constraint_framework::preprocessed_columns::PreProcessedColumnId;
use stwo_constraint_framework::{EvalAtRow, FrameworkEval, RelationEntry, relation};

use super::act::table_len;
use super::spec::{Geo, ACC_LIMBS, Activation, LIMB_BASE, LayerSpec, MAX_SKIP_ROUND, MAX_SKIP_SHIFT, Mode, acc_exponent, exponents, skip_shift};
use crate::witness::float_parts;

relation!(RangeLookup, 2);
relation!(TensorLookup, 4);
relation!(FloatLookup, 6);
relation!(Pow2Lookup, 2);
relation!(ActLookup, 4);
// the randomized product check: the handed-over combinations `(2 * layer, t)` (the bias: `(2 * layer + 1, 0)`), and the
// coefficients `1 / (j - zeta)` of the output columns
relation!(ULookup, 2);
relation!(CoefLookup, 1);

/// The LogUp relations: the range table, the quantized tensors `(tag, i, j, value)`, the public float tensors `(tag, i, j, s, m, e')` and the table of
/// powers of two `(shift, 2^shift)`, and the tables of the table activations `(table, exponent index, r, T[r])`.
#[derive(Clone)]
pub struct Lookups {
    pub range: RangeLookup,
    pub tensor: TensorLookup,
    pub float: FloatLookup,
    pub pow2: Pow2Lookup,
    pub act: ActLookup,
    pub u: ULookup,
}

/// The random values of the randomized product check ([`Kind::Dot`]), drawn after the trace is committed and before the
/// elements of the lookups.
///
/// The check of a layer `acc = x @ w + b`: with coefficients `c_j` for the output columns, `u_t = sum_j c_j w[t][j]` and
/// `beta = sum_j c_j b_j`, every row (output position) shows `sum_t x_t u_t + beta = sum_j c_j acc_j`. If that holds for random
/// `c_j`, every `acc_j` is the dot product modulo p (and the bounds of the integers make it the integer, as before).
/// `c_j = 1 / (j - zeta)` for one random `zeta` (a sum `sum_j d_j / (j - zeta)` with distinct poles vanishes for a random
/// `zeta` only if every `d_j` is 0); the form lets the bias rows, one per `j`, add up `beta` as a sum of fractions.
/// The prover sends the `u_t` and `beta` of every layer (`claims`) after `zeta`; they are tied to the committed weights and
/// biases by fractions whose random elements are drawn after the claims (`Use::U`, `Use::BiasCoef`, [`public_sum`]).
#[derive(Clone)]
pub struct Rand {
    pub coef: CoefLookup,
    /// `c_j` for every output column of the widest layer.
    pub c: std::sync::Arc<Vec<SecureField>>,
    /// Per layer: `u_0 .. u_{k-1}`, then `beta` if the layer has a bias; empty for a layer without the check.
    pub claims: std::sync::Arc<Vec<Vec<SecureField>>>,
}

impl Rand {
    /// The number of claimed values of a layer.
    pub fn claims_of(spec: &LayerSpec) -> usize {
        if spec.randomized() { spec.k + spec.bias as usize } else { 0 }
    }

    fn with(coef: CoefLookup, specs: &[LayerSpec]) -> Self {
        let n = specs.iter().filter(|s| s.randomized()).map(|s| s.n).max().unwrap_or(0);
        // c_j = 1 / (j - zeta): the inverse of the relation's combination of the tuple (j)
        let mut c: Vec<SecureField> = (0..n).map(|j| coef.0.combine::<BaseField, SecureField>(&[BaseField::from(j as u32)])).collect();
        // (a dummy relation, or a zeta that is one of the indices: no inverse; the placeholder 0 then, which is a valid, weak, coefficient)
        c.iter_mut().for_each(|v| *v = if v.is_zero() { SecureField::zero() } else { v.inverse() });
        let claims = specs.iter().map(|s| vec![SecureField::zero(); Self::claims_of(s)]).collect();
        Self { coef, c: std::sync::Arc::new(c), claims: std::sync::Arc::new(claims) }
    }

    /// Draws `zeta`. The claims are zero until [`Rand::with_claims`].
    pub fn draw(channel: &mut impl stwo::core::channel::Channel, specs: &[LayerSpec]) -> Self {
        Self::with(CoefLookup::draw(channel), specs)
    }

    /// Placeholder values: the structure of the components does not depend on them.
    pub fn dummy(specs: &[LayerSpec]) -> Self {
        Self::with(CoefLookup::dummy(), specs)
    }

    pub(super) fn coef_elements(&self) -> &stwo_constraint_framework::logup::LookupElements<1> {
        &self.coef.0
    }

    pub fn with_claims(mut self, claims: Vec<Vec<SecureField>>) -> Self {
        self.claims = std::sync::Arc::new(claims);
        self
    }
}

impl Lookups {
    pub fn draw(channel: &mut impl stwo::core::channel::Channel) -> Self {
        Self {
            range: RangeLookup::draw(channel),
            tensor: TensorLookup::draw(channel),
            float: FloatLookup::draw(channel),
            pow2: Pow2Lookup::draw(channel),
            act: ActLookup::draw(channel),
            u: ULookup::draw(channel),
        }
    }

    pub(super) fn range_elements(&self) -> &stwo_constraint_framework::logup::LookupElements<2> {
        &self.range.0
    }

    pub(super) fn tensor_elements(&self) -> &stwo_constraint_framework::logup::LookupElements<4> {
        &self.tensor.0
    }

    pub(super) fn float_elements(&self) -> &stwo_constraint_framework::logup::LookupElements<6> {
        &self.float.0
    }

    pub(super) fn pow2_elements(&self) -> &stwo_constraint_framework::logup::LookupElements<2> {
        &self.pow2.0
    }

    pub(super) fn act_elements(&self) -> &stwo_constraint_framework::logup::LookupElements<4> {
        &self.act.0
    }

    pub(super) fn u_elements(&self) -> &stwo_constraint_framework::logup::LookupElements<2> {
        &self.u.0
    }

    /// Placeholder elements: the structure of the components does not depend on them.
    pub fn dummy() -> Self {
        Self { range: RangeLookup::dummy(), tensor: TensorLookup::dummy(), float: FloatLookup::dummy(), pow2: Pow2Lookup::dummy(), act: ActLookup::dummy(), u: ULookup::dummy() }
    }
}

/// The commitment tree of the constants of the statement (index columns, `real` flags, multiplicities, the tables): the verifier recomputes its root
/// from the shapes alone. Tree 0 (stwo's "preprocessed" tree) holds the committed model instead: its root is the model commitment the verifier is
/// given, so the verifier needs no weights. Trees 1 and 2 are the trace and the LogUp interaction trace.
pub const CONSTANTS_TREE: usize = 3;

/// stwo's SIMD backend works on 16 lanes: a trace has at least 2^4 rows.
pub const MIN_LOG_SIZE: u32 = 4;
/// The range table has 256 rows: `0 ..= 254` and `254` once more.
pub const TABLE_LOG_SIZE: u32 = 8;
pub(super) const TABLE_ROWS: usize = 1 << TABLE_LOG_SIZE;
/// The table of powers of two: shifts `1 ..= POW2_MAX_SHIFT` (the last one repeated up to 32 rows).
pub const POW2_LOG_SIZE: u32 = 5;
pub(super) const POW2_ROWS: usize = 1 << POW2_LOG_SIZE;
pub const POW2_MAX_SHIFT: u32 = 25;
/// A float whose quantization shift is above this is "tiny": it quantizes to zero.
pub(super) const HIT_MAX_SHIFT: i64 = 20;
/// Tags of the "largest float" counters in the tensor relation (one per float tensor).
pub fn tag_fhit(tensor: u32) -> u32 {
    (1 << 20) + tensor
}
pub(super) const TABLE_MAX: u32 = 254;
/// A signed value `v` in `[-127, 127]` is range checked as `v + 127` in the table.
pub(super) const OFFSET: u32 = 127;

pub fn log_rows(rows: usize) -> u32 {
    rows.next_power_of_two().ilog2().max(MIN_LOG_SIZE)
}

/// Which tensor of a layer a `Tensor` component commits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Which {
    /// The input of layer 0, `[m, k]`.
    X,
    /// The weights, `[k, n]`.
    W,
}

/// The table a requantization with a table activation looks its outputs up in: the id of the table component and the index of the table of the
/// layer's exponent in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActUse {
    pub aid: u32,
    pub eidx: u32,
}

/// The tag (in the tensor relation) of the requantized values of a softmax layer on their way from its `Requant` to its `Softmax` component.
pub fn tag_pre(layer: usize) -> u32 {
    (1 << 21) + layer as u32
}

/// The tag (in the tensor relation) of the quantized bias of a layer, on its way from its `Bias` component to the rows of its matmul.
pub fn tag_b(layer: usize) -> u32 {
    (1 << 22) + layer as u32
}
/// The dot products (with the bias) of a layer that adds a skip connection: what `Kind::Dot` yields and `Kind::SkipAdd` turns
/// into the accumulators.
pub fn tag_dot(layer: usize) -> u32 {
    (1 << 23) + layer as u32
}

/// Extra columns of a matmul row whose skip connection has a NEGATIVE shift (the source is finer than the accumulator): the row then
/// adds `ar = RNE(a / 2^s)` instead of `a * 2^d`. `a` is the activation (read from the source tensor), `ar` the column the row adds.
///
/// The rounding is the one of the requantization, on small numbers: `a = ar * 2^s + rem`, `|rem| <= 2^(s-1) - 1` (the limb pairs `v1`,
/// `v2` of `2^(s-1) - 1 +- rem`), or a tie (`e = 1`, `rem = +-2^(s-1)`) with an even `ar = 2 hf`. `ar` is in `[-Q, Q]` by the limb
/// pairs `lo = ar + Q` and `hi = Q - ar` (`Q` the largest activation), so `ar * 2^s` (`s <= 11`) is far below the modulus and the
/// equations hold in the integers; `hf + Q` is the limb pair `hp`, so `2 hf` cannot wrap either.
///
/// The columns are part of the matmul component, not a component of their own: the constants of a statement (and so a verifier's key)
/// follow from the architecture alone, and whether a shift is negative depends on the exponents of a run. A matmul row has the
/// constants the rounding needs (its indices and `real`) whatever the shift is.
#[derive(Debug, Clone)]
pub struct SrCols {
    pub ar: usize,
    pub a: usize,
    pub e: usize,
    pub hf: usize,
    pub v1: [usize; 2],
    pub v2: [usize; 2],
    pub lo: [usize; 2],
    pub hi: [usize; 2],
    pub hp: [usize; 2],
}

impl SrCols {
    /// The columns the rounding adds to a matmul row, after the column of the added value.
    pub const EXTRA: usize = 13;

    /// `ar`: the column of the value the row adds (the last column of a row without the rounding).
    pub fn at(ar: usize) -> Self {
        let f = ar + 1;
        Self { ar, a: f, e: f + 1, hf: f + 2, v1: [f + 3, f + 4], v2: [f + 5, f + 6], lo: [f + 7, f + 8], hi: [f + 9, f + 10], hp: [f + 11, f + 12] }
    }

    /// Of a matmul row of `spec` (which has a skip connection).
    pub fn of(spec: &LayerSpec) -> Self {
        Self::at(2 * spec.k + 1 + spec.bias as usize)
    }
}

/// Column indices of a bias component: one row per output feature, the bias `q = RNE(b * 2^k)` at the exponent `k` of the layer's
/// accumulator, from the committed float `(s, m, e')` of the bias.
///
/// The rounding is the one of the weights (`QCols`), without what belongs to a tensor that chooses its own scale (no largest element, no
/// upper limit of the value), and with every range by limbs, since `qa` is as large as a significand: `m = qa * 2^sh + r`, `sh = 150 - e'
/// - k` in `1 ..= 24` (or 25 for a float that rounds to 0), `|r| <= 2^(sh-1)`, a tie has an even `qa`. `qa * 2^sh` cannot reach the
/// modulus: `n2 = 2^(26 - sh)` is a row of the power-of-two table and `n2 - 1 - qa >= 0` by its limbs, so `qa * 2^sh < 2^26` (an honest
/// `qa` is at most `2^(24 - sh) + 1`). A float that would have to be shifted left (`sh < 1`: a bias of 2^23 or more at the accumulator's
/// scale) has no row: such an execution cannot be proven.
#[derive(Debug, Clone)]
pub struct BCols {
    pub q: usize,
    pub s: usize,
    pub m: usize,
    pub ep: usize,
    pub qa: usize,
    pub p2: usize,
    pub sh: usize,
    pub c: usize,
    pub diff: usize,
    pub r: usize,
    pub e: usize,
    pub sh2: usize,
    pub n2: usize,
    pub ml: Vec<usize>,
    pub qal: Vec<usize>,
    pub half: Vec<usize>,
    pub v1: Vec<usize>,
    pub v2: Vec<usize>,
    pub nowrap: Vec<usize>,
    /// `2^23 - 1 - qa >= 0`: the quantized bias is below `2^23` in magnitude, the documented limit and the device's (before 2026-12-15 a
    /// bias that rounds to exactly `2^23`, a tie at the shift 1, had a row: audit R9-B1).
    pub top: Vec<usize>,
    pub total: usize,
}

/// The largest magnitude of a quantized bias.
pub const BIAS_QMAX: u32 = (1 << 23) - 1;

impl BCols {
    pub fn new() -> Self {
        let limbs = |g: usize| (13 + g * ACC_LIMBS..13 + (g + 1) * ACC_LIMBS).collect_vec();
        Self {
            q: 0,
            s: 1,
            m: 2,
            ep: 3,
            qa: 4,
            p2: 5,
            sh: 6,
            c: 7,
            diff: 8,
            r: 9,
            e: 10,
            sh2: 11,
            n2: 12,
            ml: limbs(0),
            qal: limbs(1),
            half: limbs(2),
            v1: limbs(3),
            v2: limbs(4),
            nowrap: limbs(5),
            top: limbs(6),
            total: 13 + 7 * ACC_LIMBS,
        }
    }
}

impl Default for BCols {
    fn default() -> Self {
        Self::new()
    }
}

/// Column indices of a softmax component: one row per row of the batch, the columns of all its `n` output features side by side.
#[derive(Debug, Clone)]
pub struct SmCols {
    /// The largest requantized value of the row.
    pub mx: usize,
    /// The sum of the `E_j`.
    pub s: usize,
    pub n: usize,
    /// 10-bit activations: the limbs of the sum, `S = s[0] + 128 s[1] + 2^14 (s[2] + 128 s[3])` (see [`SmWide`]).
    pub s_limbs: Option<[usize; ACC_LIMBS]>,
    pub total: usize,
}

/// The extra columns of feature `j` of a softmax row with 10-bit activations (`out_j` in `[0, 1023]`, `q_j` up to 1024).
///
/// The ranges of `out_j` and `g_j = 1023 - out_j`, which one lookup into the range table `0 ..= 254` cannot give, by limb pairs; and the bound
/// that keeps the division `2048 E_j + S = 2 S q_j + rem_j` in the integers. With `q_j` up to 1024 and `S` up to `2^22` the product `2 S q_j`
/// can pass the modulus (with 7 bits `q_j <= 128` and it cannot), so a prover could write a quotient that is right only modulo p. With
/// `S = S_low + 2^14 S_top` from the limbs of the sum, `t_j = q_j * S_top` is range checked by its two limbs (at most 32766; the product
/// itself is below `2^25`, so the equality holds in the integers): then `2 S q_j = 2 q_j S_low + 2^15 t_j < 2^26 + 2^30`, and with
/// `rem_j < 2^29` nothing reaches the modulus. An honest row has `t_j <= 384` (`S q_j <= 1024 * 4096 + S / 2`).
#[derive(Debug, Clone)]
pub struct SmWide {
    pub out: [usize; 2],
    pub g: [usize; 2],
    pub t: [usize; 2],
}

/// The columns of feature `j` of a softmax row.
#[derive(Debug, Clone)]
pub struct SmFeature {
    /// The requantized value `r_j`, its distance to the largest `d_j = mx - r_j`, and the selector `z_j` ("this is the largest": exactly one is set).
    pub r: usize,
    pub d: usize,
    pub z: usize,
    /// `E_j = exp_table[d_j]`.
    pub e: usize,
    /// The output `out_j = min(q_j, 127)` with `q_j = out_j + c_j` the rounded quotient (`c_j` set exactly if it is 128), and `g_j = 127 - out_j`.
    pub c: usize,
    pub out: usize,
    pub g: usize,
    /// The remainder of the division (`0 <= rem < 2S`) and `2S - 1 - rem`, in limbs.
    pub rem: Vec<usize>,
    pub rb: Vec<usize>,
    pub wide: Option<SmWide>,
}

impl SmCols {
    pub const PER_FEATURE: usize = 7 + 2 * ACC_LIMBS;
    /// With 10-bit activations: the limb pairs of `out`, `g` and `t` (see [`SmWide`]).
    pub const PER_FEATURE_WIDE: usize = Self::PER_FEATURE + 6;

    pub fn new(n: usize) -> Self {
        Self::with(n, false)
    }

    /// `wide`: the softmax of a layer with 10-bit activations.
    pub fn with(n: usize, wide: bool) -> Self {
        if wide {
            Self { mx: 0, s: 1, n, s_limbs: Some([2, 3, 4, 5]), total: 2 + ACC_LIMBS + n * Self::PER_FEATURE_WIDE }
        } else {
            Self { mx: 0, s: 1, n, s_limbs: None, total: 2 + n * Self::PER_FEATURE }
        }
    }

    pub fn of(spec: &LayerSpec) -> Self {
        Self::with(spec.n, spec.wide())
    }

    pub fn is_wide(&self) -> bool {
        self.s_limbs.is_some()
    }

    pub fn feature(&self, j: usize) -> SmFeature {
        let wide = self.is_wide();
        let b = if wide { 2 + ACC_LIMBS + j * Self::PER_FEATURE_WIDE } else { 2 + j * Self::PER_FEATURE };
        let w = b + Self::PER_FEATURE;
        SmFeature {
            r: b,
            d: b + 1,
            z: b + 2,
            e: b + 3,
            c: b + 4,
            out: b + 5,
            g: b + 6,
            rem: (b + 7..b + 7 + ACC_LIMBS).collect(),
            rb: (b + 7 + ACC_LIMBS..b + 7 + 2 * ACC_LIMBS).collect(),
            wide: wide.then(|| SmWide { out: [w, w + 1], g: [w + 2, w + 3], t: [w + 4, w + 5] }),
        }
    }
}

/// The id of the table component of a table activation of layer `layer`: one per activation that depends on the exponent (shared by all its
/// layers), one per leaky ReLU layer (its slope).
pub fn act_table_id(act: &Activation, layer: usize) -> u32 {
    match act {
        Activation::LeakyRelu(_) => 16 + layer as u32,
        // (a table per exponent of the power, shared by its layers; above the ids of the leaky ReLUs, 16 + MAX_LAYERS at most)
        Activation::Pow(p) => 4096 + p,
        a => a.id(),
    }
}

#[derive(Debug, Clone)]
pub enum Kind {
    /// `skip`: the layer whose output the layer adds (-1: the input of the network) and the shift `d` of those activations into the
    /// accumulator: `acc = x @ w + b + a * 2^d` (a column `b` if the layer has a bias, a column `a` if it has a skip connection).
    /// A negative `d`: the source is finer than the accumulator; the column is then the ROUNDED activation `RNE(a / 2^-d)`, added
    /// as it is, and the row has the columns that prove the rounding ([`SrCols`]).
    ///
    /// Since 2026-12-19 this component, with a row per output ELEMENT and every product in the trace, is that of the depthwise
    /// convolutions only (`LayerSpec::randomized`); the other layers have `Dot`, `WRows` and, with a skip connection, `SkipAdd`.
    Matmul { layer: usize, spec: LayerSpec, skip: Option<(i32, i32)> },
    /// The products of a layer by the randomized check ([`Rand`]): a row per output POSITION (row of the batch, or position of
    /// a convolution) with its `k` inputs `x_t` (each read from the input tensor, like a matmul row reads them) and its `n`
    /// values `d_j = (x @ w)_j + b_j`, and the one constraint `sum_t x_t u_t + beta = sum_j c_j d_j`. The `d_j` are yielded as
    /// the accumulators of the layer, or (a layer with a skip connection, `skip` as in `Matmul`) as its dot products, to which
    /// `SkipAdd` adds the skip connection.
    Dot { layer: usize, spec: LayerSpec, skip: Option<(i32, i32)> },
    /// The weights of a layer with `Dot`, a row per input feature `t` with its `n` weights: each is read from the tensor
    /// relation (where the quantization of the weights, or the committed integers, yield it once), and the row hands over
    /// `u_t = sum_j c_j w[t][j]` as a fraction at `(2 * layer, t)`.
    WRows { layer: usize, spec: LayerSpec },
    /// `acc = dot + a * 2^d` for a layer with `Dot` and a skip connection, a row per output element: the columns `dot, acc`,
    /// the added value and, for `d < 0`, the columns of its rounding ([`SrCols`]), as in a matmul row.
    SkipAdd { layer: usize, spec: LayerSpec, skip: (i32, i32) },
    /// A float tensor and its quantization: `tid` is 0 for the input, `l + 1` for the weights of layer `l`; `kexp` the exponent of its scaler.
    /// `skips`: how many layers add this tensor through a skip connection (the input of the network only).
    ///
    /// `part`: `None` for a whole tensor; for one chunk of a large weight tensor ([`float_chunks`]) its number, its first
    /// input feature and its input features: the component is then the rows `first * n ..` of the tensor, and reads the
    /// committed columns of that chunk.
    Tensor { layer: usize, which: Which, spec: LayerSpec, kexp: i32, tid: u32, skips: u32, part: Option<(usize, usize, usize)> },
    /// The weights of a layer whose commitment holds them QUANTIZED (`LayerSpec::wq`): a row per weight, the committed integer
    /// (one model column), checked to be in `-127 ..= 127` and handed to the matmul rows that read it. No float, no rounding:
    /// the quantization was done when the model was committed, and the exponent `kw` is stated by the commitment.
    ///
    /// `slots`: the weights of one row ([`qweight_slots`]). A large tensor has many weights per row: the same number of cells
    /// in a component that is short and wide, because the memory of a proof is not only its cells but also the hash trees and
    /// the FRI layers, which follow the number of ROWS of the tallest component. Weight `r` is in row `r / slots`, slot `r % slots`.
    QWeights { layer: usize, spec: LayerSpec, slots: usize },
    /// The bias of a layer, quantized at the exponent `kexp` of its accumulator ([`BCols`]): `n` rows, each read by the `m` matmul rows of
    /// its column.
    Bias { layer: usize, spec: LayerSpec, kexp: i32 },
    /// `consumers`: how often the next matmul reads each output (its `n`; 1 for the last layer, whose output is public). `act`: the table of the
    /// layer's table activation, if it has one.
    /// `next`: the layers that read the output with a geometry (a convolution, a pooling, a layer on a feature map; at most
    /// two): every element then has its own number of reads by each ([`LayerSpec::reads`]), on top of `consumers`.
    Requant { layer: usize, spec: LayerSpec, consumers: u32, act: Option<ActUse>, next: [Option<LayerSpec>; 2] },
    /// The range table: `groups` copies of the values `0 ..= 254`, a tuple `(group, value)` per row. A range lookup names the
    /// copy it uses ([`range_starts`]): no copy is used `p` times, whatever the size of the statement.
    Table { groups: u32 },
    /// The powers of two used by the quantization.
    Pow2Table,
    /// The tables of one table activation: a row `(exponent index, r, T[r])` for every exponent and every `r` in `-127 ..= 127` (`bits`: 10 for
    /// the tables of the 10-bit activations, `r` in `-1023 ..= 1023`). For the softmax:
    /// its tables of exp, `(exponent index, d, exp_table[d])` for `d` in `0 ..= 254`.
    ActTable { aid: u32, act: Activation, bits: u32 },
    /// The softmax of the requantized values of a layer: one row per row of the batch. `eidx`: the table of exp of the layer's exponent.
    Softmax { layer: usize, spec: LayerSpec, consumers: u32, eidx: u32 },
    /// The output of the network as floats ([`OutCols`]): one row per output element. It reads the integer `o` of the last layer
    /// and yields the float `o * 2^-eout`, which is the PUBLIC output of the statement. `spec`: the last layer; `eout`: the exponent
    /// of its output ([`exponents`]); `tag`: of the float relation ([`tag_fout`]).
    Output { spec: LayerSpec, eout: i32, tag: u32 },
    /// A 2 x 2 max pooling layer ([`MpCols`]): one row per output element. It reads its four inputs where the geometry of the
    /// layer says and yields their maximum as the output of the layer. `consumers`, `next`: as for a requantization.
    MaxPool { layer: usize, spec: LayerSpec, consumers: u32, next: [Option<LayerSpec>; 2] },
    /// Of a certificate ([`certificate_layout`]), in its part over the commitment of the QUANTIZED weights: the committed
    /// integers of a layer (the columns of tree 0, in the rows `Kind::QWeights` reads them in: `slots` weights per row), each
    /// handed to the tensor relation at its place `(i, j)`, where the quantization of the committed float (`Kind::Tensor`,
    /// in the part over the commitment of the floats) yields the integer it must be. The lookups are the statement; the one
    /// trace column is zero.
    QCert { layer: usize, spec: LayerSpec, slots: usize },
    /// Of a certificate: the committed bias of a layer (the float triple of tree 0), a row per output feature, handed to the
    /// float relation at `(layer, j)`: yielded by the part over the commitment of the floats (`yields`), consumed by the part
    /// over the commitment of the quantized weights. The two cancel exactly if the two commitments hold the same biases.
    BiasSide { layer: usize, spec: LayerSpec, yields: bool },
}

/// The columns of a max pooling row: the four inputs `x`, the output `o`, a selector per input and, for every input, the two
/// limbs of `o - x_i`.
///
/// ```text
///   s_i (s_i - 1) = 0       s_0 + s_1 + s_2 + s_3 = 1        one input is chosen
///   sum_i s_i (o - x_i) = 0                                  the output is the chosen input
///   d_i[0] + d_i[1] * LIMB_BASE = o - x_i                    with the range lookups of the limbs: o >= x_i, for every i
/// ```
/// So `o` is one of the inputs and not below any of them: the maximum. (The limbs hold at most `254 * (1 + LIMB_BASE)`, far below
/// the modulus, and the inputs are activations, which whoever yields them has range checked: a difference cannot wrap.)
pub struct MpCols;
impl MpCols {
    pub const X: usize = 0;
    pub const O: usize = 4;
    pub const S: usize = 5;
    pub const D: usize = 9;
    pub const TOTAL: usize = 17;
}

/// The tag of the public output floats in the float relation: behind the input (0) and the weights of the layers (`l + 1`).
pub fn tag_fout(layers: usize) -> u32 {
    layers as u32 + 1
}

/// The columns of an output row: the integer output `o` of the network and the float it stands for, `o * 2^-E` (`E` the exponent of
/// the output, a constant of the statement), as the triple `(s, m, e')` of [`crate::witness::float_parts`]: the value is
/// `(-1)^s * m * 2^(e' - 150)` with a 24-bit significand.
///
/// ```text
///   sg (sg - 1) = 0                a = (1 - 2 sg) o               the sign and the magnitude
///   z_k (z_k - 1) = 0, sum z_k = 1                                k = 0 .. bits: the number of bits of a (0: a = 0)
///   u1 = a - sum_{k>=1} z_k 2^(k-1) >= 0                          2^(k-1) <= a
///   u2 = sum_{k>=1} z_k (2^k - 1) - a >= 0                        a <= 2^k - 1     (k = 0: both give a = 0)
///   sg z_0 = 0                                                    a zero is +0.0
///   m = a * sum_{k>=1} z_k 2^(24-k)                               the significand, normalized: 2^23 <= m < 2^24, or 0
///   e' = z_0 + sum_{k>=1} z_k (126 + k - E)                       the biased exponent (1 for a zero, as float_parts has it)
/// ```
///
/// `u1` and `u2` are limb pairs of the range table (below `2^15`: no wrap, so the two bounds hold in the integers and `a` has
/// exactly `k` bits). The row consumes `(o)` from the tensor relation, where the last layer yields its output once, and yields
/// `(sg, m, e')` to the float relation, where the verifier consumes the public floats. `E` is in a range in which every such float
/// is a normal one ([`super::spec::out_exponent_min`] `..=` [`super::spec::OUT_EXPONENT_MAX`], `validate_exponents`).
#[derive(Debug, Clone)]
pub struct OutCols {
    pub o: usize,
    pub sg: usize,
    pub a: usize,
    pub m: usize,
    pub ep: usize,
    pub u1: [usize; 2],
    pub u2: [usize; 2],
    /// `bits + 1` flags.
    pub z: Vec<usize>,
    pub total: usize,
}

impl OutCols {
    pub fn of(bits: u32) -> Self {
        Self { o: 0, sg: 1, a: 2, m: 3, ep: 4, u1: [5, 6], u2: [7, 8], z: (9..9 + bits as usize + 1).collect(), total: 10 + bits as usize }
    }
}

/// A preprocessed column: constants of the statement.
#[derive(Debug, Clone)]
pub struct PreCol {
    pub id: String,
    pub log_size: u32,
    pub values: Vec<u32>,
}

/// The weights of one row of [`Kind::QWeights`] for a tensor of `weights` weights: 1 up to `2^16` weights, then the power of
/// two that keeps the component at `2^16` rows, at most 1024 (every slot is 6 columns, and a column costs about 0.5 KB of proof).
pub fn qweight_slots(weights: usize) -> usize {
    #[allow(unused_mut)]
    let mut rows_log = QWEIGHT_ROWS_LOG;
    #[cfg(any(test, feature = "forgery"))]
    QWEIGHT_ROWS_LOG_TEST.with(|t| {
        if t.get() != 0 {
            rows_log = t.get()
        }
    });
    weights.div_ceil(1 << rows_log).next_power_of_two().min(QWEIGHT_MAX_SLOTS)
}
/// The weights of one row of [`Kind::QWeights`] of a layer of `k` inputs and `n` outputs. With the randomized product check
/// (`randomized`: `LayerSpec::randomized`) a row is the `n` weights of one input feature: the row itself hands their
/// combination to the check, and nothing reads the weights one by one. Otherwise [`qweight_slots`].
pub fn qweight_row(k: usize, n: usize, randomized: bool) -> usize {
    if randomized { n } else { qweight_slots(k * n) }
}
pub const QWEIGHT_ROWS_LOG: u32 = 16;

/// The FLOAT weights of a layer are committed in chunks of at most `2^FLOAT_CHUNK_LOG` weights, each a whole number of input
/// features (rows of the `[k, n]` tensor) and its own three columns: a tensor of up to `2^24` weights is one chunk, as it
/// always was; a larger one has `floor(2^24 / n)` input features per chunk. The quantization of a chunk is a component of
/// its own, so what proves it (a proof against the float commitment, or a piece of a certificate) is as tall as a chunk,
/// not as the tensor.
pub const FLOAT_CHUNK_LOG: u32 = 24;

#[cfg(any(test, feature = "forgery"))]
thread_local! {
    /// For the tests: a smaller chunk (its logarithm; 0: [`FLOAT_CHUNK_LOG`]). Read on the thread that asks for a
    /// commitment, a proof or its check.
    pub static FLOAT_CHUNK_LOG_TEST: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// The chunks of the float weights of a layer of `k` inputs and `n` outputs: the first input feature and the number of
/// input features of each ([`FLOAT_CHUNK_LOG`]).
pub fn float_chunks(k: usize, n: usize) -> Vec<(usize, usize)> {
    #[allow(unused_mut)]
    let mut log = FLOAT_CHUNK_LOG;
    #[cfg(any(test, feature = "forgery"))]
    FLOAT_CHUNK_LOG_TEST.with(|t| {
        if t.get() != 0 {
            log = t.get()
        }
    });
    let per = ((1usize << log) / n.max(1)).max(1);
    if k * n <= 1 << log {
        return vec![(0, k)];
    }
    (0..k.div_ceil(per)).map(|c| (c * per, per.min(k - c * per))).collect()
}

/// [`float_chunks`] as the `part` of the components of the weights of a layer: `None` for a tensor of one chunk.
pub fn float_parts_of(k: usize, n: usize) -> Vec<Option<(usize, usize, usize)>> {
    let chunks = float_chunks(k, n);
    if chunks.len() == 1 { vec![None] } else { chunks.into_iter().enumerate().map(|(c, (first, features))| Some((c, first, features))).collect() }
}
pub const QWEIGHT_MAX_SLOTS: usize = 1024;

#[cfg(any(test, feature = "forgery"))]
thread_local! {
    /// For the tests: a smaller number of rows (its logarithm; 0: [`QWEIGHT_ROWS_LOG`]) so that a small tensor has several weights
    /// per row. Read where the components of a statement are listed, on the thread that asks for a commitment, a proof or its check.
    pub static QWEIGHT_ROWS_LOG_TEST: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

pub fn table_pre_id() -> String {
    "tt_zkml_range_table".to_string()
}

/// The components of a network, in the order of their columns in the commitment trees.
pub fn layout(specs: &[LayerSpec]) -> Vec<Kind> {
    let mut kinds = Vec::new();
    let exps = exponents(specs);
    // how many layers add the output of layer `s` (-1: the input) through a skip connection: more uses of that tensor
    let skips_of = |s: i32| specs.iter().filter(|t| t.skip_from == Some(s)).count() as u32;
    // Who reads the output of layer `l`: `consumers`, how often every element is read whatever its place (the output features of
    // the fully connected layers that read it, one for every layer that adds it; 1 for the last layer, whose output is public),
    // and up to two layers that read it with a geometry, whose reads differ from element to element.
    let readers_of = |l: usize| {
        let readers: Vec<&LayerSpec> = (l + 1..specs.len()).filter(|&r| super::spec::source(specs, r) == l as i32).map(|r| &specs[r]).collect();
        // (a fully connected layer reads every element once: by the row of its position, `Kind::Dot`)
        let dense: u32 = readers.iter().filter(|r| r.geo == Geo::Dense).count() as u32;
        let mut geo = readers.iter().filter(|r| r.geo != Geo::Dense).map(|r| **r);
        let consumers = if l + 1 == specs.len() { 1 } else { dense + skips_of(l as i32) };
        (consumers, [geo.next(), geo.next()])
    };
    for (l, &spec) in specs.iter().enumerate() {
        if spec.is_max_pool() {
            // no weights, no accumulator, no requantization: one component reads the inputs and yields the output of the layer
            let (consumers, next) = readers_of(l);
            kinds.push(Kind::MaxPool { layer: l, spec, consumers, next });
            if l == 0 {
                // (the first layer of the network: the quantization of the public input, which this layer reads)
                kinds.push(Kind::Tensor { layer: 0, which: Which::X, spec, kexp: spec.kx, tid: 0, skips: 0, part: None });
            }
            continue;
        }
        // (the shift is clamped for a statement whose exponents are placeholders: the constants of a component do not depend on it, and
        // `validate_exponents` refuses a real statement outside the range)
        let skip = spec.skip_from.map(|s| (s, skip_shift(specs, l).unwrap_or(0).clamp(-MAX_SKIP_ROUND, MAX_SKIP_SHIFT) as i32));
        if spec.randomized() {
            kinds.push(Kind::Dot { layer: l, spec, skip });
            if !spec.wq {
                // (the committed quantized weights are rows of this shape themselves: `Kind::QWeights`)
                kinds.push(Kind::WRows { layer: l, spec });
            }
            if let Some(skip) = skip {
                kinds.push(Kind::SkipAdd { layer: l, spec, skip });
            }
        } else {
            kinds.push(Kind::Matmul { layer: l, spec, skip });
        }
        if spec.wq {
            // (the commitment holds the quantized weights: they are read as they are)
            kinds.push(Kind::QWeights { layer: l, spec, slots: qweight_row(spec.k, spec.n, spec.randomized()) });
        } else {
            // (a component per chunk of the committed floats)
            for part in float_parts_of(spec.k, spec.n) {
                kinds.push(Kind::Tensor { layer: l, which: Which::W, spec, kexp: spec.kw, tid: l as u32 + 1, skips: 0, part });
            }
        }
        if spec.bias {
            // (right after the weights of its layer: the order of the columns of the committed model)
            kinds.push(Kind::Bias { layer: l, spec, kexp: acc_exponent(specs, l).clamp(-1000, 1000) as i32 });
        }
        if l == 0 {
            kinds.push(Kind::Tensor { layer: 0, which: Which::X, spec, kexp: spec.kx, tid: 0, skips: skips_of(-1), part: None });
        }
        let (consumers, next) = readers_of(l);
        let act = spec.act.is_table().then(|| ActUse { aid: act_table_id(&spec.act, l), eidx: spec.act.table_index_bits(exps[l].0, spec.bits) as u32 });
        if spec.act == Activation::Softmax {
            // the requantization hands its values to the softmax component (once each), which yields the output of the layer
            kinds.push(Kind::Requant { layer: l, spec, consumers: 1, act: None, next: [None, None] });
            kinds.push(Kind::Softmax { layer: l, spec, consumers, eidx: spec.act.table_index_bits(exps[l].0, spec.bits) as u32 });
            continue;
        }
        kinds.push(Kind::Requant { layer: l, spec, consumers, act, next });
    }
    // the public output: the floats the integers of the last layer stand for
    if let Some(last) = specs.last() {
        kinds.push(Kind::Output { spec: *last, eout: exps[specs.len() - 1].1.clamp(-1000, 1000) as i32, tag: tag_fout(specs.len()) });
    }
    kinds.push(Kind::Table { groups: range_groups(&kinds) });
    kinds.push(Kind::Pow2Table);
    // The activation tables: they depend on the activations of the layers only (not on the exponents of a proof: a table component holds the tables of
    // every exponent), so the constants of a statement follow from the architecture.
    let mut seen = Vec::new();
    for (l, spec) in specs.iter().enumerate() {
        let aid = act_table_id(&spec.act, l);
        if spec.act.has_table() && !seen.contains(&aid) {
            seen.push(aid);
            kinds.push(Kind::ActTable { aid, act: spec.act, bits: spec.bits });
        }
    }
    kinds
}

/// One piece of the part of a certificate that is over the commitment of the floats: the weights of one layer, or one
/// chunk of them ([`float_chunks`]), and with the last chunk of a layer its bias. A piece is a proof of its own, so a
/// certificate needs the memory of its largest piece (a chunk), not of the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CertificatePiece {
    pub layer: usize,
    /// The chunk of the float weights (`Kind::Tensor::part`).
    pub part: Option<(usize, usize, usize)>,
    /// The piece has the bias of the layer.
    pub bias: bool,
}

/// The pieces of the certificate of a model of these layers, in the order of the committed columns.
pub fn certificate_pieces(specs: &[LayerSpec]) -> Vec<CertificatePiece> {
    let mut pieces = Vec::new();
    for (l, spec) in specs.iter().enumerate().filter(|(_, s)| !s.is_max_pool()) {
        let parts = float_parts_of(spec.k, spec.n);
        let last = parts.len() - 1;
        pieces.extend(parts.into_iter().enumerate().map(|(c, part)| CertificatePiece { layer: l, part, bias: spec.bias && c == last }));
    }
    pieces
}

/// The CERTIFICATE of a commitment states "the committed quantized weights are the quantization of the committed floats, at
/// the exponents the commitment states, and the biases of the two are the same floats". `specs`: the layers with `kw` the
/// stated exponent of every weight tensor.
///
/// It is several proofs with ONE set of lookups, because a proof has one tree for a committed model (and stwo's constraint
/// framework four trees in all), and because the quantization of all the floats of a large model does not fit one proof:
/// a proof per piece over the commitment of the FLOATS (this function), and one over the commitment of the QUANTIZED weights
/// ([`certificate_integers`]). The lookups are drawn after both commitments and the traces of ALL the proofs are fixed; a
/// tuple yielded in one proof is consumed in another, and the sums of all of them, together, cancel. (Each proof reads only
/// its own columns of its committed model.)
///
/// A piece over the floats: the quantization of the floats of its chunk (`Kind::Tensor`, exactly the component every proof
/// of a commitment of floats has: it reads the float of every weight from the committed columns, proves
/// `q = RNE(w * 2^kw)` and has the row that justifies `kw`, if that float is in this chunk), which yields every `q` at
/// `(i, j)`; the bias, yielded as it is (`Kind::BiasSide`). Then its tables.
pub fn certificate_layout(specs: &[LayerSpec], piece: &CertificatePiece) -> Vec<Kind> {
    let l = piece.layer;
    let spec = LayerSpec { wq: true, ..specs[l] };
    let mut floats = vec![Kind::Tensor { layer: l, which: Which::W, spec, kexp: spec.kw, tid: l as u32 + 1, skips: 0, part: piece.part }];
    if piece.bias {
        floats.push(Kind::BiasSide { layer: l, spec, yields: true });
    }
    floats.push(Kind::Table { groups: range_groups(&floats) });
    floats.push(Kind::Pow2Table);
    floats
}

/// The proof of a certificate over the commitment of the quantized weights ([`certificate_layout`]): per layer with
/// weights, the committed integers, consumed at `(i, j)` (`Kind::QCert`), and its bias, consumed (`Kind::BiasSide`).
pub fn certificate_integers(specs: &[LayerSpec]) -> Vec<Kind> {
    let mut integers = Vec::new();
    for (l, &spec) in specs.iter().enumerate().filter(|(_, s)| !s.is_max_pool()) {
        let spec = LayerSpec { wq: true, ..spec };
        integers.push(Kind::QCert { layer: l, spec, slots: qweight_row(spec.k, spec.n, spec.randomized()) });
        if spec.bias {
            integers.push(Kind::BiasSide { layer: l, spec, yields: false });
        }
    }
    integers
}

/// The part of the LogUp sum of a certificate that its verifier computes: the "largest float" row of every weight tensor
/// that is not all zero (as in a proof of a commitment of floats: the row of a float that justifies the exponent has it;
/// here it is a row of one of the pieces of the tensor).
pub fn certificate_public_sum(specs: &[LayerSpec], lookups: &Lookups) -> SecureField {
    let mut sum = SecureField::zero();
    for (l, spec) in specs.iter().enumerate() {
        if spec.kw < 127 && !spec.is_max_pool() {
            sum -= lookups.tensor_elements().combine::<BaseField, SecureField>(&[BaseField::from(tag_fhit(l as u32 + 1)), BaseField::zero(), BaseField::zero(), BaseField::zero()]).inverse();
        }
    }
    sum
}

/// The number of lookups into the range table of all components (each row of each component, padding included). LogUp proves equality of counts
/// modulo p only, per tuple: if one value outside the range table could be used p times, it would cancel. So no tuple may be used p times: the
/// range lookups are spread over copies of the table ([`range_starts`]; `check_lookup_budget` checks every copy). The other relations need no budget, for another reason than their total number of uses (the tensor relation
/// is used more often than the range relation): the index part of each of their tuples is a preprocessed constant, so a wrong VALUE at one index can
/// be used at most as often as that index occurs (n, m or once; the hit counters at most once per row), far below p. Power-of-two tuples are used once
/// per tensor row, fewer than the range lookups. The lookups into the activation tables are counted here too (their tuples `(table, exponent index,
/// r, out)` have two free values, like a range lookup has one).
pub fn range_lookups(kinds: &[Kind]) -> u128 {
    kinds
        .iter()
        .filter(|k| !k.is_table())
        .map(|k| (1u128 << k.log_size()) * k.uses().iter().filter(|u| matches!(u, Use::Range { .. } | Use::Act { .. })).count() as u128)
        .sum()
}

/// A copy of the range table takes the range lookups that start within `2^RANGE_GROUP_LOG` lookups of the statement.
///
/// The lookups of a statement are counted in the order of its components, and within a component in the order of its lookups
/// ("slots": one per row each); a slot goes to the copy `count >> RANGE_GROUP_LOG`, `count` the lookups in front of it. A copy
/// then has fewer than `2^30` lookups plus one slot, and a slot has the rows of one component, at most `2^MAX_SLOT_LOG`: below
/// `p`, which is what LogUp needs of the uses of a tuple. (One table for everything bounded a whole statement by `p`: 82 million
/// weights. Until 2026-12-18.) A statement of fewer than `2^30` range lookups has one copy, as it always had.
pub const RANGE_GROUP_LOG: u32 = 30;
/// The largest number of rows of a component (`check_lookup_budget`).
pub const MAX_SLOT_LOG: u32 = 28;
const _: () = assert!((1u64 << RANGE_GROUP_LOG) + (1u64 << MAX_SLOT_LOG) < (1u64 << 31) - 1);

fn range_slots(kind: &Kind) -> u64 {
    if kind.is_table() { 0 } else { kind.uses().iter().filter(|u| matches!(u, Use::Range { .. })).count() as u64 }
}

/// For every component, the number of range lookups of the components in front of it: its slot `s` (the `s`-th range lookup of
/// a row) uses the copy `(start + s * rows) >> RANGE_GROUP_LOG` of the range table.
pub fn range_starts(kinds: &[Kind]) -> Vec<u64> {
    let mut at = 0u64;
    kinds
        .iter()
        .map(|k| {
            let start = at;
            at += range_slots(k) << k.log_size();
            start
        })
        .collect()
}

/// The copies of the range table a statement of these components (the tables not among them) needs.
pub fn range_groups(kinds: &[Kind]) -> u32 {
    let total: u64 = kinds.iter().map(|k| range_slots(k) << k.log_size()).sum();
    (total.saturating_sub(1) >> group_log()) as u32 + 1
}

/// For the tests: a smaller size of a copy of the range table (its logarithm; 0: [`RANGE_GROUP_LOG`]), so that a small statement
/// has many copies. One value for the whole process: a test that sets it is a test program of its own.
#[cfg(any(test, feature = "forgery"))]
pub static RANGE_GROUP_LOG_TEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn group_log() -> u32 {
    #[cfg(any(test, feature = "forgery"))]
    {
        let v = RANGE_GROUP_LOG_TEST.load(std::sync::atomic::Ordering::Relaxed);
        if v != 0 {
            return v;
        }
    }
    RANGE_GROUP_LOG
}

/// The copy of the range table that slot `slot` of a component of `2^log_size` rows uses.
pub(super) fn range_group(start: u64, slot: usize, log_size: u32) -> u32 {
    ((start + ((slot as u64) << log_size)) >> group_log()) as u32
}

/// Refuses statements whose range lookups could reach the field size.
pub fn check_lookup_budget(kinds: &[Kind]) -> Result<(), String> {
    let p = (1u128 << 31) - 1;
    // a copy of the range table: fewer than 2^30 lookups and one slot (the rows of one component)
    if let Some(k) = kinds.iter().find(|k| !k.is_table() && k.log_size() > MAX_SLOT_LOG) {
        return Err(format!("a component of the statement has 2^{} rows, more than 2^{MAX_SLOT_LOG}: the lookups of one of its columns could reach the field size", k.log_size()));
    }
    let starts = range_starts(kinds);
    let groups = kinds.iter().find_map(|k| if let Kind::Table { groups } = k { Some(*groups) } else { None }).unwrap_or(1);
    let mut per_group = vec![0u128; groups as usize];
    for (k, start) in kinds.iter().zip(&starts) {
        for slot in 0..range_slots(k) as usize {
            let g = range_group(*start, slot, k.log_size()) as usize;
            if g >= per_group.len() {
                return Err("the statement has range lookups for a copy of the range table that it does not have".into());
            }
            per_group[g] += 1u128 << k.log_size();
        }
    }
    if let Some(n) = per_group.iter().find(|n| **n >= p) {
        return Err(format!("a copy of the range table has {n} lookups, at least the field size: LogUp counts would wrap"));
    }
    // the tables of the activations and of the powers of two have one copy each: all their lookups together
    let other = |f: &dyn Fn(&Use) -> bool| -> u128 { kinds.iter().filter(|k| !k.is_table()).map(|k| (k.uses().iter().filter(|u| f(u)).count() as u128) << k.log_size()).sum() };
    let (act, pow2) = (other(&|u| matches!(u, Use::Act { .. })), other(&|u| matches!(u, Use::Pow2 { .. })));
    if act >= p || pow2 >= p {
        return Err(format!("the statement needs {act} lookups into the activation tables and {pow2} into the table of powers of two, at least the field size: LogUp counts would wrap"));
    }
    Ok(())
}

// ---- tags of the tensor relation: the first element of every tuple ----
pub fn tag_x(layer: usize) -> u32 {
    4 * layer as u32
}
pub fn tag_w(layer: usize) -> u32 {
    4 * layer as u32 + 1
}
pub fn tag_acc(layer: usize) -> u32 {
    4 * layer as u32 + 2
}
pub fn tag_hit(layer: usize) -> u32 {
    4 * layer as u32 + 3
}

/// Where a lookup takes a base-field value from.
#[derive(Debug, Clone, Copy)]
pub(super) enum Src {
    Pre(usize),
    Col(usize),
    Const(u32),
    /// A constant column plus a constant: the row of the input tensor a convolution reads (`base + offset`).
    PreAdd(usize, u32),
    /// A column of the committed model (tree 0), read as it is: a committed quantized weight.
    Model(usize),
}

/// The multiplicity of a lookup.
#[derive(Debug, Clone, Copy)]
pub(super) enum Num {
    One,
    Pre(usize),
    NegPre(usize),
    Col(usize),
    NegCol(usize),
    /// The sum of two columns.
    Sum(usize, usize),
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Use {
    /// `value + offset` is looked up in the range table.
    Range { value: Src, offset: u32 },
    /// The table's own row: yields its value `-mult` times.
    RangeYield { group: Src, value: Src, num: Num },
    /// A tuple of the tensor relation.
    Tensor { tag: u32, i: Src, j: Src, value: Src, num: Num },
    /// A tuple of the public float relation.
    Float { tag: u32, i: Src, j: Src, s: Src, m: Src, ep: Src, num: Num },
    /// `(shift, 2^shift)` is a row of the power-of-two table.
    Pow2 { sh: Src, p2: Src },
    /// The power-of-two table's own row.
    Pow2Yield { sh: Src, p2: Src, num: Num },
    /// `(aid, eidx, r, out)` is a row of an activation table: `out = T[r]`. `offset`: `r + offset` is the position of the row in its table (127
    /// for a table activation, whose `r` starts at -127; 0 for the softmax's table of exp).
    Act { aid: u32, eidx: u32, r: Src, out: Src, offset: u32 },
    /// An activation table's own row.
    ActYield { aid: u32, e: Src, r: Src, out: Src, num: Num },
    /// The randomized product check: the row `t` (constant column 0) of the weights of `layer` hands over
    /// `u_t = sum_j c_j col_j` over its first `cols` columns: the fraction `u_t / (2 * layer, t)` of the relation `u`.
    U { layer: u32, cols: usize },
    /// The randomized product check: row `j` of the bias of `layer` adds `gamma * c_j * b_j` (`b` the column `col`, on a real
    /// row: constant column `real`), with `gamma = 1 / (2 * layer + 1, 0)` of the relation `u`: over the rows, `gamma * beta`.
    BiasCoef { layer: u32, col: usize, real: usize, j: Src },
}

/// Column indices of a requantization component.
#[derive(Debug, Clone)]
pub struct RqCols {
    pub acc: usize,
    pub out: usize,
    pub relu: Option<RqRelu>,
    pub right: Option<RqRight>,
    /// Left shift: `sa = acc * 2^ko` of the RAW accumulator, range checked, so that `|acc| * 2^ko <= 127` holds also under a ReLU (where `out` only
    /// bounds the non-negative part).
    pub left_scaled: Option<usize>,
    pub hit: Option<RqHit>,
    /// A table activation: the column of `T[out]`, the output of the layer (`out` is then the requantized value before the activation). It is the
    /// last column, so the others are where they are without an activation.
    pub act: Option<usize>,
    /// Wide (10-bit) activations: the limbs of the range checks that the range table cannot do with one lookup. After every other column.
    pub wide: Option<RqWide>,
    pub total: usize,
}

/// A value `v` in `[-q, q]` with `q` above what one lookup into the range table `0 ..= 254` can check (wide activations, `q = 1023`): two
/// non-negative numbers, `v + q = lo[0] + 128 lo[1]` and `q - v = hi[0] + 128 hi[1]`, with all four limbs in the table. A limb pair is at most
/// `254 + 128 * 254 < 2^15`, far below the modulus, so both equations hold in the integers: `0 <= v + q` and `0 <= q - v`.
#[derive(Debug, Clone)]
pub struct Signed {
    pub lo: [usize; 2],
    pub hi: [usize; 2],
}

/// The extra columns of a requantization with wide activations.
#[derive(Debug, Clone)]
pub struct RqWide {
    /// `out` in `[-1023, 1023]` (instead of the single lookup of `out + 127`).
    pub out: Signed,
    /// A right shift: `half + 511 = half[0] + 128 half[1]` (instead of the lookup of `half + 127`): `out = 2 half` holds in the integers.
    pub half: Option<[usize; 2]>,
    /// A left shift: the raw accumulator and its scaled value in `[-1023, 1023]`.
    pub left: Option<(Signed, Signed)>,
}

#[derive(Debug, Clone)]
pub struct RqRelu {
    pub p: usize,
    pub ap: usize,
    /// `ap >= 0` and, for `p = 0`, `-acc >= 0`. Empty with the bound of a large shift ([`RqBig`]), where the sign bit of the accumulator
    /// says both: `p = 1 - sg`.
    pub ap_limbs: Vec<usize>,
    pub neg_limbs: Vec<usize>,
}

/// The bound `|acc| <= qmax * 2^shift` of a LARGE shift ([`bound_is_big`]: 22 with 7-bit activations, 19 and 20 with 10 bits), where
/// `2 * qmax * 2^shift` is no longer below `2^29 - 2`, what the four limbs of `u1`, `u2` hold, and at the largest one not even below
/// the modulus. The accumulator as a sign and a magnitude instead:
///
/// ```text
///   sg (sg - 1) = 0        M = (1 - 2 sg) acc        D = B - M        B = qmax * 2^shift < 2^30
/// ```
///
/// `M` and `D` are five limbs each: four in the range table (their sum at most `2^29 - 2`) and a top limb of weight `2^28` that the
/// constraint `t (t - 1) (t - 2) = 0` holds to 0, 1 or 2. So both are integers in `[0, 2^30 - 2]`, their sum is below the modulus
/// `2^31 - 1`, and `D + M = B` holds in the integers: `0 <= M <= B`, and `acc = +-M` is in `[-B, B]`.
#[derive(Debug, Clone)]
pub struct RqBig {
    pub sg: usize,
    pub m: Vec<usize>,
    pub d: Vec<usize>,
}

/// Limbs of [`RqBig`]: four of the range table and the top one.
pub const BIG_LIMBS: usize = ACC_LIMBS + 1;
/// The weight of the top limb of [`RqBig`], and its largest value.
pub const BIG_TOP_WEIGHT: u32 = 1 << 28;
pub const BIG_TOP_MAX: u32 = 2;
/// The bound check of a right shift by `shift` uses [`RqBig`]: `2 * qmax * 2^shift` does not fit the four limbs of `u1`, `u2`.
pub fn bound_is_big(qmax: i32, shift: u32) -> bool {
    (qmax as u64) << (shift + 1) > (1 << 29) - 2
}
const _: () = assert!(BIG_TOP_MAX as u64 * BIG_TOP_WEIGHT as u64 + (1 << 29) - 2 < ((1u64 << 31) - 1) / 2);
const _: () = assert!((1023u64 << super::spec::MAX_SHIFT_WIDE) <= BIG_TOP_MAX as u64 * BIG_TOP_WEIGHT as u64 + (1 << 29) - 2);
const _: () = assert!((127u64 << super::spec::MAX_SHIFT) <= BIG_TOP_MAX as u64 * BIG_TOP_WEIGHT as u64 + (1 << 29) - 2);

#[derive(Debug, Clone)]
pub struct RqRight {
    pub shift: u32,
    pub e: usize,
    pub half: usize,
    pub v1_limbs: Vec<usize>,
    pub v2_limbs: Vec<usize>,
    /// `127 * 2^shift -+ acc >= 0`: no accumulator exceeds what the exponent allows. Empty for a large shift, which has `big` instead.
    pub u1_limbs: Vec<usize>,
    pub u2_limbs: Vec<usize>,
    pub big: Option<RqBig>,
}

#[derive(Debug, Clone)]
pub struct RqHit {
    pub hp: usize,
    pub hn: usize,
    pub limbs: Vec<usize>,
}

/// Number of limbs for a value below `2^bits`.
fn limbs_for(bits: u32) -> usize {
    bits.div_ceil(super::spec::LIMB_BITS) as usize
}

/// Column indices of a float tensor component (the quantization of `q` from the public float `(s, m, e')`).
#[derive(Debug, Clone)]
pub struct QCols {
    pub q: usize,
    pub s: usize,
    pub m: usize,
    pub ep: usize,
    /// `None` for an all-zero tensor.
    pub nz: Option<QNonZero>,
    pub total: usize,
}

#[derive(Debug, Clone)]
pub struct QNonZero {
    pub qa: usize,
    pub p2: usize,
    pub sh: usize,
    pub c: usize,
    pub diff: usize,
    pub r: usize,
    pub e: usize,
    pub half: usize,
    pub v1: Vec<usize>,
    pub v2: Vec<usize>,
    pub z: usize,
    pub g: usize,
    pub ginv: usize,
    pub rn: Vec<usize>,
    pub h: usize,
    pub hv: Vec<usize>,
    pub hs: usize,
    /// Limbs of the significand `m`: a committed model is not known to the verifier, so `m` is range checked (below 2^29, which is all the
    /// constraints need: no product with it can wrap).
    pub ml: Vec<usize>,
    /// The input of a network with wide activations (`qa` up to 1023): see [`QWide`].
    pub wide: Option<QWide>,
}

/// The extra columns of the quantization of a float to a wide value (`qa <= 1023`, where one lookup into the range table `0 ..= 254` checks
/// neither `qa` nor `g = 1023 - qa`, and where `qa * 2^sh` could exceed the modulus, which `127 * 2^24` cannot):
#[derive(Debug, Clone)]
pub struct QWide {
    /// `qa = qa[0] + 128 qa[1]` and `g = 1023 - qa = g[0] + 128 g[1]`, the limbs in the range table: `0 <= qa <= 1023`.
    pub qa: [usize; 2],
    pub g: [usize; 2],
    /// A tie: `half = half[0] + 128 half[1]` (`qa = 2 half` in the integers).
    pub half: [usize; 2],
    /// `sh2 = 26 - sh` and `n2 = 2^sh2` (a row of the power-of-two table), and the limbs of `32 n2 - 1 - qa >= 0`: `qa < 2^(31 - sh)`, so
    /// `qa * 2^sh <= 2^31 - 2^sh` is below the modulus and `m = qa * 2^sh + r` holds in the integers.
    pub sh2: usize,
    pub n2: usize,
    pub nowrap: Vec<usize>,
}

impl QCols {
    pub fn new(kexp: i32) -> Self {
        Self::with(kexp, false)
    }

    /// `wide`: the tensor is the input of a network with wide activations.
    pub fn with(kexp: i32, wide: bool) -> Self {
        if kexp >= 127 {
            return Self { q: 0, s: 1, m: 2, ep: 3, nz: None, total: 4 };
        }
        let mut next = 4;
        let mut take = |n: usize| -> Vec<usize> {
            let v = (next..next + n).collect_vec();
            next += n;
            v
        };
        let [qa, p2, sh, c, diff, r, e, half] = take(8)[..] else { unreachable!() };
        let v1 = take(ACC_LIMBS);
        let v2 = take(ACC_LIMBS);
        let [z, g, ginv] = take(3)[..] else { unreachable!() };
        let rn = take(ACC_LIMBS);
        let [h] = take(1)[..] else { unreachable!() };
        let hv = take(ACC_LIMBS);
        let [hs] = take(1)[..] else { unreachable!() };
        let ml = take(ACC_LIMBS);
        let pair = |v: Vec<usize>| [v[0], v[1]];
        let wide = wide.then(|| {
            let (qal, gl, hl) = (pair(take(2)), pair(take(2)), pair(take(2)));
            let [sh2, n2] = take(2)[..] else { unreachable!() };
            QWide { qa: qal, g: gl, half: hl, sh2, n2, nowrap: take(ACC_LIMBS) }
        });
        Self { q: 0, s: 1, m: 2, ep: 3, nz: Some(QNonZero { qa, p2, sh, c, diff, r, e, half, v1, v2, z, g, ginv, rn, h, hv, hs, ml, wide }), total: next }
    }
}

impl RqCols {
    pub fn new(spec: &LayerSpec) -> Self {
        let mut next = 2;
        let mut take = |n: usize| -> Vec<usize> {
            let v = (next..next + n).collect_vec();
            next += n;
            v
        };
        let mode = spec.mode();
        let table = spec.act.is_table();
        if mode == Mode::Zero {
            return Self { acc: 0, out: 1, relu: None, right: None, left_scaled: None, hit: None, act: table.then_some(2), wide: None, total: 2 + table as usize };
        }
        let big = matches!(mode, Mode::Right(shift) if bound_is_big(spec.qmax(), shift));
        let relu = spec.relu().then(|| {
            let [p, ap] = take(2)[..] else { unreachable!() };
            let n = if big { 0 } else { ACC_LIMBS };
            RqRelu { p, ap, ap_limbs: take(n), neg_limbs: take(n) }
        });
        let right = match mode {
            Mode::Right(shift) => {
                let [e, half] = take(2)[..] else { unreachable!() };
                let n = limbs_for(shift);
                let (v1_limbs, v2_limbs) = (take(n), take(n));
                let u = if big { 0 } else { ACC_LIMBS };
                let (u1_limbs, u2_limbs) = (take(u), take(u));
                let big = big.then(|| RqBig { sg: take(1)[0], m: take(BIG_LIMBS), d: take(BIG_LIMBS) });
                Some(RqRight { shift, e, half, v1_limbs, v2_limbs, u1_limbs, u2_limbs, big })
            }
            _ => None,
        };
        let left_scaled = matches!(mode, Mode::Left(_)).then(|| take(1)[0]);
        let [hp, hn] = take(2)[..] else { unreachable!() };
        let hit = Some(RqHit { hp, hn, limbs: take(ACC_LIMBS) });
        let act = table.then(|| take(1)[0]);
        let wide = spec.wide().then(|| {
            let mut signed = || {
                let v = take(4);
                Signed { lo: [v[0], v[1]], hi: [v[2], v[3]] }
            };
            let out = signed();
            let left = left_scaled.is_some().then(|| (signed(), signed()));
            let half = right.is_some().then(|| {
                let v = take(2);
                [v[0], v[1]]
            });
            RqWide { out, half, left }
        });
        Self { acc: 0, out: 1, relu, right, left_scaled, hit, act, wide, total: next }
    }
}

/// The constraints of the rounding of an added activation, `ar = RNE(a / 2^s)` for a skip connection with the shift `d = -s < 0`
/// ([`SrCols`]): of a matmul row and of a row of `SkipAdd`.
fn skip_round_constraints<E: EvalAtRow>(eval: &mut E, cols: &[E::F], sc: &SrCols, d: i32, spec: &LayerSpec) {
    let c = |v: u64| E::F::from(BaseField::from((v % ((1u64 << 31) - 1)) as u32));
    let d = &d;
    let one = E::F::one();
    let pair = |l: &[usize; 2]| cols[l[0]].clone() + cols[l[1]].clone() * c(LIMB_BASE as u64);
    let (a, ar, e, hf) = (cols[sc.a].clone(), cols[sc.ar].clone(), cols[sc.e].clone(), cols[sc.hf].clone());
    let s = ((-d) as u32).clamp(1, MAX_SKIP_ROUND as u32);
    let (h, q) = (c(1u64 << (s - 1)), c(spec.qmax() as u64));
    // R0: ar in [-Q, Q] by its limb pairs (so ar * 2^s cannot wrap, and rem is an integer)
    eval.add_constraint(pair(&sc.lo) - (ar.clone() + q.clone()));
    eval.add_constraint(pair(&sc.hi) - (q.clone() - ar.clone()));
    let rem = a - ar.clone() * c(1u64 << s);
    // R1: a tie (e = 1): rem = +-2^(s-1) and ar = 2 hf is even (hf + Q by its limb pair)
    // (no constraint "e is a bit": as in the bias row, a flag that is neither 0 nor 1 makes one of v1, v2 the limbs of -1)
    eval.add_constraint(e.clone() * (rem.clone() - h.clone()) * (rem.clone() + h.clone()));
    eval.add_constraint(e.clone() * (ar - hf.clone() * c(2)));
    eval.add_constraint(pair(&sc.hp) - (hf + q));
    // R2: otherwise |rem| <= 2^(s-1) - 1
    let not_e = one.clone() - e;
    eval.add_constraint(not_e.clone() * (pair(&sc.v1) - (h.clone() - one.clone() + rem.clone())));
    eval.add_constraint(not_e * (pair(&sc.v2) - (h - one - rem)));
}

impl Kind {
    /// The columns of a float tensor component: the input of a network with wide activations has the wide ones.
    pub fn qcols(&self, kexp: i32) -> QCols {
        QCols::with(kexp, matches!(self, Kind::Tensor { which: Which::X, spec, .. } if spec.wide()))
    }

    /// The name of the kind of component (for the profile of a proof).
    pub fn name(&self) -> &'static str {
        match self {
            Kind::Matmul { .. } => "Matmul",
            Kind::Dot { .. } => "Dot",
            Kind::WRows { .. } => "WRows",
            Kind::SkipAdd { .. } => "SkipAdd",
            Kind::Tensor { which: Which::X, .. } => "Tensor X",
            Kind::Tensor { which: Which::W, .. } => "Tensor W",
            Kind::QWeights { .. } => "QWeights",
            Kind::Bias { .. } => "Bias",
            Kind::Requant { .. } => "Requant",
            Kind::Softmax { .. } => "Softmax",
            Kind::Output { .. } => "Output",
            Kind::MaxPool { .. } => "MaxPool",
            Kind::QCert { .. } => "QCert",
            Kind::BiasSide { .. } => "BiasSide",
            Kind::Table { .. } | Kind::Pow2Table | Kind::ActTable { .. } => "tables",
        }
    }

    pub fn log_size(&self) -> u32 {
        match self {
            Kind::Matmul { spec, .. } | Kind::SkipAdd { spec, .. } => log_rows(spec.matmul_rows()),
            Kind::Dot { spec, .. } => log_rows(spec.m),
            Kind::WRows { spec, .. } => log_rows(spec.k),
            Kind::Bias { spec, .. } | Kind::BiasSide { spec, .. } => log_rows(spec.n),
            Kind::Tensor { spec, which: Which::X, .. } => log_rows(spec.input_dims().0 * spec.input_dims().1),
            Kind::Tensor { spec, which: Which::W, part, .. } => log_rows(part.map_or(spec.k, |p| p.2) * spec.n),
            Kind::QWeights { spec, slots, .. } | Kind::QCert { spec, slots, .. } => log_rows((spec.k * spec.n).div_ceil(*slots)),
            Kind::Requant { spec, .. } => log_rows(spec.matmul_rows()),
            Kind::Table { groups } => log_rows(*groups as usize * TABLE_ROWS).max(TABLE_LOG_SIZE),
            Kind::Pow2Table => POW2_LOG_SIZE,
            Kind::ActTable { act, bits, .. } => log_rows(act.n_tables_bits(*bits) * table_len(*bits)),
            Kind::Softmax { spec, .. } => log_rows(spec.m),
            Kind::Output { spec, .. } | Kind::MaxPool { spec, .. } => log_rows(spec.matmul_rows()),
        }
    }

    /// The tables of the lookups (their only trace column is a multiplicity).
    pub fn is_table(&self) -> bool {
        matches!(self, Kind::Table { .. } | Kind::Pow2Table | Kind::ActTable { .. })
    }

    fn prefix(&self) -> String {
        match self {
            Kind::Matmul { layer, .. } => format!("tt_zkml_l{layer}_matmul"),
            Kind::Dot { layer, .. } => format!("tt_zkml_l{layer}_dot"),
            Kind::WRows { layer, .. } => format!("tt_zkml_l{layer}_wrows"),
            Kind::SkipAdd { layer, .. } => format!("tt_zkml_l{layer}_skipadd"),
            Kind::Tensor { layer, which: Which::X, .. } => format!("tt_zkml_l{layer}_x"),
            Kind::Tensor { layer, which: Which::W, part: None, .. } => format!("tt_zkml_l{layer}_w"),
            Kind::Tensor { layer, which: Which::W, part: Some((c, ..)), .. } => format!("tt_zkml_l{layer}_w_c{c}"),
            Kind::QWeights { layer, .. } => format!("tt_zkml_l{layer}_qw"),
            Kind::Bias { layer, .. } => format!("tt_zkml_l{layer}_bias"),
            Kind::Requant { layer, .. } => format!("tt_zkml_l{layer}_requant"),
            Kind::Table { .. } => "tt_zkml_range".to_string(),
            Kind::Pow2Table => "tt_zkml_pow2".to_string(),
            Kind::ActTable { aid, .. } => format!("tt_zkml_act{aid}"),
            Kind::Softmax { layer, .. } => format!("tt_zkml_l{layer}_softmax"),
            Kind::Output { .. } => "tt_zkml_output".to_string(),
            Kind::MaxPool { layer, .. } => format!("tt_zkml_l{layer}_maxpool"),
            Kind::QCert { layer, .. } => format!("tt_zkml_l{layer}_qcert"),
            Kind::BiasSide { layer, .. } => format!("tt_zkml_l{layer}_biasside"),
        }
    }

    pub fn pre_ids(&self) -> Vec<String> {
        if let Kind::Matmul { spec, .. } = self {
            if spec.padded() {
                // a convolution with padding: a flag per position of the window, "the row is real and this position is inside the image"
                let mut names = vec!["m".to_string(), "n".into(), "real".into(), "base".into()];
                names.extend((0..spec.taps()).map(|t| format!("in{t}")));
                return names.iter().map(|n| format!("{}_{n}", self.prefix())).collect();
            }
        }
        if let Kind::Dot { spec, .. } = self {
            // (`base`: the row of the input tensor the reads of a convolution start from; a flag per position of the window of
            // a convolution with padding, "the row is real and this position is inside the image")
            let mut names = vec!["m".to_string(), "real".into()];
            if spec.geo != Geo::Dense {
                names.push("base".into());
            }
            if spec.padded() {
                names.extend((0..spec.taps()).map(|t| format!("in{t}")));
            }
            return names.iter().map(|n| format!("{}_{n}", self.prefix())).collect();
        }
        if let Kind::QCert { spec, slots, .. } = self {
            if !spec.randomized() {
                // (per weight of the row: its row and its column in the tensor, and whether the row has it)
                return (0..*slots).flat_map(|p| [format!("{}_i{p}", self.prefix()), format!("{}_j{p}", self.prefix()), format!("{}_real{p}", self.prefix())]).collect();
            }
        }
        let names: &[&str] = match self {
            Kind::Dot { .. } => unreachable!(),
            // (the row is the input feature of its `n` weights)
            Kind::QCert { .. } => &["t", "real"],
            Kind::BiasSide { .. } => &["j", "real"],
            // (`t`: the row, also where it has no weights; `tn = t * n`: the place of its first weight in the tensor)
            Kind::WRows { .. } => &["t", "tn", "real"],
            Kind::SkipAdd { .. } => &["m", "n", "real"],
            // (`base`: the row of the input tensor the reads of a convolution start from; a fully connected layer reads row `m`)
            Kind::Matmul { spec, .. } if spec.geo != Geo::Dense => &["m", "n", "real", "base"],
            Kind::Matmul { .. } => &["m", "n", "real"],
            Kind::Tensor { .. } => &["i", "j", "mult", "real"],
            // (`idx`: the place `i * n + j` in its tensor of the first weight of the row; how often a weight of the row is read,
            // 0 where there is none: `mult` for the slots the last row still has, `mult_full` for the others)
            // (with the randomized product check: the row, which is the input feature of its weights)
            Kind::QWeights { spec, .. } if spec.randomized() => &["t"],
            Kind::QWeights { .. } => &["idx", "mult", "mult_full"],
            Kind::Bias { .. } => &["j", "real", "mult"],
            Kind::Requant { .. } => &["i", "j", "real", "mult"],
            Kind::Table { .. } => return vec![table_pre_id(), "tt_zkml_range_group".to_string()],
            Kind::Pow2Table => &["sh", "p2"],
            Kind::ActTable { .. } => &["e", "r", "out"],
            Kind::Softmax { .. } => &["i", "real", "mult"],
            Kind::Output { .. } => &["i", "j", "real"],
            Kind::MaxPool { .. } => &["i", "j", "real", "mult", "base"],
        };
        names.iter().map(|n| format!("{}_{n}", self.prefix())).collect()
    }

    /// The ids of the columns of the committed model that the component reads (tree 0): for the weights of a layer, the sign, the significand and the
    /// exponent of every float, one row per element.
    pub fn model_ids(&self) -> Vec<String> {
        match self {
            Kind::Tensor { layer, which: Which::W, part: None, .. } => ["s", "m", "e"].iter().map(|n| format!("tt_zkml_model_w{layer}_{n}")).collect(),
            Kind::Tensor { layer, which: Which::W, part: Some((c, ..)), .. } => ["s", "m", "e"].iter().map(|n| format!("tt_zkml_model_w{layer}_c{c}_{n}")).collect(),
            Kind::BiasSide { layer, .. } => ["s", "m", "e"].iter().map(|n| format!("tt_zkml_model_b{layer}_{n}")).collect(),
            Kind::QWeights { layer, slots, .. } | Kind::QCert { layer, slots, .. } => (0..*slots).map(|p| format!("tt_zkml_model_w{layer}_q{p}")).collect(),
            Kind::Bias { layer, .. } => ["s", "m", "e"].iter().map(|n| format!("tt_zkml_model_b{layer}_{n}")).collect(),
            _ => Vec::new(),
        }
    }

    /// The constant columns (tree [`CONSTANTS_TREE`]), in the order of [`Kind::pre_ids`].
    pub fn pre_cols(&self) -> Vec<PreCol> {
        let log_size = self.log_size();
        let rows = 1usize << log_size;
        let ids = self.pre_ids();
        let build = |f: &dyn Fn(usize) -> u32| (0..rows).map(f).collect_vec();
        let values: Vec<Vec<u32>> = match self {
            Kind::Matmul { spec, .. } => {
                let real = spec.matmul_rows();
                let mut cols = vec![build(&|r| if r < real { (r / spec.n) as u32 } else { 0 }), build(&|r| if r < real { (r % spec.n) as u32 } else { 0 }), build(&|r| (r < real) as u32)];
                if spec.geo != Geo::Dense {
                    // (with padding the base of a row at the upper or left edge is negative: the field element, so that
                    // `base + offset` is the row of the tensor for the positions that are inside)
                    cols.push(build(&|r| if r < real { spec.base(r / spec.n).rem_euclid((1i64 << 31) - 1) as u32 } else { 0 }));
                }
                if spec.padded() {
                    for t in 0..spec.taps() {
                        cols.push(build(&|r| (r < real && spec.tap_inside(r / spec.n, t)) as u32));
                    }
                }
                cols
            }
            Kind::Dot { spec, .. } => {
                let real = spec.m;
                let mut cols = vec![build(&|r| if r < real { r as u32 } else { 0 }), build(&|r| (r < real) as u32)];
                if spec.geo != Geo::Dense {
                    cols.push(build(&|r| if r < real { spec.base(r).rem_euclid((1i64 << 31) - 1) as u32 } else { 0 }));
                }
                if spec.padded() {
                    for t in 0..spec.taps() {
                        cols.push(build(&|r| (r < real && spec.tap_inside(r, t)) as u32));
                    }
                }
                cols
            }
            Kind::WRows { spec, .. } => vec![build(&|r| r as u32), build(&|r| if r < spec.k { (r * spec.n) as u32 } else { 0 }), build(&|r| (r < spec.k) as u32)],
            Kind::SkipAdd { spec, .. } => {
                let real = spec.matmul_rows();
                vec![build(&|r| if r < real { (r / spec.n) as u32 } else { 0 }), build(&|r| if r < real { (r % spec.n) as u32 } else { 0 }), build(&|r| (r < real) as u32)]
            }
            Kind::Bias { spec, .. } => {
                // every bias is read by the m matmul rows of its column
                vec![build(&|r| if r < spec.n { r as u32 } else { 0 }), build(&|r| (r < spec.n) as u32), build(&|r| if r < spec.n { spec.m as u32 } else { 0 })]
            }
            Kind::Tensor { spec, which, skips, part, .. } => {
                let (rows_t, cols_t) = match which {
                    Which::X => spec.input_dims(),
                    Which::W => (part.map_or(spec.k, |p| p.2), spec.n),
                };
                // (a chunk: its rows are those of the tensor from its first input feature on)
                let first = part.map_or(0, |p| p.1);
                let real = rows_t * cols_t;
                // (the input: read by the matmul rows that have it among their features, `n` of them in a fully connected layer, and
                // once by every layer that adds it; a weight: by the `m` matmul rows of its column)
                let mult = |r: usize| match which {
                    Which::X => spec.reads(r / cols_t, r % cols_t) + skips,
                    // (in a certificate, which is what `wq` means here: once, by the committed integer at its place, `Kind::QCert`)
                    Which::W if spec.wq => 1,
                    Which::W => spec.weight_reads(),
                };
                vec![
                    build(&|r| if r < real { (first + r / cols_t) as u32 } else { 0 }),
                    build(&|r| if r < real { (r % cols_t) as u32 } else { 0 }),
                    build(&|r| if r < real { mult(r) } else { 0 }),
                    build(&|r| (r < real) as u32),
                ]
            }
            Kind::QWeights { spec, .. } if spec.randomized() => vec![build(&|r| r as u32)],
            Kind::QCert { spec, .. } if spec.randomized() => vec![build(&|r| if r < spec.k { r as u32 } else { 0 }), build(&|r| (r < spec.k) as u32)],
            Kind::QCert { spec, slots, .. } => {
                let weights = spec.k * spec.n;
                (0..*slots)
                    .flat_map(|p| {
                        let at = move |r: usize| r * slots + p; // the weight of slot p of row r
                        [build(&|r| if at(r) < weights { (at(r) / spec.n) as u32 } else { 0 }), build(&|r| if at(r) < weights { (at(r) % spec.n) as u32 } else { 0 }), build(&|r| (at(r) < weights) as u32)]
                    })
                    .collect()
            }
            Kind::BiasSide { spec, .. } => vec![build(&|r| if r < spec.n { r as u32 } else { 0 }), build(&|r| (r < spec.n) as u32)],
            Kind::QWeights { spec, slots, .. } => {
                // every weight is read by the m matmul rows of its column; the last row with weights may have fewer than `slots`
                let real = (spec.k * spec.n).div_ceil(*slots);
                vec![
                    build(&|r| if r < real { (r * slots) as u32 } else { 0 }),
                    build(&|r| if r < real { spec.weight_reads() } else { 0 }),
                    build(&|r| if r + 1 < real { spec.weight_reads() } else { 0 }),
                ]
            }
            Kind::Requant { spec, consumers, next, .. } => {
                let real = spec.matmul_rows();
                vec![
                    build(&|r| if r < real { (r / spec.n) as u32 } else { 0 }),
                    build(&|r| if r < real { (r % spec.n) as u32 } else { 0 }),
                    build(&|r| (r < real) as u32),
                    build(&|r| if r < real { *consumers + next.iter().flatten().map(|n| n.reads(r / spec.n, r % spec.n)).sum::<u32>() } else { 0 }),
                ]
            }
            Kind::Table { groups } => {
                // row g * 256 + v is (g, min(v, 254)); the rows after the last copy repeat its last tuple (and are never booked)
                let real = *groups as usize * TABLE_ROWS;
                vec![
                    build(&|r| if r < real { (r % TABLE_ROWS).min(TABLE_MAX as usize) as u32 } else { TABLE_MAX }),
                    build(&|r| (r / TABLE_ROWS).min(*groups as usize - 1) as u32),
                ]
            }
            Kind::Pow2Table => vec![build(&|r| (r as u32 + 1).min(POW2_MAX_SHIFT)), build(&|r| 1u32 << (r as u32 + 1).min(POW2_MAX_SHIFT))],
            Kind::ActTable { act, bits, .. } => {
                // row e * 255 + (r + 127) is (e, r, T_e[r]) (10 bits: e * 2047 + (r + 1023)); the rows after the last one repeat it (a valid
                // tuple, like the padding of the other tables)
                let len = table_len(*bits);
                let tables: Vec<Vec<(i32, i32)>> = (0..act.n_tables_bits(*bits)).map(|e| act.table_rows_bits(e, *bits).expect("an activation with tables")).collect();
                let last = tables.len() * len - 1;
                let m31 = |v: i32| (v as i64).rem_euclid((1i64 << 31) - 1) as u32; // a negative value is p - |v|
                vec![
                    build(&|r| (r.min(last) / len) as u32),
                    build(&|r| m31(tables[r.min(last) / len][r.min(last) % len].0)),
                    build(&|r| m31(tables[r.min(last) / len][r.min(last) % len].1)),
                ]
            }
            Kind::Softmax { spec, consumers, .. } => {
                vec![build(&|r| if r < spec.m { r as u32 } else { 0 }), build(&|r| (r < spec.m) as u32), build(&|r| if r < spec.m { *consumers } else { 0 })]
            }
            Kind::Output { spec, .. } => {
                let real = spec.matmul_rows();
                vec![build(&|r| if r < real { (r / spec.n) as u32 } else { 0 }), build(&|r| if r < real { (r % spec.n) as u32 } else { 0 }), build(&|r| (r < real) as u32)]
            }
            Kind::MaxPool { spec, consumers, next, .. } => {
                let real = spec.matmul_rows();
                vec![
                    build(&|r| if r < real { (r / spec.n) as u32 } else { 0 }),
                    build(&|r| if r < real { (r % spec.n) as u32 } else { 0 }),
                    build(&|r| (r < real) as u32),
                    build(&|r| if r < real { *consumers + next.iter().flatten().map(|n| n.reads(r / spec.n, r % spec.n)).sum::<u32>() } else { 0 }),
                    build(&|r| if r < real { spec.base(r / spec.n) as u32 } else { 0 }),
                ]
            }
        };
        ids.into_iter().zip(values).map(|(id, values)| PreCol { id, log_size, values }).collect()
    }

    pub fn n_cols(&self) -> usize {
        match self {
            Kind::Matmul { spec, skip, .. } => 2 * spec.k + 1 + spec.bias as usize + skip.is_some() as usize + if skip.is_some_and(|(_, d)| d < 0) { SrCols::EXTRA } else { 0 },
            Kind::Dot { spec, .. } => spec.k + spec.n,
            Kind::WRows { spec, .. } => spec.n,
            Kind::SkipAdd { skip, .. } => 3 + if skip.1 < 0 { SrCols::EXTRA } else { 0 },
            Kind::Bias { .. } => BCols::new().total,
            Kind::Tensor { kexp, .. } => self.qcols(*kexp).total,
            // (none: its lookups read the committed columns; until 2026-12-19 it had a copy of each in the trace)
            Kind::QWeights { .. } | Kind::BiasSide { .. } => 0,
            // (one column of zeros: the part of a certificate over the integers has nothing else in its trace, and a proof
            // has no empty tree)
            Kind::QCert { .. } => 1,
            Kind::Requant { spec, .. } => RqCols::new(spec).total,
            Kind::Table { .. } | Kind::Pow2Table | Kind::ActTable { .. } => 1,
            Kind::Softmax { spec, .. } => SmCols::of(spec).total,
            Kind::Output { spec, .. } => OutCols::of(spec.bits).total,
            Kind::MaxPool { .. } => MpCols::TOTAL,
        }
    }

    /// The lookups of a row, in the order the LogUp fractions are batched in pairs.
    pub(super) fn uses(&self) -> Vec<Use> {
        match self {
            Kind::Matmul { layer, spec, skip } => {
                let k = spec.k;
                let mut uses = Vec::with_capacity(2 * k + 3);
                for kk in 0..k {
                    // input feature kk: element (m, kk) of the input, or, with a geometry, the element at `base + offset` in the
                    // column of its channel (the row's own output channel for a depthwise convolution)
                    let (offset, column) = spec.read(kk);
                    let i = if spec.geo == Geo::Dense { Src::Pre(0) } else { Src::PreAdd(3, offset as u32) };
                    let j = column.map_or(Src::Pre(1), |c| Src::Const(c as u32));
                    // (with padding: read only where the position of the window is inside the image; the value is 0 elsewhere)
                    let num = if spec.padded() { Num::Pre(4 + kk % spec.taps()) } else { Num::Pre(2) };
                    uses.push(Use::Tensor { tag: tag_x(spec.input_from.map_or(*layer, |s| s as usize + 1)), i, j, value: Src::Col(kk), num });
                    // weight (kk, n): by its row and column, or (weights committed quantized) by its place `kk * n + j` alone
                    let (wi, wj) = if spec.wq { (Src::Const(0), Src::PreAdd(1, (kk * spec.n) as u32)) } else { (Src::Const(kk as u32), Src::Pre(1)) };
                    uses.push(Use::Tensor { tag: tag_w(*layer), i: wi, j: wj, value: Src::Col(k + kk), num: Num::Pre(2) });
                }
                uses.push(Use::Tensor { tag: tag_acc(*layer), i: Src::Pre(0), j: Src::Pre(1), value: Src::Col(2 * k), num: Num::NegPre(2) });
                // a real row reads the bias of its column, and the activation its skip connection adds: element (i, j) of the output of
                // the source layer (which that layer yields under the tag of the next layer's input; the input of the network: tag_x(0))
                if spec.bias {
                    uses.push(Use::Tensor { tag: tag_b(*layer), i: Src::Const(0), j: Src::Pre(1), value: Src::Col(2 * k + 1), num: Num::Pre(2) });
                }
                if let Some((src, d)) = skip {
                    let col = 2 * k + 1 + spec.bias as usize;
                    // (a negative shift: what is read from the source is the activation `a`; the column the row adds is its rounding,
                    // tied to it by the constraints of `SrCols`, whose limbs are looked up in the range table)
                    let sc = SrCols::at(col);
                    let read = if *d < 0 { sc.a } else { col };
                    uses.push(Use::Tensor { tag: tag_x((*src + 1) as usize), i: Src::Pre(0), j: Src::Pre(1), value: Src::Col(read), num: Num::Pre(2) });
                    if *d < 0 {
                        uses.extend(sc.v1.iter().chain(&sc.v2).chain(&sc.lo).chain(&sc.hi).chain(&sc.hp).map(|&i| Use::Range { value: Src::Col(i), offset: 0 }));
                    }
                }
                uses
            }
            Kind::Dot { layer, spec, skip } => {
                let (k, n) = (spec.k, spec.n);
                let mut uses = Vec::with_capacity(k + n);
                for kk in 0..k {
                    // input feature kk, as a matmul row reads it: element (m, kk) of the input, or the element at `base + offset`
                    // in the column of its channel; with padding only where the position of the window is inside the image
                    let (offset, column) = spec.read(kk);
                    let i = if spec.geo == Geo::Dense { Src::Pre(0) } else { Src::PreAdd(2, offset as u32) };
                    let j = Src::Const(column.expect("a depthwise convolution has no Dot") as u32);
                    let num = if spec.padded() { Num::Pre(3 + kk % spec.taps()) } else { Num::Pre(1) };
                    uses.push(Use::Tensor { tag: tag_x(spec.input_from.map_or(*layer, |s| s as usize + 1)), i, j, value: Src::Col(kk), num });
                }
                let tag = if skip.is_some() { tag_dot(*layer) } else { tag_acc(*layer) };
                uses.extend((0..n).map(|j| Use::Tensor { tag, i: Src::Pre(0), j: Src::Const(j as u32), value: Src::Col(k + j), num: Num::NegPre(1) }));
                uses
            }
            Kind::WRows { layer, spec } => {
                // weight (t, j): by its row and column, or (weights committed quantized) by its place `t * n + j`
                let mut uses = (0..spec.n)
                    .map(|j| {
                        let (wi, wj) = if spec.wq { (Src::Const(0), Src::PreAdd(1, j as u32)) } else { (Src::Pre(0), Src::Const(j as u32)) };
                        Use::Tensor { tag: tag_w(*layer), i: wi, j: wj, value: Src::Col(j), num: Num::Pre(2) }
                    })
                    .collect_vec();
                uses.push(Use::U { layer: *layer as u32, cols: spec.n });
                uses
            }
            Kind::SkipAdd { layer, skip: (src, d), .. } => {
                // columns: dot, acc, the added value (and its rounding)
                let sc = SrCols::at(2);
                let read = if *d < 0 { sc.a } else { 2 };
                let mut uses = vec![
                    Use::Tensor { tag: tag_dot(*layer), i: Src::Pre(0), j: Src::Pre(1), value: Src::Col(0), num: Num::Pre(2) },
                    Use::Tensor { tag: tag_acc(*layer), i: Src::Pre(0), j: Src::Pre(1), value: Src::Col(1), num: Num::NegPre(2) },
                    Use::Tensor { tag: tag_x((*src + 1) as usize), i: Src::Pre(0), j: Src::Pre(1), value: Src::Col(read), num: Num::Pre(2) },
                ];
                if *d < 0 {
                    uses.extend(sc.v1.iter().chain(&sc.v2).chain(&sc.lo).chain(&sc.hi).chain(&sc.hp).map(|&i| Use::Range { value: Src::Col(i), offset: 0 }));
                }
                uses
            }
            Kind::Bias { layer, spec, .. } => {
                let b = BCols::new();
                let range0 = |i: usize| Use::Range { value: Src::Col(i), offset: 0 };
                let mut uses = vec![
                    // the bias is read by the matmul rows of its column; or, with the randomized check, it is a term of `beta`
                    if spec.randomized() {
                        Use::BiasCoef { layer: *layer as u32, col: b.q, real: 1, j: Src::Pre(0) }
                    } else {
                        Use::Tensor { tag: tag_b(*layer), i: Src::Const(0), j: Src::Pre(0), value: Src::Col(b.q), num: Num::NegPre(2) }
                    },
                    Use::Pow2 { sh: Src::Col(b.sh), p2: Src::Col(b.p2) },
                    Use::Pow2 { sh: Src::Col(b.sh2), p2: Src::Col(b.n2) },
                    range0(b.diff),
                ];
                uses.extend(b.ml.iter().chain(&b.qal).chain(&b.half).chain(&b.v1).chain(&b.v2).chain(&b.nowrap).chain(&b.top).map(|&i| range0(i)));
                uses
            }
            Kind::QWeights { layer, spec, slots } if spec.randomized() => {
                // every weight of the row is a weight, -127 ..= 127; the row hands their combination u_t to the product check
                // (the committed columns themselves: the component has no trace column. A row without weights holds zeros.)
                let mut uses = (0..*slots).map(|p| Use::Range { value: Src::Model(p), offset: OFFSET }).collect_vec();
                uses.push(Use::U { layer: *layer as u32, cols: *slots });
                uses
            }
            Kind::QWeights { layer, spec, slots } => {
                // every weight of the row at its place, as often as the matmul rows read it; and it is a weight: -127 ..= 127
                let in_last = spec.k * spec.n - ((spec.k * spec.n).div_ceil(*slots) - 1) * slots; // the weights of the last row
                (0..*slots)
                    .flat_map(|p| {
                        let num = Num::NegPre(if p < in_last { 1 } else { 2 });
                        [Use::Tensor { tag: tag_w(*layer), i: Src::Const(0), j: Src::PreAdd(0, p as u32), value: Src::Model(p), num }, Use::Range { value: Src::Model(p), offset: OFFSET }]
                    })
                    .collect()
            }
            Kind::Tensor { layer, which, kexp, tid, .. } => {
                let tag = match which {
                    Which::X => tag_x(*layer),
                    Which::W => tag_w(*layer),
                };
                let c = self.qcols(*kexp);
                let wide = c.nz.as_ref().and_then(|n| n.wide.as_ref());
                let mut uses = Vec::new();
                if *which == Which::X {
                    // the input is public: every element consumes the verifier's float. The weights are pinned to the committed model instead
                    // (equality constraints with the columns of tree 0).
                    uses.push(Use::Float { tag: *tid, i: Src::Pre(0), j: Src::Pre(1), s: Src::Col(c.s), m: Src::Col(c.m), ep: Src::Col(c.ep), num: Num::Pre(3) });
                }
                uses.push(Use::Tensor { tag, i: Src::Pre(0), j: Src::Pre(1), value: Src::Col(c.q), num: Num::NegPre(2) });
                if wide.is_none() {
                    // (an all-zero tensor: q = 0 by a constraint, and this lookup is harmless. A wide one: q = +-qa with qa in [0, 1023], below.)
                    uses.push(Use::Range { value: Src::Col(c.q), offset: OFFSET });
                }
                if let Some(n) = &c.nz {
                    let range0 = |i: usize| Use::Range { value: Src::Col(i), offset: 0 };
                    uses.push(Use::Pow2 { sh: Src::Col(n.sh), p2: Src::Col(n.p2) });
                    if let Some(w) = wide {
                        // qa and g = 1023 - qa by their limbs, the tie's half by its limbs, and qa * 2^sh below the modulus
                        uses.extend([range0(n.diff), range0(n.hs)]);
                        uses.extend(w.qa.iter().chain(&w.g).chain(&w.half).chain(&w.nowrap).map(|&i| range0(i)));
                        uses.push(Use::Pow2 { sh: Src::Col(w.sh2), p2: Src::Col(w.n2) });
                    } else {
                        uses.extend([range0(n.qa), range0(n.g), range0(n.diff), range0(n.hs)]);
                        uses.push(Use::Range { value: Src::Col(n.half), offset: OFFSET });
                    }
                    uses.extend(n.v1.iter().chain(&n.v2).chain(&n.rn).chain(&n.hv).chain(&n.ml).map(|&i| range0(i)));
                    uses.push(Use::Tensor { tag: tag_fhit(*tid), i: Src::Const(0), j: Src::Const(0), value: Src::Const(0), num: Num::Col(n.h) });
                }
                uses
            }
            Kind::Requant { layer, spec, act, .. } => {
                let c = RqCols::new(spec);
                // the output of the layer, which the next matmul reads: the requantized value, or its table activation
                let output = c.act.unwrap_or(c.out);
                let mut uses = vec![
                    Use::Tensor { tag: tag_acc(*layer), i: Src::Pre(0), j: Src::Pre(1), value: Src::Col(c.acc), num: Num::Pre(2) },
                    // (a softmax layer hands its requantized values to its softmax component instead of the next layer)
                    Use::Tensor {
                        tag: if spec.act == Activation::Softmax { tag_pre(*layer) } else { tag_x(*layer + 1) },
                        i: Src::Pre(0),
                        j: Src::Pre(1),
                        value: Src::Col(output),
                        num: Num::NegPre(3),
                    },
                ];
                let limbs = |idx: &[usize]| idx.iter().map(|&i| Use::Range { value: Src::Col(i), offset: 0 }).collect_vec();
                let signed = |s: &Signed| limbs(&[s.lo[0], s.lo[1], s.hi[0], s.hi[1]]);
                match &c.wide {
                    Some(w) => uses.extend(signed(&w.out)),
                    None => uses.push(Use::Range { value: Src::Col(c.out), offset: OFFSET }),
                }
                if let Some(r) = &c.relu {
                    uses.extend(limbs(&r.ap_limbs));
                    uses.extend(limbs(&r.neg_limbs));
                }
                if let Some(r) = &c.right {
                    match c.wide.as_ref().and_then(|w| w.half) {
                        Some(h) => uses.extend(limbs(&h)),
                        None => uses.push(Use::Range { value: Src::Col(r.half), offset: OFFSET }),
                    }
                    uses.extend(limbs(&r.v1_limbs));
                    uses.extend(limbs(&r.v2_limbs));
                    uses.extend(limbs(&r.u1_limbs));
                    uses.extend(limbs(&r.u2_limbs));
                    if let Some(b) = &r.big {
                        // (the top limb of each is held to 0, 1, 2 by a constraint, not by the table)
                        uses.extend(limbs(&b.m[..ACC_LIMBS]));
                        uses.extend(limbs(&b.d[..ACC_LIMBS]));
                    }
                } else if let Some(sa) = c.left_scaled {
                    // the raw accumulator is at most 127 (wide: 1023) in magnitude, so `acc * 2^ko` cannot wrap, and `|acc| * 2^ko <= 127`
                    // (1023) also under a ReLU
                    match c.wide.as_ref().and_then(|w| w.left.as_ref()) {
                        Some((a, s)) => {
                            uses.extend(signed(a));
                            uses.extend(signed(s));
                        }
                        None => {
                            uses.push(Use::Range { value: Src::Col(c.acc), offset: OFFSET });
                            uses.push(Use::Range { value: Src::Col(sa), offset: OFFSET });
                        }
                    }
                }
                if let Some(h) = &c.hit {
                    uses.extend(limbs(&h.limbs));
                    uses.push(Use::Tensor { tag: tag_hit(*layer), i: Src::Const(0), j: Src::Const(0), value: Src::Const(0), num: Num::Sum(h.hp, h.hn) });
                }
                if let (Some(a), Some(col)) = (act, c.act) {
                    // every row (padding rows too: they hold r = 0 and T[0]) is a row of the table of the layer's exponent
                    uses.push(Use::Act { aid: a.aid, eidx: a.eidx, r: Src::Col(c.out), out: Src::Col(col), offset: spec.qmax() as u32 });
                }
                uses
            }
            // every committed integer of the row is consumed at its place in the tensor (a row without weights: `real` is 0)
            Kind::QCert { layer, spec, slots, .. } if spec.randomized() => (0..*slots).map(|j| Use::Tensor { tag: tag_w(*layer), i: Src::Pre(0), j: Src::Const(j as u32), value: Src::Model(j), num: Num::Pre(1) }).collect(),
            Kind::QCert { layer, slots, .. } => (0..*slots).map(|p| Use::Tensor { tag: tag_w(*layer), i: Src::Pre(3 * p), j: Src::Pre(3 * p + 1), value: Src::Model(p), num: Num::Pre(3 * p + 2) }).collect(),
            Kind::BiasSide { layer, yields, .. } => {
                vec![Use::Float { tag: *layer as u32, i: Src::Const(0), j: Src::Pre(0), s: Src::Model(0), m: Src::Model(1), ep: Src::Model(2), num: if *yields { Num::NegPre(1) } else { Num::Pre(1) } }]
            }
            Kind::Table { .. } => vec![Use::RangeYield { group: Src::Pre(1), value: Src::Pre(0), num: Num::NegCol(0) }],
            Kind::Pow2Table => vec![Use::Pow2Yield { sh: Src::Pre(0), p2: Src::Pre(1), num: Num::NegCol(0) }],
            Kind::ActTable { aid, .. } => vec![Use::ActYield { aid: *aid, e: Src::Pre(0), r: Src::Pre(1), out: Src::Pre(2), num: Num::NegCol(0) }],
            Kind::MaxPool { layer, spec, .. } => {
                let mut uses = Vec::with_capacity(13);
                // the four inputs: the window of the row, in the row's own channel
                for kk in 0..4 {
                    uses.push(Use::Tensor { tag: tag_x(spec.input_from.map_or(*layer, |s| s as usize + 1)), i: Src::PreAdd(4, spec.read(kk).0 as u32), j: Src::Pre(1), value: Src::Col(MpCols::X + kk), num: Num::Pre(2) });
                }
                // the output of the layer, to whoever reads it
                uses.push(Use::Tensor { tag: tag_x(*layer + 1), i: Src::Pre(0), j: Src::Pre(1), value: Src::Col(MpCols::O), num: Num::NegPre(3) });
                uses.extend((0..8).map(|t| Use::Range { value: Src::Col(MpCols::D + t), offset: 0 }));
                uses
            }
            Kind::Output { spec, tag, .. } => {
                let c = OutCols::of(spec.bits);
                // the integer output is read once (the last layer yields it once); the float is yielded once, to the verifier
                let mut uses = vec![
                    Use::Tensor { tag: tag_x((*tag - 1) as usize), i: Src::Pre(0), j: Src::Pre(1), value: Src::Col(c.o), num: Num::Pre(2) },
                    Use::Float { tag: *tag, i: Src::Pre(0), j: Src::Pre(1), s: Src::Col(c.sg), m: Src::Col(c.m), ep: Src::Col(c.ep), num: Num::NegPre(2) },
                ];
                uses.extend(c.u1.iter().chain(&c.u2).map(|&i| Use::Range { value: Src::Col(i), offset: 0 }));
                uses
            }
            Kind::Softmax { layer, spec, eidx, .. } => {
                let c = SmCols::of(spec);
                let aid = act_table_id(&spec.act, *layer);
                let mut uses = Vec::with_capacity(spec.n * (11 + 2 * ACC_LIMBS) + ACC_LIMBS);
                if let Some(sl) = &c.s_limbs {
                    uses.extend(sl.iter().map(|&i| Use::Range { value: Src::Col(i), offset: 0 }));
                }
                for j in 0..spec.n {
                    let f = c.feature(j);
                    let range0 = |i: usize| Use::Range { value: Src::Col(i), offset: 0 };
                    // r_j from the requantization of the layer (a real row consumes it once), out_j to the next layer or the public output
                    uses.push(Use::Tensor { tag: tag_pre(*layer), i: Src::Pre(0), j: Src::Const(j as u32), value: Src::Col(f.r), num: Num::Pre(1) });
                    uses.push(Use::Tensor { tag: tag_x(*layer + 1), i: Src::Pre(0), j: Src::Const(j as u32), value: Src::Col(f.out), num: Num::NegPre(2) });
                    // E_j = exp_table[d_j] (which also puts d_j in 0 ..= 254; 10 bits: 0 ..= 2046)
                    uses.push(Use::Act { aid, eidx: *eidx, r: Src::Col(f.d), out: Src::Col(f.e), offset: 0 });
                    match &f.wide {
                        // out_j and g_j = 1023 - out_j by their limbs, and the limbs of t_j (see `SmWide`)
                        Some(w) => uses.extend(w.out.iter().chain(&w.g).chain(&w.t).map(|&i| range0(i))),
                        None => uses.extend([range0(f.out), range0(f.g)]),
                    }
                    uses.extend(f.rem.iter().chain(&f.rb).map(|&i| range0(i)));
                }
                uses
            }
        }
    }

    /// The polynomial constraints of a row. `pre` and `cols` are the preprocessed and the trace columns at the row, in the order of their ids / indices.
    fn constraints<E: EvalAtRow>(&self, eval: &mut E, pre: &[E::F], model: &[E::F], cols: &[E::F]) {
        let c = |v: u64| E::F::from(BaseField::from((v % ((1u64 << 31) - 1)) as u32));
        let limb_sum = |idx: &[usize]| -> E::F {
            let mut base = 1u32;
            let mut sum = E::F::zero();
            for &i in idx {
                sum = sum + cols[i].clone() * c(base as u64);
                base *= LIMB_BASE;
            }
            sum
        };
        match self {
            Kind::Matmul { spec, skip, .. } => {
                // acc = x @ w + b + a * 2^d. No wrap: |x @ w| <= 127 * 127 * MAX_K < 2^29 (1023 * 127 * MAX_K_WIDE < 2^28 with wide
                // activations), |b| < 2^23 (the bias row), |a| * 2^d <= 1023 * 2^20 < 2^30 only for a layer of at most MAX_K_SKIP inputs
                // (a is an activation, range checked where it is made; d <= MAX_SKIP_SHIFT), and the accumulator itself is bounded by the
                // requantization that reads it, 127 * 2^MAX_SHIFT: the sum of the four stays below p (the assertions at `MAX_K`).
                let k = spec.k;
                let dot = (0..k).map(|kk| cols[kk].clone() * cols[k + kk].clone()).reduce(|a, b| a + b).expect("K >= 1");
                let mut sum = dot;
                if spec.bias {
                    sum = sum + cols[2 * k + 1].clone();
                }
                if let Some((_, d)) = skip {
                    // (d < 0: the column is the rounded activation, added as it is)
                    sum = sum + cols[2 * k + 1 + spec.bias as usize].clone() * c(1u64 << (*d).clamp(0, MAX_SKIP_SHIFT as i32));
                }
                eval.add_constraint(cols[2 * k].clone() - sum);
                if spec.padded() {
                    // a position of the window in the padding contributes nothing: its x is 0 (it is not looked up, so nothing else
                    // says what it is). Also on a padding ROW, whose flags are all 0.
                    for kk in 0..k {
                        eval.add_constraint(cols[kk].clone() * (E::F::one() - pre[4 + kk % spec.taps()].clone()));
                    }
                }
                if let Some((_, d)) = skip.filter(|(_, d)| *d < 0) {
                    // ar = RNE(a / 2^s), see `SrCols`. Every constraint also holds on a padding row (a = ar = 0: the rounding of 0), where
                    // nothing is read.
                    skip_round_constraints(eval, cols, &SrCols::of(spec), d, spec);
                }
            }
            Kind::Dot { spec, .. } => {
                // (the product check itself needs the random values: `NetEval::evaluate`)
                if spec.padded() {
                    // a position of the window in the padding contributes nothing: its x is 0, also on a padding row
                    for kk in 0..spec.k {
                        eval.add_constraint(cols[kk].clone() * (E::F::one() - pre[3 + kk % spec.taps()].clone()));
                    }
                }
            }
            Kind::WRows { .. } => {}
            Kind::SkipAdd { spec, skip: (_, d), .. } => {
                // acc = dot + a * 2^d (d < 0: the column is the rounded activation, added as it is). No wrap: the bounds of a
                // matmul row, whose sum this is in two steps (`dot` is the field element of `x @ w + b`, by the product check).
                eval.add_constraint(cols[1].clone() - (cols[0].clone() + cols[2].clone() * c(1u64 << (*d).clamp(0, MAX_SKIP_SHIFT as i32))));
                if *d < 0 {
                    skip_round_constraints(eval, cols, &SrCols::at(2), *d, spec);
                }
            }
            Kind::Bias { kexp, .. } => {
                // One bias: q = RNE(float * 2^kexp) from the committed float (s, m, e'), see `BCols`.
                let b = BCols::new();
                let one = E::F::one();
                let (q, sgn, m, ep) = (cols[b.q].clone(), cols[b.s].clone(), cols[b.m].clone(), cols[b.ep].clone());
                // B0: the float is the committed one; it is made well formed here: s a bit, m by its limbs
                if let [ms, mm, me] = model {
                    eval.add_constraint(sgn.clone() - ms.clone());
                    eval.add_constraint(m.clone() - mm.clone());
                    eval.add_constraint(ep.clone() - me.clone());
                }
                eval.add_constraint(sgn.clone() * (sgn.clone() - one.clone()));
                eval.add_constraint(m.clone() - limb_sum(&b.ml));
                // B1: q = (-1)^s qa, qa >= 0 by its limbs
                let (qa, p2, sh, cl, diff, r) = (cols[b.qa].clone(), cols[b.p2].clone(), cols[b.sh].clone(), cols[b.c].clone(), cols[b.diff].clone(), cols[b.r].clone());
                eval.add_constraint(qa.clone() - limb_sum(&b.qal));
                eval.add_constraint(q - qa.clone() * (one.clone() - sgn * c(2)));
                // B2: the shift, raw = 150 - e' - kexp: sh = raw in 1 ..= 24 (diff = 24 - raw >= 0), or a float that rounds to 0 (raw >= 25:
                // c = 1, qa = 0, sh = 25, diff = raw - 25 >= 0). (sh, p2) is a row of the power-of-two table: there is no row for raw < 1.
                let signed = |v: i64| -> E::F { E::F::from(BaseField::from(v.rem_euclid((1i64 << 31) - 1) as u32)) };
                let raw = signed(150 - *kexp as i64) - ep;
                // (no constraint "cl is a bit": for a cl that is neither 0 nor 1 both branches below bind, sh = raw = 25 and
                // diff = 24 - raw = -1 = raw - 25 = 0 at once: no row. Audit 17.5; the row test offers such flags.)
                eval.add_constraint((one.clone() - cl.clone()) * (sh.clone() - raw.clone()));
                eval.add_constraint((one.clone() - cl.clone()) * (diff.clone() - (c(24) - raw.clone())));
                eval.add_constraint(cl.clone() * (sh.clone() - c(POW2_MAX_SHIFT as u64)));
                eval.add_constraint(cl.clone() * (diff - (raw - c(POW2_MAX_SHIFT as u64))));
                eval.add_constraint(cl * qa.clone());
                // B3: qa * 2^sh stays below the modulus: n2 = 2^(26 - sh) (the table), n2 - 1 - qa >= 0 (limbs)
                eval.add_constraint(cols[b.sh2].clone() - (c(26) - sh));
                eval.add_constraint(limb_sum(&b.nowrap) - (cols[b.n2].clone() - one.clone() - qa.clone()));
                // B3': qa <= 2^23 - 1 (both sides are sums of four limbs, below 2^29: no wrap)
                eval.add_constraint(limb_sum(&b.top) - (c(BIAS_QMAX as u64) - qa.clone()));
                // B4: m = qa * 2^sh + r, round half to even: |r| <= 2^(sh-1) - 1, or a tie (r = +-2^(sh-1)) with an even qa
                eval.add_constraint(r.clone() - (m - qa.clone() * p2.clone()));
                let half_p2 = p2 * c(1 << 30); // 2^(sh-1): the inverse of 2 is 2^30 in M31
                let e = cols[b.e].clone();
                // (no constraint "e is a bit": for an e that is neither 0 nor 1 the tie and the no-tie constraints all bind, r = +-2^(sh-1)
                // and both 2^(sh-1) - 1 +- r sums of limbs, one of which is -1: no row. Audit 17.5; the row test offers such flags.)
                eval.add_constraint(e.clone() * (r.clone() - half_p2.clone()) * (r.clone() + half_p2.clone()));
                eval.add_constraint(e.clone() * (qa - limb_sum(&b.half) * c(2)));
                let not_e = one.clone() - e;
                eval.add_constraint(not_e.clone() * (limb_sum(&b.v1) - (half_p2.clone() - one.clone() + r.clone())));
                eval.add_constraint(not_e * (limb_sum(&b.v2) - (half_p2 - one - r)));
            }
            Kind::Table { .. } | Kind::Pow2Table | Kind::ActTable { .. } => {}
            Kind::MaxPool { .. } => {
                // The maximum of four inputs: see `MpCols`.
                let one = E::F::one();
                let o = cols[MpCols::O].clone();
                let (mut chosen, mut picked) = (E::F::zero(), E::F::zero());
                for i in 0..4 {
                    let (x, s) = (cols[MpCols::X + i].clone(), cols[MpCols::S + i].clone());
                    eval.add_constraint(s.clone() * (s.clone() - one.clone()));
                    chosen = chosen + s.clone();
                    picked = picked + s * (o.clone() - x.clone());
                    // o - x_i is the value of its two limbs: not negative
                    let d = cols[MpCols::D + 2 * i].clone() + cols[MpCols::D + 2 * i + 1].clone() * c(LIMB_BASE as u64);
                    eval.add_constraint(d - (o.clone() - x));
                }
                eval.add_constraint(chosen - one);
                eval.add_constraint(picked);
            }
            Kind::Output { spec, eout, .. } => {
                // The float `o * 2^-E` of an integer output `o`, as (sign, significand, biased exponent): see `OutCols`.
                let oc = OutCols::of(spec.bits);
                let one = E::F::one();
                let signed = |v: i64| -> E::F { E::F::from(BaseField::from(v.rem_euclid((1i64 << 31) - 1) as u32)) };
                let pair = |l: &[usize; 2]| cols[l[0]].clone() + cols[l[1]].clone() * c(LIMB_BASE as u64);
                let (o, sg, a, m, ep) = (cols[oc.o].clone(), cols[oc.sg].clone(), cols[oc.a].clone(), cols[oc.m].clone(), cols[oc.ep].clone());
                // O1, O2: the sign and the magnitude
                eval.add_constraint(sg.clone() * (sg.clone() - one.clone()));
                eval.add_constraint(a.clone() - (one.clone() - sg.clone() * c(2)) * o);
                // O3: one flag z_k is set: k is the number of bits of the magnitude
                let (mut flags, mut lo, mut hi, mut scale, mut e_of) = (E::F::zero(), E::F::zero(), E::F::zero(), E::F::zero(), E::F::zero());
                for (k, &zi) in oc.z.iter().enumerate() {
                    let z = cols[zi].clone();
                    eval.add_constraint(z.clone() * (z.clone() - one.clone()));
                    flags = flags + z.clone();
                    if k == 0 {
                        // O4: a zero is +0.0, whose biased exponent is written as 1
                        eval.add_constraint(sg.clone() * z.clone());
                        e_of = e_of + z;
                    } else {
                        lo = lo + z.clone() * c(1u64 << (k - 1));
                        hi = hi + z.clone() * c((1u64 << k) - 1);
                        scale = scale + z.clone() * c(1u64 << (24 - k));
                        e_of = e_of + z * signed(126 + k as i64 - *eout as i64);
                    }
                }
                eval.add_constraint(flags - one);
                // O5, O6: 2^(k-1) <= a <= 2^k - 1 (k = 0: a = 0), both differences by their limb pairs
                eval.add_constraint(pair(&oc.u1) - (a.clone() - lo));
                eval.add_constraint(pair(&oc.u2) - (hi - a.clone()));
                // O7, O8: the significand, normalized to 24 bits, and the biased exponent
                eval.add_constraint(m - a * scale);
                eval.add_constraint(ep - e_of);
            }
            Kind::Softmax { spec, .. } => {
                // One row of the batch. With mx the largest r_j, d_j = mx - r_j, E_j = exp_table[d_j] (a lookup), S = sum E_j:
                //   out_j = min(q_j, 127),  q_j = floor((256 E_j + S) / (2 S)).
                // Every constraint also holds on a padding row, which is the softmax of a row of zeros (nothing is consumed or yielded there).
                // 10-bit activations: out_j = min(q_j, 1023), q_j = floor((2048 E_j + S) / (2 S)), with the ranges by limbs and the bound of
                // `SmWide` that keeps the division in the integers.
                let sc = SmCols::of(spec);
                let one = E::F::one();
                let (mx, s) = (cols[sc.mx].clone(), cols[sc.s].clone());
                let (mut z_sum, mut e_sum) = (E::F::zero(), E::F::zero());
                let qmax = spec.qmax() as u64;
                let pair = |l: &[usize; 2]| cols[l[0]].clone() + cols[l[1]].clone() * c(LIMB_BASE as u64);
                // W0: S = S_low + 2^14 S_top by its limbs (S is the sum of at most 1024 table entries of at most 4096: no wrap on either side)
                let s_top = sc.s_limbs.map(|sl| {
                    eval.add_constraint(s.clone() - limb_sum(&sl));
                    pair(&[sl[2], sl[3]])
                });
                for j in 0..spec.n {
                    let f = sc.feature(j);
                    let (d, z, e, cl, out) = (cols[f.d].clone(), cols[f.z].clone(), cols[f.e].clone(), cols[f.c].clone(), cols[f.out].clone());
                    // S0: d_j = mx - r_j. The lookup of (d_j, E_j) puts d_j in [0, 254], so mx >= r_j for every j (r_j is an int8 from the requantization)
                    eval.add_constraint(d.clone() - (mx.clone() - cols[f.r].clone()));
                    // S1, S2: z_j is a bit and marks an element with d_j = 0; S3 (below): exactly one is marked, so mx is attained: it is the largest
                    eval.add_constraint(z.clone() * (z.clone() - one.clone()));
                    eval.add_constraint(z.clone() * d);
                    z_sum = z_sum + z;
                    e_sum = e_sum + e.clone();
                    // S5: the division. 256 E_j + S = 2 S q_j + rem_j with 0 <= rem_j <= 2S - 1 (both limb checked). No wrap: S <= 1024 * 4096 = 2^22
                    // and q_j <= 128 (S7), so the right side is below 2^30 + 2^23.
                    let q = out.clone() + cl.clone();
                    let rem = limb_sum(&f.rem);
                    eval.add_constraint(e * c(2 * (qmax + 1)) + s.clone() - s.clone() * q.clone() * c(2) - rem.clone());
                    if let (Some(w), Some(top)) = (&f.wide, &s_top) {
                        // W1: t_j = q_j * S_top, at most 32766 by its limbs: 2 S q_j stays below the modulus. W2, W3: out_j and g_j by limbs.
                        eval.add_constraint(pair(&w.t) - q.clone() * top.clone());
                        eval.add_constraint(out.clone() - pair(&w.out));
                        eval.add_constraint(cols[f.g].clone() - pair(&w.g));
                    }
                    eval.add_constraint(limb_sum(&f.rb) - (s.clone() * c(2) - one.clone() - rem));
                    // S6, S7: out_j = min(q_j, 127). c_j is a bit that can only be set if q_j = 128; g_j = 127 - out_j >= 0 and out_j >= 0 (range
                    // checked), so out_j is in [0, 127] and q_j in [0, 128].
                    eval.add_constraint(cl.clone() * (cl.clone() - one.clone()));
                    eval.add_constraint(cl * (q - c(qmax + 1)));
                    eval.add_constraint(cols[f.g].clone() - (c(qmax) - out));
                }
                // S3: exactly one element is marked as the largest; S4: S is the sum of the E_j (at least 4096: the marked element has d = 0)
                eval.add_constraint(z_sum - one);
                eval.add_constraint(s - e_sum);
            }
            // (no constraint: the values of its lookups ARE the committed columns, tree 0; where the commitment has no weight it holds 0)
            Kind::QWeights { .. } | Kind::BiasSide { .. } => {}
            Kind::QCert { .. } => eval.add_constraint(cols[0].clone()),
            Kind::Tensor { kexp, .. } => {
                let qc = self.qcols(*kexp);
                let one = E::F::one();
                // The float (s, m, e'): for the input it is pinned to the verifier's public float by the lookup; for the weights it is the committed
                // model (tree 0), row by row. A committed float is not known to the verifier, so the constraints make it well formed themselves: s is
                // a bit, and (below) m is limb checked and the range checks of the shift bound e'.
                let (q, sgn, m, ep) = (cols[qc.q].clone(), cols[qc.s].clone(), cols[qc.m].clone(), cols[qc.ep].clone());
                let real = pre[3].clone();
                if let [ms, mm, me] = model {
                    eval.add_constraint(sgn.clone() - ms.clone());
                    eval.add_constraint(m.clone() - mm.clone());
                    eval.add_constraint(ep.clone() - me.clone());
                }
                eval.add_constraint(sgn.clone() * (sgn.clone() - one.clone()));
                let Some(n) = &qc.nz else {
                    // an all-zero tensor
                    eval.add_constraint(q);
                    eval.add_constraint(m);
                    return;
                };
                eval.add_constraint(m.clone() - limb_sum(&n.ml)); // 0 <= m < 2^29
                let signed = |v: i64| -> E::F { E::F::from(BaseField::from(v.rem_euclid((1i64 << 31) - 1) as u32)) };
                let (qa, p2, sh, cl, diff, r) = (cols[n.qa].clone(), cols[n.p2].clone(), cols[n.sh].clone(), cols[n.c].clone(), cols[n.diff].clone(), cols[n.r].clone());
                // q = (-1)^s * qa, qa >= 0 (range checked)
                eval.add_constraint(q - qa.clone() * (one.clone() - sgn * c(2)));
                // the shift: raw = 150 - e' - kexp. Normally sh = raw <= 24 (diff = 24 - raw >= 0). A tiny float (raw >= 25) quantizes to 0: then
                // c = 1, qa = 0, sh = 25 (so that |r| = m < 2^24 fits) and diff = raw - 25 >= 0. Either way qa * 2^sh stays below the modulus.
                let raw = signed(150 - *kexp as i64) - ep;
                eval.add_constraint(cl.clone() * (cl.clone() - one.clone()));
                eval.add_constraint((one.clone() - cl.clone()) * (sh.clone() - raw.clone()));
                eval.add_constraint((one.clone() - cl.clone()) * (diff.clone() - (c(24) - raw.clone())));
                eval.add_constraint(cl.clone() * (sh.clone() - c(POW2_MAX_SHIFT as u64)));
                eval.add_constraint(cl.clone() * (diff - (raw - c(POW2_MAX_SHIFT as u64))));
                eval.add_constraint(cl * qa.clone());
                // m = qa * 2^sh + r, round half to even: |r| <= 2^(sh-1), a tie has an even qa
                eval.add_constraint(r.clone() - (m.clone() - qa.clone() * p2.clone()));
                let half_p2 = p2.clone() * c(1 << 30); // 2^(sh-1): the inverse of 2 is 2^30 in M31
                let e = cols[n.e].clone();
                eval.add_constraint(e.clone() * (e.clone() - one.clone()));
                eval.add_constraint(e.clone() * (r.clone() - half_p2.clone()) * (r.clone() + half_p2.clone()));
                eval.add_constraint(e.clone() * (qa.clone() - cols[n.half].clone() * c(2)));
                let not_e = one.clone() - e;
                eval.add_constraint(not_e.clone() * (limb_sum(&n.v1) - (half_p2.clone() - one.clone() + r.clone())));
                eval.add_constraint(not_e * (limb_sum(&n.v2) - (half_p2 - one.clone() - r.clone())));
                // the value is at most 127 (wide: 1023) exactly: g = 127 - qa >= 0, and qa = 127 needs r <= 0
                let qmax = if n.wide.is_some() { (1u64 << super::spec::BITS_WIDE) - 1 } else { 127 };
                if let Some(w) = &n.wide {
                    // What the single lookups of the narrow case give, by limbs: 0 <= qa and 0 <= g = 1023 - qa (so qa <= 1023), and the half
                    // of a tie is a small non-negative number (so qa = 2 half holds in the integers).
                    let pair = |l: &[usize; 2]| cols[l[0]].clone() + cols[l[1]].clone() * c(super::spec::LIMB_BASE as u64);
                    eval.add_constraint(qa.clone() - pair(&w.qa));
                    eval.add_constraint(cols[n.g].clone() - pair(&w.g));
                    eval.add_constraint(cols[n.half].clone() - pair(&w.half));
                    // qa * 2^sh must not reach the modulus (127 * 2^24 cannot, 1023 * 2^24 can: without this a prover could write a `qa` that
                    // differs from the true one by a multiple of 2^(31 - sh)). n2 = 2^(26 - sh) by the power-of-two table (sh is in 1 ..= 25,
                    // so 26 - sh is too), and 32 n2 - 1 - qa >= 0 by its limbs: qa < 2^(31 - sh), so qa * 2^sh <= 2^31 - 2^sh < 2^31 - 1.
                    // (An honest row has 32 n2 well inside the limbs: its shift is at least 14, or it is clamped to 25.)
                    eval.add_constraint(cols[w.sh2].clone() - (c(26) - sh.clone()));
                    eval.add_constraint(limb_sum(&w.nowrap) - (cols[w.n2].clone() * c(32) - one.clone() - qa.clone()));
                }
                let (z, g, ginv) = (cols[n.z].clone(), cols[n.g].clone(), cols[n.ginv].clone());
                eval.add_constraint(g.clone() - (c(qmax) - qa));
                eval.add_constraint(z.clone() * (z.clone() - one.clone()));
                eval.add_constraint(z.clone() * g.clone());
                eval.add_constraint((one.clone() - z.clone()) * (g * ginv - one.clone()));
                eval.add_constraint(limb_sum(&n.rn) + z * r);
                // the scaler is the largest: one element has 2m > 127 * 2^sh (wide: 1023 * 2^sh) at a shift of at most 20, so that nothing
                // wraps (1023 * 2^20 < 2^30)
                let (h, hs) = (cols[n.h].clone(), cols[n.hs].clone());
                eval.add_constraint(h.clone() * (h.clone() - one.clone()));
                eval.add_constraint(h.clone() * (one.clone() - real)); // only a real element can be the largest (padding rows are free)
                eval.add_constraint(hs - h.clone() * (c(HIT_MAX_SHIFT as u64) - sh));
                eval.add_constraint(h * (limb_sum(&n.hv) - (m * c(2) - p2 * c(qmax) - one)));
            }
            Kind::Requant { spec, .. } => {
                let _ = pre;
                let rc = RqCols::new(spec);
                let (acc, out) = (cols[rc.acc].clone(), cols[rc.out].clone());
                let one = E::F::one();
                let qmax = spec.qmax() as u64;
                // Wide activations: the ranges that one lookup of `v + 127` gives the narrow case, by limbs (see `Signed`).
                if let Some(w) = &rc.wide {
                    let base = c(super::spec::LIMB_BASE as u64);
                    let pair = |l: &[usize; 2]| cols[l[0]].clone() + cols[l[1]].clone() * base.clone();
                    let mut signed = |v: E::F, s: &Signed| {
                        eval.add_constraint(v.clone() + c(qmax) - pair(&s.lo));
                        eval.add_constraint(c(qmax) - v - pair(&s.hi));
                    };
                    signed(out.clone(), &w.out);
                    if let (Some((a, sc)), Some(sa)) = (&w.left, rc.left_scaled) {
                        signed(acc.clone(), a);
                        signed(cols[sa].clone(), sc);
                    }
                    if let (Some(h), Some(r)) = (&w.half, &rc.right) {
                        // half + 511 >= 0 and at most 2^15: `out = 2 half` (in a tie) then holds in the integers
                        eval.add_constraint(cols[r.half].clone() + c(qmax / 2) - pair(h));
                    }
                }
                // A table activation adds no polynomial constraint: its column is bound to `out` by the lookup `(table, exponent index, out, act)`.
                if spec.mode() == Mode::Zero {
                    eval.add_constraint(acc);
                    eval.add_constraint(out);
                    return;
                }
                // the value the requantization works on: the ReLU of the accumulator, or the accumulator
                let a = if let Some(r) = &rc.relu {
                    let p = cols[r.p].clone();
                    let ap = cols[r.ap].clone();
                    eval.add_constraint(p.clone() * (p.clone() - one.clone())); // p is a bit
                    eval.add_constraint(ap.clone() - p.clone() * acc.clone()); // ap = p ? acc : 0
                    match rc.right.as_ref().and_then(|r| r.big.as_ref()) {
                        // a large shift: acc = (1 - 2 sg) M with M >= 0 (below), so p = 1 - sg says acc >= 0 for p = 1, acc <= 0 for p = 0
                        Some(b) => eval.add_constraint(p + cols[b.sg].clone() - one.clone()),
                        None => {
                            eval.add_constraint(ap.clone() - limb_sum(&r.ap_limbs)); // ap >= 0
                            eval.add_constraint((p - one.clone()) * acc.clone() - limb_sum(&r.neg_limbs)); // p = 0  =>  -acc >= 0
                        }
                    }
                    ap
                } else {
                    acc.clone()
                };
                match spec.mode() {
                    Mode::Left(ko) => {
                        eval.add_constraint(out.clone() - a * c(1u64 << ko));
                        // the raw accumulator, scaled, fits too: under a ReLU `out` bounds only max(acc, 0)
                        eval.add_constraint(cols[rc.left_scaled.unwrap()].clone() - acc.clone() * c(1u64 << ko));
                    }
                    Mode::Right(_) => {
                        let r = rc.right.as_ref().unwrap();
                        let sh = r.shift;
                        let half_range = c(1u64 << (sh - 1)); // H
                        let rem = a - out.clone() * c(1u64 << sh);
                        let e = cols[r.e].clone();
                        eval.add_constraint(e.clone() * (e.clone() - one.clone())); // e is a bit
                        // e = 1: a tie, |rem| = H and the output is even
                        eval.add_constraint(e.clone() * (rem.clone() * rem.clone() - half_range.clone() * half_range.clone()));
                        eval.add_constraint(e.clone() * (out - cols[r.half].clone() * c(2)));
                        // e = 0: |rem| <= H - 1, as two non-negative numbers: v1 = H - 1 + rem, v2 = H - 1 - rem (their sum is fixed)
                        let not_e = one.clone() - e;
                        eval.add_constraint(not_e.clone() * (limb_sum(&r.v1_limbs) - (half_range.clone() - one.clone() + rem.clone())));
                        eval.add_constraint(not_e * (limb_sum(&r.v2_limbs) - (half_range - one.clone() - rem)));
                        // no accumulator exceeds the exponent: -127 * 2^s <= acc <= 127 * 2^s (wide: 1023 * 2^s, s <= 18: inside the four
                        // limbs), for the raw accumulator, also under a ReLU
                        let bound = c(qmax << sh);
                        match &r.big {
                            None => {
                                eval.add_constraint(limb_sum(&r.u1_limbs) - (bound.clone() - acc.clone()));
                                eval.add_constraint(limb_sum(&r.u2_limbs) - (bound + acc.clone()));
                            }
                            // a large shift: the accumulator as a sign and a magnitude, 0 <= M <= bound (see `RqBig`)
                            Some(b) => {
                                let big_sum = |idx: &[usize]| limb_sum(&idx[..ACC_LIMBS]) + cols[idx[ACC_LIMBS]].clone() * c(BIG_TOP_WEIGHT as u64);
                                let sg = cols[b.sg].clone();
                                eval.add_constraint(sg.clone() * (sg.clone() - one.clone()));
                                for idx in [&b.m, &b.d] {
                                    let t = cols[idx[ACC_LIMBS]].clone();
                                    eval.add_constraint(t.clone() * (t.clone() - one.clone()) * (t - c(2)));
                                }
                                let m = big_sum(&b.m);
                                eval.add_constraint(m.clone() - (one.clone() - sg * c(2)) * acc.clone());
                                eval.add_constraint(big_sum(&b.d) - (bound - m));
                            }
                        }
                    }
                    Mode::Zero => unreachable!(),
                }
                // the exponent is the largest one: exactly one row has |acc| >= T (counted in the tensor relation against the public -1)
                let h = rc.hit.as_ref().unwrap();
                let (hp, hn) = (cols[h.hp].clone(), cols[h.hn].clone());
                let t = c(spec.hit_threshold() as u64);
                eval.add_constraint(hp.clone() * (hp.clone() - one.clone()));
                eval.add_constraint(hn.clone() * (hn.clone() - one.clone()));
                let real = pre[2].clone();
                eval.add_constraint((hp.clone() + hn.clone()) * (one - real)); // only a real row can be the largest (padding rows are free)
                eval.add_constraint(hp * (acc.clone() - t.clone()) + hn * (-acc - t) - limb_sum(&h.limbs));
            }
        }
    }
}

/// The evaluation of a component for stwo: preprocessed columns, trace columns, constraints, then the lookups.
#[derive(Clone)]
pub struct NetEval {
    pub kind: Kind,
    pub lookups: Lookups,
    /// The range lookups of the components in front of this one ([`range_starts`]): it decides the copies of the range table
    /// the component uses.
    pub range_start: u64,
    /// The random values of the randomized product check.
    pub rand: Rand,
}

impl FrameworkEval for NetEval {
    fn log_size(&self) -> u32 {
        self.kind.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.log_size() + 1 // constraints and LogUp pairs have degree <= 3
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let pre = (0..self.kind.pre_ids().len())
            .map(|_| {
                let [v] = eval.next_interaction_mask(CONSTANTS_TREE, [0]);
                v
            })
            .collect_vec();
        let model = self.kind.model_ids().into_iter().map(|id| eval.get_preprocessed_column(PreProcessedColumnId { id })).collect_vec();
        let cols = (0..self.kind.n_cols()).map(|_| eval.next_trace_mask()).collect_vec();
        self.kind.constraints(&mut eval, &pre, &model, &cols);
        if let Kind::Dot { layer, spec, .. } = &self.kind {
            // The randomized product check: sum_t x_t u_t + beta = sum_j c_j d_j, with the claimed u_t and beta of the layer and
            // the coefficients c_j as constants (`Rand`). On a padding row (no bias: `real` is 0) every honest value is 0.
            let (k, claims) = (spec.k, &self.rand.claims[*layer]);
            let mut sum = E::EF::zero();
            for t in 0..k {
                sum += cols[t].clone() * claims[t];
            }
            if spec.bias {
                sum += pre[1].clone() * claims[k];
            }
            let mut out = E::EF::zero();
            for j in 0..spec.n {
                out += cols[k + j].clone() * self.rand.c[j];
            }
            eval.add_constraint(sum - out);
        }

        let value = |s: Src| -> E::F {
            match s {
                Src::Pre(i) => pre[i].clone(),
                Src::Col(i) => cols[i].clone(),
                Src::Const(v) => E::F::from(BaseField::from(v)),
                Src::PreAdd(i, v) => pre[i].clone() + E::F::from(BaseField::from(v)),
                Src::Model(i) => model[i].clone(),
            }
        };
        let num = |n: Num| -> E::EF {
            match n {
                Num::One => E::EF::one(),
                Num::Pre(i) => pre[i].clone().into(),
                Num::NegPre(i) => (-pre[i].clone()).into(),
                Num::Col(i) => cols[i].clone().into(),
                Num::NegCol(i) => (-cols[i].clone()).into(),
                Num::Sum(i, j) => (cols[i].clone() + cols[j].clone()).into(),
            }
        };
        let mut slot = 0usize;
        for u in self.kind.uses() {
            match u {
                Use::Range { value: v, offset } => {
                    // the copy of the range table of this slot: a constant of the statement
                    let group = E::F::from(BaseField::from(range_group(self.range_start, slot, self.kind.log_size())));
                    slot += 1;
                    let shifted = value(v) + E::F::from(BaseField::from(offset));
                    eval.add_to_relation(RelationEntry::new(&self.lookups.range, E::EF::one(), &[group, shifted]));
                }
                Use::RangeYield { group: g, value: v, num: n } => {
                    eval.add_to_relation(RelationEntry::new(&self.lookups.range, num(n), &[value(g), value(v)]));
                }
                Use::Tensor { tag, i, j, value: v, num: n } => {
                    eval.add_to_relation(RelationEntry::new(&self.lookups.tensor, num(n), &[E::F::from(BaseField::from(tag)), value(i), value(j), value(v)]));
                }
                Use::Float { tag, i, j, s, m, ep, num: n } => {
                    eval.add_to_relation(RelationEntry::new(&self.lookups.float, num(n), &[E::F::from(BaseField::from(tag)), value(i), value(j), value(s), value(m), value(ep)]));
                }
                Use::Pow2 { sh, p2 } => {
                    eval.add_to_relation(RelationEntry::new(&self.lookups.pow2, E::EF::one(), &[value(sh), value(p2)]));
                }
                Use::Pow2Yield { sh, p2, num: n } => {
                    eval.add_to_relation(RelationEntry::new(&self.lookups.pow2, num(n), &[value(sh), value(p2)]));
                }
                Use::Act { aid, eidx, r, out, .. } => {
                    let tuple = [E::F::from(BaseField::from(aid)), E::F::from(BaseField::from(eidx)), value(r), value(out)];
                    eval.add_to_relation(RelationEntry::new(&self.lookups.act, E::EF::one(), &tuple));
                }
                Use::ActYield { aid, e, r, out, num: n } => {
                    eval.add_to_relation(RelationEntry::new(&self.lookups.act, num(n), &[E::F::from(BaseField::from(aid)), value(e), value(r), value(out)]));
                }
                Use::U { layer, cols: n } => {
                    // (the weights of the row: its trace columns, or, for the committed quantized weights, the committed columns)
                    let weights = if cols.is_empty() { &model } else { &cols };
                    let mut sum = E::EF::zero();
                    for j in 0..n {
                        sum += weights[j].clone() * self.rand.c[j];
                    }
                    eval.add_to_relation(RelationEntry::new(&self.lookups.u, sum, &[E::F::from(BaseField::from(2 * layer)), pre[0].clone()]));
                }
                Use::BiasCoef { layer, col, real, j } => {
                    let term: E::EF = (cols[col].clone() * pre[real].clone()) * bias_gamma(&self.lookups, layer);
                    eval.add_to_relation(RelationEntry::new(&self.rand.coef, term, &[value(j)]));
                }
            }
        }
        eval.finalize_logup_in_pairs();
        eval
    }
}

/// `gamma` of the bias of a layer in the randomized product check: `1 / (2 * layer + 1, 0)` of the relation `u`.
pub(super) fn bias_gamma(lookups: &Lookups, layer: u32) -> SecureField {
    lookups.u.0.combine::<BaseField, SecureField>(&[BaseField::from(2 * layer + 1), BaseField::zero()]).inverse()
}

/// The part of the LogUp sum the verifier computes itself, from what it knows:
///
/// * the public output, as floats (the output component yields the float tuple of every element once),
/// * the "largest accumulator" rows (every requantization with a hit consumes one, the public side yields one),
/// * the public float input (`input`: as the device sees it): the quantization of the input consumes the float tuple `(tag, i, j, s, m, e')` of its
///   element and the public side yields it. The weights are not here: they are the committed model (tree 0), which the constraints read directly,
/// * the "largest float" rows of every non-zero float tensor.
pub fn public_sum(specs: &[LayerSpec], output: &[f32], input: &[f32], lookups: &Lookups, rand: &Rand) -> SecureField {
    let tensor = |tag: u32, i: u32, j: u32, v: BaseField| -> SecureField {
        lookups.tensor_elements().combine::<BaseField, SecureField>(&[BaseField::from(tag), BaseField::from(i), BaseField::from(j), v]).inverse()
    };
    let float = |tag: u32, i: usize, j: usize, v: f32| -> SecureField {
        let (s, m, ep) = float_parts(v);
        lookups
            .float_elements()
            .combine::<BaseField, SecureField>(&[BaseField::from(tag), BaseField::from(i as u32), BaseField::from(j as u32), BaseField::from(s), BaseField::from(m), BaseField::from(ep)])
            .inverse()
    };
    let last = specs.len() - 1;
    let n = specs[last].n;
    let mut sum = SecureField::zero();
    // (the output component yields the float of every output element; the integers stay inside the proof)
    for (r, &v) in output.iter().enumerate() {
        sum += float(tag_fout(specs.len()), r / n, r % n, v);
    }
    for (l, spec) in specs.iter().enumerate() {
        // (a max pooling has no requantization, and so no accumulator that justifies an exponent)
        if spec.mode() != Mode::Zero && !spec.is_max_pool() {
            sum -= tensor(tag_hit(l), 0, 0, BaseField::zero());
        }
    }
    for (r, &v) in input.iter().enumerate() {
        // (the input tensor: `[m, k]`, or the feature map a convolution reads)
        let cols_in = specs[0].input_dims().1;
        sum -= float(0, r / cols_in, r % cols_in, v);
    }
    if specs[0].kx < 127 {
        sum -= tensor(tag_fhit(0), 0, 0, BaseField::zero());
    }
    // the randomized product check: the rows of the weights hand over u_t at (2l, t), the rows of the bias gamma * beta; the
    // statement takes the claimed values (`Rand::claims`: the constants of the constraint of `Kind::Dot`)
    for (l, spec) in specs.iter().enumerate().filter(|(_, s)| s.randomized()) {
        let Some(claims) = rand.claims.get(l).filter(|c| c.len() == Rand::claims_of(spec)) else { continue };
        for (t, &u) in claims[..spec.k].iter().enumerate() {
            sum -= u * lookups.u.0.combine::<BaseField, SecureField>(&[BaseField::from(2 * l as u32), BaseField::from(t as u32)]).inverse();
        }
        if spec.bias {
            sum -= claims[spec.k] * bias_gamma(lookups, l as u32);
        }
    }
    for (l, spec) in specs.iter().enumerate() {
        // (nor weights; nor is there a float to be the largest where the commitment holds the quantized weights)
        if spec.kw < 127 && !spec.is_max_pool() && !spec.wq {
            sum -= tensor(tag_fhit(l as u32 + 1), 0, 0, BaseField::zero());
        }
    }
    sum
}
