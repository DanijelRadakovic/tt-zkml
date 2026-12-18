//! One matmul layer, `acc = x @ w` over quantized integers, proven two ways with stwo:
//!
//! * `base`: as tt-zkml does it today. A row per OUTPUT ELEMENT `(position, j)`: the `k` inputs and the `k` weights it
//!   multiplies are columns of the row (each read by a lookup), and `acc = sum_t x_t * w_t` is a constraint of the row.
//!   Cells: `positions * n * (2k + 1)`, plus the lookup columns.
//! * `rand`: the randomized (Freivalds) check. After the trace is committed the verifier draws `rho`; with
//!   `u_t = sum_j rho^j w[t][j]` the prover shows, per POSITION, `sum_t x_t * u_t = sum_j rho^j acc_j`. If that holds for a
//!   random `rho`, every `acc_j` is the dot product (modulo p; the bounds of the integers then give the integers, as today).
//!   A row per position with the `k` inputs and the `n` accumulators; the weights are not read by the matmul at all.
//!   The `u_t` are sent in the proof and tied to the committed weights by one fraction per weight row,
//!   `(sum_j rho^j w[t][j]) / (t - z)`, summed over the rows and compared with `sum_t u_t / (t - z)` by the verifier.
//!
//! Both variants have the same surroundings: a component that yields the input tensor (what the previous layer does), one that
//! consumes the accumulators (what the requantization does), the committed quantized weights with their range check, and the
//! range table. Only the product check differs.
//!
//!     randomized-matmul-bench <base|rand> dense <batch> <k> <n>
//!     randomized-matmul-bench <base|rand> conv <h> <w> <c> <n>        (3 x 3, padding 1, stride 1)

use std::sync::Arc;
use std::time::Instant;

use itertools::Itertools;
use num_traits::{One, Zero};
use rayon::prelude::*;
use stwo::core::air::Component;
use stwo::core::channel::{Blake2sChannel, Channel};
use stwo::core::fields::m31::BaseField;
use stwo::core::fields::qm31::SecureField;
use stwo::core::fields::FieldExpOps;
use stwo::core::fri::FriParams;
use stwo::core::pcs::{CommitmentSchemeVerifier, PcsConfig, TreeVec};
use stwo::core::poly::circle::CanonicCoset;
use stwo::core::proof::StarkProof;
use stwo::core::vcs_lifted::blake2_merkle::{Blake2sMerkleChannel, Blake2sMerkleHasher};
use stwo::core::verifier::verify as stwo_verify;
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::simd::m31::{PackedBaseField, LOG_N_LANES};
use stwo::prover::backend::simd::qm31::PackedSecureField;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::poly::circle::{CircleEvaluation, PolyOps};
use stwo::prover::poly::BitReversedOrder;
use stwo::prover::{prove as stwo_prove, CommitmentSchemeProver, ComponentProver};
use stwo_constraint_framework::preprocessed_columns::PreProcessedColumnId;
use stwo_constraint_framework::{relation, EvalAtRow, FrameworkComponent, FrameworkEval, LogupTraceGenerator, RelationEntry, TraceLocationAllocator};

relation!(RangeLookup, 1);
relation!(TensorLookup, 4);
relation!(ULookup, 1);

#[derive(Clone)]
struct Lookups {
    range: RangeLookup,
    tensor: TensorLookup,
    u: ULookup,
}

impl Lookups {
    fn draw(channel: &mut impl Channel) -> Self {
        Self { range: RangeLookup::draw(channel), tensor: TensorLookup::draw(channel), u: ULookup::draw(channel) }
    }
    fn dummy() -> Self {
        Self { range: RangeLookup::dummy(), tensor: TensorLookup::dummy(), u: ULookup::dummy() }
    }
}

// the proof system of tt-zkml: blow-up 4, 118 queries, 16 bits of proof of work
const LOG_BLOWUP: u32 = 2;
fn pcs_config(max_log: u32) -> PcsConfig {
    PcsConfig { fri_params: FriParams::new(16, 0, LOG_BLOWUP, 118, 1), trace_lifting_log_size: max_log + LOG_BLOWUP, preprocessed_lifting_log_size: max_log + LOG_BLOWUP }
}

const TAG_X: u32 = 0;
const TAG_W: u32 = 1;
const TAG_ACC: u32 = 2;
const P: i64 = (1 << 31) - 1;

fn m31(v: i64) -> BaseField {
    BaseField::from(v.rem_euclid(P) as u32)
}

/// Where a value of a row comes from: a constant column, a trace column, a constant, a constant column plus a constant.
#[derive(Clone, Copy)]
enum Src {
    Pre(usize),
    Col(usize),
    Const(u32),
    PreAdd(usize, u32),
}

/// The multiplicity of a lookup: positive consumes, negative yields.
#[derive(Clone, Copy)]
enum Num {
    Pre(usize),
    NegPre(usize),
    NegCol(usize),
}

#[derive(Clone, Copy)]
enum Use {
    Tensor { tag: u32, i: Src, j: Src, v: Src, num: Num },
    /// `v + 127` is in `0 ..= 254`
    Range { v: Src },
    RangeYield { v: Src, num: Num },
    /// `(sum_j rho^j col_j) / (pre_0 - z)` over the first `n` trace columns: the weight row `t = pre_0` hands over its `u_t`
    Freivalds { n: usize },
}

#[derive(Clone, Copy)]
enum Rule {
    None,
    /// columns `x_0 .. x_{k-1}, w_0 .. w_{k-1}, acc`: `acc = sum x_t w_t`
    Product { k: usize },
    /// columns `x_0 .. x_{k-1}, acc_0 .. acc_{n-1}`: `sum_t x_t u_t = sum_j rho^j acc_j`
    Randomized { k: usize, n: usize },
}

/// A component: its shape, its lookups and its constraint.
#[derive(Clone)]
struct Def {
    name: String,
    log_size: u32,
    n_pre: usize,
    n_cols: usize,
    uses: Arc<Vec<Use>>,
    rule: Rule,
}

impl Def {
    fn pre_ids(&self) -> Vec<PreProcessedColumnId> {
        (0..self.n_pre).map(|i| PreProcessedColumnId { id: format!("{}_{i}", self.name) }).collect()
    }
}

/// The random values of the randomized check: the powers of `rho` and the claimed `u_t`.
#[derive(Clone, Default)]
struct Rand {
    rho_pow: Arc<Vec<SecureField>>,
    u: Arc<Vec<SecureField>>,
}

#[derive(Clone)]
struct Eval {
    def: Def,
    lookups: Lookups,
    rand: Rand,
}

impl FrameworkEval for Eval {
    fn log_size(&self) -> u32 {
        self.def.log_size
    }
    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.def.log_size + 1
    }
    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let pre = self.def.pre_ids().into_iter().map(|id| eval.get_preprocessed_column(id)).collect_vec();
        let cols = (0..self.def.n_cols).map(|_| eval.next_trace_mask()).collect_vec();
        let c = |v: u32| E::F::from(BaseField::from(v));
        match self.def.rule {
            Rule::None => {}
            Rule::Product { k } => {
                let mut sum = E::F::zero();
                for t in 0..k {
                    sum += cols[t].clone() * cols[k + t].clone();
                }
                eval.add_constraint(cols[2 * k].clone() - sum);
            }
            Rule::Randomized { k, n } => {
                let mut sum = E::EF::zero();
                for t in 0..k {
                    sum += cols[t].clone() * self.rand.u[t];
                }
                let mut acc = E::EF::zero();
                for j in 0..n {
                    acc += cols[k + j].clone() * self.rand.rho_pow[j];
                }
                eval.add_constraint(sum - acc);
            }
        }
        let value = |s: Src| -> E::F {
            match s {
                Src::Pre(i) => pre[i].clone(),
                Src::Col(i) => cols[i].clone(),
                Src::Const(v) => c(v),
                Src::PreAdd(i, v) => pre[i].clone() + c(v),
            }
        };
        let num = |n: Num| -> E::EF {
            match n {
                Num::Pre(i) => pre[i].clone().into(),
                Num::NegPre(i) => (-pre[i].clone()).into(),
                Num::NegCol(i) => (-cols[i].clone()).into(),
            }
        };
        for u in self.def.uses.iter() {
            match *u {
                Use::Tensor { tag, i, j, v, num: n } => eval.add_to_relation(RelationEntry::new(&self.lookups.tensor, num(n), &[c(tag), value(i), value(j), value(v)])),
                Use::Range { v } => eval.add_to_relation(RelationEntry::new(&self.lookups.range, E::EF::one(), &[value(v) + c(127)])),
                Use::RangeYield { v, num: n } => eval.add_to_relation(RelationEntry::new(&self.lookups.range, num(n), &[value(v)])),
                Use::Freivalds { n } => {
                    let mut sum = E::EF::zero();
                    for j in 0..n {
                        sum += cols[j].clone() * self.rand.rho_pow[j];
                    }
                    eval.add_to_relation(RelationEntry::new(&self.lookups.u, sum, &[pre[0].clone()]));
                }
            }
        }
        eval.finalize_logup_in_pairs();
        eval
    }
}

/// A component with its columns.
struct Built {
    def: Def,
    pre: Vec<BaseColumn>,
    base: Vec<BaseColumn>,
}

type Evaluation = CircleEvaluation<SimdBackend, BaseField, BitReversedOrder>;

impl Built {
    fn evals(&self, columns: &[BaseColumn]) -> Vec<Evaluation> {
        let domain = CanonicCoset::new(self.def.log_size).circle_domain();
        columns.iter().map(|c| CircleEvaluation::new(domain, c.clone())).collect()
    }
}

fn column(rows: usize, f: impl Fn(usize) -> BaseField + Sync) -> BaseColumn {
    (0..rows).map(f).collect_vec().into_iter().collect()
}

fn log_rows(n: usize) -> u32 {
    n.next_power_of_two().trailing_zeros().max(LOG_N_LANES)
}

// ---- the layer ----

/// A layer as the reads of its matmul: position `pos` reads, as input `t`, the element `(base(pos) + off[t], col[t])` of the
/// input tensor `[x_rows, x_cols]`.
struct Layer {
    positions: usize,
    k: usize,
    n: usize,
    x_rows: usize,
    x_cols: usize,
    base: Vec<usize>,
    off: Vec<usize>,
    col: Vec<usize>,
    x: Vec<i32>,
    w: Vec<i32>,
    acc: Vec<i64>,
}

fn lcg(seed: &mut u64) -> i32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 33) % 255) as i32 - 127
}

impl Layer {
    fn dense(batch: usize, k: usize, n: usize) -> Self {
        let mut seed = 1;
        let x = (0..batch * k).map(|_| lcg(&mut seed)).collect();
        Self::finish(Self { positions: batch, k, n, x_rows: batch, x_cols: k, base: (0..batch).collect(), off: vec![0; k], col: (0..k).collect(), x, w: Vec::new(), acc: Vec::new() })
    }

    /// 3 x 3, stride 1, padding 1: the input tensor is the feature map with a border of zeros, a row per pixel.
    fn conv(h: usize, w: usize, c: usize, n: usize) -> Self {
        let mut seed = 1;
        let (hp, wp) = (h + 2, w + 2);
        let x = (0..hp * wp * c).map(|e| if matches!((e / c) / wp, 0) || (e / c) / wp == hp - 1 || (e / c) % wp == 0 || (e / c) % wp == wp - 1 { 0 } else { lcg(&mut seed) }).collect();
        let k = 9 * c;
        // input t = (ci * 3 + ky) * 3 + kx, the order of the weights of tt-zkml
        let off = (0..k).map(|t| ((t / 3) % 3) * wp + t % 3).collect();
        let col = (0..k).map(|t| t / 9).collect();
        let base = (0..h * w).map(|p| (p / w) * wp + p % w).collect();
        Self::finish(Self { positions: h * w, k, n, x_rows: hp * wp, x_cols: c, base, off, col, x, w: Vec::new(), acc: Vec::new() })
    }

    fn read(&self, pos: usize, t: usize) -> i32 {
        self.x[(self.base[pos] + self.off[t]) * self.x_cols + self.col[t]]
    }

    fn finish(mut self) -> Self {
        let mut seed = 7;
        self.w = (0..self.k * self.n).map(|_| lcg(&mut seed)).collect();
        let s = &self;
        self.acc = (0..s.positions)
            .into_par_iter()
            .flat_map_iter(|pos| {
                let xs: Vec<i64> = (0..s.k).map(|t| s.read(pos, t) as i64).collect();
                (0..s.n).map(move |j| (0..s.k).map(|t| xs[t] * s.w[t * s.n + j] as i64).sum::<i64>()).collect_vec()
            })
            .collect();
        assert!(self.acc.iter().all(|a| a.abs() < 1 << 30), "the accumulator fits the field with room");
        // WRONG_ACC: one accumulator is off by one, in the matmul and in its consumer alike (every lookup still agrees): only
        // the product check can refuse it
        if std::env::var("WRONG_ACC").is_ok() {
            let at = self.acc.len() / 2;
            self.acc[at] += 1;
        }
        self
    }

    /// How often each element of the input tensor is read by the positions.
    fn reads(&self) -> Vec<u32> {
        let mut r = vec![0u32; self.x_rows * self.x_cols];
        for pos in 0..self.positions {
            for t in 0..self.k {
                r[(self.base[pos] + self.off[t]) * self.x_cols + self.col[t]] += 1;
            }
        }
        r
    }
}

/// The weights of one row of the committed weights in the baseline (as tt-zkml: the component stays at 2^16 rows, at most 1024).
fn slots(weights: usize) -> usize {
    weights.div_ceil(1 << 16).next_power_of_two().min(1024)
}

/// The components of a statement. `randomized`: the Freivalds check; otherwise a row per output element.
fn build(l: &Layer, randomized: bool) -> Vec<Built> {
    let (k, n) = (l.k, l.n);
    let mut out = Vec::new();
    let b = |v: u32| BaseField::from(v);
    // the input tensor: every element is yielded as often as it is read (the baseline reads it once per output column)
    {
        let reads = l.reads();
        let per_read = if randomized { 1 } else { n as u32 };
        let real = l.x_rows * l.x_cols;
        let log = log_rows(real);
        let rows = 1 << log;
        let pre = vec![
            column(rows, |r| b(if r < real { (r / l.x_cols) as u32 } else { 0 })),
            column(rows, |r| b(if r < real { (r % l.x_cols) as u32 } else { 0 })),
            column(rows, |r| b(if r < real { reads[r] * per_read } else { 0 })),
        ];
        let base = vec![column(rows, |r| m31(if r < real { l.x[r] as i64 } else { 0 }))];
        let uses = vec![Use::Tensor { tag: TAG_X, i: Src::Pre(0), j: Src::Pre(1), v: Src::Col(0), num: Num::NegPre(2) }];
        out.push(Built { def: Def { name: "x".into(), log_size: log, n_pre: 3, n_cols: 1, uses: Arc::new(uses), rule: Rule::None }, pre, base });
    }
    // the consumer of the accumulators (the requantization of tt-zkml): a row per output element
    {
        let real = l.positions * n;
        let log = log_rows(real);
        let rows = 1 << log;
        let pre = vec![column(rows, |r| b(if r < real { (r / n) as u32 } else { 0 })), column(rows, |r| b(if r < real { (r % n) as u32 } else { 0 })), column(rows, |r| b((r < real) as u32))];
        let base = vec![column(rows, |r| m31(if r < real { l.acc[r] } else { 0 }))];
        let uses = vec![Use::Tensor { tag: TAG_ACC, i: Src::Pre(0), j: Src::Pre(1), v: Src::Col(0), num: Num::Pre(2) }];
        out.push(Built { def: Def { name: "acc".into(), log_size: log, n_pre: 3, n_cols: 1, uses: Arc::new(uses), rule: Rule::None }, pre, base });
    }
    if randomized {
        // the weights: a row per input t with its n weights, each range checked; the row hands over u_t
        let log = log_rows(k);
        let rows = 1 << log;
        let pre = vec![column(rows, |r| b(if r < k { r as u32 } else { 0 }))];
        let base: Vec<BaseColumn> = (0..n).into_par_iter().map(|j| column(rows, |r| m31(if r < k { l.w[r * n + j] as i64 } else { 0 }))).collect();
        let mut uses = (0..n).map(|j| Use::Range { v: Src::Col(j) }).collect_vec();
        uses.push(Use::Freivalds { n });
        out.push(Built { def: Def { name: "w".into(), log_size: log, n_pre: 1, n_cols: n, uses: Arc::new(uses), rule: Rule::None }, pre, base });
        // the matmul: a row per position
        let log = log_rows(l.positions);
        let rows = 1 << log;
        let real = l.positions;
        let pre = vec![column(rows, |r| b(if r < real { r as u32 } else { 0 })), column(rows, |r| b((r < real) as u32)), column(rows, |r| b(if r < real { l.base[r] as u32 } else { 0 }))];
        let mut base: Vec<BaseColumn> = (0..k).into_par_iter().map(|t| column(rows, |r| m31(if r < real { l.read(r, t) as i64 } else { 0 }))).collect();
        base.extend((0..n).into_par_iter().map(|j| column(rows, |r| m31(if r < real { l.acc[r * n + j] } else { 0 }))).collect::<Vec<_>>());
        let mut uses = (0..k).map(|t| Use::Tensor { tag: TAG_X, i: Src::PreAdd(2, l.off[t] as u32), j: Src::Const(l.col[t] as u32), v: Src::Col(t), num: Num::Pre(1) }).collect_vec();
        uses.extend((0..n).map(|j| Use::Tensor { tag: TAG_ACC, i: Src::Pre(0), j: Src::Const(j as u32), v: Src::Col(k + j), num: Num::NegPre(1) }));
        out.push(Built { def: Def { name: "matmul".into(), log_size: log, n_pre: 3, n_cols: k + n, uses: Arc::new(uses), rule: Rule::Randomized { k, n } }, pre, base });
    } else {
        // the weights: `s` to a row, each range checked and yielded to the matmul rows of its column
        let s = slots(k * n);
        assert!(k * n % s == 0, "the benchmark takes layers whose weights fill their rows");
        let real = k * n / s;
        let log = log_rows(real);
        let rows = 1 << log;
        let pre = vec![column(rows, |r| b(if r < real { (r * s) as u32 } else { 0 })), column(rows, |r| b(if r < real { l.positions as u32 } else { 0 }))];
        let base: Vec<BaseColumn> = (0..s).into_par_iter().map(|p| column(rows, |r| m31(if r < real { l.w[r * s + p] as i64 } else { 0 }))).collect();
        let uses = (0..s)
            .flat_map(|p| [Use::Tensor { tag: TAG_W, i: Src::Const(0), j: Src::PreAdd(0, p as u32), v: Src::Col(p), num: Num::NegPre(1) }, Use::Range { v: Src::Col(p) }])
            .collect_vec();
        out.push(Built { def: Def { name: "w".into(), log_size: log, n_pre: 2, n_cols: s, uses: Arc::new(uses), rule: Rule::None }, pre, base });
        // the matmul: a row per output element
        let real = l.positions * n;
        let log = log_rows(real);
        let rows = 1 << log;
        let pre = vec![
            column(rows, |r| b(if r < real { (r / n) as u32 } else { 0 })),
            column(rows, |r| b(if r < real { (r % n) as u32 } else { 0 })),
            column(rows, |r| b((r < real) as u32)),
            column(rows, |r| b(if r < real { l.base[r / n] as u32 } else { 0 })),
        ];
        let mut base: Vec<BaseColumn> = (0..k).into_par_iter().map(|t| column(rows, |r| m31(if r < real { l.read(r / n, t) as i64 } else { 0 }))).collect();
        base.extend((0..k).into_par_iter().map(|t| column(rows, |r| m31(if r < real { l.w[t * n + r % n] as i64 } else { 0 }))).collect::<Vec<_>>());
        base.push(column(rows, |r| m31(if r < real { l.acc[r] } else { 0 })));
        let mut uses = Vec::with_capacity(2 * k + 1);
        for t in 0..k {
            uses.push(Use::Tensor { tag: TAG_X, i: Src::PreAdd(3, l.off[t] as u32), j: Src::Const(l.col[t] as u32), v: Src::Col(t), num: Num::Pre(2) });
            uses.push(Use::Tensor { tag: TAG_W, i: Src::Const(0), j: Src::PreAdd(1, (t * n) as u32), v: Src::Col(k + t), num: Num::Pre(2) });
        }
        uses.push(Use::Tensor { tag: TAG_ACC, i: Src::Pre(0), j: Src::Pre(1), v: Src::Col(2 * k), num: Num::NegPre(2) });
        out.push(Built { def: Def { name: "matmul".into(), log_size: log, n_pre: 4, n_cols: 2 * k + 1, uses: Arc::new(uses), rule: Rule::Product { k } }, pre, base });
    }
    // the range table 0 ..= 254: how often each value is looked up (padding rows of the weights look up 127)
    {
        let mut mult = vec![0u32; 256];
        let w = out.iter().find(|c| c.def.name == "w").unwrap();
        let padding = ((1usize << w.def.log_size) * w.def.n_cols - l.w.len()) as u32;
        l.w.iter().for_each(|&v| mult[(v + 127) as usize] += 1);
        mult[127] += padding;
        let pre = vec![column(256, |r| b(r.min(254) as u32))];
        let base = vec![column(256, |r| b(if r < 255 { mult[r] } else { 0 }))];
        let uses = vec![Use::RangeYield { v: Src::Pre(0), num: Num::NegCol(0) }];
        out.push(Built { def: Def { name: "range".into(), log_size: 8, n_pre: 1, n_cols: 1, uses: Arc::new(uses), rule: Rule::None }, pre, base });
    }
    out
}

// ---- the LogUp columns ----

fn packed(c: &Built, s: Src, row: usize) -> PackedBaseField {
    match s {
        Src::Pre(i) => c.pre[i].data[row],
        Src::Col(i) => c.base[i].data[row],
        Src::Const(v) => PackedBaseField::broadcast(BaseField::from(v)),
        Src::PreAdd(i, v) => c.pre[i].data[row] + PackedBaseField::broadcast(BaseField::from(v)),
    }
}

fn numerator(c: &Built, n: Num, row: usize) -> PackedSecureField {
    match n {
        Num::Pre(i) => c.pre[i].data[row].into(),
        Num::NegPre(i) => (-c.pre[i].data[row]).into(),
        Num::NegCol(i) => (-c.base[i].data[row]).into(),
    }
}

fn interaction(comps: &[Built], lookups: &Lookups, rand: &Rand) -> (Vec<Evaluation>, Vec<SecureField>) {
    let mut all = Vec::new();
    let mut sums = Vec::new();
    for c in comps {
        let log = c.def.log_size;
        let mut logup = LogupTraceGenerator::new(log);
        let frac = |u: &Use, row: usize| -> (PackedSecureField, PackedSecureField) {
            match *u {
                Use::Tensor { tag, i, j, v, num } => {
                    let tag = PackedBaseField::broadcast(BaseField::from(tag));
                    (numerator(c, num, row), lookups.tensor.0.combine(&[tag, packed(c, i, row), packed(c, j, row), packed(c, v, row)]))
                }
                Use::Range { v } => (PackedSecureField::one(), lookups.range.0.combine(&[packed(c, v, row) + PackedBaseField::broadcast(BaseField::from(127u32))])),
                Use::RangeYield { v, num } => (numerator(c, num, row), lookups.range.0.combine(&[packed(c, v, row)])),
                Use::Freivalds { n } => {
                    let mut sum = PackedSecureField::zero();
                    for j in 0..n {
                        sum += PackedSecureField::broadcast(rand.rho_pow[j]) * c.base[j].data[row];
                    }
                    (sum, lookups.u.0.combine(&[c.pre[0].data[row]]))
                }
            }
        };
        for chunk in &c.def.uses.iter().chunks(2) {
            let chunk = chunk.collect_vec();
            let mut col = logup.new_col();
            for row in 0..(1usize << (log - LOG_N_LANES)) {
                let (n0, d0) = frac(chunk[0], row);
                match chunk.get(1) {
                    Some(u1) => {
                        let (n1, d1) = frac(u1, row);
                        col.write_frac(row, n0 * d1 + n1 * d0, d0 * d1);
                    }
                    None => col.write_frac(row, n0, d0),
                }
            }
            col.finalize_col();
        }
        let (trace, sum) = logup.finalize_last();
        all.extend(trace);
        sums.push(sum);
    }
    (all, sums)
}

// ---- proof and verification ----

type Comp = FrameworkComponent<Eval>;

fn components(defs: &[Def], lookups: &Lookups, rand: &Rand, sums: &[SecureField]) -> Vec<Comp> {
    let ids = defs.iter().flat_map(|d| d.pre_ids()).collect_vec();
    let mut allocator = TraceLocationAllocator::new_with_preprocessed_columns(&ids);
    defs.iter().zip(sums).map(|(d, &s)| Comp::new(&mut allocator, Eval { def: d.clone(), lookups: lookups.clone(), rand: rand.clone() }, s)).collect()
}

struct Proof {
    stark: StarkProof<Blake2sMerkleHasher>,
    sums: Vec<SecureField>,
    /// the claimed `u_t` of the randomized check (empty for the baseline)
    u: Vec<SecureField>,
}

fn powers(rho: SecureField, n: usize) -> Vec<SecureField> {
    let mut p = Vec::with_capacity(n);
    let mut cur = SecureField::one();
    for _ in 0..n {
        p.push(cur);
        cur *= rho;
    }
    p
}

/// What the verifier adds to the claimed sums: the weight rows handed over `u_t` at `t`, the statement takes them.
fn public_sum(u: &[SecureField], lookups: &Lookups) -> SecureField {
    let mut sum = SecureField::zero();
    for (t, &v) in u.iter().enumerate() {
        sum -= v * lookups.u.0.combine::<BaseField, SecureField>(&[BaseField::from(t as u32)]).inverse();
    }
    sum
}

fn stage(name: &str, t: Instant) {
    if std::env::var("STAGES").is_ok() {
        eprintln!("  [{:7.1} s, {:6.1} GiB] {name}", t.elapsed().as_secs_f64(), status("VmRSS:"));
    }
}

fn prove(l: &Layer, randomized: bool, t0: Instant) -> (Proof, Vec<Def>, u64) {
    let comps = build(l, randomized);
    let defs = comps.iter().map(|c| c.def.clone()).collect_vec();
    stage("trace built", t0);
    let max_log = defs.iter().map(|d| d.log_size).max().unwrap();
    let twiddles = SimdBackend::precompute_twiddles(CanonicCoset::new(max_log + 1 + LOG_BLOWUP).circle_domain().half_coset);
    let channel = &mut Blake2sChannel::default();
    let mut scheme = CommitmentSchemeProver::<SimdBackend, Blake2sMerkleChannel>::new(pcs_config(max_log), &twiddles);
    let mut tree = scheme.tree_builder();
    tree.extend_evals(comps.iter().flat_map(|c| c.evals(&c.pre)).collect_vec());
    tree.commit(channel);
    let mut tree = scheme.tree_builder();
    tree.extend_evals(comps.iter().flat_map(|c| c.evals(&c.base)).collect_vec());
    tree.commit(channel);
    stage("constants and trace committed", t0);
    // the randomized check: rho after the trace, then the u_t, then the elements of the lookups
    let rand = if randomized {
        let rho_pow = powers(channel.draw_secure_felt(), l.n);
        let u: Vec<SecureField> = (0..l.k).into_par_iter().map(|t| (0..l.n).map(|j| rho_pow[j] * m31(l.w[t * l.n + j] as i64)).sum()).collect();
        channel.mix_felts(&u);
        Rand { rho_pow: Arc::new(rho_pow), u: Arc::new(u) }
    } else {
        Rand::default()
    };
    let lookups = Lookups::draw(channel);
    let (inter, sums) = interaction(&comps, &lookups, &rand);
    assert_eq!(sums.iter().copied().sum::<SecureField>() + public_sum(&rand.u, &lookups), SecureField::zero(), "the lookups cancel");
    channel.mix_felts(&sums);
    let mut tree = scheme.tree_builder();
    tree.extend_evals(inter);
    tree.commit(channel);
    stage("lookup columns committed", t0);
    let cells: u64 = comps.iter().map(|c| ((c.def.n_pre + c.def.n_cols + 4 * c.def.uses.len().div_ceil(2)) as u64) << c.def.log_size).sum();
    drop(comps);
    let cs = components(&defs, &lookups, &rand, &sums);
    let refs = cs.iter().map(|c| c as &dyn ComponentProver<SimdBackend>).collect_vec();
    let stark = match stwo_prove::<SimdBackend, Blake2sMerkleChannel>(&refs, channel, scheme) {
        Ok(stark) => stark,
        Err(e) => {
            println!("NO PROOF: {e:?}");
            std::process::exit(if std::env::var("WRONG_ACC").is_ok() { 0 } else { 1 });
        }
    };
    assert!(std::env::var("WRONG_ACC").is_err(), "a wrong accumulator was proven");
    stage("proven", t0);
    (Proof { stark, sums, u: rand.u.to_vec() }, defs, cells)
}

fn verify(proof: Proof, defs: &[Def], randomized: bool, n: usize) -> Result<(), String> {
    let max_log = defs.iter().map(|d| d.log_size).max().unwrap();
    let channel = &mut Blake2sChannel::default();
    let scheme = &mut CommitmentSchemeVerifier::<Blake2sMerkleChannel>::new(pcs_config(max_log));
    let shape = components(defs, &Lookups::dummy(), &Rand { rho_pow: Arc::new(vec![SecureField::zero(); n]), u: Arc::new(vec![SecureField::zero(); proof.u.len()]) }, &proof.sums);
    let sizes = TreeVec::concat_cols(shape.iter().map(|c| c.trace_log_degree_bounds()));
    scheme.commit(proof.stark.commitments[0], &sizes[0], channel);
    scheme.commit(proof.stark.commitments[1], &sizes[1], channel);
    let rand = if randomized {
        let rho_pow = powers(channel.draw_secure_felt(), n);
        channel.mix_felts(&proof.u);
        Rand { rho_pow: Arc::new(rho_pow), u: Arc::new(proof.u.clone()) }
    } else {
        Rand::default()
    };
    let lookups = Lookups::draw(channel);
    if proof.sums.iter().copied().sum::<SecureField>() + public_sum(&rand.u, &lookups) != SecureField::zero() {
        return Err("the lookups do not cancel".into());
    }
    channel.mix_felts(&proof.sums);
    scheme.commit(proof.stark.commitments[2], &sizes[2], channel);
    let cs = components(defs, &lookups, &rand, &proof.sums);
    let refs = cs.iter().map(|c| c as &dyn Component).collect_vec();
    stwo_verify(&refs, channel, scheme, proof.stark).map_err(|e| format!("{e:?}"))
}

fn status(key: &str) -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find(|l| l.starts_with(key)).and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok())).unwrap_or(0.0) / 1048576.0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let num = |i: usize| -> usize { args.get(i).and_then(|v| v.parse().ok()).unwrap_or_else(|| panic!("usage: <base|rand> dense <batch> <k> <n> | conv <h> <w> <c> <n>")) };
    let randomized = match args.get(1).map(String::as_str) {
        Some("rand") => true,
        Some("base") => false,
        _ => panic!("the first argument is base or rand"),
    };
    let (layer, name) = match args.get(2).map(String::as_str) {
        Some("dense") => (Layer::dense(num(3), num(4), num(5)), format!("dense {} x {}, batch {}", num(4), num(5), num(3))),
        Some("conv") => (Layer::conv(num(3), num(4), num(5), num(6)), format!("conv 3x3 {} -> {} on {} x {}", num(5), num(6), num(3), num(4))),
        _ => panic!("the second argument is dense or conv"),
    };
    let products = layer.positions as u64 * layer.k as u64 * layer.n as u64;
    let t = Instant::now();
    let (mut proof, defs, cells) = prove(&layer, randomized, t);
    let prove_s = t.elapsed().as_secs_f64();
    let bytes = bincode::serialize(&proof.stark).unwrap().len() + 16 * (proof.u.len() + proof.sums.len());
    let rows = defs.iter().find(|d| d.name == "matmul").map(|d| 1u64 << d.log_size).unwrap();
    // a forged statement must fail: one accumulator sum off by one fraction is not a statement the verifier can check here, so the
    // test of the verifier is a changed u (randomized) or a changed claimed sum (baseline)
    let forged = if std::env::var("FORGE").is_ok() {
        if randomized {
            proof.u[0] += SecureField::one();
        } else {
            proof.sums[0] += SecureField::one();
        }
        true
    } else {
        false
    };
    let t = Instant::now();
    let verdict = verify(proof, &defs, randomized, layer.n);
    let verify_s = t.elapsed().as_secs_f64();
    assert_eq!(verdict.is_ok(), !forged, "{verdict:?}");
    println!(
        "RESULT|{}|{name}|{products}|{rows}|{cells}|{prove_s:.1}|{:.1}|{:.2}|{verify_s:.2}|{}",
        if randomized { "rand" } else { "base" },
        status("VmHWM:"),
        bytes as f64 / 1048576.0,
        if forged { "forged proof refused" } else { "verified" }
    );
}
