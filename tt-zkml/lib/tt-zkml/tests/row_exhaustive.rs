//! Exhaustive row-level soundness check of the constraints, with the REAL constraint code as the oracle.
//!
//! The audits found, twice, bounds that held for a derived value but not for the raw one. Those are properties of a single row, and for small parameters a
//! single row can be checked exhaustively: this test evaluates `NetEval::evaluate` (the constraints and lookups exactly as the prover and the verifier use
//! them) on one row through a small `EvalAtRow` implementation, for EVERY assignment a malicious prover could choose:
//!
//! * the interface values of the row (the accumulator and the output of a requantization row; the public float and the quantized value of a tensor row)
//!   are enumerated over ranges that go beyond every bound;
//! * the flag columns (`p`, `e`, `hp`, `hn`; `c`, `e`, `z`, `h`) take every bit pattern;
//! * every other column is forced by a constraint that is linear in it once the flags are fixed (a limb group must sum to one value, `half` must be
//!   `out / 2`, ...), so the test derives it; a limb group has a decomposition exactly if its value is at most the capacity of the limbs.
//!
//! A row is ACCEPTED if every constraint evaluates to zero and every lookup of the row is either an interface tuple of the expected form or a value that
//! is in the range table / the power-of-two table. The test then requires, for every accepted row, the row-level statement: the output is the
//! requantization of the accumulator, the accumulator respects the bound of the exponent, a "largest" flag is set only where it is true (and never on a
//! padding row), a quantized value is the rounding of its float and the float does not exceed 127 after scaling. It also checks completeness: every
//! honest row is accepted.
//!
//! `cargo test` runs a reduced domain (seconds); `ROW_FULL=1 cargo test --release --test row_exhaustive` runs the full one (about 180 million candidate
//! rows, a few minutes). Both were checked by mutation: with any one of 19 constraints or lookups removed from `air/kind.rs`, a test here fails.
//!
//! What this does NOT cover: properties of many rows together (exactly one "largest" row, the multiplicities that link the components), which are LogUp
//! arguments checked by the verifier, and large shifts / mantissas only at sampled boundary values.

use std::collections::HashMap;

use stwo::core::Fraction;
use stwo::core::channel::Blake2sChannel;
use stwo::core::fields::m31::BaseField;
use stwo::core::fields::qm31::SecureField;
use stwo_constraint_framework::{EvalAtRow, FrameworkEval, Relation};

use tt_zkml::air::kind::{ActUse, BIAS_QMAX, BIG_TOP_WEIGHT, QCols, RqCols, SmCols, act_table_id, tag_acc, tag_fhit, tag_hit, tag_pre, tag_w, tag_x};
use tt_zkml::air::spec::{Activation, BITS_NARROW, BITS_WIDE, LayerSpec, Mode, activate};
use tt_zkml::air::{Kind, Lookups, NetEval, Which};

const P: i64 = (1 << 31) - 1;

/// The full domain (`ROW_FULL=1`) or the reduced one.
fn full() -> bool {
    std::env::var("ROW_FULL").is_ok_and(|v| v != "0")
}

fn f(v: i64) -> BaseField {
    BaseField::from(v.rem_euclid(P) as u32)
}

/// Evaluates the constraints of one row on concrete values: records every constraint value and every LogUp fraction.
struct RowEval<'a> {
    /// constants of the statement (tree 3)
    pre: &'a [BaseField],
    /// columns of the committed model (tree 0)
    model: &'a [BaseField],
    cols: &'a [BaseField],
    next_model: usize,
    next_pre: usize,
    next_col: usize,
    constraints_hold: bool,
    fractions: Vec<(SecureField, SecureField)>,
}

impl EvalAtRow for RowEval<'_> {
    type F = BaseField;
    type EF = SecureField;

    fn next_interaction_mask<const N: usize>(&mut self, interaction: usize, offsets: [isize; N]) -> [BaseField; N] {
        assert!(N == 1 && offsets[0] == 0, "the constraints read only the current row");
        let v = match interaction {
            0 => {
                self.next_model += 1;
                self.model[self.next_model - 1]
            }
            3 => {
                self.next_pre += 1;
                self.pre[self.next_pre - 1]
            }
            1 => {
                self.next_col += 1;
                self.cols[self.next_col - 1]
            }
            other => panic!("unexpected interaction {other}"),
        };
        [v; N]
    }

    fn add_constraint<G>(&mut self, constraint: G)
    where
        SecureField: std::ops::Mul<G, Output = SecureField> + From<G>,
    {
        let value: SecureField = SecureField::from(constraint);
        if value != <SecureField as num_traits::Zero>::zero() {
            self.constraints_hold = false;
        }
    }

    fn combine_ef(values: [BaseField; 4]) -> SecureField {
        SecureField::from_m31_array(values)
    }

    fn write_logup_frac(&mut self, fraction: Fraction<SecureField, SecureField>) {
        self.fractions.push((fraction.numerator, fraction.denominator));
    }

    fn finalize_logup_in_pairs(&mut self) {}
}

/// The lookups with random elements and the denominators of every valid table entry.
struct Oracle {
    lookups: Lookups,
    range: HashMap<SecureField, u32>,
    pow2: HashMap<SecureField, u32>,
    /// the rows of the activation table component the row under test may look up (set by the test of the table activations)
    act: std::cell::RefCell<std::collections::HashSet<SecureField>>,
}

impl Oracle {
    fn new() -> Self {
        let lookups = Lookups::draw(&mut Blake2sChannel::default());
        // (the rows under test are those of a small statement: copy 0 of the range table)
        let range = (0..=254u32).map(|v| (lookups.range.combine(&[BaseField::from(0u32), BaseField::from(v)]), v)).collect();
        let pow2 = (1..=25u32).map(|s| (lookups.pow2.combine(&[BaseField::from(s), BaseField::from(1u32 << s)]), s)).collect();
        Self { lookups, range, pow2, act: Default::default() }
    }

    fn tensor(&self, tag: u32, i: u32, j: u32, v: BaseField) -> SecureField {
        self.lookups.tensor.combine(&[BaseField::from(tag), BaseField::from(i), BaseField::from(j), v])
    }

    /// Evaluates the real constraints of `kind` on the row. Returns `None` if a constraint fails or a lookup is neither one of the `interface` tuples nor
    /// in a table; otherwise the numerators of the interface tuples, in the order of `interface`.
    fn accept(&self, kind: &Kind, pre: &[BaseField], model: &[BaseField], cols: &[BaseField], interface: &[SecureField]) -> Option<Vec<SecureField>> {
        let eval = RowEval { pre, model, cols, next_model: 0, next_pre: 0, next_col: 0, constraints_hold: true, fractions: Vec::new() };
        let eval = NetEval { kind: kind.clone(), lookups: self.lookups.clone(), range_start: 0, rand: tt_zkml::air::Rand::dummy(&[]) }.evaluate(eval);
        assert_eq!((eval.next_col, eval.next_pre, eval.next_model), (cols.len(), pre.len(), model.len()), "the row must have exactly the columns of the component");
        if !eval.constraints_hold {
            return None;
        }
        let one = SecureField::from(BaseField::from(1u32));
        let mut numerators = vec![None; interface.len()];
        for (num, den) in eval.fractions {
            if let Some(slot) = interface.iter().position(|d| *d == den) {
                assert!(numerators[slot].is_none(), "an interface tuple is used twice by one row");
                numerators[slot] = Some(num);
            } else if self.range.contains_key(&den) || self.pow2.contains_key(&den) || self.act.borrow().contains(&den) {
                if num != one {
                    return None;
                }
            } else {
                return None; // a value outside the tables
            }
        }
        Some(numerators.into_iter().map(|n| n.expect("every interface tuple of the component appears")).collect())
    }
}

/// The limbs (base 128, each at most 254) of a field element, if it has a decomposition: exactly the values up to the capacity of the limbs.
fn limbs(value: BaseField, n: usize) -> Option<Vec<BaseField>> {
    let mut v = value.0 as u64;
    let mut out = vec![BaseField::from(0u32); n];
    for t in (0..n).rev() {
        let d = (v / 128u64.pow(t as u32)).min(254);
        out[t] = BaseField::from(d as u32);
        v -= d * 128u64.pow(t as u32);
    }
    (v == 0).then_some(out)
}

/// Writes the limbs of `value`. If the value has no decomposition the limbs stay zero: with the constraint that defines the limb group in place such a
/// row is rejected by the real constraint code; if that constraint were missing, the row would be accepted and the test would see it.
///
/// In the RAW mode (`with_raw_limbs`) such a value is written whole into the lowest limb instead: the constraint that defines the group
/// then holds, and only the range check of that limb can refuse the row. That is what notices a missing range check of a limb where the
/// range matters (audit round 9: with canonical or zero limbs only, no row ever offered a limb outside the table).
fn put(cols: &mut [BaseField], idx: &[usize], value: BaseField) {
    if idx.is_empty() {
        return;
    }
    if let Some(l) = limbs(value, idx.len()) {
        for (&i, l) in idx.iter().zip(l) {
            cols[i] = l;
        }
    } else if RAW.with(|r| r.get()) {
        idx.iter().for_each(|&i| cols[i] = f(0));
        cols[idx[0]] = value;
    }
}

thread_local! {
    static RAW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// per limb group: how many rewritten rows `refuse_limbs_outside_the_table` has tried
    static SWAPS: std::cell::RefCell<HashMap<String, u64>> = std::cell::RefCell::new(HashMap::new());
    static SWAP_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn with_raw_limbs<T>(body: impl FnOnce() -> T) -> T {
    RAW.with(|r| r.set(true));
    let out = body();
    RAW.with(|r| r.set(false));
    out
}

/// An ACCEPTED row must be refused when one of its range-checked limb groups is written another way with the same sum and a limb outside
/// the table `0 ..= 254` (128 moved between two neighbouring limbs: `l_t - 128, l_(t+1) + 1` or the reverse). Every polynomial constraint
/// sees the same sums, so what refuses the row is the range lookup of that limb alone: without it the row is accepted and this fails.
/// It is a check that the lookup is THERE (some of these range checks are implied by other constraints, and then no wrong row shows
/// their absence). Called for a sample of the accepted rows (the first ones and every 61st).
fn refuse_limbs_outside_the_table(oracle: &Oracle, kind: &Kind, pre: &[BaseField], model: &[BaseField], cols: &[BaseField], interface: &[SecureField], groups: &[(&str, &[usize])]) {
    let calls = SWAP_CALLS.with(|c| { c.set(c.get() + 1); c.get() });
    if calls > 64 && calls % 61 != 0 {
        return;
    }
    for (label, idx) in groups {
        for t in 0..idx.len().saturating_sub(1) {
            for delta in [1i64, -1] {
                let mut other = cols.to_vec();
                other[idx[t]] = cols[idx[t]] - f(128 * delta);
                other[idx[t + 1]] = cols[idx[t + 1]] + f(delta);
                if idx.iter().all(|&i| other[i].0 <= 254) {
                    continue; // (another decomposition inside the table: a valid row)
                }
                SWAPS.with(|s| *s.borrow_mut().entry(label.to_string()).or_insert(0) += 1);
                assert!(oracle.accept(kind, pre, model, &other, interface).is_none(), "RANGE CHECK MISSING: the limbs `{label}` of an accepted row are not all looked up in the range table ({kind:?})");
            }
        }
    }
}

/// The limb groups that were rewritten (and refused) in this test so far: every one of `labels` must be among them.
fn assert_limb_groups_were_tried(labels: &[&str]) {
    SWAPS.with(|s| {
        for l in labels {
            assert!(s.borrow().get(*l).is_some_and(|&n| n > 0), "no accepted row had its limbs `{l}` rewritten (tried: {:?})", s.borrow().keys().collect::<Vec<_>>());
        }
    });
}

/// A deviation from the forced value of one derived column: the prover writes another value there (and everything that depends on it follows the
/// written value). With every constraint in place the real code rejects all of these unless the row is a valid one anyway.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Dev {
    None,
    /// the bound of a large shift: the magnitude column is this value, not `+-acc`
    BigM(i64),
    Ap(i64),
    Sa(i64),
    Half(i64),
    Qa(i64),
    R(i64),
    G(i64),
    Diff(i64),
    Hs(i64),
    Shift(i64),
    P2(i64),
    Ginv(i64),
    /// wide input rows: the exponent of the bound on `qa` (with its power of two from the table, and the limbs of the bound it gives)
    Sh2(i64),
    /// the committed model's sign / significand / exponent differs from the row's
    ModelS(i64),
    ModelM(i64),
    ModelE(i64),
}

fn field_int(v: SecureField) -> Option<i64> {
    let a = v.to_m31_array();
    (a[1].0 == 0 && a[2].0 == 0 && a[3].0 == 0).then(|| if a[0].0 as i64 > P / 2 { a[0].0 as i64 - P } else { a[0].0 as i64 })
}

// ------------------------------------------------------------------------------------------------------------------------------------------
// Requantization rows

/// The only row a prover can build for these interface values and flags (every other column is forced), if its limb groups have a decomposition.
/// `big`: for the bound of a large shift (`RqBig`), the free choices of its columns: the sign flag and the top limbs of `M` and of `D`.
fn requant_row(spec: &LayerSpec, c: &RqCols, acc: i64, out: i64, p: u32, e: u32, hp: u32, hn: u32, dev: Dev, big: (u32, u32, u32)) -> Option<Vec<BaseField>> {
    let mut cols = vec![BaseField::from(0u32); c.total];
    cols[c.acc] = f(acc);
    cols[c.out] = f(out);
    if spec.mode() == Mode::Zero {
        return Some(cols);
    }
    let qmax = spec.qmax() as i64;
    // wide activations: the limbs of the range checks (written from what the row holds; a value without a decomposition leaves them zero)
    let signed = |cols: &mut Vec<BaseField>, s: &tt_zkml::air::kind::Signed, v: BaseField| {
        put(cols, &s.lo, v + f(qmax));
        put(cols, &s.hi, f(qmax) - v);
    };
    if let Some(w) = &c.wide {
        signed(&mut cols, &w.out, f(out));
    }
    let mut a = f(acc);
    if let Some(r) = &c.relu {
        cols[r.p] = BaseField::from(p);
        let ap = if let Dev::Ap(v) = dev { f(v) } else { BaseField::from(p) * f(acc) };
        cols[r.ap] = ap;
        put(&mut cols, &r.ap_limbs, ap);
        put(&mut cols, &r.neg_limbs, (BaseField::from(p) - BaseField::from(1u32)) * f(acc));
        a = ap;
    }
    match spec.mode() {
        Mode::Left(ko) => {
            let sa = if let Dev::Sa(v) = dev { f(v) } else { f(acc) * f(1 << ko) };
            cols[c.left_scaled.unwrap()] = sa;
            if let Some((wa, ws)) = c.wide.as_ref().and_then(|w| w.left.as_ref()) {
                signed(&mut cols, wa, f(acc));
                signed(&mut cols, ws, sa);
            }
        }
        Mode::Right(s) => {
            let r = c.right.as_ref().unwrap();
            let h = f(1 << (s - 1));
            let rem = a - f(out) * f(1 << s);
            cols[r.e] = BaseField::from(e);
            if let Dev::Half(v) = dev {
                cols[r.half] = f(v);
            }
            if e == 1 {
                if !matches!(dev, Dev::Half(_)) {
                    cols[r.half] = f(out) * BaseField::from(2u32).inverse();
                }
            } else {
                put(&mut cols, &r.v1_limbs, h - f(1) + rem);
                put(&mut cols, &r.v2_limbs, h - f(1) - rem);
            }
            put(&mut cols, &r.u1_limbs, f(qmax << s) - f(acc));
            put(&mut cols, &r.u2_limbs, f(qmax << s) + f(acc));
            if let Some(b) = &r.big {
                let (sg, tm, td) = big;
                let top = f(BIG_TOP_WEIGHT as i64);
                cols[b.sg] = BaseField::from(sg);
                let m = if let Dev::BigM(v) = dev { f(v) } else { (f(1) - BaseField::from(2 * sg)) * f(acc) };
                cols[b.m[4]] = BaseField::from(tm);
                put(&mut cols, &b.m[..4], m - BaseField::from(tm) * top);
                cols[b.d[4]] = BaseField::from(td);
                put(&mut cols, &b.d[..4], f(qmax << s) - m - BaseField::from(td) * top);
            }
            if let Some(hl) = c.wide.as_ref().and_then(|w| w.half.as_ref()) {
                let half = cols[r.half];
                put(&mut cols, hl, half + f(qmax / 2));
            }
        }
        Mode::Zero => unreachable!(),
    }
    let h = c.hit.as_ref().unwrap();
    let t = spec.hit_threshold() as i64;
    cols[h.hp] = BaseField::from(hp);
    cols[h.hn] = BaseField::from(hn);
    put(&mut cols, &h.limbs, BaseField::from(hp) * f(acc - t) + BaseField::from(hn) * f(-acc - t));
    Some(cols)
}

#[derive(Default)]
struct Count {
    candidates: u64,
    accepted: u64,
}

fn check_requant(oracle: &Oracle, spec: LayerSpec, accs: &[i64], outs: &[i64], deviations: bool, count: &mut Count) {
    let kind = Kind::Requant { layer: 0, spec, consumers: 3, act: None, next: [Option::None, Option::None] };
    let c = RqCols::new(&spec);
    let (i, j) = (1u32, 2u32);
    let qmax = spec.qmax() as i64;
    let bound_ok = |acc: i64| match spec.mode() {
        Mode::Zero => acc == 0,
        Mode::Left(ko) => acc.abs() << ko <= qmax,
        Mode::Right(s) => acc.abs() <= qmax << s,
    };
    let t = spec.hit_threshold() as i64;
    // An accumulator is a field element; the integer it stands for is its signed representative (the bound of the requantization is below
    // half the modulus at every shift). Values given as other representatives are the same rows.
    let mut accs: Vec<i64> = accs.iter().map(|&a| { let r = a.rem_euclid(P); if r > P / 2 { r - P } else { r } }).collect();
    accs.sort();
    accs.dedup();
    let accs = &accs[..];
    // the bound of a large shift: every sign flag (also one that is not a bit) with every top limb (also the ones above 2, up to 7:
    // with them a magnitude and its difference to the bound reach every field element)
    let is_big = c.right.as_ref().is_some_and(|r| r.big.is_some());
    let bigs: Vec<(u32, u32, u32)> = if is_big {
        (0..3u32).flat_map(|sg| (0..8u32).flat_map(move |tm| (0..8u32).map(move |td| (sg, tm, td)))).collect()
    } else {
        vec![(0, 0, 0)]
    };
    // (with a magnitude that is not the accumulator's: the honest choices of the rest)
    let bigs_dev: Vec<(u32, u32, u32)> = (0..2u32).flat_map(|sg| (0..3u32).flat_map(move |tm| (0..3u32).map(move |td| (sg, tm, td)))).collect();
    let flags: Vec<(u32, u32, u32, u32)> = if spec.mode() == Mode::Zero {
        vec![(0, 0, 0, 0)]
    } else {
        let ps: &[u32] = if spec.relu() { &[0, 1] } else { &[0] };
        let es: &[u32] = if matches!(spec.mode(), Mode::Right(_)) { &[0, 1] } else { &[0] };
        ps.iter().flat_map(|&p| es.iter().flat_map(move |&e| [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(hp, hn)| (p, e, hp, hn)))).collect()
    };
    for real in [1u32, 0] {
        let pre = [BaseField::from(i), BaseField::from(j), BaseField::from(real), BaseField::from(3 * real)];
        for &acc in accs {
            let mut honest_accepted = false;
            let mut honest_hit_accepted = false;
            let honest_out = if bound_ok(acc) { Some(activate(acc as i32, &spec) as i64) } else { None };
            for &out in outs {
                for &(p, e, hp, hn) in &flags {
                  let big_devs = |acc: i64| -> Vec<Dev> {
                      let bound = match spec.mode() { Mode::Right(s) => qmax << s, _ => 0 };
                      vec![Dev::BigM(0), Dev::BigM(bound), Dev::BigM(acc.abs() % (bound + 1)), Dev::BigM(1)]
                  };
                  let devs: Vec<Dev> = if is_big {
                      std::iter::once(Dev::None).chain(big_devs(acc)).collect()
                  } else if deviations {
                      vec![Dev::None, Dev::Ap(acc), Dev::Ap(0), Dev::Ap(-acc), Dev::Ap(acc.abs()), Dev::Sa(0), Dev::Sa(out), Dev::Half(0), Dev::Half((out - 1) / 2), Dev::Half(out)]
                  } else {
                      vec![Dev::None]
                  };
                  for dev in devs {
                   for &big in if matches!(dev, Dev::BigM(_)) { &bigs_dev } else { &bigs } {
                    let Some(cols) = requant_row(&spec, &c, acc, out, p, e, hp, hn, dev, big) else { continue };
                    count.candidates += 1;
                    let mut interface = vec![oracle.tensor(tag_acc(0), i, j, f(acc)), oracle.tensor(tag_x(1), i, j, f(out))];
                    if c.hit.is_some() {
                        interface.push(oracle.tensor(tag_hit(0), 0, 0, f(0)));
                    }
                    let Some(nums) = oracle.accept(&kind, &pre, &[], &cols, &interface) else { continue };
                    count.accepted += 1;
                    {
                        let mut groups: Vec<(&str, &[usize])> = Vec::new();
                        if let Some(r) = &c.relu {
                            groups.extend([("requant ap", &r.ap_limbs[..]), ("requant neg", &r.neg_limbs[..])]);
                        }
                        if let Some(r) = &c.right {
                            groups.extend([("requant v1", &r.v1_limbs[..]), ("requant v2", &r.v2_limbs[..]), ("requant u1", &r.u1_limbs[..]), ("requant u2", &r.u2_limbs[..])]);
                            if let Some(b) = &r.big {
                                groups.extend([("requant big m", &b.m[..4]), ("requant big d", &b.d[..4])]);
                            }
                        }
                        if let Some(h) = &c.hit {
                            groups.push(("requant hit", &h.limbs[..]));
                        }
                        if let Some(w) = &c.wide {
                            groups.extend([("wide requant out lo", &w.out.lo[..]), ("wide requant out hi", &w.out.hi[..])]);
                            if let Some(h) = &w.half {
                                groups.push(("wide requant half", &h[..]));
                            }
                            if let Some((a, sc)) = &w.left {
                                groups.extend([("wide requant left acc lo", &a.lo[..]), ("wide requant left acc hi", &a.hi[..]), ("wide requant left scaled lo", &sc.lo[..]), ("wide requant left scaled hi", &sc.hi[..])]);
                            }
                        }
                        refuse_limbs_outside_the_table(oracle, &kind, &pre, &[], &cols, &interface, &groups);
                    }
                    let ctx = format!("spec {spec:?} real {real} acc {acc} out {out} flags p={p} e={e} hp={hp} hn={hn} deviation {dev:?}");
                    assert_eq!(field_int(nums[0]), Some(real as i64), "the accumulator is consumed once per real row: {ctx}");
                    assert_eq!(field_int(nums[1]), Some(-(3 * real as i64)), "the output is yielded once per consumer: {ctx}");
                    let hit = if c.hit.is_some() { field_int(nums[2]).expect("a hit count") } else { 0 };
                    if real == 0 {
                        // a padding row is free, but it must not count as the "largest" row
                        assert_eq!(hit, 0, "SOUNDNESS: a padding row counts as the largest accumulator: {ctx}");
                        continue;
                    }
                    assert!(bound_ok(acc), "SOUNDNESS: an accumulator beyond the bound of the exponent is accepted: {ctx}");
                    assert_eq!(Some(out), honest_out, "SOUNDNESS: an output that is not the requantization is accepted: {ctx}");
                    assert!(hit == 0 || hit == 1, "SOUNDNESS: one row counts {hit} times as the largest: {ctx}");
                    if hit == 1 {
                        assert!(acc.abs() >= t, "SOUNDNESS: a row below the threshold {t} counts as the largest: {ctx}");
                        honest_hit_accepted = true;
                    } else {
                        honest_accepted = true;
                    }
                   }
                  }
                }
            }
            if real == 1 {
                if let Some(o) = honest_out.filter(|o| outs.contains(o)) {
                    assert!(honest_accepted, "COMPLETENESS: the honest row acc {acc} out {o} is not accepted ({spec:?})");
                    if spec.mode() != Mode::Zero && acc.abs() >= t {
                        assert!(honest_hit_accepted, "COMPLETENESS: the honest largest row acc {acc} is not accepted with its flag ({spec:?})");
                    }
                }
            }
        }
    }
}

fn spec(relu: bool, ko: i32) -> LayerSpec {
    LayerSpec { m: 2, k: 2, n: 4, act: relu.into(), ko, kw: 0, kx: 0, bits: 7, bias: false, skip_from: Option::None, input_from: Option::None, zin: 7, geo: Default::default(), wq: false }
}

#[test]
fn requantization_rows_exhaustive() {
    let oracle = Oracle::new();
    let mut count = Count::default();
    let all_outs: Vec<i64> = (-130..=130).collect();
    // a field element that is "-1 / 2", "+-2^30", and other values a wrap-around attack would use
    let odd: Vec<i64> = vec![1 << 25, -(1 << 25), 1 << 30, (1 << 30) - 1, P - 1, P / 2, (P + 1) / 2, 1 << 24, 33554431];
    for relu in [false, true] {
        // zero mode
        check_requant(&oracle, spec(relu, 127), &(-3..=3).chain([127, -127, 1 << 20]).collect::<Vec<_>>(), &all_outs, false, &mut count);
        // left shifts: every exponent, every accumulator around and beyond the range
        for ko in if full() { vec![0, 1, 2, 3, 4, 5, 6] } else { vec![0, 1, 6] } {
            let accs: Vec<i64> = (-140..=140).chain([255, -255, 256, -256, 300, -300]).chain(odd.iter().copied()).collect();
            check_requant(&oracle, spec(relu, ko), &accs, &all_outs, false, &mut count);
        }
        // right shifts: small shifts with every accumulator up to beyond the bound and every output
        for s in 1..=(if full() { 3u32 } else { 1 }) {
            let lim = (127i64 << s) + (4 << s);
            let accs: Vec<i64> = (-lim..=lim).chain(odd.iter().copied()).collect();
            check_requant(&oracle, spec(relu, -(s as i32)), &accs, &all_outs, false, &mut count);
        }
        // larger shifts (also where the number of limbs of the remainder changes: 7, 8, 14, 15, and the largest, 20): accumulators around every rounding
        // boundary of a few outputs and around the bound, every output
        for s in if full() { vec![4u32, 7, 8, 14, 15, 20] } else { vec![2, 7, 20] } {
            let (unit, half) = (1i64 << s, 1i64 << (s - 1));
            let mut accs: Vec<i64> = Vec::new();
            for q in [0i64, 1, 2, 3, 62, 63, 64, 65, 125, 126, 127, 128, 129] {
                for d in [-half - 1, -half, -half + 1, -1, 0, 1, half - 1, half, half + 1] {
                    accs.extend([q * unit + d, -(q * unit + d)]);
                }
            }
            accs.extend(odd.iter().copied());
            accs.sort();
            accs.dedup();
            check_requant(&oracle, spec(relu, -(s as i32)), &accs, &all_outs, false, &mut count);
        }
    }
    println!("requantization rows: {} candidate rows, {} accepted", count.candidates, count.accepted);
    assert!(count.accepted > 100);
}

/// The LARGE shifts (22 with 7-bit activations, 19 and 20 with 10 bits; and 21 with 7 bits, the last one of the two-sided bound check):
/// the accumulator as a sign and a magnitude (`RqBig`). Accumulators around the rounding boundaries of a few quotients, around the
/// bound `qmax * 2^s` on both sides, around the weights of the top limbs (`2^28`, `2^29`, `2^29 - 2 + t * 2^28`), around half the
/// modulus (where an integer and its negative are one field element) and the values a wrap-around would use. Every sign flag 0, 1, 2
/// and every top limb 0 to 3 is offered for every row. With and without a ReLU (whose range checks are replaced by `p = 1 - sg` here).
#[test]
fn large_shift_requantization_rows() {
    let oracle = Oracle::new();
    let mut count = Count::default();
    for (bits, shifts) in [(BITS_NARROW, vec![21u32, 22]), (BITS_WIDE, vec![19, 20])] {
        let qmax = (1i64 << bits) - 1;
        for s in shifts {
            let (unit, half, bound) = (1i64 << s, 1i64 << (s - 1), qmax << s);
            let mut accs: Vec<i64> = Vec::new();
            for q in [0i64, 1, qmax / 2, qmax - 1, qmax, qmax + 1] {
                for d in [-half - 1, -half, -half + 1, 0, half - 1, half, half + 1] {
                    accs.extend([q * unit + d, -(q * unit + d)]);
                }
            }
            for v in [bound, 1 << 28, 1 << 29, (1 << 29) - 2, (1 << 29) - 2 + (1 << 28), (1 << 30) - 2, 1 << 30, P / 2, (P + 1) / 2, P - bound, P - 1, 2 * bound] {
                for d in -1..=1 {
                    accs.extend([v + d, -(v + d)]);
                }
            }
            // magnitudes that only a top limb above 2 holds (their difference to the bound is then another such value)
            for t in 3..=7i64 {
                for j in [0i64, 1, (1 << 29) - 2] {
                    accs.extend([t * (1 << 28) + j, -(t * (1 << 28) + j)]);
                }
            }
            accs.sort();
            accs.dedup();
            let mut outs: Vec<i64> = (0..=2).chain(qmax / 2..=qmax / 2 + 1).chain(qmax - 1..=qmax + 2).collect();
            outs.extend(outs.clone().iter().map(|o| -o));
            let wrap = 1i64 << (31 - s);
            for q in [0i64, qmax] {
                outs.extend([q + wrap, -q - wrap, q - wrap]);
            }
            outs.retain(|o| o.abs() <= (P - 1) / 2);
            outs.sort();
            outs.dedup();
            for relu in [false, true] {
                let sp = LayerSpec { bits, zin: bits as i32, ..spec(relu, -(s as i32)) };
                assert_eq!(RqCols::new(&sp).right.unwrap().big.is_some(), (bits, s) != (BITS_NARROW, 21), "which shifts have the large bound");
                check_requant(&oracle, sp, &accs, &outs, false, &mut count);
            }
        }
    }
    println!("large shifts: {} candidate rows, {} accepted", count.candidates, count.accepted);
    assert!(count.accepted > 100);
    assert_limb_groups_were_tried(&["requant big m", "requant big d", "requant v1", "requant v2", "requant hit"]);
}

/// The same for the 10-bit activations (`bits: 10`: outputs in `[-1023, 1023]`, the range checks by limbs). The outputs tried are the ones around
/// zero, around the ends of the range, around every quotient used, and the values a wrap-around would use (an output plus a multiple of
/// `2^(31 - s)`, where `out * 2^s` passes the modulus).
#[test]
fn wide_requantization_rows_exhaustive() {
    let oracle = Oracle::new();
    let mut count = Count::default();
    let wide = |relu: bool, ko: i32| LayerSpec { bits: BITS_WIDE, zin: 10, ..spec(relu, ko) };
    let odd: Vec<i64> = vec![1 << 25, -(1 << 25), 1 << 30, (1 << 30) - 1, P - 1, P / 2, (P + 1) / 2, 1 << 24, 33554431];
    let quotients = [0i64, 1, 2, 3, 127, 128, 510, 511, 512, 513, 1021, 1022, 1023, 1024, 1025];
    let mut base_outs: Vec<i64> = (-6..=6).chain(-1030..=-1016).chain(1016..=1030).chain([127, 128, 254, 255, 256, 2046, 2047, 2048, -2046, -2047, 16383, 16384, 32766, 32767]).collect();
    for q in quotients {
        base_outs.extend([q - 1, q, q + 1, -q - 1, -q, -q + 1]);
    }
    for relu in [false, true] {
        check_requant(&oracle, wide(relu, 127), &(-3..=3).chain([1023, -1023, 1 << 20]).collect::<Vec<_>>(), &base_outs, false, &mut count);
        // left shifts
        for ko in if full() { vec![0, 1, 2, 5, 8, 9] } else { vec![0, 1, 9] } {
            let accs: Vec<i64> = (-1040..=1040).chain([2046, -2046, 2047, 2048, -2048, 4096]).chain(odd.iter().copied()).collect();
            check_requant(&oracle, wide(relu, ko), &accs, &base_outs, false, &mut count);
        }
        // right shifts: accumulators around every rounding boundary of the quotients and around the bound, with the largest shift, 18, where
        // the bound check fills its limbs and `out * 2^s` can pass the modulus
        for s in if full() { vec![1u32, 2, 7, 8, 14, 15, 17, 18] } else { vec![1, 7, 18] } {
            let (unit, half) = (1i64 << s, 1i64 << (s - 1));
            let mut accs: Vec<i64> = Vec::new();
            for q in quotients {
                for d in [-half - 1, -half, -half + 1, -1, 0, 1, half - 1, half, half + 1] {
                    accs.extend([q * unit + d, -(q * unit + d)]);
                }
            }
            accs.extend(odd.iter().copied());
            accs.sort();
            accs.dedup();
            let mut outs = base_outs.clone();
            let wrap = 1i64 << (31 - s);
            for q in [0i64, 1, 2, 511, 512, 1022, 1023] {
                for t in 1..=4 {
                    outs.extend([q + t * wrap, -q - t * wrap, q - t * wrap]);
                }
            }
            // (one field element per candidate: beyond half the modulus an integer is another candidate's element)
            outs.retain(|o| o.abs() <= (P - 1) / 2);
            outs.sort();
            outs.dedup();
            check_requant(&oracle, wide(relu, -(s as i32)), &accs, &outs, true, &mut count);
        }
    }
    println!("wide requantization rows: {} candidate rows, {} accepted", count.candidates, count.accepted);
    assert!(count.accepted > 100);
    assert_limb_groups_were_tried(&[
        "wide requant out lo", "wide requant out hi", "wide requant half", "wide requant left acc lo", "wide requant left acc hi", "wide requant left scaled lo",
        "wide requant left scaled hi", "requant ap", "requant neg", "requant v1", "requant v2", "requant u1", "requant u2", "requant hit",
    ]);
}

/// The wide requantization and the wide input once more with the RAW limbs (`put`): a value that has no limbs is written whole into the
/// lowest limb of its group, so the sums hold and only the range check of that limb refuses the row. Where a range matters (the raw
/// accumulator and its scaled value in a left shift, where `acc * 2^ko` could pass the modulus; the limbs of `qa` and of the bound on it
/// in the input), a missing range check lets a wrong row through, and the checks of `check_requant` / `check_tensor_bits` see it.
#[test]
fn wide_rows_with_a_whole_value_in_one_limb() {
    let oracle = Oracle::new();
    let mut count = Count::default();
    let wide = |relu: bool, ko: i32| LayerSpec { bits: BITS_WIDE, zin: 10, ..spec(relu, ko) };
    let odd: Vec<i64> = vec![1 << 25, -(1 << 25), 1 << 30, (1 << 30) - 1, P - 1, P / 2, (P + 1) / 2, 1 << 24, 33554431];
    let mut outs: Vec<i64> = (-6..=6).chain(-1030..=-1016).chain(1016..=1030).chain([127, 128, 254, 255, 256, 511, 512, 2046, 2047, 2048, -2046, -2047, 16383, 16384, 32766, 32767]).collect();
    with_raw_limbs(|| {
        for relu in [false, true] {
            for ko in [0, 1, 5, 9] {
                // accumulators whose scaled value passes the modulus and comes back into [-1023, 1023]: acc = (k p + v) / 2^ko
                let mut accs: Vec<i64> = (-1040..=1040).chain([2046, -2046, 2047, 2048, -2048, 4096]).chain(odd.iter().copied()).collect();
                for k in 1..=3i64 {
                    for v in [-1023i64, -512, -1, 0, 1, 2, 511, 1023] {
                        let wrapped = k * P + v;
                        if wrapped % (1 << ko) == 0 {
                            accs.extend([wrapped >> ko, -(wrapped >> ko)]);
                        }
                    }
                }
                check_requant(&oracle, wide(relu, ko), &accs, &outs, true, &mut count);
            }
            for s in [1u32, 7, 18] {
                let (unit, half) = (1i64 << s, 1i64 << (s - 1));
                let mut accs: Vec<i64> = odd.clone();
                for q in [0i64, 1, 2, 511, 512, 1022, 1023, 1024, 1025] {
                    for d in [-half - 1, -half, -half + 1, -1, 0, 1, half - 1, half, half + 1] {
                        accs.extend([q * unit + d, -(q * unit + d)]);
                    }
                }
                let wrap = 1i64 << (31 - s);
                let mut all = outs.clone();
                for q in [0i64, 1, 511, 1023] {
                    all.extend([q + wrap, -q - wrap, q - wrap]);
                }
                all.retain(|o| o.abs() <= (P - 1) / 2);
                all.sort();
                all.dedup();
                check_requant(&oracle, wide(relu, -(s as i32)), &accs, &all, true, &mut count);
            }
        }
        outs.clear();
        check_tensor_bits(&oracle, Which::X, &[3, 14, 22, 24, 25], false, true, BITS_WIDE, &mut count);
    });
    println!("wide rows with raw limbs: {} candidate rows, {} accepted", count.candidates, count.accepted);
    assert!(count.accepted > 100);
}

// ------------------------------------------------------------------------------------------------------------------------------------------
// Tensor rows (the quantization of a public float)

fn tensor_row(kexp: i32, c: &QCols, sign: u32, m: i64, ep: i64, q: i64, cl: u32, e: u32, z: u32, h: u32, dev: Dev) -> Option<Vec<BaseField>> {
    let mut cols = vec![BaseField::from(0u32); c.total];
    cols[c.q] = f(q);
    cols[c.s] = BaseField::from(sign);
    cols[c.m] = f(m);
    cols[c.ep] = f(ep);
    let Some(n) = &c.nz else { return Some(cols) };
    let one = BaseField::from(1u32);
    let qa = if let Dev::Qa(v) = dev { f(v) } else if sign == 1 { -f(q) } else { f(q) };
    let raw = 150 - kexp as i64 - ep;
    let sh = if let Dev::Shift(v) = dev { v } else if cl == 1 { 25 } else { raw };
    if !(1..=25).contains(&sh) {
        return None; // no row of the power-of-two table
    }
    let p2 = if let Dev::P2(v) = dev { f(v) } else { f(1 << sh) };
    put(&mut cols, &n.ml, f(m));
    cols[n.qa] = qa;
    cols[n.p2] = p2;
    cols[n.sh] = f(sh);
    cols[n.c] = BaseField::from(cl);
    cols[n.diff] = if let Dev::Diff(v) = dev { f(v) } else if cl == 1 { f(raw - 25) } else { f(24 - raw) };
    let r = if let Dev::R(v) = dev { f(v) } else { f(m) - qa * p2 };
    cols[n.r] = r;
    let half = f(1 << (sh - 1));
    cols[n.e] = BaseField::from(e);
    if let Dev::Half(v) = dev {
        cols[n.half] = f(v);
    } else if e == 1 {
        cols[n.half] = qa * BaseField::from(2u32).inverse();
    }
    if e == 0 {
        put(&mut cols, &n.v1, half - one + r);
        put(&mut cols, &n.v2, half - one - r);
    }
    let qmax: i64 = if n.wide.is_some() { 1023 } else { 127 };
    let g = if let Dev::G(v) = dev { f(v) } else { f(qmax) - qa };
    cols[n.g] = g;
    if let Some(w) = &n.wide {
        // the limbs of the wide range checks, and the bound that keeps qa * 2^sh below the modulus (sh is in 1 ..= 25 here)
        let half = cols[n.half];
        put(&mut cols, &w.qa, qa);
        put(&mut cols, &w.g, g);
        put(&mut cols, &w.half, half);
        let sh2 = if let Dev::Sh2(v) = dev { v } else { 26 - sh };
        cols[w.sh2] = f(sh2);
        cols[w.n2] = f(1 << sh2);
        put(&mut cols, &w.nowrap, f(32) * f(1 << sh2) - one - qa);
    }
    cols[n.z] = BaseField::from(z);
    if z == 1 {
        put(&mut cols, &n.rn, -r);
    } else if g != f(0) {
        cols[n.ginv] = g.inverse();
    }
    if let Dev::Ginv(v) = dev {
        cols[n.ginv] = f(v);
    }
    cols[n.h] = BaseField::from(h);
    cols[n.hs] = if let Dev::Hs(v) = dev { f(v) } else { BaseField::from(h) * f(20 - sh) };
    if h == 1 {
        put(&mut cols, &n.hv, f(2 * m) - f(qmax) * p2 - one);
    }
    Some(cols)
}

/// `round_half_even(m / 2^raw)` and whether `m / 2^raw <= qmax`, exactly.
fn reference(m: i64, raw: i64, qmax: i64) -> (i64, bool) {
    if raw >= 40 {
        return (0, true);
    }
    let (m, unit) = (m as i128, 1i128 << raw);
    let (q, rem) = (m / unit, m % unit);
    let rounded = if 2 * rem > unit || (2 * rem == unit && q % 2 == 1) { q + 1 } else { q };
    (rounded as i64, m <= qmax as i128 * unit)
}

/// Checks every tensor row over the given raw shifts. `dense`: many significands around every rounding boundary; `deviations`: also rows in which one
/// derived column is written with another value.
fn check_tensor(oracle: &Oracle, which: Which, raws: &[i64], dense: bool, deviations: bool, count: &mut Count) {
    check_tensor_bits(oracle, which, raws, dense, deviations, BITS_NARROW, count)
}

/// `bits`: 10 checks the input of a network with wide activations (`which` must be X): values up to 1023, the range checks by limbs, and the
/// bound that keeps `qa * 2^sh` below the modulus. The values tried for `q` then include, for every float, its true value plus multiples of
/// `2^(31 - raw)`: what a prover could write if `qa * 2^sh` were allowed to wrap.
fn check_tensor_bits(oracle: &Oracle, which: Which, raws: &[i64], dense: bool, deviations: bool, bits: u32, count: &mut Count) {
    let kexp = 3;
    let tid = if which == Which::W { 1 } else { 0 };
    let layer_spec = LayerSpec { m: 2, k: 2, n: 4, act: Activation::None, ko: -5, kw: kexp, kx: 0, bits, bias: false, skip_from: Option::None, input_from: Option::None, zin: bits as i32, geo: Default::default(), wq: false };
    let wide = bits == BITS_WIDE;
    assert!(!wide || which == Which::X);
    let qmax: i64 = if wide { 1023 } else { 127 };
    let kind = Kind::Tensor { layer: 0, which, spec: layer_spec, kexp, tid, skips: 0, part: None };
    let c = kind.qcols(kexp);
    assert_eq!(c.nz.as_ref().unwrap().wide.is_some(), wide);
    let (i, j) = (1u32, 3u32);
    let base_qs: Vec<i64> =
        if wide { (-6..=6).chain(-1030..=-1016).chain(1016..=1030).chain([-513, -512, -511, -129, -128, -127, 127, 128, 129, 255, 256, 257, 511, 512, 513]).collect() } else { (-130..=130).collect() };
    let value_tag = if which == Which::W { tag_w(0) } else { tag_x(0) };
    for real in [1u32, 0] {
        let pre = [BaseField::from(i), BaseField::from(j), BaseField::from(2 * real), BaseField::from(real)];
        for &raw in raws {
            let ep = 150 - kexp as i64 - raw;
            assert!((1..=254).contains(&ep));
            // significands: around every rounding boundary of a few quotients, and the ends of the 24-bit range
            let mut ms: Vec<i64> = vec![0, 1, 2, 3, (1 << 23) - 1, 1 << 23, (1 << 23) + 1, (1 << 24) - 1];
            if (1..=24).contains(&raw) {
                let (unit, half) = (1i64 << raw, 1i64 << (raw - 1));
                let quotients: &[i64] = if wide {
                    &[0, 1, 2, 3, 127, 128, 511, 512, 1022, 1023, 1024, 1025]
                } else if dense {
                    &[0, 1, 2, 3, 31, 32, 33, 63, 64, 65, 126, 127, 128, 129, 191, 192, 254, 255]
                } else {
                    &[0, 1, 2, 63, 64, 126, 127, 128]
                };
                for &q in quotients {
                    for d in [-half - 1, -half, -half + 1, -1, 0, 1, half - 1, half, half + 1] {
                        ms.push(q * unit + d);
                    }
                }
            }
            ms.retain(|m| (0..1 << 24).contains(m));
            ms.sort();
            ms.dedup();
            for &m in &ms {
                let (true_qa, fits) = if raw >= 1 { reference(m, raw, qmax) } else { (0, false) };
                // the values tried for q: the fixed ones, and for a wide tensor the true value and what a wrap-around of qa * 2^sh would allow
                let mut qs = base_qs.clone();
                if wide {
                    let wrap = 1i64 << (31 - raw.clamp(1, 25));
                    for t in 0..=8 {
                        for d in [-1, 0, 1] {
                            qs.extend([true_qa + t * wrap + d, -(true_qa + t * wrap + d)]);
                        }
                    }
                    qs.retain(|q| q.abs() <= 1040);
                    qs.sort();
                    qs.dedup();
                }
                for sign in [0u32, 1] {
                    let honest_q = if sign == 1 { -true_qa } else { true_qa };
                    // (a wide row needs a shift of at least 3, or its bound 2^(31 - sh) - 1 - qa does not fit the limbs: an honest row has at
                    // least 14, see QWide)
                    let supported = raw >= if wide { 3 } else { 1 } && fits;
                    let mut honest_accepted = false;
                    for &q in &qs {
                        for flags in 0..16u32 {
                            let (cl, e, z, h) = (flags & 1, (flags >> 1) & 1, (flags >> 2) & 1, (flags >> 3) & 1);
                            let devs: Vec<Dev> = if deviations {
                                let sh = if cl == 1 { 25 } else { raw.clamp(1, 25) };
                                let true_r = m - true_qa * (1i64 << sh.min(24));
                                vec![
                                    Dev::None,
                                    Dev::Qa(true_qa), Dev::Qa(0), Dev::Qa(q.abs()), Dev::Qa(64), Dev::Qa(qmax),
                                    Dev::R(0), Dev::R(true_r), Dev::R(1 << (sh - 1)), Dev::R(-1),
                                    Dev::G(0), Dev::G(1), Dev::G(qmax - q.abs()),
                                    Dev::Diff(0), Dev::Hs(0), Dev::Half(0), Dev::Half(q.abs() / 2), Dev::Ginv(0), Dev::Ginv(1),
                                    Dev::Shift(1), Dev::Shift(17), Dev::Shift(24), Dev::Shift(25), Dev::P2(1), Dev::P2(1 << 24),
                                    // the committed model says something else than the row (weights only)
                                    Dev::ModelS(1 - sign as i64), Dev::ModelM(m + 1), Dev::ModelM(0), Dev::ModelE(ep + 1), Dev::ModelE(1),
                                    // a looser (or tighter) bound on qa than the shift gives (wide rows only)
                                    Dev::Sh2(1), Dev::Sh2(27 - sh), Dev::Sh2(28 - sh), Dev::Sh2(8), Dev::Sh2(12), Dev::Sh2(22),
                                ]
                            } else {
                                vec![Dev::None]
                            };
                            for dev in devs {
                                if matches!(dev, Dev::Sh2(v) if !wide || !(1..=25).contains(&v)) {
                                    continue;
                                }
                                let Some(cols) = tensor_row(kexp, &c, sign, m, ep, q, cl, e, z, h, dev) else { continue };
                                count.candidates += 1;
                                // the weights are pinned by the committed model (tree 0), the input by the verifier's public float (a lookup)
                                let model: Vec<BaseField> = if which == Which::W {
                                    let (mut ms, mut mm, mut me) = (sign as i64, m, ep);
                                    match dev {
                                        Dev::ModelS(v) => ms = v,
                                        Dev::ModelM(v) => mm = v,
                                        Dev::ModelE(v) => me = v,
                                        _ => {}
                                    }
                                    vec![f(ms), f(mm), f(me)]
                                } else {
                                    if matches!(dev, Dev::ModelS(_) | Dev::ModelM(_) | Dev::ModelE(_)) {
                                        continue;
                                    }
                                    Vec::new()
                                };
                                let mut interface = vec![oracle.tensor(value_tag, i, j, f(q)), oracle.tensor(tag_fhit(tid), 0, 0, f(0))];
                                if which == Which::X {
                                    interface.push(oracle.lookups.float.combine(&[BaseField::from(tid), BaseField::from(i), BaseField::from(j), BaseField::from(sign), f(m), f(ep)]));
                                }
                                let Some(nums) = oracle.accept(&kind, &pre, &model, &cols, &interface) else { continue };
                                count.accepted += 1;
                                if let Some(n) = &c.nz {
                                    let mut groups: Vec<(&str, &[usize])> = vec![("tensor v1", &n.v1[..]), ("tensor v2", &n.v2[..]), ("tensor rn", &n.rn[..]), ("tensor hv", &n.hv[..]), ("tensor m", &n.ml[..])];
                                    if let Some(w) = &n.wide {
                                        groups.extend([("wide input qa", &w.qa[..]), ("wide input g", &w.g[..]), ("wide input half", &w.half[..]), ("wide input nowrap", &w.nowrap[..])]);
                                        // the bound on qa: `n2` must be a row of the power-of-two table next to `sh2`. Another n2 with the limbs
                                        // of the bound it gives satisfies every polynomial constraint: only the lookup of (sh2, n2) refuses it
                                        for other_n2 in [cols[w.n2] + f(1), cols[w.n2] * f(2), cols[w.n2] + f(1 << 20)] {
                                            let mut other = cols.clone();
                                            other[w.n2] = other_n2;
                                            let bound = other_n2 * f(32) - f(1) - cols[n.qa];
                                            if let Some(l) = limbs(bound, w.nowrap.len()) {
                                                w.nowrap.iter().zip(l).for_each(|(&i, l)| other[i] = l);
                                                SWAPS.with(|s| *s.borrow_mut().entry("wide input (sh2, n2)".to_string()).or_insert(0) += 1);
                                                assert!(oracle.accept(&kind, &pre, &model, &other, &interface).is_none(), "LOOKUP MISSING: a bound n2 that is not 2^sh2 is accepted");
                                            }
                                        }
                                    }
                                    refuse_limbs_outside_the_table(oracle, &kind, &pre, &model, &cols, &interface, &groups);
                                }
                                let ctx = format!("{which:?} real {real} raw {raw} m {m} sign {sign} q {q} flags c={cl} e={e} z={z} h={h} deviation {dev:?}");
                                assert!(!matches!(dev, Dev::ModelS(_) | Dev::ModelM(_) | Dev::ModelE(_)) || model == vec![f(sign as i64), f(m), f(ep)], "SOUNDNESS: a row that differs from the committed model is accepted: {ctx}");
                                if which == Which::X {
                                    assert_eq!(field_int(nums[2]), Some(real as i64), "the float is consumed once per real row: {ctx}");
                                }
                                assert_eq!(field_int(nums[0]), Some(-(2 * real as i64)), "the value is yielded once per use: {ctx}");
                                let hit = field_int(nums[1]).expect("a hit count");
                                if real == 0 {
                                    assert_eq!(hit, 0, "SOUNDNESS: a padding row counts as the largest float: {ctx}");
                                    continue;
                                }
                                assert!(raw >= 1, "SOUNDNESS: a float with a shift below 1 is accepted: {ctx}");
                                assert!(fits, "SOUNDNESS: a float above the largest value after scaling is accepted: {ctx}");
                                assert_eq!(q, honest_q, "SOUNDNESS: a value that is not the quantization of the float is accepted: {ctx}");
                                assert!(hit == 0 || hit == 1, "SOUNDNESS: one row counts {hit} times: {ctx}");
                                if hit == 1 {
                                    // the scaler would not fit one step larger: 2 * |v| * 2^k > 127
                                    assert!(raw <= 20 && 2 * (m as i128) > qmax as i128 * (1i128 << raw), "SOUNDNESS: a small float counts as the largest: {ctx}");
                                } else {
                                    honest_accepted = true;
                                }
                            }
                        }
                    }
                    if real == 1 && supported {
                        assert!(honest_accepted, "COMPLETENESS: the honest row raw {raw} m {m} sign {sign} q {honest_q} is not accepted");
                    }
                }
            }
        }
    }
}

/// The input of a network with 10-bit activations: every shift from 3 up, with the deviations of the derived columns.
#[test]
fn wide_tensor_rows_exhaustive() {
    let oracle = Oracle::new();
    let mut count = Count::default();
    let raws: &[i64] = if full() { &[0, 1, 2, 3, 7, 13, 14, 15, 17, 20, 21, 22, 23, 24, 25, 26, 40, 146] } else { &[1, 3, 14, 20, 21, 22, 23, 24, 25, 40] };
    check_tensor_bits(&oracle, Which::X, raws, false, false, BITS_WIDE, &mut count);
    check_tensor_bits(&oracle, Which::X, if full() { raws } else { &[14, 22, 24, 25] }, false, true, BITS_WIDE, &mut count);
    println!("wide tensor rows: {} candidate rows, {} accepted", count.candidates, count.accepted);
    assert!(count.accepted > 100);
    assert_limb_groups_were_tried(&["wide input qa", "wide input g", "wide input half", "wide input nowrap", "wide input (sh2, n2)", "tensor v1", "tensor v2", "tensor rn", "tensor hv", "tensor m"]);
}

#[test]
fn tensor_rows_exhaustive() {
    let oracle = Oracle::new();
    let mut count = Count::default();
    let raws: &[i64] = if full() { &[-2, 0, 1, 2, 3, 7, 8, 14, 17, 18, 19, 20, 21, 23, 24, 25, 26, 40, 146] } else { &[0, 1, 17, 20, 21, 24, 25, 146] };
    check_tensor(&oracle, Which::W, raws, full(), false, &mut count);
    check_tensor(&oracle, Which::X, if full() { raws } else { &[1, 20, 25] }, false, false, &mut count);
    println!("tensor rows: {} candidate rows, {} accepted", count.candidates, count.accepted);
    assert!(count.accepted > 100);

    let kexp = 3;
    let tid = 1;
    let layer_spec = LayerSpec { m: 2, k: 2, n: 4, act: Activation::None, ko: -5, kw: kexp, kx: 0, bits: 7, bias: false, skip_from: Option::None, input_from: Option::None, zin: 7, geo: Default::default(), wq: false };
    let (i, j) = (1u32, 3u32);
    // the all-zero mode: only a zero float with q = 0
    let kind = Kind::Tensor { layer: 0, which: Which::W, spec: LayerSpec { kw: 127, ..layer_spec }, kexp: 127, tid, skips: 0, part: None };
    let c = QCols::new(127);
    let pre = [BaseField::from(i), BaseField::from(j), BaseField::from(2u32), BaseField::from(1u32)];
    for m in [0i64, 1, 5, 1 << 23, (1 << 24) - 1, P - 1] {
        for sign in [0u32, 1] {
            for q in -130..=130i64 {
                let cols = tensor_row(127, &c, sign, m, 1, q, 0, 0, 0, 0, Dev::None).unwrap();
                let interface = [oracle.tensor(tag_w(0), i, j, f(q))];
                if oracle.accept(&kind, &pre, &[BaseField::from(sign), f(m), f(1)], &cols, &interface).is_some() {
                    assert!(m == 0 && q == 0, "SOUNDNESS: the all-zero mode accepts m {m} q {q}");
                }
            }
        }
    }
}

/// The same checks with one derived column deviating from its forced value (see `Dev`), on a smaller domain: this is what notices a missing constraint
/// that DEFINES a column (the exhaustive tests above derive such columns, so they could not see it).
#[test]
fn rows_with_one_deviating_column() {
    let oracle = Oracle::new();
    let mut count = Count::default();
    let all_outs: Vec<i64> = (-130..=130).collect();
    for relu in [false, true] {
        for ko in if full() { vec![0, 1, 6] } else { vec![1] } {
            let accs: Vec<i64> = (-8..=8).chain([15, 16, 17, 31, 32, 33, 63, 64, 65, 126, 127, 128, 129, 200]).flat_map(|a| [a, -a]).collect();
            check_requant(&oracle, spec(relu, ko), &accs, &all_outs, true, &mut count);
        }
        for s in if full() { vec![1u32, 2, 7] } else { vec![2] } {
            let (unit, half) = (1i64 << s, 1i64 << (s - 1));
            let mut accs: Vec<i64> = Vec::new();
            for q in [0i64, 1, 2, 63, 64, 126, 127, 128] {
                for d in [-half - 1, -half, -half + 1, -1, 0, 1, half - 1, half, half + 1] {
                    accs.extend([q * unit + d, -(q * unit + d)]);
                }
            }
            check_requant(&oracle, spec(relu, -(s as i32)), &accs, &all_outs, true, &mut count);
        }
    }
    let requant = (count.candidates, count.accepted);
    check_tensor(&oracle, Which::W, if full() { &[1, 2, 17, 24, 25, 26] } else { &[1, 24, 25] }, false, true, &mut count);
    println!("deviating rows: requantization {requant:?}, with tensor rows {} candidates, {} accepted", count.candidates, count.accepted);
}

/// A committed model is not known to the verifier, so the constraints themselves must refuse committed "floats" that are not well formed: a sign that is
/// not a bit, a significand that the limbs cannot hold. (The model column and the row agree here: the malformed value is what was committed.)
#[test]
fn malformed_committed_floats_have_no_accepted_row() {
    let oracle = Oracle::new();
    let kexp = 3;
    let layer_spec = LayerSpec { m: 2, k: 2, n: 4, act: Activation::None, ko: -5, kw: kexp, kx: 0, bits: 7, bias: false, skip_from: Option::None, input_from: Option::None, zin: 7, geo: Default::default(), wq: false };
    let kind = Kind::Tensor { layer: 0, which: Which::W, spec: layer_spec, kexp, tid: 1, skips: 0, part: None };
    let c = QCols::new(kexp);
    let n = c.nz.as_ref().unwrap();
    let (i, j) = (1u32, 3u32);
    let pre = [BaseField::from(i), BaseField::from(j), BaseField::from(2u32), BaseField::from(1u32)];
    let mut accepted_honest = 0;
    for raw in [1i64, 17, 24, 25, 40] {
        let ep = 150 - kexp as i64 - raw;
        for q in -130..=130i64 {
            for flags in 0..16u32 {
                let (cl, e, z, h) = (flags & 1, (flags >> 1) & 1, (flags >> 2) & 1, (flags >> 3) & 1);
                // (sign, m): honest ones as a control, then malformed ones
                for (sign, m) in [(0i64, 5i64), (2, 5), (P - 1, 5), (3, 0), (0, 1 << 29), (0, (1 << 30) + 7), (0, P - 1), (1, (254 * 2113665) + 1)] {
                    let Some(mut cols) = tensor_row(kexp, &c, 0, m, ep, q, cl, e, z, h, Dev::None) else { continue };
                    cols[c.s] = f(sign);
                    // with another sign the magnitude column that satisfies q = qa (1 - 2s) is another one
                    let factor = f(1) - f(2) * f(sign);
                    if factor != f(0) {
                        cols[n.qa] = f(q) * factor.inverse();
                    }
                    let interface = [oracle.tensor(tag_w(0), i, j, f(q)), oracle.tensor(tag_fhit(1), 0, 0, f(0))];
                    if oracle.accept(&kind, &pre, &[f(sign), f(m), f(ep)], &cols, &interface).is_some() {
                        assert!((sign, m) == (0, 5), "SOUNDNESS: a malformed committed float (sign {sign}, m {m}) has an accepted row: raw {raw} q {q}");
                        accepted_honest += 1;
                    }
                }
            }
        }
    }
    assert!(accepted_honest > 0);
}

// ------------------------------------------------------------------------------------------------------------------------------------------
// The rounding of the activations a skip connection adds (a source finer than the accumulator)

/// A matmul row whose skip connection has a negative shift: an activation `a` and what the row adds for it, `ar = RNE(a / 2^s)`
/// (`SrCols`). One input with `x = w = 0`, so the accumulator of the row is what it adds. For both widths, every shift `1 ..= 11`,
/// EVERY activation of the range and a few beyond it, candidates for `ar` around the true value, at the ends of the range and where
/// `ar * 2^s` would pass the modulus, every tie flag (also values that are not bits), deviations of `hf`, an accumulator that is not
/// `ar`, and the limb groups written both ways (`put`: zeros, or the whole value in one limb, for a value that has no limbs): an accepted
/// real row has `acc = ar = RNE(a / 2^s)` and reads `a` once; a padding row reads and yields nothing; every honest row is accepted.
#[test]
fn skip_round_rows_exhaustive() {
    use tt_zkml::air::kind::SrCols;
    use tt_zkml::air::spec::skip_round;
    let oracle = Oracle::new();
    let mut count = Count::default();
    let (i, j) = (1u32, 3u32);
    for bits in [BITS_NARROW, BITS_WIDE] {
        let q: i64 = if bits == BITS_WIDE { 1023 } else { 127 };
        for s in 1..=11u32 {
            let spec = LayerSpec { m: 2, k: 1, n: 4, act: Activation::None, ko: -5, kw: 0, kx: 0, bits, bias: false, skip_from: Some(-1), input_from: Option::None, zin: bits as i32, geo: Default::default(), wq: false };
            let kind = Kind::Matmul { layer: 1, spec, skip: Some((-1, -(s as i32))) };
            let c = SrCols::of(&spec);
            let h = 1i64 << (s - 1);
            for a in -q - 3..=q + 3 {
                let truth = skip_round(a as i32, s) as i64;
                let mut ars: Vec<i64> = vec![truth - 2, truth - 1, truth, truth + 1, truth + 2, 0, q, -q, q + 1, -q - 1, a >> s, -((-a) >> s)];
                // where ar * 2^s would differ from the true product by the modulus
                for k in [-2i64, -1, 1, 2] {
                    let wrapped = k * P + a;
                    if wrapped % (1i64 << s) == 0 {
                        ars.push(wrapped >> s);
                    }
                    ars.push(truth + k * (1i64 << (31 - s)));
                }
                ars.retain(|v| v.abs() <= (P - 1) / 2);
                ars.sort();
                ars.dedup();
                let mut honest_accepted = false;
                for &ar in &ars {
                    for e in [0i64, 1, 2, P - 1] {
                        let rem = f(a) - f(ar) * f(1 << s);
                        let half_of = f(ar) * BaseField::from(2u32).inverse();
                        // (acc: what the row adds, and for the true rounding also another accumulator, which the matmul constraint refuses)
                        for (hf, raw, acc) in [(half_of, false, ar), (f(0), false, ar), (f(ar), false, ar), (f(truth / 2), false, ar), (half_of, true, ar), (half_of, false, a)] {
                            for real in [1u32, 0] {
                                let row = || {
                                    // x, w, acc, then ar and the columns of the rounding
                                    let mut cols = vec![BaseField::from(0u32); 3 + 1 + SrCols::EXTRA];
                                    cols[2] = f(acc);
                                    (cols[c.ar], cols[c.a], cols[c.e], cols[c.hf]) = (f(ar), f(a), f(e), hf);
                                    put(&mut cols, &c.lo, f(ar) + f(q));
                                    put(&mut cols, &c.hi, f(q) - f(ar));
                                    put(&mut cols, &c.hp, hf + f(q));
                                    put(&mut cols, &c.v1, f(h - 1) + rem);
                                    put(&mut cols, &c.v2, f(h - 1) - rem);
                                    cols
                                };
                                let cols = if raw { with_raw_limbs(row) } else { row() };
                                let pre = [BaseField::from(i), BaseField::from(j), BaseField::from(real)];
                                let interface = [
                                    oracle.tensor(tag_x(1), i, 0, f(0)),
                                    oracle.tensor(tag_w(1), 0, j, f(0)),
                                    oracle.tensor(tag_acc(1), i, j, f(acc)),
                                    oracle.tensor(tag_x(0), i, j, f(a)),
                                ];
                                count.candidates += 1;
                                let Some(nums) = oracle.accept(&kind, &pre, &[], &cols, &interface) else { continue };
                                count.accepted += 1;
                                refuse_limbs_outside_the_table(&oracle, &kind, &pre, &[], &cols, &interface, &[
                                    ("skip round lo", &c.lo[..]), ("skip round hi", &c.hi[..]), ("skip round hp", &c.hp[..]), ("skip round v1", &c.v1[..]), ("skip round v2", &c.v2[..]),
                                ]);
                                let ctx = format!("{bits} bits, shift {s}, a {a}, ar {ar}, acc {acc}, e {e}, real {real}, raw limbs {raw}");
                                for (n, num) in nums.iter().enumerate() {
                                    let want = if n == 2 { -(real as i64) } else { real as i64 };
                                    assert_eq!(field_int(*num), Some(want), "a real row uses every tuple once (the activation is read, not its rounding): {ctx}");
                                }
                                assert!((0..=1).contains(&e), "SOUNDNESS: a row with a tie flag that is not a bit is accepted: {ctx}");
                                assert_eq!((ar, acc), (truth, truth), "SOUNDNESS: a row that does not add RNE(a / 2^s) is accepted: {ctx}");
                                honest_accepted |= real == 1;
                            }
                        }
                    }
                }
                assert!(honest_accepted, "COMPLETENESS: the honest row of a = {a} is not accepted ({bits} bits, shift {s})");
            }
        }
    }
    println!("skip round rows: {} candidate rows, {} accepted", count.candidates, count.accepted);
    assert!(count.accepted > 1000);
    assert_limb_groups_were_tried(&["skip round lo", "skip round hi", "skip round hp", "skip round v1", "skip round v2"]);
}

// ------------------------------------------------------------------------------------------------------------------------------------------
// Bias rows and matmul rows with a bias and a skip connection

/// One row of a bias component: the committed float `(s, m, e')` of a bias and its quantization `q` at the exponent of the accumulator.
/// For shifts from below 1 (not supported: no row may be accepted) to far above 25 (the float rounds to 0), significands around every
/// rounding boundary of small and large quotients (and malformed ones, up to 2^29), both signs, every flag pattern, candidates for `q`
/// around the true value and the values a wrap-around of `qa * 2^sh` would allow, and deviations of every derived column: an accepted
/// real row has `q = RNE(float * 2^k)`, of the committed float, and yields it once per row of the batch.
#[test]
fn bias_rows_exhaustive() {
    use tt_zkml::air::kind::{BCols, tag_b};
    let oracle = Oracle::new();
    let mut count = Count::default();
    let mut refused_at_the_limit = 0;
    let b = BCols::new();
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum BDev {
        None,
        Qa(i64),
        R(i64),
        Shift(i64),
        P2(i64),
        Diff(i64),
        Sh2(i64),
        N2(i64),
        /// a value in ONE limb of its group (scaled so that the limbs sum to it): only the range check of that limb can refuse it
        RawM(usize),
        RawQa(usize),
        RawNowrap(usize),
        RawHalf(usize),
        RawV1(usize),
        RawV2(usize),
        /// the limbs of the group left zero
        ZeroNowrap,
        ModelS(i64),
        ModelM(i64),
        ModelE(i64),
    }
    let scaled = |v: BaseField, k: usize| v * f(128i64.pow(k as u32)).inverse();
    let group = |cols: &mut Vec<BaseField>, idx: &[usize], v: BaseField, raw: Option<usize>| match raw {
        Some(k) => cols[idx[k]] = scaled(v, k),
        Option::None => put(cols, idx, v),
    };
    let kexp = 9i32;
    // (a depthwise convolution: the layers whose bias the matmul rows read through the tensor relation. In the other layers
    // the same row hands its value to the randomized product check instead; the arithmetic of the row is the same.)
    let geo = tt_zkml::air::spec::Geo::Conv { h: 2, w: 2, c: 4, kh: 1, kw: 2, stride: 1, depthwise: true, pad: 0 };
    let spec = LayerSpec { m: 3, k: 2, n: 4, act: Activation::None, ko: -5, kw: 0, kx: 0, bits: 7, bias: true, skip_from: Option::None, input_from: Option::None, zin: 7, geo, wq: false };
    let kind = Kind::Bias { layer: 1, spec, kexp };
    let j = 2u32;
    let raws: Vec<i64> = if full() { vec![-3, 0, 1, 2, 3, 7, 12, 20, 23, 24, 25, 26, 40, 200, 279, 280] } else { vec![0, 1, 2, 7, 23, 24, 25, 26, 279, 280] };
    for &raw in &raws {
        let ep = 150 - kexp as i64 - raw;
        if !(0..=300).contains(&ep) {
            continue;
        }
        let sh = raw.clamp(1, 25);
        let (unit, half) = (1i64 << sh.min(28), 1i64 << (sh.min(28) - 1));
        let mut ms: Vec<i64> = vec![0, 1, 5, (1 << 23) + 1, (1 << 24) - 1, 1 << 24, (1 << 24) + 1, (1 << 26) - 1, 1 << 26, (1 << 29) - 2, 1 << 29];
        for quotient in [0i64, 1, 2, 3, 127, 128, (1 << 22) - 1, 1 << 22, (1 << 23) - 1] {
            for d in [-half - 1, -half, -half + 1, -1, 0, 1, half - 1, half, half + 1] {
                ms.push(quotient * unit + d);
            }
        }
        ms.retain(|m| (0..=1 << 29).contains(m));
        ms.sort();
        ms.dedup();
        for &m in &ms {
            // the true quantization (exact)
            let truth = if raw >= 1 {
                let (num, den) = (m as i128, 1i128 << raw.min(100));
                let (fl, rem) = (num / den, num % den);
                Some((fl + (2 * rem > den || (2 * rem == den && fl % 2 == 1)) as i128) as i64)
            } else {
                Option::None
            };
            // (signs that are not bits: a malformed committed float, for which no row may be accepted)
            for sign in [0i64, 1, 2, P - 1] {
                let bit = sign <= 1;
                let honest_q = truth.filter(|_| bit).map(|t| if sign == 1 { -t } else { t });
                let mut qs: Vec<i64> = vec![-2, -1, 0, 1, 2, 127, 1 << 23, (1 << 24) - 1];
                if !bit {
                    // q = qa * (1 - 2 s) for the true magnitude and its neighbours
                    let factor = 1 - 2 * if sign == 2 { 2 } else { -1 };
                    qs.extend(truth.iter().flat_map(|t| [t * factor, (t + 1) * factor, -t * factor]));
                }
                if let Some(t) = truth {
                    let wrap = 1i64 << (31 - sh);
                    for k in 0..=3 {
                        for d in [-1, 0, 1] {
                            qs.extend([t + k * wrap + d, -(t + k * wrap + d)]);
                        }
                    }
                    // a NEGATIVE magnitude: qa = (m - r - p) / 2^sh, about `t - 2^(31 - sh)`, satisfies m = qa * 2^sh + r in the field with a
                    // small r, and the bound `n2 - 1 - qa >= 0` holds for it (it bounds qa from above only). What refuses it is that qa is
                    // the sum of its range-checked limbs, B1 (audit round 9, section 17.5: that constraint is not redundant).
                    for k in 1..=2 {
                        for d in [-1, 0, 1, 2] {
                            qs.extend([t - k * wrap + d, -(t - k * wrap + d)]);
                        }
                    }
                }
                qs.retain(|q| q.abs() < 1 << 30);
                qs.sort();
                qs.dedup();
                let mut honest_accepted = false;
                for &q in &qs {
                    // (the flags c and e, also with values that are not bits)
                    for (cl, e) in [(0i64, 0i64), (1, 0), (0, 1), (1, 1), (2, 0), (P - 1, 0), (0, 2), (0, P - 1), (2, 2)] {
                        let near = Some(q) == honest_q || truth.is_some_and(|t| (q.abs() - t).abs() <= 1) || !bit;
                        let devs: Vec<BDev> = if near {
                            vec![
                                BDev::None, BDev::Qa(q.abs()), BDev::Qa(0), BDev::Qa(truth.unwrap_or(0)), BDev::R(0), BDev::R(half), BDev::R(-1),
                                BDev::Shift(1), BDev::Shift(sh + 1), BDev::Shift(24), BDev::Shift(25), BDev::P2(1), BDev::P2(1 << 24), BDev::Diff(0), BDev::Diff(254),
                                BDev::Sh2(1), BDev::Sh2(27 - sh), BDev::Sh2(25), BDev::N2(1 << 25), BDev::N2(0),
                                BDev::RawM(0), BDev::RawM(3), BDev::RawQa(0), BDev::RawQa(3), BDev::RawNowrap(0), BDev::RawNowrap(3), BDev::ZeroNowrap,
                                BDev::RawHalf(0), BDev::RawHalf(3), BDev::RawV1(0), BDev::RawV1(3), BDev::RawV2(0), BDev::RawV2(3),
                                BDev::ModelS(1 - sign), BDev::ModelM(m + 1), BDev::ModelM(0), BDev::ModelE(ep + 1), BDev::ModelE(1),
                            ]
                        } else {
                            // (N2: a bound on qa that is not a row of the power-of-two table, with the honest exponent next to it)
                            // (Qa(q), Qa(-q): the magnitude with the sign of q, so that q = qa (1 - 2 s) holds for a NEGATIVE qa)
                            vec![
                                BDev::None, BDev::Qa(q), BDev::Qa(-q), BDev::RawQa(3), BDev::RawNowrap(0), BDev::RawNowrap(3), BDev::ZeroNowrap, BDev::Sh2(25), BDev::N2(1 << 27), BDev::N2(1 << 30),
                                BDev::RawV1(3), BDev::RawV2(3), BDev::RawHalf(3),
                            ]
                        };
                        for dev in devs {
                            let shift = if let BDev::Shift(v) = dev { v } else if cl == 1 { 25 } else { raw };
                            if !(1..=25).contains(&shift) {
                                continue; // (no row of the power-of-two table: the lookup of (sh, p2) cannot hold)
                            }
                            let p2 = if let BDev::P2(v) = dev { f(v) } else { f(1 << shift) };
                            let qa = if let BDev::Qa(v) = dev {
                                f(v)
                            } else if bit {
                                f(q.abs())
                            } else {
                                f(q) * (f(1) - f(2) * f(sign)).inverse()
                            };
                            let r = if let BDev::R(v) = dev { f(v) } else { f(m) - qa * p2 };
                            let sh2 = if let BDev::Sh2(v) = dev { v } else { 26 - shift };
                            if !(1..=25).contains(&sh2) {
                                continue;
                            }
                            let n2 = if let BDev::N2(v) = dev { f(v) } else { f(1 << sh2) };
                            let h = p2 * f(1 << 30);
                            let mut cols = vec![BaseField::from(0u32); b.total];
                            cols[b.q] = f(q);
                            cols[b.s] = f(sign);
                            cols[b.m] = f(m);
                            cols[b.ep] = f(ep);
                            cols[b.qa] = qa;
                            cols[b.p2] = p2;
                            cols[b.sh] = f(shift);
                            cols[b.c] = f(cl);
                            cols[b.diff] = if let BDev::Diff(v) = dev { f(v) } else { f(if cl == 1 { raw - 25 } else { 24 - raw }) };
                            cols[b.r] = r;
                            cols[b.e] = f(e);
                            cols[b.sh2] = f(sh2);
                            cols[b.n2] = n2;
                            let raw_of = |d: BDev, want: fn(usize) -> BDev| (0..4).find(|&k| d == want(k));
                            group(&mut cols, &b.ml, f(m), raw_of(dev, BDev::RawM));
                            group(&mut cols, &b.qal, qa, raw_of(dev, BDev::RawQa));
                            if dev != BDev::ZeroNowrap {
                                group(&mut cols, &b.nowrap, n2 - f(1) - qa, raw_of(dev, BDev::RawNowrap));
                            }
                            put(&mut cols, &b.top, f(BIAS_QMAX as i64) - qa);
                            if e == 1 {
                                group(&mut cols, &b.half, qa * f(1 << 30), raw_of(dev, BDev::RawHalf));
                            } else {
                                group(&mut cols, &b.v1, h - f(1) + r, raw_of(dev, BDev::RawV1));
                                group(&mut cols, &b.v2, h - f(1) - r, raw_of(dev, BDev::RawV2));
                            }
                            let (mut ms_, mut mm, mut me) = (sign, m, ep);
                            match dev {
                                BDev::ModelS(v) => ms_ = v,
                                BDev::ModelM(v) => mm = v,
                                BDev::ModelE(v) => me = v,
                                _ => {}
                            }
                            for real in [1u32, 0] {
                                let pre = [BaseField::from(j), BaseField::from(real), BaseField::from(3 * real)];
                                count.candidates += 1;
                                let interface = [oracle.tensor(tag_b(1), 0, j, f(q))];
                                let Some(nums) = oracle.accept(&kind, &pre, &[f(ms_), f(mm), f(me)], &cols, &interface) else { continue };
                                count.accepted += 1;
                                refuse_limbs_outside_the_table(&oracle, &kind, &pre, &[f(ms_), f(mm), f(me)], &cols, &interface, &[
                                    ("bias m", &b.ml[..]), ("bias qa", &b.qal[..]), ("bias half", &b.half[..]), ("bias v1", &b.v1[..]), ("bias v2", &b.v2[..]), ("bias nowrap", &b.nowrap[..]), ("bias top", &b.top[..]),
                                ]);
                                assert!(q.abs() <= BIAS_QMAX as i64, "SOUNDNESS: a bias of 2^23 or more is accepted: raw {raw} m {m} sign {sign} q {q}");
                                let ctx = format!("raw {raw} m {m} sign {sign} q {q} flags c={cl} e={e} real {real} deviation {dev:?}");
                                assert!(bit, "SOUNDNESS: a row of a float whose sign is not a bit is accepted: {ctx}");
                                assert!((0..=1).contains(&cl) && (0..=1).contains(&e), "SOUNDNESS: a row with a flag that is not a bit is accepted: {ctx}");
                                assert!((ms_, mm, me) == (sign, m, ep), "SOUNDNESS: a row that differs from the committed float is accepted: {ctx}");
                                assert_eq!(field_int(nums[0]), Some(-(3 * real as i64)), "the bias is yielded once per row of the batch: {ctx}");
                                assert!(raw >= 1, "SOUNDNESS: a bias that would be shifted left is accepted: {ctx}");
                                assert_eq!(Some(q), honest_q.map(|h| if h == 0 { 0 } else { h }), "SOUNDNESS: a value that is not the quantization of the bias is accepted: {ctx}");
                                honest_accepted |= real == 1;
                            }
                        }
                    }
                }
                // an honest float (a significand below 2^24) with a supported shift has its row
                // (but not the one whose rounding is exactly 2^23, the tie of the largest significand at the shift 1: outside the range of a bias)
                let too_large = raw == 1 && m == (1 << 24) - 1;
                if bit && too_large {
                    assert!(!honest_accepted, "SOUNDNESS: the bias that rounds to 2^23 has a row");
                    refused_at_the_limit += 1;
                }
                if bit && raw >= 1 && raw - 25 <= 254 && m < 1 << 24 && !too_large {
                    assert!(honest_accepted, "COMPLETENESS: the honest bias row is not accepted: raw {raw} m {m} sign {sign}");
                }
            }
        }
    }
    println!("bias rows: {} candidate rows, {} accepted", count.candidates, count.accepted);
    assert!(count.accepted > 200);
    assert!(refused_at_the_limit > 0, "the bias that rounds to 2^23 was not among the candidates");
    assert_limb_groups_were_tried(&["bias m", "bias qa", "bias half", "bias v1", "bias v2", "bias nowrap", "bias top"]);
}

/// A matmul row of a layer with a bias and a skip connection: `acc = x @ w + b + a * 2^d`. Every combination of small values, biases up to
/// their limbs, activations up to +-1023 and shifts up to the largest, with candidate accumulators around the true one, without either
/// term, and with the activation shifted by another amount: an accepted row has the true accumulator, and a real row reads its two values
/// of x and of w, its bias and the added activation once, and yields its accumulator once.
#[test]
fn matmul_rows_with_bias_and_skip() {
    use tt_zkml::air::kind::tag_b;
    let oracle = Oracle::new();
    let mut count = Count::default();
    let k = 2usize;
    let (i, j) = (1u32, 3u32);
    // (a negative shift, where the row adds a rounded activation: `skip_round_rows_exhaustive`)
    for (has_bias, skip) in
        [(true, Some((-1i32, 0i32))), (true, Some((-1, 7))), (true, Some((-1, 20))), (true, Option::None), (false, Some((-1, 5))), (false, Option::None)]
    {
        let spec = LayerSpec { m: 2, k, n: 4, act: Activation::None, ko: -5, kw: 0, kx: 0, bits: 10, bias: has_bias, skip_from: skip.map(|s| s.0), input_from: Option::None, zin: 10, geo: Default::default(), wq: false };
        let kind = Kind::Matmul { layer: 1, spec, skip };
        let d = skip.map_or(0, |s| s.1.max(0));
        let xs = [[0i64, 0], [1, -1], [1023, 1023], [-1023, 77]];
        let ws = [[0i64, 0], [127, 127], [-127, 3]];
        let bs: Vec<i64> = if has_bias { vec![0, 1, -1, 12345, (1 << 23) - 1, -(1 << 23) + 1, (1 << 28) + 5] } else { vec![0] };
        let adds: Vec<i64> = if skip.is_some() { vec![0, 1, -1, 127, -1023, 1023] } else { vec![0] };
        for x in xs {
            for w in ws {
                for &bq in &bs {
                    for &a in &adds {
                        let dot = x[0] * w[0] + x[1] * w[1];
                        let truth = dot + bq + (a << d);
                        let mut accs = vec![truth, truth + 1, truth - 1, dot, dot + bq, dot + (a << d), dot + bq + a, dot + bq + (a << (d + 1)), dot + bq - (a << d), 0];
                        // (the activation shifted by every other amount)
                        accs.extend((0..=21).map(|k| dot + bq + (a << k)));
                        accs.sort();
                        accs.dedup();
                        for acc in accs {
                            for real in [1u32, 0] {
                                let pre = [BaseField::from(i), BaseField::from(j), BaseField::from(real)];
                                let mut cols = vec![f(x[0]), f(x[1]), f(w[0]), f(w[1]), f(acc)];
                                let mut interface = vec![
                                    oracle.tensor(tag_x(1), i, 0, f(x[0])),
                                    oracle.tensor(tag_w(1), 0, j, f(w[0])),
                                    oracle.tensor(tag_x(1), i, 1, f(x[1])),
                                    oracle.tensor(tag_w(1), 1, j, f(w[1])),
                                    oracle.tensor(tag_acc(1), i, j, f(acc)),
                                ];
                                if has_bias {
                                    cols.push(f(bq));
                                    interface.push(oracle.tensor(tag_b(1), 0, j, f(bq)));
                                }
                                if skip.is_some() {
                                    cols.push(f(a));
                                    interface.push(oracle.tensor(tag_x(0), i, j, f(a)));
                                }
                                count.candidates += 1;
                                let Some(nums) = oracle.accept(&kind, &pre, &[], &cols, &interface) else { continue };
                                count.accepted += 1;
                                let ctx = format!("bias {has_bias} skip {skip:?} x {x:?} w {w:?} b {bq} a {a} acc {acc} real {real}");
                                assert_eq!(acc, truth, "SOUNDNESS: an accumulator that is not x @ w + b + a * 2^d is accepted: {ctx}");
                                for (n, num) in nums.iter().enumerate() {
                                    let want = if n == 4 { -(real as i64) } else { real as i64 };
                                    assert_eq!(field_int(*num), Some(want), "a real row uses every tuple once: {ctx}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    println!("matmul rows with a bias and a skip connection: {} candidate rows, {} accepted", count.candidates, count.accepted);
    assert!(count.accepted > 200);
}

// ------------------------------------------------------------------------------------------------------------------------------------------
// Requantization rows with a table activation

/// A requantization row with a table activation has one more column, `act`, and one more lookup: `(table, exponent index, out, act)` must be a row of
/// the activation table component (which holds the tables of every exponent). For every accumulator, every requantized value `out` around the honest
/// one and at the edges of the int8 range, and EVERY value of `act` in `-130 ..= 130`, an accepted row must have `act = T[out]` for the table of the
/// layer's exponent (not of another exponent, not of another activation), `out` must still be the requantization, and the value the row yields to the
/// next layer must be `act`, not `out`. Padding rows are looked up too: they are accepted only with a table row.
#[test]
fn requantization_rows_with_a_table_activation() {
    table_activation_rows(BITS_NARROW);
}

/// The same with 10-bit activations: the tables of 2047 entries, `out` in `[-1023, 1023]`. The values of `act` tried are the entries of the
/// row's `out` in the tables of EVERY exponent, their neighbours, and the edges of the range.
#[test]
fn wide_requantization_rows_with_a_table_activation() {
    table_activation_rows(BITS_WIDE);
}

fn table_activation_rows(bits: u32) {
    let wide = bits == BITS_WIDE;
    let q: i64 = if wide { 1023 } else { 127 };
    let oracle = Oracle::new();
    let mut count = Count::default();
    let acts = [Activation::Sigmoid, Activation::Tanh, Activation::Swish, Activation::Gelu, Activation::LeakyRelu(0.3)];
    for act in acts {
        let n_tables = act.n_tables_bits(bits);
        let eidxs: Vec<usize> = if n_tables == 1 { vec![0] } else if full() { (0..n_tables).collect() } else if wide { vec![0, 9, n_tables - 1] } else { vec![0, 5, 6, n_tables - 1] };
        let all_tables: Vec<Vec<i32>> = (0..n_tables).map(|e| act.table_bits(e, bits).unwrap()).collect();
        for &eidx in &eidxs {
            for ko in if full() { vec![-4i32, -1, 0, 2, 127] } else { vec![-4i32, 0, 127] } {
                let spec = LayerSpec { m: 2, k: 2, n: 4, act, ko, kw: 0, kx: 0, bits, bias: false, skip_from: Option::None, input_from: Option::None, zin: bits as i32, geo: Default::default(), wq: false };
                let aid = act_table_id(&act, 0);
                let kind = Kind::Requant { layer: 0, spec, consumers: 3, act: Some(ActUse { aid, eidx: eidx as u32 }), next: [Option::None, Option::None] };
                let c = RqCols::new(&spec);
                let act_col = c.act.expect("a table activation has its column");
                let table = &all_tables[eidx];
                // every row of the table component of this activation: all exponents
                *oracle.act.borrow_mut() = (0..n_tables)
                    .flat_map(|e| {
                        let t = &all_tables[e];
                        (-q..=q).map(move |r| (e, r, t[(r + q) as usize] as i64)).collect::<Vec<_>>()
                    })
                    .map(|(e, r, v)| oracle.lookups.act.combine(&[BaseField::from(aid), BaseField::from(e as u32), f(r), f(v)]))
                    .collect();
                let (i, j) = (1u32, 2u32);
                let bound: i64 = match spec.mode() {
                    Mode::Zero => 0,
                    Mode::Left(k) => q >> k,
                    Mode::Right(s) => q << s,
                };
                let t = spec.hit_threshold() as i64;
                let mut accs: Vec<i64> = vec![0, 1, -1, 2, -3, bound / 3, -bound / 2, bound - 1, bound, -bound, bound + 1, -bound - 1, t, -t, t - 1];
                if full() {
                    accs.extend((-40..=40).map(|v| v * bound.max(40) / 40));
                }
                accs.sort();
                accs.dedup();
                let flags: Vec<(u32, u32, u32)> = if spec.mode() == Mode::Zero {
                    vec![(0, 0, 0)]
                } else {
                    let es: &[u32] = if matches!(spec.mode(), Mode::Right(_)) { &[0, 1] } else { &[0] };
                    es.iter().flat_map(|&e| [(0, 0), (1, 0), (0, 1)].map(|(hp, hn)| (e, hp, hn))).collect()
                };
                for real in [1u32, 0] {
                    let pre = [BaseField::from(i), BaseField::from(j), BaseField::from(real), BaseField::from(3 * real)];
                    for &acc in &accs {
                        let honest = (acc.abs() <= bound).then(|| activate(acc as i32, &spec) as i64);
                        let mut outs: Vec<i64> = vec![-q - 1, -q, -q + 1, -1, 0, 1, q - 1, q, q + 1];
                        if let Some(h) = honest {
                            outs.extend(h - 2..=h + 2);
                        }
                        outs.sort();
                        outs.dedup();
                        let mut honest_accepted = false;
                        for &out in &outs {
                            let values: Vec<i64> = if wide {
                                let mut v: Vec<i64> = vec![-q - 1, -q, -1, 0, 1, q, q + 1, out];
                                if let Some(i) = usize::try_from(out + q).ok().filter(|&i| i < table.len()) {
                                    for t in &all_tables {
                                        v.extend(t[i] as i64 - 1..=t[i] as i64 + 1);
                                    }
                                }
                                v.sort();
                                v.dedup();
                                v
                            } else {
                                (-130i64..=130).collect()
                            };
                            for value in values {
                                for &(e, hp, hn) in &flags {
                                    let Some(mut cols) = requant_row(&spec, &c, acc, out, 0, e, hp, hn, Dev::None, (0, 0, 0)) else { continue };
                                    cols[act_col] = f(value);
                                    count.candidates += 1;
                                    // the row yields `value` (the activation column) to the next layer
                                    let mut interface = vec![oracle.tensor(tag_acc(0), i, j, f(acc)), oracle.tensor(tag_x(1), i, j, f(value))];
                                    if c.hit.is_some() {
                                        interface.push(oracle.tensor(tag_hit(0), 0, 0, f(0)));
                                    }
                                    let Some(nums) = oracle.accept(&kind, &pre, &[], &cols, &interface) else { continue };
                                    count.accepted += 1;
                                    let ctx = format!("{act:?} table {eidx} ko {ko} real {real} acc {acc} out {out} act {value} flags e={e} hp={hp} hn={hn}");
                                    assert!((-q..=q).contains(&out), "SOUNDNESS: a requantized value outside the range of the activations is accepted: {ctx}");
                                    assert_eq!(value, table[(out + q) as usize] as i64, "SOUNDNESS: an output that is not the table entry of the layer's exponent is accepted: {ctx}");
                                    assert_eq!(field_int(nums[1]), Some(-(3 * real as i64)), "the output is yielded once per consumer: {ctx}");
                                    if real == 1 {
                                        assert_eq!(Some(out), honest, "SOUNDNESS: a requantized value that is not the requantization is accepted: {ctx}");
                                        honest_accepted = true;
                                    }
                                }
                            }
                        }
                        if real == 1 && honest.is_some() {
                            assert!(honest_accepted, "COMPLETENESS: the honest row acc {acc} is not accepted ({act:?} table {eidx} ko {ko})");
                        }
                    }
                }
            }
        }
    }
    oracle.act.borrow_mut().clear();
    println!("requantization rows with a table activation ({bits} bits): {} candidates, {} accepted", count.candidates, count.accepted);
    assert!(count.accepted > if wide { 500 } else { 1000 });
}

// ------------------------------------------------------------------------------------------------------------------------------------------
// Softmax rows

/// One row of a softmax component (the softmax of one row of the batch) for 2 and 3 features, with everything a prover chooses enumerated: the
/// claimed maximum, the selector bits, the sum, and for one feature at a time every output in `-1 ..= 129` with either clamp bit (the other
/// features honest); the remaining columns are forced (the distance to the maximum, the remainder limbs, `127 - out`) and are derived, with
/// deviations of each. The table of exp is a lookup: the entry of the claimed distance, or a wrong value. An accepted row must be the softmax of
/// its requantized values, consumed once and yielded once per consumer on a real row. (The full domain is an estimated 2 billion candidate rows and has not been run.)
#[test]
fn softmax_rows() {
    use tt_zkml::air::act::{softmax_row, tables::SOFTMAX_TABLES};
    let oracle = Oracle::new();
    let aid = act_table_id(&Activation::Softmax, 0);
    *oracle.act.borrow_mut() = (0..SOFTMAX_TABLES.len())
        .flat_map(|e| (0..255usize).map(move |d| (e, d)))
        .map(|(e, d)| oracle.lookups.act.combine(&[BaseField::from(aid), BaseField::from(e as u32), f(d as i64), f(SOFTMAX_TABLES[e][d] as i64)]))
        .collect();
    let mut count = Count::default();
    let values: Vec<i64> = if full() { vec![-127, -126, -40, -3, -1, 0, 1, 2, 5, 60, 126, 127] } else { vec![-127, -3, 0, 1, 5, 127] };
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum SDev {
        None,
        D(i64),
        E(i64),
        G(i64),
        Rem(i64),
        Rb(i64),
        /// the whole remainder (or the whole `2S - 1 - rem`) in ONE limb (first or last), scaled so that the limb sum is the value, whatever it is:
        /// only the range check of that limb can refuse it (audit round 6: the last limb was not tried)
        RawRem(usize),
        RawRb(usize),
    }
    for n in [2usize, 3] {
        for eidx in if full() { vec![0usize, 4, 6, 9, 25] } else if n == 2 { vec![4, 7] } else { vec![5] } {
            let spec = LayerSpec { m: 3, k: 2, n, act: Activation::Softmax, ko: -3, kw: 0, kx: 0, bits: 7, bias: false, skip_from: Option::None, input_from: Option::None, zin: 7, geo: Default::default(), wq: false };
            let kind = Kind::Softmax { layer: 0, spec, consumers: 3, eidx: eidx as u32 };
            let c = SmCols::new(n);
            let t = &SOFTMAX_TABLES[eidx];
            // (reduced domain: three features with three values each)
            let values: Vec<i64> = if n == 3 && !full() { vec![-127, 0, 5] } else { values.clone() };
            let mut rs: Vec<Vec<i64>> = vec![vec![]];
            for _ in 0..n {
                rs = rs.into_iter().flat_map(|r| values.iter().map(move |&v| [r.clone(), vec![v]].concat()).collect::<Vec<_>>()).collect();
            }
            for r in &rs {
                let honest: Vec<i64> = softmax_row(eidx, &r.iter().map(|&v| v as i32).collect::<Vec<_>>()).unwrap().iter().map(|&v| v as i64).collect();
                let top = *r.iter().max().unwrap();
                let mut mxs: Vec<i64> = r.iter().copied().chain([top + 1, top - 1, 127, -127]).collect();
                mxs.sort();
                mxs.dedup();
                let mut honest_accepted = false;
                for real in [1u32, 0] {
                    let pre = [BaseField::from(1u32), BaseField::from(real), BaseField::from(3 * real)];
                    for &mx in &mxs {
                        // the entries of the table for the claimed distances (0 where the distance is not in the table: the lookup then fails)
                        let e: Vec<i64> = r.iter().map(|&v| usize::try_from(mx - v).ok().and_then(|d| t.get(d)).map_or(0, |&v| v as i64)).collect();
                        let true_sum: i64 = e.iter().sum();
                        for z_bits in 0..1u32 << n {
                            for sum in [true_sum, true_sum + 1, true_sum - 1, 4096, e[0]] {
                                for vary in 0..n {
                                    // (reduced domain: around the honest output and at the edges; full: every value)
                                    let mut out_values: Vec<i64> = if full() { (-1..=129).collect() } else { (honest[vary] - 2..=honest[vary] + 2).chain([-1, 0, 1, 126, 127, 128, 129]).collect() };
                                    out_values.sort();
                                    out_values.dedup();
                                    for out_v in out_values {
                                        // the clamp "bit": 0, 1, and values that are not bits (128 - out makes the quotient 128 for any output)
                                        for carry in [0i64, 1, 2, 128 - out_v] {
                                            let devs = if out_v == honest[vary] || out_v == honest[vary] + 1 {
                                                vec![SDev::None, SDev::D(0), SDev::D(mx - r[vary] + 1), SDev::E(e[vary] + 1), SDev::E(4096), SDev::G(0), SDev::G(128 - out_v), SDev::Rem(0), SDev::Rb(0), SDev::RawRem(0), SDev::RawRb(0), SDev::RawRem(3), SDev::RawRb(3)]
                                            } else {
                                                vec![SDev::None, SDev::RawRem(0), SDev::RawRb(0), SDev::RawRem(3), SDev::RawRb(3)]
                                            };
                                            for dev in devs {
                                                let mut cols = vec![BaseField::from(0u32); c.total];
                                                cols[c.mx] = f(mx);
                                                cols[c.s] = f(sum);
                                                let mut outs = honest.clone();
                                                outs[vary] = out_v;
                                                for j in 0..n {
                                                    let ft = c.feature(j);
                                                    let (o, cy) = if j == vary { (out_v, carry) } else { (honest[j], ((256 * e[j] + sum) / (2 * sum.max(1)) == 128) as i64) };
                                                    let mine = if j == vary { dev } else { SDev::None };
                                                    cols[ft.r] = f(r[j]);
                                                    cols[ft.d] = if let SDev::D(v) = mine { f(v) } else { f(mx - r[j]) };
                                                    cols[ft.z] = BaseField::from((z_bits >> j) & 1);
                                                    cols[ft.e] = if let SDev::E(v) = mine { f(v) } else { f(e[j]) };
                                                    cols[ft.c] = f(cy);
                                                    cols[ft.out] = f(o);
                                                    cols[ft.g] = if let SDev::G(v) = mine { f(v) } else { f(127 - o) };
                                                    let ej = if let SDev::E(v) = mine { v } else { e[j] };
                                                    let rem = if let SDev::Rem(v) = mine { f(v) } else { f(256 * ej + sum) - f(sum) * f(2 * (o + cy)) };
                                                    let rb = if let SDev::Rb(v) = mine { f(v) } else { f(2 * sum - 1) - rem };
                                                    // limb k has the weight 128^k: the value divided by it in the field
                                                    let scaled = |v: BaseField, k: usize| v * f(128i64.pow(k as u32)).inverse();
                                                    if let SDev::RawRem(k) = mine { cols[ft.rem[k]] = scaled(rem, k) } else { put(&mut cols, &ft.rem, rem) }
                                                    if let SDev::RawRb(k) = mine { cols[ft.rb[k]] = scaled(rb, k) } else { put(&mut cols, &ft.rb, rb) }
                                                }
                                                count.candidates += 1;
                                                let interface: Vec<SecureField> = (0..n)
                                                    .flat_map(|j| [oracle.tensor(tag_pre(0), 1, j as u32, f(r[j])), oracle.tensor(tag_x(1), 1, j as u32, f(outs[j]))])
                                                    .collect();
                                                let Some(nums) = oracle.accept(&kind, &pre, &[], &cols, &interface) else { continue };
                                                count.accepted += 1;
                                                let ctx = format!("n {n} table {eidx} real {real} r {r:?} mx {mx} z {z_bits:b} sum {sum} outs {outs:?} carry {carry} deviation {dev:?}");
                                                assert_eq!(outs, honest, "SOUNDNESS: a row that is not the softmax of its values is accepted: {ctx}");
                                                assert_eq!((mx, sum), (top, true_sum), "SOUNDNESS: a wrong maximum or sum is accepted: {ctx}");
                                                for j in 0..n {
                                                    assert_eq!(field_int(nums[2 * j]), Some(real as i64), "a real row consumes its values once: {ctx}");
                                                    assert_eq!(field_int(nums[2 * j + 1]), Some(-(3 * real as i64)), "and yields its outputs once per consumer: {ctx}");
                                                }
                                                honest_accepted |= real == 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                assert!(honest_accepted, "COMPLETENESS: the honest softmax row of {r:?} is not accepted (n {n}, table {eidx})");
            }
        }
    }
    oracle.act.borrow_mut().clear();
    println!("softmax rows: {} candidates, {} accepted", count.candidates, count.accepted);
}

/// The softmax rows of the 10-bit activations (`SmCols::with(n, true)`: outputs in `[0, 1023]`, the table of exp of distances up to 2046, the
/// limbs of the sum, of `out`, of `1023 - out` and of `t = q * S_top`). Small rows as in `softmax_rows`, with deviations of the new columns too;
/// then rows of 256, 512 and 1024 features, where the sum is large enough for `2 S q` to pass the modulus: the outputs tried there include the
/// quotients that satisfy the division only modulo p (a flat row of 512 features has the quotient 2, and 514 modulo p), which the bound on `t`
/// is there to refuse. An accepted row must be the softmax of its values.
#[test]
fn wide_softmax_rows() {
    use tt_zkml::air::act::{softmax_row_bits, wide_tables::SOFTMAX_TABLES};
    let oracle = Oracle::new();
    let aid = act_table_id(&Activation::Softmax, 0);
    *oracle.act.borrow_mut() = (0..SOFTMAX_TABLES.len())
        .flat_map(|e| (0..2047usize).map(move |d| (e, d)))
        .map(|(e, d)| oracle.lookups.act.combine(&[BaseField::from(aid), BaseField::from(e as u32), f(d as i64), f(SOFTMAX_TABLES[e][d] as i64)]))
        .collect();
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum WDev {
        None,
        D(i64),
        E(i64),
        G(i64),
        Rem(i64),
        Rb(i64),
        RawRem(usize),
        RawRb(usize),
        /// the value in ONE limb of its pair (scaled so that the pair sums to it): only the range check of that limb can refuse it
        RawOut(usize),
        RawG(usize),
        RawT(usize),
        /// the limbs of t left zero / another value of t in its limbs
        ZeroT,
        T(i64),
        /// the sum in one of its limbs / another decomposition of the sum (128 moved from the third limb into the second: S_top is one less)
        RawS(usize),
        BorrowS,
        /// the limbs of the sum left zero (S_top is then 0, and so is every t)
        ZeroS,
    }
    let scaled = |v: BaseField, k: usize| v * f(128i64.pow(k as u32)).inverse();
    let (candidates, accepted) = (std::cell::Cell::new(0u64), std::cell::Cell::new(0u64));
    // one candidate row; true if it is accepted (and then it is checked to be the softmax of its values)
    let try_row = |kind: &Kind, c: &SmCols, t: &[u16; 2047], real: u32, r: &[i64], mx: i64, z: &[i64], sum: i64, vary: usize, out_v: i64, carry: i64, dev: WDev, honest: &[i64], top: i64, true_sum: i64| -> bool {
        let n = r.len();
        let e: Vec<i64> = r.iter().map(|&v| usize::try_from(mx - v).ok().and_then(|d| t.get(d)).map_or(0, |&v| v as i64)).collect();
        let mut cols = vec![BaseField::from(0u32); c.total];
        cols[c.mx] = f(mx);
        cols[c.s] = f(sum);
        let sl = c.s_limbs.expect("wide columns");
        match dev {
            WDev::RawS(k) => cols[sl[k]] = scaled(f(sum), k),
            WDev::ZeroS => {}
            WDev::BorrowS if sum >= 0 && (sum >> 14) & 127 >= 1 && (sum >> 7) & 127 <= 126 => {
                let d = |k: u32| (sum >> (7 * k)) & 127;
                (cols[sl[0]], cols[sl[1]], cols[sl[2]], cols[sl[3]]) = (f(d(0)), f(d(1) + 128), f(d(2) - 1), f(sum >> 21));
            }
            _ => put(&mut cols, &sl, f(sum)),
        }
        let s_top = cols[sl[2]] + cols[sl[3]] * f(128);
        let mut outs = honest.to_vec();
        outs[vary] = out_v;
        for j in 0..n {
            let ft = c.feature(j);
            let w = ft.wide.clone().expect("wide columns");
            let (o, cy) = if j == vary { (out_v, carry) } else { (honest[j], ((2048 * e[j] + sum) / (2 * sum.max(1)) == 1024) as i64) };
            let mine = if j == vary { dev } else { WDev::None };
            cols[ft.r] = f(r[j]);
            cols[ft.d] = if let WDev::D(v) = mine { f(v) } else { f(mx - r[j]) };
            cols[ft.z] = f(z[j]);
            cols[ft.e] = if let WDev::E(v) = mine { f(v) } else { f(e[j]) };
            cols[ft.c] = f(cy);
            cols[ft.out] = f(o);
            let g = if let WDev::G(v) = mine { f(v) } else { f(1023 - o) };
            cols[ft.g] = g;
            let ej = if let WDev::E(v) = mine { v } else { e[j] };
            let rem = if let WDev::Rem(v) = mine { f(v) } else { f(2048 * ej + sum) - f(sum) * f(2 * (o + cy)) };
            let rb = if let WDev::Rb(v) = mine { f(v) } else { f(2 * sum - 1) - rem };
            if let WDev::RawRem(k) = mine { cols[ft.rem[k]] = scaled(rem, k) } else { put(&mut cols, &ft.rem, rem) }
            if let WDev::RawRb(k) = mine { cols[ft.rb[k]] = scaled(rb, k) } else { put(&mut cols, &ft.rb, rb) }
            if let WDev::RawOut(k) = mine { cols[w.out[k]] = scaled(f(o), k) } else { put(&mut cols, &w.out, f(o)) }
            if let WDev::RawG(k) = mine { cols[w.g[k]] = scaled(g, k) } else { put(&mut cols, &w.g, g) }
            let tv = if let WDev::T(v) = mine { f(v) } else { f(o + cy) * s_top };
            match mine {
                WDev::ZeroT => {}
                WDev::RawT(k) => cols[w.t[k]] = scaled(tv, k),
                _ => put(&mut cols, &w.t, tv),
            }
        }
        candidates.set(candidates.get() + 1);
        let pre = [BaseField::from(1u32), BaseField::from(real), BaseField::from(3 * real)];
        let interface: Vec<SecureField> = (0..n).flat_map(|j| [oracle.tensor(tag_pre(0), 1, j as u32, f(r[j])), oracle.tensor(tag_x(1), 1, j as u32, f(outs[j]))]).collect();
        let Some(nums) = oracle.accept(kind, &pre, &[], &cols, &interface) else { return false };
        accepted.set(accepted.get() + 1);
        {
            let features: Vec<_> = (0..n.min(3)).map(|j| c.feature(j)).collect();
            let mut groups: Vec<(&str, &[usize])> = vec![("wide softmax S low", &sl[..2]), ("wide softmax S top", &sl[2..])];
            for ft in &features {
                let w = ft.wide.as_ref().unwrap();
                groups.extend([("wide softmax out", &w.out[..]), ("wide softmax g", &w.g[..]), ("wide softmax t", &w.t[..]), ("wide softmax rem", &ft.rem[..]), ("wide softmax rb", &ft.rb[..])]);
            }
            refuse_limbs_outside_the_table(&oracle, kind, &pre, &[], &cols, &interface, &groups);
            // W2: `out` is its limb pair. The limbs of another value in the table, everything else as it is: only that constraint refuses it
            for ft in &features {
                let w = ft.wide.as_ref().unwrap();
                let mut other = cols.clone();
                other[w.out[0]] = if cols[w.out[0]].0 < 254 { cols[w.out[0]] + f(1) } else { cols[w.out[0]] - f(1) };
                SWAPS.with(|s| *s.borrow_mut().entry("wide softmax out is its limbs".to_string()).or_insert(0) += 1);
                assert!(oracle.accept(kind, &pre, &[], &other, &interface).is_none(), "CONSTRAINT MISSING: the limbs of out need not sum to out");
            }
        }
        let ctx = format!("n {n} real {real} r {:?} mx {mx} z {:?} sum {sum} out[{vary}] {out_v} carry {carry} deviation {dev:?}", &r[..n.min(4)], &z[..n.min(4)]);
        assert_eq!(outs, honest, "SOUNDNESS: a row that is not the softmax of its values is accepted: {ctx}");
        assert_eq!((mx, sum), (top, true_sum), "SOUNDNESS: a wrong maximum or sum is accepted: {ctx}");
        for j in 0..n.min(8) {
            assert_eq!(field_int(nums[2 * j]), Some(real as i64), "a real row consumes its values once: {ctx}");
            assert_eq!(field_int(nums[2 * j + 1]), Some(-(3 * real as i64)), "and yields its outputs once per consumer: {ctx}");
        }
        true
    };
    let softmax = |eidx: usize, r: &[i64]| -> Vec<i64> { softmax_row_bits(eidx, &r.iter().map(|&v| v as i32).collect::<Vec<_>>(), BITS_WIDE).unwrap().iter().map(|&v| v as i64).collect() };

    // ---- small rows ----
    for n in [2usize, 3] {
        for eidx in if full() { vec![0usize, 4, 9, 14, 28] } else if n == 2 { vec![4, 14] } else { vec![9] } {
            let spec = LayerSpec { m: 3, k: 2, n, act: Activation::Softmax, ko: -3, kw: 0, kx: 0, bits: BITS_WIDE, bias: false, skip_from: Option::None, input_from: Option::None, zin: 10, geo: Default::default(), wq: false };
            let kind = Kind::Softmax { layer: 0, spec, consumers: 3, eidx: eidx as u32 };
            let c = SmCols::of(&spec);
            assert!(c.is_wide());
            let t = &SOFTMAX_TABLES[eidx];
            let values: Vec<i64> = if n == 3 && !full() { vec![-1023, 0, 5] } else { vec![-1023, -3, 0, 1, 5, 1023] };
            let mut rs: Vec<Vec<i64>> = vec![vec![]];
            for _ in 0..n {
                rs = rs.into_iter().flat_map(|r| values.iter().map(move |&v| [r.clone(), vec![v]].concat()).collect::<Vec<_>>()).collect();
            }
            for r in &rs {
                let honest = softmax(eidx, r);
                let top = *r.iter().max().unwrap();
                let mut mxs: Vec<i64> = r.iter().copied().chain([top + 1, top - 1, 1023, -1023]).collect();
                mxs.sort();
                mxs.dedup();
                let mut honest_accepted = false;
                for real in [1u32, 0] {
                    for &mx in &mxs {
                        let e: Vec<i64> = r.iter().map(|&v| usize::try_from(mx - v).ok().and_then(|d| t.get(d)).map_or(0, |&v| v as i64)).collect();
                        let true_sum: i64 = e.iter().sum();
                        for z_bits in 0..1u32 << n {
                            let z: Vec<i64> = (0..n).map(|j| ((z_bits >> j) & 1) as i64).collect();
                            for sum in [true_sum, true_sum + 1, true_sum - 1, 4096, e[0]] {
                                for vary in 0..n {
                                    let mut out_values: Vec<i64> = (honest[vary] - 2..=honest[vary] + 2).chain([-1, 0, 1, 1022, 1023, 1024, 1025]).collect();
                                    out_values.sort();
                                    out_values.dedup();
                                    for out_v in out_values {
                                        for carry in [0i64, 1, 2, 1024 - out_v] {
                                            let devs = if out_v == honest[vary] || out_v == honest[vary] + 1 {
                                                vec![
                                                    WDev::None, WDev::D(0), WDev::D(mx - r[vary] + 1), WDev::E(e[vary] + 1), WDev::E(4096), WDev::G(0), WDev::G(1024 - out_v),
                                                    WDev::Rem(0), WDev::Rb(0), WDev::RawRem(0), WDev::RawRb(0), WDev::RawRem(3), WDev::RawRb(3),
                                                    WDev::RawOut(0), WDev::RawOut(1), WDev::RawG(0), WDev::RawG(1), WDev::RawT(0), WDev::RawT(1), WDev::ZeroT, WDev::T(0), WDev::T(1),
                                                    WDev::RawS(0), WDev::RawS(3), WDev::BorrowS, WDev::ZeroS,
                                                ]
                                            } else {
                                                vec![WDev::None, WDev::RawRem(0), WDev::RawRb(3), WDev::RawOut(0), WDev::RawOut(1), WDev::RawG(0), WDev::RawG(1), WDev::ZeroT, WDev::RawT(1)]
                                            };
                                            for dev in devs {
                                                honest_accepted |= try_row(&kind, &c, t, real, r, mx, &z, sum, vary, out_v, carry, dev, &honest, top, true_sum) && real == 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                assert!(honest_accepted, "COMPLETENESS: the honest wide softmax row of {r:?} is not accepted (n {n}, table {eidx})");
            }
        }
    }
    let small = (candidates.get(), accepted.get());
    // ---- large rows: the sum is large enough for 2 S q to pass the modulus ----
    for n in if full() { vec![256usize, 512, 992, 1024] } else { vec![256, 512, 1024] } {
        for eidx in [28usize, 10] {
            let spec = LayerSpec { m: 3, k: 2, n, act: Activation::Softmax, ko: -3, kw: 0, kx: 0, bits: BITS_WIDE, bias: false, skip_from: Option::None, input_from: Option::None, zin: 10, geo: Default::default(), wq: false };
            let kind = Kind::Softmax { layer: 0, spec, consumers: 3, eidx: eidx as u32 };
            let c = SmCols::of(&spec);
            let t = &SOFTMAX_TABLES[eidx];
            let mut dominant = vec![-1023i64; n];
            dominant[7] = 1023;
            let mut steps: Vec<i64> = (0..n as i64).map(|j| 5 - j % 3).collect();
            steps[n - 1] = 5;
            for r in [vec![7i64; n], dominant, steps] {
                let honest = softmax(eidx, &r);
                let top = *r.iter().max().unwrap();
                let first = r.iter().position(|&v| v == top).unwrap();
                let mut z = vec![0i64; n];
                z[first] = 1;
                let e: Vec<i64> = r.iter().map(|&v| t[(top - v) as usize] as i64).collect();
                let sum: i64 = e.iter().sum();
                let mut honest_ok = false;
                for vary in [first, n - 1] {
                    // the outputs: around the honest one, the small ones, the edges, and the quotients of the division modulo p
                    let mut out_values: Vec<i64> = (honest[vary] - 2..=honest[vary] + 2).chain(0..=8).chain([1021, 1022, 1023, 1024, 1025]).collect();
                    let lhs = 2048 * e[vary] + sum;
                    for k in 1..=4i64 {
                        let wrapped = (lhs + k * P) / (2 * sum);
                        out_values.extend([wrapped - 1, wrapped, wrapped + 1].into_iter().filter(|q| (0..=1025).contains(q)));
                    }
                    out_values.sort();
                    out_values.dedup();
                    for out_v in out_values {
                        for carry in [0i64, 1] {
                            // (RawS(0): the whole sum in the lowest limb, so S_top = 0 and every t = 0; ZeroS: the same with limbs that are not the sum)
                            for dev in [WDev::None, WDev::ZeroT, WDev::RawT(0), WDev::RawT(1), WDev::BorrowS, WDev::RawS(0), WDev::RawS(3), WDev::ZeroS] {
                                honest_ok |= try_row(&kind, &c, t, 1, &r, top, &z, sum, vary, out_v, carry, dev, &honest, top, sum);
                            }
                        }
                    }
                }
                assert!(honest_ok, "COMPLETENESS: the honest wide softmax row of {n} features is not accepted (table {eidx})");
            }
        }
    }
    oracle.act.borrow_mut().clear();
    println!("wide softmax rows: {} candidates, {} accepted (small rows: {} and {})", candidates.get(), accepted.get(), small.0, small.1);
    assert!(small.1 > 100 && accepted.get() > small.1);
    assert_limb_groups_were_tried(&["wide softmax S low", "wide softmax S top", "wide softmax out", "wide softmax g", "wide softmax t", "wide softmax rem", "wide softmax rb", "wide softmax out is its limbs"]);
}

// ------------------------------------------------------------------------------------------------------------------------------------------
// Independent review of the softmax (reviewer's tests; names start with `audit_`)

/// The two constraints the author calls redundant, on the real constraint code. Small rows (2 and 3 features) with selectors that are not bits
/// (2, -1, 1/2, 3) and outputs in `-130 ..= 130`; a row of 1024 features at the largest sum (2^22) and with a dominant element, with every output
/// in `-127 ..= 129`. Whatever the mutant (`TTZK_MUT=S1`: no bit check of z; `L_OUT0`: no lower range check of out), an accepted row is the softmax
/// of its values with the true maximum.
#[test]
fn audit_softmax_nonbit_selectors_and_signed_outputs() {
    use tt_zkml::air::act::{softmax_row, tables::SOFTMAX_TABLES};
    let oracle = Oracle::new();
    let aid = act_table_id(&Activation::Softmax, 0);
    *oracle.act.borrow_mut() = (0..SOFTMAX_TABLES.len())
        .flat_map(|e| (0..255usize).map(move |d| (e, d)))
        .map(|(e, d)| oracle.lookups.act.combine(&[BaseField::from(aid), BaseField::from(e as u32), f(d as i64), f(SOFTMAX_TABLES[e][d] as i64)]))
        .collect();
    let p = (1i64 << 31) - 1;
    let zs: [i64; 6] = [0, 1, 2, -1, (p + 1) / 2, 3];
    use std::cell::Cell;
    let (candidates, accepted, accepted_nonbit, accepted_negative) = (Cell::new(0u64), Cell::new(0u64), Cell::new(0u64), Cell::new(0u64));
    let row = |kind: &Kind, c: &SmCols, t: &[u16; 255], r: &[i64], mx: i64, z: &[i64], vary: usize, out_v: i64, carry: i64, honest: &[i64], top: i64| {
        let n = r.len();
        let e: Vec<i64> = r.iter().map(|&v| usize::try_from(mx - v).ok().and_then(|d| t.get(d)).map_or(0, |&v| v as i64)).collect();
        let sum: i64 = e.iter().sum();
        let mut cols = vec![BaseField::from(0u32); c.total];
        cols[c.mx] = f(mx);
        cols[c.s] = f(sum);
        let mut outs = honest.to_vec();
        outs[vary] = out_v;
        for j in 0..n {
            let ft = c.feature(j);
            let (o, cy) = if j == vary { (out_v, carry) } else { (honest[j], ((256 * e[j] + sum) / (2 * sum.max(1)) == 128) as i64) };
            cols[ft.r] = f(r[j]);
            cols[ft.d] = f(mx - r[j]);
            cols[ft.z] = f(z[j]);
            cols[ft.e] = f(e[j]);
            cols[ft.c] = f(cy);
            cols[ft.out] = f(o);
            cols[ft.g] = f(127 - o);
            let rem = f(256 * e[j] + sum) - f(sum) * f(2 * (o + cy));
            let rb = f(2 * sum - 1) - rem;
            put(&mut cols, &ft.rem, rem);
            put(&mut cols, &ft.rb, rb);
        }
        candidates.set(candidates.get() + 1);
        let pre = [BaseField::from(1u32), BaseField::from(1u32), BaseField::from(3u32)];
        let interface: Vec<SecureField> = (0..n).flat_map(|j| [oracle.tensor(tag_pre(0), 1, j as u32, f(r[j])), oracle.tensor(tag_x(1), 1, j as u32, f(outs[j]))]).collect();
        if oracle.accept(kind, &pre, &[], &cols, &interface).is_some() {
            accepted.set(accepted.get() + 1);
            accepted_nonbit.set(accepted_nonbit.get() + z.iter().any(|v| !(0..=1).contains(v)) as u64);
            accepted_negative.set(accepted_negative.get() + (out_v < 0) as u64);
            assert_eq!(outs, honest, "SOUNDNESS: not the softmax: r {r:?} mx {mx} z {z:?} outs {outs:?} carry {carry}");
            assert_eq!(mx, top, "SOUNDNESS: a wrong maximum: r {r:?} mx {mx} z {z:?}");
        }
    };
    for n in [2usize, 3] {
        for eidx in [3usize, 5, 9] {
            let spec = LayerSpec { m: 3, k: 2, n, act: Activation::Softmax, ko: -3, kw: 0, kx: 0, bits: 7, bias: false, skip_from: Option::None, input_from: Option::None, zin: 7, geo: Default::default(), wq: false };
            let kind = Kind::Softmax { layer: 0, spec, consumers: 3, eidx: eidx as u32 };
            let c = SmCols::new(n);
            let t = &SOFTMAX_TABLES[eidx];
            let values: Vec<i64> = if n == 3 { vec![-127, 0, 5] } else { vec![-127, -3, 0, 1, 5, 127] };
            let mut rs: Vec<Vec<i64>> = vec![vec![]];
            for _ in 0..n {
                rs = rs.into_iter().flat_map(|r| values.iter().map(move |&v| [r.clone(), vec![v]].concat()).collect::<Vec<_>>()).collect();
            }
            for r in &rs {
                let honest: Vec<i64> = softmax_row(eidx, &r.iter().map(|&v| v as i32).collect::<Vec<_>>()).unwrap().iter().map(|&v| v as i64).collect();
                let top = *r.iter().max().unwrap();
                let mut mxs: Vec<i64> = r.iter().copied().chain([top + 1, top - 1]).collect();
                mxs.sort();
                mxs.dedup();
                let mut zc: Vec<Vec<i64>> = vec![vec![]];
                for _ in 0..n {
                    zc = zc.into_iter().flat_map(|z| zs.iter().map(move |&v| [z.clone(), vec![v]].concat()).collect::<Vec<_>>()).collect();
                }
                for &mx in &mxs {
                    for z in &zc {
                        // every output only for the selectors that sum to one; the honest outputs for the others
                        let sums_to_one = z.iter().sum::<i64>().rem_euclid(p) == 1;
                        for vary in 0..n {
                            let outs: Vec<i64> = if sums_to_one { (-130..=130).collect() } else { vec![honest[vary]] };
                            for out_v in outs {
                                for carry in [0i64, 1] {
                                    row(&kind, &c, t, r, mx, z, vary, out_v, carry, &honest, top);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    println!("small rows: {} candidates, {} accepted, {} with a selector that is not a bit, {} with a negative output", candidates.get(), accepted.get(), accepted_nonbit.get(), accepted_negative.get());
    // 1024 features: the largest sum, a dominant element, a tie of two
    let n = 1024;
    for eidx in [25usize, 12, 0] {
        let spec = LayerSpec { m: 3, k: 2, n, act: Activation::Softmax, ko: -3, kw: 0, kx: 0, bits: 7, bias: false, skip_from: Option::None, input_from: Option::None, zin: 7, geo: Default::default(), wq: false };
        let kind = Kind::Softmax { layer: 0, spec, consumers: 3, eidx: eidx as u32 };
        let c = SmCols::new(n);
        let t = &SOFTMAX_TABLES[eidx];
        let mut dominant = vec![-127i64; n];
        dominant[7] = 127;
        let mut tie = vec![-100i64; n];
        (tie[0], tie[1023]) = (99, 99);
        for r in [vec![127i64; n], dominant, tie] {
            let honest: Vec<i64> = softmax_row(eidx, &r.iter().map(|&v| v as i32).collect::<Vec<_>>()).unwrap().iter().map(|&v| v as i64).collect();
            let top = *r.iter().max().unwrap();
            let first = r.iter().position(|&v| v == top).unwrap();
            let mut z = vec![0i64; n];
            z[first] = 1;
            let mut honest_ok = false;
            for vary in [first, 1023] {
                for out_v in -127..=129 {
                    for carry in [0i64, 1] {
                        let before = accepted.get();
                        row(&kind, &c, t, &r, top, &z, vary, out_v, carry, &honest, top);
                        honest_ok |= accepted.get() > before;
                    }
                }
            }
            assert!(honest_ok, "COMPLETENESS: the honest row of 1024 features is not accepted (table {eidx})");
            // a non-bit selector pair on the tie / on two elements of which one is not the largest
            if let Some(second) = r.iter().rposition(|&v| v == top).filter(|&s| s != first) {
                let mut z2 = z.clone();
                (z2[first], z2[second]) = (2, -1);
                for carry in [0i64, 1] {
                    row(&kind, &c, t, &r, top, &z2, first, honest[first], carry, &honest, top);
                }
            }
        }
    }
    oracle.act.borrow_mut().clear();
    println!("with the rows of 1024 features: {} candidates, {} accepted, {} with a selector that is not a bit, {} with a negative output", candidates.get(), accepted.get(), accepted_nonbit.get(), accepted_negative.get());
    let mutant = std::env::var("TTZK_MUT").unwrap_or_default();
    assert_eq!(accepted_negative.get(), 0, "no row with a negative output is ever accepted, with or without its lower range check");
    assert_eq!(accepted_nonbit.get() > 0, mutant == "S1", "rows with selectors that are not bits are accepted exactly without the bit check (and are softmax rows)");
}

// ------------------------------------------------------------------------------------------------------------------------------------------
// The output rows: the float an output integer stands for

/// One row of the output component (`OutCols`): the integer output `o` of the network and the float `o * 2^-E`, the public output of
/// the statement. Every integer in and around the range of the activations and the field elements a wrap-around would use; every sign
/// flag 0, 1, 2; every choice of the flags of the number of bits (each single flag, none, two at once, one that is 2); the columns
/// that the flags force, and deviations of the magnitude, the significand and the exponent; at several exponents of the output, the
/// ends of its range among them. An accepted real row reads the integer once and yields once the float tuple of EXACTLY
/// `o * 2^-E` as an f32 (computed here with the machine's floats), for an `o` in the range of the activations: nothing else.
#[test]
fn output_rows_exhaustive() {
    use tt_zkml::air::kind::{OutCols, tag_fout};
    use tt_zkml::air::spec::{OUT_EXPONENT_MAX, out_exponent_min};
    use tt_zkml::air::trace::output_row;
    use tt_zkml::witness::float_parts;
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum ODev {
        None,
        A(i64),
        M(i64),
        Ep(i64),
    }
    let oracle = Oracle::new();
    let mut count = Count::default();
    for bits in [BITS_NARROW, BITS_WIDE] {
        let qmax = (1i64 << bits) - 1;
        let spec = LayerSpec { bits, zin: bits as i32, ..spec(false, -3) };
        let c = OutCols::of(bits);
        let exps: Vec<i64> = if full() { vec![out_exponent_min(bits), -30, -1, 0, 1, 7, 10, 40, OUT_EXPONENT_MAX] } else { vec![out_exponent_min(bits), 0, 7, OUT_EXPONENT_MAX] };
        for eout in exps {
            let kind = Kind::Output { spec, eout: eout as i32, tag: tag_fout(1) };
            let (i, j) = (1u32, 2u32);
            let mut os: Vec<i64> = (-(qmax + 4)..=qmax + 4).collect();
            os.extend([2 * qmax, -(2 * qmax), 1 << 15, 1 << 16, 1 << 23, 1 << 24, 1 << 30, P / 2, (P + 1) / 2, P - qmax - 1]);
            // the flags of the number of bits: one set, none, two, one that is 2
            let nflags = bits as usize + 1;
            let mut flag_sets: Vec<Vec<u32>> = (0..nflags).map(|k| (0..nflags).map(|t| (t == k) as u32).collect()).collect();
            flag_sets.push(vec![0; nflags]);
            for k in [0, 1, nflags - 2] {
                let mut two = vec![0; nflags];
                two[k] = 1;
                two[k + 1] = 1;
                flag_sets.push(two);
                let mut dbl = vec![0; nflags];
                dbl[k] = 2;
                flag_sets.push(dbl);
            }
            // flags that are not bits and still add up to one (2 and -1, a half twice, in both orders and at a distance)
            for (k, t) in [(0, 1), (1, 0), (1, 2), (2, 1), (1, nflags - 1), (nflags - 1, 0), (nflags - 2, nflags - 1)] {
                let mut skew = vec![0; nflags];
                skew[k] = 2;
                skew[t] = (P - 1) as u32;
                flag_sets.push(skew);
                let mut halves = vec![0; nflags];
                halves[k] = ((P + 1) / 2) as u32;
                halves[t] = ((P + 1) / 2) as u32;
                flag_sets.push(halves);
            }
            for &o in &os {
                // the float this integer stands for, with the machine's arithmetic (exact: a power of two times at most 11 bits)
                let truth = (o.abs() <= qmax).then(|| float_parts((o as f64 * 2f64.powi(-(eout as i32))) as f32));
                let mut honest_accepted = false;
                for sg in 0..3u32 {
                    for flags in &flag_sets {
                        // what the flags force (the constraints' sums, written again)
                        let (mut lo, mut hi, mut scale, mut e_of) = (f(0), f(0), f(0), f(0));
                        for (k, &z) in flags.iter().enumerate() {
                            let z = BaseField::from(z);
                            if k == 0 {
                                e_of += z;
                            } else {
                                lo += z * f(1 << (k - 1));
                                hi += z * f((1 << k) - 1);
                                scale += z * f(1 << (24 - k));
                                e_of += z * f(126 + k as i64 - eout);
                            }
                        }
                        let a_forced = (f(1) - BaseField::from(2 * sg)) * f(o);
                        for dev in [ODev::None, ODev::A(o.abs()), ODev::A(0), ODev::M(0), ODev::M(1 << 23), ODev::M(-1), ODev::Ep(1), ODev::Ep(127 - eout), ODev::Ep(-1)] {
                            let a = if let ODev::A(v) = dev { f(v) } else { a_forced };
                            let mut cols = vec![f(0); c.total];
                            cols[c.o] = f(o);
                            cols[c.sg] = BaseField::from(sg);
                            cols[c.a] = a;
                            flags.iter().zip(&c.z).for_each(|(&z, &i)| cols[i] = BaseField::from(z));
                            cols[c.m] = if let ODev::M(v) = dev { a * scale + f(v) } else { a * scale };
                            cols[c.ep] = if let ODev::Ep(v) = dev { e_of + f(v) } else { e_of };
                            put(&mut cols, &c.u1, a - lo);
                            put(&mut cols, &c.u2, hi - a);
                            for real in [1u32, 0] {
                                let pre = [BaseField::from(i), BaseField::from(j), BaseField::from(real)];
                                count.candidates += 1;
                                let float_tuple = oracle.lookups.float.combine(&[BaseField::from(tag_fout(1)), BaseField::from(i), BaseField::from(j), cols[c.sg], cols[c.m], cols[c.ep]]);
                                let interface = [oracle.tensor(tag_x(1), i, j, f(o)), float_tuple];
                                let Some(nums) = oracle.accept(&kind, &pre, &[], &cols, &interface) else { continue };
                                count.accepted += 1;
                                refuse_limbs_outside_the_table(&oracle, &kind, &pre, &[], &cols, &interface, &[("output u1", &c.u1[..]), ("output u2", &c.u2[..])]);
                                let ctx = format!("{bits} bits, E = {eout}, o = {o}, sg = {sg}, flags {flags:?}, {dev:?}, real {real}");
                                assert_eq!(field_int(nums[0]), Some(real as i64), "the integer output is read once per real row: {ctx}");
                                assert_eq!(field_int(nums[1]), Some(-(real as i64)), "the float is yielded once per real row: {ctx}");
                                let got = (cols[c.sg].0, cols[c.m].0, cols[c.ep].0);
                                assert!(o.abs() <= qmax, "SOUNDNESS: an output outside the range of the activations has a row: {ctx}");
                                assert_eq!(Some(got), truth, "SOUNDNESS: a float that is not o * 2^-E is accepted: {ctx}");
                                honest_accepted |= real == 1;
                            }
                        }
                    }
                }
                if o.abs() <= qmax {
                    assert!(honest_accepted, "COMPLETENESS: the row of the output {o} at the exponent {eout} is not accepted ({bits} bits)");
                    // and it is the row the prover writes
                    let row = output_row(&c, eout as i32, o as i32).expect("an output in range");
                    let float_tuple = oracle.lookups.float.combine(&[BaseField::from(tag_fout(1)), BaseField::from(i), BaseField::from(j), row[c.sg], row[c.m], row[c.ep]]);
                    let pre = [BaseField::from(i), BaseField::from(j), BaseField::from(1u32)];
                    assert!(oracle.accept(&kind, &pre, &[], &row, &[oracle.tensor(tag_x(1), i, j, f(o)), float_tuple]).is_some(), "the prover's row of {o} at {eout}");
                    assert_eq!(Some((row[c.sg].0, row[c.m].0, row[c.ep].0)), truth);
                } else {
                    assert!(output_row(&c, eout as i32, o as i32).is_none() || o.abs() > i32::MAX as i64, "the prover has a row for {o}");
                }
            }
            // a padding row (everything zero but the flag of a zero and its exponent) holds, and reads and yields nothing
            let pad = output_row(&c, eout as i32, 0).unwrap();
            let pre = [f(0), f(0), f(0)];
            let float_tuple = oracle.lookups.float.combine(&[BaseField::from(tag_fout(1)), f(0), f(0), pad[c.sg], pad[c.m], pad[c.ep]]);
            let nums = oracle.accept(&kind, &pre, &[], &pad, &[oracle.tensor(tag_x(1), 0, 0, f(0)), float_tuple]).expect("the padding row");
            assert_eq!((field_int(nums[0]), field_int(nums[1])), (Some(0), Some(0)));
            assert!(oracle.accept(&kind, &pre, &[], &vec![f(0); c.total], &[oracle.tensor(tag_x(1), 0, 0, f(0)), oracle.lookups.float.combine(&[BaseField::from(tag_fout(1)), f(0), f(0), f(0), f(0), f(0)])]).is_none(), "a row of zeros is no row: one flag has to be set");
        }
    }
    println!("output rows: {} candidate rows, {} accepted", count.candidates, count.accepted);
    assert!(count.accepted > 1000);
    assert_limb_groups_were_tried(&["output u1", "output u2"]);
}

// ------------------------------------------------------------------------------------------------------------------------------------------
// Max pooling rows

/// A max pooling row (`MpCols`): for every four inputs of a set of values, every candidate output, every assignment of the four
/// selectors from a set that has the honest ones, none, two, a 2, and non-bits that add up to one; the limbs of the four
/// differences as the output and the inputs give them. Only the rows whose output is the largest input are accepted, each reads its
/// four inputs once and yields its output with the multiplicity of the row.
#[test]
fn max_pool_rows_exhaustive() {
    use tt_zkml::air::kind::MpCols;
    use tt_zkml::air::spec::Geo;
    let oracle = Oracle::new();
    let mut count = Count::default();
    for bits in [BITS_NARROW, BITS_WIDE] {
        let q = (1i64 << bits) - 1;
        let spec = LayerSpec { m: 4, k: 4, n: 2, act: Activation::None, ko: 0, kw: 0, kx: 0, bits, bias: false, skip_from: None, input_from: Option::None, zin: bits as i32, geo: Geo::MaxPool { h: 4, w: 4, c: 2 }, wq: false };
        tt_zkml::air::spec::validate(&[LayerSpec { m: 16, k: 3, n: 2, geo: Geo::Dense, ko: -1, ..spec }, spec]).unwrap();
        let kind = Kind::MaxPool { layer: 1, spec, consumers: 3, next: [Option::None, Option::None] };
        let (mi, ni) = (3u32, 1u32);
        let base = spec.base(mi as usize) as u32;
        let values: Vec<i64> = if full() { vec![-q, -q + 1, -5, -1, 0, 1, 2, 5, q - 1, q] } else { vec![-q, -1, 0, 1, 5, q] };
        let mut selectors: Vec<[i64; 4]> = (0..4).map(|k| std::array::from_fn(|t| (t == k) as i64)).collect();
        selectors.extend([[0, 0, 0, 0], [1, 1, 0, 0], [0, 1, 0, 1], [2, 0, 0, 0], [2, -1, 0, 0], [0, 2, 0, -1], [(P + 1) / 2, (P + 1) / 2, 0, 0], [1, 1, -1, 0]]);
        for &x0 in &values {
            for &x1 in &values {
                for &x2 in &values {
                    for &x3 in &values {
                        let xs = [x0, x1, x2, x3];
                        let max = *xs.iter().max().unwrap();
                        let mut outs = vec![x0, x1, x2, x3, max + 1, max - 1, 0, q, -q, q + 1, P - 1, 2 * q];
                        outs.sort();
                        outs.dedup();
                        let mut honest = false;
                        for &o in &outs {
                            for sel in &selectors {
                                for real in [1u32, 0] {
                                    let mut cols = vec![f(0); MpCols::TOTAL];
                                    for i in 0..4 {
                                        cols[MpCols::X + i] = f(xs[i]);
                                        cols[MpCols::S + i] = f(sel[i]);
                                        // the limbs of o - x_i, if it has limbs (a negative difference has none: the columns stay zero)
                                        put(&mut cols, &[MpCols::D + 2 * i, MpCols::D + 2 * i + 1], f(o - xs[i]));
                                    }
                                    cols[MpCols::O] = f(o);
                                    let pre = [BaseField::from(mi), BaseField::from(ni), BaseField::from(real), BaseField::from(3 * real), BaseField::from(base)];
                                    let mut interface: Vec<SecureField> =
                                        (0..4).map(|kk| oracle.tensor(tag_x(1), base + spec.read(kk).0 as u32, ni, f(xs[kk]))).collect();
                                    interface.push(oracle.tensor(tag_x(2), mi, ni, f(o)));
                                    count.candidates += 1;
                                    let Some(nums) = oracle.accept(&kind, &pre, &[], &cols, &interface) else { continue };
                                    count.accepted += 1;
                                    let ctx = format!("{bits} bits, inputs {xs:?}, output {o}, selectors {sel:?}, real {real}");
                                    // (as field elements: the candidate P - 1 is the value -1)
                                    assert_eq!(f(o), f(max), "SOUNDNESS: an output that is not the maximum is accepted: {ctx}");
                                    assert!(sel.iter().all(|&s| s == 0 || s == 1) && sel.iter().sum::<i64>() == 1, "selectors that are not one bit: {ctx}");
                                    // (equal inputs share a tuple: the numerators of the four reads add up to four reads of a real row)
                                    assert_eq!(nums[..4].iter().map(|&n| field_int(n).unwrap()).sum::<i64>(), 4 * real as i64, "the inputs are read once each: {ctx}");
                                    assert_eq!(field_int(nums[4]), Some(-3 * real as i64), "the output is yielded with the multiplicity of the row: {ctx}");
                                    let groups: Vec<[usize; 2]> = (0..4).map(|i| [MpCols::D + 2 * i, MpCols::D + 2 * i + 1]).collect();
                                    refuse_limbs_outside_the_table(&oracle, &kind, &pre, &[], &cols, &interface, &[("d0", &groups[0][..]), ("d1", &groups[1][..]), ("d2", &groups[2][..]), ("d3", &groups[3][..])]);
                                    honest |= real == 1;
                                }
                            }
                        }
                        assert!(honest, "COMPLETENESS: the row of the inputs {xs:?} is not accepted ({bits} bits)");
                    }
                }
            }
        }
    }
    println!("max pooling rows: {} candidates, {} accepted (each with the maximum as its output)", count.candidates, count.accepted);
}

// ------------------------------------------------------------------------------------------------------------------------------------------
// Matmul rows of a convolution with padding

/// A convolution 3 x 3 with the padding 1 on a 3 x 3 image with one channel: every output position, so every pattern of window
/// positions inside and outside the image. The honest row is accepted, reads exactly the positions inside (each once) and none of
/// the padding; a row in which a position in the padding has another value than 0 is refused, also with an accumulator that fits
/// it; a row that reads the pixel next to the right one is refused.
#[test]
fn padded_convolution_rows() {
    use tt_zkml::air::kind::{tag_acc, tag_w};
    use tt_zkml::air::spec::Geo;
    let oracle = Oracle::new();
    let spec = LayerSpec { m: 9, k: 9, n: 2, act: Activation::None, ko: -3, kw: 0, kx: 0, bits: 7, bias: false, skip_from: None, input_from: Option::None, zin: 7, geo: Geo::Conv { h: 3, w: 3, c: 1, kh: 3, kw: 3, stride: 1, depthwise: false, pad: 1 }, wq: false };
    tt_zkml::air::spec::validate(&[spec]).unwrap();
    let kind = Kind::Matmul { layer: 0, spec, skip: None };
    let pixels: Vec<i64> = vec![5, -7, 11, 13, -17, 19, 23, 29, -31];
    let weights: Vec<i64> = vec![3, -2, 7, 1, 4, -6, 2, 9, -5];
    let (mut accepted, mut refused) = (0, 0);
    for mi in 0..9usize {
        for ni in 0..2u32 {
            let base = spec.base(mi);
            let inside: Vec<bool> = (0..9).map(|t| spec.tap_inside(mi, t)).collect();
            assert!(inside.iter().any(|&b| !b) || mi == 4, "(only the centre has its whole window inside)");
            let honest: Vec<i64> = (0..9).map(|kk| spec.read_at(mi, 0, kk).map_or(0, |e| pixels[e])).collect();
            let row = |xs: &[i64], real: u32| {
                let a: i64 = xs.iter().zip(&weights).map(|(x, w)| x * w).sum();
                let mut cols: Vec<BaseField> = xs.iter().map(|&v| f(v)).collect();
                cols.extend(weights.iter().map(|&v| f(v)));
                cols.push(f(a));
                let mut pre = vec![BaseField::from(mi as u32), BaseField::from(ni), BaseField::from(real), f(base)];
                pre.extend(inside.iter().map(|&b| BaseField::from((b && real == 1) as u32)));
                // the tuples of the row: its nine reads of the input (at base + offset, whatever is there), of the weights, its accumulator
                let mut interface: Vec<SecureField> = (0..9).map(|kk| oracle.lookups.tensor.combine(&[BaseField::from(tag_x(0)), f(base + spec.read(kk).0 as i64), BaseField::from(0u32), f(xs[kk])])).collect();
                interface.extend((0..9).map(|kk| oracle.tensor(tag_w(0), kk as u32, ni, f(weights[kk]))));
                interface.push(oracle.tensor(tag_acc(0), mi as u32, ni, f(a)));
                oracle.accept(&kind, &pre, &[], &cols, &interface)
            };
            // the honest row: the positions inside are read once, those in the padding not at all
            let nums = row(&honest, 1).expect("COMPLETENESS: the honest row of a padded convolution");
            for t in 0..9 {
                assert_eq!(field_int(nums[t]), Some(inside[t] as i64), "row {mi}: position {t} of the window (inside: {})", inside[t]);
                assert_eq!(field_int(nums[9 + t]), Some(1), "the weights are read by every row");
            }
            assert_eq!(field_int(nums[18]), Some(-1));
            accepted += 1;
            // a padding ROW (not a real one) reads nothing
            let nums = row(&[0; 9], 0).expect("a padding row");
            assert!(nums.iter().all(|&n| field_int(n) == Some(0)));
            // a position in the padding with another value than 0 (the accumulator is the dot product of what the row holds)
            for t in (0..9).filter(|&t| !inside[t]) {
                for v in [1i64, -1, 127, P - 1] {
                    let mut xs = honest.clone();
                    xs[t] = v;
                    assert!(row(&xs, 1).is_none(), "SOUNDNESS: row {mi}: the padding at position {t} holds {v}");
                    refused += 1;
                }
            }
            // a non-zero value in a padding row
            let mut xs = vec![0i64; 9];
            xs[4] = 1;
            assert!(row(&xs, 0).is_none(), "SOUNDNESS: a padding row holds a value");
        }
    }
    println!("padded convolution rows: {accepted} honest rows accepted, {refused} rows with a value in the padding refused");
    assert!(refused > 100);
}
