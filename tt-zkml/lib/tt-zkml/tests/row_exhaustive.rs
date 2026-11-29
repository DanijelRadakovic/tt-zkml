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

use tt_zkml::air::kind::{ActUse, QCols, RqCols, SmCols, act_table_id, tag_acc, tag_fhit, tag_hit, tag_pre, tag_w, tag_x};
use tt_zkml::air::spec::{Activation, LayerSpec, Mode, activate};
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
        let range = (0..=254u32).map(|v| (lookups.range.combine(&[BaseField::from(v)]), v)).collect();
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
        let eval = NetEval { kind: kind.clone(), lookups: self.lookups.clone() }.evaluate(eval);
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
fn put(cols: &mut [BaseField], idx: &[usize], value: BaseField) {
    if let Some(l) = limbs(value, idx.len()) {
        for (&i, l) in idx.iter().zip(l) {
            cols[i] = l;
        }
    }
}

/// A deviation from the forced value of one derived column: the prover writes another value there (and everything that depends on it follows the
/// written value). With every constraint in place the real code rejects all of these unless the row is a valid one anyway.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Dev {
    None,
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
fn requant_row(spec: &LayerSpec, c: &RqCols, acc: i64, out: i64, p: u32, e: u32, hp: u32, hn: u32, dev: Dev) -> Option<Vec<BaseField>> {
    let mut cols = vec![BaseField::from(0u32); c.total];
    cols[c.acc] = f(acc);
    cols[c.out] = f(out);
    if spec.mode() == Mode::Zero {
        return Some(cols);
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
        Mode::Left(ko) => cols[c.left_scaled.unwrap()] = if let Dev::Sa(v) = dev { f(v) } else { f(acc) * f(1 << ko) },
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
            put(&mut cols, &r.u1_limbs, f(127 << s) - f(acc));
            put(&mut cols, &r.u2_limbs, f(127 << s) + f(acc));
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
    let kind = Kind::Requant { layer: 0, spec, consumers: 3, act: None };
    let c = RqCols::new(&spec);
    let (i, j) = (1u32, 2u32);
    let bound_ok = |acc: i64| match spec.mode() {
        Mode::Zero => acc == 0,
        Mode::Left(ko) => acc.abs() << ko <= 127,
        Mode::Right(s) => acc.abs() <= 127 << s,
    };
    let t = spec.hit_threshold() as i64;
    // An accumulator is a field element; the integer it stands for is its signed representative (the matmul pins it to an integer below 2^28 in
    // magnitude). Values given as other representatives are the same rows.
    let mut accs: Vec<i64> = accs.iter().map(|&a| { let r = a.rem_euclid(P); if r > P / 2 { r - P } else { r } }).collect();
    accs.sort();
    accs.dedup();
    let accs = &accs[..];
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
                  let devs: Vec<Dev> = if deviations {
                      vec![Dev::None, Dev::Ap(acc), Dev::Ap(0), Dev::Ap(-acc), Dev::Ap(acc.abs()), Dev::Sa(0), Dev::Sa(out), Dev::Half(0), Dev::Half((out - 1) / 2), Dev::Half(out)]
                  } else {
                      vec![Dev::None]
                  };
                  for dev in devs {
                    let Some(cols) = requant_row(&spec, &c, acc, out, p, e, hp, hn, dev) else { continue };
                    count.candidates += 1;
                    let mut interface = vec![oracle.tensor(tag_acc(0), i, j, f(acc)), oracle.tensor(tag_x(1), i, j, f(out))];
                    if c.hit.is_some() {
                        interface.push(oracle.tensor(tag_hit(0), 0, 0, f(0)));
                    }
                    let Some(nums) = oracle.accept(&kind, &pre, &[], &cols, &interface) else { continue };
                    count.accepted += 1;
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
    LayerSpec { m: 2, k: 2, n: 4, act: relu.into(), ko, kw: 0, kx: 0 }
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
    let g = if let Dev::G(v) = dev { f(v) } else { f(127) - qa };
    cols[n.g] = g;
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
        put(&mut cols, &n.hv, f(2 * m) - f(127) * p2 - one);
    }
    Some(cols)
}

/// `round_half_even(m / 2^raw)` and whether `m / 2^raw <= 127`, exactly.
fn reference(m: i64, raw: i64) -> (i64, bool) {
    if raw >= 40 {
        return (0, true);
    }
    let (m, unit) = (m as i128, 1i128 << raw);
    let (q, rem) = (m / unit, m % unit);
    let rounded = if 2 * rem > unit || (2 * rem == unit && q % 2 == 1) { q + 1 } else { q };
    (rounded as i64, m <= 127 * unit)
}

/// Checks every tensor row over the given raw shifts. `dense`: many significands around every rounding boundary; `deviations`: also rows in which one
/// derived column is written with another value.
fn check_tensor(oracle: &Oracle, which: Which, raws: &[i64], dense: bool, deviations: bool, count: &mut Count) {
    let kexp = 3;
    let tid = if which == Which::W { 1 } else { 0 };
    let layer_spec = LayerSpec { m: 2, k: 2, n: 4, act: Activation::None, ko: -5, kw: kexp, kx: 0 };
    let kind = Kind::Tensor { layer: 0, which, spec: layer_spec, kexp, tid };
    let c = QCols::new(kexp);
    let (i, j) = (1u32, 3u32);
    let qs: Vec<i64> = (-130..=130).collect();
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
                let quotients: &[i64] = if dense { &[0, 1, 2, 3, 31, 32, 33, 63, 64, 65, 126, 127, 128, 129, 191, 192, 254, 255] } else { &[0, 1, 2, 63, 64, 126, 127, 128] };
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
                let (true_qa, fits) = if raw >= 1 { reference(m, raw) } else { (0, false) };
                for sign in [0u32, 1] {
                    let honest_q = if sign == 1 { -true_qa } else { true_qa };
                    let supported = raw >= 1 && fits;
                    let mut honest_accepted = false;
                    for &q in &qs {
                        for flags in 0..16u32 {
                            let (cl, e, z, h) = (flags & 1, (flags >> 1) & 1, (flags >> 2) & 1, (flags >> 3) & 1);
                            let devs: Vec<Dev> = if deviations {
                                let sh = if cl == 1 { 25 } else { raw.clamp(1, 25) };
                                let true_r = m - true_qa * (1i64 << sh.min(24));
                                vec![
                                    Dev::None,
                                    Dev::Qa(true_qa), Dev::Qa(0), Dev::Qa(q.abs()), Dev::Qa(64), Dev::Qa(127),
                                    Dev::R(0), Dev::R(true_r), Dev::R(1 << (sh - 1)), Dev::R(-1),
                                    Dev::G(0), Dev::G(1), Dev::G(127 - q.abs()),
                                    Dev::Diff(0), Dev::Hs(0), Dev::Half(0), Dev::Half(q.abs() / 2), Dev::Ginv(0), Dev::Ginv(1),
                                    Dev::Shift(1), Dev::Shift(17), Dev::Shift(24), Dev::Shift(25), Dev::P2(1), Dev::P2(1 << 24),
                                    // the committed model says something else than the row (weights only)
                                    Dev::ModelS(1 - sign as i64), Dev::ModelM(m + 1), Dev::ModelM(0), Dev::ModelE(ep + 1), Dev::ModelE(1),
                                ]
                            } else {
                                vec![Dev::None]
                            };
                            for dev in devs {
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
                                assert!(fits, "SOUNDNESS: a float above 127 after scaling is accepted: {ctx}");
                                assert_eq!(q, honest_q, "SOUNDNESS: a value that is not the quantization of the float is accepted: {ctx}");
                                assert!(hit == 0 || hit == 1, "SOUNDNESS: one row counts {hit} times: {ctx}");
                                if hit == 1 {
                                    // the scaler would not fit one step larger: 2 * |v| * 2^k > 127
                                    assert!(raw <= 20 && 2 * (m as i128) > 127 * (1i128 << raw), "SOUNDNESS: a small float counts as the largest: {ctx}");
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
    let layer_spec = LayerSpec { m: 2, k: 2, n: 4, act: Activation::None, ko: -5, kw: kexp, kx: 0 };
    let (i, j) = (1u32, 3u32);
    // the all-zero mode: only a zero float with q = 0
    let kind = Kind::Tensor { layer: 0, which: Which::W, spec: LayerSpec { kw: 127, ..layer_spec }, kexp: 127, tid };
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
    let layer_spec = LayerSpec { m: 2, k: 2, n: 4, act: Activation::None, ko: -5, kw: kexp, kx: 0 };
    let kind = Kind::Tensor { layer: 0, which: Which::W, spec: layer_spec, kexp, tid: 1 };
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
// Requantization rows with a table activation

/// A requantization row with a table activation has one more column, `act`, and one more lookup: `(table, exponent index, out, act)` must be a row of
/// the activation table component (which holds the tables of every exponent). For every accumulator, every requantized value `out` around the honest
/// one and at the edges of the int8 range, and EVERY value of `act` in `-130 ..= 130`, an accepted row must have `act = T[out]` for the table of the
/// layer's exponent (not of another exponent, not of another activation), `out` must still be the requantization, and the value the row yields to the
/// next layer must be `act`, not `out`. Padding rows are looked up too: they are accepted only with a table row.
#[test]
fn requantization_rows_with_a_table_activation() {
    let oracle = Oracle::new();
    let mut count = Count::default();
    let acts = [Activation::Sigmoid, Activation::Tanh, Activation::Swish, Activation::Gelu, Activation::LeakyRelu(0.3)];
    for act in acts {
        let n_tables = act.n_tables();
        let eidxs: Vec<usize> = if n_tables == 1 { vec![0] } else if full() { (0..n_tables).collect() } else { vec![0, 5, 6, n_tables - 1] };
        for &eidx in &eidxs {
            for ko in if full() { vec![-4i32, -1, 0, 2, 127] } else { vec![-4i32, 0, 127] } {
                let spec = LayerSpec { m: 2, k: 2, n: 4, act, ko, kw: 0, kx: 0 };
                let aid = act_table_id(&act, 0);
                let kind = Kind::Requant { layer: 0, spec, consumers: 3, act: Some(ActUse { aid, eidx: eidx as u32 }) };
                let c = RqCols::new(&spec);
                let act_col = c.act.expect("a table activation has its column");
                let table = act.table(eidx).unwrap();
                // every row of the table component of this activation: all exponents
                *oracle.act.borrow_mut() = (0..n_tables)
                    .flat_map(|e| {
                        let t = act.table(e).unwrap();
                        (-127i64..=127).map(move |r| (e, r, t[(r + 127) as usize] as i64)).collect::<Vec<_>>()
                    })
                    .map(|(e, r, v)| oracle.lookups.act.combine(&[BaseField::from(aid), BaseField::from(e as u32), f(r), f(v)]))
                    .collect();
                let (i, j) = (1u32, 2u32);
                let bound: i64 = match spec.mode() {
                    Mode::Zero => 0,
                    Mode::Left(k) => 127 >> k,
                    Mode::Right(s) => 127 << s,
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
                        let mut outs: Vec<i64> = vec![-128, -127, -126, -1, 0, 1, 126, 127, 128];
                        if let Some(h) = honest {
                            outs.extend(h - 2..=h + 2);
                        }
                        outs.sort();
                        outs.dedup();
                        let mut honest_accepted = false;
                        for &out in &outs {
                            for value in -130i64..=130 {
                                for &(e, hp, hn) in &flags {
                                    let Some(mut cols) = requant_row(&spec, &c, acc, out, 0, e, hp, hn, Dev::None) else { continue };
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
                                    assert!((-127..=127).contains(&out), "SOUNDNESS: a requantized value outside the int8 range is accepted: {ctx}");
                                    assert_eq!(value, table[(out + 127) as usize] as i64, "SOUNDNESS: an output that is not the table entry of the layer's exponent is accepted: {ctx}");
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
    println!("requantization rows with a table activation: {} candidates, {} accepted", count.candidates, count.accepted);
    assert!(count.accepted > 1000);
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
            let spec = LayerSpec { m: 3, k: 2, n, act: Activation::Softmax, ko: -3, kw: 0, kx: 0 };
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
            let spec = LayerSpec { m: 3, k: 2, n, act: Activation::Softmax, ko: -3, kw: 0, kx: 0 };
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
        let spec = LayerSpec { m: 3, k: 2, n, act: Activation::Softmax, ko: -3, kw: 0, kx: 0 };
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
