//! The trace generation: the CPU turns the witness (int8 tensors and int32 accumulators) into M31 columns, and builds the LogUp interaction columns.

use itertools::Itertools;
use rayon::prelude::*;
use stwo::core::ColumnVec;
use stwo::core::fields::m31::BaseField;
use stwo::core::fields::qm31::SecureField;
use stwo::core::poly::circle::CanonicCoset;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::simd::m31::{LOG_N_LANES, PackedBaseField};
use stwo::prover::backend::simd::qm31::PackedSecureField;
use stwo::prover::backend::Column;
use stwo::prover::poly::BitReversedOrder;
use stwo::prover::poly::circle::CircleEvaluation;
use stwo_constraint_framework::LogupTraceGenerator;

use super::act::table_len;
use super::kind::{BIG_TOP_MAX, BIG_TOP_WEIGHT, HIT_MAX_SHIFT, Kind, Lookups, Num, POW2_MAX_SHIFT, POW2_ROWS, QCols, RqCols, SmCols, Src, TABLE_MAX, TABLE_ROWS, Use, Which, layout};
use super::spec::Activation;
use super::spec::{ACC_LIMBS, LIMB_BASE, LayerSpec, Mode};
use crate::witness::{NetworkWitness, WitnessError, float_parts, shift_of};

#[cfg(any(test, feature = "forgery"))]
thread_local! {
    /// Test hook: a malicious prover rewrites the columns of a component before the multiplicities of the range tables are counted.
    pub static HOOK: std::cell::RefCell<Option<Box<dyn Fn(&Kind, &mut Vec<BaseColumn>)>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(any(test, feature = "forgery"))]
thread_local! {
    /// Test hook: a malicious committer rewrites the CONSTANT columns of a component of a certificate (a verifier knows their
    /// commitment from the shapes, and must refuse another one).
    pub static CERTIFICATE_CONSTANTS_HOOK: std::cell::RefCell<Option<Box<dyn Fn(&Kind, &mut Vec<BaseColumn>)>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(any(test, feature = "forgery"))]
thread_local! {
    /// Test hook: a malicious prover rewrites the values it claims for the randomized product check (the honest ones are given).
    pub static CLAIMS_HOOK: std::cell::RefCell<Option<Box<dyn Fn(&NetworkTrace, &super::kind::Rand, &mut Vec<Vec<SecureField>>)>>> = const { std::cell::RefCell::new(None) };
}

/// For the tests of a malicious prover: claims for `layer` that satisfy the product check of EVERY row of its `Dot` component as
/// the trace holds it (whatever its accumulators are), found by solving the rows' equations for the claims; `None` if there are
/// none. An attacker's best claims: they make the proof go through, and only the lookups that tie them to the weights can refuse it.
#[cfg(any(test, feature = "forgery"))]
pub fn fit_claims(t: &NetworkTrace, rand: &super::kind::Rand, layer: usize, honest: &[SecureField]) -> Option<Vec<SecureField>> {
    use num_traits::{One, Zero};
    use stwo::core::fields::FieldExpOps;
    let c = t.components.iter().find(|c| matches!(&c.kind, Kind::Dot { layer: l, .. } if *l == layer))?;
    let Kind::Dot { spec, .. } = &c.kind else { unreachable!() };
    let (k, n) = (spec.k, spec.n);
    let unknowns = k + spec.bias as usize;
    // row r: sum_t x[r][t] * delta_t (+ delta_beta) = sum_j c_j d[r][j] - (sum_t x[r][t] u_t + beta)
    let mut rows: Vec<Vec<SecureField>> = (0..spec.m)
        .map(|r| {
            let mut row: Vec<SecureField> = (0..k).map(|t| c.base[t].at(r).into()).collect();
            if spec.bias {
                row.push(SecureField::one());
            }
            let lhs: SecureField = row.iter().zip(honest).map(|(a, u)| *a * *u).sum();
            let rhs: SecureField = (0..n).map(|j| rand.c[j] * c.base[k + j].at(r)).sum();
            row.push(rhs - lhs);
            row
        })
        .collect();
    let mut pivot_of = Vec::new();
    let mut at = 0;
    // (the bias first: a change that is the same in every row is then put on `beta` alone, the claim with the fewest ties)
    for col in (k..unknowns).chain(0..k) {
        let Some(p) = (at..rows.len()).find(|&r| !rows[r][col].is_zero()) else { continue };
        rows.swap(at, p);
        let inv = rows[at][col].inverse();
        rows[at].iter_mut().for_each(|v| *v *= inv);
        for r in 0..rows.len() {
            if r != at && !rows[r][col].is_zero() {
                let f = rows[r][col];
                let pivot = rows[at].clone();
                rows[r].iter_mut().zip(&pivot).for_each(|(v, p)| *v -= f * *p);
            }
        }
        pivot_of.push(col);
        at += 1;
        if at == rows.len() {
            break;
        }
    }
    if rows[at..].iter().any(|r| !r[unknowns].is_zero()) {
        return None; // (a row that no claims satisfy)
    }
    let mut claims = honest.to_vec();
    for (r, &col) in pivot_of.iter().enumerate() {
        claims[col] += rows[r][unknowns];
    }
    Some(claims)
}

type Eval = CircleEvaluation<SimdBackend, BaseField, BitReversedOrder>;

/// One component with its columns materialized.
pub struct BuiltComponent {
    pub kind: Kind,
    /// Constant columns of the statement (tree `CONSTANTS_TREE`).
    pub pre: Vec<BaseColumn>,
    /// Columns of the committed model (tree 0): the floats of the weights; empty for the other components.
    pub model: Vec<BaseColumn>,
    /// Trace columns.
    pub base: Vec<BaseColumn>,
    /// The range lookups of the components in front of this one (`kind::range_starts`).
    pub range_start: u64,
}

/// All the components of a network, in the order of their columns in the commitment trees.
pub struct NetworkTrace {
    pub components: Vec<BuiltComponent>,
}

fn column(rows: usize, values: impl IntoIterator<Item = BaseField>) -> BaseColumn {
    let mut v = values.into_iter().collect_vec();
    v.resize(rows, BaseField::from(0u32));
    v.into_iter().collect()
}

/// `n` limbs of `v`, each in the range table `0 ..= 254`: the base-128 digits of a value below `128^n`, and digits up to 254 from the top limb
/// down for a larger one, up to `254 * (128^n - 1) / 127` (the bound check of a wide requantization at the largest shift needs
/// `2 * 1023 * 2^18`, just below `2^29 - 2`: with digits up to 127 only, such an honest row had no witness, audit round 9, R9W-1).
fn limbs(v: u32, n: usize) -> Option<Vec<u32>> {
    let mut v = v as u64;
    let mut out = vec![0u32; n];
    for t in (0..n).rev() {
        let unit = (LIMB_BASE as u64).pow(t as u32);
        let d = (v / unit).min(2 * LIMB_BASE as u64 - 2);
        out[t] = d as u32;
        v -= d * unit;
    }
    (v == 0).then_some(out)
}

/// The columns a matmul row has for a skip connection with a negative shift, from the column of the added value on ([`super::kind::SrCols`]:
/// `ar`, then `a` and the witness of the rounding `ar = RNE(a / 2^shift)`). An activation outside `[-Q, Q]` has no row.
pub fn skip_round_row(spec: &LayerSpec, c: &super::kind::SrCols, shift: u32, row: usize, a: i32) -> Result<Vec<BaseField>, WitnessError> {
    let bad = |what: &str| WitnessError::Requant { row, what: format!("skip connection: {what}") };
    let q = spec.qmax() as i64;
    let s = shift.clamp(1, super::spec::MAX_SKIP_ROUND as u32);
    let ar = super::spec::skip_round(a, s) as i64;
    let (rem, h) = (a as i64 - (ar << s), 1i64 << (s - 1));
    let at = |col: usize| col - c.ar;
    let mut cols = vec![BaseField::from(0u32); 1 + super::kind::SrCols::EXTRA];
    cols[at(c.ar)] = BaseField::from(ar as i32);
    cols[at(c.a)] = BaseField::from(a);
    let mut put = |idx: &[usize; 2], v: i64| -> Result<(), WitnessError> {
        let l = u32::try_from(v).ok().and_then(|v| limbs(v, 2)).ok_or_else(|| bad("an added activation is outside the range of the activations"))?;
        (cols[at(idx[0])], cols[at(idx[1])]) = (BaseField::from(l[0]), BaseField::from(l[1]));
        Ok(())
    };
    put(&c.lo, ar + q)?;
    put(&c.hi, q - ar)?;
    let tie = rem.abs() == h;
    let hf = if tie { ar / 2 } else { 0 };
    put(&c.hp, hf + q)?;
    if !tie {
        put(&c.v1, h - 1 + rem)?;
        put(&c.v2, h - 1 - rem)?;
    }
    cols[at(c.e)] = BaseField::from(tie as u32);
    cols[at(c.hf)] = BaseField::from(hf as i32);
    Ok(cols)
}

/// The columns of the requantization component of one layer: `acc` and `out` are its row values (padding rows are `0, 0`).
pub fn requant_row(spec: &LayerSpec, c: &RqCols, row: usize, acc: i32, out: i32, hit: i32) -> Result<Vec<BaseField>, WitnessError> {
    requant_row_inner(spec, c, row, acc, out, hit, true)
}

/// The row of a malicious prover that does not bother about the bound `|acc| <= 127 * 2^s` (its limbs stay zero): for the audit regression tests.
#[cfg(any(test, feature = "forgery"))]
pub fn requant_row_unbounded(spec: &LayerSpec, c: &RqCols, row: usize, acc: i32, out: i32, hit: i32) -> Result<Vec<BaseField>, WitnessError> {
    requant_row_inner(spec, c, row, acc, out, hit, false)
}

fn requant_row_inner(spec: &LayerSpec, c: &RqCols, row: usize, acc: i32, out: i32, hit: i32, enforce_bound: bool) -> Result<Vec<BaseField>, WitnessError> {
    let bad = |what: &str| WitnessError::Requant { row, what: what.to_string() };
    let mut cols = vec![BaseField::from(0u32); c.total];
    cols[c.acc] = BaseField::from(acc);
    cols[c.out] = BaseField::from(out);
    if spec.mode() == Mode::Zero {
        return if acc == 0 && out == 0 { Ok(cols) } else { Err(bad("the layer is declared all-zero but has a non-zero value")) };
    }
    let put = |cols: &mut Vec<BaseField>, idx: &[usize], v: u32| -> Result<(), WitnessError> {
        let l = limbs(v, idx.len()).ok_or_else(|| bad("a value does not fit its limbs"))?;
        for (&i, x) in idx.iter().zip(l) {
            cols[i] = BaseField::from(x);
        }
        Ok(())
    };
    let a = if let Some(r) = &c.relu {
        let p = acc >= 0;
        cols[r.p] = BaseField::from(p as u32);
        let ap = if p { acc } else { 0 };
        cols[r.ap] = BaseField::from(ap);
        if !r.ap_limbs.is_empty() {
            // (a large shift has no limbs here: the sign bit of `RqBig` says both)
            put(&mut cols, &r.ap_limbs, ap as u32)?;
            put(&mut cols, &r.neg_limbs, if p { 0 } else { acc.unsigned_abs() })?;
        }
        ap
    } else {
        acc
    };
    let qmax = spec.qmax();
    // wide activations: the limbs of `v + qmax` and of `qmax - v` (see `Signed`)
    let put_signed = |cols: &mut Vec<BaseField>, s: &super::kind::Signed, v: i32| -> Result<(), WitnessError> {
        let lo = u32::try_from(v as i64 + qmax as i64).ok().and_then(|u| limbs(u, 2));
        let hi = u32::try_from(qmax as i64 - v as i64).ok().and_then(|u| limbs(u, 2));
        let (lo, hi) = lo.zip(hi).ok_or_else(|| bad("a value is outside the range of the wide activations"))?;
        for (&i, x) in s.lo.iter().chain(&s.hi).zip(lo.into_iter().chain(hi)) {
            cols[i] = BaseField::from(x);
        }
        Ok(())
    };
    if let Some(w) = &c.wide {
        put_signed(&mut cols, &w.out, out)?;
        if let Some(h) = &w.half {
            // (no tie: half = 0; a tie sets it below and writes these limbs again)
            for (&i, x) in h.iter().zip(limbs((qmax / 2) as u32, 2).unwrap()) {
                cols[i] = BaseField::from(x);
            }
        }
    }
    match spec.mode() {
        Mode::Left(ko) => {
            if acc.abs() > qmax {
                return Err(bad("|acc| exceeds the largest activation with a left shift"));
            }
            if (a as i64) << ko != out as i64 {
                return Err(bad("out != acc * 2^ko"));
            }
            let scaled = acc << ko;
            if scaled.abs() > qmax {
                return Err(bad("|acc| * 2^ko exceeds the largest activation"));
            }
            cols[c.left_scaled.unwrap()] = BaseField::from(scaled);
            if let Some((wa, ws)) = c.wide.as_ref().and_then(|w| w.left.as_ref()) {
                put_signed(&mut cols, wa, acc)?;
                put_signed(&mut cols, ws, scaled)?;
            }
        }
        Mode::Right(sh) => {
            let r = c.right.as_ref().unwrap();
            let h = 1i64 << (sh - 1);
            let rem = a as i64 - ((out as i64) << sh);
            if rem.abs() > h {
                return Err(bad("the output is not the rounded quotient"));
            }
            let bound = (qmax as i64) << sh;
            if let Some(b) = &r.big {
                // a large shift: the sign and the magnitude of the accumulator (five limbs, the top one 0, 1 or 2), and `bound - magnitude`
                let m = acc.unsigned_abs();
                cols[b.sg] = BaseField::from((acc < 0) as u32);
                let put_big = |cols: &mut Vec<BaseField>, idx: &[usize], v: u32| -> Result<(), WitnessError> {
                    let top = (v / BIG_TOP_WEIGHT).min(BIG_TOP_MAX);
                    cols[idx[ACC_LIMBS]] = BaseField::from(top);
                    put(cols, &idx[..ACC_LIMBS], v - top * BIG_TOP_WEIGHT)
                };
                put_big(&mut cols, &b.m, m)?;
                if enforce_bound {
                    put_big(&mut cols, &b.d, u32::try_from(bound - m as i64).map_err(|_| bad("an accumulator exceeds 127 * 2^s"))?)?;
                }
            } else if enforce_bound {
                put(&mut cols, &r.u1_limbs, u32::try_from(bound - acc as i64).map_err(|_| bad("an accumulator exceeds 127 * 2^s"))?)?;
                put(&mut cols, &r.u2_limbs, u32::try_from(bound + acc as i64).map_err(|_| bad("an accumulator exceeds 127 * 2^s"))?)?;
            }
            if rem.abs() == h {
                if out % 2 != 0 {
                    return Err(bad("a tie is not rounded to even"));
                }
                cols[r.e] = BaseField::from(1u32);
                cols[r.half] = BaseField::from(out / 2);
                if let Some(hl) = c.wide.as_ref().and_then(|w| w.half.as_ref()) {
                    let l = u32::try_from((out / 2) as i64 + (qmax / 2) as i64).ok().and_then(|u| limbs(u, 2)).ok_or_else(|| bad("the half of a tie is out of range"))?;
                    for (&i, x) in hl.iter().zip(l) {
                        cols[i] = BaseField::from(x);
                    }
                }
            } else {
                put(&mut cols, &r.v1_limbs, (h - 1 + rem) as u32)?;
                put(&mut cols, &r.v2_limbs, (h - 1 - rem) as u32)?;
            }
        }
        Mode::Zero => unreachable!(),
    }
    let h = c.hit.as_ref().unwrap();
    if hit != 0 {
        cols[if hit > 0 { h.hp } else { h.hn }] = BaseField::from(1u32);
        let t = spec.hit_threshold() as i64;
        let v = if hit > 0 { acc as i64 - t } else { -(acc as i64) - t };
        if v < 0 {
            return Err(bad("the largest accumulator is below its threshold"));
        }
        put(&mut cols, &h.limbs, v as u32)?;
    }
    Ok(cols)
}

/// The columns of an output row ([`super::kind::OutCols`]): the integer output `o` and the float `o * 2^-eout` it stands for. `None`
/// for an integer of more bits than the activations have.
pub fn output_row(c: &super::kind::OutCols, eout: i32, o: i32) -> Option<Vec<BaseField>> {
    let bits = c.z.len() - 1;
    let a = o.unsigned_abs();
    let k = (32 - a.leading_zeros()) as usize; // the number of bits of the magnitude (0 for a zero)
    if k > bits {
        return None;
    }
    let mut cols = vec![BaseField::from(0u32); c.total];
    cols[c.o] = BaseField::from(o);
    cols[c.sg] = BaseField::from((o < 0) as u32);
    cols[c.a] = BaseField::from(a);
    cols[c.z[k]] = BaseField::from(1u32);
    if k == 0 {
        cols[c.ep] = BaseField::from(1u32);
        return Some(cols);
    }
    cols[c.m] = BaseField::from(a << (24 - k));
    cols[c.ep] = BaseField::from(126 + k as i32 - eout);
    for (idx, v) in [(&c.u1, a - (1 << (k - 1))), (&c.u2, (1u32 << k) - 1 - a)] {
        for (&i, x) in idx.iter().zip(limbs(v, 2)?) {
            cols[i] = BaseField::from(x);
        }
    }
    Some(cols)
}

/// The columns of one row of a bias component ([`super::kind::BCols`]): the float `(s, m, e')` of the bias, its quantization `q` at the
/// exponent `kexp` of the accumulator, and the witness of the rounding. An error if `q` is not that quantization or a value has no limbs.
pub fn bias_row(kexp: i32, b: &super::kind::BCols, row: usize, parts: (u32, u32, u32), q: i32) -> Result<Vec<BaseField>, WitnessError> {
    let bad = |what: &str| WitnessError::Requant { row, what: format!("bias quantization: {what}") };
    let (sign, m, ep) = parts;
    let mut cols = vec![BaseField::from(0u32); b.total];
    let put = |cols: &mut Vec<BaseField>, idx: &[usize], v: i64| -> Result<(), WitnessError> {
        let l = u32::try_from(v).ok().and_then(|v| limbs(v, idx.len())).ok_or_else(|| bad("a value does not fit its limbs"))?;
        for (&i, x) in idx.iter().zip(l) {
            cols[i] = BaseField::from(x);
        }
        Ok(())
    };
    let raw = 150 - ep as i64 - kexp as i64;
    if raw < 1 {
        return Err(bad("the bias is too large for the exponent of the accumulator (it would be shifted left)"));
    }
    let clamp = raw > 24;
    let sh = if clamp { POW2_MAX_SHIFT as i64 } else { raw };
    let qa = q.unsigned_abs() as i64;
    if (q < 0) != (sign == 1 && qa != 0) || (clamp && qa != 0) {
        return Err(bad("the sign or a float that rounds to zero"));
    }
    let r = m as i64 - (qa << sh);
    let half = 1i64 << (sh - 1);
    let tie = r.abs() == half;
    if r.abs() > half || (tie && qa % 2 != 0) {
        return Err(bad("the value is not the float rounded to nearest, ties to even"));
    }
    cols[b.q] = BaseField::from(q);
    cols[b.s] = BaseField::from(sign);
    cols[b.m] = BaseField::from(m);
    cols[b.ep] = BaseField::from(ep);
    cols[b.qa] = BaseField::from(qa as u32);
    cols[b.p2] = BaseField::from(1u32 << sh);
    cols[b.sh] = BaseField::from(sh as u32);
    cols[b.c] = BaseField::from(clamp as u32);
    cols[b.diff] = BaseField::from(u32::try_from(if clamp { raw - 25 } else { 24 - raw }).map_err(|_| bad("the shift is out of range"))?);
    cols[b.r] = BaseField::from(r as i32);
    cols[b.e] = BaseField::from(tie as u32);
    cols[b.sh2] = BaseField::from((26 - sh) as u32);
    cols[b.n2] = BaseField::from(1u32 << (26 - sh));
    put(&mut cols, &b.ml, m as i64)?;
    put(&mut cols, &b.qal, qa)?;
    put(&mut cols, &b.nowrap, (1i64 << (26 - sh)) - 1 - qa)?;
    put(&mut cols, &b.top, super::kind::BIAS_QMAX as i64 - qa).map_err(|_| bad("the quantized bias is 2^23 or more in magnitude"))?;
    if tie {
        put(&mut cols, &b.half, qa / 2)?;
    } else {
        put(&mut cols, &b.v1, half - 1 + r)?;
        put(&mut cols, &b.v2, half - 1 - r)?;
    }
    if u32::try_from(raw - if clamp { 25 } else { 0 }).is_err() || (clamp && raw - 25 > 254) {
        return Err(bad("the shift is out of range"));
    }
    Ok(cols)
}

/// The columns of one element of a float tensor: the float `(s, m, e')` (public), its quantization `q` and the witness of the rounding.
/// `hit`: this element is the one that justifies the scaler (`2m > 127 * 2^sh`; `1023 * 2^sh` for the input of a network with wide
/// activations, which is what `c` then has the columns of).
pub fn quant_row(kexp: i32, c: &QCols, row: usize, parts: (u32, u32, u32), q: i32, hit: bool) -> Result<Vec<BaseField>, WitnessError> {
    let bad = |what: &str| WitnessError::Requant { row, what: format!("float quantization: {what}") };
    let (sign, m, ep) = parts;
    let mut cols = vec![BaseField::from(0u32); c.total];
    cols[c.q] = BaseField::from(q);
    cols[c.s] = BaseField::from(sign);
    cols[c.m] = BaseField::from(m);
    cols[c.ep] = BaseField::from(ep);
    let Some(n) = &c.nz else {
        return if m == 0 && q == 0 { Ok(cols) } else { Err(bad("the tensor is declared all-zero")) };
    };
    let put = |cols: &mut Vec<BaseField>, idx: &[usize], v: i64| -> Result<(), WitnessError> {
        let l = u32::try_from(v).ok().and_then(|v| limbs(v, idx.len())).ok_or_else(|| bad("a value does not fit its limbs"))?;
        for (&i, x) in idx.iter().zip(l) {
            cols[i] = BaseField::from(x);
        }
        Ok(())
    };
    let raw = shift_of(ep, kexp) as i64;
    if raw < 1 {
        return Err(bad("the quantization shift is below 1"));
    }
    // a tiny float (raw shift >= 25) quantizes to 0: sh = 25 then, and the constraints force qa = 0
    let clamped = raw >= POW2_MAX_SHIFT as i64;
    let sh = if clamped { POW2_MAX_SHIFT as i64 } else { raw };
    let p2 = 1i64 << sh;
    let half = p2 / 2;
    let m = m as i64;
    let qa = (m + half - 1 + ((m >> sh) & 1)) >> sh;
    let rem = m - qa * p2;
    let qmax: i64 = if n.wide.is_some() { (1 << super::spec::BITS_WIDE) - 1 } else { 127 };
    if qa > qmax || (qa == qmax && rem > 0) {
        return Err(bad("the scaled float exceeds the largest quantized value"));
    }
    if q != if sign == 1 { -(qa as i32) } else { qa as i32 } {
        return Err(bad("q is not the quantization of the float"));
    }
    put(&mut cols, &n.ml, m)?;
    cols[n.qa] = BaseField::from(qa as u32);
    cols[n.p2] = BaseField::from(p2 as u32);
    cols[n.sh] = BaseField::from(sh as u32);
    cols[n.r] = BaseField::from(rem as i32);
    let diff = if clamped { raw - POW2_MAX_SHIFT as i64 } else { POW2_MAX_SHIFT as i64 - 1 - raw };
    if !(0..=254).contains(&diff) {
        return Err(bad("the quantization shift is out of the range the constraints support"));
    }
    cols[n.diff] = BaseField::from(diff as u32);
    if clamped {
        cols[n.c] = BaseField::from(1u32);
    }
    if rem.abs() == half {
        cols[n.e] = BaseField::from(1u32);
        cols[n.half] = BaseField::from((qa / 2) as u32);
    } else {
        put(&mut cols, &n.v1, half - 1 + rem)?;
        put(&mut cols, &n.v2, half - 1 - rem)?;
    }
    let g = qmax - qa;
    cols[n.g] = BaseField::from(g as u32);
    if let Some(w) = &n.wide {
        let pair = |cols: &mut Vec<BaseField>, idx: &[usize; 2], v: i64| {
            for (&i, x) in idx.iter().zip(limbs(v as u32, 2).expect("at most 1023")) {
                cols[i] = BaseField::from(x);
            }
        };
        pair(&mut cols, &w.qa, qa);
        pair(&mut cols, &w.g, g);
        pair(&mut cols, &w.half, if rem.abs() == half { qa / 2 } else { 0 });
        // qa * 2^sh below the modulus: n2 = 2^(26 - sh) and the limbs of 32 n2 - 1 - qa
        let sh2 = 26 - sh;
        cols[w.sh2] = BaseField::from(sh2 as u32);
        cols[w.n2] = BaseField::from(1u32 << sh2);
        put(&mut cols, &w.nowrap, 32 * (1i64 << sh2) - 1 - qa)?;
    }
    if g == 0 {
        cols[n.z] = BaseField::from(1u32);
        put(&mut cols, &n.rn, -rem)?;
    } else {
        cols[n.ginv] = BaseField::from(g as u32).inverse();
    }
    if hit {
        if sh > HIT_MAX_SHIFT || 2 * m <= qmax * p2 {
            return Err(bad("this element does not justify the scaler"));
        }
        cols[n.h] = BaseField::from(1u32);
        cols[n.hs] = BaseField::from((HIT_MAX_SHIFT - sh) as u32);
        put(&mut cols, &n.hv, 2 * m - qmax * p2 - 1)?;
    }
    Ok(cols)
}

/// The columns of one row of a softmax component for the requantized values `r` of a row of the batch (`None` if one is outside the int8 range).
/// `outs`: the outputs to write (a forged witness may hold others than the softmax of `r`; the remainders then belong to the written outputs as far
/// as they can); `None` writes the honest ones.
pub fn softmax_columns(c: &SmCols, eidx: usize, r: &[i32], outs: Option<&[i32]>) -> Option<Vec<BaseField>> {
    // (the columns say which softmax: `c.is_wide()` is the one of the 10-bit activations)
    let wide = c.is_wide();
    let qmax: i64 = if wide { 1023 } else { 127 };
    let t: &[u16] = if wide { super::act::wide_tables::SOFTMAX_TABLES.get(eidx)? } else { super::act::tables::SOFTMAX_TABLES.get(eidx)? };
    if r.len() > super::spec::MAX_SOFTMAX_FEATURES || r.iter().any(|v| !(-qmax..=qmax).contains(&(*v as i64))) {
        return None;
    }
    let mx = *r.iter().max()?;
    let e: Vec<i64> = r.iter().map(|&v| t[(mx - v) as usize] as i64).collect();
    let s: i64 = e.iter().sum();
    let first_max = r.iter().position(|&v| v == mx)?;
    let mut cols = vec![BaseField::from(0u32); c.total];
    cols[c.mx] = BaseField::from(mx);
    cols[c.s] = BaseField::from(s as u32);
    // the limbs of the sum (wide): S = S_low + 2^14 S_top
    let s_top = s >> 14;
    if let Some(sl) = &c.s_limbs {
        for (&i, x) in sl.iter().zip(limbs(s as u32, sl.len())?) {
            cols[i] = BaseField::from(x);
        }
    }
    let pair = |cols: &mut Vec<BaseField>, idx: &[usize; 2], v: i64| {
        if let Some(l) = u32::try_from(v).ok().and_then(|v| limbs(v, 2)) {
            for (&i, x) in idx.iter().zip(l) {
                cols[i] = BaseField::from(x);
            }
        }
    };
    for j in 0..r.len() {
        let f = c.feature(j);
        let q = (2 * (qmax + 1) * e[j] + s) / (2 * s);
        let honest = q.min(qmax);
        let out = outs.map_or(honest, |o| o[j] as i64);
        // the quotient the written output stands for: out + c, with c set if the honest quotient is 128 (1024) and the output is its clamp
        let carry = (q == qmax + 1 && out == qmax) as i64;
        let rem = 2 * (qmax + 1) * e[j] + s - 2 * s * (out + carry);
        if let Some(w) = &f.wide {
            // limbs only where the values have them (a forged output leaves them zero)
            pair(&mut cols, &w.out, out);
            pair(&mut cols, &w.g, qmax - out);
            pair(&mut cols, &w.t, (out + carry) * s_top);
        }
        cols[f.r] = BaseField::from(r[j]);
        cols[f.d] = BaseField::from(mx - r[j]);
        cols[f.z] = BaseField::from((j == first_max) as u32);
        cols[f.e] = BaseField::from(e[j] as u32);
        cols[f.c] = BaseField::from(carry as u32);
        cols[f.out] = BaseField::from(out as i32);
        cols[f.g] = BaseField::from((qmax - out) as i32);
        // limbs only where the values are what the constraints need (a forged output leaves them zero: its row cannot satisfy the division)
        for (idx, v) in [(&f.rem, rem), (&f.rb, 2 * s - 1 - rem)] {
            if let Some(l) = u32::try_from(v).ok().and_then(|v| limbs(v, idx.len())) {
                for (&i, x) in idx.iter().zip(l) {
                    cols[i] = BaseField::from(x);
                }
            }
        }
    }
    Some(cols)
}

/// The first element that justifies the scaler `kexp` (`2m > qmax * 2^sh`, with a shift of at most 20).
fn first_hit(floats: &[f32], kexp: i32, qmax: i64) -> Option<usize> {
    floats.iter().position(|&v| {
        let (_, m, ep) = float_parts(v);
        let sh = shift_of(ep, kexp) as i64;
        (1..=HIT_MAX_SHIFT).contains(&sh) && 2 * m as i64 > qmax * (1i64 << sh)
    })
}

/// The columns of the committed model for one weight tensor: the sign, the significand and the biased exponent of every float (as the device sees
/// it), padded with the float `+0` (`(0, 0, 1)`). The model commitment is the Merkle root of these columns of all layers.
pub fn model_columns(floats: &[f32], rows: usize) -> Vec<BaseColumn> {
    let parts = |r: usize| if r < floats.len() { float_parts(floats[r]) } else { (0, 0, 1) };
    vec![
        column(rows, (0..rows).map(|r| BaseField::from(parts(r).0))),
        column(rows, (0..rows).map(|r| BaseField::from(parts(r).1))),
        column(rows, (0..rows).map(|r| BaseField::from(parts(r).2))),
    ]
}

/// The columns of the committed model for a weight tensor that is committed quantized, `slots` weights per row
/// ([`super::kind::qweight_slots`]): column `p` holds the integers of the weights `row * slots + p` (a negative one as the field
/// element `p - |q|`), and 0 where there is no weight.
pub fn quantized_columns(q: &[i32], slots: usize, rows: usize) -> Vec<BaseColumn> {
    (0..slots).map(|p| column(rows, (0..rows).map(|r| BaseField::from((q.get(r * slots + p).copied().unwrap_or(0) as i64).rem_euclid((1i64 << 31) - 1) as u32)))).collect()
}

/// The columns of the value a skip connection adds to the rows of layer `spec` (`skip`: the source and the shift `d`): the
/// activation of the source, or, for `d < 0`, its rounding and the columns that prove it ([`super::kind::SrCols`], `sc.ar` first).
fn skip_columns(w: &NetworkWitness, spec: &LayerSpec, sc: &super::kind::SrCols, skip: (i32, i32), rows: usize, checked: bool) -> Result<Vec<BaseColumn>, WitnessError> {
    let (src, d) = skip;
    let mut out = Vec::new();
    let a: &[i32] = if src < 0 { &w.q_x0 } else { w.out.get(src as usize).map_or(&[], |o| o.as_slice()) };
    if d >= 0 {
        out.push(column(rows, (0..spec.matmul_rows()).map(|r| BaseField::from(a.get(r).copied().unwrap_or(0)))));
    } else {
        // a negative shift: the row adds the rounded activation and proves the rounding (`SrCols`). Every row has
        // these columns, also a padding row (the rounding of 0: its limbs are not zero).
        let mut table = vec![Vec::with_capacity(rows); 1 + super::kind::SrCols::EXTRA];
        for r in 0..rows {
            let v = if r < spec.matmul_rows() { a.get(r).copied().unwrap_or(0) } else { 0 };
            let row = match skip_round_row(spec, sc, (-d) as u32, r, v) {
                Ok(row) => row,
                Err(e) if checked => return Err(e),
                // unchecked: the activation and its rounding as they are, the witness of the rounding left zero
                Err(_) => {
                    let mut row = vec![BaseField::from(0u32); 1 + super::kind::SrCols::EXTRA];
                    (row[0], row[sc.a - sc.ar]) = (BaseField::from(super::spec::skip_round(v, (-d) as u32)), BaseField::from(v));
                    row
                }
            };
            row.into_iter().enumerate().for_each(|(k, v)| table[k].push(v));
        }
        out.extend(table.into_iter().map(|col| column(rows, col)));
    }
    Ok(out)
}

/// The value the skip connection of a layer adds to accumulator `r`: `a * 2^d`, or the rounded `RNE(a / 2^-d)` for `d < 0`.
fn skip_term(w: &NetworkWitness, skip: (i32, i32), r: usize) -> i64 {
    let (src, d) = skip;
    let a: &[i32] = if src < 0 { &w.q_x0 } else { w.out.get(src as usize).map_or(&[], |o| o.as_slice()) };
    let v = a.get(r).copied().unwrap_or(0);
    if d >= 0 { (v as i64) << d } else { super::spec::skip_round(v, (-d) as u32) as i64 }
}

/// A value as a field element (a negative one is `p - |v|`).
fn felt(v: i64) -> BaseField {
    BaseField::from(v.rem_euclid((1i64 << 31) - 1) as u32)
}

impl BuiltComponent {
    fn new(kind: Kind, base: Vec<BaseColumn>, model: Vec<BaseColumn>) -> Self {
        let rows = 1usize << kind.log_size();
        let pre = kind.pre_cols().into_iter().map(|p| column(rows, p.values.into_iter().map(BaseField::from))).collect();
        Self { kind, pre, base, model, range_start: 0 }
    }

    pub fn model_evals(&self) -> Vec<Eval> {
        let domain = CanonicCoset::new(self.kind.log_size()).circle_domain();
        self.model.iter().map(|c| CircleEvaluation::new(domain, c.clone())).collect()
    }

    pub fn pre_evals(&self) -> Vec<Eval> {
        let domain = CanonicCoset::new(self.kind.log_size()).circle_domain();
        self.pre.iter().map(|c| CircleEvaluation::new(domain, c.clone())).collect()
    }

    pub fn base_evals(&self) -> ColumnVec<Eval> {
        let domain = CanonicCoset::new(self.kind.log_size()).circle_domain();
        self.base.iter().map(|c| CircleEvaluation::new(domain, c.clone())).collect()
    }
}

/// The floats (or integers) of a component of the weights of a layer: the whole tensor, or the rows of its chunk.
fn chunk_of<'a, T>(kind: &Kind, all: &'a [T]) -> &'a [T] {
    match kind {
        Kind::Tensor { spec, part: Some((_, first, features)), .. } => &all[(first * spec.n).min(all.len())..((first + features) * spec.n).min(all.len())],
        _ => all,
    }
}

/// The trace columns of the quantization of a float tensor (`Kind::Tensor`), or of the chunk of it the component is
/// (`part`): `floats` the whole tensor as the device sees it, `qs` its integers. Also: whether the component has the row
/// that justifies the exponent of the tensor (the first such float of the tensor; a chunk has it or another one does).
fn tensor_columns(kind: &Kind, floats: &[f32], qs: &[i32], rows: usize, checked: bool) -> Result<(Vec<BaseColumn>, bool), WitnessError> {
    let Kind::Tensor { layer, which, kexp, spec, part, .. } = kind else { unreachable!("the quantization of a tensor") };
    let c = kind.qcols(*kexp);
    let qmax = if c.nz.as_ref().is_some_and(|n| n.wide.is_some()) { (1i64 << super::spec::BITS_WIDE) - 1 } else { 127 };
    let hit_row = if c.nz.is_some() { first_hit(floats, *kexp, qmax) } else { None };
    if c.nz.is_some() && hit_row.is_none() && checked {
        return Err(WitnessError::ScalerExponent { what: format!("{which:?} tensor of layer {layer}"), expected: *kexp, found: *kexp });
    }
    // (the rows of the chunk, and the hit as one of its rows, if it is in the chunk)
    let first = part.map_or(0, |p| p.1 * spec.n);
    let (floats, qs) = (chunk_of(kind, floats), chunk_of(kind, qs));
    let hit_row = hit_row.and_then(|h| h.checked_sub(first)).filter(|&h| h < floats.len());
    // (blocks of rows in parallel; a block gives a piece of every column)
    const BLOCK: usize = 1 << 14;
    let blocks: Vec<Result<Vec<Vec<BaseField>>, WitnessError>> = (0..rows.div_ceil(BLOCK))
        .into_par_iter()
        .map(|b| {
            let range = b * BLOCK..((b + 1) * BLOCK).min(rows);
            let mut table = vec![Vec::with_capacity(range.len()); c.total];
            for r in range {
                let (parts, q) = if r < floats.len() { (float_parts(floats[r]), qs[r]) } else { ((0, 0, 1), 0) };
                match quant_row(*kexp, &c, r, parts, q, Some(r) == hit_row) {
                    Ok(row) => row.into_iter().enumerate().for_each(|(i, v)| table[i].push(v)),
                    Err(e) if checked => return Err(e),
                    Err(_) => {
                        // unchecked: keep the float and q, whatever the rest holds
                        let mut row = vec![BaseField::from(0u32); c.total];
                        row[c.q] = BaseField::from(q);
                        row[c.s] = BaseField::from(parts.0);
                        row[c.m] = BaseField::from(parts.1);
                        row[c.ep] = BaseField::from(parts.2);
                        row.into_iter().enumerate().for_each(|(i, v)| table[i].push(v));
                    }
                }
            }
            Ok(table)
        })
        .collect();
    let blocks = blocks.into_iter().collect::<Result<Vec<_>, _>>()?;
    let columns = (0..c.total).into_par_iter().map(|i| column(rows, blocks.iter().flat_map(|b| b[i].iter().copied()))).collect();
    Ok((columns, hit_row.is_some()))
}

/// The trace columns of one component (not a table) from the witness.
fn base_columns(w: &NetworkWitness, kind: &Kind, rows: usize, checked: bool) -> Result<Vec<BaseColumn>, WitnessError> {
    Ok(match kind {
            Kind::Matmul { layer, spec, skip } => {
                let (k, n) = (spec.k, spec.n);
                let (qx, qw, acc) = (w.x(*layer), &w.q_w[*layer], &w.acc[*layer]);
                let mut cols = Vec::with_capacity(2 * k + 3);
                for kk in 0..k {
                    // (the element of the input that the row reads as its feature kk: `[m, k]`, or by the geometry of the layer; a
                    // forged witness may be too short: zeros then)
                    cols.push(column(rows, (0..spec.matmul_rows()).map(|r| BaseField::from(qx.get(spec.read_index(r / n, r % n, kk)).copied().unwrap_or(0)))));
                }
                for kk in 0..k {
                    cols.push(column(rows, (0..spec.matmul_rows()).map(|r| BaseField::from(qw[kk * n + r % n]))));
                }
                cols.push(column(rows, acc.iter().map(|&a| BaseField::from(a))));
                // the bias of the row's column, and the activation its skip connection adds (a forged witness may lack them: zeros then)
                if spec.bias {
                    let bq = &w.b_q[*layer];
                    cols.push(column(rows, (0..spec.matmul_rows()).map(|r| BaseField::from(bq.get(r % n).copied().unwrap_or(0)))));
                }
                if let Some(skip) = skip {
                    cols.extend(skip_columns(w, spec, &super::kind::SrCols::of(spec), *skip, rows, checked)?);
                }
                cols
            }
            Kind::Dot { layer, spec, skip } => {
                // a row per output position: its k inputs, then its n dot products (with the bias; without the value a skip
                // connection adds, which `SkipAdd` adds)
                let (k, n) = (spec.k, spec.n);
                let (qx, acc) = (w.x(*layer), &w.acc[*layer]);
                let mut cols = Vec::with_capacity(k + n);
                for kk in 0..k {
                    cols.push(column(rows, (0..spec.m).map(|pos| BaseField::from(qx.get(spec.read_index(pos, 0, kk)).copied().unwrap_or(0)))));
                }
                for j in 0..n {
                    cols.push(column(rows, (0..spec.m).map(|pos| {
                        let r = pos * n + j;
                        felt(acc.get(r).copied().unwrap_or(0) as i64 - skip.map_or(0, |s| skip_term(w, s, r)))
                    })));
                }
                cols
            }
            Kind::WRows { layer, spec } => {
                let qw = &w.q_w[*layer];
                (0..spec.n).map(|j| column(rows, (0..spec.k).map(|t| BaseField::from(qw.get(t * spec.n + j).copied().unwrap_or(0))))).collect()
            }
            Kind::SkipAdd { layer, spec, skip } => {
                let acc = &w.acc[*layer];
                let mut cols = vec![
                    column(rows, (0..spec.matmul_rows()).map(|r| felt(acc.get(r).copied().unwrap_or(0) as i64 - skip_term(w, *skip, r)))),
                    column(rows, acc.iter().map(|&a| BaseField::from(a))),
                ];
                cols.extend(skip_columns(w, spec, &super::kind::SrCols::at(2), *skip, rows, checked)?);
                cols
            }
            Kind::Bias { layer, spec, kexp } => {
                let b = super::kind::BCols::new();
                let (floats, qs) = (&w.b_float[*layer], &w.b_q[*layer]);
                let mut table = vec![Vec::with_capacity(rows); b.total];
                for r in 0..rows {
                    // (a padding row is the float +0, which rounds to 0)
                    let (parts, q) = if r < spec.n { (floats.get(r).map_or((0, 0, 1), |v| float_parts(*v)), qs.get(r).copied().unwrap_or(0)) } else { ((0, 0, 1), 0) };
                    let row = match bias_row(*kexp, &b, r, parts, q) {
                        Ok(row) => row,
                        Err(e) if checked => return Err(e),
                        // unchecked: the values as they are, the witness of the rounding left zero
                        Err(_) => {
                            let mut row = vec![BaseField::from(0u32); b.total];
                            (row[b.q], row[b.s], row[b.m], row[b.ep]) = (BaseField::from(q), BaseField::from(parts.0), BaseField::from(parts.1), BaseField::from(parts.2));
                            row
                        }
                    };
                    row.into_iter().enumerate().for_each(|(k, v)| table[k].push(v));
                }
                table.into_iter().map(|col| column(rows, col)).collect()
            }
            Kind::Tensor { layer, which, .. } => {
                let (floats, qs) = match which {
                    Which::X => (&w.x0_float, &w.q_x0),
                    Which::W => (&w.w_float[*layer], &w.q_w[*layer]),
                };
                tensor_columns(kind, floats, qs, rows, checked)?.0
            }
            Kind::Requant { layer, spec, act, .. } => {
                let c = RqCols::new(spec);
                // With a table activation the component's `out` column is the requantized value and the output of the layer goes to the column
                // `act`; without, the output of the layer is the requantized value.
                let (acc, out) = (&w.acc[*layer], if c.act.is_some() || spec.act == Activation::Softmax { &w.pre[*layer] } else { &w.out[*layer] });
                // a padding row holds r = 0 and T[0] (every row is looked up in the table)
                let pad_act = act.and_then(|a| spec.act.table_bits(a.eidx as usize, spec.bits)).map_or(0, |t| t[spec.qmax() as usize]);
                let act_value = |r: usize| if r < acc.len() { w.out[*layer].get(r).copied().unwrap_or(0) } else { pad_act };
                let t = spec.hit_threshold();
                let hit_row = (spec.mode() != Mode::Zero).then(|| acc.iter().position(|a| a.unsigned_abs() >= t)).flatten();
                if spec.mode() != Mode::Zero && hit_row.is_none() && checked {
                    return Err(WitnessError::NoLargestAccumulator { layer: *layer });
                }
                let mut table = vec![Vec::with_capacity(rows); c.total];
                for r in 0..rows {
                    let (a, o) = if r < acc.len() { (acc[r], out[r]) } else { (0, 0) };
                    let hit = if Some(r) == hit_row { a.signum() } else { 0 };
                    let hit = if hit == 0 && Some(r) == hit_row { 1 } else { hit };
                    let mut row = match requant_row(spec, &c, r, a, o, hit) {
                        Ok(row) => row,
                        Err(e) if checked => return Err(e),
                        // unchecked: keep the row, whatever it holds
                        Err(_) => {
                            let mut row = vec![BaseField::from(0u32); c.total];
                            row[c.acc] = BaseField::from(a);
                            row[c.out] = BaseField::from(o);
                            row
                        }
                    };
                    if let Some(col) = c.act {
                        row[col] = BaseField::from(act_value(r));
                    }
                    row.into_iter().enumerate().for_each(|(i, v)| table[i].push(v));
                }
                table.into_iter().map(|col| column(rows, col)).collect()
            }
            Kind::Softmax { layer, spec, eidx, .. } => {
                let c = SmCols::of(spec);
                let n = spec.n;
                let (pre, out) = (&w.pre[*layer], &w.out[*layer]);
                let mut table = vec![Vec::with_capacity(rows); c.total];
                for i in 0..rows {
                    // a padding row is the softmax of a row of zeros
                    let r: Vec<i32> = (0..n).map(|j| if i < spec.m { pre.get(i * n + j).copied().unwrap_or(0) } else { 0 }).collect();
                    let outs: Option<Vec<i32>> = (i < spec.m).then(|| (0..n).map(|j| out.get(i * n + j).copied().unwrap_or(0)).collect());
                    match softmax_columns(&c, *eidx as usize, &r, outs.as_deref()) {
                        Some(row) => row.into_iter().enumerate().for_each(|(k, v)| table[k].push(v)),
                        None if checked => return Err(WitnessError::Requant { row: i, what: "softmax: a requantized value is outside the range of the activations".into() }),
                        // unchecked: the values as they are, the rest zero
                        None => {
                            let mut row = vec![BaseField::from(0u32); c.total];
                            for j in 0..n {
                                row[c.feature(j).r] = BaseField::from(r[j]);
                                row[c.feature(j).out] = BaseField::from(outs.as_ref().map_or(0, |o| o[j]));
                            }
                            row.into_iter().enumerate().for_each(|(k, v)| table[k].push(v));
                        }
                    }
                }
                table.into_iter().map(|col| column(rows, col)).collect()
            }
            Kind::MaxPool { layer, spec, .. } => {
                use super::kind::MpCols;
                let n = spec.n;
                let (x, out) = (w.x(*layer), w.out.get(*layer).map_or(&[][..], |o| o.as_slice()));
                let mut table = vec![Vec::with_capacity(rows); MpCols::TOTAL];
                for r in 0..rows {
                    let mut row = vec![BaseField::from(0u32); MpCols::TOTAL];
                    if r < spec.matmul_rows() {
                        // (a forged witness may be too short, or name another output: zeros, and limbs of zero, then)
                        let xs: Vec<i32> = (0..4).map(|kk| x.get(spec.read_index(r / n, r % n, kk)).copied().unwrap_or(0)).collect();
                        let o = out.get(r).copied().unwrap_or(0);
                        for (i, &v) in xs.iter().enumerate() {
                            row[MpCols::X + i] = BaseField::from(v);
                            if let Some(l) = u32::try_from(o as i64 - v as i64).ok().and_then(|d| limbs(d, 2)) {
                                row[MpCols::D + 2 * i] = BaseField::from(l[0]);
                                row[MpCols::D + 2 * i + 1] = BaseField::from(l[1]);
                            } else if checked {
                                return Err(WitnessError::Output { layer: *layer, index: r, expected: *xs.iter().max().unwrap(), found: o });
                            }
                        }
                        row[MpCols::O] = BaseField::from(o);
                        // the first input that is the output (an honest row has one)
                        match xs.iter().position(|&v| v == o) {
                            Some(i) => row[MpCols::S + i] = BaseField::from(1u32),
                            None if checked => return Err(WitnessError::Output { layer: *layer, index: r, expected: *xs.iter().max().unwrap(), found: o }),
                            None => row[MpCols::S] = BaseField::from(1u32),
                        }
                    } else {
                        // a padding row: four zeros, their maximum, the first one chosen
                        row[MpCols::S] = BaseField::from(1u32);
                    }
                    row.into_iter().enumerate().for_each(|(i, v)| table[i].push(v));
                }
                table.into_iter().map(|col| column(rows, col)).collect()
            }
            Kind::Output { spec, eout, .. } => {
                let c = super::kind::OutCols::of(spec.bits);
                let out = w.output();
                let mut table = vec![Vec::with_capacity(rows); c.total];
                for r in 0..rows {
                    // (a padding row is the row of a zero: its constraints hold, and it reads and yields nothing)
                    let o = out.get(r).copied().unwrap_or(0);
                    match output_row(&c, *eout, o) {
                        Some(row) => row.into_iter().enumerate().for_each(|(i, v)| table[i].push(v)),
                        None if checked => return Err(WitnessError::Requant { row: r, what: "an output is outside the range of the activations".into() }),
                        None => {
                            let mut row = vec![BaseField::from(0u32); c.total];
                            row[c.o] = BaseField::from(o);
                            row.into_iter().enumerate().for_each(|(i, v)| table[i].push(v));
                        }
                    }
                }
                table.into_iter().map(|col| column(rows, col)).collect()
            }
            // (no trace column: the committed columns are read as they are)
            Kind::QWeights { .. } | Kind::QCert { .. } | Kind::BiasSide { .. } => Vec::new(),
            Kind::Table { .. } | Kind::Pow2Table | Kind::ActTable { .. } => unreachable!(),
            })
}

/// Builds the columns of every component. With `checked` the witness must be consistent (see [`NetworkWitness::check`]); without, values outside the
/// ranges are written as they are (tests of the verifier use that to forge proofs).
pub fn build(w: &NetworkWitness, checked: bool) -> Result<NetworkTrace, WitnessError> {
    if checked {
        w.check()?;
    }
    crate::profile::stage("witness checked");
    let kinds = layout(&w.specs);
    let starts = super::kind::range_starts(&kinds);
    let groups = kinds.iter().find_map(|k| if let Kind::Table { groups } = k { Some(*groups) } else { None }).expect("a layout has the range table");
    let mut components = Vec::with_capacity(kinds.len());
    // (per copy of the range table: how often each of its values is looked up)
    let mut mult = vec![0u32; groups as usize * TABLE_ROWS];
    let mut pow2_mult = vec![0u32; POW2_ROWS];
    // per activation table (its id): how often each of its rows is looked up
    // (the tables are the last components of the layout: their counters exist before the rows that use them are counted)
    // (with the length of one of its tables: 255, or 2047 for 10-bit activations)
    let mut act_mult: std::collections::BTreeMap<u32, (usize, Vec<u32>)> = kinds
        .iter()
        .filter_map(|k| if let Kind::ActTable { aid, act, bits } = k { Some((*aid, (table_len(*bits), vec![0u32; act.n_tables_bits(*bits) * table_len(*bits)]))) } else { None })
        .collect();
    let mut act_tables = Vec::new();
    // The columns of the components are built in parallel (a component is one task); the hook of the tests and the order of
    // the components are those of a sequential build.
    let mut work = Vec::new();
    for (kind, range_start) in kinds.into_iter().zip(starts) {
        if matches!(kind, Kind::ActTable { .. }) {
            act_tables.push(kind);
            continue;
        }
        if kind.is_table() {
            continue;
        }
        work.push((kind, range_start));
    }
    type Columns = (Vec<BaseColumn>, Vec<BaseColumn>, Vec<BaseColumn>);
    let built: Vec<Result<Columns, WitnessError>> = work
        .par_iter()
        .map(|(kind, _)| {
            let rows = 1usize << kind.log_size();
            let clock = crate::profile::clock();
            let base = base_columns(w, kind, rows, checked)?;
            crate::profile::add("trace columns", kind.name(), clock, (base.len() as u64) << kind.log_size());
            let clock = crate::profile::clock();
            let model = match kind {
                Kind::QWeights { layer, slots, .. } => quantized_columns(&w.q_w[*layer], *slots, rows),
                Kind::Tensor { layer, which: Which::W, .. } => model_columns(chunk_of(kind, &w.w_float[*layer]), rows),
                Kind::Bias { layer, .. } => model_columns(&w.b_float[*layer], rows),
                _ => Vec::new(),
            };
            let pre: Vec<BaseColumn> = kind.pre_cols().into_iter().map(|p| column(rows, p.values.into_iter().map(BaseField::from))).collect();
            crate::profile::add("constant columns", kind.name(), clock, (pre.len() as u64) << kind.log_size());
            Ok((base, model, pre))
        })
        .collect();
    for ((kind, range_start), columns) in work.into_iter().zip(built) {
        let (base, model, pre) = columns?;
        let base = hooked(&kind, base);
        components.push(BuiltComponent { kind, pre, base, model, range_start });
    }
    // how often each table value is looked up: counted per component, in parallel, and added up
    let clock = crate::profile::clock();
    let zero_act: std::collections::BTreeMap<u32, (usize, Vec<u32>)> = act_mult.iter().map(|(k, (len, v))| (*k, (*len, vec![0u32; v.len()]))).collect();
    let counts: Vec<_> = components
        .par_iter()
        .map(|c| {
            let (mut m, mut p, mut a) = (vec![0u32; mult.len()], vec![0u32; POW2_ROWS], zero_act.clone());
            count_range_uses(c, &mut m, &mut p, &mut a);
            (m, p, a)
        })
        .collect();
    for (m, p, a) in counts {
        mult.iter_mut().zip(&m).for_each(|(t, v)| *t += v);
        pow2_mult.iter_mut().zip(&p).for_each(|(t, v)| *t += v);
        for (aid, (_, v)) in a {
            act_mult.get_mut(&aid).expect("the tables of the layout").1.iter_mut().zip(&v).for_each(|(t, x)| *t += x);
        }
    }
    crate::profile::add("counting lookups", "all", clock, 0);
    // The table: its multiplicity column (the value 254 occurs in two rows; all its uses are booked on the first).
    let table_kind = Kind::Table { groups };
    // (row g * 256 + v; the value 254 of every copy is in two rows, booked on the first)
    let column_mult = column(1usize << table_kind.log_size(), (0..mult.len()).map(|i| BaseField::from(if i % TABLE_ROWS < TABLE_ROWS - 1 { mult[i] } else { 0 })));
    let columns = hooked(&table_kind, vec![column_mult]);
    components.push(BuiltComponent::new(table_kind, columns, Vec::new()));
    // The power-of-two table: shifts 1 ..= 25, the last one repeated; all its uses are booked on its first row.
    let column_pow2 = column(POW2_ROWS, (0..POW2_ROWS).map(|i| BaseField::from(if i < POW2_MAX_SHIFT as usize { pow2_mult[i] } else { 0 })));
    components.push(BuiltComponent::new(Kind::Pow2Table, hooked(&Kind::Pow2Table, vec![column_pow2]), Vec::new()));
    // The activation tables: the multiplicity of every row (the rows after the last one repeat it and are never booked).
    for kind in act_tables {
        let Kind::ActTable { aid, .. } = &kind else { unreachable!() };
        let rows = 1usize << kind.log_size();
        let counts = &act_mult[aid].1;
        let column_act = column(rows, (0..rows).map(|i| BaseField::from(counts.get(i).copied().unwrap_or(0))));
        let columns = hooked(&kind, vec![column_act]);
        components.push(BuiltComponent::new(kind, columns, Vec::new()));
    }
    Ok(NetworkTrace { components })
}

/// The hooks of the tests on a component of a certificate: its trace columns and its constants.
#[allow(unused_mut)]
fn certificate_component(kind: Kind, base: Vec<BaseColumn>, model: Vec<BaseColumn>, range_start: u64) -> BuiltComponent {
    let rows = 1usize << kind.log_size();
    let mut pre: Vec<BaseColumn> = kind.pre_cols().into_iter().map(|p| column(rows, p.values.into_iter().map(BaseField::from))).collect();
    let base = hooked(&kind, base);
    #[cfg(any(test, feature = "forgery"))]
    CERTIFICATE_CONSTANTS_HOOK.with(|h| {
        if let Some(f) = h.borrow().as_ref() {
            f(&kind, &mut pre)
        }
    });
    BuiltComponent { kind, pre, base, model, range_start }
}

/// The columns of one piece of a CERTIFICATE over the floats ([`super::kind::certificate_layout`]): `weights` the floats of
/// the model as the device sees them, `q` the integers of every weight tensor and `biases` the biases, as this part of the
/// certificate has them. (The committed floats of the weights are the kept tree of the float commitment: only the
/// constraints read them.) The same call gives the same columns: a piece is built once to commit its trace, and again to
/// prove it.
pub fn build_certificate_piece(specs: &[LayerSpec], piece: &super::kind::CertificatePiece, weights: &[Vec<f32>], biases: &[Vec<f32>], q: &[Vec<i32>], checked: bool) -> Result<NetworkTrace, WitnessError> {
    let kinds = super::kind::certificate_layout(specs, piece);
    let starts = super::kind::range_starts(&kinds);
    let groups = kinds.iter().find_map(|k| if let Kind::Table { groups } = k { Some(*groups) } else { None }).expect("a piece has the range table");
    let empty: Vec<f32> = Vec::new();
    let mut components = Vec::new();
    for (kind, range_start) in kinds.into_iter().zip(starts).filter(|(k, _)| !k.is_table()) {
        let rows = 1usize << kind.log_size();
        let (base, model) = match &kind {
            Kind::Tensor { layer, .. } => (tensor_columns(&kind, &weights[*layer], &q[*layer], rows, checked)?.0, Vec::new()),
            Kind::BiasSide { layer, .. } => (Vec::new(), model_columns(biases.get(*layer).unwrap_or(&empty), rows)),
            _ => unreachable!("a component of a piece of a certificate"),
        };
        components.push(certificate_component(kind, base, model, range_start));
    }
    let mut mult = vec![0u32; groups as usize * TABLE_ROWS];
    let mut pow2_mult = vec![0u32; POW2_ROWS];
    let mut none = std::collections::BTreeMap::new();
    for c in &components {
        count_range_uses(c, &mut mult, &mut pow2_mult, &mut none);
    }
    let table_kind = Kind::Table { groups };
    let column_mult = column(1usize << table_kind.log_size(), (0..mult.len()).map(|i| BaseField::from(if i % TABLE_ROWS < TABLE_ROWS - 1 { mult[i] } else { 0 })));
    let columns = hooked(&table_kind, vec![column_mult]);
    components.push(BuiltComponent::new(table_kind, columns, Vec::new()));
    let column_pow2 = column(POW2_ROWS, (0..POW2_ROWS).map(|i| BaseField::from(if i < POW2_MAX_SHIFT as usize { pow2_mult[i] } else { 0 })));
    components.push(BuiltComponent::new(Kind::Pow2Table, hooked(&Kind::Pow2Table, vec![column_pow2]), Vec::new()));
    Ok(NetworkTrace { components })
}

/// The columns of the proof of a CERTIFICATE over the integers ([`super::kind::certificate_integers`]): `q` the committed
/// integers of every weight tensor, `biases` the biases of the quantized commitment.
pub fn build_certificate_integers(specs: &[LayerSpec], biases: &[Vec<f32>], q: &[Vec<i32>]) -> NetworkTrace {
    let empty: Vec<f32> = Vec::new();
    let components = super::kind::certificate_integers(specs)
        .into_iter()
        .map(|kind| {
            let rows = 1usize << kind.log_size();
            let (base, model) = match &kind {
                Kind::QCert { layer, slots, .. } => (vec![column(rows, [])], quantized_columns(&q[*layer], *slots, rows)),
                Kind::BiasSide { layer, .. } => (Vec::new(), model_columns(biases.get(*layer).unwrap_or(&empty), rows)),
                _ => unreachable!("a component of the integers of a certificate"),
            };
            certificate_component(kind, base, model, 0)
        })
        .collect();
    NetworkTrace { components }
}

/// The columns of a component as the prover commits them: the test hook, if one is installed, rewrites them (also the multiplicities of the tables).
#[allow(unused_mut)]
fn hooked(kind: &Kind, mut base: Vec<BaseColumn>) -> Vec<BaseColumn> {
    #[cfg(any(test, feature = "forgery"))]
    HOOK.with(|h| {
        if let Some(f) = h.borrow().as_ref() {
            f(kind, &mut base)
        }
    });
    let _ = kind;
    base
}

/// Counts how often each table value is looked up by the component (padding rows included).
fn count_range_uses(c: &BuiltComponent, mult: &mut [u32], pow2_mult: &mut [u32], act_mult: &mut std::collections::BTreeMap<u32, (usize, Vec<u32>)>) {
    let rows = 1usize << c.kind.log_size();
    let mut slot = 0usize;
    for u in c.kind.uses() {
        // (every range lookup is a slot, whatever its source: the copy of the table follows from its number)
        let group = if matches!(u, Use::Range { .. }) {
            slot += 1;
            super::kind::range_group(c.range_start, slot - 1, c.kind.log_size()) as usize
        } else {
            0
        };
        match u {
            Use::Range { value: value @ (Src::Col(_) | Src::Model(_)), offset } => {
                let column = match value {
                    Src::Model(i) => &c.model[i],
                    Src::Col(i) => &c.base[i],
                    _ => unreachable!(),
                };
                for row in 0..rows {
                    let v = (column.at(row) + BaseField::from(offset)).0; // in M31: a negative value is p - |x|
                    if v <= TABLE_MAX {
                        if let Some(m) = mult.get_mut(group * TABLE_ROWS + v as usize) {
                            *m += 1;
                        }
                    }
                }
            }
            Use::Pow2 { sh: Src::Col(i), .. } => {
                for row in 0..rows {
                    let v = c.base[i].at(row).0;
                    if (1..=POW2_MAX_SHIFT).contains(&v) {
                        pow2_mult[v as usize - 1] += 1;
                    }
                }
            }
            Use::Act { aid, eidx, r: Src::Col(i), offset, .. } => {
                // the row of the table is given by r alone; a forged output that is not T[r] finds no row and the sums do not cancel
                let Some((len, counts)) = act_mult.get_mut(&aid) else { continue };
                let len = *len;
                for row in 0..rows {
                    let v = (c.base[i].at(row) + BaseField::from(offset)).0; // in M31: a negative value is p - |x|
                    let index = eidx as usize * len + v as usize;
                    if (v as usize) < len && index < counts.len() {
                        counts[index] += 1;
                    }
                }
            }
            _ => {}
        }
    }
}

fn packed(c: &BuiltComponent, s: Src, vec_row: usize) -> PackedBaseField {
    match s {
        Src::Pre(i) => c.pre[i].data[vec_row],
        Src::Col(i) => c.base[i].data[vec_row],
        Src::Const(v) => PackedBaseField::broadcast(BaseField::from(v)),
        Src::PreAdd(i, v) => c.pre[i].data[vec_row] + PackedBaseField::broadcast(BaseField::from(v)),
        Src::Model(i) => c.model[i].data[vec_row],
    }
}

fn numerator(c: &BuiltComponent, n: Num, vec_row: usize) -> PackedSecureField {
    match n {
        Num::One => PackedSecureField::from(PackedBaseField::broadcast(BaseField::from(1u32))),
        Num::Pre(i) => c.pre[i].data[vec_row].into(),
        Num::NegPre(i) => (-c.pre[i].data[vec_row]).into(),
        Num::Col(i) => c.base[i].data[vec_row].into(),
        Num::NegCol(i) => (-c.base[i].data[vec_row]).into(),
        Num::Sum(i, j) => (c.base[i].data[vec_row] + c.base[j].data[vec_row]).into(),
    }
}

/// `sum_j c_j col_j` over the first `cols` trace columns of a component, for 16 rows at once.
fn combination(c: &BuiltComponent, coef: &[SecureField], cols: usize, vec_row: usize) -> PackedSecureField {
    // (the weights of a row: trace columns, or the committed columns of the quantized weights, which have no copy in the trace)
    let columns = if c.base.is_empty() { &c.model } else { &c.base };
    let mut sum = PackedSecureField::broadcast(SecureField::from(BaseField::from(0u32)));
    for j in 0..cols {
        sum += PackedSecureField::broadcast(coef[j]) * columns[j].data[vec_row];
    }
    sum
}

/// The values the prover claims for the randomized product check ([`super::kind::Rand`]), from the committed columns: per layer
/// with the check, `u_t = sum_j c_j w[t][j]` of every row of its weights, then `beta = sum_j c_j b_j` of its bias.
pub fn product_claims(t: &NetworkTrace, specs: &[LayerSpec], rand: &super::kind::Rand) -> Vec<Vec<SecureField>> {
    let mut claims: Vec<Vec<SecureField>> = specs.iter().map(|_| Vec::new()).collect();
    for c in &t.components {
        // (the rows of weights of the check: `WRows`, or the committed quantized weights themselves)
        if let Kind::WRows { layer, spec } | Kind::QWeights { layer, spec, .. } = &c.kind {
            if !spec.randomized() {
                continue;
            }
            let mut u = Vec::with_capacity(spec.k + 1);
            for vec_row in 0..spec.k.div_ceil(1 << LOG_N_LANES) {
                u.extend(combination(c, &rand.c, spec.n, vec_row).to_array());
            }
            u.truncate(spec.k);
            claims[*layer] = u;
        }
    }
    // (the bias of a layer is listed after its weights)
    for c in &t.components {
        if let Kind::Bias { layer, spec, .. } = &c.kind {
            if spec.randomized() {
                let q = &c.base[super::kind::BCols::new().q];
                claims[*layer].push((0..spec.n).map(|j| rand.c[j] * q.at(j)).sum());
            }
        }
    }
    claims
}

/// The LogUp interaction columns of every component and their claimed sums, in the order of the components.
pub fn interaction_traces(t: &NetworkTrace, lookups: &Lookups, rand: &super::kind::Rand) -> (Vec<Eval>, Vec<SecureField>) {
    // (a component is one task)
    let parts: Vec<(Vec<Eval>, SecureField)> = t.components.par_iter().map(|c| {
        let clock = crate::profile::clock();
        let log_size = c.kind.log_size();
        let uses = c.kind.uses();
        // the copy of the range table of every range lookup (its slot: its number among the range lookups of a row)
        let mut slot = 0usize;
        let group_of: Vec<u32> = uses
            .iter()
            .map(|u| {
                if matches!(u, Use::Range { .. }) {
                    slot += 1;
                    super::kind::range_group(c.range_start, slot - 1, log_size)
                } else {
                    0
                }
            })
            .collect();
        let tagged: Vec<(Use, u32)> = uses.iter().copied().zip(group_of).collect();
        let mut logup = LogupTraceGenerator::new(log_size);
        for chunk in &tagged.iter().chunks(2) {
            let chunk = chunk.collect_vec();
            let mut col = logup.new_col();
            for vec_row in 0..(1usize << (log_size - LOG_N_LANES)) {
                let frac = |tagged: &(Use, u32)| -> (PackedSecureField, PackedSecureField) {
                    let (u, group) = tagged;
                    match *u {
                        Use::Range { value, offset } => {
                            let v = packed(c, value, vec_row) + PackedBaseField::broadcast(BaseField::from(offset));
                            (numerator(c, Num::One, vec_row), lookups.range_elements().combine(&[PackedBaseField::broadcast(BaseField::from(*group)), v]))
                        }
                        Use::RangeYield { group, value, num } => {
                            (numerator(c, num, vec_row), lookups.range_elements().combine(&[packed(c, group, vec_row), packed(c, value, vec_row)]))
                        }
                        Use::Tensor { tag, i, j, value, num } => {
                            let tag = PackedBaseField::broadcast(BaseField::from(tag));
                            let den = lookups.tensor_elements().combine(&[tag, packed(c, i, vec_row), packed(c, j, vec_row), packed(c, value, vec_row)]);
                            (numerator(c, num, vec_row), den)
                        }
                        Use::Float { tag, i, j, s, m, ep, num } => {
                            let tag = PackedBaseField::broadcast(BaseField::from(tag));
                            let den = lookups.float_elements().combine(&[tag, packed(c, i, vec_row), packed(c, j, vec_row), packed(c, s, vec_row), packed(c, m, vec_row), packed(c, ep, vec_row)]);
                            (numerator(c, num, vec_row), den)
                        }
                        Use::Pow2 { sh, p2 } => (numerator(c, Num::One, vec_row), lookups.pow2_elements().combine(&[packed(c, sh, vec_row), packed(c, p2, vec_row)])),
                        Use::Pow2Yield { sh, p2, num } => (numerator(c, num, vec_row), lookups.pow2_elements().combine(&[packed(c, sh, vec_row), packed(c, p2, vec_row)])),
                        Use::Act { aid, eidx, r, out, .. } => {
                            let (aid, eidx) = (PackedBaseField::broadcast(BaseField::from(aid)), PackedBaseField::broadcast(BaseField::from(eidx)));
                            (numerator(c, Num::One, vec_row), lookups.act_elements().combine(&[aid, eidx, packed(c, r, vec_row), packed(c, out, vec_row)]))
                        }
                        Use::ActYield { aid, e, r, out, num } => {
                            let aid = PackedBaseField::broadcast(BaseField::from(aid));
                            (numerator(c, num, vec_row), lookups.act_elements().combine(&[aid, packed(c, e, vec_row), packed(c, r, vec_row), packed(c, out, vec_row)]))
                        }
                        Use::U { layer, cols } => {
                            let tag = PackedBaseField::broadcast(BaseField::from(2 * layer));
                            (combination(c, &rand.c, cols, vec_row), lookups.u_elements().combine(&[tag, c.pre[0].data[vec_row]]))
                        }
                        Use::BiasCoef { layer, col, real, j } => {
                            let term = PackedSecureField::from(c.base[col].data[vec_row] * c.pre[real].data[vec_row]) * super::kind::bias_gamma(lookups, layer);
                            (term, rand.coef_elements().combine(&[packed(c, j, vec_row)]))
                        }
                    }
                };
                let (n0, d0) = frac(chunk[0]);
                match chunk.get(1) {
                    Some(u1) => {
                        let (n1, d1) = frac(u1);
                        col.write_frac(vec_row, n0 * d1 + n1 * d0, d0 * d1);
                    }
                    None => col.write_frac(vec_row, n0, d0),
                }
            }
            col.finalize_col();
        }
        let (trace, sum) = logup.finalize_last();
        crate::profile::add("lookup columns", c.kind.name(), clock, (trace.len() as u64) << log_size);
        (trace, sum)
    }).collect();
    let mut all = Vec::new();
    let mut sums = Vec::new();
    for (trace, sum) in parts {
        all.extend(trace);
        sums.push(sum);
    }
    (all, sums)
}
