//! The table activations: `out = T[r]` on the requantized int8 value `r` of a layer.
//!
//! `r` stands for the real `x = r * 2^-e`, where `e = e_in + kw + ko` is the exponent of the layer (of its input, its weights and its requantization).
//!
//! | activation | `T[r]` | exponent of the result |
//! |---|---|---|
//! | sigmoid | `min(127, RNE(128 * s(x)))`, `s(x) = 1 / (1 + exp(-x))` | 7 |
//! | tanh | `clamp(RNE(128 * tanh(x)), -127, 127)` | 7 |
//! | swish | `RNE(r * s(x))` | `e` |
//! | gelu | `RNE(r * (1 + tanh(0.7978845608 * x * (1 + 0.044715 * x^2))) / 2)` (the tanh form of luminal / LuminAIR) | `e` |
//! | leaky ReLU | `r` for `r >= 0`, `-RNE(|r| * slope)` otherwise | `e` (the table does not depend on it) |
//!
//! | softmax | not a table on one value: see below | 7 |
//!
//! The softmax is a function of a row of the batch, `r_0 .. r_{N-1}`. With `m = max_j r_j` and `d_j = m - r_j` in `[0, 254]`:
//!
//! ```text
//! E_j   = SOFTMAX_TABLES[e][d_j] = RNE(4096 * exp(-d_j * 2^-e))         a table of exp per exponent (4096 for the largest element)
//! S     = sum_j E_j
//! out_j = min(127, floor((256 * E_j + S) / (2 * S)))                    128 * E_j / S rounded half up
//! ```
//!
//! all in integers ([`softmax_row`]); the device does the same on its requantized bytes. The table of exp is generated for `e` in
//! `[SOFTMAX_E_MIN, SOFTMAX_E_MAX]` and constant outside (below: only the largest elements are not 0; above: every element is 4096).
//!
//! The first four depend on `e`. Their tables are generated once with exact arithmetic for `e` in `[E_MIN, E_MAX]` ([`tables`], by
//! `tt-zkml-core/scripts/gen_activation_tables.py`); outside that range they do not change any more, so `e` is clamped. The device holds the same
//! numbers (`tt-zkml-core/src/common/activation_tables.hpp`); a checksum is tested on both sides. The leaky ReLU is computed in integers from the bits
//! of its slope, the same way on both sides.

use super::spec::Activation;
#[path = "act_tables.rs"]
pub mod tables;

/// The exponent of the results of a sigmoid or a tanh.
pub const FIXED_EXPONENT: i64 = 7;
/// Entries of a table: `r` in `-127 ..= 127`.
pub const TABLE_LEN: usize = 255;

/// The index of the softmax's table of exp for the exponent `e` (clamped to its generated range).
pub fn softmax_exponent_index(e: i64) -> usize {
    (e.clamp(tables::SOFTMAX_E_MIN as i64, tables::SOFTMAX_E_MAX as i64) - tables::SOFTMAX_E_MIN as i64) as usize
}

/// The softmax of one row of requantized values with the table of exp `index`: values in `[0, 127]`. `None` if a value is outside `[-127, 127]`,
/// the row is empty, or it has more features than a softmax layer may have (the sum below then stays far inside `u32`).
pub fn softmax_row(index: usize, r: &[i32]) -> Option<Vec<i32>> {
    let t = tables::SOFTMAX_TABLES.get(index)?;
    let m = *r.iter().max()?;
    if r.len() > super::spec::MAX_SOFTMAX_FEATURES || r.iter().any(|v| !(-127..=127).contains(v)) {
        return None;
    }
    let sum: u32 = r.iter().map(|&v| t[(m - v) as usize] as u32).sum();
    Some(r.iter().map(|&v| ((256 * t[(m - v) as usize] as u32 + sum) / (2 * sum)).min(127) as i32).collect())
}

/// The index of the table of the exponent `e` (clamped to the generated range).
pub fn exponent_index(e: i64) -> usize {
    (e.clamp(tables::E_MIN as i64, tables::E_MAX as i64) - tables::E_MIN as i64) as usize
}

/// `-RNE(mag * slope)`, exactly: `slope = m * 2^(ep - 150)` with the 24-bit significand `m`.
pub fn leaky_negative(mag: u32, slope: f32) -> i32 {
    let bits = slope.to_bits();
    let (exp, frac) = ((bits >> 23) & 0xff, bits & 0x007f_ffff);
    let m = if exp == 0 { frac } else { frac | 0x0080_0000 } as u64;
    // at least 23 for a slope of at most 1; a slope that is not valid (above 2^24, infinite, NaN) is not multiplied at all
    let Some(sh) = 150u32.checked_sub(exp.max(1)).filter(|sh| (1..63).contains(sh)) else { return 0 };
    let v = mag as u64 * m;
    -(((v + (1u64 << (sh - 1)) - 1 + ((v >> sh) & 1)) >> sh) as i32)
}

impl Activation {
    /// The row of [`tables::TABLES`] of an activation that depends on the exponent.
    fn generated(&self) -> Option<usize> {
        match self {
            Activation::Sigmoid => Some(0),
            Activation::Tanh => Some(1),
            Activation::Swish => Some(2),
            Activation::Gelu => Some(3),
            _ => None,
        }
    }

    /// Whether the activation is a lookup table on the requantized value (everything but none and ReLU).
    pub fn is_table(&self) -> bool {
        self.generated().is_some() || matches!(self, Activation::LeakyRelu(_))
    }

    /// Whether the activation needs a table component in the circuit: a table activation, or the softmax (its table of exp).
    pub fn has_table(&self) -> bool {
        self.is_table() || *self == Activation::Softmax
    }

    /// The number of tables of a table activation or of the softmax: one per exponent, or one.
    pub fn n_tables(&self) -> usize {
        match self {
            Activation::LeakyRelu(_) => 1,
            Activation::Softmax => tables::SOFTMAX_N_E,
            a if a.generated().is_some() => tables::N_E,
            _ => 0,
        }
    }

    /// The index of the table used at the exponent `e`.
    pub fn table_index(&self, e: i64) -> usize {
        match self {
            Activation::Softmax => softmax_exponent_index(e),
            a if a.generated().is_some() => exponent_index(e),
            _ => 0,
        }
    }

    /// The rows `(key, value)` of table `index` as the circuit's table component holds them: `(r, T[r])` for a table activation, `(d, exp_table[d])`
    /// for the softmax.
    pub fn table_rows(&self, index: usize) -> Option<Vec<(i32, i32)>> {
        if *self == Activation::Softmax {
            return tables::SOFTMAX_TABLES.get(index).map(|t| t.iter().enumerate().map(|(d, &v)| (d as i32, v as i32)).collect());
        }
        self.table(index).map(|t| t.iter().enumerate().map(|(i, &v)| (i as i32 - 127, v as i32)).collect())
    }

    /// The output of a layer of `n` features from its requantized values `pre` (`[m, n]` row-major) at the exponent `e`: the values themselves, the
    /// table activation of each, or the softmax of each row. Values a table has no entry for (outside the int8 range: only a forged witness has
    /// them) are kept as they are.
    pub fn apply_layer(&self, e: i64, n: usize, pre: &[i32]) -> Vec<i32> {
        if *self == Activation::Softmax {
            let index = self.table_index(e);
            return pre.chunks(n.max(1)).flat_map(|row| softmax_row(index, row).unwrap_or_else(|| row.to_vec())).collect();
        }
        pre.iter().map(|&r| self.apply(e, r).unwrap_or(r)).collect()
    }

    /// Table `index` of a table activation: `T[r + 127]`. `None` for a leaky ReLU whose slope is not valid.
    pub fn table(&self, index: usize) -> Option<[i8; TABLE_LEN]> {
        match self {
            Activation::LeakyRelu(slope) if index == 0 && self.validate().is_ok() => {
                let mut t = [0i8; TABLE_LEN];
                for r in -127i32..=127 {
                    t[(r + 127) as usize] = if r >= 0 { r } else { leaky_negative(r.unsigned_abs(), *slope) } as i8;
                }
                Some(t)
            }
            a => a.generated().and_then(|k| tables::TABLES[k].get(index).copied()),
        }
    }

    /// The exponent of the output of a layer whose requantized values have the exponent `e`.
    pub fn output_exponent(&self, e: i64) -> i64 {
        if matches!(self, Activation::Sigmoid | Activation::Tanh | Activation::Softmax) { FIXED_EXPONENT } else { e }
    }

    /// The activation of the requantized value `r` at the exponent `e`. Not a table activation: `r` itself (the ReLU is applied to the accumulator,
    /// before the requantization). `None` for an `r` outside `[-127, 127]`, and for the softmax, which is not a function of one value (see
    /// [`Activation::apply_layer`]).
    pub fn apply(&self, e: i64, r: i32) -> Option<i32> {
        if *self == Activation::Softmax {
            return None;
        }
        if !self.is_table() {
            return Some(r);
        }
        let t = self.table(self.table_index(e))?;
        usize::try_from(r + 127).ok().and_then(|i| t.get(i)).map(|&v| v as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Activation; 5] = [Activation::Sigmoid, Activation::Tanh, Activation::Swish, Activation::Gelu, Activation::LeakyRelu(0.1)];

    /// The same checksum the C++ side tests against its copy of the tables.
    #[test]
    fn the_tables_are_the_generated_ones() {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for v in tables::TABLES.iter().flatten().flatten() {
            h = (h ^ (*v as u8) as u64).wrapping_mul(0x0000_0100_0000_01B3);
        }
        assert_eq!(h, tables::CHECKSUM);
    }

    /// The tables against the formulas in f64 (the generator uses 400 digits): equal wherever f64 is not within 1e-6 of a rounding tie.
    #[test]
    fn the_tables_match_the_formulas() {
        let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
        let (mut compared, mut skipped) = (0, 0);
        for act in &ALL[..4] {
            for e in tables::E_MIN..=tables::E_MAX {
                for r in -127i32..=127 {
                    let x = r as f64 * 2f64.powi(-e);
                    let v = match act {
                        Activation::Sigmoid => 128.0 * sig(x),
                        Activation::Tanh => 128.0 * x.tanh(),
                        Activation::Swish => r as f64 * sig(x),
                        _ => r as f64 * (1.0 + (0.7978845608 * x * (1.0 + 0.044715 * x * x)).tanh()) / 2.0,
                    };
                    if (v - v.floor() - 0.5).abs() < 1e-6 {
                        skipped += 1;
                        continue;
                    }
                    assert_eq!(act.apply(e as i64, r), Some((v.round_ties_even() as i32).clamp(-127, 127)), "{act:?} e={e} r={r}");
                    compared += 1;
                }
            }
        }
        assert!(compared > 19_000 && skipped < 400, "{compared} compared, {skipped} skipped");
    }

    #[test]
    fn the_softmax_tables_and_rows() {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for v in tables::SOFTMAX_TABLES.iter().flatten() {
            for byte in [*v & 0xff, *v >> 8] {
                h = (h ^ byte as u64).wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
        assert_eq!(h, tables::SOFTMAX_CHECKSUM);
        let mut compared = 0;
        for e in tables::SOFTMAX_E_MIN..=tables::SOFTMAX_E_MAX {
            for d in 0..255 {
                let v = 4096.0 * (-(d as f64) * 2f64.powi(-e)).exp();
                if (v - v.floor() - 0.5).abs() > 1e-6 {
                    assert_eq!(tables::SOFTMAX_TABLES[(e - tables::SOFTMAX_E_MIN) as usize][d] as f64, v.round_ties_even(), "e={e} d={d}");
                    compared += 1;
                }
            }
            assert_eq!(tables::SOFTMAX_TABLES[(e - tables::SOFTMAX_E_MIN) as usize][0], 4096);
        }
        assert!(compared > 6600);
        // rows: within 1.5/128 of the real softmax, never negative, 127 for a lone maximum, 128 / n for equal values
        let mut s = 7u32;
        for e in [-6i64, -2, 0, 3, 5, 9, 14, 25] {
            for n in [1usize, 2, 7, 32, 96, 1024] {
                let r: Vec<i32> = (0..n)
                    .map(|_| {
                        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((s >> 8) % 255) as i32 - 127
                    })
                    .collect();
                let out = softmax_row(softmax_exponent_index(e), &r).unwrap();
                // relative to the largest element, so that exp does not overflow
                let top = *r.iter().max().unwrap();
                let real = |v: i32| ((v - top) as f64 * 2f64.powi(-e as i32)).exp();
                let z: f64 = r.iter().map(|&v| real(v)).sum();
                for (o, v) in out.iter().zip(&r) {
                    let want = (128.0 * real(*v) / z).min(127.0);
                    assert!((0..=127).contains(o) && (*o as f64 - want).abs() <= 1.5, "e={e} n={n}: {o} vs {want}");
                }
            }
        }
        assert_eq!(softmax_row(softmax_exponent_index(0), &[-127, 127, -127, -127]), Some(vec![0, 127, 0, 0]));
        assert_eq!(softmax_row(3, &[9, 9, 9, 9]), Some(vec![32, 32, 32, 32]));
        assert_eq!(softmax_row(3, &[5]), Some(vec![127]));
        assert_eq!(softmax_row(3, &[5, 128]), None);
        assert_eq!(softmax_row(3, &[]), None);
        assert_eq!(softmax_exponent_index(-1000), 0);
        assert_eq!(softmax_exponent_index(1000), tables::SOFTMAX_N_E - 1);
        assert_eq!(Activation::Softmax.apply(0, 3), None);
        assert_eq!(Activation::Softmax.apply_layer(3, 2, &[9, 9, 0, 127]), [softmax_row(softmax_exponent_index(3), &[9, 9]).unwrap(), softmax_row(softmax_exponent_index(3), &[0, 127]).unwrap()].concat());
        assert_eq!(Activation::Softmax.output_exponent(-9), 7);
    }

    #[test]
    fn exponents_are_clamped_and_outputs_fit() {
        for act in ALL {
            for e in [-1000i64, -4, -3, 0, 7, 15, 16, 127, 5000] {
                for r in -127i32..=127 {
                    let v = act.apply(e, r).unwrap();
                    assert!((-127..=127).contains(&v));
                    if !matches!(act, Activation::Sigmoid | Activation::Tanh) {
                        assert!(v.abs() <= r.abs(), "{act:?}: |f(r)| <= |r| keeps the exponent of the input meaningful");
                    }
                }
                assert_eq!(act.apply(e, 128), None);
                assert_eq!(act.apply(e, -128), None);
            }
            assert_eq!(act.apply(-1000, 5), act.apply(tables::E_MIN as i64, 5));
            assert_eq!(act.apply(5000, 5), act.apply(tables::E_MAX as i64, 5));
            assert_eq!(act.apply(0, 0), act.apply(99, 0)); // f(0) does not depend on the exponent (the all-zero layers rely on it)
        }
        assert_eq!(Activation::Sigmoid.apply(3, 0), Some(64));
        assert_eq!(Activation::Sigmoid.output_exponent(-5), 7);
        assert_eq!(Activation::Swish.output_exponent(-5), -5);
        assert_eq!(Activation::Relu.apply(0, -9), Some(-9));
    }

    #[test]
    fn the_leaky_relu_is_exact() {
        for slope in [0.0f32, 0.01, 0.2, 0.25, 0.3, 0.5, 1.0, 1e-30, 0.99999994] {
            for r in -127i32..=127 {
                // exact in f64: |r| * slope is a 31-bit integer times a power of two
                let want = if r >= 0 { r } else { -((-r) as f64 * slope as f64).round_ties_even() as i32 };
                assert_eq!(Activation::LeakyRelu(slope).apply(0, r), Some(want), "slope {slope} r {r}");
            }
        }
        assert_eq!(Activation::LeakyRelu(0.5).apply(0, -3), Some(-2)); // 1.5 rounds to even
        assert_eq!(Activation::LeakyRelu(0.5).apply(0, -5), Some(-2)); // 2.5 rounds to even
    }
}
