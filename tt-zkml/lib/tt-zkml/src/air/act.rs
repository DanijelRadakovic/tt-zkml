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

    /// The number of tables of a table activation: one per exponent, or one.
    pub fn n_tables(&self) -> usize {
        match self {
            Activation::LeakyRelu(_) => 1,
            a if a.generated().is_some() => tables::N_E,
            _ => 0,
        }
    }

    /// The index of the table used at the exponent `e`.
    pub fn table_index(&self, e: i64) -> usize {
        if self.generated().is_some() { exponent_index(e) } else { 0 }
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
        if matches!(self, Activation::Sigmoid | Activation::Tanh) { FIXED_EXPONENT } else { e }
    }

    /// The activation of the requantized value `r` at the exponent `e`. Not a table activation: `r` itself (the ReLU is applied to the accumulator,
    /// before the requantization). `None` for an `r` outside `[-127, 127]`.
    pub fn apply(&self, e: i64, r: i32) -> Option<i32> {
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
