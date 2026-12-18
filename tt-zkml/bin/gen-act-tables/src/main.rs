//! Generates the lookup tables of the activation functions for the circuit, once: `lib/tt-zkml/src/air/act_tables.rs` and
//! `act_tables_wide.rs`. (The device has the same tables in C++, from a generator of its own: `tt-core/bin/gen_activation_tables`. The
//! two are written and run independently; `lib/tt-zkml/tests/r11_tables.rs` compares their results entry for entry.)
//!
//! ```text
//! cargo run --release          (in tt-zkml/bin/gen-act-tables; the first build compiles GMP and MPFR: some minutes, needs m4)
//! ```
//!
//! An activation is applied to the requantized int8 value r of a layer, which stands for the real x = r * 2^-e (e is the exponent of
//! the layer: e_in + kw + ko). The result is again an int8:
//!
//! ```text
//! sigmoid   out = min(127, RNE(128 * s(x)))            its exponent is 7        s(x) = 1 / (1 + exp(-x))
//! tanh      out = clamp(RNE(128 * tanh(x)), +-127)     its exponent is 7
//! swish     out = RNE(r * s(x))                        its exponent is e
//! gelu      out = RNE(r * (1 + tanh(C1 * x * (1 + C2 * x^2))) / 2)   its exponent is e (the tanh form luminal / LuminAIR use)
//! ```
//!
//! The softmax works on a whole row of requantized values r_j (one row of the batch): with m = max_j r_j and d_j = m - r_j in [0, 254],
//!
//! ```text
//! E_j = SOFTMAX_TABLES[e][d_j] = RNE(4096 * exp(-d_j * 2^-e))        (4096 for the largest element)
//! S   = sum_j E_j
//! out_j = min(127, floor((256 * E_j + S) / (2 * S)))                 (128 * E_j / S rounded half up; its exponent is 7)
//! ```
//!
//! Only the table of exp is generated (for SOFTMAX_E_MIN <= e <= SOFTMAX_E_MAX, constant outside); the sum and the division are
//! integer arithmetic. RNE = round half to even. The tables are computed with 1400 bits (MPFR, through `rug`); no value is closer than
//! 1e-60 to a tie (checked for every entry), so the result does not depend on the precision or the library. Outside [E_MIN, E_MAX] the
//! tables do not change any more (checked for -40 <= e < 90; for the 10-bit tables, which are 8 times larger, for -12 <= e < 40), so
//! the exponent is clamped to that range. `CHECKSUM` is FNV-1a 64 of all entries.
//!
//! The 10-bit activations (r in [-1023, 1023]) have the same definitions with 1024 and 1023 in the place of 128 and 127, and
//! d_j in [0, 2046]: `act_tables_wide.rs`.
//!
//! The layout of the two files is in `templates/` (minijinja); this program computes the numbers.

use minijinja::{context, Environment};
use rug::Float;
use serde::Serialize;

const PREC: u32 = 1400;
const KINDS: [&str; 4] = ["sigmoid", "tanh", "swish", "gelu"];
const SOFTMAX_BITS: u32 = 12;

fn real(v: i64) -> Float {
    Float::with_val(PREC, v)
}

/// Round half to even. A value that is not a tie must be further than 1e-60 from one: then no rounding of the arithmetic decides.
fn rne(x: &Float) -> i64 {
    let f = x.clone().floor();
    let d = Float::with_val(PREC, x - &f);
    // (the floor is an integer of at most 13 bits here: exact as an f64)
    let fi = f.to_f64() as i64;
    assert!(f == fi as f64, "a value is not small");
    let half = real(1) >> 1u32;
    if d == half {
        return fi + (fi & 1);
    }
    let gap = Float::with_val(PREC, &d - &half).abs();
    let margin = Float::with_val(PREC, Float::parse("1e-60").unwrap());
    assert!(gap > margin, "a value is too close to a tie");
    fi + (d > half) as i64
}

fn sigmoid(x: &Float) -> Float {
    real(1) / (real(1) + Float::with_val(PREC, -x).exp())
}

/// The table of `kind` (0 sigmoid, 1 tanh, 2 swish, 3 gelu) at the exponent `e` for r in [-q, q].
fn table(kind: usize, e: i32, q: i64) -> Vec<i64> {
    let c1 = Float::with_val(PREC, Float::parse("0.7978845608").unwrap());
    let c2 = Float::with_val(PREC, Float::parse("0.044715").unwrap());
    (-q..=q)
        .map(|r| {
            // x = r * 2^-e, exact
            let x = if e >= 0 { real(r) >> e as u32 } else { real(r) << (-e) as u32 };
            let v = match kind {
                0 => rne(&(real(q + 1) * sigmoid(&x))).min(q),
                1 => rne(&(real(q + 1) * x.clone().tanh())).clamp(-q, q),
                2 => rne(&(real(r) * sigmoid(&x))),
                _ => {
                    let inner = Float::with_val(PREC, &c1 * &x) * (real(1) + Float::with_val(PREC, &c2 * &x) * &x);
                    rne(&((real(r) * (real(1) + inner.tanh())) >> 1u32))
                }
            };
            assert!((-q..=q).contains(&v), "an entry is outside the range of the activations");
            v
        })
        .collect()
}

/// `RNE(2^SOFTMAX_BITS * exp(-d * 2^-e))` for d in [0, n).
fn exp_table(e: i32, n: i64) -> Vec<i64> {
    (0..n)
        .map(|d| {
            let x = if e >= 0 { real(d) >> e as u32 } else { real(d) << (-e) as u32 };
            rne(&((-x).exp() << SOFTMAX_BITS))
        })
        .collect()
}

/// The activation exp at the exponent `e` for r in [-q, q]: the exponent of its output, `floor(log2(q / exp(q * 2^-e)))` (the
/// largest one at which exp of the largest value still fits), and the table `RNE(exp(r * 2^-e) * 2^e_out)`.
fn exp_activation(e: i32, q: i64) -> (i64, Vec<i64>) {
    let x_of = |r: i64| if e >= 0 { real(r) >> e as u32 } else { real(r) << (-e) as u32 };
    // log2(q) - x_max / ln 2: not near an integer (then no rounding of the arithmetic decides its floor)
    let v = real(q).log2() - x_of(q) / Float::with_val(PREC, real(2).ln());
    let f = v.clone().floor();
    let margin = Float::with_val(PREC, Float::parse("1e-60").unwrap());
    assert!(Float::with_val(PREC, &v - &f) > margin && Float::with_val(PREC, Float::with_val(PREC, &f + 1u32) - &v) > margin, "the exponent of the output is too close to an integer");
    let e_out = f.to_f64() as i64;
    assert!(f == e_out as f64);
    let table: Vec<i64> = (-q..=q)
        .map(|r| {
            let y = x_of(r).exp();
            let scaled = if e_out >= 0 { y << e_out as u32 } else { y >> (-e_out) as u32 };
            // (far below one half: 0, without asking for the distance to a tie of a number of a thousand binary digits)
            if scaled < Float::with_val(PREC, Float::parse("1e-30").unwrap()) { 0 } else { rne(&scaled) }
        })
        .collect();
    assert!(table.iter().all(|v| (0..=q).contains(v)) && table[2 * q as usize] > q / 2, "the largest value uses the upper half of the range");
    (e_out, table)
}

#[derive(Serialize)]
struct ExpShape {
    module: &'static str,
    e_min: i32,
    e_max: i32,
    n_e: i32,
    checksum: String,
    e_out: String,
    ty: &'static str,
    cty: &'static str,
    entries: i64,
    tables: Vec<Table>,
}

/// The tables of the activation exp of one width, with the checks of the ends of the range of exponents.
fn generate_exp(s: &Shape, module: &'static str, ty: &'static str) -> ExpShape {
    let all: Vec<(i64, Vec<i64>)> = (s.e.0..=s.e.1).map(|e| exp_activation(e, s.q)).collect();
    for e in s.e.1 + 1..s.probe.end {
        assert_eq!(&exp_activation(e, s.q), all.last().unwrap(), "exp: the table or the exponent of its output changes above E_MAX (e = {e})");
    }
    let tables: Vec<Vec<i64>> = all.iter().map(|(_, t)| t.clone()).collect();
    let mut hashed = tables.clone();
    hashed.push(all.iter().map(|(o, _)| *o).collect());
    println!("act_tables_exp.rs ({}): exponents of the output {:?}", if module.is_empty() { "7 bits" } else { "10 bits" }, all.iter().map(|(o, _)| *o).collect::<Vec<_>>());
    ExpShape {
        module,
        e_min: s.e.0,
        e_max: s.e.1,
        n_e: s.e.1 - s.e.0 + 1,
        // (the entries, then the exponents of the outputs as 4 bytes each)
        checksum: format!("0x{:016X}", fnv(&tables, s.entry_bytes) ^ fnv(&hashed[tables.len()..], 4)),
        e_out: all.iter().map(|(o, _)| o.to_string()).collect::<Vec<_>>().join(", "),
        ty,
        cty: if ty == "i8" { "int8_t" } else { "int16_t" },
        entries: 2 * s.q + 1,
        tables: tables.iter().zip(s.e.0..).map(|(t, e)| Table { e, rows: rows(t, s.per_line, s.separator) }).collect(),
    }
}

/// FNV-1a 64 of the entries, each as `bytes` little-endian bytes (two's complement).
fn fnv(tables: &[Vec<i64>], bytes: u32) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for v in tables.iter().flatten() {
        for b in 0..bytes {
            h = (h ^ ((*v as u64 >> (8 * b)) & 0xFF)).wrapping_mul(0x0100_0000_01B3);
        }
    }
    h
}

#[derive(Serialize)]
struct Table {
    e: i32,
    rows: Vec<String>,
}
#[derive(Serialize)]
struct Kind {
    name: &'static str,
    tables: Vec<Table>,
}

/// The lines of a table in a file: `per_line` entries each, with `separator` between them and a comma at the end.
fn rows(t: &[i64], per_line: usize, separator: &str) -> Vec<String> {
    t.chunks(per_line).map(|c| c.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(separator) + ",").collect()
}

struct Shape {
    q: i64,
    e: (i32, i32),
    softmax_e: (i32, i32),
    /// outside the ranges above the tables are checked to be constant for these exponents
    probe: std::ops::Range<i32>,
    entry_bytes: u32,
    per_line: usize,
    separator: &'static str,
    template: &'static str,
    output: &'static str,
}

fn generate(s: &Shape, env: &Environment) {
    let n = 2 * s.q + 1;
    let (mut all, mut kinds) = (Vec::new(), Vec::new());
    for (kind, name) in KINDS.iter().enumerate() {
        let tables: Vec<Vec<i64>> = (s.e.0..=s.e.1).map(|e| table(kind, e, s.q)).collect();
        for e in s.probe.clone() {
            if e < s.e.0 {
                assert_eq!(table(kind, e, s.q), tables[0], "{name}: the table changes below E_MIN (e = {e})");
            } else if e > s.e.1 {
                assert_eq!(&table(kind, e, s.q), tables.last().unwrap(), "{name}: the table changes above E_MAX (e = {e})");
            }
        }
        // f(0) does not depend on e
        assert!(tables.iter().all(|t| t[s.q as usize] == tables[0][s.q as usize]));
        kinds.push(Kind { name, tables: tables.iter().zip(s.e.0..).map(|(t, e)| Table { e, rows: rows(t, s.per_line, s.separator) }).collect() });
        all.extend(tables);
    }
    let softmax: Vec<Vec<i64>> = (s.softmax_e.0..=s.softmax_e.1).map(|e| exp_table(e, n)).collect();
    for e in s.probe.clone() {
        if e < s.softmax_e.0 {
            assert_eq!(exp_table(e, n), softmax[0], "the table of exp changes below SOFTMAX_E_MIN");
        } else if e > s.softmax_e.1 {
            assert_eq!(&exp_table(e, n), softmax.last().unwrap(), "the table of exp changes above SOFTMAX_E_MAX");
        }
    }
    let top = 2i64.pow(SOFTMAX_BITS);
    assert!(softmax.iter().all(|t| t[0] == top && t.iter().all(|v| (0..=top).contains(v))));
    let (checksum, softmax_checksum) = (format!("0x{:016X}", fnv(&all, s.entry_bytes)), format!("0x{:016X}", fnv(&softmax, 2)));
    let text = env
        .get_template(s.template)
        .unwrap()
        .render(context! {
            q => s.q,
            entries => n,
            e_min => s.e.0,
            e_max => s.e.1,
            n_e => s.e.1 - s.e.0 + 1,
            n_kinds => KINDS.len(),
            checksum => checksum,
            softmax_e_min => s.softmax_e.0,
            softmax_e_max => s.softmax_e.1,
            softmax_n_e => s.softmax_e.1 - s.softmax_e.0 + 1,
            softmax_bits => SOFTMAX_BITS,
            softmax_checksum => softmax_checksum,
            kinds => kinds,
            softmax => softmax.iter().zip(s.softmax_e.0..).map(|(t, e)| Table { e, rows: rows(t, s.per_line, s.separator) }).collect::<Vec<_>>(),
        })
        .unwrap();
    let path = format!("{}/../../lib/tt-zkml/src/air/{}", env!("CARGO_MANIFEST_DIR"), s.output);
    std::fs::write(&path, text).unwrap_or_else(|e| panic!("{path}: {e}"));
    println!(
        "{}: checksum {checksum}, {} kinds x {} exponents x {n} entries; softmax {softmax_checksum}, {} exponents",
        s.output,
        KINDS.len(),
        s.e.1 - s.e.0 + 1,
        s.softmax_e.1 - s.softmax_e.0 + 1
    );
}

fn main() {
    let mut env = Environment::new();
    env.set_trim_blocks(true); // a line that is only a statement leaves no empty line
    env.set_lstrip_blocks(true);
    env.set_keep_trailing_newline(true);
    env.add_template("act_tables.rs.j2", include_str!("../templates/act_tables.rs.j2")).unwrap();
    env.add_template("act_tables_wide.rs.j2", include_str!("../templates/act_tables_wide.rs.j2")).unwrap();
    env.add_template("act_tables_exp.rs.j2", include_str!("../templates/act_tables_exp.rs.j2")).unwrap();
    // the activation exp, both widths, in a file of its own (the exponents of the other tables)
    let narrow = Shape { q: 127, e: (-3, 15), softmax_e: (0, 0), probe: -40..90, entry_bytes: 1, per_line: 20, separator: ", ", template: "", output: "" };
    let wide = Shape { q: 1023, e: (-3, 21), softmax_e: (0, 0), probe: -12..40, entry_bytes: 2, per_line: 40, separator: ",", template: "", output: "" };
    let shapes = vec![generate_exp(&narrow, "", "i8"), generate_exp(&wide, "wide", "i16")];
    let text = env.get_template("act_tables_exp.rs.j2").unwrap().render(context! { shapes => shapes }).unwrap();
    let path = format!("{}/../../lib/tt-zkml/src/air/act_tables_exp.rs", env!("CARGO_MANIFEST_DIR"));
    std::fs::write(&path, text).unwrap_or_else(|e| panic!("{path}: {e}"));
    // (the device has the same tables: the header of tt-core, from the same numbers)
    env.add_template("activation_tables_exp.hpp.j2", include_str!("../templates/activation_tables_exp.hpp.j2")).unwrap();
    let text = env.get_template("activation_tables_exp.hpp.j2").unwrap().render(context! { shapes => shapes }).unwrap();
    let path = format!("{}/../../../tt-core/src/common/activation_tables_exp.hpp", env!("CARGO_MANIFEST_DIR"));
    std::fs::write(&path, text).unwrap_or_else(|e| panic!("{path}: {e}"));
    if std::env::var("ONLY_EXP").is_ok() {
        return;
    }
    // the 7-bit activations: every exponent from -40 to 89 is checked
    generate(
        &Shape { q: 127, e: (-3, 15), softmax_e: (-4, 21), probe: -40..90, entry_bytes: 1, per_line: 20, separator: ", ", template: "act_tables.rs.j2", output: "act_tables.rs" },
        &env,
    );
    // the 10-bit activations
    generate(
        &Shape { q: 1023, e: (-3, 21), softmax_e: (-4, 24), probe: -12..40, entry_bytes: 2, per_line: 40, separator: ",", template: "act_tables_wide.rs.j2", output: "act_tables_wide.rs" },
        &env,
    );
}
