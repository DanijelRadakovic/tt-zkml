//! Review round 11, scope: the generated activation tables and the leaky ReLU. No device.
//!
//! (Since 2026-12-19 also the tables of the activation exp, `activation_tables_exp.hpp`: until then the Rust generator wrote that
//! header too.) The tables have two generators since 2026-12-16, written and run independently: `tt-core/bin/gen_activation_tables` (C++, MPFR)
//! writes the headers of the device, `tt-zkml/bin/gen-act-tables` (Rust, rug) the files of this crate. The comparison below, entry for
//! entry, is what says that the two agree. (At the time of the review one Python script wrote both.)
//!
//! The independent recomputation of every entry (Python `decimal`, 120 digits) lives outside the repository
//! (`r11_tables_scratch/recompute.py`); what is kept here is what can be checked from the crate alone: the Rust tables against the C++
//! header files as committed, entry for entry; the properties the circuit relies on; the leaky ReLU against exact integer arithmetic and
//! against the C++ `leaky_negative` (a hash produced by `r11_tables_scratch/leaky.cpp`, compiled from `common/activation.hpp`).

use tt_zkml::air::act::{self, tables, wide_tables};
use tt_zkml::air::spec::Activation;

/// The constants and the arrays of a generated C++ header: `(name -> value, name -> flat entries)`.
fn parse_cpp(name: &str) -> (Vec<(String, i128)>, Vec<(String, Vec<i64>)>) {
    let path = format!("{}/../../../tt-core/src/common/{name}", env!("CARGO_MANIFEST_DIR"));
    let src = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let (mut consts, mut arrays, mut current): (Vec<(String, i128)>, Vec<(String, Vec<i64>)>, Option<usize>) = (vec![], vec![], None);
    for line in src.lines() {
        let line = line.split("//").next().unwrap().trim();
        if let Some(rest) = line.strip_prefix("constexpr ") {
            let (lhs, rhs) = rest.split_once('=').unwrap();
            let v = rhs.trim().trim_end_matches(';').trim_end_matches("ull");
            let v = if let Some(h) = v.strip_prefix("0x") { i128::from_str_radix(h, 16).unwrap() } else { v.parse().unwrap() };
            consts.push((lhs.split_whitespace().last().unwrap().to_string(), v));
        } else if let Some(rest) = line.strip_prefix("inline constexpr ") {
            let n = rest.split_whitespace().nth(1).unwrap().split('[').next().unwrap().to_string();
            arrays.push((n, vec![]));
            current = Some(arrays.len() - 1);
        } else if line == "};" {
            current = None;
        } else if let Some(i) = current {
            arrays[i].1.extend(line.split(',').map(str::trim).filter(|t| !t.is_empty() && *t != "{" && *t != "}").map(|t| t.parse::<i64>().unwrap()));
        }
    }
    (consts, arrays)
}

fn get(c: &[(String, i128)], k: &str) -> i128 {
    c.iter().find(|(n, _)| n == k).unwrap_or_else(|| panic!("no constant {k}")).1
}

/// The Rust tables are the C++ ones: constants, counts, order and every entry (316,073 values).
#[test]
fn rust_and_cpp_tables_are_identical() {
    let (c, a) = parse_cpp("activation_tables.hpp");
    assert_eq!((get(&c, "E_MIN"), get(&c, "E_MAX"), get(&c, "N_E"), get(&c, "N_KINDS")), (tables::E_MIN as i128, tables::E_MAX as i128, tables::N_E as i128, tables::N_KINDS as i128));
    assert_eq!((get(&c, "SOFTMAX_E_MIN"), get(&c, "SOFTMAX_E_MAX"), get(&c, "SOFTMAX_N_E"), get(&c, "SOFTMAX_BITS")), (tables::SOFTMAX_E_MIN as i128, tables::SOFTMAX_E_MAX as i128, tables::SOFTMAX_N_E as i128, tables::SOFTMAX_BITS as i128));
    assert_eq!((get(&c, "CHECKSUM"), get(&c, "SOFTMAX_CHECKSUM")), (tables::CHECKSUM as i128, tables::SOFTMAX_CHECKSUM as i128));
    assert_eq!(a.len(), 2);
    assert_eq!((a[0].0.as_str(), a[1].0.as_str()), ("TABLES", "SOFTMAX_TABLES"));
    let rust: Vec<i64> = tables::TABLES.iter().flatten().flatten().map(|&v| v as i64).collect();
    assert_eq!(rust.len(), 4 * 19 * 255);
    assert!(a[0].1 == rust, "narrow TABLES differ");
    let rust: Vec<i64> = tables::SOFTMAX_TABLES.iter().flatten().map(|&v| v as i64).collect();
    assert_eq!(rust.len(), 26 * 255);
    assert!(a[1].1 == rust, "narrow SOFTMAX_TABLES differ");

    let (c, a) = parse_cpp("activation_tables_wide.hpp");
    assert_eq!((get(&c, "Q"), get(&c, "ENTRIES")), (wide_tables::Q as i128, wide_tables::ENTRIES as i128));
    assert_eq!((get(&c, "E_MIN"), get(&c, "E_MAX"), get(&c, "N_E"), get(&c, "N_KINDS")), (wide_tables::E_MIN as i128, wide_tables::E_MAX as i128, wide_tables::N_E as i128, wide_tables::N_KINDS as i128));
    assert_eq!((get(&c, "SOFTMAX_E_MIN"), get(&c, "SOFTMAX_E_MAX"), get(&c, "SOFTMAX_N_E"), get(&c, "SOFTMAX_BITS")), (wide_tables::SOFTMAX_E_MIN as i128, wide_tables::SOFTMAX_E_MAX as i128, wide_tables::SOFTMAX_N_E as i128, wide_tables::SOFTMAX_BITS as i128));
    assert_eq!((get(&c, "CHECKSUM"), get(&c, "SOFTMAX_CHECKSUM")), (wide_tables::CHECKSUM as i128, wide_tables::SOFTMAX_CHECKSUM as i128));
    let rust: Vec<i64> = wide_tables::TABLES.iter().flatten().flatten().map(|&v| v as i64).collect();
    assert_eq!(rust.len(), 4 * 25 * 2047);
    assert!(a[0].1 == rust, "wide TABLES differ");
    let rust: Vec<i64> = wide_tables::SOFTMAX_TABLES.iter().flatten().map(|&v| v as i64).collect();
    assert_eq!(rust.len(), 29 * 2047);
    assert!(a[1].1 == rust, "wide SOFTMAX_TABLES differ");
}

/// The activation exp: the header of the device (from the C++ generator) has the tables and the exponents of the output that the
/// circuit has (from the Rust generator), for both widths: the checksums, the exponents, every entry.
#[test]
fn rust_and_cpp_exp_tables_are_identical() {
    use tt_zkml::air::act::exp_tables;
    let (_, a) = parse_cpp("activation_tables_exp.hpp");
    let names: Vec<&str> = a.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["EXP_E_OUT", "EXP_TABLES", "EXP_E_OUT", "EXP_TABLES"]);
    // (the exponents and the checksums are on one line each, in the order of the two namespaces: 7 bits, then 10)
    let path = format!("{}/../../../tt-core/src/common/activation_tables_exp.hpp", env!("CARGO_MANIFEST_DIR"));
    let src = std::fs::read_to_string(&path).unwrap();
    let e_out: Vec<Vec<i64>> = src
        .lines()
        .filter(|l| l.starts_with("inline constexpr") && l.contains(" EXP_E_OUT["))
        .map(|l| l.split('{').nth(1).unwrap().split('}').next().unwrap().split(',').map(|v| v.trim().parse().unwrap()).collect())
        .collect();
    let checksums: Vec<u64> = src
        .lines()
        .filter(|l| l.starts_with("constexpr") && l.contains(" EXP_CHECKSUM = "))
        .map(|l| u64::from_str_radix(l.split("0x").nth(1).unwrap().trim_end_matches(';').trim_end_matches("ull"), 16).unwrap())
        .collect();
    assert_eq!(checksums, [exp_tables::CHECKSUM, exp_tables::wide::CHECKSUM]);
    assert_eq!(e_out.len(), 2);
    assert_eq!(e_out[0], exp_tables::EXP_E_OUT.iter().map(|&v| v as i64).collect::<Vec<_>>());
    assert_eq!(e_out[1], exp_tables::wide::EXP_E_OUT.iter().map(|&v| v as i64).collect::<Vec<_>>());
    let narrow: Vec<i64> = exp_tables::EXP_TABLES.iter().flatten().map(|&v| v as i64).collect();
    assert_eq!(narrow.len(), 19 * 255);
    assert!(a[1].1 == narrow, "the 7-bit tables of exp differ");
    let wide: Vec<i64> = exp_tables::wide::EXP_TABLES.iter().flatten().map(|&v| v as i64).collect();
    assert_eq!(wide.len(), 25 * 2047);
    assert!(a[3].1 == wide, "the 10-bit tables of exp differ");
}

/// What the circuit and the chain of exponents rely on, on the rows the table component is built from (`table_rows_bits`).
#[test]
fn the_tables_have_the_properties_the_circuit_relies_on() {
    let kinds = [Activation::Sigmoid, Activation::Tanh, Activation::Swish, Activation::Gelu];
    for (bits, q) in [(7u32, 127i32), (10, 1023)] {
        for (k, act) in kinds.iter().enumerate() {
            let n = act.n_tables_bits(bits);
            assert_eq!(n, if bits == 10 { 25 } else { 19 });
            assert!(act.table_rows_bits(n, bits).is_none());
            for index in 0..n {
                let rows = act.table_rows_bits(index, bits).unwrap();
                assert_eq!(rows.len(), 2 * q as usize + 1);
                let t: Vec<i32> = rows.iter().map(|r| r.1).collect();
                for (i, &(r, v)) in rows.iter().enumerate() {
                    assert_eq!(r, i as i32 - q); // the key is r
                    assert!(v.abs() <= q);
                    if k >= 2 {
                        assert!(v.abs() <= r.abs() && v * r >= 0, "{act:?} bits {bits} index {index} r {r}: {v}"); // keeps the exponent; the sign of r or 0
                    }
                    if k == 0 {
                        // 1 - s(x) in table units, except where s(x) is clamped to q (then the other side is 0)
                        let w = t[t.len() - 1 - i];
                        assert!(v >= 0 && (v + w == q + 1 || (v.max(w), v.min(w)) == (q, 0)));
                    }
                    if k == 1 {
                        assert_eq!(v, -t[t.len() - 1 - i]); // odd
                    }
                }
                assert_eq!(t[q as usize], if k == 0 { (q + 1) / 2 } else { 0 }); // T[0] does not depend on the exponent
                if k < 2 {
                    assert!(t.windows(2).all(|w| w[0] <= w[1]));
                } else {
                    assert!(t[q as usize..].windows(2).all(|w| w[0] <= w[1]));
                }
            }
            // the clamped ends: saturated below, r * f(0) rounded up above (never a tie: r / 2 + a positive term)
            let (first, last) = (act.table_bits(0, bits).unwrap(), act.table_bits(n - 1, bits).unwrap());
            for r in -q..=q {
                let (lo, hi) = (first[(r + q) as usize], last[(r + q) as usize]);
                let (want_lo, want_hi) = match k {
                    0 => (if r < 0 { 0 } else if r == 0 { (q + 1) / 2 } else { q }, (q + 1) / 2),
                    1 => (q * r.signum(), 0),
                    _ => (r.max(0), (r + 1).div_euclid(2)),
                };
                assert_eq!((lo, hi), (want_lo, want_hi), "{act:?} bits {bits} r {r}");
            }
        }
        // the softmax's tables of exp
        let n = Activation::Softmax.n_tables_bits(bits);
        assert_eq!(n, if bits == 10 { 29 } else { 26 });
        let mut prev: Option<Vec<i32>> = None;
        for index in 0..n {
            let rows = Activation::Softmax.table_rows_bits(index, bits).unwrap();
            assert_eq!(rows.len(), 2 * q as usize + 1);
            assert_eq!(rows[0], (0, 4096));
            assert!(rows.iter().enumerate().all(|(d, r)| r.0 == d as i32 && (0..=4096).contains(&r.1)));
            assert!(rows.windows(2).all(|w| w[0].1 >= w[1].1)); // non-increasing in d
            let t: Vec<i32> = rows.iter().map(|r| r.1).collect();
            if let Some(p) = &prev {
                assert!(p.iter().zip(&t).all(|(a, b)| a <= b)); // non-decreasing in e
            }
            prev = Some(t);
        }
        let first = Activation::Softmax.table_rows_bits(0, bits).unwrap();
        assert!(first[1..].iter().all(|r| r.1 == 0)); // a hard maximum below the range: 0 is an entry, and the sum is still >= 4096
        assert!(prev.unwrap().iter().all(|&v| v == 4096)); // the uniform distribution above
        // rows of zeros in the table of exp never make the sum 0, and a full row of the largest entries is 2^22
        let r: Vec<i32> = (0..1024).map(|j| if j == 0 { q } else { -q }).collect();
        let out = act::softmax_row_bits(0, &r, bits).unwrap();
        assert!(out[0] == q && out[1..].iter().all(|&v| v == 0));
        let out = act::softmax_row_bits(n - 1, &r, bits).unwrap();
        assert!(out.iter().all(|&v| v == if bits == 10 { 1 } else { 0 })); // (k * 4096 + 2^22) / 2^23, k = 2048 / 256
    }
}

/// `-RNE(mag * slope)` in exact integers, written independently of `act::leaky_negative`: the slope as a fraction `num / 2^den`.
fn leaky_exact(mag: u32, slope: f32) -> i32 {
    let bits = slope.to_bits();
    let (e, f) = ((bits >> 23) & 0xff, (bits & 0x7f_ffff) as u128);
    let (num, den) = if e == 0 { (f, 149u32) } else { (f | (1 << 23), 150 - e) }; // den >= 23 for a slope <= 1
    let v = mag as u128 * num; // < 2^34
    if den > 100 {
        return 0; // v / 2^den < 2^-66
    }
    let (fl, rem, half) = (v >> den, v & ((1u128 << den) - 1), 1u128 << (den - 1));
    -((fl + (rem > half || (rem == half && fl & 1 == 1)) as u128) as i32)
}

/// The slopes of `r11_tables_scratch/leaky.cpp`, in its order.
fn slopes() -> Vec<u32> {
    let mut s: Vec<u32> = vec![0, 0x3f80_0000, 0x3c23_d70a, 0x3dcc_cccd, 0x3e4c_cccd, 0x3e80_0000, 0x3e99_999a, 0x3f00_0000, 0x3eaa_aaab, 0x3f7f_ffff, 0x3eff_ffff, 0x3f00_0001, 1, 0x007f_ffff, 0x0080_0000, 0x3f40_0000];
    for k in 1u32..=149 {
        let b = if k <= 126 { (127 - k) << 23 } else { 1 << (149 - k) };
        s.push(b);
        if b > 1 {
            s.push(b - 1);
        }
        s.push(b + 1);
        if k <= 126 {
            s.push(b | 0x0040_0000);
        }
    }
    let mut x = 12345u32;
    for _ in 0..1500 {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        s.push(((x as u64 * 0x3f80_0001u64) >> 32) as u32);
    }
    for _ in 0..1500 {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        s.push(((x >> 8) as f32 / 16_777_216.0).to_bits());
    }
    s
}

/// 3588 slopes in `[0, 1]` (0, 1, 0.01, 0.1, 1/3, every power of two down to the smallest subnormal and its neighbours, random ones) on every
/// `r` of both widths: the crate's leaky ReLU is the exact `RNE`, the f64 product agrees, and the hash of all tables is the one the C++
/// `activation::table_wide(Lut::Leaky, ..)` gives for the same slopes (g++ -O2 and clang++ -O0, 2026-12-09).
#[test]
fn the_leaky_relu_is_exact_and_the_same_as_in_cpp() {
    const CPP_HASH: u64 = 0xA9D6_FE4E_BE8A_9A64;
    let fnv = |h: u64, v: u16| ((h ^ (v & 0xff) as u64).wrapping_mul(0x0000_0100_0000_01B3) ^ (v >> 8) as u64).wrapping_mul(0x0000_0100_0000_01B3);
    let (mut h, mut ties, list) = (0xCBF2_9CE4_8422_2325u64, 0u32, slopes());
    assert_eq!(list.len(), 3588);
    assert_eq!(f32::from_bits(list[2]), 0.01);
    for &b in &list {
        let slope = f32::from_bits(b);
        let act = Activation::LeakyRelu(slope);
        assert!(act.validate().is_ok(), "{slope}");
        let (wide, narrow) = (act.table_bits(0, 10).unwrap(), act.table_bits(0, 7).unwrap());
        assert_eq!((wide.len(), narrow.len(), act.n_tables_bits(10), act.n_tables_bits(7)), (2047, 255, 1, 1));
        assert!(act.table_bits(1, 10).is_none() && act.table_bits(1, 7).is_none());
        for r in -1023i32..=1023 {
            let v = wide[(r + 1023) as usize];
            let want = if r >= 0 { r } else { leaky_exact(r.unsigned_abs(), slope) };
            assert_eq!(v, want, "slope {slope} ({b:#x}) r {r}");
            // the product is exact in f64 (10 bits times 24 bits)
            let p = r.unsigned_abs() as f64 * slope as f64;
            if r < 0 {
                assert_eq!(v, -(p.round_ties_even() as i32));
                ties += (p.fract() == 0.5) as u32;
            }
            assert!(v.abs() <= r.abs() && v * r >= 0);
            if r.abs() <= 127 {
                assert_eq!(narrow[(r + 127) as usize], v);
                for e in [-9i64, 0, 30] {
                    assert_eq!(act.apply(e, r), Some(v)); // no exponent in it
                }
            }
            h = fnv(h, v as i16 as u16);
        }
        assert!(wide.windows(2).all(|w| w[0] <= w[1]));
    }
    assert!(ties > 2000, "{ties} ties"); // the rounding of a tie is exercised
    assert_eq!(h, CPP_HASH, "{h:#018X}");
    // the ends
    let t = |s: f32| Activation::LeakyRelu(s).table_bits(0, 10).unwrap();
    assert!(t(0.0).iter().enumerate().all(|(i, &v)| v == (i as i32 - 1023).max(0)));
    assert!(t(1.0).iter().enumerate().all(|(i, &v)| v == i as i32 - 1023));
    assert_eq!((t(0.01)[1023 - 50], t(0.01)[1023 - 51], t(0.01)[1023 - 150], t(0.5)[1023 - 1021], t(0.5)[1023 - 1023]), (0, -1, -1, -510, -512)); // 0.01f32 is just below 1/100 (50 * slope < 1/2); ties to even
    // slopes that are not valid have no table
    for bad in [-0.0f32, -0.5, 1.000_000_1, 2.0, f32::NAN, f32::INFINITY] {
        assert!(Activation::LeakyRelu(bad).table_bits(0, 10).is_none() && Activation::LeakyRelu(bad).table(0).is_none(), "{bad}");
    }
}
