//! The number of input features of a layer: 32,768 with 7-bit activations since 2026-12-18 (8192 before; 8192 still for a layer
//! with a skip connection, 2048 with 10-bit activations). No device.
//!
//! * the largest layer, with every input and every weight at its largest, is proven (the accumulator 127 * 127 * 32768 needs the
//!   largest shift, 22);
//! * the widest layer of VGG16 on ImageNet (25,088 inputs) with a bias, saturated, is proven;
//! * what is refused: one input more; a skip connection on a layer above 8192 inputs; a run whose accumulator passes
//!   127 * 2^22 (32,768 saturated inputs and a bias above 2^22); another exponent or another output for the largest layer.

use tt_zkml::air::spec::*;
use tt_zkml::device::Dtype;
use tt_zkml::proof::{self, prove_unchecked, prove_witness};
use tt_zkml::witness::NetworkWitness;

const NO: Option<i32> = Option::None;

/// One layer of `k` inputs and one output, every input and weight 127 (both exponents are 0), and a bias of `bias` units.
fn saturated(k: usize, bias: Option<f32>) -> Result<NetworkWitness, tt_zkml::witness::WitnessError> {
    let biases = bias.map(|b| vec![vec![b]]).unwrap_or_default();
    NetworkWitness::simulate_full(1, &[k, 1], &[Activation::None], &vec![127.0f32; k], &[vec![127.0f32; k]], Dtype::F32, BITS_NARROW, &biases, &[NO])
}

#[test]
fn the_largest_layer_is_proven() {
    assert_eq!((MAX_K, MAX_K_SKIP, MAX_K_WIDE, MAX_SHIFT), (32768, 8192, 2048, 22));
    let w = saturated(MAX_K, Option::None).unwrap();
    w.check().unwrap();
    let acc = 127i64 * 127 * 32768;
    assert_eq!((w.specs[0].ko, w.acc[0][0] as i64, w.out[0][0]), (-22, acc, 126));
    assert!(acc <= 127 << 22 && acc > 127 << 21);
    let t = std::time::Instant::now();
    let proof = prove_witness(&w).unwrap();
    let public = w.public_inputs();
    proof::verify(&proof, &public).unwrap();
    println!("32768 saturated inputs: accumulator {acc}, shift 22, proven and verified in {:.1} s, {} KiB", t.elapsed().as_secs_f64(), proof.to_bytes().len() / 1024);

    // another exponent or another output for it: refused
    for ko in [-21, -23, -20] {
        let mut forged = proof.clone();
        forged.specs[0].ko = ko;
        assert!(proof::verify(&forged, &public).is_err(), "the exponent {ko} verifies");
    }
    for d in [1, -1] {
        let mut forged = proof.clone();
        forged.bump_output(0, d);
        assert!(proof::verify(&forged, &public).is_err());
        let mut other = w.clone();
        other.out[0][0] += d as i32;
        assert!(other.check().is_err());
        assert!(prove_unchecked(&other).map_or(true, |p| proof::verify(&p, &public).is_err()));
    }
    // the accumulator one unit off (the dot product is what it is)
    let mut other = w.clone();
    other.acc[0][0] -= 1;
    assert!(other.check().is_err());
    assert!(prove_unchecked(&other).map_or(true, |p| proof::verify(&p, &public).is_err()));
}

#[test]
fn the_widest_layer_of_vgg16_on_imagenet_is_proven() {
    // 7 * 7 * 512 = 25,088 inputs, saturated, with a bias of 2^22 units: 404,644,352 + 4,194,304 <= 127 * 2^22
    let w = saturated(25088, Some(4194304.0)).unwrap();
    w.check().unwrap();
    assert_eq!((w.specs[0].ko, w.acc[0][0] as i64), (-22, 127 * 127 * 25088 + 4194304));
    proof::verify(&prove_witness(&w).unwrap(), &w.public_inputs()).unwrap();
    // and a negative one, with the same inputs: the accumulator is smaller, and so is the shift
    let w = saturated(25088, Some(-4194304.0)).unwrap();
    assert_eq!(w.specs[0].ko, -22);
    proof::verify(&prove_witness(&w).unwrap(), &w.public_inputs()).unwrap();
}

#[test]
fn beyond_the_limits_is_refused() {
    let spec = |k: usize, skip: Option<i32>, bits: u32| LayerSpec { m: 1, k, n: 1, act: Activation::None, ko: -22, kw: 0, kx: 0, bits, bias: false, skip_from: skip, zin: bits as i32, geo: Default::default(), input_from: Default::default(), wq: false };
    // the number of inputs
    assert!(validate(&[spec(MAX_K, NO, 7)]).is_ok());
    assert!(matches!(validate(&[spec(MAX_K + 1, NO, 7)]), Err(SpecError::TooLarge { k: 32769, .. })));
    assert!(matches!(validate(&[LayerSpec { ko: -20, ..spec(MAX_K_WIDE + 1, NO, 10) }]), Err(SpecError::TooLarge { .. })), "10-bit activations keep 2048");
    // (the simulation of a plain layer does not look at its shape: the check of the witness and the prover do)
    let over = saturated(MAX_K + 1, Option::None).unwrap();
    assert!(over.check().is_err() && prove_witness(&over).is_err(), "32,769 inputs have a proof");
    // a skip connection: 8192 inputs at most (4 - 4 - k - 4: the last layer has k inputs and adds the 4 outputs of the first)
    let net = |k: usize| [LayerSpec { n: 4, ..spec(4, NO, 7) }, LayerSpec { n: k, ..spec(4, NO, 7) }, LayerSpec { n: 4, ..spec(k, Some(0), 7) }];
    validate(&net(MAX_K_SKIP)).unwrap();
    validate(&[net(MAX_K)[0], net(MAX_K)[1], LayerSpec { skip_from: NO, ..net(MAX_K)[2] }]).unwrap();
    let e = validate(&net(MAX_K_SKIP + 1)).unwrap_err().to_string();
    assert!(e.contains("skip connection") && e.contains("8192"), "{e}");
    // an accumulator beyond what the largest shift covers: 32,768 saturated inputs and a bias. 2^22 - 32768 units still fit
    // (528,515,072 + 4,161,536 = 127 * 2^22); one unit more would need the shift 23: refused, with the exponent in the message
    let fits = saturated(MAX_K, Some(4161536.0)).unwrap();
    assert_eq!((fits.specs[0].ko, fits.acc[0][0] as i64), (-22, 127 << 22));
    proof::verify(&prove_witness(&fits).unwrap(), &fits.public_inputs()).unwrap();
    // (the simulation gives it the exponent it would need, -23; the check of the witness and the prover refuse that)
    let over = saturated(MAX_K, Some(4161537.0)).unwrap();
    assert_eq!((over.specs[0].ko, over.acc[0][0] as i64), (-23, (127 << 22) + 1));
    let e = over.check().expect_err("an accumulator above 127 * 2^22 passes the check").to_string();
    assert!(prove_witness(&over).is_err(), "the prover makes a proof with the shift 23");
    // (a prover that skips its checks may build one: the verifier does not take the statement)
    let made = prove_unchecked(&over);
    println!("a proof with the shift 23 made without the checks: {}", made.is_ok());
    assert!(made.map_or(true, |p| proof::verify(&p, &over.public_inputs()).is_err()), "SOUNDNESS: the verifier accepts the shift 23");
    println!("refused: {e}");
    // and nobody can state it: the shift 23 is not a statement
    assert!(validate(&[LayerSpec { ko: -23, bias: true, ..spec(MAX_K, NO, 7) }]).is_err());
}

/// FOUND AND FIXED 2026-12-18 (a soundness bug since 2026-12-15, when the largest shift of a 10-bit requantization became 20).
///
/// With 10-bit activations and a skip connection shifted by 20, the added activation at full scale is `1023 * 2^20`; a dot product
/// of the same sign on top passes `2^30`, and the accumulator, as a field element, is also the NEGATIVE number `acc - p`, which is
/// within the bound of the requantization at the shift 20. A prover presented the run with it, with the output -1017 where the
/// true one is positive, and the verifier accepted the proof.
///
/// Fixed by the statement: with 10-bit activations a skip connection is shifted by at most 19 (`MAX_SKIP_SHIFT_WIDE`), where the sum
/// and the accumulator cannot differ by the modulus. The forged proof is still made here, by a prover that skips its checks, and
/// must not verify; and the largest shift that is left, 19, has room (asserted in spec.rs, and checked with the numbers below).
#[test]
fn wide_skip_at_the_largest_shift_cannot_wrap() {
    use tt_zkml::witness::accumulate;
    const P: i64 = (1 << 31) - 1;
    let k = 64usize;
    // the run at the shift 19, which is supported: weights of 127 * 2^-19
    let x = vec![1023.0f32; k];
    let w19 = NetworkWitness::simulate_full(1, &[k, k], &[Activation::None], &x, &[vec![127.0f32 * 2f32.powi(-19); k * k]], Dtype::F32, BITS_WIDE, &[], &[Some(-1)]).unwrap();
    assert_eq!(skip_shift(&w19.specs, 0), Some(19));
    w19.check().unwrap();
    proof::verify(&prove_witness(&w19).unwrap(), &w19.public_inputs()).unwrap();
    // the same run with weights of 127 * 2^-20 (the shift 20) is not a statement any more
    let e = NetworkWitness::simulate_full(1, &[k, k], &[Activation::None], &x, &[vec![127.0f32 * 2f32.powi(-20); k * k]], Dtype::F32, BITS_WIDE, &[], &[Some(-1)]).err().expect("the shift 20 runs").to_string();
    assert!(e.contains("at most 19"), "{e}");

    // the forged run, built by hand: the witness of the shift 19 with the weights halved (their exponent is one more, the same integers)
    let mut forged = w19.clone();
    forged.specs[0].kw += 1;
    forged.w_float[0].iter_mut().for_each(|v| *v /= 2.0);
    assert_eq!(skip_shift(&forged.specs, 0), Some(20));
    let sources = [forged.q_x0.clone()];
    let acc = accumulate(&forged.specs, 0, &forged.q_x0, &forged.q_w[0], &[], &[&sources[0][..]])[0] as i64;
    assert_eq!(acc, (1023i64 << 20) + k as i64 * 1023 * 127);
    let wrapped = acc - P;
    assert!(acc > 1 << 30 && wrapped.abs() <= 1023 << 20, "(the accumulator is beyond 2^30, and as a negative number within the bound of the shift 20)");
    forged.specs[0].ko = -20;
    let out = -(((-wrapped) as f64 / (1u64 << 20) as f64).round() as i32);
    forged.acc[0].iter_mut().for_each(|v| *v = wrapped as i32);
    for t in [&mut forged.pre, &mut forged.out] {
        t[0].iter_mut().for_each(|v| *v = out);
    }
    assert!(forged.check().is_err());
    let public = forged.public_inputs();
    let made = prove_unchecked(&forged);
    println!("accumulator {acc} = {wrapped} in the field; the forged proof (output {out}) was made: {}", made.is_ok());
    let p = made.expect("the constraints of the forged trace hold: this is why the statement has to be refused");
    let verdict = proof::verify(&p, &public);
    println!("the verifier: {verdict:?}");
    assert!(verdict.is_err(), "SOUNDNESS: a wrapped accumulator verifies (10 bits, skip shift 20)");

    // the room at the largest shifts that are left: the sum of the matmul constraint and the accumulator cannot differ by p
    let wide = (1023i64 << MAX_SKIP_SHIFT_WIDE) + 1023 * 127 * MAX_K_WIDE as i64 + (1 << 23) + (1023i64 << MAX_SHIFT_WIDE);
    let narrow_skip = (127i64 << MAX_SKIP_SHIFT) + 127 * 127 * MAX_K_SKIP as i64 + (1 << 23) + (127i64 << MAX_SHIFT);
    let narrow = 127i64 * 127 * MAX_K as i64 + (1 << 23) + (127i64 << MAX_SHIFT);
    assert!(wide < P && narrow_skip < P && narrow < P, "{wide} {narrow_skip} {narrow}");
    assert_eq!((max_skip_shift(BITS_WIDE), max_skip_shift(BITS_NARROW)), (19, 20));
}

/// The size of a tensor: `2^26` elements (2026-12-18; `2^24` before). The range lookups do not decide any more: they are spread
/// over copies of the range table (the same day), each used less than p times.
#[test]
fn the_size_of_a_tensor_and_the_lookup_budget() {
    use tt_zkml::air::kind::check_lookup_budget;
    use tt_zkml::air::layout;
    assert_eq!(MAX_TENSOR_ELEMENTS, 1 << 26);
    let spec = |k: usize, n: usize| LayerSpec { m: 1, k, n, act: Activation::Relu, ko: -10, kw: 0, kx: 0, bits: 7, bias: true, skip_from: NO, zin: 7, geo: Default::default(), input_from: Default::default(), wq: false };
    // within both: 16,384 x 4096 and 32,768 x 2048 (2^26 weights), 8192 x 8192
    for (k, n) in [(16384, 4096), (32768, 2048), (8192, 8192), (25088, 2048)] {
        validate(&[spec(k, n)]).unwrap_or_else(|e| panic!("{k} x {n}: {e}"));
        check_lookup_budget(&layout(&[spec(k, n)])).unwrap_or_else(|e| panic!("{k} x {n}: {e}"));
    }
    // beyond the size: one row more than 2^26, and the widest layer of VGG16 on ImageNet
    for (k, n) in [(16385, 4096), (25088, 4096), (32768, 4096)] {
        let e = validate(&[spec(k, n)]).unwrap_err().to_string();
        assert!(e.contains("more than 67108864 elements"), "{k} x {n}: {e}");
        // (its lookups, 3.5 billion, would have their copies of the range table: it is the size that refuses it)
        check_lookup_budget(&layout(&[spec(k, n)])).unwrap_or_else(|e| panic!("{k} x {n}: {e}"));
    }
    // the commitment that holds the quantized weights has a limit of its own for them, 2^28: the layer of VGG16, and 32,768 x 8192
    assert_eq!(MAX_QUANTIZED_WEIGHTS, 1 << 28);
    let quantized = |k: usize, n: usize| LayerSpec { wq: true, ..spec(k, n) };
    for (k, n) in [(25088, 4096), (32768, 4096), (32768, 8192)] {
        validate(&[quantized(k, n)]).unwrap_or_else(|e| panic!("{k} x {n}: {e}"));
        check_lookup_budget(&layout(&[quantized(k, n)])).unwrap_or_else(|e| panic!("{k} x {n}: {e}"));
    }
    assert!(validate(&[quantized(32768, 8193)]).unwrap_err().to_string().contains("more than 268435456 elements"));
    // (the other tensors of the layer keep their limit: 2^26 + 1 outputs)
    assert!(validate(&[LayerSpec { m: 8193, ..quantized(16, 8192) }]).unwrap_err().to_string().contains("more than 67108864 elements"));
    // two layers of 2^26 weights: more than p range lookups in one statement, in four copies of the table
    let two = [spec(16384, 4096), LayerSpec { n: 16384, ..spec(4096, 16384) }];
    validate(&two).unwrap();
    let kinds = layout(&two);
    check_lookup_budget(&kinds).unwrap();
    assert!(tt_zkml::air::range_lookups(&kinds) > (1 << 31) && kinds.iter().any(|k| matches!(k, tt_zkml::air::Kind::Table { groups } if *groups >= 3)));
}

/// A layer of `2^26` weights (16,384 x 4096), proven and verified: the largest weight tensor a statement can have. Tens of GiB
/// and minutes: not part of the ordinary run.
///     cargo test --release --features forgery --test r18_inputs largest_weight -- --ignored --nocapture
#[test]
#[ignore]
fn the_largest_weight_tensor_is_proven() {
    // (K: another number of inputs, e.g. the 25,088 of the first fully connected layer of VGG16 on ImageNet)
    let env = |name: &str, default: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    let (k, n) = (env("K", 16384), env("N", 4096));
    let lcg = |seed: u64, len: usize, scale: f32| -> Vec<f32> {
        let mut s = seed | 1;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    };
    let (x, wt) = (lcg(3, k, 1.0), lcg(5, k * n, (6.0 / k as f32).sqrt()));
    let rss = || std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()))).unwrap_or(0.0) / 1048576.0;
    let w = NetworkWitness::simulate_full(1, &[k, n], &[Activation::Relu], &x, &[wt], Dtype::F32, BITS_NARROW, &[], &[NO]).unwrap();
    // (QUANTIZED=1: against the commitment that holds the quantized weights, whose proof has no quantization of the weights)
    let w = if std::env::var("QUANTIZED").is_ok() { w.for_quantized_commitment() } else { w };
    w.check().unwrap();
    // (KEPT=1: the committed tree of the model is built once, before the proof, and handed to it: `ProverModel`)
    let kept = std::env::var("KEPT").is_ok().then(|| {
        let t = std::time::Instant::now();
        let file = tt_zkml::modelfile::ModelFile { dtype: Dtype::F32, layers: vec![tt_zkml::Layer::new(k as u32, n as u32, Activation::Relu)], weights: vec![w.w_float[0].clone()], activation_bits: 7, biases: Vec::new() };
        let kept = if std::env::var("QUANTIZED").is_ok() { proof::ProverModel::new_quantized(&file) } else { proof::ProverModel::new(&file) }.unwrap();
        println!("the tree of the model built once in {:.1} s", t.elapsed().as_secs_f64());
        kept
    });
    let t = std::time::Instant::now();
    let proof = match &kept {
        Some(kept) => kept.prove_witness(&w).unwrap(),
        None => prove_witness(&w).unwrap(),
    };
    println!("{k} x {n} = {} weights: proven in {:.1} s, {:.0} MiB, peak memory {:.0} GiB", k * n, t.elapsed().as_secs_f64(), proof.to_bytes().len() as f64 / 1048576.0, rss());
    let t = std::time::Instant::now();
    let inputs = w.public_inputs();
    let committed = t.elapsed().as_secs_f64();
    proof::verify(&proof, &inputs).unwrap();
    println!("model committed in {committed:.0} s, verified in {:.0} s (with the key built for it); peak memory of the whole run {:.0} GiB", t.elapsed().as_secs_f64() - committed, rss());
}
