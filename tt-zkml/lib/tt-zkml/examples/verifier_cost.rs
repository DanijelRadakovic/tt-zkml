//! The cost of a verifier against the number of layers, with and without a bias and a skip connection on every layer (audit round 11).
//! `skip_shift` and `acc_exponent` each walk the chain of exponents from the first layer, and the verifier calls them for every layer:
//! quadratic in the number of layers. This measures what that costs next to the rest of a verification.
//!
//!     cargo run --release --features forgery --example verifier_cost [layers ...]
//!
//! No device: the witness is simulated on the CPU. Layers of 8 features with tanh, a batch of 1 row.
use std::time::Instant;

use tt_zkml::air::spec::{self, Activation, LayerSpec};
use tt_zkml::device::Dtype;
use tt_zkml::proof::{self, VerifyingKey, prove_witness};
use tt_zkml::witness::NetworkWitness;

fn floats(len: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (((s >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn network(layers: usize, extras: bool) -> NetworkWitness {
    let n = 8;
    let dims = vec![n; layers + 1];
    // (tanh on the hidden layers: bounded values with a fixed exponent, so that a chain of a thousand residual layers stays in range)
    let acts: Vec<Activation> = (0..layers).map(|l| if l + 1 < layers { Activation::Tanh } else { Activation::None }).collect();
    let x = floats(n, 1, 1.0);
    let w: Vec<Vec<f32>> = (0..layers).map(|l| floats(n * n, 10 + l as u32, 0.5)).collect();
    // a bias on every layer and every layer adds its own input (the shift is then the exponent of its weights)
    let b: Vec<Vec<f32>> = (0..layers).map(|l| if extras { floats(n, 5000 + l as u32, 0.25) } else { Vec::new() }).collect();
    let skips: Vec<Option<i32>> = (0..layers).map(|l| extras.then_some(l as i32 - 1)).collect();
    NetworkWitness::simulate_full(1, &dims, &acts, &x, &w, Dtype::F32, 7, &b, &skips).unwrap_or_else(|e| panic!("{layers} layers, extras {extras}: {e}"))
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn best<T>(reps: usize, mut f: impl FnMut() -> T) -> f64 {
    (0..reps).map(|_| { let t = Instant::now(); std::hint::black_box(f()); ms(t) }).fold(f64::MAX, f64::min)
}

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().expect("a number of layers")).collect();
    let depths = if args.is_empty() { vec![64, 128, 256, 512, 1024] } else { args };
    println!("| Layers | Bias and skip on every layer | validate_exponents | the chain alone, per layer | prove | key | verify with key | verify | chain / verify |");
    println!("|---|---|---|---|---|---|---|---|---|");
    for &layers in &depths {
        for extras in [false, true] {
            let w = network(layers, extras);
            let public = w.public_inputs();
            let t = Instant::now();
            let proof = prove_witness(&w).unwrap();
            let prove_ms = ms(t);
            let specs: Vec<LayerSpec> = proof.specs.clone();
            // what is quadratic: for every layer, the shift of its skip connection and the exponent of its accumulator
            let chain = best(5, || spec::validate_exponents(&specs).unwrap());
            let per_layer = best(5, || (0..specs.len()).map(|l| spec::skip_shift(&specs, l).unwrap_or(0) + spec::acc_exponent(&specs, l)).sum::<i64>());
            let t = Instant::now();
            let key = VerifyingKey::new(&public.model, 1).unwrap();
            let key_ms = ms(t);
            let with_key = best(3, || proof::verify_with_key(&proof, &key, &public.input).unwrap());
            let plain = best(2, || proof::verify(&proof, &public).unwrap());
            println!(
                "| {layers} | {} | {chain:.3} ms | {per_layer:.3} ms | {:.2} s | {key_ms:.1} ms | {with_key:.1} ms | {plain:.1} ms | {:.2} % |",
                if extras { "yes" } else { "no" },
                prove_ms / 1e3,
                100.0 * chain / with_key
            );
        }
    }
}
