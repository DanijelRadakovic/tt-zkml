//! What the parameters of the proof system cost: proving time, peak memory, proof size and verification time of one network, with the
//! parameters this library was built with (`proof.rs`: the blow-up, the number of queries, the proof of work).
//!
//!     cargo run --release --features forgery --example security_cost <batch> <widths, comma separated> [repetitions]
//!
//! One network per process (the peak memory is the process's). No device: the witness is simulated on the CPU. ReLU on every layer but
//! the last. `docs/security_cost.sh` builds the library with several settings and runs this for a few networks.
use std::time::Instant;

use tt_zkml::air::spec::Activation;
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

fn peak_rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok())))
        .map_or(0.0, |kb| kb / 1024.0)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let batch: usize = args[0].parse().expect("batch");
    let dims: Vec<usize> = args[1].split(',').map(|d| d.parse().expect("widths")).collect();
    let reps: usize = args.get(2).map_or(3, |r| r.parse().expect("repetitions"));
    let layers = dims.len() - 1;
    let acts: Vec<Activation> = (0..layers).map(|l| if l + 1 < layers { Activation::Relu } else { Activation::None }).collect();
    let x = floats(batch * dims[0], 1, 1.0);
    let w: Vec<Vec<f32>> = (0..layers).map(|l| floats(dims[l] * dims[l + 1], 10 + l as u32, (6.0 / dims[l] as f32).sqrt())).collect();
    let witness = NetworkWitness::simulate_with(batch, &dims, &acts, &x, &w, Dtype::F32).unwrap();
    let public = witness.public_inputs();
    let (mut prove_ms, mut verify_ms, mut key_ms, mut bytes) = (Vec::new(), Vec::new(), Vec::new(), 0);
    for _ in 0..reps {
        let t = Instant::now();
        let proof = prove_witness(&witness).unwrap();
        prove_ms.push(t.elapsed().as_secs_f64() * 1e3);
        bytes = proof.to_bytes().len();
        let t = Instant::now();
        proof::verify(&proof, &public).unwrap();
        verify_ms.push(t.elapsed().as_secs_f64() * 1e3);
        let key = VerifyingKey::new(&public.model, batch).unwrap();
        let t = Instant::now();
        proof::verify_with_key(&proof, &key, &public.input).unwrap();
        key_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let macs: usize = (0..layers).map(|l| batch * dims[l] * dims[l + 1]).sum();
    println!(
        "cost {{\"batch\":{batch},\"dims\":\"{}\",\"macs\":{macs},\"prove_ms\":{:.1},\"verify_ms\":{:.2},\"verify_with_key_ms\":{:.2},\"proof_kib\":{:.1},\"peak_rss_mib\":{:.0}}}",
        args[1],
        median(prove_ms),
        median(verify_ms),
        median(key_ms),
        bytes as f64 / 1024.0,
        peak_rss_mib()
    );
}
