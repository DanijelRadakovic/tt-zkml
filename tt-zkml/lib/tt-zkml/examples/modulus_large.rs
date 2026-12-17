// The four largest MLPs of Modulus Labs' "The Cost of Intelligence" on the device (a batch of 32), against the CPU execution.
//
//     cargo run --release --example modulus_large        (reads benchmarks/modulus/architectures.txt; PROVE=1: also prove the
//     device's execution and verify the proof: minutes and more than 100 GiB of memory per network; ONLY=<name>: one of them)
//
// Their layers do not fit the L1 of the cores of the ordinary program of fully connected networks at once; the model then runs
// as the one program that keeps the output of every layer in DRAM and takes a layer in pieces (`Model::forward` does that by
// itself). The widths are padded with zeros to multiples of 32, a bias on every layer, ReLU on all but the last, generated weights.
use std::time::Instant;

use tt_zkml::modelfile::ModelFile;
use tt_zkml::proof;
use tt_zkml::witness::{NetworkWitness, PublicInputs};
use tt_zkml::{device, Activation, Device, Dtype, Layer, Model};

fn lcg(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            lo + ((s >> 40) as f32 / (1u64 << 24) as f32) * (hi - lo)
        })
        .collect()
}

fn main() {
    let file = std::env::args().nth(1).unwrap_or_else(|| concat!(env!("CARGO_MANIFEST_DIR"), "/../../../benchmarks/modulus/architectures.txt").to_string());
    let text = std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("{file}: {e}"));
    device::check_abi().unwrap();
    let dev = Device::open(0).unwrap();
    let batch = 32usize;
    let only = std::env::var("ONLY").ok();
    for name in ["FC_7770136_params", "FC_11216646_params", "FC_14773663_params", "FC_18252933_params"] {
        if only.as_ref().is_some_and(|o| o != name) {
            continue;
        }
        let line = text.lines().find(|l| l.split_whitespace().nth(1) == Some(name)).unwrap_or_else(|| panic!("{name} is not in {file}"));
        let widths: Vec<usize> = line.split_whitespace().nth(3).unwrap().split(',').map(|w| w.parse().unwrap()).collect();
        let padded: Vec<u32> = widths.iter().map(|w| w.div_ceil(32) as u32 * 32).collect();
        let n = padded.len() - 1;
        let layers: Vec<Layer> = (0..n).map(|l| Layer::new(padded[l], padded[l + 1], if l + 1 == n { Activation::None } else { Activation::Relu }).with_bias()).collect();
        // the weights of the real widths, zeros in the padding
        let weights: Vec<Vec<f32>> = (0..n)
            .map(|l| {
                let (k, o, kp, op) = (widths[l], widths[l + 1], padded[l] as usize, padded[l + 1] as usize);
                let scale = (6.0 / k as f32).sqrt();
                let real = lcg(100 + l as u64, k * o, -scale, scale);
                let mut w = vec![0f32; kp * op];
                for i in 0..k {
                    w[i * op..i * op + o].copy_from_slice(&real[i * o..(i + 1) * o]);
                }
                w
            })
            .collect();
        let biases: Vec<Vec<f32>> = (0..n)
            .map(|l| {
                let mut b = lcg(700 + l as u64, widths[l + 1], -0.1, 0.1);
                b.resize(padded[l + 1] as usize, 0.0);
                b
            })
            .collect();
        let params: usize = (0..n).map(|l| widths[l] * widths[l + 1] + widths[l + 1]).sum();
        let m = ModelFile { dtype: Dtype::F32, layers, weights, activation_bits: 7, biases };
        let mut x = vec![0f32; batch * padded[0] as usize];
        for (r, row) in lcg(9, batch * widths[0], -1.0, 1.0).chunks(widths[0]).enumerate() {
            x[r * padded[0] as usize..][..widths[0]].copy_from_slice(row);
        }
        println!("{name}: {n} layers, {params} parameters, the widest layer {} x {}", widths.iter().max().unwrap(), widths.iter().max().unwrap());
        let t = Instant::now();
        let wit = NetworkWitness::simulate_model(&m, batch, &x).unwrap();
        let reference_s = t.elapsed().as_secs_f64();
        let mut model = Model::new(&dev, &m.layers, m.dtype).unwrap();
        model.load_parameters_with(&m.weights, &m.biases).unwrap();
        let mut trace = model.forward(&x, batch as u32).unwrap_or_else(|e| panic!("{name}: {}", e.message.lines().next().unwrap_or("")));
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            trace = model.forward(&x, batch as u32).unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        let mut mismatches = (trace.scaler_x != 2f32.powi(wit.specs[0].kx)) as usize;
        for (l, lt) in trace.layers.iter().enumerate() {
            mismatches += lt.acc_values().iter().zip(&wit.acc[l]).filter(|(a, b)| a != b).count() + lt.acc.len().abs_diff(wit.acc[l].len());
            mismatches += (lt.scaler_w != 2f32.powi(wit.specs[l].kw)) as usize + (lt.scaler_out != 2f32.powi(wit.specs[l].ko)) as usize;
        }
        mismatches += trace.output_values().iter().zip(wit.output()).filter(|(a, b)| a != b).count();
        println!("{name}: device against the library's CPU execution: {mismatches} differences in the scalers, the accumulators of every layer and the output");
        let macs: usize = wit.specs.iter().map(|s| s.m * s.k * s.n).sum();
        println!("{name}: {:.0} M multiply-adds for the batch (the padded widths)", macs as f64 / 1e6);
        if std::env::var("PROVE").is_ok() {
            let t = Instant::now();
            let p = proof::prove(&m, &x, &trace).unwrap();
            let prove_s = t.elapsed().as_secs_f64();
            let t = Instant::now();
            proof::verify(&p, &PublicInputs::new(&m, &x).unwrap()).unwrap();
            println!("{name}: the device's trace proven in {prove_s:.1} s ({:.1} MiB), verified in {:.1} s; the proven output is the device's: {}", p.to_bytes().len() as f64 / 1048576.0, t.elapsed().as_secs_f64(), p.output == trace.dequantized_output());
        }
        println!("{name}: device, Model::forward for {batch} inputs ({}): {:.1} ms; CPU reference execution {reference_s:.1} s", if model.parameter_uploads().is_some() { "the one program with DRAM" } else { "the ordinary program" }, best * 1e3);
    }
}
