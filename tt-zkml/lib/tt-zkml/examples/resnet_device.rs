// ResNet-18 for CIFAR-10 (one image) on the device, against the CPU execution, and its proof.
//
//     cargo run --release --example resnet_device        (REPS=n; PROVE=1: also prove the device's execution and verify the
//     proof, which takes minutes and well over 100 GiB of memory)
//
// The network of He et al. as it is used for 32 x 32 images: a 3 x 3 convolution of 64 channels, four groups of two residual
// blocks of 64, 128, 256 and 512 channels, a 4 x 4 average pooling and a fully connected layer of 10 outputs. A block is
// `relu(conv(relu(conv(x))) + shortcut(x))`. The shortcut is `x` itself, and where a group halves the map and doubles the
// channels a PROJECTION: a 1 x 1 convolution with the stride 2. The batch normalization of every convolution is folded into
// its weights and bias, as it is for inference, so a convolution here has a bias and nothing else.
//
// In the layers of the library a block with a projection is a branch: the projection and the block's first convolution both
// read `x` (`Layer::with_input`), and the block's second convolution adds the projection (`Layer::with_skip`). The model runs
// as one program of the device, which keeps the output of every layer in DRAM, so a layer can read any earlier one.
use std::time::Instant;

use tt_zkml::air::spec::Geo;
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

fn conv(h: u32, c: u32, k: u32, stride: u32, pad: u32, n: u32, act: Activation) -> Layer {
    Layer { geo: Geo::Conv { h, w: h, c, kh: k, kw: k, stride, depthwise: false, pad }, ..Layer::new(c * k * k, n, act) }.with_bias()
}

/// The layers, and how many of the blocks have a projection.
fn resnet18() -> (Vec<Layer>, usize) {
    use Activation::*;
    let mut layers = vec![conv(32, 3, 3, 1, 1, 64, Relu)];
    let (mut side, mut ch, mut projections) = (32u32, 64u32, 0);
    for (group, width) in [64u32, 128, 256, 512].into_iter().enumerate() {
        for block in 0..2 {
            let x = layers.len() as i32 - 1; // the output the block reads
            if group > 0 && block == 0 {
                // the map halves and the channels double: the shortcut is a projection, and both it and the first convolution read x
                layers.push(conv(side, ch, 1, 2, 0, width, None));
                layers.push(conv(side, ch, 3, 2, 1, width, Relu).with_input(x));
                side /= 2;
                ch = width;
                layers.push(conv(side, ch, 3, 1, 1, ch, Relu).with_skip(x + 1));
                projections += 1;
            } else {
                layers.push(conv(side, ch, 3, 1, 1, ch, Relu));
                layers.push(conv(side, ch, 3, 1, 1, ch, Relu).with_skip(x));
            }
        }
    }
    // the average of the 4 x 4 map of every channel (a depthwise convolution with the weights 1/16), then the classifier
    layers.push(Layer { geo: Geo::Conv { h: side, w: side, c: ch, kh: side, kw: side, stride: side, depthwise: true, pad: 0 }, ..Layer::new(side * side, ch, None) });
    layers.push(Layer::new(ch, 10, None).with_bias());
    (layers, projections)
}

fn main() {
    device::check_abi().unwrap();
    let dev = Device::open(0).unwrap();
    let reps: usize = std::env::var("REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let (layers, projections) = resnet18();
    let is_avg = |l: &Layer| matches!(l.geo, Geo::Conv { depthwise: true, .. });
    let weights: Vec<Vec<f32>> = layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            if is_avg(l) {
                vec![1.0 / l.in_features as f32; (l.in_features * l.out_features) as usize]
            } else {
                let scale = (6.0 / l.in_features as f32).sqrt();
                lcg(90 + i as u64, (l.in_features * l.out_features) as usize, -scale, scale)
            }
        })
        .collect();
    let biases: Vec<Vec<f32>> = layers.iter().enumerate().map(|(i, l)| if l.bias { lcg(590 + i as u64, l.out_features as usize, -0.1, 0.1) } else { Vec::new() }).collect();
    let m = ModelFile { dtype: Dtype::F32, layers, weights, activation_bits: 7, biases };
    let image = lcg(5, m.layers[0].input_per_image(), 0.0, 1.0);
    let name = "ResNet-18";

    let t = Instant::now();
    let wit = NetworkWitness::simulate_model(&m, 1, &image).unwrap();
    let reference_s = t.elapsed().as_secs_f64();
    let params: usize = m.weights.iter().chain(&m.biases).map(|w| w.len()).sum();
    let macs: usize = wit.specs.iter().filter(|s| !s.is_max_pool()).map(|s| s.m * s.k * s.n).sum();
    println!("{name}: one CIFAR-10 image, {} layers ({} blocks with a projection), {params} parameters, {:.0} M multiply-adds", m.layers.len(), projections, macs as f64 / 1e6);

    let t = Instant::now();
    let mut model = Model::new(&dev, &m.layers, m.dtype).unwrap_or_else(|e| panic!("{name}: {}", e.message.lines().next().unwrap_or("")));
    model.load_parameters_with(&m.weights, &m.biases).unwrap();
    let setup_s = t.elapsed().as_secs_f64();
    let mut trace = model.forward(&image, 1).unwrap_or_else(|e| panic!("{name}: {}", e.message.lines().next().unwrap_or("")));
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        trace = model.forward(&image, 1).unwrap();
        best = best.min(t.elapsed().as_secs_f64());
    }
    let mut mismatches = (trace.scaler_x != 2f32.powi(wit.specs[0].kx)) as usize;
    for (l, lt) in trace.layers.iter().enumerate() {
        mismatches += lt.acc_values().iter().zip(&wit.acc[l]).filter(|(a, b)| a != b).count() + lt.acc.len().abs_diff(wit.acc[l].len());
        mismatches += (lt.scaler_w != 2f32.powi(wit.specs[l].kw)) as usize + (lt.scaler_out != 2f32.powi(wit.specs[l].ko)) as usize;
    }
    mismatches += trace.output_values().iter().zip(wit.output()).filter(|(a, b)| a != b).count();
    println!("{name}: device against the library's CPU execution: {mismatches} differences in the scalers, the accumulators of every layer and the output");
    println!("{name}: model created and parameters loaded in {setup_s:.1} s (once)");
    println!("{name}: device, Model::forward ({}): {:.1} ms", if model.parameter_uploads().is_some() { "one program" } else { "layer by layer" }, best * 1e3);
    println!("{name}: CPU, the library's execution for a proof (one thread, with the witness): {reference_s:.1} s");
    if std::env::var("PROVE").is_ok() {
        let t = Instant::now();
        let p = proof::prove(&m, &image, &trace).unwrap();
        let prove_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        proof::verify(&p, &PublicInputs::new(&m, &image).unwrap()).unwrap();
        println!("{name}: the device's trace proven in {prove_s:.1} s ({:.1} MiB), verified in {:.1} s; the proven output is the device's: {}", p.to_bytes().len() as f64 / 1048576.0, t.elapsed().as_secs_f64(), p.output == trace.dequantized_output());
    }
}
