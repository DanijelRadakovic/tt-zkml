// VGG11, VGG13, VGG16 and VGG19 (CIFAR-10, one image) on the device, against the CPU.
//
//     cargo run --release --example vgg_device            (VGG=11, 13, 16 or 19 for one of them; REPS=n; PROVE=1: also prove the
//     device's execution and verify the proof, which takes minutes and 60 to 100 GiB of memory)
//
// The model is given to the device as it is (`Model::new` with its convolutions and max poolings) and runs as ONE program: a
// row of 16 cores that build the windows of the convolutions and pool themselves. (ZKML_CNN_ONE_PROGRAM=0: layer by layer, a
// device call per layer with the host building the windows between them, `src/device_cnn.rs`.) The trace is that of the model.
//
// Checked: every accumulator and every output of every layer against the CPU execution of the library
// (`NetworkWitness::simulate_model`), and the scalers.
use std::time::Instant;

use tt_zkml::air::spec::Geo;
use tt_zkml::modelfile::ModelFile;
use tt_zkml::witness::NetworkWitness;
use tt_zkml::proof;
use tt_zkml::witness::PublicInputs;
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

/// The model of `tests/cnn.rs` (`vgg11_and_vgg16_at_full_size`): the same layers, weights, biases and image.
fn vgg(config: &[u32]) -> ModelFile {
    let (mut side, mut c) = (32u32, 3u32);
    let mut layers = Vec::new();
    for &ch in config {
        if ch == 0 {
            layers.push(Layer::max_pool2d(side, side, c));
            side /= 2;
        } else {
            layers.push(Layer::conv2d(side, side, c, 3, ch, Activation::Relu).with_padding(1).with_bias());
            c = ch;
        }
    }
    layers.extend([
        Layer::flat(side, side, c, 512, Activation::Relu).with_bias(),
        Layer::new(512, 512, Activation::Relu).with_bias(),
        Layer::new(512, 10, Activation::None).with_bias(),
    ]);
    let is_max = |l: &Layer| matches!(l.geo, Geo::MaxPool { .. });
    let weights = layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            if is_max(l) {
                Vec::new()
            } else {
                let scale = (6.0 / l.in_features as f32).sqrt();
                lcg(77 + i as u64, (l.in_features * l.out_features) as usize, -scale, scale)
            }
        })
        .collect();
    let biases = layers.iter().enumerate().map(|(i, l)| if l.bias { lcg(77 + 500 + i as u64, l.out_features as usize, -0.1, 0.1) } else { Vec::new() }).collect();
    ModelFile { dtype: Dtype::F32, layers, weights, activation_bits: 7, biases }
}

/// `[positions, c * 9]` of a `side x side` map with `c` channels (`[y, x, channel]`), 3 x 3 windows with the padding 1:
/// column `(ci * 3 + ky) * 3 + kx`.
fn im2col(map: &[f32], side: usize, c: usize) -> Vec<f32> {
    let k = c * 9;
    let mut out = vec![0f32; side * side * k];
    for y in 0..side {
        for x in 0..side {
            let row = &mut out[(y * side + x) * k..][..k];
            for ky in 0..3 {
                for kx in 0..3 {
                    let (sy, sx) = (y + ky, x + kx);
                    if sy < 1 || sx < 1 || sy > side || sx > side {
                        continue;
                    }
                    let px = &map[((sy - 1) * side + sx - 1) * c..][..c];
                    for ci in 0..c {
                        row[(ci * 3 + ky) * 3 + kx] = px[ci];
                    }
                }
            }
        }
    }
    out
}

fn max_pool<T: Copy + PartialOrd>(map: &[T], side: usize, c: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(side * side * c / 4);
    for y in 0..side / 2 {
        for x in 0..side / 2 {
            for ch in 0..c {
                let at = |yy: usize, xx: usize| map[(yy * side + xx) * c + ch];
                let mut m = at(2 * y, 2 * x);
                for v in [at(2 * y, 2 * x + 1), at(2 * y + 1, 2 * x), at(2 * y + 1, 2 * x + 1)] {
                    if v > m {
                        m = v;
                    }
                }
                out.push(m);
            }
        }
    }
    out
}

/// The integer matmul of the CPU baseline: `acc[m, n] = x[m, k] @ w[k, n] + b`, on all the threads.
fn cpu_matmul(x: &[i32], w_t: &[i32], b: &[i32], m: usize, k: usize, n: usize) -> Vec<i32> {
    let mut acc = vec![0i32; m * n];
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get()).min(m.max(1));
    let rows = m.div_ceil(threads);
    std::thread::scope(|s| {
        for (t, chunk) in acc.chunks_mut(rows * n).enumerate() {
            s.spawn(move || {
                for (i, out) in chunk.chunks_mut(n).enumerate() {
                    let xr = &x[(t * rows + i) * k..][..k];
                    for j in 0..n {
                        let wr = &w_t[j * k..][..k];
                        out[j] = b[j] + xr.iter().zip(wr).map(|(a, b)| a * b).sum::<i32>();
                    }
                }
            });
        }
    });
    acc
}

fn main() {
    device::check_abi().unwrap();
    let dev = Device::open(0).unwrap();
    let configs: [(&str, &[u32]); 4] = [
        ("VGG11", &[64, 0, 128, 0, 256, 256, 0, 512, 512, 0, 512, 512, 0]),
        ("VGG13", &[64, 64, 0, 128, 128, 0, 256, 256, 0, 512, 512, 0, 512, 512, 0]),
        ("VGG16", &[64, 64, 0, 128, 128, 0, 256, 256, 256, 0, 512, 512, 512, 0, 512, 512, 512, 0]),
        ("VGG19", &[64, 64, 0, 128, 128, 0, 256, 256, 256, 256, 0, 512, 512, 512, 512, 0, 512, 512, 512, 512, 0]),
    ];
    let only = std::env::var("VGG").ok();
    let reps: usize = std::env::var("REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    for (name, config) in configs {
        if only.as_ref().is_some_and(|o| !name.ends_with(o.as_str())) {
            continue;
        }
        let m = vgg(config);
        let image = lcg(5, m.layers[0].input_per_image(), 0.0, 1.0);

        // ---- the reference: the library's execution on the CPU ----
        let t = Instant::now();
        let wit = NetworkWitness::simulate_model(&m, 1, &image).unwrap();
        let reference_s = t.elapsed().as_secs_f64();

        // ---- the device ----
        let t = Instant::now();
        let mut model = Model::new(&dev, &m.layers, m.dtype).unwrap_or_else(|e| panic!("{name}: {}", e.message.lines().next().unwrap_or("")));
        model.load_parameters_with(&m.weights, &m.biases).unwrap();
        let setup_s = t.elapsed().as_secs_f64();
        let mut trace = model.forward(&image, 1).unwrap_or_else(|e| panic!("{name}: {}", e.message.lines().next().unwrap_or(""))); // (the first run compiles the kernels)
        let mut best_dev = f64::MAX;
        for _ in 0..reps {
            let t = Instant::now();
            trace = model.forward(&image, 1).unwrap();
            best_dev = best_dev.min(t.elapsed().as_secs_f64());
        }
        let mut mismatches = (trace.scaler_x != 2f32.powi(wit.specs[0].kx)) as usize;
        for (l, lt) in trace.layers.iter().enumerate() {
            mismatches += lt.acc_values().iter().zip(&wit.acc[l]).filter(|(a, b)| a != b).count() + lt.acc.len().abs_diff(wit.acc[l].len());
            mismatches += (lt.scaler_w != 2f32.powi(wit.specs[l].kw)) as usize + (lt.scaler_out != 2f32.powi(wit.specs[l].ko)) as usize;
        }
        mismatches += trace.output_values().iter().zip(wit.output()).filter(|(a, b)| a != b).count();

        // ---- a CPU baseline: the same integers with a threaded matmul (the quantized weights are those of the reference) ----
        let w_t: Vec<Vec<i32>> = wit.q_w.iter().zip(&m.layers).map(|(w, l)| {
            let (k, n) = (l.in_features as usize, l.out_features as usize);
            if w.is_empty() { Vec::new() } else { (0..n).flat_map(|j| (0..k).map(move |i| w[i * n + j])).collect() }
        }).collect();
        let mut best_cpu = f64::MAX;
        let mut cpu_ok = true;
        for _ in 0..reps {
            let t = Instant::now();
            let (mut side, mut c) = (32usize, 3usize);
            let mut cur: Vec<i32> = wit.q_x0.clone();
            for (l, layer) in m.layers.iter().enumerate() {
                if matches!(layer.geo, Geo::MaxPool { .. }) {
                    cur = max_pool(&cur, side, c);
                    side /= 2;
                    continue;
                }
                let (k, n) = (layer.in_features as usize, layer.out_features as usize);
                let (rows_m, x) = if matches!(layer.geo, Geo::Conv { .. }) {
                    let f: Vec<f32> = cur.iter().map(|&v| v as f32).collect();
                    (side * side, im2col(&f, side, c).iter().map(|&v| v as i32).collect::<Vec<i32>>())
                } else {
                    (1, cur.clone())
                };
                let acc = cpu_matmul(&x, &w_t[l], &wit.b_q[l], rows_m, k, n);
                cpu_ok &= acc == wit.acc[l];
                // (the requantization is taken from the reference: the matmul is what is timed against the device)
                cur = wit.out[l].clone();
                c = n;
            }
            best_cpu = best_cpu.min(t.elapsed().as_secs_f64());
        }

        let macs: usize = wit.specs.iter().filter(|s| !s.is_max_pool()).map(|s| s.m * s.k * s.n).sum();
        println!("\n{name}: one CIFAR-10 image, {} layers, {:.0} M multiply-adds", m.layers.len(), macs as f64 / 1e6);
        println!("{name}: device against the library's CPU execution: {mismatches} differences in the scalers, the accumulators of every layer and the output");
        println!("{name}: model created and parameters loaded in {setup_s:.1} s (once)");
        println!("{name}: device, Model::forward (the calls of the device and the host's work between them): {:.1} ms", best_dev * 1e3);
        println!("{name}: CPU, threaded integer matmul on {} threads (accumulators {}): {:.1} ms", std::thread::available_parallelism().map_or(1, |t| t.get()), if cpu_ok { "identical" } else { "DIFFERENT" }, best_cpu * 1e3);
        if std::env::var("PROVE").is_ok() {
            // the proof of the DEVICE's execution
            let t = Instant::now();
            let p = proof::prove(&m, &image, &trace).unwrap();
            let prove_s = t.elapsed().as_secs_f64();
            let t = Instant::now();
            proof::verify(&p, &PublicInputs::new(&m, &image).unwrap()).unwrap();
            println!("{name}: the device's trace proven in {prove_s:.1} s ({:.1} MiB), verified in {:.1} s; the proven output is the device's: {}", p.to_bytes().len() as f64 / 1048576.0, t.elapsed().as_secs_f64(), p.output == trace.dequantized_output());
        }
        println!("{name}: CPU, the library's execution for a proof (one thread, with the witness): {:.1} s", reference_s);
    }
}
