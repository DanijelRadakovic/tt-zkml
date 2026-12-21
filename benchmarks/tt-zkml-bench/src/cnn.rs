// A network of convolutions, all the way: the quantized network on the CPU (AVX-512 VNNI, src/vgg.rs) against the card, then
// the proof of the card's execution and its verification (../cnn/README.md).
//
//     tt-zkml-bench cnn <lenet5|resnet20|resnet18|vgg11-cifar|vgg13-cifar|vgg16-cifar|vgg19-cifar|vgg16-imagenet|vgg19-imagenet|resnet50> [images]
//
// POWER_SECS=<seconds>   how long each loop of forward passes runs (default 4)
// COMMITMENT=certified|quantized   the commitment of the model the proof is made against (default certified: the quantized
//                        weights with the certificate that they are the quantization of the committed floats)
// NO_PROVE=1             the executions only
// NO_ERROR=1             no float reference (it is the network in 64-bit floats on the CPU: seconds to minutes)
//
// Prints `power <what> <watts of every card>` lines and one `bench {json}` line.

use crate::vgg::{self, CpuVgg};
use rayon::prelude::*;
use std::time::Instant;
use tt_zkml::air::spec::{Geo, LayerSpec};
use tt_zkml::modelfile::ModelFile;
use tt_zkml::proof::{self, ProverModel, VerifyingKey};
use tt_zkml::witness::{NetworkWitness, PublicInputs};
use tt_zkml::{Activation, Device, Dtype, Layer, Model};

fn conv(h: u32, c: u32, k: u32, stride: u32, pad: u32, n: u32, act: Activation) -> Layer {
    Layer { geo: Geo::Conv { h, w: h, c, kh: k, kw: k, stride, depthwise: false, pad }, ..Layer::new(c * k * k, n, act) }.with_bias()
}

/// An average over the whole map: a depthwise convolution as large as the map, every weight 1 / positions.
fn global_average(side: u32, c: u32) -> Layer {
    Layer { geo: Geo::Conv { h: side, w: side, c, kh: side, kw: side, stride: 1, depthwise: true, pad: 0 }, ..Layer::new(side * side, c, Activation::None) }
}

/// Random parameters: the weights of a layer uniform in +-sqrt(6 / inputs) (the values keep their size from layer to layer), the
/// weights of an average 1 / positions, the biases uniform in +-0.1.
fn with_parameters(layers: Vec<Layer>, seed: u64) -> ModelFile {
    let weights = layers
        .iter()
        .enumerate()
        .map(|(i, l)| match l.geo {
            _ if l.weights() == 0 => Vec::new(),
            Geo::Conv { depthwise: true, h, kh, .. } if kh == h && !l.bias => vec![1.0 / l.in_features as f32; l.weights()],
            _ => {
                let scale = (6.0 / l.in_features as f32).sqrt();
                vgg::lcg(seed + i as u64, l.weights(), -scale, scale)
            }
        })
        .collect();
    let biases = layers.iter().enumerate().map(|(i, l)| if l.bias { vgg::lcg(seed + 500 + i as u64, l.out_features as usize, -0.1, 0.1) } else { Vec::new() }).collect();
    ModelFile { dtype: Dtype::F32, layers, weights, activation_bits: 7, biases }
}

/// LeNet-5 on 28 x 28 (MNIST), with max pooling.
fn lenet5() -> ModelFile {
    use Activation::{None, Relu};
    let layers = vec![
        conv(28, 1, 5, 1, 2, 6, Relu),
        Layer::max_pool2d(28, 28, 6),
        conv(14, 6, 5, 1, 0, 16, Relu),
        Layer::max_pool2d(10, 10, 16),
        Layer::flat(5, 5, 16, 120, Relu).with_bias(),
        Layer::new(120, 84, Relu).with_bias(),
        Layer::new(84, 10, None).with_bias(),
    ];
    with_parameters(layers, 1077)
}

/// ResNet-20 on 32 x 32 (CIFAR-10): three groups of three basic blocks of 16, 32 and 64 channels, `relu(conv(relu(conv(x))) + x)`;
/// the first block of the second and the third group halves the map, and its shortcut is a 1 x 1 convolution with the stride 2
/// (a branch); an average over the 8 x 8 map and 10 classes.
fn resnet20() -> ModelFile {
    use Activation::{None, Relu};
    let mut layers = vec![conv(32, 3, 3, 1, 1, 16, Relu)];
    let (mut s, mut c) = (32u32, 16u32);
    for group in 0..3u32 {
        for block in 0..3 {
            let x = layers.len() as i32 - 1;
            if block == 0 && group > 0 {
                layers.push(conv(s, c, 1, 2, 0, 2 * c, None)); // the shortcut
                layers.push(conv(s, c, 3, 2, 1, 2 * c, Relu).with_input(x));
                s /= 2;
                c *= 2;
                layers.push(conv(s, c, 3, 1, 1, c, Relu).with_skip(x + 1));
            } else {
                layers.push(conv(s, c, 3, 1, 1, c, Relu));
                layers.push(conv(s, c, 3, 1, 1, c, Relu).with_skip(x));
            }
        }
    }
    layers.push(global_average(s, c));
    layers.push(Layer::flat(1, 1, c, 10, None).with_bias());
    with_parameters(layers, 2077)
}

/// A VGG network for 32 x 32 images (CIFAR-10): 3 x 3 convolutions with the padding 1 (`0`: a 2 x 2 max pooling), then 512 - 512 - 10.
fn vgg_cifar(config: &[u32], seed: u64) -> ModelFile {
    vgg(config, 32, 512, 10, seed)
}

/// ... for images of `side` x `side`, with `hidden` - `hidden` - `classes` behind the convolutions (ImageNet: 224, 4096, 1000).
fn vgg(config: &[u32], side: u32, hidden: u32, classes: u32, seed: u64) -> ModelFile {
    use Activation::{None, Relu};
    let (mut side, mut c) = (side, 3u32);
    let mut layers = Vec::new();
    for &ch in config {
        if ch == 0 {
            layers.push(Layer::max_pool2d(side, side, c));
            side /= 2;
        } else {
            layers.push(conv(side, c, 3, 1, 1, ch, Relu));
            c = ch;
        }
    }
    layers.extend([Layer::flat(side, side, c, hidden, Relu).with_bias(), Layer::new(hidden, hidden, Relu).with_bias(), Layer::new(hidden, classes, None).with_bias()]);
    with_parameters(layers, seed)
}

/// ResNet-18 as it is used for 32 x 32 images: a 3 x 3 convolution of 64 channels, four groups of two basic blocks of 64, 128,
/// 256 and 512 channels (the first block of a group but the first halves the map: its shortcut is a 1 x 1 convolution with the
/// stride 2), an average over the 4 x 4 map and 10 classes.
fn resnet18() -> ModelFile {
    use Activation::{None, Relu};
    let mut layers = vec![conv(32, 3, 3, 1, 1, 64, Relu)];
    let (mut s, mut c) = (32u32, 64u32);
    for (group, width) in [64u32, 128, 256, 512].into_iter().enumerate() {
        for block in 0..2 {
            let x = layers.len() as i32 - 1;
            if group > 0 && block == 0 {
                layers.push(conv(s, c, 1, 2, 0, width, None)); // the shortcut
                layers.push(conv(s, c, 3, 2, 1, width, Relu).with_input(x));
                s /= 2;
                c = width;
                layers.push(conv(s, c, 3, 1, 1, c, Relu).with_skip(x + 1));
            } else {
                layers.push(conv(s, c, 3, 1, 1, c, Relu));
                layers.push(conv(s, c, 3, 1, 1, c, Relu).with_skip(x));
            }
        }
    }
    layers.push(global_average(s, c));
    layers.push(Layer::flat(1, 1, c, 10, None).with_bias());
    with_parameters(layers, 3077)
}

/// A ResNet for 224 x 224 images (ImageNet) as torchvision has it, but for the pooling behind the first convolution (the
/// library's 2 x 2 max pooling, not 3 x 3 with the stride 2): a 7 x 7 convolution with the stride 2, four groups of blocks of
/// 64, 128, 256 and 512 channels, an average over the 7 x 7 map and 1000 classes. `bottleneck`: blocks of three convolutions
/// (1 x 1, 3 x 3 with the stride of the group, 1 x 1 to four times the channels), with a projection in the first block of every
/// group; otherwise basic blocks of two 3 x 3 convolutions, with a projection where a group halves the map.
fn resnet_imagenet(blocks: [u32; 4], bottleneck: bool, seed: u64) -> ModelFile {
    use Activation::{None, Relu};
    let mut layers = vec![conv(224, 3, 7, 2, 3, 64, Relu), Layer::max_pool2d(112, 112, 64)];
    let (mut s, mut c) = (56u32, 64u32);
    for (group, (&count, w)) in blocks.iter().zip([64u32, 128, 256, 512]).enumerate() {
        for b in 0..count {
            let stride = if b == 0 && group > 0 { 2 } else { 1 };
            let x = layers.len() as i32 - 1;
            let out = if bottleneck { 4 * w } else { w };
            let project = b == 0 && (bottleneck || group > 0);
            let skip = if project {
                layers.push(conv(s, c, 1, stride, 0, out, None)); // the shortcut
                x + 1
            } else {
                x
            };
            let first = if bottleneck { conv(s, c, 1, 1, 0, w, Relu) } else { conv(s, c, 3, stride, 1, w, Relu) };
            layers.push(if project { first.with_input(x) } else { first });
            if bottleneck {
                layers.push(conv(s, w, 3, stride, 1, w, Relu));
                s /= stride;
                layers.push(conv(s, w, 1, 1, 0, out, Relu).with_skip(skip));
            } else {
                s /= stride;
                layers.push(conv(s, w, 3, 1, 1, w, Relu).with_skip(skip));
            }
            c = out;
        }
    }
    layers.push(global_average(s, c));
    layers.push(Layer::flat(1, 1, c, 1000, None).with_bias());
    with_parameters(layers, seed)
}

fn model_of(name: &str) -> Option<(ModelFile, &'static str)> {
    Some(match name {
        "vgg11-imagenet" => (vgg(&[64, 0, 128, 0, 256, 256, 0, 512, 512, 0, 512, 512, 0], 224, 4096, 1000, 8077), "VGG11 (ImageNet, 224 x 224)"),
        "vgg13-imagenet" => (vgg(&[64, 64, 0, 128, 128, 0, 256, 256, 0, 512, 512, 0, 512, 512, 0], 224, 4096, 1000, 9077), "VGG13 (ImageNet, 224 x 224)"),
        "resnet18-imagenet" => (resnet_imagenet([2, 2, 2, 2], false, 10077), "ResNet-18 (ImageNet, 224 x 224)"),
        "resnet34-imagenet" => (resnet_imagenet([3, 4, 6, 3], false, 11077), "ResNet-34 (ImageNet, 224 x 224)"),
        "resnet101-imagenet" => (resnet_imagenet([3, 4, 23, 3], true, 12077), "ResNet-101 (ImageNet, 224 x 224)"),
        "resnet152-imagenet" => (resnet_imagenet([3, 8, 36, 3], true, 13077), "ResNet-152 (ImageNet, 224 x 224)"),
        "vgg11-cifar" => (vgg_cifar(&[64, 0, 128, 0, 256, 256, 0, 512, 512, 0, 512, 512, 0], 4077), "VGG11 (CIFAR-10, 32 x 32)"),
        "vgg13-cifar" => (vgg_cifar(&[64, 64, 0, 128, 128, 0, 256, 256, 0, 512, 512, 0, 512, 512, 0], 5077), "VGG13 (CIFAR-10, 32 x 32)"),
        "vgg19-cifar" => (vgg_cifar(&[64, 64, 0, 128, 128, 0, 256, 256, 256, 256, 0, 512, 512, 512, 512, 0, 512, 512, 512, 512, 0], 6077), "VGG19 (CIFAR-10, 32 x 32)"),
        "resnet18" => (resnet18(), "ResNet-18 (CIFAR-10, 32 x 32)"),
        "vgg19-imagenet" => (
            vgg(&[64, 64, 0, 128, 128, 0, 256, 256, 256, 256, 0, 512, 512, 512, 512, 0, 512, 512, 512, 512, 0], 224, 4096, 1000, 7077),
            "VGG19 (ImageNet, 224 x 224)",
        ),
        "lenet5" => (lenet5(), "LeNet-5 (MNIST, 28 x 28)"),
        "resnet20" => (resnet20(), "ResNet-20 (CIFAR-10, 32 x 32)"),
        "vgg16-cifar" => (vgg::vgg16(32), "VGG16 (CIFAR-10, 32 x 32)"),
        "vgg16-imagenet" => (vgg::vgg16(224), "VGG16 (ImageNet, 224 x 224)"),
        "resnet50" => (vgg::resnet50(224), "ResNet-50 (ImageNet, 224 x 224)"),
        _ => return None,
    })
}

/// The network in 64-bit floats (the layers the models of this file have: ReLU or no activation, a bias, a skip connection, a
/// branch, a 2 x 2 max pooling): the output of the last layer.
fn float_net(m: &ModelFile, images: usize, x: &[f32]) -> Vec<f64> {
    let input: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let mut outs: Vec<Vec<f64>> = Vec::new();
    for (l, layer) in m.layers.iter().enumerate() {
        let cur: &[f64] = match layer.input_from {
            Some(from) => &outs[from as usize],
            None if l == 0 => &input,
            None => &outs[l - 1],
        };
        let (k, n) = (layer.in_features as usize, layer.out_features as usize);
        let shape = LayerSpec { m: images, k, n, act: layer.activation, ko: 0, kw: 0, kx: 0, bits: 7, bias: false, skip_from: None, input_from: None, zin: 7, geo: layer.geo, wq: false };
        let (oh, ow) = shape.out_positions();
        let spec = LayerSpec { m: images * oh * ow, ..shape };
        let w: Vec<f64> = m.weights[l].iter().map(|&v| v as f64).collect();
        let depthwise = matches!(layer.geo, Geo::Conv { depthwise: true, .. });
        let skip = layer.skip_from.map(|from| &outs[from as usize]);
        let mut y = vec![0f64; spec.m * n];
        y.par_chunks_mut(n).enumerate().for_each(|(mi, row)| {
            if spec.is_max_pool() {
                for (j, o) in row.iter_mut().enumerate() {
                    *o = (0..4).map(|kk| cur[spec.read_at(mi, j, kk).unwrap()]).fold(f64::MIN, f64::max);
                }
                return;
            }
            if layer.bias {
                row.iter_mut().zip(&m.biases[l]).for_each(|(o, &b)| *o = b as f64);
            }
            if depthwise {
                for (j, o) in row.iter_mut().enumerate() {
                    for kk in 0..k {
                        *o += spec.read_at(mi, j, kk).map_or(0.0, |i| cur[i]) * w[kk * n + j];
                    }
                }
            } else {
                // (a feature is read at the same place by every output: the products of a feature with its row of the weights)
                for kk in 0..k {
                    let v = spec.read_at(mi, 0, kk).map_or(0.0, |i| cur[i]);
                    if v != 0.0 {
                        row.iter_mut().zip(&w[kk * n..(kk + 1) * n]).for_each(|(o, &wv)| *o += v * wv);
                    }
                }
            }
            if let Some(s) = skip {
                row.iter_mut().zip(&s[mi * n..(mi + 1) * n]).for_each(|(o, &v)| *o += v);
            }
            if layer.activation == Activation::Relu {
                row.iter_mut().for_each(|o| *o = o.max(0.0));
            }
        });
        outs.push(y);
    }
    outs.pop().unwrap()
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// The largest resident memory of the process since the last `reset_peak`, in MiB.
fn peak_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok())))
        .unwrap_or(0.0)
        / 1024.0
}

extern "C" {
    fn malloc_trim(pad: usize) -> i32;
}

/// The peak starts again at what the process holds now (Linux: "5" to clear_refs), after the memory that was freed has gone
/// back to the system (or the peak of a phase would be at least what the phase before it left in the allocator).
fn reset_peak() {
    // SAFETY: a call of the C library without arguments that point anywhere.
    unsafe { malloc_trim(0) };
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

pub fn main(args: &[String]) {
    let Some((model, title)) = args.first().and_then(|a| model_of(a)) else {
        eprintln!("usage: tt-zkml-bench cnn <lenet5|resnet20|resnet18|vgg11-cifar|vgg13-cifar|vgg16-cifar|vgg19-cifar|vgg16-imagenet|vgg19-imagenet|resnet50> [images]");
        std::process::exit(2);
    };
    let images: usize = args.get(1).map_or(1, |a| a.parse().expect("images"));
    let secs: f64 = std::env::var("POWER_SECS").ok().map_or(4.0, |s| s.parse().expect("POWER_SECS"));
    let params: usize = model.weights.iter().chain(&model.biases).map(|w| w.len()).sum();
    let macs: u64 = model
        .layers
        .iter()
        .filter(|l| l.weights() > 0)
        .map(|l| {
            let s = LayerSpec { m: 1, k: l.in_features as usize, n: l.out_features as usize, act: Activation::None, ko: -1, kw: 0, kx: 0, bits: 7, bias: false, skip_from: None, input_from: None, zin: 7, geo: l.geo, wq: false };
            let (oh, ow) = s.out_positions();
            (oh * ow * s.k * s.n) as u64
        })
        .sum();
    eprintln!("{title}: {} layers, {params} parameters, {:.0} M multiply-adds per image, {images} image(s)", model.layers.len(), macs as f64 / 1e6);
    let x = vgg::lcg(5, images * model.layers[0].input_per_image(), 0.0, 1.0);
    let mut f: Vec<(&str, f64)> = vec![("layers", model.layers.len() as f64), ("parameters", params as f64), ("macs", (macs * images as u64) as f64), ("images", images as f64)];

    // ---- the CPU: 1 thread, a thread per core, every hardware thread ----
    let cpu = CpuVgg::load(&model);
    let hardware = std::thread::available_parallelism().map_or(1, |n| n.get());
    let cores = (hardware / 2).max(1);
    let mut run = None;
    for (label, threads) in [("cpu1", 1), ("cpucores", cores), ("cpuall", hardware)] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        run = Some(cpu.forward(images, &x, &pool)); // (a first pass: the pages of the buffers, the threads)
        let (c0, t, mut count) = (crate::cpu_ms(), Instant::now(), 0u32);
        while count < 3 || t.elapsed().as_secs_f64() < secs {
            run = Some(cpu.forward(images, &x, &pool));
            count += 1;
        }
        let (loop_ms, loop_cpu) = (ms(t) / count as f64, (crate::cpu_ms() - c0) / count as f64);
        eprintln!("cpu, {threads} threads: {loop_ms:.3} ms");
        f.push((match label { "cpu1" => "cpu1_threads", "cpucores" => "cpucores_threads", _ => "cpuall_threads" }, threads as f64));
        f.push((match label { "cpu1" => "cpu1_ms", "cpucores" => "cpucores_ms", _ => "cpuall_ms" }, loop_ms));
        f.push((match label { "cpu1" => "cpu1_cpu_ms", "cpucores" => "cpucores_cpu_ms", _ => "cpuall_cpu_ms" }, loop_cpu));
    }
    let run = run.unwrap();
    drop(cpu);

    // ---- the card ----
    tt_zkml::device::check_abi().unwrap();
    let dev = Device::open(0).unwrap();
    let t = Instant::now();
    let mut on_device = Model::new(&dev, &model.layers, model.dtype).unwrap();
    on_device.load_parameters_with(&model.weights, &model.biases).unwrap();
    f.push(("device_load_ms", ms(t)));
    let t = Instant::now();
    let mut trace = on_device.forward(&x, images as u32).unwrap();
    f.push(("device_first_ms", ms(t)));
    for _ in 0..3 {
        trace = on_device.forward(&x, images as u32).unwrap();
    }
    let ((), idle) = crate::with_power(|| std::thread::sleep(std::time::Duration::from_secs_f64(3.0)));
    let c0 = crate::cpu_ms();
    // (where the time of a pass goes, summed over the loop: the input to the card, the program, the trace back to the host)
    let mut parts = [0f64; 5];
    let ((count, loop_ms, loop_cpu), busy) = crate::with_power(|| {
        let (t, mut count) = (Instant::now(), 0u32);
        while count < 3 || t.elapsed().as_secs_f64() < secs {
            trace = on_device.forward(&x, images as u32).unwrap();
            if let Some(p) = on_device.last_timing() {
                for (sum, v) in parts.iter_mut().zip([p.input_ms, p.program_ms, p.read_ms, p.copy_ms, p.host_ms]) {
                    *sum += v;
                }
            }
            count += 1;
        }
        (count, ms(t), crate::cpu_ms() - c0)
    });
    for (name, sum) in ["device_input_ms", "device_program_ms", "device_read_ms", "device_copy_ms", "device_host_ms"].into_iter().zip(parts) {
        f.push((name, sum / count as f64));
    }
    f.push(("device_cores", on_device.last_timing().map_or(0.0, |p| p.cores as f64)));
    f.push(("trace_mib", trace.layers.iter().map(|l| l.acc.len()).sum::<usize>() as f64 * 4.0 / 1048576.0));
    println!("power idle_w {}", crate::watts(&idle));
    println!("power execute_w {}", crate::watts(&busy));
    f.push(("device_ms", loop_ms / count as f64));
    f.push(("device_cpu_ms", loop_cpu / count as f64));
    eprintln!("device: {:.3} ms a pass", loop_ms / count as f64);
    // the same integers: the scalers, the accumulators of every layer, the output
    let same = trace.scaler_x == 2f32.powi(run.specs[0].kx)
        && trace.layers.iter().zip(&run.specs).all(|(lt, s)| lt.scaler_w == 2f32.powi(s.kw) && lt.scaler_out == 2f32.powi(s.ko))
        && trace.layers.iter().zip(&run.acc).all(|(lt, a)| &lt.acc_values() == a)
        && trace.output_values() == run.out;
    f.push(("same_integers", same as u32 as f64));
    drop(run);
    drop(on_device);
    drop(dev);

    // ---- against the network in floats ----
    if std::env::var("NO_ERROR").is_err() {
        let t = Instant::now();
        let want = float_net(&model, images, &x);
        let got: Vec<f64> = trace.dequantized_output().iter().map(|&v| v as f64).collect();
        let (num, den) = got.iter().zip(&want).fold((0.0, 0.0), |(a, b), (g, w)| (a + (g - w) * (g - w), b + w * w));
        let per = want.len() / images;
        let arg = |v: &[f64]| v.iter().enumerate().fold((0, f64::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        let agree = (0..images).filter(|&i| arg(&got[i * per..(i + 1) * per]) == arg(&want[i * per..(i + 1) * per])).count();
        f.push(("rel_rms_err", (num / den).sqrt()));
        f.push(("argmax_agree", agree as f64 / images as f64));
        eprintln!("float reference: {:.1} s, error {:.2} %", t.elapsed().as_secs_f64(), (num / den).sqrt() * 100.0);
    }

    if std::env::var("NO_PROVE").is_err() {
        // ---- the commitment of the model: once per model, kept by the prover ----
        let certified = std::env::var("COMMITMENT").map_or(true, |c| c != "quantized");
        reset_peak();
        let c0 = crate::cpu_ms();
        let t = Instant::now();
        let prover = if certified { ProverModel::new_certified(&model) } else { ProverModel::new_quantized(&model) }.unwrap();
        f.push(("commit_ms", ms(t)));
        f.push(("commit_cpu_ms", crate::cpu_ms() - c0));
        f.push(("commit_peak_mib", peak_mib()));
        f.push(("certified", certified as u32 as f64));
        f.push(("certificate_kib", prover.commitment.certificate.as_ref().map_or(0.0, |c| c.proof.len() as f64 / 1024.0)));
        eprintln!("commitment: {:.1} s, peak {:.1} GiB", t.elapsed().as_secs_f64(), peak_mib() / 1024.0);

        // ---- the proof: the witness out of the trace, its columns, then the proof itself ----
        reset_peak();
        f.push(("prove_base_mib", peak_mib()));
        tt_zkml::profile::capture(true);
        let c0 = crate::cpu_ms();
        let ((witness_ms, prove_ms, proof), prove_w) = crate::with_power(|| {
            let t = Instant::now();
            let witness = NetworkWitness::from_trace(&model, &x, &trace).unwrap().for_quantized_commitment();
            let witness_ms = ms(t);
            let t = Instant::now();
            let proof = prover.prove_witness(&witness).unwrap();
            (witness_ms, ms(t), proof)
        });
        let stages = tt_zkml::profile::captured();
        tt_zkml::profile::capture(false);
        let columns_ms = stages.iter().filter(|(name, _)| name.starts_with("trace built")).map(|(_, s)| s * 1e3).sum::<f64>();
        println!("power prove_w {}", crate::watts(&prove_w));
        f.push(("witness_ms", witness_ms));
        f.push(("columns_ms", columns_ms));
        f.push(("post_ms", witness_ms + columns_ms));
        f.push(("prove_rest_ms", prove_ms - columns_ms));
        f.push(("prove_total_ms", witness_ms + prove_ms));
        f.push(("prove_cpu_ms", crate::cpu_ms() - c0));
        f.push(("prove_peak_mib", peak_mib()));
        let bytes = proof.to_bytes();
        f.push(("proof_kib", bytes.len() as f64 / 1024.0));
        eprintln!("proof: witness {witness_ms:.0} ms, columns {columns_ms:.0} ms, the rest {:.0} ms, {:.1} MiB, peak {:.1} GiB", prove_ms - columns_ms, bytes.len() as f64 / 1048576.0, peak_mib() / 1024.0);
        assert_eq!(trace.dequantized_output(), proof.output);

        // ---- the verifier: the first time (with the commitment as it is published), then with the key it keeps ----
        let commitment = prover.commitment.clone();
        drop(prover);
        let t = Instant::now();
        proof::verify(&proof, &PublicInputs { model: commitment.clone(), input: x.clone() }).unwrap();
        f.push(("verify_first_ms", ms(t)));
        let t = Instant::now();
        let key = VerifyingKey::new(&commitment, images).unwrap();
        f.push(("key_ms", ms(t)));
        let mut runs: Vec<f64> = (0..3)
            .map(|_| {
                let t = Instant::now();
                proof::verify_with_key(&proof, &key, &x).unwrap();
                ms(t)
            })
            .collect();
        runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        f.push(("verify_key_ms", runs[1]));
        eprintln!("verification: the first time {:.0} ms, with the key {:.0} ms", f.iter().find(|(k, _)| *k == "verify_first_ms").unwrap().1, runs[1]);
    }
    let fields: Vec<String> = f.iter().map(|(k, v)| format!("\"{k}\":{v}")).collect();
    println!("bench {{\"model\":\"{}\",\"title\":\"{title}\",{}}}", args[0], fields.join(","));
}

/// `tt-zkml-bench cnn-accuracy <model> <directory of cnn/trained.py> [images]`: the network with TRAINED weights on a labelled
/// test set, on the card: how many images it classifies as their label says, next to the float network (whose outputs
/// trained.py wrote), and how far its outputs are from the float network's. BATCH: the images of a forward pass.
pub fn accuracy(args: &[String]) {
    let (Some((mut model, title)), Some(dir)) = (args.first().and_then(|a| model_of(a)), args.get(1).map(std::path::PathBuf::from)) else {
        eprintln!("usage: tt-zkml-bench cnn-accuracy <model> <directory written by cnn/trained.py> [images]");
        std::process::exit(2);
    };
    let meta = std::fs::read_to_string(dir.join("meta.txt")).expect("meta.txt");
    let field = |k: &str| meta.lines().find_map(|l| l.strip_prefix(k).and_then(|r| r.strip_prefix(' '))).unwrap_or_else(|| panic!("meta.txt: no {k}")).to_string();
    let number = |k: &str| field(k).parse::<f64>().unwrap();
    let floats = |k: &str| field(k).split_whitespace().map(|v| v.parse::<f32>().unwrap()).collect::<Vec<_>>();
    let (h, w, c, classes) = (number("height") as usize, number("width") as usize, number("channels") as usize, number("classes") as usize);
    let (mean, std) = (floats("mean"), floats("std"));
    let total = (number("images") as usize).min(args.get(2).map_or(usize::MAX, |a| a.parse().expect("images")));
    let per = h * w * c;
    assert_eq!(per, model.layers[0].input_per_image(), "the test images are not the input of the model");
    // the trained parameters, in the place of the generated ones (a layer without a file keeps its own: an average)
    let f32s = |name: String| std::fs::read(dir.join(name)).ok().map(|b| b.chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])).collect::<Vec<f32>>());
    let mut loaded = 0;
    for l in 0..model.layers.len() {
        if let Some(wt) = f32s(format!("w{l}.f32")) {
            assert_eq!(wt.len(), model.weights[l].len(), "w{l}.f32 is not the weights of layer {l}");
            model.weights[l] = wt;
            let b = f32s(format!("b{l}.f32")).expect("a bias with every weight file");
            assert_eq!(b.len(), model.biases[l].len(), "b{l}.f32 is not the bias of layer {l}");
            model.biases[l] = b;
            loaded += 1;
        }
    }
    assert_eq!(loaded, model.layers.iter().filter(|l| l.bias).count(), "a weight file for every layer with a bias");
    let bytes = std::fs::read(dir.join("test.u8")).expect("test.u8");
    let labels: Vec<usize> = std::fs::read(dir.join("labels.u16")).expect("labels.u16").chunks_exact(2).map(|v| u16::from_le_bytes([v[0], v[1]]) as usize).collect();
    let logits = f32s("logits.f32".into()).expect("logits.f32");
    // (a network whose trained original has another layer than the one here: the accuracy of the original in floats)
    let original = meta.lines().find_map(|l| l.strip_prefix("float_top1_original ")).map_or("null".to_string(), |v| v.to_string());
    let input = |from: usize, n: usize| -> Vec<f32> { bytes[from * per..(from + n) * per].iter().enumerate().map(|(i, &v)| (v as f32 / 255.0 - mean[i % c]) / std[i % c]).collect() };
    let batch: usize = std::env::var("BATCH").ok().map_or(if per > 100_000 { 4 } else { 32 }, |b| b.parse().expect("BATCH"));
    eprintln!("{title}: trained weights, {total} images of the {}", field("dataset"));

    tt_zkml::device::check_abi().unwrap();
    let dev = Device::open(0).unwrap();
    let mut on_device = Model::new(&dev, &model.layers, model.dtype).unwrap();
    on_device.load_parameters_with(&model.weights, &model.biases).unwrap();
    // the first batch on the CPU too: the trained network gives the same integers on both
    let first = batch.min(total);
    let x = input(0, first);
    let cpu = CpuVgg::load(&model).forward(first, &x, &rayon::ThreadPoolBuilder::new().build().unwrap());
    let trace = on_device.forward(&x, first as u32).unwrap();
    let same = trace.layers.iter().zip(&cpu.acc).all(|(lt, a)| &lt.acc_values() == a) && trace.output_values() == cpu.out;

    let top = |v: &[f32], k: usize| -> Vec<usize> {
        let mut order: Vec<usize> = (0..v.len()).collect();
        order.sort_by(|&a, &b| v[b].partial_cmp(&v[a]).unwrap().then(a.cmp(&b)));
        order.truncate(k);
        order
    };
    let (mut done, mut right1, mut right5, mut float1, mut float5, mut agree, mut refused) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut num, mut den, mut ms_sum) = (0f64, 0f64, 0f64);
    let mut why = String::new();
    let mut at = 0;
    while at < total {
        let n = batch.min(total - at);
        let x = input(at, n);
        let t = Instant::now();
        match on_device.forward(&x, n as u32) {
            Ok(trace) => {
                ms_sum += ms(t);
                let out = trace.dequantized_output();
                for i in 0..n {
                    let (got, want, label) = (&out[i * classes..(i + 1) * classes], &logits[(at + i) * classes..(at + i + 1) * classes], labels[at + i]);
                    let (g, f) = (top(got, 5.min(classes)), top(want, 5.min(classes)));
                    right1 += (g[0] == label) as usize;
                    right5 += g.contains(&label) as usize;
                    float1 += (f[0] == label) as usize;
                    float5 += f.contains(&label) as usize;
                    agree += (g[0] == f[0]) as usize;
                    for (a, b) in got.iter().zip(want) {
                        num += ((a - b) as f64).powi(2);
                        den += (*b as f64).powi(2);
                    }
                }
                done += n;
            }
            Err(e) => {
                refused += n;
                why = e.message.lines().find(|l| l.contains("forward")).or(e.message.lines().next()).unwrap_or("").chars().take(160).collect();
            }
        }
        at += n;
    }
    if refused > 0 {
        eprintln!("{refused} images in batches the device refused: {why}");
    }
    let pct = |v: usize| v as f64 / done.max(1) as f64;
    eprintln!("card: top-1 {:.2} %, float {:.2} %; the same class as the float network on {:.2} %; outputs {:.2} % away", pct(right1) * 100.0, pct(float1) * 100.0, pct(agree) * 100.0, (num / den).sqrt() * 100.0);
    println!(
        "accuracy {{\"model\":\"{}\",\"title\":\"{title}\",\"dataset\":\"{}\",\"trained\":\"{}\",\"images\":{done},\"refused\":{refused},\"batch\":{batch},\"classes\":{classes},\"card_top1\":{},\"card_top5\":{},\"float_top1\":{},\"float_top5\":{},\"same_class\":{},\"rel_rms_err\":{},\"ms_per_image\":{},\"same_integers\":{},\"float_top1_original\":{original}}}",
        args[0], field("dataset"), field("trained"), pct(right1), pct(right5), pct(float1), pct(float5), pct(agree), (num / den).sqrt(), ms_sum / done.max(1) as f64, same as u32
    );
    drop(on_device);
    drop(dev);
}
