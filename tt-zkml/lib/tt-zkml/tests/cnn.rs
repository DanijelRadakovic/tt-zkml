//! Convolutional networks: the convolution (stride 1, no padding), the 2 x 2 average pooling (a depthwise convolution with
//! stride 2 and the weights 1/4) and a fully connected layer on a feature map. No device here: the models are executed on the CPU
//! (`NetworkWitness::simulate_model`), proven and verified. (`tests/cnn_device.rs` runs such models on the device.)
//!
//! * the execution against a reference written here from the definition of a convolution (loops over image, position, channel,
//!   window; its own requantization), and against the network in floats;
//! * the networks of the LeNet family that the benchmarks of other provers use, proven and verified;
//! * what must not verify: another accumulator, another output, a statement with another geometry, a model with another
//!   geometry, a row that reads a pixel of another position.

use std::cell::RefCell;
use std::rc::Rc;

use stwo::prover::backend::simd::column::BaseColumn;
use tt_zkml::air::kind::Which;
use tt_zkml::air::trace::HOOK;
use tt_zkml::air::Kind;
use tt_zkml::air::spec::{exponents, pot_exponent_for, quantize_float_bits, validate, Activation, Geo, LayerSpec};
use tt_zkml::modelfile::ModelFile;
use tt_zkml::proof::{self, prove_unchecked, prove_witness};
use tt_zkml::witness::{quantize, NetworkWitness, PublicInputs};
use tt_zkml::{Dtype, Layer};

fn set_hook(f: impl Fn(&Kind, &mut Vec<BaseColumn>) + 'static) {
    HOOK.with(|h| *h.borrow_mut() = Some(Box::new(f)));
}
fn clear_hook() {
    HOOK.with(|h| *h.borrow_mut() = None);
}

// A small LCG: no dependency for the test data.
fn lcg(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            lo + ((s >> 40) as f32 / (1u64 << 24) as f32) * (hi - lo)
        })
        .collect()
}

/// A model with weights like a trained network has them (uniform in +-sqrt(6 / inputs)); a pooling layer has the weights 1/4.
fn model(layers: Vec<Layer>, seed: u64, bias: bool) -> ModelFile {
    let is_pool = |l: &Layer| matches!(l.geo, Geo::Conv { depthwise: true, .. });
    let is_max = |l: &Layer| matches!(l.geo, Geo::MaxPool { .. });
    let layers: Vec<Layer> = layers.into_iter().map(|l| if bias && !is_pool(&l) && !is_max(&l) { l.with_bias() } else { l }).collect();
    let weights = layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            if is_max(l) {
                Vec::new() // (a max pooling has no weights)
            } else if is_pool(l) {
                vec![1.0 / l.in_features as f32; (l.in_features * l.out_features) as usize]
            } else {
                let scale = (6.0 / l.in_features as f32).sqrt();
                lcg(seed + i as u64, (l.in_features * l.out_features) as usize, -scale, scale)
            }
        })
        .collect();
    let biases = if bias { layers.iter().enumerate().map(|(i, l)| if l.bias { lcg(seed + 500 + i as u64, l.out_features as usize, -0.1, 0.1) } else { Vec::new() }).collect() } else { Vec::new() };
    ModelFile { dtype: Dtype::F32, layers, weights, activation_bits: 7, biases }
}

/// LeNet-5 on a `side x side` image with `c` channels: conv 5 (6), pool, conv 5 (16), pool, 120, 84, 10. `max`: the pooling is
/// a max pooling (an average pooling otherwise).
fn lenet5_with(side: u32, c: u32, max: bool) -> Vec<Layer> {
    use Activation::*;
    let s1 = side - 4;
    let s2 = s1 / 2 - 4;
    let pool = |h: u32, ch: u32| if max { Layer::max_pool2d(h, h, ch) } else { Layer::avg_pool2d(h, h, ch) };
    vec![
        Layer::conv2d(side, side, c, 5, 6, Relu),
        pool(s1, 6),
        Layer::conv2d(s1 / 2, s1 / 2, 6, 5, 16, Relu),
        pool(s2, 16),
        Layer::flat(s2 / 2, s2 / 2, 16, 120, Relu),
        Layer::new(120, 84, Relu),
        Layer::new(84, 10, None),
    ]
}

/// (a 3 x 3 convolution with the padding 2 makes 4 x 4 into 6 x 6; this one brings it to 7 x 7 for the pooling behind it)
fn pool3_prep() -> Layer {
    Layer { geo: Geo::Conv { h: 6, w: 6, c: 4, kh: 2, kw: 2, stride: 1, depthwise: false, pad: 1 }, ..Layer::new(16, 4, Activation::Relu) }
}

fn lenet5(side: u32, c: u32) -> Vec<Layer> {
    lenet5_with(side, c, false)
}

// ---- the reference: written from the definitions, with none of the library's index arithmetic ----

fn rne_shift(a: i64, s: u32) -> i64 {
    // round(a / 2^s), ties to even
    let (q, r) = (a >> s, a & ((1i64 << s) - 1));
    let half = 1i64 << (s - 1);
    q + (r > half || (r == half && q & 1 == 1)) as i64
}

struct Reference {
    acc: Vec<Vec<i32>>,
    out: Vec<Vec<i32>>,
    exponent: i64,
}

fn reference(m: &ModelFile, batch: usize, x: &[f32]) -> Reference {
    let absmax = |v: &[f32]| v.iter().fold(0f32, |a, b| a.max(b.abs()));
    let kx = pot_exponent_for(absmax(x), 127);
    let mut cur: Vec<i32> = x.iter().map(|&v| quantize(v, 2f32.powi(kx), Dtype::F32)).collect();
    let mut e_in = kx as i64;
    let (mut accs, mut outs) = (Vec::new(), Vec::new());
    for (l, layer) in m.layers.iter().enumerate() {
        if let Geo::MaxPool { h, w, c } = layer.geo {
            // the largest of every 2 x 2 window, channel by channel; the scale does not change
            let (h, w, c) = (h as usize, w as usize, c as usize);
            let mut out = Vec::new();
            for img in 0..batch {
                for py in 0..h / 2 {
                    for px in 0..w / 2 {
                        for ch in 0..c {
                            let at = |y: usize, x: usize| cur[((img * h + y) * w + x) * c + ch];
                            out.push(at(2 * py, 2 * px).max(at(2 * py, 2 * px + 1)).max(at(2 * py + 1, 2 * px)).max(at(2 * py + 1, 2 * px + 1)));
                        }
                    }
                }
            }
            accs.push(out.clone());
            cur = out.clone();
            outs.push(out);
            continue;
        }
        let kw = pot_exponent_for(absmax(&m.weights[l]), 127);
        let qw: Vec<i64> = m.weights[l].iter().map(|&v| quantize(v, 2f32.powi(kw), Dtype::F32) as i64).collect();
        let n = layer.out_features as usize;
        let bq: Vec<i64> = if layer.bias { m.biases[l].iter().map(|b| quantize_float_bits(b.to_bits(), e_in + kw as i64).unwrap() as i64).collect() } else { vec![0; n] };
        let mut acc: Vec<i64> = Vec::new();
        match layer.geo {
            Geo::Dense => {
                let k = layer.in_features as usize;
                for i in 0..batch {
                    for j in 0..n {
                        acc.push(bq[j] + (0..k).map(|a| cur[i * k + a] as i64 * qw[a * n + j]).sum::<i64>());
                    }
                }
            }
            Geo::Conv { h, w, c, kh, kw: kwid, stride, depthwise, pad } => {
                let (h, w, c, kh, kwid, stride, pad) = (h as usize, w as usize, c as usize, kh as usize, kwid as usize, stride as usize, pad as usize);
                let (oh, ow) = ((h + 2 * pad - kh) / stride + 1, (w + 2 * pad - kwid) / stride + 1);
                // the feature map with `pad` zeros around it: pixel (y, x) of the PADDED map of image `img`, channel `ch`
                let at = |img: usize, y: usize, x: usize, ch: usize| {
                    if y < pad || x < pad || y >= h + pad || x >= w + pad { 0 } else { cur[((img * h + y - pad) * w + x - pad) * c + ch] as i64 }
                };
                for img in 0..batch {
                    for oy in 0..oh {
                        for ox in 0..ow {
                            for co in 0..n {
                                let mut a = bq[co];
                                for ky in 0..kh {
                                    for kx in 0..kwid {
                                        if depthwise {
                                            a += at(img, oy * stride + ky, ox * stride + kx, co) * qw[(ky * kwid + kx) * n + co];
                                        } else {
                                            for ci in 0..c {
                                                // (a PyTorch weight [co][ci][ky][kx])
                                                a += at(img, oy * stride + ky, ox * stride + kx, ci) * qw[((ci * kh + ky) * kwid + kx) * n + co];
                                            }
                                        }
                                    }
                                }
                                acc.push(a);
                            }
                        }
                    }
                }
            }
            Geo::MaxPool { .. } => unreachable!(),
            Geo::Flat { h, w, c } => {
                let (hw, c) = ((h * w) as usize, c as usize);
                for img in 0..batch {
                    for j in 0..n {
                        let mut a = bq[j];
                        for ci in 0..c {
                            for p in 0..hw {
                                // (a PyTorch flatten of [c][h][w]: feature ci * h * w + p)
                                a += cur[(img * hw + p) * c + ci] as i64 * qw[(ci * hw + p) * n + j];
                            }
                        }
                        acc.push(a);
                    }
                }
            }
        }
        // the largest exponent with which the largest accumulator fits 7 bits; then ReLU, and the rounding
        let amax = acc.iter().map(|a| a.abs()).max().unwrap();
        assert!(amax > 0, "the reference has no all-zero layers");
        let mut ko = 6i32;
        while (amax as f64) * 2f64.powi(ko) > 127.0 {
            ko -= 1;
        }
        let relu = layer.activation == Activation::Relu;
        let out: Vec<i32> = acc
            .iter()
            .map(|&a| {
                let a = if relu { a.max(0) } else { a };
                (if ko >= 0 { a << ko } else { a.signum() * rne_shift(a.abs(), (-ko) as u32) }) as i32
            })
            .collect();
        e_in += kw as i64 + ko as i64;
        accs.push(acc.iter().map(|&a| a as i32).collect());
        cur = out.clone();
        outs.push(out);
    }
    Reference { acc: accs, out: outs, exponent: e_in }
}

/// The network in floats, for the size of the quantization error only.
fn float_net(m: &ModelFile, batch: usize, x: &[f32]) -> Vec<f64> {
    let mut cur: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    for (l, layer) in m.layers.iter().enumerate() {
        let w = &m.weights[l];
        let n = layer.out_features as usize;
        let b = |j: usize| if layer.bias { m.biases[l][j] as f64 } else { 0.0 };
        let spec = LayerSpec { m: batch, k: layer.in_features as usize, n, act: layer.activation, ko: 0, kw: 0, kx: 0, bits: 7, bias: false, skip_from: None, input_from: Option::None, zin: 7, geo: layer.geo, wq: false };
        let (oh, ow) = spec.out_positions();
        let spec = LayerSpec { m: batch * oh * ow, ..spec };
        let mut y = Vec::with_capacity(spec.m * n);
        for mi in 0..spec.m {
            for j in 0..n {
                if spec.is_max_pool() {
                    y.push((0..4).map(|kk| cur[spec.read_at(mi, j, kk).unwrap()]).fold(f64::MIN, f64::max));
                    continue;
                }
                let mut a = b(j);
                for kk in 0..spec.k {
                    a += spec.read_at(mi, j, kk).map_or(0.0, |i| cur[i]) * w[kk * n + j] as f64;
                }
                y.push(if layer.activation == Activation::Relu { a.max(0.0) } else { a });
            }
        }
        cur = y;
    }
    cur
}

fn proven(name: &str, m: &ModelFile, batch: usize, seed: u64) -> (NetworkWitness, proof::Proof, Vec<f32>) {
    let x = lcg(seed, batch * m.layers[0].input_per_image(), 0.0, 1.0);
    let wit = NetworkWitness::simulate_model(m, batch, &x).unwrap();
    wit.check().unwrap();
    // the execution is the reference's
    let r = reference(m, batch, &x);
    for l in 0..m.layers.len() {
        assert_eq!(wit.acc[l], r.acc[l], "{name}: the accumulators of layer {l}");
        assert_eq!(wit.out[l], r.out[l], "{name}: the output of layer {l}");
    }
    assert_eq!(exponents(&wit.specs).last().unwrap().1, r.exponent, "{name}: the exponent of the output");
    // and close to the network in floats
    let want = float_net(m, batch, &x);
    let got: Vec<f64> = wit.output().iter().map(|&v| v as f64 * 2f64.powi(-(r.exponent as i32))).collect();
    let (num, den) = got.iter().zip(&want).fold((0.0, 0.0), |(a, b), (g, w)| (a + (g - w) * (g - w), b + w * w));
    let rel = (num / den).sqrt();
    assert!(rel < 0.25, "{name}: the quantized network is {rel} away from the floats");
    let t = std::time::Instant::now();
    let proof = prove_witness(&wit).unwrap();
    let prove_s = t.elapsed().as_secs_f64();
    let public = PublicInputs::new(m, &x).unwrap();
    assert_eq!(public.model.id(), wit.public_inputs().model.id());
    proof::verify(&proof, &public).unwrap();
    let again = proof::Proof::from_bytes(&proof.to_bytes()).unwrap();
    proof::verify(&again, &public).unwrap();
    println!("{name}: {} layers, batch {batch}, error {:.1} % against the floats, proven in {prove_s:.2} s, {} KiB", m.layers.len(), rel * 100.0, proof.to_bytes().len() / 1024);
    (wit, proof, x)
}

#[test]
fn the_networks_of_the_lenet_family_are_proven() {
    use Activation::*;
    // LeNet-5 on MNIST (28 x 28) with a bias on every layer, and on CIFAR-10 (32 x 32 x 3, as zkCNN and DeepProve run it)
    proven("LeNet-5, 28 x 28", &model(lenet5(28, 1), 1, true), 2, 11);
    proven("LeNet-5, 32 x 32 x 3", &model(lenet5(32, 3), 2, true), 1, 12);
    // the two smaller MNIST networks of ZKML-Benchmark: 28_6_16_10_5 and 14_5_11_80_10_3
    let small = vec![Layer::conv2d(28, 28, 1, 5, 6, Relu), Layer::avg_pool2d(24, 24, 6), Layer::conv2d(12, 12, 6, 5, 16, Relu), Layer::avg_pool2d(8, 8, 16), Layer::flat(4, 4, 16, 10, None)];
    proven("28_6_16_10_5", &model(small, 3, false), 2, 13);
    let tiny = vec![Layer::conv2d(14, 14, 1, 3, 5, Relu), Layer::avg_pool2d(12, 12, 5), Layer::conv2d(6, 6, 5, 3, 11, Relu), Layer::avg_pool2d(4, 4, 11), Layer::flat(2, 2, 11, 80, Relu), Layer::new(80, 10, None)];
    proven("14_5_11_80_10_3", &model(tiny, 4, true), 3, 14);
    // with max pooling: LeNet-5 as zkCNN runs it (32 x 32), and the CNN of DeepProve's benchmark (CIFAR-10: 32 x 32 x 3,
    // conv 5 (6), max pooling, conv 5 (16), max pooling, 400 - 120 - 84 - 10)
    proven("LeNet-5 with max pooling, 32 x 32", &model(lenet5_with(32, 1, true), 6, true), 2, 16);
    proven("the CIFAR-10 CNN of DeepProve (max pooling)", &model(lenet5_with(32, 3, true), 7, true), 1, 17);
    // a max pooling as the last layer, on odd sides (the last row and column are read by nothing), and one right after another
    let pools = vec![Layer::conv2d(9, 11, 2, 3, 3, Relu), Layer::max_pool2d(7, 9, 3), Layer::max_pool2d(3, 4, 3)];
    proven("a convolution and two max poolings on 9 x 11", &model(pools, 8, true), 2, 18);
    // a max pooling of the input itself (signed values), then a layer on the feature map
    let first = vec![Layer::max_pool2d(6, 6, 2), Layer::flat(3, 3, 2, 4, None)];
    proven("a max pooling first", &model(first, 9, false), 3, 19);
    // ---- with padding ----
    // LeNet-5 on 28 x 28 as zkCNN runs it: the first convolution has the padding 2 (28 x 28 stays 28 x 28), max pooling
    let mut zk = lenet5_with(32, 1, true);
    zk[0] = Layer::conv2d(28, 28, 1, 5, 6, Relu).with_padding(2);
    proven("LeNet-5 on 28 x 28 with the padding 2 (zkCNN)", &model(zk, 10, true), 2, 20);
    // the shape of a VGG: 3 x 3 convolutions with the padding 1, two in a row, a max pooling behind each group
    let vgg = vec![
        Layer::conv2d(8, 8, 3, 3, 8, Relu).with_padding(1),
        Layer::conv2d(8, 8, 8, 3, 8, Relu).with_padding(1),
        Layer::max_pool2d(8, 8, 8),
        Layer::conv2d(4, 4, 8, 3, 16, Relu).with_padding(1),
        Layer::conv2d(4, 4, 16, 3, 16, Relu).with_padding(1),
        Layer::max_pool2d(4, 4, 16),
        Layer::flat(2, 2, 16, 32, Relu),
        Layer::new(32, 10, None),
    ];
    proven("a small VGG (3 x 3, padding 1)", &model(vgg, 11, true), 2, 21);
    // a padding smaller than "same", a stride of 2 with padding, and an average pooling 3 x 3 with stride 2 and padding 1
    let pool3 = Layer { geo: Geo::Conv { h: 7, w: 7, c: 4, kh: 3, kw: 3, stride: 2, depthwise: true, pad: 1 }, ..Layer::new(9, 4, None) };
    let strided = Layer { geo: Geo::Conv { h: 9, w: 9, c: 2, kh: 5, kw: 5, stride: 2, depthwise: false, pad: 1 }, ..Layer::new(50, 4, Relu) };
    let mixed = vec![strided, Layer::conv2d(4, 4, 4, 3, 4, Relu).with_padding(2), pool3_prep(), pool3];
    proven("padding with a stride, and beyond the size of the map", &model(mixed, 12, true), 2, 22);
    // a convolution as the last layer, a rectangular image, and a convolution right after another
    let odd = vec![Layer::conv2d(7, 9, 2, 3, 4, Relu), Layer::conv2d(5, 7, 4, 3, 3, None)];
    proven("two convolutions on 7 x 9", &model(odd, 5, true), 2, 15);
}

#[test]
fn a_convolution_reads_every_pixel_as_often_as_its_windows_cover_it() {
    // the multiplicity of an input element is the number of matmul rows that read it: counted here by enumerating the reads
    let strided = Layer { geo: Geo::Conv { h: 7, w: 6, c: 2, kh: 3, kw: 3, stride: 2, depthwise: false, pad: 1 }, ..Layer::new(18, 3, Activation::None) };
    for (layer, batch) in [
        (Layer::conv2d(6, 7, 2, 3, 4, Activation::None), 2usize),
        (Layer::avg_pool2d(6, 8, 3), 1),
        (Layer::avg_pool2d(5, 7, 2), 2),
        (Layer::flat(3, 2, 4, 5, Activation::None), 3),
        (Layer::max_pool2d(5, 6, 2), 2),
        // with padding: a 3 x 3 window that keeps the size, a 5 x 5 one with the padding 2 and with 1, and a stride of 2
        (Layer::conv2d(6, 7, 2, 3, 4, Activation::None).with_padding(1), 2),
        (Layer::conv2d(5, 5, 1, 5, 2, Activation::None).with_padding(2), 1),
        (Layer::conv2d(6, 6, 3, 5, 2, Activation::None).with_padding(1), 2),
        (strided, 2),
    ] {
        // (a max pooling has no scale of its own: ko = 0)
        let ko = if matches!(layer.geo, Geo::MaxPool { .. }) { 0 } else { -1 };
        let s = LayerSpec { m: batch, k: layer.in_features as usize, n: layer.out_features as usize, act: Activation::None, ko, kw: 0, kx: 0, bits: 7, bias: false, skip_from: None, input_from: Option::None, zin: 7, geo: layer.geo, wq: false };
        let (oh, ow) = s.out_positions();
        let s = LayerSpec { m: batch * oh * ow, ..s };
        validate(&[s]).unwrap();
        let (rows, cols) = s.input_dims();
        let mut count = vec![0u32; rows * cols];
        // (the rows that read: an output position reads each of its inputs once, with the randomized product check; a depthwise
        // convolution has a row per output element, which reads the inputs of its own channel)
        for mi in 0..s.m {
            for ni in 0..if s.randomized() { 1 } else { s.n } {
                for kk in 0..s.k {
                    // (a position of the window in the padding reads nothing)
                    if let Some(e) = s.read_at(mi, ni, kk) {
                        count[e] += 1;
                    }
                }
            }
        }
        for (e, &c) in count.iter().enumerate() {
            assert_eq!(s.reads(e / cols, e % cols), c, "{:?}: element {e}", layer.geo);
        }
        // every read is inside the image of its row
        let per_image = rows / batch;
        for mi in 0..s.m {
            let img = mi / (oh * ow);
            for kk in 0..s.k {
                if let Some(e) = s.read_at(mi, 0, kk) {
                    assert_eq!(e / cols / per_image, img);
                }
            }
            // with padding too: every window has a position inside the image
            assert!((0..s.k).any(|kk| s.read_at(mi, 0, kk).is_some()));
        }
    }
    // an odd side: the last row and column of a 2 x 2 pooling are read by nothing
    let s = LayerSpec { m: 2 * 3, k: 4, n: 2, act: Activation::None, ko: -1, kw: 0, kx: 0, bits: 7, bias: false, skip_from: None, input_from: Option::None, zin: 7, geo: Geo::Conv { h: 5, w: 7, c: 2, kh: 2, kw: 2, stride: 2, depthwise: true, pad: 0 }, wq: false };
    assert_eq!((s.reads(4 * 7, 0), s.reads(6, 1), s.reads(0, 0)), (0, 0, 1));
}

#[test]
fn forged_convolutions_are_refused() {
    use Activation::*;
    let layers = vec![Layer::conv2d(8, 8, 1, 3, 4, Relu), Layer::avg_pool2d(6, 6, 4), Layer::flat(3, 3, 4, 5, None)];
    let m = model(layers.clone(), 7, true);
    let (wit, proof, x) = proven("a small network", &m, 2, 21);
    let public = PublicInputs::new(&m, &x).unwrap();

    // another accumulator, another activation, another output: the witness is refused, and so is a proof made without the check
    let (mut tried, mut reached) = (0, 0);
    for l in 0..3 {
        for index in [0usize, 1, wit.acc[l].len() / 2, wit.acc[l].len() - 1] {
            let mut forged = wit.clone();
            forged.acc[l][index] += 1;
            assert!(forged.check().is_err(), "layer {l}: another accumulator passes the check");
            let made = prove_unchecked(&forged);
            reached += made.is_ok() as usize;
            assert!(made.map_or(true, |p| proof::verify(&p, &public).is_err()), "layer {l}: a proof of another accumulator verifies");
            let mut forged = wit.clone();
            forged.out[l][index] = if forged.out[l][index] == 0 { 1 } else { 0 };
            assert!(forged.check().is_err(), "layer {l}: another output passes the check");
            assert!(prove_unchecked(&forged).map_or(true, |p| proof::verify(&p, &public).is_err()), "layer {l}: a proof of another output verifies");
            tried += 2;
        }
    }
    // a pixel of the quantized input changed: every window over it would read another value than the committed quantization
    let mut forged = wit.clone();
    forged.q_x0[9] += 1;
    assert!(forged.check().is_err());
    assert!(prove_unchecked(&forged).map_or(true, |p| proof::verify(&p, &public).is_err()), "a proof with another input pixel verifies");

    // The windows of another image. The execution of the same model on a shifted image is a consistent trace: every accumulator
    // is the dot product of what its matmul row holds. A malicious prover presents it for THIS input: the component of the
    // quantized input is this input's (captured from the honest trace and put in the place of the other one), everything else
    // is the other execution's. Every constraint of every row holds; only the lookups by position say that the matmul rows
    // read pixels the input does not have there. The proof is made and must not verify.
    let mut shifted = x.clone();
    shifted.rotate_left(1);
    let other = NetworkWitness::simulate_model(&m, 2, &shifted).unwrap();
    assert_ne!(other.output(), wit.output(), "(the shifted image has another output)");
    assert_eq!(other.specs[0].kx, wit.specs[0].kx, "(the same scale of the input: the same quantization component)");
    let honest_input: Rc<RefCell<Option<Vec<BaseColumn>>>> = Rc::new(RefCell::new(Option::None));
    let keep = honest_input.clone();
    set_hook(move |kind, cols| {
        if matches!(kind, Kind::Tensor { which: Which::X, .. }) {
            *keep.borrow_mut() = Some(cols.clone());
        }
    });
    prove_unchecked(&wit).unwrap();
    let put = honest_input.clone();
    set_hook(move |kind, cols| {
        if matches!(kind, Kind::Tensor { which: Which::X, .. }) {
            *cols = put.borrow().clone().expect("captured");
        }
    });
    let made = prove_unchecked(&other);
    clear_hook();
    let forged = made.expect("every constraint of the forged trace holds: the proof is made");
    assert_eq!(forged.output, proof::prove_witness(&other).unwrap().output, "(it claims the output of the other image)");
    assert!(proof::verify(&forged, &public).is_err(), "SOUNDNESS: the windows of another image verify for this one");
    assert!(proof::verify(&forged, &PublicInputs::new(&m, &shifted).unwrap()).is_err());

    // the statement names another geometry: refused (the model of the verifier has its own)
    for edit in [
        |s: &mut LayerSpec| s.geo = Geo::Conv { h: 8, w: 8, c: 1, kh: 3, kw: 3, stride: 1, depthwise: true, pad: 0 },
        |s: &mut LayerSpec| s.geo = Geo::Dense,
        |s: &mut LayerSpec| s.geo = Geo::Conv { h: 8, w: 8, c: 1, kh: 3, kw: 3, stride: 2, depthwise: false, pad: 0 },
        |s: &mut LayerSpec| s.geo = Geo::Conv { h: 6, w: 8, c: 1, kh: 3, kw: 3, stride: 1, depthwise: false, pad: 0 },
    ] {
        let mut forged = proof.clone();
        edit(&mut forged.specs[0]);
        assert!(proof::verify(&forged, &public).is_err(), "a statement with another geometry verifies: {:?}", forged.specs[0].geo);
    }
    // the same weights as a model with another geometry: another model (another id), and the proof is not about it
    let mut other = m.clone();
    other.layers[0] = Layer { geo: Geo::Conv { h: 8, w: 8, c: 1, kh: 3, kw: 3, stride: 1, depthwise: false, pad: 0 }, ..Layer::new(9, 4, Relu).with_bias() };
    assert_eq!(PublicInputs::new(&other, &x).unwrap().model.id(), public.model.id(), "(the same layer spelled out)");
    let mut flat = m.clone();
    flat.layers[2] = Layer::new(36, 5, None).with_bias();
    assert!(PublicInputs::new(&flat, &x).is_err() || PublicInputs::new(&flat, &x).unwrap().model.id() != public.model.id());
    // the same images in another order are another input
    let mut swapped = x.clone();
    swapped.swap(0, 1);
    assert!(proof::verify(&proof, &PublicInputs::new(&m, &swapped).unwrap()).is_err());
    // ---- max pooling: an output that is not the largest of its window ----
    let layers = vec![Layer::conv2d(8, 8, 1, 3, 4, Relu), Layer::max_pool2d(6, 6, 4), Layer::flat(3, 3, 4, 5, None)];
    let mp = model(layers, 31, true);
    let (wit, proof, x) = proven("a small network with a max pooling", &mp, 2, 41);
    let public = PublicInputs::new(&mp, &x).unwrap();
    let s = wit.specs[1];
    let mut refused = 0;
    for r in 0..wit.out[1].len() {
        let window: Vec<i32> = (0..4).map(|kk| wit.out[0][s.read_index(r / s.n, r % s.n, kk)]).collect();
        // another input of the window (a smaller one), one more than the largest, one less
        let mut others: Vec<i32> = window.iter().copied().filter(|&v| v != wit.out[1][r]).collect();
        others.extend([wit.out[1][r] + 1, wit.out[1][r] - 1]);
        for o in others {
            let mut forged = wit.clone();
            for t in [&mut forged.out, &mut forged.acc, &mut forged.pre] {
                t[1][r] = o;
            }
            assert!(forged.check().is_err(), "an output {o} of the window {window:?} passes the check");
            assert!(prove_unchecked(&forged).map_or(true, |p| proof::verify(&p, &public).is_err()), "SOUNDNESS: a proof with the output {o} of the window {window:?} verifies");
            refused += 1;
        }
        if r > 12 {
            break;
        }
    }
    assert!(refused > 20);
    // a statement that gives the pooling a scale, weights, or a bias is not one
    for bad in [LayerSpec { ko: -1, ..s }, LayerSpec { kw: 1, ..s }, LayerSpec { bias: true, ..s }, LayerSpec { act: Relu, ..s }, LayerSpec { n: 3, ..s }, LayerSpec { geo: Geo::MaxPool { h: 1, w: 6, c: 4 }, ..s }] {
        assert!(validate(&[wit.specs[0], bad]).is_err(), "{bad:?}");
        let mut forged = proof.clone();
        forged.specs[1] = bad;
        assert!(proof::verify(&forged, &public).is_err());
    }
    // the same network with the average pooling is another model
    assert!(proof::verify(&proof, &PublicInputs::new(&model(vec![Layer::conv2d(8, 8, 1, 3, 4, Relu), Layer::avg_pool2d(6, 6, 4), Layer::flat(3, 3, 4, 5, None)], 31, true), &x).unwrap()).is_err());
    // a blank image: the all-zero tensors in front of and behind the pooling have the exponents the statement says
    let blank = vec![0.0f32; x.len()];
    for bias in [false, true] {
        let m0 = model(vec![Layer::conv2d(8, 8, 1, 3, 4, Relu), Layer::max_pool2d(6, 6, 4), Layer::flat(3, 3, 4, 5, None)], 33, bias);
        let w0 = NetworkWitness::simulate_model(&m0, 2, &blank).unwrap();
        w0.check().unwrap();
        proof::verify(&prove_witness(&w0).unwrap(), &PublicInputs::new(&m0, &blank).unwrap()).unwrap();
    }

    // a padding the window does not allow, in a statement
    for pad in [3u32, 4, 1000, u32::MAX] {
        assert!(validate(&[LayerSpec { geo: Geo::Conv { h: 8, w: 8, c: 1, kh: 3, kw: 3, stride: 1, depthwise: false, pad }, ..wit.specs[0] }]).is_err(), "padding {pad}");
    }
    // geometries that are not one: refused as statements
    let spec = wit.specs[0];
    for bad in [
        LayerSpec { geo: Geo::Conv { h: 8, w: 8, c: 1, kh: 9, kw: 3, stride: 1, depthwise: false, pad: 0 }, ..spec },
        LayerSpec { geo: Geo::Conv { h: 8, w: 8, c: 1, kh: 3, kw: 3, stride: 0, depthwise: false, pad: 0 }, ..spec },
        LayerSpec { geo: Geo::Conv { h: 8, w: 8, c: 2, kh: 3, kw: 3, stride: 1, depthwise: false, pad: 0 }, ..spec },
        LayerSpec { m: spec.m + 1, ..spec },
        LayerSpec { skip_from: Some(-1), ..spec },
    ] {
        assert!(validate(&[bad]).is_err(), "{:?}", bad.geo);
    }
    // (a forged accumulator or output breaks a constraint of its own row: the prover cannot even make such a proof. The forgery
    // above is the one that satisfies every row and reaches the verifier.)
    println!("{tried} forged witnesses refused ({reached} of them became proofs, which the verifier refused)");
}

/// A residual network: convolutions that add the output of an earlier layer (`relu(conv(conv(x)) + x)`), one of them the output of
/// a max pooling. The tensor a skip connection adds is also what a convolution reads: whoever yields it counts both.
fn residual_cnn() -> Vec<Layer> {
    use Activation::*;
    vec![
        Layer::conv2d(8, 8, 3, 3, 8, Relu).with_padding(1),              // 0: x
        Layer::conv2d(8, 8, 8, 3, 8, Relu).with_padding(1),              // 1
        Layer::conv2d(8, 8, 8, 3, 8, Relu).with_padding(1).with_skip(0), // 2: relu(conv(conv(x)) + x)
        Layer::conv2d(8, 8, 8, 3, 8, None).with_padding(1).with_skip(2), // 3: the layer in front is added to this one (no activation)
        Layer::max_pool2d(8, 8, 8),                                     // 4
        Layer::conv2d(4, 4, 8, 3, 8, Relu).with_padding(1),              // 5
        Layer::conv2d(4, 4, 8, 3, 8, Relu).with_padding(1).with_skip(4), // 6: adds the output of the pooling
        Layer::flat(4, 4, 8, 10, None),
    ]
}

#[test]
fn convolutions_with_skip_connections_are_proven() {
    use Activation::*;
    let m = model(residual_cnn(), 61, true);
    let batch = 2;
    let x = lcg(62, batch * m.layers[0].input_per_image(), 0.0, 1.0);
    let wit = NetworkWitness::simulate_model(&m, batch, &x).unwrap();
    wit.check().unwrap();
    // the skip connection is in the accumulators: from the definition, `x @ w + b + a * 2^d` (or `a` rounded to the accumulator)
    for (l, src) in [(2usize, 0usize), (3, 2), (6, 4)] {
        let s = &wit.specs[l];
        let d = tt_zkml::air::spec::skip_shift(&wit.specs, l).unwrap();
        let plain = {
            let mut specs = wit.specs.clone();
            specs[l].skip_from = Option::None;
            tt_zkml::witness::accumulate(&specs, l, if l == 0 { &wit.q_x0 } else { &wit.out[l - 1] }, &wit.q_w[l], &wit.b_q[l], &[])
        };
        for i in 0..s.m * s.n {
            let a = wit.out[src][i];
            let add = if d < 0 { tt_zkml::air::spec::skip_round(a, (-d) as u32) } else { a << d };
            assert_eq!(wit.acc[l][i], plain[i] + add, "layer {l}, element {i}");
        }
        assert!(wit.out[src].iter().any(|&v| v != 0), "layer {l}: the added tensor is not all zero");
    }
    let p = prove_witness(&wit).unwrap();
    proof::verify(&p, &PublicInputs::new(&m, &x).unwrap()).unwrap();
    // not a proof of the same network without one of its skip connections
    let mut other = m.clone();
    other.layers[2].skip_from = Option::None;
    assert!(proof::verify(&p, &PublicInputs::new(&other, &x).unwrap()).is_err());
    // an accumulator that leaves the added value out is not provable
    let mut forged = wit.clone();
    let d = tt_zkml::air::spec::skip_shift(&wit.specs, 2).unwrap();
    let at = (0..forged.acc[2].len()).find(|&i| wit.out[0][i] != 0).unwrap();
    forged.acc[2][at] -= if d < 0 { tt_zkml::air::spec::skip_round(wit.out[0][at], (-d) as u32).max(1) } else { wit.out[0][at] << d };
    assert!(forged.check().is_err());
    assert!(prove_unchecked(&forged).map_or(true, |p| proof::verify(&p, &PublicInputs::new(&m, &x).unwrap()).is_err()));
    // what a skip connection cannot be: another number of channels, another number of rows, a pooling or a layer on a feature map with one
    let refused = |layers: Vec<Layer>| NetworkWitness::simulate_model(&model(layers, 63, true), 1, &lcg(64, 8 * 8 * 3, 0.0, 1.0)).is_err();
    assert!(refused(vec![Layer::conv2d(8, 8, 3, 3, 8, Relu).with_padding(1), Layer::conv2d(8, 8, 8, 3, 16, Relu).with_padding(1).with_skip(0)]), "other channels");
    assert!(refused(vec![Layer::conv2d(8, 8, 3, 3, 8, Relu).with_padding(1), Layer::conv2d(8, 8, 8, 3, 8, Relu).with_skip(0)]), "other rows (6 x 6 from 8 x 8)");
    assert!(refused(vec![Layer::conv2d(8, 8, 3, 3, 3, Relu).with_padding(1).with_skip(-1)]), "the input of a network that starts with a convolution");
}

/// A residual block with a projection shortcut, as a ResNet has it where the size of the map changes:
/// `relu(conv(conv(x)) + proj(x))`, the projection a 1 x 1 convolution with the stride 2. It is a branch: the projection and the
/// block's first convolution both read `x`.
fn projection_block() -> Vec<Layer> {
    use Activation::*;
    let conv = |h: u32, c: u32, k: u32, stride: u32, pad: u32, n: u32, act| Layer { geo: Geo::Conv { h, w: h, c, kh: k, kw: k, stride, depthwise: false, pad }, ..Layer::new(c * k * k, n, act) };
    vec![
        conv(8, 3, 3, 1, 1, 8, Relu),                   // 0: x, 8 x 8 x 8
        conv(8, 8, 1, 2, 0, 16, None),                  // 1: proj(x), 4 x 4 x 16
        conv(8, 8, 3, 2, 1, 16, Relu).with_input(0),    // 2: the first convolution of the block reads x, not the projection
        conv(4, 16, 3, 1, 1, 16, Relu).with_skip(1),    // 3: relu(conv(.) + proj(x))
        conv(4, 16, 3, 1, 1, 16, Relu),                 // 4
        conv(4, 16, 3, 1, 1, 16, Relu).with_skip(3),    // 5: an identity block behind it
        Layer::flat(4, 4, 16, 10, None),
    ]
}

#[test]
fn a_projection_shortcut_is_proven() {
    use Activation::*;
    let m = model(projection_block(), 71, true);
    let batch = 2;
    let x = lcg(72, batch * m.layers[0].input_per_image(), 0.0, 1.0);
    let wit = NetworkWitness::simulate_model(&m, batch, &x).unwrap();
    wit.check().unwrap();
    // layer 2 reads the output of layer 0: its accumulators are those of that tensor, from the definition (and not of layer 1)
    assert_eq!(wit.x(2), wit.out[0].as_slice());
    let s = &wit.specs[2];
    for mi in [0usize, 5, s.m - 1] {
        for ni in [0usize, s.n - 1] {
            let want: i32 = wit.b_q[2][ni] + (0..s.k).map(|kk| wit.out[0].get(s.read_index(mi, ni, kk)).copied().unwrap_or(0) * wit.q_w[2][kk * s.n + ni]).sum::<i32>();
            assert_eq!(wit.acc[2][mi * s.n + ni], want, "row {mi}, column {ni}");
        }
    }
    // and its scale is that of what it reads
    let e = exponents(&wit.specs);
    assert_eq!(tt_zkml::air::spec::acc_exponent(&wit.specs, 2), e[0].1 + wit.specs[2].kw as i64);
    let p = prove_witness(&wit).unwrap();
    proof::verify(&p, &PublicInputs::new(&m, &x).unwrap()).unwrap();
    // the witness of a device trace of this model is the same one
    let sm = |v: i32| if v < 0 { 0x8000_0000 | v.unsigned_abs() } else { v as u32 };
    let trace = tt_zkml::Trace {
        batch: batch as u32,
        in_features: m.layers[0].in_features,
        scaler_x: 2f32.powi(wit.specs[0].kx),
        layers: wit.specs.iter().zip(&wit.acc).map(|(s, a)| tt_zkml::LayerTrace { out_features: s.n as u32, scaler_w: 2f32.powi(s.kw), scaler_out: 2f32.powi(s.ko), acc: a.iter().map(|&v| sm(v)).collect() }).collect(),
        output: wit.output().iter().map(|&v| if v < 0 { 0x80 | v.unsigned_abs() as u8 } else { v as u8 }).collect(),
        activation_bits: 7,
        output16: Vec::new(),
        output_exponent: e.last().unwrap().1 as i32,
    };
    let from = NetworkWitness::from_trace(&m, &x, &trace).unwrap();
    assert_eq!((&from.acc, &from.out), (&wit.acc, &wit.out));
    // not a proof of the model whose block reads another tensor (the same shapes: layer 2 reading layer 0 against an identity
    // block in its place is another model, with another commitment)
    let mut other = m.clone();
    other.layers[5].skip_from = Option::None;
    assert!(proof::verify(&p, &PublicInputs::new(&other, &x).unwrap()).is_err());
    assert_ne!(tt_zkml::proof::ModelCommitment::new(&m).unwrap().id(), {
        let mut same_shapes = m.clone();
        same_shapes.layers[4].input_from = Some(2); // (layer 4 reading layer 2: the same shape as layer 3)
        same_shapes.layers[5].skip_from = Some(2);
        tt_zkml::proof::ModelCommitment::new(&same_shapes).map(|c| c.id()).unwrap_or([0; 32])
    });
    // an accumulator computed from the tensor in front (the projection) instead is not provable
    let mut forged = wit.clone();
    forged.acc[2][3] += 1;
    assert!(forged.check().is_err());
    assert!(prove_unchecked(&forged).map_or(true, |p| proof::verify(&p, &PublicInputs::new(&m, &x).unwrap()).is_err()));
    // what a layer cannot read: the layer in front named as such, a later layer, the input of the network, a tensor of another shape
    let refused = |f: &dyn Fn(&mut Vec<Layer>)| {
        let mut layers = projection_block();
        f(&mut layers);
        NetworkWitness::simulate_model(&model(layers, 73, true), 1, &lcg(74, 8 * 8 * 3, 0.0, 1.0)).is_err()
    };
    assert!(refused(&|l| l[3].input_from = Some(2)), "the layer in front");
    assert!(refused(&|l| l[2].input_from = Some(4)), "a later layer");
    assert!(refused(&|l| l[2].input_from = Some(-1)), "the input of the network");
    assert!(refused(&|l| l[4].input_from = Some(0)), "another shape");
}

/// A device trace of a model with convolutions and a max pooling (the scalers and the accumulators of every layer, a pooling
/// with the scalers 1 and its output as its accumulators: what `examples/vgg_device.rs` assembles from the calls of the
/// device) gives the witness of the CPU execution, and `proof::prove` proves it.
#[test]
fn a_trace_of_a_convolutional_model_is_proven() {
    use Activation::*;
    let layers = vec![
        Layer::conv2d(8, 8, 3, 3, 8, Relu).with_padding(1),
        Layer::max_pool2d(8, 8, 8),
        Layer::conv2d(4, 4, 8, 3, 16, Relu).with_padding(1),
        Layer::max_pool2d(4, 4, 16),
        Layer::flat(2, 2, 16, 32, Relu),
        Layer::new(32, 10, None),
    ];
    let m = model(layers, 31, true);
    let batch = 2;
    let x = lcg(32, batch * m.layers[0].input_per_image(), 0.0, 1.0);
    let wit = NetworkWitness::simulate_model(&m, batch, &x).unwrap();
    let sm = |v: i32| if v < 0 { 0x8000_0000 | v.unsigned_abs() } else { v as u32 };
    let mut trace = tt_zkml::Trace {
        batch: batch as u32,
        in_features: m.layers[0].in_features,
        scaler_x: 2f32.powi(wit.specs[0].kx),
        layers: wit.specs.iter().zip(&wit.acc).map(|(s, a)| tt_zkml::LayerTrace { out_features: s.n as u32, scaler_w: 2f32.powi(s.kw), scaler_out: 2f32.powi(s.ko), acc: a.iter().map(|&v| sm(v)).collect() }).collect(),
        output: wit.output().iter().map(|&v| if v < 0 { 0x80 | v.unsigned_abs() as u8 } else { v as u8 }).collect(),
        activation_bits: 7,
        output16: Vec::new(),
        output_exponent: exponents(&wit.specs).last().unwrap().1 as i32,
    };
    let from = NetworkWitness::from_trace(&m, &x, &trace).unwrap();
    from.check().unwrap();
    assert_eq!((&from.acc, &from.out, &from.q_w, &from.b_q, &from.q_x0), (&wit.acc, &wit.out, &wit.q_w, &wit.b_q, &wit.q_x0));
    let p = proof::prove(&m, &x, &trace).unwrap();
    proof::verify(&p, &PublicInputs::new(&m, &x).unwrap()).unwrap();
    // a trace with another accumulator of a convolution, or another output of a pooling, is not one of this model on this input
    for l in [0, 1] {
        trace.layers[l].acc[5] ^= 1;
        assert!(proof::prove(&m, &x, &trace).is_err(), "layer {l}");
        trace.layers[l].acc[5] ^= 1;
    }
    // nor is one with the accumulators of another number of rows
    trace.layers[2].acc.pop();
    assert!(NetworkWitness::from_trace(&m, &x, &trace).is_err());
}

/// VGG11 and VGG16 on CIFAR-10 at full size, as zkCNN runs them (3 x 3 convolutions with the padding 1, 2 x 2 max pooling,
/// 512 - 512 - 10 behind them), one image: executed, proven, verified. Minutes and tens of GiB: not part of the ordinary run.
///     cargo test --release --features forgery --test cnn vgg -- --ignored --nocapture        (VGG=11 or VGG=16 for one of them;
///     VGG_NO_PROVE=1: the execution and the check of the witness only)
/// On a machine with 31 GiB (2026-12-17) VGG11 is executed and its proof does not fit the memory.
#[test]
#[ignore]
fn vgg11_and_vgg16_at_full_size() {
    use Activation::*;
    // (the channels of every convolution; 0: a max pooling)
    let configs: [(&str, &[u32]); 2] = [
        ("VGG11", &[64, 0, 128, 0, 256, 256, 0, 512, 512, 0, 512, 512, 0]),
        ("VGG16", &[64, 64, 0, 128, 128, 0, 256, 256, 256, 0, 512, 512, 512, 0, 512, 512, 512, 0]),
    ];
    let only = std::env::var("VGG").ok();
    for (name, config) in configs {
        if only.as_ref().is_some_and(|o| !name.ends_with(o.as_str())) {
            continue;
        }
        // (VGG_SIDE=224: the networks on ImageNet, 224 x 224 with 4096 - 4096 - 1000 behind the convolutions; their first fully
        // connected layer has 25,088 x 4096 weights, which only the commitment of the quantized weights takes: QUANTIZED=1)
        let imagenet = std::env::var("VGG_SIDE").ok().as_deref() == Some("224");
        let quantized = std::env::var("QUANTIZED").is_ok();
        let (mut side, mut c) = (if imagenet { 224u32 } else { 32 }, 3u32);
        let mut layers = Vec::new();
        for &ch in config {
            if ch == 0 {
                layers.push(Layer::max_pool2d(side, side, c));
                side /= 2;
            } else {
                layers.push(Layer::conv2d(side, side, c, 3, ch, Relu).with_padding(1));
                c = ch;
            }
        }
        let (hidden, classes) = if imagenet { (4096, 1000) } else { (512, 10) };
        layers.extend([Layer::flat(side, side, c, hidden, Relu), Layer::new(hidden, hidden, Relu), Layer::new(hidden, classes, None)]);
        let m = model(layers, 77, true);
        let params: usize = m.weights.iter().chain(&m.biases).map(|w| w.len()).sum();
        let macs: u64 = m.layers.iter().filter(|l| l.weights() > 0).map(|l| {
            let s = LayerSpec { m: 1, k: l.in_features as usize, n: l.out_features as usize, act: None, ko: -1, kw: 0, kx: 0, bits: 7, bias: false, skip_from: Option::None, input_from: Option::None, zin: 7, geo: l.geo, wq: false };
            let (oh, ow) = s.out_positions();
            (oh * ow * s.k * s.n) as u64
        }).sum();
        let x = lcg(5, m.layers[0].input_per_image(), 0.0, 1.0);
        let rss = || std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()))).unwrap_or(0.0) / 1048576.0;
        println!("{name}: {} layers, {params} parameters, {:.0} M multiply-adds for one image", m.layers.len(), macs as f64 / 1e6);
        // (CERTIFIED=1: the certified commitment, made first: the integers of the model, certified chunk by chunk to be the
        // quantization of its floats; the proof of the image is then made against the kept tree and verified against it)
        let certified = std::env::var("CERTIFIED").is_ok().then(|| {
            let t = std::time::Instant::now();
            let kept = tt_zkml::proof::ProverModel::new_certified(&m).unwrap();
            let cert = kept.commitment.certificate.as_ref().unwrap();
            println!("{name}: certified in {:.1} s, certificate {:.1} MiB, peak memory {:.1} GiB", t.elapsed().as_secs_f64(), cert.proof.len() as f64 / 1048576.0, rss());
            let t = std::time::Instant::now();
            kept.commitment.verify_certificate().unwrap();
            println!("{name}: certificate verified in {:.1} s, peak memory {:.1} GiB", t.elapsed().as_secs_f64(), rss());
            let t = std::time::Instant::now();
            assert_eq!(kept.commitment.id(), tt_zkml::proof::ModelCommitment::new(&m).unwrap().id());
            println!("{name}: its id is the id of the commitment of the floats (made in {:.1} s)", t.elapsed().as_secs_f64());
            kept
        });
        let quantized = quantized || certified.is_some();
        let t = std::time::Instant::now();
        let wit = NetworkWitness::simulate_model(&m, 1, &x).unwrap();
        let wit = if quantized { wit.for_quantized_commitment() } else { wit };
        let execute_s = t.elapsed().as_secs_f64();
        let want = float_net(&m, 1, &x);
        let e = exponents(&wit.specs).last().unwrap().1;
        let got: Vec<f64> = wit.output().iter().map(|&v| v as f64 * 2f64.powi(-(e as i32))).collect();
        let (num, den) = got.iter().zip(&want).fold((0.0, 0.0), |(a, b), (g, w)| (a + (g - w) * (g - w), b + w * w));
        let arg = |v: &[f64]| v.iter().enumerate().fold((0, f64::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        println!("{name}: executed on the CPU in {execute_s:.1} s; error {:.1} % against the floats, the same class: {}", (num / den).sqrt() * 100.0, arg(&got) == arg(&want));
        if std::env::var("VGG_NO_PROVE").is_ok() {
            // (the execution alone, on a machine whose memory does not hold the proof)
            wit.check().unwrap();
            println!("{name}: the witness is consistent; not proven (VGG_NO_PROVE), peak memory {:.1} GiB", rss());
            continue;
        }
        let t = std::time::Instant::now();
        let proof = match &certified {
            Some(kept) => kept.prove_witness(&wit).unwrap(),
            Option::None => prove_witness(&wit).unwrap(),
        };
        let prove_s = t.elapsed().as_secs_f64();
        let bytes = proof.to_bytes().len();
        println!("{name}: proven in {prove_s:.1} s, {:.1} MiB, peak memory {:.1} GiB", bytes as f64 / 1048576.0, rss());
        let t = std::time::Instant::now();
        let public = match &certified {
            Some(kept) => Ok(PublicInputs { model: kept.commitment.clone(), input: x.clone() }),
            Option::None if quantized => PublicInputs::new_quantized(&m, &x),
            Option::None => PublicInputs::new(&m, &x),
        }
        .unwrap();
        println!("{name}: model committed in {:.1} s", t.elapsed().as_secs_f64());
        let t = std::time::Instant::now();
        proof::verify(&proof, &public).unwrap();
        println!("{name}: verified in {:.1} s (with the key of the model built for it)", t.elapsed().as_secs_f64());
    }
}

/// The weights of an average pooling are not parameters of a model: left out (an empty tensor) they are filled in as 1/4, in
/// the execution, the commitment and the proof alike; given, they must be 1/4. A model directory has no file for them, nor for
/// a max pooling.
#[test]
fn the_weights_of_an_average_pooling_are_filled_in() {
    let given = model(lenet5_with(16, 1, false), 31, true);
    let pools: Vec<usize> = given.layers.iter().enumerate().filter(|(_, l)| l.is_avg_pool2d()).map(|(i, _)| i).collect();
    assert_eq!(pools.len(), 2, "LeNet-5 has two poolings");
    assert!(pools.iter().all(|&l| given.weights[l] == Layer::avg_pool_weights(given.layers[l].out_features)));
    let mut left_out = given.clone();
    pools.iter().for_each(|&l| left_out.weights[l].clear());
    assert_eq!(left_out.completed().unwrap().weights, given.weights);
    assert!(matches!(given.completed().unwrap(), std::borrow::Cow::Borrowed(_)), "nothing to fill in: no copy");

    let x = lcg(7, 2 * 256, 0.0, 1.0);
    let (a, b) = (NetworkWitness::simulate_model(&given, 2, &x).unwrap(), NetworkWitness::simulate_model(&left_out, 2, &x).unwrap());
    assert!(a.acc == b.acc && a.out == b.out && a.q_w == b.q_w && a.specs == b.specs, "the same execution");
    // one model: the same commitment, of either kind, and a proof of one verifies against the other
    let (pa, pb) = (PublicInputs::new(&given, &x).unwrap(), PublicInputs::new(&left_out, &x).unwrap());
    assert_eq!(pa.model, pb.model);
    assert_eq!(proof::ModelCommitment::new_quantized(&given).unwrap(), proof::ModelCommitment::new_quantized(&left_out).unwrap());
    let p = prove_witness(&b).unwrap();
    proof::verify(&p, &pa).unwrap();

    // other weights in a layer of this shape: refused wherever a model enters
    let mut wrong = given.clone();
    wrong.weights[pools[0]][3] = 0.5;
    assert!(wrong.completed().is_err());
    let e = NetworkWitness::simulate_model(&wrong, 2, &x).unwrap_err().to_string();
    assert!(e.contains("an average pooling has the weights 1/4"), "{e}");
    assert!(PublicInputs::new(&wrong, &x).is_err() && proof::ModelCommitment::new_quantized(&wrong).is_err());
    // (a tensor of another size is not filled in or judged here: the shapes are checked where they always were)
    let mut short = given.clone();
    short.weights[pools[0]].pop();
    assert!(short.completed().is_ok() && NetworkWitness::simulate_model(&short, 2, &x).is_err());
    // a depthwise 2 x 2 convolution with a bias (or an activation) is not a pooling: it keeps its own weights
    let mut learned = given.clone();
    learned.layers[pools[0]].bias = true;
    learned.biases.resize(learned.layers.len(), Vec::new());
    learned.biases[pools[0]] = vec![0.0; learned.layers[pools[0]].out_features as usize];
    learned.weights[pools[0]][3] = 0.5;
    assert!(!learned.layers[pools[0]].is_avg_pool2d() && learned.completed().is_ok());
    assert_ne!(NetworkWitness::simulate_model(&learned, 2, &x).unwrap().out, a.out);

    // a model directory: no file of weights for a pooling (average or max), and the model read back is the model
    for (name, m) in [("avg", &left_out), ("max", &model(lenet5_with(16, 1, true), 32, true))] {
        let dir = std::env::temp_dir().join(format!("tt_zkml_pool_weights_{}_{name}", std::process::id()));
        tt_zkml::modelfile::save_model(&dir, m).unwrap();
        let back = tt_zkml::modelfile::load_model(&dir).unwrap();
        let want = m.completed().unwrap();
        assert!(back.layers == want.layers && back.weights == want.weights && back.biases == want.biases, "{name}: the model read back");
        for (l, layer) in m.layers.iter().enumerate() {
            let pooling = layer.is_avg_pool2d() || layer.weights() == 0;
            assert_eq!(dir.join(format!("w{l}.f32")).exists(), !pooling, "{name}: the file of layer {l}");
        }
        assert_eq!(NetworkWitness::simulate_model(&back, 2, &x).unwrap().out, NetworkWitness::simulate_model(m, 2, &x).unwrap().out);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
