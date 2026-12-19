// VGG16 (CIFAR-10 and ImageNet sizes) as the quantized network of tt-zkml, on the CPU with AVX-512 VNNI and on the device:
// the same integers (the scalers, the int32 accumulators of every layer, the output), compared; no proof.
//
//     tt-zkml-bench vgg <cifar|imagenet|side> [images]      (a side: a multiple of 32, with the 4096 - 4096 - 1000 of ImageNet)
//
// THREADS=1,16,32   the thread counts of the CPU runs (default: 1, the cores, the hardware threads)
// SECS=<seconds>    how long each CPU run is repeated (default 3; at least 3 passes)
// NO_DEVICE=1       the CPU only
// CHECK=1           also compare the CPU's integers with the library's reference execution (slow for ImageNet: minutes)
//
// The CPU code: 7-bit activations as unsigned bytes (offset by 128) against 7-bit signed weights with VPDPBUSD, four outputs
// at a time, int32 accumulators. A 3 x 3 convolution gathers the window of an output position from a padded copy of the
// feature map (three copies of 3 * c bytes: the weights are laid out window position first, channel last, as the map is) and
// is then the dot products of a fully connected layer; the rows of the image are spread over the threads. Everything else
// (the scalers, the rounding, ReLU, the bias) is the library's own code. Straightforward, not tuned: no cache blocking, no
// Winograd, no per-shape code.

use rayon::prelude::*;
use std::arch::x86_64::*;
use std::time::Instant;
use tt_zkml::air::spec::{self, activate, choose_ko_for, pot_exponent_for, Geo, LayerSpec, QMAX};
use tt_zkml::modelfile::ModelFile;
use tt_zkml::witness::{effective, quantize, NetworkWitness};
use tt_zkml::{Activation, Device, Dtype, Layer, Model};

pub fn lcg(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            lo + ((s >> 40) as f32 / (1u64 << 24) as f32) * (hi - lo)
        })
        .collect()
}

/// VGG16 with random weights (uniform, the scale of a layer from its inputs) and a bias in every layer with weights.
/// `side`: of the square image (32: the network on CIFAR-10, with 512 - 512 - 10 behind the convolutions; another side, as
/// 224 for ImageNet: 4096 - 4096 - 1000).
pub fn vgg16(side: u32) -> ModelFile {
    let imagenet = side != 32;
    let config = [64u32, 64, 0, 128, 128, 0, 256, 256, 256, 0, 512, 512, 512, 0, 512, 512, 512, 0];
    let (mut side, mut c) = (side, 3u32);
    let mut layers = Vec::new();
    for ch in config {
        if ch == 0 {
            layers.push(Layer::max_pool2d(side, side, c));
            side /= 2;
        } else {
            layers.push(Layer::conv2d(side, side, c, 3, ch, Activation::Relu).with_padding(1).with_bias());
            c = ch;
        }
    }
    let (hidden, classes) = if imagenet { (4096, 1000) } else { (512, 10) };
    layers.extend([Layer::flat(side, side, c, hidden, Activation::Relu).with_bias(), Layer::new(hidden, hidden, Activation::Relu).with_bias(), Layer::new(hidden, classes, Activation::None).with_bias()]);
    let weights = layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            if l.weights() == 0 {
                return Vec::new();
            }
            let scale = (6.0 / l.in_features as f32).sqrt();
            lcg(77 + i as u64, l.weights(), -scale, scale)
        })
        .collect();
    // (BIAS_SCALE: for experiments, the biases times a factor)
    let scale: f32 = std::env::var("BIAS_SCALE").ok().map_or(1.0, |v| v.parse().expect("BIAS_SCALE"));
    let biases = layers.iter().enumerate().map(|(i, l)| if l.bias { lcg(577 + i as u64, l.out_features as usize, -0.1 * scale, 0.1 * scale) } else { Vec::new() }).collect();
    ModelFile { dtype: Dtype::F32, layers, weights, activation_bits: 7, biases }
}

/// ResNet-50 (the bottleneck blocks 3 - 4 - 6 - 3, the stride of a group on its 3 x 3 convolution) with random weights and a
/// bias in every convolution (a folded batch normalization). A block is `relu(c(b(a(x))) + x)`, the first one of a group
/// `relu(c(b(a(x))) + p(x))` with the projection `p`, a 1 x 1 convolution that reads what `a` reads (a branch). Two things are
/// not the original: the pooling behind the first convolution is the 2 x 2 max pooling of the library (not 3 x 3 with the stride
/// 2 and a padding; the map behind it has the same size), and the global average pooling is a depthwise convolution over the
/// whole map with the weights 1 / positions. `side`: a multiple of 32 (224: ImageNet).
pub fn resnet50(side: u32) -> ModelFile {
    use Activation::{None, Relu};
    let conv = |h: u32, c: u32, k: u32, stride: u32, pad: u32, n: u32, act| Layer { geo: Geo::Conv { h, w: h, c, kh: k, kw: k, stride, depthwise: false, pad }, ..Layer::new(c * k * k, n, act) }.with_bias();
    let mut layers = vec![conv(side, 3, 7, 2, 3, 64, Relu), Layer::max_pool2d(side / 2, side / 2, 64)];
    let (mut s, mut c) = (side / 4, 64u32);
    for (group, (blocks, w)) in [(3u32, 64u32), (4, 128), (6, 256), (3, 512)].into_iter().enumerate() {
        for b in 0..blocks {
            let stride = if b == 0 && group > 0 { 2 } else { 1 };
            let x = layers.len() as i32 - 1;
            let skip = if b == 0 {
                layers.push(conv(s, c, 1, stride, 0, 4 * w, None)); // the projection
                layers.push(conv(s, c, 1, 1, 0, w, Relu).with_input(x));
                x + 1
            } else {
                layers.push(conv(s, c, 1, 1, 0, w, Relu));
                x
            };
            layers.push(conv(s, w, 3, stride, 1, w, Relu));
            s /= stride;
            layers.push(conv(s, w, 1, 1, 0, 4 * w, Relu).with_skip(skip));
            c = 4 * w;
        }
    }
    let pool = layers.len();
    layers.push(Layer { geo: Geo::Conv { h: s, w: s, c, kh: s, kw: s, stride: 1, depthwise: true, pad: 0 }, ..Layer::new(s * s, c, None) });
    layers.push(Layer::flat(1, 1, c, 1000, None).with_bias());
    let weights = layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            if l.weights() == 0 {
                return Vec::new();
            }
            if i == pool {
                return vec![1.0 / (s * s) as f32; l.weights()];
            }
            let scale = (6.0 / l.in_features as f32).sqrt();
            lcg(177 + i as u64, l.weights(), -scale, scale)
        })
        .collect();
    let biases = layers.iter().enumerate().map(|(i, l)| if l.bias { lcg(677 + i as u64, l.out_features as usize, -0.1, 0.1) } else { Vec::new() }).collect();
    ModelFile { dtype: Dtype::F32, layers, weights, activation_bits: 7, biases }
}

/// `acc[j] = sum_c x[c] * w[j][c] - offset[j]` for the outputs of one position: four outputs at a time.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dots(x: &[u8], w: &[i8], kp: usize, offset: &[i32], acc: &mut [i32]) {
    let n = acc.len();
    let mut j = 0;
    while j + 4 <= n {
        let (mut s0, mut s1, mut s2, mut s3) = (_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512());
        let p = w.as_ptr().add(j * kp);
        let mut c = 0;
        while c < kp {
            let xv = _mm512_loadu_si512(x.as_ptr().add(c) as *const _);
            s0 = _mm512_dpbusd_epi32(s0, xv, _mm512_loadu_si512(p.add(c) as *const _));
            s1 = _mm512_dpbusd_epi32(s1, xv, _mm512_loadu_si512(p.add(kp + c) as *const _));
            s2 = _mm512_dpbusd_epi32(s2, xv, _mm512_loadu_si512(p.add(2 * kp + c) as *const _));
            s3 = _mm512_dpbusd_epi32(s3, xv, _mm512_loadu_si512(p.add(3 * kp + c) as *const _));
            c += 64;
        }
        acc[j] = _mm512_reduce_add_epi32(s0) - offset[j];
        acc[j + 1] = _mm512_reduce_add_epi32(s1) - offset[j + 1];
        acc[j + 2] = _mm512_reduce_add_epi32(s2) - offset[j + 2];
        acc[j + 3] = _mm512_reduce_add_epi32(s3) - offset[j + 3];
        j += 4;
    }
    while j < n {
        let mut s = _mm512_setzero_si512();
        let p = w.as_ptr().add(j * kp);
        let mut c = 0;
        while c < kp {
            s = _mm512_dpbusd_epi32(s, _mm512_loadu_si512(x.as_ptr().add(c) as *const _), _mm512_loadu_si512(p.add(c) as *const _));
            c += 64;
        }
        acc[j] = _mm512_reduce_add_epi32(s) - offset[j];
        j += 1;
    }
}

struct CpuLayer {
    layer: Layer,
    kw: i32,
    zin: i32,
    bias: Vec<f32>,
    /// the features of a position, padded to whole vectors
    kp: usize,
    /// `[n][kp]`: the weights of every output, in the order the CPU reads the activations (see `load`)
    w: Vec<i8>,
    /// 128 times the sum of the weights of every output
    offset: Vec<i32>,
}

pub struct CpuVgg {
    layers: Vec<CpuLayer>,
}

pub struct Run {
    pub specs: Vec<LayerSpec>,
    pub acc: Vec<Vec<i32>>,
    pub out: Vec<i32>,
}

impl CpuVgg {
    /// Quantizes the weights once (as the device's host does) and lays them out for the dot products: for a convolution
    /// window position first and channel last (the order of the feature map), for the layer behind the convolutions
    /// position first as well.
    pub fn load(model: &ModelFile) -> CpuVgg {
        assert!(crate::cpu::supported(), "this CPU has no AVX-512 VNNI");
        let layers = model
            .layers
            .iter()
            .enumerate()
            .map(|(l, layer)| {
                let (k, n) = (layer.in_features as usize, layer.out_features as usize);
                if layer.weights() == 0 {
                    return CpuLayer { layer: layer.clone(), kw: 0, zin: 7, bias: Vec::new(), kp: 0, w: Vec::new(), offset: Vec::new() };
                }
                let wf = effective(&model.weights[l], model.dtype);
                let kw = pot_exponent_for(wf.iter().fold(0f32, |a, v| a.max(v.abs())), QMAX);
                let scaler = 2f32.powi(kw);
                // the place of input feature `kk` of the library in the vector the CPU reads
                let place: Box<dyn Fn(usize) -> usize> = match layer.geo {
                    // (a depthwise convolution: its weights as the library has them, `[position][channel]`)
                    Geo::Conv { depthwise: true, .. } => Box::new(|kk| kk),
                    Geo::Conv { c, kh, kw, .. } => {
                        let (c, taps) = (c as usize, (kh * kw) as usize);
                        Box::new(move |kk| (kk % taps) * c + kk / taps)
                    }
                    Geo::Flat { h, w, c } => {
                        let (hw, c) = ((h * w) as usize, c as usize);
                        Box::new(move |kk| (kk % hw) * c + kk / hw)
                    }
                    _ => Box::new(|kk| kk),
                };
                let depthwise = matches!(layer.geo, Geo::Conv { depthwise: true, .. });
                let kp = if depthwise { n } else { k.div_ceil(64) * 64 };
                let (mut w, mut offset) = (vec![0i8; if depthwise { k * n } else { n * kp }], vec![0i32; n]);
                for kk in 0..k {
                    let at = place(kk);
                    for j in 0..n {
                        let q = quantize(wf[kk * n + j], scaler, Dtype::F32);
                        if depthwise {
                            w[kk * n + j] = q as i8;
                            continue;
                        }
                        w[j * kp + at] = q as i8;
                        offset[j] += 128 * q;
                    }
                }
                let bias = effective(&model.biases[l], model.dtype);
                let zin = spec::zero_input_exponent(&bias, kw, 7);
                CpuLayer { layer: layer.clone(), kw, zin, bias, kp, w, offset }
            })
            .collect();
        CpuVgg { layers }
    }

    /// One forward pass of `images` images on the threads of `pool`: the chain of `NetworkWitness::simulate_model`.
    pub fn forward(&self, images: usize, x: &[f32], pool: &rayon::ThreadPool) -> Run {
        let bits = 7u32;
        let kx = pot_exponent_for(x.iter().fold(0f32, |a, v| a.max(v.abs())), (1 << bits) - 1);
        let sx = 2f32.powi(kx);
        let q0: Vec<i32> = pool.install(|| x.par_iter().map(|&v| quantize(v, sx, Dtype::F32)).collect());
        let (mut e_in, mut zero) = (kx as i64, kx >= 127);
        let (mut specs, mut accs): (Vec<LayerSpec>, Vec<Vec<i32>>) = (Vec::new(), Vec::new());
        // the output of every layer (a later layer may read or add it), with its exponent and whether it is all zero
        let mut outs: Vec<Vec<i32>> = Vec::new();
        let mut behind: Vec<(i64, bool)> = Vec::new();
        for (l, cl) in self.layers.iter().enumerate() {
            let layer = &cl.layer;
            let (k, n, kp) = (layer.in_features as usize, layer.out_features as usize, cl.kp);
            if l > 0 {
                behind.push((e_in, zero));
            }
            if let Some(from) = layer.input_from {
                (e_in, zero) = behind[from as usize];
                assert!(!zero, "layer {l} reads an earlier layer whose output is all zero");
            }
            let cur: &[i32] = match layer.input_from {
                Some(from) => &outs[from as usize],
                None if l == 0 => &q0,
                None => &outs[l - 1],
            };
            let shape = LayerSpec { m: images, k, n, act: layer.activation, ko: 0, kw: cl.kw, kx, bits, bias: !cl.bias.is_empty(), skip_from: layer.skip_from, input_from: layer.input_from, zin: cl.zin, geo: layer.geo, wq: false };
            let (oh, ow) = shape.out_positions();
            let mut spec = LayerSpec { m: images * oh * ow, ..shape };
            if let Geo::MaxPool { h, w, c } = layer.geo {
                let (h, w, c) = (h as usize, w as usize, c as usize);
                if zero {
                    e_in = bits as i64;
                    zero = false;
                }
                let mut out = vec![0i32; images * oh * ow * c];
                pool.install(|| {
                    out.par_chunks_mut(ow * c).enumerate().for_each(|(row, o)| {
                        let (img, y) = (row / oh, row % oh);
                        let at = |yy: usize, xx: usize| (img * h * w + yy * w + xx) * c;
                        for xo in 0..ow {
                            let (a, b, d, e) = (at(2 * y, 2 * xo), at(2 * y, 2 * xo + 1), at(2 * y + 1, 2 * xo), at(2 * y + 1, 2 * xo + 1));
                            for ch in 0..c {
                                o[xo * c + ch] = cur[a + ch].max(cur[b + ch]).max(cur[d + ch]).max(cur[e + ch]);
                            }
                        }
                    })
                });
                spec.zin = bits as i32;
                specs.push(spec);
                accs.push(out.clone());
                outs.push(out);
                continue;
            }
            if zero {
                e_in = cl.zin as i64;
            }
            let mut acc = vec![0i32; spec.m * n];
            pool.install(|| match layer.geo {
                Geo::Conv { h, w, c, kh, kw, pad, stride, depthwise: true } => {
                    // a depthwise convolution: an output channel reads its own channel (plain integer code)
                    let (h, w, c, kh, kw, pad, stride) = (h as usize, w as usize, c as usize, kh as usize, kw as usize, pad as usize, stride as usize);
                    acc.par_chunks_mut(ow * n).enumerate().for_each(|(row, a)| {
                        let (img, y) = (row / oh, row % oh);
                        for xo in 0..ow {
                            for ky in 0..kh {
                                for kx in 0..kw {
                                    let (yy, xx) = (y * stride + ky, xo * stride + kx);
                                    if yy < pad || yy >= pad + h || xx < pad || xx >= pad + w {
                                        continue;
                                    }
                                    let src = &cur[(img * h * w + (yy - pad) * w + xx - pad) * c..][..c];
                                    let wt = &cl.w[(ky * kw + kx) * n..][..n];
                                    a[xo * n..][..n].iter_mut().zip(src.iter().zip(wt)).for_each(|(a, (&v, &q))| *a += v * q as i32);
                                }
                            }
                        }
                    });
                }
                Geo::Conv { h, w, c, kh, kw, pad, stride, .. } => {
                    let (h, w, c, kh, kw, pad, stride) = (h as usize, w as usize, c as usize, kh as usize, kw as usize, pad as usize, stride as usize);
                    // the feature map as unsigned bytes with its padding (128 is the value 0)
                    let (ph, pw) = (h + 2 * pad, w + 2 * pad);
                    let mut xs = vec![128u8; images * ph * pw * c];
                    xs.par_chunks_mut(pw * c).enumerate().for_each(|(row, d)| {
                        let (img, y) = (row / ph, row % ph);
                        if y >= pad && y < pad + h {
                            let src = &cur[(img * h * w + (y - pad) * w) * c..][..w * c];
                            d[pad * c..][..w * c].iter_mut().zip(src).for_each(|(d, &v)| *d = (v + 128) as u8);
                        }
                    });
                    acc.par_chunks_mut(ow * n).enumerate().for_each(|(row, a)| {
                        let (img, y) = (row / oh, row % oh);
                        let mut patch = vec![128u8; kp];
                        for xo in 0..ow {
                            for ky in 0..kh {
                                let src = (img * ph * pw + (y * stride + ky) * pw + xo * stride) * c;
                                patch[ky * kw * c..][..kw * c].copy_from_slice(&xs[src..][..kw * c]);
                            }
                            // SAFETY: the CPU's features are checked in `load`; `patch` and every row of the weights are `kp` long.
                            unsafe { dots(&patch, &cl.w, kp, &cl.offset, &mut a[xo * n..][..n]) };
                        }
                    });
                }
                _ => {
                    // a fully connected layer (behind the convolutions: its input is the feature map as it is)
                    let per = cur.len() / images;
                    let mut xs = vec![128u8; images * kp];
                    xs.par_chunks_mut(kp).zip(cur.par_chunks(per)).for_each(|(d, s)| d.iter_mut().zip(s).for_each(|(d, &v)| *d = (v + 128) as u8));
                    if images == 1 {
                        // (one image: the outputs on the threads)
                        let chunk = n.div_ceil(rayon::current_num_threads()).next_multiple_of(4);
                        acc.par_chunks_mut(chunk).enumerate().for_each(|(i, a)| {
                            let j = i * chunk;
                            // SAFETY: as above.
                            unsafe { dots(&xs, &cl.w[j * kp..], kp, &cl.offset[j..], a) }
                        });
                    } else {
                        // SAFETY: as above.
                        acc.par_chunks_mut(n).zip(xs.par_chunks(kp)).for_each(|(a, x)| unsafe { dots(x, &cl.w, kp, &cl.offset, a) });
                    }
                }
            });
            if !cl.bias.is_empty() {
                let ke = e_in + spec::chain_exponent(cl.kw);
                let bq: Vec<i32> = cl.bias.iter().map(|b| spec::quantize_float_bits(b.to_bits(), ke).expect("a bias in range")).collect();
                pool.install(|| acc.par_chunks_mut(n).for_each(|row| row.iter_mut().zip(&bq).for_each(|(a, b)| *a += b)));
            }
            // a skip connection: the output of an earlier layer at the exponent of the accumulator (the library's rule)
            specs.push(spec);
            if let (Some(from), Some(d)) = (layer.skip_from, spec::skip_shift(&specs, l)) {
                let src = &outs[from as usize];
                assert!(src.len() == acc.len() && d <= spec::max_skip_shift(bits), "the skip connection of layer {l}: a shift of {d} bits");
                let d = d.clamp(-spec::MAX_SKIP_ROUND, spec::MAX_SKIP_SHIFT);
                pool.install(|| acc.par_iter_mut().zip(src.par_iter()).for_each(|(a, &v)| *a = a.wrapping_add(if d < 0 { spec::skip_round(v, (-d) as u32) } else { v.wrapping_shl(d as u32) })));
            }
            let mut spec = specs.pop().expect("pushed above");
            spec.ko = choose_ko_for(&acc, bits);
            let e = spec::layer_exponent(e_in, spec.kw, spec.ko, bits);
            let mut out = vec![0i32; spec.m * n];
            pool.install(|| {
                out.par_chunks_mut(n).zip(acc.par_chunks(n)).for_each(|(o, a)| {
                    let r: Vec<i32> = a.iter().map(|&v| activate(v, &spec)).collect();
                    o.copy_from_slice(&spec.act.apply_layer_bits(e, n, &r, bits));
                })
            });
            zero = spec.ko >= 127 && spec.act.keeps_zero();
            e_in = spec.act.output_exponent_bits(e, bits);
            outs.push(out);
            specs.push(spec);
            accs.push(acc);
        }
        Run { specs, acc: accs, out: outs.pop().expect("a layer") }
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// `tt-zkml-bench resnet50 [side] [images]`
pub fn main_resnet(args: &[String]) {
    let side: u32 = args.first().map_or(224, |a| a.parse().expect("side"));
    assert!(side >= 32 && side % 32 == 0, "a side that is a multiple of 32");
    let images: usize = args.get(1).map_or(1, |a| a.parse().expect("images"));
    run(resnet50(side), format!("ResNet-50 ({side} x {side})"), images);
}

pub fn main(args: &[String]) {
    let side: u32 = match args.first().map(String::as_str) {
        Some("imagenet") => 224,
        Some("cifar") => 32,
        Some(s) if s.parse::<u32>().is_ok_and(|v| v >= 32 && v % 32 == 0) => s.parse().unwrap(),
        _ => {
            eprintln!("usage: tt-zkml-bench vgg <cifar|imagenet|side, a multiple of 32> [images]");
            std::process::exit(2);
        }
    };
    let images: usize = args.get(1).map_or(1, |a| a.parse().expect("images"));
    let model = vgg16(side);
    let name = match side {
        224 => "VGG16 ImageNet (224 x 224)".to_string(),
        32 => "VGG16 CIFAR-10 (32 x 32)".to_string(),
        s => format!("VGG16 with the layers of ImageNet behind the convolutions ({s} x {s})"),
    };
    run(model, name, images);
}

fn run(model: ModelFile, name: String, images: usize) {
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
    println!("{name}: {} layers, {params} parameters, {:.0} M multiply-adds per image, {images} image(s)", model.layers.len(), macs as f64 / 1e6);
    let x = lcg(5, images * model.layers[0].input_per_image(), 0.0, 1.0);

    // ---- the CPU ----
    let t = Instant::now();
    let cpu = CpuVgg::load(&model);
    println!("cpu_load_ms {:.1}", ms(t));
    let hardware = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads: Vec<usize> = match std::env::var("THREADS") {
        Ok(v) => v.split(',').map(|t| t.parse().expect("THREADS")).collect(),
        Err(_) => {
            let mut v = vec![1, hardware / 2, hardware];
            v.dedup();
            v.retain(|&t| t > 0);
            v
        }
    };
    let secs: f64 = std::env::var("SECS").ok().map_or(3.0, |s| s.parse().expect("SECS"));
    let mut reference: Option<Run> = None;
    for &th in &threads {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(th).build().unwrap();
        let mut run = cpu.forward(images, &x, &pool); // (a first pass: the pages of the buffers, the threads)
        let (t, mut count, mut best) = (Instant::now(), 0u32, f64::MAX);
        while count < 3 || t.elapsed().as_secs_f64() < secs {
            let one = Instant::now();
            run = cpu.forward(images, &x, &pool);
            best = best.min(ms(one));
            count += 1;
        }
        println!("cpu threads {th} mean_ms {:.2} best_ms {:.2} passes {count}", ms(t) / count as f64, best);
        if let Some(r) = &reference {
            assert!(r.acc == run.acc && r.out == run.out, "the CPU's result depends on the threads");
        }
        reference = Some(run);
    }
    let run = reference.expect("at least one thread count");
    if std::env::var("CHECK").is_ok() {
        let t = Instant::now();
        let wit = NetworkWitness::simulate_model(&model, images, &x).unwrap();
        assert!(wit.acc == run.acc && wit.output() == run.out.as_slice(), "the CPU's integers are not the library's");
        assert!(wit.specs.iter().zip(&run.specs).all(|(a, b)| (a.kw, a.ko, a.kx) == (b.kw, b.ko, b.kx)), "the CPU's exponents are not the library's");
        println!("check: the VNNI integers are the library's reference execution ({:.1} s, one thread, no vector code)", t.elapsed().as_secs_f64());
    }

    // ---- the device ----
    if std::env::var("NO_DEVICE").is_ok() {
        return;
    }
    tt_zkml::device::check_abi().unwrap();
    let dev = Device::open(0).unwrap();
    let t = Instant::now();
    let on_device = match Model::new(&dev, &model.layers, model.dtype).and_then(|mut m| m.load_parameters_with(&model.weights, &model.biases).map(|_| m)) {
        Ok(m) => m,
        Err(e) => {
            println!("device_failed (the model) {}", e.message.lines().next().unwrap_or(""));
            return;
        }
    };
    println!("device_load_ms {:.1}", ms(t));
    let t = Instant::now();
    let trace = match on_device.forward(&x, images as u32) {
        Ok(t) => t,
        Err(e) => {
            println!("device_failed (the forward pass) {}", e.message.lines().take(3).collect::<Vec<_>>().join(" | "));
            return;
        }
    };
    println!("device first_run_ms {:.1}", ms(t));
    // the same integers as the CPU's (said layer by layer where they are not)
    if trace.scaler_x != 2f32.powi(run.specs[0].kx) {
        println!("differs: the scaler of the input, {} against {}", trace.scaler_x, 2f32.powi(run.specs[0].kx));
    }
    for (l, (lt, spec)) in trace.layers.iter().zip(&run.specs).enumerate() {
        let (got, want) = (lt.acc_values(), &run.acc[l]);
        let wrong: Vec<usize> = (0..want.len().min(got.len())).filter(|&i| got[i] != want[i]).collect();
        if (lt.scaler_w, lt.scaler_out) != (2f32.powi(spec.kw), 2f32.powi(spec.ko)) || !wrong.is_empty() || got.len() != want.len() {
            println!(
                "differs: layer {l} ({} x {} -> {}): scalers {:?} against {:?}; {} of {} accumulators ({} given), first {:?}",
                spec.m, spec.k, spec.n, (lt.scaler_w.log2(), lt.scaler_out.log2()), (spec.kw, spec.ko), wrong.len(), want.len(), got.len(),
                wrong.iter().take(6).map(|&i| (i / spec.n, i % spec.n, got[i], want[i])).collect::<Vec<_>>()
            );
            if std::env::var("WHERE").is_ok() {
                for c in [0usize, 1, 33, 60] {
                    if c < spec.n {
                        println!("  column {c}, got - want of the rows 0..40: {:?}", (0..40.min(spec.m)).map(|r| got[r * spec.n + c] - want[r * spec.n + c]).collect::<Vec<_>>());
                    }
                }
                let rows: std::collections::BTreeSet<usize> = wrong.iter().map(|&i| i / spec.n).collect();
                let cols: std::collections::BTreeSet<usize> = wrong.iter().map(|&i| i % spec.n).collect();
                println!("  wrong rows ({}): {:?}", rows.len(), rows.iter().take(80).collect::<Vec<_>>());
                println!("  wrong columns ({}): {:?}", cols.len(), cols.iter().take(70).collect::<Vec<_>>());
            }
            if std::env::var("ALL_LAYERS").is_err() {
                break;
            }
        }
    }
    // (the timed runs alternate between two inputs: no run can be the answer of the one before it)
    let x2 = lcg(6, x.len(), 0.0, 1.0);
    let run2 = cpu.forward(images, &x2, &rayon::ThreadPoolBuilder::new().num_threads(hardware / 2).build().unwrap());
    let mut runs = Vec::new();
    let t = Instant::now();
    while runs.len() < 4 || (runs.len() < 10 && t.elapsed().as_secs_f64() < 120.0) {
        let other = runs.len() % 2 == 0;
        let one = Instant::now();
        let again = on_device.forward(if other { &x2 } else { &x }, images as u32).unwrap();
        runs.push(ms(one));
        if other {
            assert!(again != trace && again.output_values() == run2.out && again.layers.iter().zip(&run2.acc).all(|(lt, a)| lt.acc_values() == *a), "the device's trace of the second input is not the CPU's");
        } else {
            assert!(again == trace, "a second run of the device gives another trace");
        }
    }
    runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("device median_ms {:.2} best_ms {:.2} passes {}", runs[runs.len() / 2], runs[0], runs.len());
    // the same integers
    assert_eq!(trace.scaler_x, 2f32.powi(run.specs[0].kx), "the scaler of the input");
    for (l, (lt, spec)) in trace.layers.iter().zip(&run.specs).enumerate() {
        assert_eq!((lt.scaler_w, lt.scaler_out), (2f32.powi(spec.kw), 2f32.powi(spec.ko)), "the scalers of layer {l}");
        assert!(lt.acc_values() == run.acc[l], "the accumulators of layer {l}");
    }
    assert!(trace.output_values() == run.out, "the output");
    println!("same: the device's trace (the scalers, the accumulators of every layer, the output) is the CPU's");
    drop(on_device);
    drop(dev);
}
