// The quantized network of tt-zkml on the CPU, with AVX-512 VNNI: what the device computes (the same integers: the quantized input,
// the int32 accumulators of every layer, the requantized activations, the scalers), so that the two can be compared as executions of
// the same thing. The weights are quantized once, when the model is loaded, as the device's host does.
//
// The products: activations of 7 bits and a sign against weights of 7 bits and a sign, summed in int32.
//   7-bit activations   VPDPBUSD, unsigned bytes against signed bytes: the activations are offset by 128 (1 ..= 255) and
//                       128 * (the sum of the weights of the column) is taken off the result. Exact: VPDPBUSD does not saturate.
//   10-bit activations  VPDPWSSD, signed 16-bit against signed 16-bit.
// Everything else (the scalers, the rounding, ReLU, the softmax) is the library's own code, the one a proof is checked against.

use rayon::prelude::*;
use std::arch::x86_64::*;
use tt_zkml::air::spec::{self, activate, choose_ko_for, pot_exponent_for, Activation, LayerSpec, QMAX};
use tt_zkml::witness::{effective, quantize};
use tt_zkml::Dtype;

pub struct Layer {
    k: usize,
    n: usize,
    kp: usize,
    act: Activation,
    kw: i32,
    zin: i32,
    bias: Vec<f32>,
    /// `[n][kp]`: the weights of every output, padded with zeros to whole vectors. Bytes (7-bit activations) or 16-bit values.
    w8: Vec<i8>,
    w16: Vec<i16>,
    /// 128 times the sum of the weights of every output (the offset of the unsigned activations).
    offset: Vec<i32>,
}

pub struct CpuModel {
    pub bits: u32,
    dtype: Dtype,
    layers: Vec<Layer>,
}

pub struct Run {
    pub specs: Vec<LayerSpec>,
    pub acc: Vec<Vec<i32>>,
    pub out: Vec<i32>,
    /// An output `v` stands for `v * 2^-exponent`.
    pub exponent: i64,
}

impl Run {
    pub fn floats(&self) -> Vec<f32> {
        self.out.iter().map(|&v| (v as f64 * 2f64.powi(-(self.exponent.clamp(-2000, 2000) as i32))) as f32).collect()
    }
}

pub fn supported() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vnni")
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn row8(x: &[u8], w: &[i8], kp: usize, offset: &[i32], acc: &mut [i32]) {
    let n = acc.len();
    let mut j = 0;
    // four outputs at a time: four independent chains over the same activations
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

#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn row16(x: &[i16], w: &[i16], kp: usize, acc: &mut [i32]) {
    let n = acc.len();
    let mut j = 0;
    while j + 4 <= n {
        let (mut s0, mut s1, mut s2, mut s3) = (_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512());
        let p = w.as_ptr().add(j * kp);
        let mut c = 0;
        while c < kp {
            let xv = _mm512_loadu_si512(x.as_ptr().add(c) as *const _);
            s0 = _mm512_dpwssd_epi32(s0, xv, _mm512_loadu_si512(p.add(c) as *const _));
            s1 = _mm512_dpwssd_epi32(s1, xv, _mm512_loadu_si512(p.add(kp + c) as *const _));
            s2 = _mm512_dpwssd_epi32(s2, xv, _mm512_loadu_si512(p.add(2 * kp + c) as *const _));
            s3 = _mm512_dpwssd_epi32(s3, xv, _mm512_loadu_si512(p.add(3 * kp + c) as *const _));
            c += 32;
        }
        acc[j] = _mm512_reduce_add_epi32(s0);
        acc[j + 1] = _mm512_reduce_add_epi32(s1);
        acc[j + 2] = _mm512_reduce_add_epi32(s2);
        acc[j + 3] = _mm512_reduce_add_epi32(s3);
        j += 4;
    }
    while j < n {
        let mut s = _mm512_setzero_si512();
        let p = w.as_ptr().add(j * kp);
        let mut c = 0;
        while c < kp {
            s = _mm512_dpwssd_epi32(s, _mm512_loadu_si512(x.as_ptr().add(c) as *const _), _mm512_loadu_si512(p.add(c) as *const _));
            c += 32;
        }
        acc[j] = _mm512_reduce_add_epi32(s);
        j += 1;
    }
}

impl CpuModel {
    /// Quantizes the weights (the largest power-of-two scaler with which they fit 7 bits, round half to even) and lays them out for
    /// the dot products.
    pub fn load(dims: &[usize], acts: &[Activation], weights: &[Vec<f32>], biases: &[Vec<f32>], dtype: Dtype, bits: u32) -> CpuModel {
        assert!(supported(), "this CPU has no AVX-512 VNNI");
        let wide = bits > 7;
        let layers = (0..dims.len() - 1)
            .map(|l| {
                let (k, n) = (dims[l], dims[l + 1]);
                let wf = effective(&weights[l], dtype);
                let kw = pot_exponent_for(wf.iter().fold(0f32, |a, v| a.max(v.abs())), QMAX);
                let scaler = 2f32.powi(kw);
                let lanes = if wide { 32 } else { 64 };
                let kp = k.div_ceil(lanes) * lanes;
                let (mut w8, mut w16, mut offset) = (Vec::new(), Vec::new(), vec![0i32; n]);
                if wide {
                    w16 = vec![0i16; n * kp];
                } else {
                    w8 = vec![0i8; n * kp];
                }
                for a in 0..k {
                    for j in 0..n {
                        let q = quantize(wf[a * n + j], scaler, Dtype::F32);
                        if wide {
                            w16[j * kp + a] = q as i16;
                        } else {
                            w8[j * kp + a] = q as i8;
                            offset[j] += 128 * q;
                        }
                    }
                }
                let bias = effective(biases.get(l).map_or(&[][..], |b| b.as_slice()), dtype);
                let zin = spec::zero_input_exponent(&bias, kw, bits);
                Layer { k, n, kp, act: acts[l], kw, zin, bias, w8, w16, offset }
            })
            .collect();
        CpuModel { bits, dtype, layers }
    }

    /// One forward pass of a batch of `m` inputs, on the threads of `pool`: the chain of `NetworkWitness::simulate_full` of the
    /// library, with the matrix products above.
    pub fn forward(&self, m: usize, x: &[f32], pool: &rayon::ThreadPool) -> Run {
        let bits = self.bits;
        let wide = bits > 7;
        let xf = effective(x, self.dtype);
        let kx = pot_exponent_for(xf.iter().fold(0f32, |a, v| a.max(v.abs())), (1 << bits) - 1);
        let sx = 2f32.powi(kx);
        let mut cur: Vec<i32> = pool.install(|| xf.par_iter().map(|&v| quantize(v, sx, Dtype::F32)).collect());
        let (mut e_in, mut zero) = (kx as i64, kx >= 127);
        let (mut specs, mut accs) = (Vec::new(), Vec::new());
        for layer in &self.layers {
            let (k, n, kp) = (layer.k, layer.n, layer.kp);
            if zero {
                e_in = layer.zin as i64;
            }
            let mut acc = vec![0i32; m * n];
            pool.install(|| {
                if wide {
                    let mut xs = vec![0i16; m * kp];
                    xs.par_chunks_mut(kp).zip(cur.par_chunks(k)).for_each(|(d, s)| d.iter_mut().zip(s).for_each(|(d, &v)| *d = v as i16));
                    // SAFETY: the features are checked in `load`; every row is `kp` long, a multiple of the vector.
                    acc.par_chunks_mut(n).zip(xs.par_chunks(kp)).for_each(|(a, x)| unsafe { row16(x, &layer.w16, kp, a) });
                } else {
                    let mut xs = vec![128u8; m * kp];
                    xs.par_chunks_mut(kp).zip(cur.par_chunks(k)).for_each(|(d, s)| d.iter_mut().zip(s).for_each(|(d, &v)| *d = (v + 128) as u8));
                    // SAFETY: as above.
                    acc.par_chunks_mut(n).zip(xs.par_chunks(kp)).for_each(|(a, x)| unsafe { row8(x, &layer.w8, kp, &layer.offset, a) });
                }
            });
            if !layer.bias.is_empty() {
                let ke = e_in + spec::chain_exponent(layer.kw);
                let bq: Vec<i32> = layer.bias.iter().map(|b| spec::quantize_float_bits(b.to_bits(), ke).expect("a bias in range")).collect();
                acc.chunks_mut(n).for_each(|row| row.iter_mut().zip(&bq).for_each(|(a, b)| *a += b));
            }
            let mut spec = LayerSpec { m, k, n, act: layer.act, ko: 0, kw: layer.kw, kx, bits, bias: !layer.bias.is_empty(), skip_from: None, input_from: Option::None, zin: layer.zin, geo: Default::default(), wq: false };
            spec.ko = choose_ko_for(&acc, bits);
            let e = spec::layer_exponent(e_in, spec.kw, spec.ko, bits);
            // the requantization (with ReLU) of every accumulator, and the softmax of every row where the layer has one: row by row
            // on the threads (the rows are independent)
            cur = vec![0i32; m * n];
            pool.install(|| {
                cur.par_chunks_mut(n).zip(acc.par_chunks(n)).for_each(|(o, a)| {
                    let r: Vec<i32> = a.iter().map(|&v| activate(v, &spec)).collect();
                    o.copy_from_slice(&spec.act.apply_layer_bits(e, n, &r, bits));
                })
            });
            zero = spec.ko >= 127 && !matches!(spec.act, Activation::Sigmoid | Activation::Softmax);
            e_in = spec.act.output_exponent_bits(e, bits);
            specs.push(spec);
            accs.push(acc);
        }
        Run { specs, acc: accs, out: cur, exponent: e_in }
    }
}
