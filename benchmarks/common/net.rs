// The networks of the comparison, the same for both programs (included by path from each crate): fully connected layers without bias, ReLU on
// every layer but the last, which has no activation or a softmax over its outputs; pseudo-random float weights and input from a fixed
// generator, the float reference, and the measures of precision.

use std::time::Instant;

/// Uniform in [-1, 1) times `scale`, from a 64-bit LCG (no dependency, the same numbers in both programs).
pub fn pseudo(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

pub struct Net {
    pub batch: usize,
    pub dims: Vec<usize>,
    /// The last layer is followed by a softmax over its outputs (per row of the batch).
    pub softmax: bool,
    /// `weights[l]` is `[dims[l], dims[l + 1]]` row-major.
    pub weights: Vec<Vec<f32>>,
    /// `[batch, dims[0]]` row-major.
    pub input: Vec<f32>,
}

impl Net {
    /// The input is uniform in [-1, 1). The weights of a layer with K inputs are uniform in +-sqrt(6 / K) (the usual initialization for ReLU
    /// layers), so the values keep their order of magnitude from layer to layer, as in a trained network.
    pub fn new(batch: usize, dims: &[usize], softmax: bool, seed: u64) -> Net {
        let weights = (0..dims.len() - 1)
            .map(|l| pseudo(seed + 1 + l as u64, dims[l] * dims[l + 1], (6.0 / dims[l] as f32).sqrt()))
            .collect();
        Net { batch, dims: dims.to_vec(), softmax, weights, input: pseudo(seed, batch * dims[0], 1.0) }
    }
    pub fn layers(&self) -> usize {
        self.dims.len() - 1
    }
    /// Multiply-accumulate operations of one forward pass.
    pub fn macs(&self) -> u64 {
        (0..self.layers()).map(|l| (self.batch * self.dims[l] * self.dims[l + 1]) as u64).sum()
    }
    /// The network in 64-bit floats: what both systems approximate.
    pub fn reference(&self) -> Vec<f64> {
        let mut x: Vec<f64> = self.input.iter().map(|&v| v as f64).collect();
        for l in 0..self.layers() {
            let (k, n) = (self.dims[l], self.dims[l + 1]);
            let w = &self.weights[l];
            let mut y = vec![0f64; self.batch * n];
            for i in 0..self.batch {
                for a in 0..k {
                    let xv = x[i * k + a];
                    if xv != 0.0 {
                        for j in 0..n {
                            y[i * n + j] += xv * w[a * n + j] as f64;
                        }
                    }
                }
            }
            if l + 1 < self.layers() {
                y.iter_mut().for_each(|v| *v = v.max(0.0));
            } else if self.softmax {
                for row in y.chunks_mut(n) {
                    let m = row.iter().cloned().fold(f64::MIN, f64::max);
                    let s: f64 = row.iter().map(|v| (v - m).exp()).sum();
                    row.iter_mut().for_each(|v| *v = (*v - m).exp() / s);
                }
            }
            x = y;
        }
        x
    }
}

/// How far an output is from the float reference.
pub struct Precision {
    pub ref_rms: f64,
    pub max_abs: f64,
    pub mean_abs: f64,
    /// sqrt(sum err^2 / sum ref^2)
    pub rel_rms: f64,
    /// The share of rows of the batch whose largest output is at the same position as in the reference.
    pub argmax: f64,
}

pub fn precision(reference: &[f64], got: &[f32], batch: usize) -> Precision {
    assert_eq!(reference.len(), got.len());
    let n = reference.len() / batch;
    let (mut se, mut sr, mut sa, mut max_abs) = (0f64, 0f64, 0f64, 0f64);
    for (r, g) in reference.iter().zip(got) {
        let e = (*g as f64 - r).abs();
        se += e * e;
        sr += r * r;
        sa += e;
        max_abs = max_abs.max(e);
    }
    let arg = |row: &[f64]| row.iter().enumerate().fold((0, f64::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0;
    let mut same = 0;
    for i in 0..batch {
        let g: Vec<f64> = got[i * n..(i + 1) * n].iter().map(|&v| v as f64).collect();
        same += (arg(&reference[i * n..(i + 1) * n]) == arg(&g)) as usize;
    }
    let len = reference.len() as f64;
    Precision { ref_rms: (sr / len).sqrt(), max_abs, mean_abs: sa / len, rel_rms: (se / sr.max(1e-300)).sqrt(), argmax: same as f64 / batch as f64 }
}

/// Peak resident memory of this process, in MiB.
pub fn peak_rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok())))
        .map(|kb| kb / 1024.0)
        .unwrap_or(0.0)
}

pub fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// `<batch> <dims, comma separated> [relu|softmax] [seed]`: `softmax` puts a softmax after the last layer.
pub fn net_from_args(args: &[String]) -> Net {
    let batch: usize = args[0].parse().expect("batch");
    let dims: Vec<usize> = args[1].split(',').map(|d| d.parse().expect("dims")).collect();
    let softmax = args.get(2).map(|s| s == "softmax").unwrap_or(false);
    let seed: u64 = args.get(3).map(|s| s.parse().expect("seed")).unwrap_or(7);
    assert!(dims.len() >= 2, "at least one layer");
    Net::new(batch, &dims, softmax, seed)
}

/// One result line: `bench {json}`.
pub fn report(system: &str, net: &Net, fields: &[(&str, f64)], p: &Precision) {
    let dims = net.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
    let last = if net.softmax { "softmax" } else { "none" };
    let mut s = format!(
        "bench {{\"system\":\"{system}\",\"batch\":{},\"dims\":\"{dims}\",\"last\":\"{last}\",\"layers\":{},\"macs\":{}",
        net.batch,
        net.layers(),
        net.macs()
    );
    for (k, v) in fields {
        s += &format!(",\"{k}\":{v:.3}");
    }
    s += &format!(
        ",\"ref_rms\":{:.6},\"max_abs_err\":{:.6},\"mean_abs_err\":{:.6},\"rel_rms_err\":{:.6},\"argmax_agree\":{:.4},\"peak_rss_mib\":{:.0}}}",
        p.ref_rms,
        p.max_abs,
        p.mean_abs,
        p.rel_rms,
        p.argmax,
        peak_rss_mib()
    );
    println!("{s}");
}
