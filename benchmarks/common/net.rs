// The networks of the comparison, the same for both programs (included by path from each crate): fully connected layers, with a bias if the
// network has them (the generated ones have none), ReLU on every layer but the last, which has no activation or a softmax over its outputs;
// pseudo-random float weights and input from a fixed generator, or a trained network from files; the float reference, and the measures of
// precision.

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
    /// `biases[l]` is the bias of layer `l`, `dims[l + 1]` values; empty: the network has no bias.
    pub biases: Vec<Vec<f32>>,
    /// The outputs that count, the first of every row: fewer than `dims.last()` for a network whose outputs were padded with zeros.
    pub outputs: usize,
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
        Net { batch, dims: dims.to_vec(), softmax, weights, biases: Vec::new(), outputs: dims[dims.len() - 1], input: pseudo(seed, batch * dims[0], 1.0) }
    }
    /// `new` with a bias on every layer (uniform in +-1 / sqrt(K), as PyTorch starts it), if `bias`; and, if `pad` is not 0, with every
    /// width padded with zeros to a multiple of `pad`: zero weights, zero bias and zero input, so the first `dims.last()` outputs are
    /// those of the network of the widths `dims` (same seed), and only they count. That is how tt-zkml runs a network of any widths:
    /// multiples of 32 for one core, of 32 C for a grid of C columns of cores (every width has to divide over the columns).
    pub fn with(batch: usize, dims: &[usize], softmax: bool, seed: u64, bias: bool, pad: usize) -> Net {
        let mut net = Net::new(batch, dims, softmax, seed);
        if bias {
            net.biases = (0..dims.len() - 1).map(|l| pseudo(seed + 1_000_003 + l as u64, dims[l + 1], 1.0 / (dims[l] as f32).sqrt())).collect();
        }
        if pad == 0 {
            return net;
        }
        let wide: Vec<usize> = dims.iter().map(|d| d.div_ceil(pad) * pad).collect();
        for l in 0..dims.len() - 1 {
            let mut w = vec![0f32; wide[l] * wide[l + 1]];
            for a in 0..dims[l] {
                w[a * wide[l + 1]..a * wide[l + 1] + dims[l + 1]].copy_from_slice(&net.weights[l][a * dims[l + 1]..(a + 1) * dims[l + 1]]);
            }
            net.weights[l] = w;
            if bias {
                net.biases[l].resize(wide[l + 1], 0.0);
            }
        }
        let mut x = vec![0f32; batch * wide[0]];
        for i in 0..batch {
            x[i * wide[0]..i * wide[0] + dims[0]].copy_from_slice(&net.input[i * dims[0]..(i + 1) * dims[0]]);
        }
        net.input = x;
        net.dims = wide;
        net
    }
    pub fn layers(&self) -> usize {
        self.dims.len() - 1
    }
    pub fn has_bias(&self) -> bool {
        !self.biases.is_empty()
    }
    /// The outputs that count of `v`, `[batch, dims.last()]` row-major: the first `outputs` of every row.
    pub fn used<T: Copy>(&self, v: &[T]) -> Vec<T> {
        let n = self.dims[self.dims.len() - 1];
        v.chunks(n).flat_map(|row| row[..self.outputs].iter().copied()).collect()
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
            if let Some(b) = self.biases.get(l) {
                y.chunks_mut(n).for_each(|row| row.iter_mut().zip(b).for_each(|(v, &b)| *v = b as f64));
            }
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

fn read_f32(path: &std::path::Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// A trained network (mnist/train.py, zkml_benchmark/convert.py): `<dir>/meta.txt` with a line `dims ...`, and `w<l>.f32`, the weights
/// `[in, out]` row-major; `b<l>.f32`, the biases, if `b0.f32` is there. Its last layer has a softmax unless the meta file has `last none`;
/// a line `outputs <n>` says that only the first n outputs count (the others are padding). The input is set by the caller
/// (`Dataset::batch`).
pub fn trained_net(dir: &str, batch: usize) -> Net {
    let dir = std::path::Path::new(dir);
    let meta = std::fs::read_to_string(dir.join("meta.txt")).unwrap_or_else(|e| panic!("{}/meta.txt: {e}", dir.display()));
    let dims: Vec<usize> =
        meta.lines().find_map(|l| l.strip_prefix("dims ")).expect("dims").split(',').map(|d| d.trim().parse().expect("dims")).collect();
    let weights: Vec<Vec<f32>> = (0..dims.len() - 1).map(|l| read_f32(&dir.join(format!("w{l}.f32")))).collect();
    for (l, w) in weights.iter().enumerate() {
        assert_eq!(w.len(), dims[l] * dims[l + 1], "the weights of layer {l}");
    }
    let biases: Vec<Vec<f32>> =
        if dir.join("b0.f32").exists() { (0..dims.len() - 1).map(|l| read_f32(&dir.join(format!("b{l}.f32")))).collect() } else { Vec::new() };
    for (l, b) in biases.iter().enumerate() {
        assert_eq!(b.len(), dims[l + 1], "the bias of layer {l}");
    }
    let softmax = meta.lines().find_map(|l| l.strip_prefix("last ")).map(|v| v.trim() != "none").unwrap_or(true);
    let outputs = meta.lines().find_map(|l| l.strip_prefix("outputs ")).map(|v| v.trim().parse().expect("outputs")).unwrap_or(dims[dims.len() - 1]);
    Net { batch, softmax, input: vec![0.0; batch * dims[0]], dims, weights, biases, outputs }
}

/// The test set (mnist/train.py): `test_x.f32`, the samples `[n, features]` row-major, and `test_y.u8`, their classes.
pub struct Dataset {
    pub features: usize,
    pub x: Vec<f32>,
    pub y: Vec<u8>,
}

impl Dataset {
    pub fn load(dir: &str, features: usize) -> Dataset {
        let dir = std::path::Path::new(dir);
        let x = read_f32(&dir.join("test_x.f32"));
        let y = std::fs::read(dir.join("test_y.u8")).expect("test_y.u8");
        assert_eq!(x.len(), y.len() * features, "the test set");
        Dataset { features, x, y }
    }
    pub fn batches(&self, batch: usize) -> usize {
        self.y.len() / batch
    }
    pub fn batch(&self, i: usize, batch: usize) -> (&[f32], &[u8]) {
        (&self.x[i * batch * self.features..(i + 1) * batch * self.features], &self.y[i * batch..(i + 1) * batch])
    }
}

/// What a classifier does on the test set, collected batch after batch.
#[derive(Default)]
pub struct Tally {
    pub samples: usize,
    pub right: usize,
    pub right_float: usize,
    pub agree: usize,
    se: f64,
    sr: f64,
    max_abs: f64,
}

impl Tally {
    /// `reference` and `got`: the outputs `[batch, n]` of the float network and of the system; `labels`: the classes.
    pub fn add(&mut self, reference: &[f64], got: &[f32], labels: &[u8]) {
        let n = reference.len() / labels.len();
        // the largest output; of equal ones the first (as numpy and torch do)
        let arg = |row: &mut dyn Iterator<Item = f64>| row.enumerate().fold((0, f64::MIN), |b, (i, v)| if v > b.1 { (i, v) } else { b }).0;
        for (i, &label) in labels.iter().enumerate() {
            let r = arg(&mut reference[i * n..(i + 1) * n].iter().cloned());
            let g = arg(&mut got[i * n..(i + 1) * n].iter().map(|&v| v as f64));
            self.samples += 1;
            self.right_float += (r == label as usize) as usize;
            self.right += (g == label as usize) as usize;
            self.agree += (r == g) as usize;
        }
        for (r, g) in reference.iter().zip(got) {
            let e = (*g as f64 - r).abs();
            self.se += e * e;
            self.sr += r * r;
            self.max_abs = self.max_abs.max(e);
        }
    }
    pub fn fields(&self) -> Vec<(&'static str, f64)> {
        let s = self.samples.max(1) as f64;
        vec![
            ("samples", self.samples as f64),
            ("accuracy_float", self.right_float as f64 / s),
            ("accuracy", self.right as f64 / s),
            ("same_class", self.agree as f64 / s),
            ("prob_rel_rms_err", (self.se / self.sr.max(1e-300)).sqrt()),
            ("prob_max_abs_err", self.max_abs),
        ]
    }
}

/// One line of an accuracy run: `eval {json}`.
pub fn report_eval(system: &str, model: &str, net: &Net, fields: &[(&str, f64)]) {
    let name = std::path::Path::new(model).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let mut s = format!("eval {{\"system\":\"{system}\",\"model\":\"{name}\",\"batch\":{},\"layers\":{},\"macs\":{}", net.batch, net.layers(), net.macs());
    for (k, v) in fields {
        s += &format!(",\"{k}\":{v:.6}");
    }
    println!("{s},\"peak_rss_mib\":{:.0}}}", peak_rss_mib());
}

/// `<batch> <dims, comma separated> [options] [seed]`: the options, joined by `+`, are `relu` (nothing), `softmax` (a softmax after the
/// last layer), `bias` (a bias on every layer) and `pad<n>` (the widths padded with zeros to multiples of n, see `Net::with`); or
/// `<batch> @<model directory> <data directory>`: a trained network with the first batch of the test set as its input.
pub fn net_from_args(args: &[String]) -> Net {
    let batch: usize = args[0].parse().expect("batch");
    if let Some(dir) = args[1].strip_prefix('@') {
        let mut net = trained_net(dir, batch);
        let data = Dataset::load(&args[2], net.dims[0]);
        net.input = data.batch(0, batch).0.to_vec();
        return net;
    }
    let dims: Vec<usize> = args[1].split(',').map(|d| d.parse().expect("dims")).collect();
    let has = |o: &str| args.get(2).map(|s| s.split('+').any(|p| p == o)).unwrap_or(false);
    let seed: u64 = args.get(3).map(|s| s.parse().expect("seed")).unwrap_or(7);
    assert!(dims.len() >= 2, "at least one layer");
    let pad = args.get(2).and_then(|s| s.split('+').find_map(|p| p.strip_prefix("pad"))).map(|n| n.parse().expect("pad")).unwrap_or(0);
    assert!(pad % 32 == 0, "pad<n>: a multiple of 32");
    Net::with(batch, &dims, has("softmax"), seed, has("bias"), pad)
}

/// One result line: `bench {json}`.
pub fn report(system: &str, net: &Net, fields: &[(&str, f64)], p: &Precision) {
    let dims = net.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
    let last = if net.softmax { "softmax" } else { "none" };
    // (a deep network: the widths as "first, n x hidden, last", or the line has thousands of numbers)
    let dims = if net.dims.len() > 12 { format!("{},{}x{},{}", net.dims[0], net.dims.len() - 2, net.dims[1], net.dims[net.dims.len() - 1]) } else { dims };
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
