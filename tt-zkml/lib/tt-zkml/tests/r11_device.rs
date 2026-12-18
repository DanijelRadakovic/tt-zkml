// Round 11: the DEVICE side of the bias, the skip connections and the 10-bit activations, by differential testing on the card.
//
// Every network is run on the device (on one core, and on a grid of cores where the shapes allow one), the witness is rebuilt from the
// device's trace (`proof::prove` -> `NetworkWitness::from_trace` + `check`), proven and verified. Independently the network is simulated on
// the CPU (`NetworkWitness::simulate_full`, no device), which predicts whether the execution is one the circuit supports. A run ends in
// one of:
//
//   proved            the device's accumulators, scalers and output are the circuit's; the proof verifies; the output is the simulation's
//   host refused      the host of the device refuses the run with a message (an execution outside the supported ranges)
//   prover refused    the device ran, the host said nothing, the prover refuses the STATEMENT (a range of the circuit, not a wrong value)
//   MISMATCH          the device's value is not the circuit's: a finding
//
// Result of the round (2026-12-09, Blackhole p100a): no run in which the device's value is not the circuit's. 622 hand-made runs (577
// proved and verified, 45 refused) and 300 random networks (seeds 11 and 2026) on one core and on a grid (600 runs: 568 proved and
// verified, 32 refused by the host for a bias of 2^23 or more at the scale of the accumulator). What is documented here as the
// current behaviour, and is NOT a mismatch of values:
//   * R9-B1 (known): a bias that rounds to exactly 2^23 is refused by the host and would be proven ("bias of 2^23 - 0.5").
//   * R11-D1: the host does not check the exponent of the requantization. A run that needs a right shift above 20 (18 with 10 bits;
//     reached with a skip shift of 18 to 20, C1 / R9W-2 of audit 17.1) is returned without a message and has no proof ("prover only"
//     in the statistics). The device's values in such a run are still the defined ones (`same_as_defined`), also at the exponent -21,
//     where the wide requantizer shifts by 0 bits (case 6b).
//
// A test program without the libtest harness (the device context is thread-affine). Environment:
//   R11_NETWORKS   random networks (default 24)       R11_SEED   seed of the generator (default 11)
//   R11_PARTS      which parts run, a subset of "edges,tables,softmax,random,large" (default: all)
//   R11_LARGE      networks per kind of the part "large" (default 4): deep ones (9 to 40 layers with a bias and skip connections),
//                  large batches (256 to 512), and grids above 4 x 4 (up to 8 x 8). Round 11 had left these three out.
//   R11_PROVE      "all" (default): a STARK for every run; "some": the witness check for every run, a STARK for one run in four
use std::collections::BTreeMap;

use tt_zkml::air::act::{tables, wide_tables};
use tt_zkml::air::spec::{self, pot_exponent_for};
use tt_zkml::modelfile::ModelFile;
use tt_zkml::proof;
use tt_zkml::witness::{effective, NetworkWitness, PublicInputs};
use tt_zkml::{Activation, Device, Dtype, Layer, Model, Trace};

use Activation::*;

fn main() {
    let device = Device::open(0).unwrap();
    let parts = std::env::var("R11_PARTS").unwrap_or_else(|_| "edges,tables,softmax,random,large".into());
    let mut st = Stats { prove_all: std::env::var("R11_PROVE").map_or(true, |v| v != "some"), ..Stats::default() };
    if parts.contains("edges") {
        edge_cases(&device, &mut st);
    }
    if parts.contains("tables") {
        table_sweep(&device, &mut st);
    }
    if parts.contains("softmax") {
        softmax_sweep(&device, &mut st);
    }
    if parts.contains("random") {
        let n: usize = std::env::var("R11_NETWORKS").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
        let seed: u64 = std::env::var("R11_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(11);
        random_networks(&device, &mut st, n, seed, Shape::Ordinary);
    }
    if parts.contains("large") {
        let n: usize = std::env::var("R11_LARGE").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let seed: u64 = std::env::var("R11_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(11);
        for shape in [Shape::Deep, Shape::LargeBatch, Shape::WideGrid] {
            random_networks(&device, &mut st, n, seed + 1000, shape);
        }
    }
    drop(device);
    st.report();
    assert!(st.findings.is_empty(), "{} findings", st.findings.len());
    assert!(st.beyond.is_empty(), "{} runs beyond the circuit in which the device does not compute the defined values", st.beyond.len());
    println!("all tests passed");
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// one run
// ---------------------------------------------------------------------------------------------------------------------------------------

#[derive(Clone)]
struct Net {
    name: String,
    model: ModelFile,
    input: Vec<f32>,
    batch: u32,
}

impl Net {
    fn new(name: &str, dtype: Dtype, bits: u32, batch: u32, layers: Vec<Layer>) -> Self {
        let weights = layers.iter().map(|l| vec![0.0; (l.in_features * l.out_features) as usize]).collect();
        let biases = layers.iter().map(|l| if l.bias { vec![0.0; l.out_features as usize] } else { Vec::new() }).collect();
        let input = vec![0.0; (batch * layers[0].in_features) as usize];
        Self { name: name.into(), model: ModelFile { dtype, layers, weights, activation_bits: bits, biases }, input, batch }
    }

    fn dims(&self) -> Vec<usize> {
        std::iter::once(self.model.layers[0].in_features as usize).chain(self.model.layers.iter().map(|l| l.out_features as usize)).collect()
    }

    /// The CPU's prediction: the witness of the execution, if the circuit supports it.
    fn simulate(&self) -> Result<NetworkWitness, String> {
        let w = self.simulate_raw()?;
        w.check().map_err(|e| e.to_string())?;
        Ok(w)
    }

    /// The execution as it is DEFINED (the integer arithmetic of the simulation), also where the circuit does not support it because the
    /// requantization would shift by more than it can prove. Refused only for a bias or a skip connection outside their ranges.
    fn simulate_raw(&self) -> Result<NetworkWitness, String> {
        let acts: Vec<Activation> = self.model.layers.iter().map(|l| l.activation).collect();
        let skips: Vec<Option<i32>> = self.model.layers.iter().map(|l| l.skip_from).collect();
        let w = NetworkWitness::simulate_full(
            self.batch as usize,
            &self.dims(),
            &acts,
            &self.input,
            &self.model.weights,
            self.model.dtype,
            self.model.activation_bits,
            &self.model.biases,
            &skips,
        )
        .map_err(|e| e.to_string())?;
        Ok(w)
    }

    /// The exponent of the accumulator of layer 0 (of the input plus of the weights), from the floats alone.
    fn e_acc0(&self) -> i64 {
        let absmax = |v: &[f32]| effective(v, self.model.dtype).iter().fold(0.0f32, |a, x| a.max(x.abs()));
        let kx = pot_exponent_for(absmax(&self.input), (1 << self.model.activation_bits) - 1);
        let kw = pot_exponent_for(absmax(&self.model.weights[0]), 127);
        // (an all-zero input counts as the exponent layer 0 gives it: from its bias and the exponent of its weights)
        let e_in = if kx >= 127 { spec::zero_input_exponent(&effective(self.model.bias(0), self.model.dtype), kw, self.model.activation_bits) as i64 } else { kx as i64 };
        e_in + spec::chain_exponent(kw)
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Outcome {
    Proved,
    HostRefused(String),
    ProverRefused(String),
    Mismatch(String),
}

#[derive(Default)]
struct Stats {
    prove_all: bool,
    runs: usize,
    proved: usize,
    starks: usize,
    refused: BTreeMap<String, usize>,
    notes: BTreeMap<String, usize>,
    findings: Vec<String>,
    /// Runs the prover refuses (outside the circuit's ranges) in which the device's values are not the defined ones either.
    beyond: Vec<String>,
}

impl Stats {
    fn report(&self) {
        println!("\n==== r11_device: {} runs, {} proved and verified ({} with a STARK), {} refused ====", self.runs, self.proved, self.starks, self.runs - self.proved - self.findings.len());
        for (k, v) in &self.refused {
            println!("  refused {v:4}  {k}");
        }
        for (k, v) in &self.notes {
            println!("  note    {v:4}  {k}");
        }
        for f in &self.beyond {
            println!("  beyond  {f}");
        }
        for f in &self.findings {
            println!("  FINDING {f}");
        }
    }
}

/// The category of a message: its text without the numbers.
fn category(msg: &str) -> String {
    let mut out = String::new();
    let mut last_hash = false;
    for c in msg.chars() {
        if c.is_ascii_digit() {
            if !last_hash {
                out.push('#');
            }
            last_hash = true;
        } else {
            out.push(c);
            last_hash = false;
        }
    }
    out.chars().take(150).collect()
}

/// A message of the prover that says "the device's value is not the circuit's" (and not "this statement is outside the supported ranges").
fn is_mismatch(msg: &str) -> bool {
    ["but q_x * q_w", "but the requantization gives", "the largest that fits is", "but the quantization of its float", "no accumulator justifies", "requantization row", "elements, expected", "outside the range of its quantization"]
        .iter()
        .any(|m| msg.contains(m))
}

/// Runs `net` on the device with the grid `grid` ("1x1", "2x2", ...; "" lets the operation choose), proves and verifies.
fn run_on(device: &Device, net: &Net, grid: &str, stark: bool) -> Outcome {
    run_with_trace(device, net, grid, stark).0
}

/// What the device computed against what the simulation defines, where the prover has no say (it refuses the statement): the scalers,
/// every accumulator and the output.
fn same_as_defined(trace: &Trace, w: &NetworkWitness) -> Result<(), String> {
    if 2f32.powi(w.specs[0].kx) != trace.scaler_x {
        return Err(format!("scaler_x {} is not 2^{}", trace.scaler_x, w.specs[0].kx));
    }
    for (l, (lt, s)) in trace.layers.iter().zip(&w.specs).enumerate() {
        if 2f32.powi(s.kw) != lt.scaler_w {
            return Err(format!("layer {l}: scaler_w {} is not 2^{}", lt.scaler_w, s.kw));
        }
        if let Some(i) = lt.acc_values().iter().zip(&w.acc[l]).position(|(a, b)| a != b) {
            return Err(format!("layer {l}: accumulator[{i}] = {}, defined {}", lt.acc_values()[i], w.acc[l][i]));
        }
        if 2f32.powi(s.ko) != lt.scaler_out {
            return Err(format!("layer {l}: scaler_out {} is not 2^{}", lt.scaler_out, s.ko));
        }
    }
    match trace.output_values().iter().zip(w.output()).position(|(a, b)| a != b) {
        Some(i) => Err(format!("output[{i}] = {}, defined {}", trace.output_values()[i], w.output()[i])),
        Option::None => Ok(()),
    }
}

fn run_with_trace(device: &Device, net: &Net, grid: &str, stark: bool) -> (Outcome, Option<Trace>) {
    if grid.is_empty() {
        std::env::remove_var("ZKML_NETWORK_GRID");
    } else {
        std::env::set_var("ZKML_NETWORK_GRID", grid);
    }
    let m = &net.model;
    let trace = match Model::with_activation_bits(device, &m.layers, m.dtype, m.activation_bits).and_then(|mut model| {
        model.load_parameters_with(&m.weights, &m.biases)?;
        model.forward(&net.input, net.batch)
    }) {
        Ok(t) => t,
        Err(e) => return (Outcome::HostRefused(e.message), Option::None),
    };
    let out = prove_trace(net, &trace, stark);
    (out, Some(trace))
}

fn prove_trace(net: &Net, trace: &Trace, stark: bool) -> Outcome {
    let m = &net.model;
    let classify = |msg: String| if is_mismatch(&msg) { Outcome::Mismatch(msg) } else { Outcome::ProverRefused(msg) };
    if !stark {
        // the witness from the trace and its check: everything `prove` compares between the device and the circuit, without the STARK
        return match NetworkWitness::from_trace(m, &net.input, trace).and_then(|w| w.check().map(|_| w)) {
            Ok(w) if w.output() == trace.output_values().as_slice() => Outcome::Proved,
            Ok(_) => Outcome::Mismatch("the output of the witness is not the trace's".into()),
            Err(e) => classify(e.to_string()),
        };
    }
    let proof = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| proof::prove(m, &net.input, trace))) {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => return classify(e.to_string()),
        Err(_) => return Outcome::Mismatch("the prover panicked".into()),
    };
    if proof.quantized_output().as_deref() != Some(&trace.output_values()[..]) || proof.output != trace.dequantized_output() {
        return Outcome::Mismatch("the output of the proof is not the trace's".into());
    }
    if spec::exponents(&proof.specs).last().unwrap().1 != trace.output_exponent as i64 {
        return Outcome::Mismatch(format!("the host's output exponent {} is not the circuit's {}", trace.output_exponent, spec::exponents(&proof.specs).last().unwrap().1));
    }
    match proof::verify(&proof, &PublicInputs::new(m, &net.input).unwrap()) {
        Ok(()) => Outcome::Proved,
        Err(e) => Outcome::Mismatch(format!("the proof does not verify: {e}")),
    }
}

/// What a case is expected to end in.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Expect {
    /// Whatever the simulation predicts: proved if the circuit supports the execution, refused (by the host or the prover) otherwise.
    Simulation,
    Proved,
    /// The host must refuse with a message that contains the text.
    HostRefuses(&'static str),
}

/// Runs the network on every grid of `grids`, compares each outcome with the simulation and with `expect`, and records it.
fn case(device: &Device, st: &mut Stats, net: &Net, grids: &[&str], expect: Expect) -> Vec<Outcome> {
    let sim = net.simulate();
    let mut outcomes = Vec::new();
    for grid in grids {
        st.runs += 1;
        let stark = st.prove_all || st.runs % 4 == 0;
        let t0 = std::time::Instant::now();
        let (out, trace) = run_with_trace(device, net, grid, stark);
        let secs = t0.elapsed().as_secs_f32();
        let what = format!("{} [{}x{:?} {:?} {} bits, grid {}]", net.name, net.batch, net.dims(), net.model.dtype, net.model.activation_bits, if grid.is_empty() { "auto" } else { grid });
        let finding = |st: &mut Stats, why: String| {
            println!("  FINDING {what}: {why}");
            st.findings.push(format!("{what}: {why}"));
        };
        match (&out, &sim) {
            (Outcome::Proved, Ok(_)) => {
                st.proved += 1;
                st.starks += stark as usize;
            }
            (Outcome::Proved, Err(e)) => finding(st, format!("proved, but the simulation refuses: {e}")),
            (Outcome::Mismatch(msg), _) => finding(st, format!("MISMATCH {msg} (simulation: {})", sim.as_ref().map(|_| "supported".to_string()).unwrap_or_else(|e| e.clone()))),
            (Outcome::HostRefused(msg), _) if msg.contains("of L1") => *st.refused.entry("host: the buffers of the network do not fit the L1 of a core".into()).or_default() += 1,
            (Outcome::HostRefused(msg), Ok(_)) => {
                // the host refuses an execution the circuit supports
                *st.refused.entry(format!("host (the circuit would support it): {}", category(msg))).or_default() += 1;
                if !matches!(expect, Expect::HostRefuses(_)) {
                    finding(st, format!("the host refuses an execution the circuit supports: {msg}"));
                }
            }
            (Outcome::HostRefused(msg), Err(_)) => *st.refused.entry(format!("host: {}", category(msg))).or_default() += 1,
            (Outcome::ProverRefused(msg), Err(_)) => {
                *st.refused.entry(format!("prover only (the host ran it): {}", category(msg))).or_default() += 1;
                // outside the circuit's range the device must still compute what is defined
                match net.simulate_raw().and_then(|w| same_as_defined(trace.as_ref().unwrap(), &w)) {
                    Ok(()) => *st.notes.entry("prover only: the device's values are the defined ones".into()).or_default() += 1,
                    Err(e) => {
                        *st.notes.entry("prover only: THE DEVICE'S VALUES ARE NOT THE DEFINED ONES (host silent)".into()).or_default() += 1;
                        println!("  beyond the circuit, {what}: {e}");
                        st.beyond.push(format!("{what}: {e}"));
                    }
                }
            }
            (Outcome::ProverRefused(msg), Ok(_)) => finding(st, format!("the prover refuses the device's run of an execution the simulation supports: {msg}")),
        }
        match (expect, &out) {
            (Expect::Simulation, _) => {}
            (Expect::Proved, Outcome::Proved) => {}
            (Expect::HostRefuses(text), Outcome::HostRefused(msg)) if msg.contains(text) => {}
            (e, o) => finding(st, format!("expected {e:?}, got {o:?}")),
        }
        println!("  {:<14} {what} ({secs:.1} s)", match &out {
            Outcome::Proved => "proved".to_string(),
            Outcome::HostRefused(_) => "host refused".to_string(),
            Outcome::ProverRefused(_) => "prover refused".to_string(),
            Outcome::Mismatch(_) => "MISMATCH".to_string(),
        });
        outcomes.push(out);
    }
    outcomes
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// test data
// ---------------------------------------------------------------------------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// In `[0, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn chance(&mut self, p: f32) -> bool {
        self.unit() < p
    }
    fn floats(&mut self, n: usize, amp: f32) -> Vec<f32> {
        (0..n).map(|_| (2.0 * self.unit() - 1.0) * amp).collect()
    }
    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.below(v.len())]
    }
}

fn layer(k: u32, n: u32, act: Activation) -> Layer {
    Layer::new(k, n, act)
}

/// A dense network with random weights (amplitude `w_amp[l]`), random input (amplitude `x_amp`) and random biases (amplitude `b_amp`).
fn random_fill(net: &mut Net, rng: &mut Rng, x_amp: f32, w_amp: &[f32], b_amp: &[f32]) {
    net.input = rng.floats(net.input.len(), x_amp);
    for l in 0..net.model.layers.len() {
        net.model.weights[l] = rng.floats(net.model.weights[l].len(), w_amp[l % w_amp.len()]);
        if net.model.layers[l].bias {
            net.model.biases[l] = rng.floats(net.model.biases[l].len(), b_amp[l % b_amp.len()]);
        }
    }
}

/// The identity as the weights of a square layer: `q_w = 64` on the diagonal (`kw = 6`), so `acc = 64 q_x`.
fn identity(n: u32) -> Vec<f32> {
    (0..n * n).map(|i| if i / n == i % n { 1.0 } else { 0.0 }).collect()
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// the hand-made edge cases
// ---------------------------------------------------------------------------------------------------------------------------------------

fn edge_cases(device: &Device, st: &mut Stats) {
    println!("---- edge cases ----");
    let both = ["1x1", "2x2"];
    // ---- (1) the bias at the bf16 boundary: exact ties (even and odd), one ulp above and below, a value that rounds up to the next power of
    // two, negative values, -0.0, subnormals. In bf16 the three sides (the host's rounding, what the pack RISC-V reads from the weight tile,
    // the prover's `effective`) must give the same integer: one bf16 ulp at 1.0 is 16 to 32 units of the quantized bias here.
    let patterns: Vec<u32> = vec![
        0x3F80_8000, 0x3F81_8000, 0x3F80_8001, 0x3F80_7FFF, 0x3F81_7FFF, 0x3F81_8001, 0x3F7F_FFFF, 0x3F7F_8000, 0x3F7F_7FFF, 0x3FFF_8000, 0x3FFF_FFFF, 0x4000_8000, 0x3F00_8000,
        0x3EFF_8000, 0x4379_8000, 0x437A_8000, 0x3C23_D70A, 0x3DCC_CCCD, 0x0000_0000, 0x0000_0001, 0x0000_8000, 0x0001_8000, 0x007F_FFFF, 0x0080_0000, 0x0080_8000, 0x3F80_0000,
        0x3F80_FFFF, 0x3F81_0000, 0x3A83_8000, 0x4049_0FDB, 0x402D_F854, 0x3EAA_8000,
    ];
    let bias64: Vec<f32> = (0..64).map(|j| f32::from_bits(patterns[j % 32] | if j >= 32 { 0x8000_0000 } else { 0 })).collect();
    for dtype in [Dtype::Bf16, Dtype::F32] {
        for bits in [7u32, 10] {
            for variant in ["random weights", "zero weights", "zero input"] {
                let mut rng = Rng(100 + bits as u64);
                let mut net = Net::new(&format!("bias at the bf16 boundary, {variant}"), dtype, bits, 64, vec![layer(64, 64, None).with_bias(), layer(64, 64, Relu).with_bias()]);
                random_fill(&mut net, &mut rng, 2.0, &[1.0], &[1.0]);
                net.model.biases[0] = bias64.clone();
                net.model.biases[1] = bias64.iter().rev().copied().collect();
                match variant {
                    "zero weights" => net.model.weights[0].iter_mut().for_each(|v| *v = 0.0), // acc = b_q exactly
                    "zero input" => net.input.iter_mut().for_each(|v| *v = 0.0),
                    _ => {}
                }
                // (An all-zero input counts as the largest exponent, up to the bits of the activations, at which the bias fits
                // (2026-12-16). For one day it counted as the bits alone, and the blank batch of this case, whose largest bias is
                // 250.5, was refused with 10-bit activations: its ordinary input, up to 2, has the exponent 9, a blank one had 10.)
                if variant == "zero input" {
                    let w = net.simulate().unwrap();
                    assert_eq!(w.specs[0].zin, if bits == 10 { 9 } else { 7 }, "the exponent of the blank batch: {bits} bits");
                }
                case(device, st, &net, &both, Expect::Proved);
            }
        }
    }
    // ---- (2) biases that are exact ties of the quantization at the accumulator's scale: (2 n + 1) / 2^(e_acc + 1), both signs, even and odd n
    for dtype in [Dtype::F32, Dtype::Bf16] {
        for bits in [7u32, 10] {
            let mut rng = Rng(200 + bits as u64);
            let mut net = Net::new("bias at the ties of the quantization", dtype, bits, 64, vec![layer(64, 64, None).with_bias()]);
            random_fill(&mut net, &mut rng, 2.0, &[1.0], &[1.0]);
            let e = net.e_acc0();
            let unit = 2f64.powi(-(e as i32) - 1);
            // (bf16 keeps 8 bits of significand: the odd numerators below have at most 8)
            let nums: [i64; 16] = [1, 3, 5, 7, 9, 11, 13, 15, 101, 103, 201, 203, 253, 255, 127, 129];
            net.model.biases[0] = (0..64).map(|j| ((if j % 2 == 0 { 1 } else { -1 }) * nums[(j / 2) % 16]) as f64 * unit * if j >= 32 { 256.0 } else { 1.0 }).map(|v| v as f32).collect();
            let w = net.simulate().unwrap();
            assert!(w.b_q[0].iter().any(|q| q % 2 == 0) && w.b_q[0].contains(&0) && w.b_q[0].contains(&-128), "the ties round to even: {:?}", &w.b_q[0][..16]);
            case(device, st, &net, &both, Expect::Proved);
        }
    }
    // ---- (3) the largest bias: just below 2^23 at the accumulator's scale (proved), the tie that rounds to 2^23 (R9-B1: refused by
    // both since 2026-12-15), and 2^23 itself (refused by both)
    for dtype in [Dtype::F32, Dtype::Bf16] {
        for bits in [7u32, 10] {
            let mut rng = Rng(300 + bits as u64);
            let mut base = Net::new("", dtype, bits, 64, vec![layer(64, 64, None).with_bias()]);
            random_fill(&mut base, &mut rng, 2.0, &[1.0], &[1.0]);
            let scale = 2f64.powi(-(base.e_acc0() as i32));
            // the largest magnitude below 2^23 the dtype can hold: 2^23 - 1 (f32), 2^23 - 2^15 (bf16, 8 bits)
            let top = if dtype == Dtype::F32 { (1u32 << 23) - 1 } else { (1 << 23) - (1 << 15) } as f64;
            let mut net = base.clone();
            net.name = "bias just below 2^23".into();
            net.model.biases[0] = (0..64).map(|j| (if j % 2 == 0 { top } else { -top } * scale) as f32).collect();
            let w = net.simulate().unwrap();
            assert_eq!((w.b_q[0][0], w.b_q[0][1]), (top as i32, -(top as i32)));
            case(device, st, &net, &both, Expect::Proved);
            let mut net = base.clone();
            net.name = "bias of exactly 2^23".into();
            net.model.biases[0][5] = (-8388608.0 * scale) as f32;
            case(device, st, &net, &["1x1"], Expect::HostRefuses("too large"));
            if dtype == Dtype::F32 {
                // R9-B1 (fixed on 2026-12-15): 2^23 - 0.5 is a tie that rounds to 2^23. The host refuses it, and so does the circuit now
                // (before, the circuit had a row for it).
                let mut net = base.clone();
                net.name = "bias of 2^23 - 0.5 (R9-B1)".into();
                net.model.biases[0][5] = (8388607.5 * scale) as f32;
                assert!(net.simulate().is_err());
                case(device, st, &net, &["1x1"], Expect::HostRefuses("too large"));
            }
        }
    }
    // ---- (4) saturated inputs and weights: every q_x at +-qmax and every q_w at +-127, with and without a bias and a skip connection; the
    // largest K of each width (the largest shifts of the requantization: 20 and 18)
    for bits in [7u32, 10] {
        // (7 bits: K = 8192, the largest of the proof, does not fit the L1 of one core: 4096 in bf16, shift 19)
        for (k, n, batch) in [(256u32, 64u32, 64u32), (if bits == 10 { 2048 } else { 4096 }, 32, 32)] {
            for signs in ["all positive", "alternating"] {
                let mut net = Net::new(&format!("saturated, {signs}"), if bits == 10 { Dtype::F32 } else { Dtype::Bf16 }, bits, batch, vec![layer(k, n, None), layer(n, n, Relu)]);
                let mut rng = Rng(400);
                random_fill(&mut net, &mut rng, 1.0, &[1.0], &[1.0]);
                let alt = signs == "alternating";
                // (qmax / 64 and 127 / 256: the quantized values are exactly +-qmax and +-127)
                let qmax = (1i32 << bits) - 1;
                let (xs, ws) = (qmax as f32 / 64.0, 127.0 / 256.0);
                net.input.iter_mut().enumerate().for_each(|(i, v)| *v = if alt && (i / k as usize) % 2 == 1 { -xs } else { xs });
                net.model.weights[0].iter_mut().enumerate().for_each(|(i, v)| *v = if alt && (i % n as usize) % 2 == 1 { -ws } else { ws });
                let w = net.simulate().unwrap();
                assert_eq!(w.acc[0].iter().map(|a| a.abs()).max().unwrap(), qmax * 127 * k as i32);
                if k >= 2048 {
                    assert_eq!(w.specs[0].ko, if bits == 10 { -18 } else { -19 }, "the largest shift");
                }
                case(device, st, &net, if k == 256 { &both } else { &["1x1", ""] }, Expect::Proved);
            }
        }
        // saturated with a bias and a skip connection from the input (square layers): whatever the simulation says (R9-B2: the largest K
        // with a bias can need one more bit of shift)
        let mut net = Net::new("saturated with bias and skip", Dtype::F32, bits, 64, vec![layer(128, 128, Relu).with_bias().with_skip(-1), layer(128, 128, None).with_bias().with_skip(0)]);
        let mut rng = Rng(401);
        random_fill(&mut net, &mut rng, 1.0, &[1.0], &[100.0]);
        net.input.iter_mut().for_each(|v| *v = ((1i32 << bits) - 1) as f32 / 64.0);
        net.model.weights[0].iter_mut().for_each(|v| *v = 127.0 / 256.0);
        case(device, st, &net, &both, Expect::Simulation);
    }
    // ---- (5) all-zero input, all-zero weights, behind them a bias, a skip connection, a table activation, a softmax
    for bits in [7u32, 10] {
        for zero in ["input", "weights of layer 0", "weights of layer 1", "everything"] {
            let layers = vec![layer(64, 64, Relu).with_bias(), layer(64, 64, Tanh).with_skip(0), layer(64, 64, None).with_bias().with_skip(-1), layer(64, 64, Softmax).with_bias().with_skip(2)];
            let mut net = Net::new(&format!("all-zero {zero}"), Dtype::F32, bits, 64, layers);
            let mut rng = Rng(500);
            random_fill(&mut net, &mut rng, 2.0, &[0.25], &[0.5]);
            match zero {
                "input" => net.input.iter_mut().for_each(|v| *v = 0.0),
                "weights of layer 0" => net.model.weights[0].iter_mut().for_each(|v| *v = 0.0),
                "weights of layer 1" => net.model.weights[1].iter_mut().for_each(|v| *v = 0.0),
                _ => {
                    net.input.iter_mut().for_each(|v| *v = 0.0);
                    net.model.weights.iter_mut().flatten().for_each(|v| *v = 0.0);
                    net.model.biases.iter_mut().flatten().for_each(|v| *v = 0.0);
                }
            }
            case(device, st, &net, &both, Expect::Simulation);
        }
    }
    // ---- (6) the shift of a skip connection, from 0 to past 20: an adjacent source (d = kw) after every kind of activation, and the input
    // of the network added two layers later behind a sigmoid / a softmax (d = 7 or 10 + kw - kx)
    for bits in [7u32, 10] {
        for src in [Relu, None, Sigmoid, Tanh, Swish, Gelu, LeakyRelu(0.25), Softmax, Relu6] {
            for j in [6i32, 0, -6, -10, -11, -12, -13, -14, -15] {
                // weights of magnitude 2^j: kw = 6 - j
                let mut net = Net::new(&format!("skip after {src:?}, kw = {}", 6 - j), Dtype::F32, bits, 32, vec![layer(64, 64, src), layer(64, 64, None).with_skip(0)]);
                let mut rng = Rng(600 + bits as u64);
                random_fill(&mut net, &mut rng, 2.0, &[1.0, 2f32.powi(j)], &[1.0]);
                net.model.weights[1][0] = 2f32.powi(j); // the exponent of the weights is exactly 6 - j
                case(device, st, &net, &["1x1"], Expect::Simulation);
            }
        }
        for mid in [Sigmoid, Softmax, Tanh, Gelu] {
            for j in [0i32, -3, -8] {
                let layers = vec![layer(64, 64, mid).with_bias(), layer(64, 64, Relu).with_skip(-1), layer(64, 64, None).with_skip(-1).with_bias()];
                let mut net = Net::new(&format!("skip from the input over {mid:?}, weights 2^{j}"), Dtype::Bf16, bits, 64, layers);
                let mut rng = Rng(650 + bits as u64);
                random_fill(&mut net, &mut rng, 2.0, &[1.0, 2f32.powi(j), 2f32.powi(j)], &[0.5]);
                case(device, st, &net, &both, Expect::Simulation);
            }
        }
    }
    // ---- (6b) Beyond the circuit (not a finding; a hazard seen by reading, refuted on the device). With 10-bit activations a skip
    // connection with the largest supported shift, 20, can make an accumulator larger than 1023 * 2^20: the requantization exponent is
    // then -21 and the wide requantizer shifts by 21 + k = 0 bits, although layer_sfpu.hpp says it needs k >= -20 "so that the sign
    // shifts out". The sign bit of a negative accumulator then lands in bit 10 of the quotient; the store of the FPU's integer type
    // keeps the sign and 10 bits of magnitude, so the result is still round(acc / 2^21). The host says nothing about such a run (it
    // checks the shift of the skip connection, not the exponent of the requantization), and the prover refuses it (shift 21 > 18).
    // Here: layer 0 passes the input through (rows of +1023 and of -1023), layer 1 adds them at 2^20 to a dot product of the same sign.
    {
        let mut net = Net::new("10 bits, skip shift 20, |acc| > 1023 * 2^20", Dtype::F32, 10, 32, vec![layer(64, 64, None), layer(64, 64, None).with_skip(0)]);
        net.input = (0..32 * 64).map(|i| if (i / 64) % 2 == 0 { 1023.0 / 512.0 } else { -1023.0 / 512.0 }).collect();
        net.model.weights[0] = identity(64);
        net.model.weights[1] = vec![2f32.powi(-14); 64 * 64]; // kw = 20, every q_w = 64
        // (2026-12-18: the shift 20 of a skip connection is refused with 10 bits, by the simulation and by the host, before the
        // requantization is looked at: an accumulator beyond 2^30 is also a negative number in the field of the proofs, and a
        // prover could present it so. The run below does not reach the device's requantizer any more.)
        let e = net.simulate_raw().expect_err("the shift 20 of a 10-bit skip connection is simulated");
        assert!(e.contains("at most 19"), "{e}");
        st.runs += 1;
        match run_on(device, &net, "1x1", true) {
            Outcome::HostRefused(m) if m.contains("skip connection") && m.contains("at most 19") => {
                *st.refused.entry(format!("host (the shift of a skip connection): {}", category(&m))).or_default() += 1
            }
            o => st.findings.push(format!("10 bits, skip shift 20: {o:?}")),
        }
    }
    // ---- (7) the limits of the operation are refused with a message
    let mut net = Net::new("three saved sources", Dtype::F32, 7, 32, vec![layer(32, 32, Relu), layer(32, 32, Relu), layer(32, 32, Relu), layer(32, 32, Relu).with_skip(-1), layer(32, 32, Relu).with_skip(0), layer(32, 32, None).with_skip(1)]);
    let mut rng = Rng(700);
    random_fill(&mut net, &mut rng, 2.0, &[0.25], &[1.0]);
    st.runs += 1;
    match run_on(device, &net, "1x1", true) {
        Outcome::HostRefused(msg) if msg.contains("more than two saved") => *st.refused.entry(format!("host (a limit of the operation): {}", category(&msg))).or_default() += 1,
        o => st.findings.push(format!("three saved sources: {o:?}")),
    }
    let mut net = Net::new("a table activation added by a later layer", Dtype::F32, 7, 32, vec![layer(32, 32, Tanh), layer(32, 32, Relu), layer(32, 32, None).with_skip(0)]);
    random_fill(&mut net, &mut rng, 2.0, &[0.25], &[1.0]);
    st.runs += 1;
    match run_on(device, &net, "1x1", true) {
        Outcome::HostRefused(msg) if msg.contains("ReLU or no activation only") => *st.refused.entry(format!("host (a limit of the operation): {}", category(&msg))).or_default() += 1,
        o => st.findings.push(format!("a table activation added by a later layer: {o:?}")),
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// every entry of every table, at every exponent
// ---------------------------------------------------------------------------------------------------------------------------------------

/// A layer whose requantized values are the quantized input itself (`acc = 64 q_x`, `ko = -6`), at the exponent `e = kx`: the input holds
/// every value of `[-qmax, qmax]`, so the device applies every entry of the table of `e`, and the witness check compares each with the
/// circuit's table. `e` from one below the first table to one above the last (the clamp).
fn table_sweep(device: &Device, st: &mut Stats) {
    println!("---- every entry of every table ----");
    for bits in [7u32, 10] {
        let qmax = (1i32 << bits) - 1;
        let (e_min, e_max) = if bits == 10 { (wide_tables::E_MIN, wide_tables::E_MAX) } else { (tables::E_MIN, tables::E_MAX) };
        for act in [Sigmoid, Tanh, Swish, Gelu, Relu6, LeakyRelu(0.1), LeakyRelu(0.0), LeakyRelu(1.0), LeakyRelu(1.0 / 3.0), LeakyRelu(0.999)] {
            let exps: Vec<i32> = if matches!(act, LeakyRelu(_)) { vec![3] } else { (e_min - 1..=e_max + 1).collect() };
            for e in exps {
                // a second layer reads the results (they must be the FPU's integers too), with a skip connection from the table's output
                let mut net = Net::new(&format!("table of {act:?} at e = {e}"), Dtype::F32, bits, 64, vec![layer(64, 64, act), layer(64, 64, None).with_skip(0)]);
                net.input = (0..64 * 64).map(|i| (((i * 7) % (2 * qmax + 1)) - qmax) as f32 * 2f32.powi(-e)).collect();
                net.model.weights[0] = identity(64);
                net.model.weights[1] = identity(64);
                let w = net.simulate().unwrap();
                assert_eq!((w.specs[0].kx, w.specs[0].ko, spec::exponents(&w.specs)[0].0), (e, -6, e as i64));
                let mut seen = w.pre[0].clone();
                seen.sort();
                seen.dedup();
                assert_eq!(seen.len() as i32, 2 * qmax + 1, "every value is looked up");
                case(device, st, &net, if e == e_min || e == 7 { &["1x1", "2x2"] } else { &["1x1"] }, Expect::Proved);
            }
        }
    }
}

/// The softmax at every exponent of its tables (and one beyond at each end), rows of 64 and of 1024 features (the largest), with the
/// extreme values in a row, equal rows (the largest sum) and rows with one dominant value.
fn softmax_sweep(device: &Device, st: &mut Stats) {
    println!("---- the softmax at every exponent ----");
    for bits in [7u32, 10] {
        let qmax = (1i32 << bits) - 1;
        let (e_min, e_max) = if bits == 10 { (wide_tables::SOFTMAX_E_MIN, wide_tables::SOFTMAX_E_MAX) } else { (tables::SOFTMAX_E_MIN, tables::SOFTMAX_E_MAX) };
        for e in e_min - 1..=e_max + 1 {
            let mut net = Net::new(&format!("softmax at e = {e}"), Dtype::F32, bits, 64, vec![layer(64, 64, Softmax), layer(64, 64, None).with_skip(0).with_bias()]);
            let mut rng = Rng(900 + e as u64);
            // row i: values within +-(qmax >> (i % (bits + 1))) around a centre, so that small and large differences occur; rows 0 and 1 hold
            // the extremes
            net.input = (0..64 * 64)
                .map(|i| {
                    let (row, col) = (i / 64, i % 64);
                    let spread = (qmax >> (row as u32 % (bits + 1))).max(1);
                    let v = match (row, col) {
                        (0, 0) => qmax,
                        (0, 1) | (1, _) => -qmax,
                        (2, _) => qmax,
                        (3, 0) => qmax,
                        (3, _) => 0,
                        _ => (rng.below(2 * spread as usize + 1) as i32 - spread).clamp(-qmax, qmax),
                    };
                    v as f32 * 2f32.powi(-e)
                })
                .collect();
            net.model.weights[0] = identity(64);
            net.model.weights[1] = identity(64);
            net.model.biases[1] = rng.floats(64, 0.01);
            let w = net.simulate().unwrap();
            assert_eq!((w.specs[0].kx, w.specs[0].ko, spec::exponents(&w.specs)[0]), (e, -6, (e as i64, bits as i64)));
            case(device, st, &net, if (e - e_min) % 6 == 0 { &["1x1", "2x2", "1x2"] } else { &["1x1"] }, Expect::Proved);
        }
        // 1024 features (the most): random rows, equal rows (zero weights: the sum of a row is 1024 * 4096), and rows with the extremes
        for variant in ["random", "zero weights", "one dominant"] {
            for dtype in [Dtype::F32, Dtype::Bf16] {
                let mut net = Net::new(&format!("softmax of 1024 features, {variant}"), dtype, bits, 32, vec![layer(64, 1024, Softmax).with_bias(), layer(1024, 32, None)]);
                let mut rng = Rng(950);
                random_fill(&mut net, &mut rng, 2.0, &[1.0], &[0.5]);
                match variant {
                    "zero weights" => {
                        net.model.weights[0].iter_mut().for_each(|v| *v = 0.0);
                        net.model.biases[0].iter_mut().for_each(|v| *v = 0.0);
                    }
                    "one dominant" => {
                        net.model.biases[0].iter_mut().for_each(|v| *v = -40.0);
                        net.model.biases[0][517] = 40.0;
                    }
                    _ => {}
                }
                case(device, st, &net, &["1x1", "1x2", "1x4", ""], Expect::Simulation);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// random networks
// ---------------------------------------------------------------------------------------------------------------------------------------

/// Whether the device has room for the saved sources of these skip connections: at most two alive at once (the allocation of
/// `NetworkPlan::make`).
fn two_slots_suffice(skips: &[Option<i32>]) -> bool {
    let l_count = skips.len() as i32;
    let mut last_use = vec![-1i32; skips.len() + 1];
    for (l, s) in skips.iter().enumerate() {
        if let Some(s) = *s {
            if s != l as i32 - 1 {
                last_use[(s + 1) as usize] = l as i32;
            }
        }
    }
    let mut busy = [-1i32, -1];
    for s in -1..l_count {
        if last_use[(s + 1) as usize] < 0 {
            continue;
        }
        match busy.iter().position(|b| *b <= s) {
            Some(slot) => busy[slot] = last_use[(s + 1) as usize],
            Option::None => return false,
        }
    }
    true
}

/// What a random network looks like: as in round 11 (1 to 8 layers, batches up to 128, widths up to 256), or one of the three kinds
/// that round left out.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Shape {
    Ordinary,
    /// 9 to 40 layers of small widths
    Deep,
    /// batches of 256 to 512 rows, 1 to 4 layers
    LargeBatch,
    /// 8 tile rows and 8 tile columns everywhere: grids of up to 8 x 8 cores
    WideGrid,
}

fn random_net(rng: &mut Rng, index: usize, shape: Shape) -> Net {
    let bits = rng.pick(&[7u32, 10]);
    let dtype = rng.pick(&[Dtype::F32, Dtype::Bf16]);
    let batch = match shape {
        Shape::Ordinary => rng.pick(&[32u32, 32, 64, 64, 128]),
        Shape::Deep => rng.pick(&[32u32, 64]),
        Shape::LargeBatch => rng.pick(&[256u32, 384, 512]),
        Shape::WideGrid => 256,
    };
    let depth = match shape {
        Shape::Ordinary => 1 + rng.below(8),
        Shape::Deep => 9 + rng.below(32),
        Shape::LargeBatch => 1 + rng.below(4),
        Shape::WideGrid => 1 + rng.below(3),
    };
    let widest = match shape {
        Shape::Ordinary => 8,
        Shape::Deep | Shape::LargeBatch => 4,
        Shape::WideGrid => 8,
    };
    let width = |rng: &mut Rng| if shape == Shape::WideGrid { 256 } else { 32 * (1 + rng.below(widest)) as u32 };
    let mut dims = vec![width(rng)];
    for _ in 0..depth {
        let prev = *dims.last().unwrap();
        dims.push(if rng.chance(if shape == Shape::Deep { 0.8 } else { 0.6 }) { prev } else { width(rng) });
    }
    let acts_pool = [None, None, Relu, Relu, Relu, Sigmoid, Tanh, Swish, Gelu, LeakyRelu(0.1), LeakyRelu(0.3), Softmax, Relu6, Relu6];
    let acts: Vec<Activation> = (0..depth).map(|_| rng.pick(&acts_pool)).collect();
    // skip connections from valid sources: the width matches; a source that is not the layer before has ReLU or no activation; two slots
    let mut skips: Vec<Option<i32>> = vec![Option::None; depth];
    for l in 0..depth {
        if !rng.chance(0.45) {
            continue;
        }
        let candidates: Vec<i32> = (-1..l as i32)
            .filter(|&s| dims[(s + 1) as usize] == dims[l + 1] && (s == l as i32 - 1 || s < 0 || matches!(acts[s as usize], None | Relu)))
            .collect();
        if candidates.is_empty() {
            continue;
        }
        // (the layer before, or the input of layer 0, half of the time)
        let s = if candidates.contains(&(l as i32 - 1)) && rng.chance(0.5) { l as i32 - 1 } else { rng.pick(&candidates) };
        skips[l] = Some(s);
        if !two_slots_suffice(&skips) {
            skips[l] = Option::None;
        }
    }
    let layers: Vec<Layer> = (0..depth)
        .map(|l| Layer { in_features: dims[l], out_features: dims[l + 1], activation: acts[l], bias: rng.chance(0.5), skip_from: skips[l], geo: Default::default(), input_from: Option::None })
        .collect();
    let mut net = Net::new(&format!("random {shape:?} #{index}"), dtype, bits, batch, layers);
    // Amplitudes: small weights keep the exponent of an accumulator at or above the exponent of what a skip connection adds. Drawn until
    // the simulation supports the execution; one network in seven keeps its first draw (the refusals are tested too).
    let keep_first = rng.chance(1.0 / 7.0);
    for attempt in 0..12 {
        let x_amp = rng.pick(&[0.05f32, 1.0, 2.0, 2.0, 37.0]);
        let w_amp: Vec<f32> = (0..depth).map(|_| 2f32.powi(-(rng.below(6 + attempt / 3) as i32)) * (0.5 + 0.5 * rng.unit())).collect();
        // biases from tiny to large (10^-5 .. 10^3)
        let b_amp: Vec<f32> = (0..depth).map(|_| 10f32.powf(-5.0 + 8.0 * rng.unit())).collect();
        random_fill(&mut net, rng, x_amp, &w_amp, &b_amp);
        if keep_first || net.simulate().is_ok() {
            break;
        }
    }
    net
}

fn random_networks(device: &Device, st: &mut Stats, n: usize, seed: u64, shape: Shape) {
    println!("---- {n} random networks ({shape:?}), seed {seed} ----");
    let mut rng = Rng(seed ^ (shape as u64) << 32);
    for index in 0..n {
        let net = random_net(&mut rng, index, shape);
        // one core, and a grid: rows that divide the tile rows of the batch, columns that divide every layer's tile columns
        let mt = net.batch / 32;
        let common = net.model.layers.iter().fold(0u32, |g, l| gcd(g, l.out_features / 32));
        // (WideGrid: only grids with more than 4 rows or columns, up to 8 x 8)
        let most = if shape == Shape::WideGrid { 8u32 } else { 4 };
        let grids: Vec<(u32, u32)> = (1..=most)
            .flat_map(|r| (1..=most).map(move |c| (r, c)))
            .filter(|&(r, c)| r * c > 1 && mt % r == 0 && common % c == 0 && (shape != Shape::WideGrid || r > 4 || c > 4))
            .collect();
        let desc: Vec<String> =
            net.model.layers.iter().map(|l| format!("{:?}{}{}", l.activation, if l.bias { "+b" } else { "" }, l.skip_from.map_or(String::new(), |s| format!("+s{s}")))).collect();
        println!("  #{index}: {}", desc.join(" "));
        let grid = if grids.is_empty() { String::new() } else { let (r, c) = rng.pick(&grids); format!("{r}x{c}") };
        let out = case(device, st, &net, &["1x1", &grid], Expect::Simulation);
        // the two runs end alike (the same values: the grid is not part of the statement)
        if std::mem::discriminant(&out[0]) != std::mem::discriminant(&out[1]) {
            st.findings.push(format!("random #{index} (seed {seed}): one core {:?}, grid {grid} {:?}", out[0], out[1]));
        }
    }
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}
