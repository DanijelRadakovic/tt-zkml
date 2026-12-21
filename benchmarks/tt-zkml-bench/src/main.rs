// tt-zkml side of the comparison with LuminAIR (../README.md): the network of ../common/net.rs on the device, the proof on the CPU.
//
//     tt-zkml-bench <f32|bf16> <batch> <dims, comma separated> [relu|softmax] [seed]
//     tt-zkml-bench <f32|bf16> <batch> @<model directory> <data directory>          a trained network, the first test batch
//     tt-zkml-bench eval <f32|bf16> <batch> <model directory> <data directory> [batches]   its accuracy on the test set
//     tt-zkml-bench cnn-accuracy <model> <directory> [images]         its accuracy with trained weights on a labelled test set
//                                                                      (the directory: cnn/trained.py)
//     tt-zkml-bench cnn <model> [images]                              a network of convolutions, all the way: CPU, card, proof,
//                                                                      verification (src/cnn.rs, ../cnn/)
//     tt-zkml-bench resnet50 [side] [images]                          ResNet-50 the same way (default side 224)
//     tt-zkml-bench vgg <cifar|imagenet> [images]                     VGG16 on the CPU (AVX-512 VNNI, src/vgg.rs) and on the device
//     tt-zkml-bench vnni <f32|bf16> <batch> <dims or @model ...>      the forward pass on the CPU (AVX-512 VNNI, src/cpu.rs) and on the
//                                                                      device: the same integers, compared; no proof
//
// ACT_BITS=10 in the environment: activations of 10 bits and a sign instead of 7 (the weights stay at 7).
// NO_PROVE=1: the forward pass and the precision only, for a network whose proof does not fit the memory.
// DUMP_NET=<directory>: also write the network (without padding), its input and the float reference there, for float_vs_zk/ttnn_float.py.
// POWER_SECS=<seconds>: also run the forward pass in a loop for that long and sample the power of the cards (float_vs_zk/README.md);
//     the CPU time of the loop and of the proof is reported too.

#[path = "../../common/net.rs"]
mod net;
mod cnn;
mod cpu;
mod vgg;

use std::time::Instant;
use tt_zkml::modelfile::ModelFile;
use tt_zkml::proof::{self, ModelCommitment, VerifyingKey};
use tt_zkml::witness::PublicInputs;
use tt_zkml::{device, Activation, Device, Dtype, Layer, Model};

/// The power sensors of the cards (hwmon devices named `blackhole`, microwatts, a resolution of 1 W), in the order of their names.
fn power_sensors() -> Vec<std::path::PathBuf> {
    let mut v: Vec<_> = std::fs::read_dir("/sys/class/hwmon")
        .map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).collect::<Vec<_>>())
        .unwrap_or_default()
        .into_iter()
        .filter(|p| std::fs::read_to_string(p.join("name")).map(|n| n.trim() == "blackhole").unwrap_or(false))
        .map(|p| p.join("power1_input"))
        .collect();
    v.sort();
    v
}

/// Samples every sensor every 50 ms until `stop` is set: the mean of each, in watts.
fn sample_power(stop: std::sync::Arc<std::sync::atomic::AtomicBool>) -> std::thread::JoinHandle<Vec<f64>> {
    std::thread::spawn(move || {
        let sensors = power_sensors();
        let (mut sum, mut n) = (vec![0f64; sensors.len()], 0u32);
        loop {
            for (s, p) in sum.iter_mut().zip(&sensors) {
                *s += std::fs::read_to_string(p).ok().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(0.0) / 1e6;
            }
            n += 1;
            if stop.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        sum.iter().map(|s| s / n as f64).collect()
    })
}

/// `f` while the power is sampled: its result and the mean of every sensor.
pub(crate) fn with_power<T>(f: impl FnOnce() -> T) -> (T, Vec<f64>) {
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let h = sample_power(stop.clone());
    let r = f();
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    (r, h.join().unwrap())
}

/// The CPU time of this process so far, of all its threads, in ms (user and system, from /proc: clock ticks of 10 ms).
pub(crate) fn cpu_ms() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let f: Vec<&str> = stat.rsplit(')').next().unwrap_or("").split_whitespace().collect();
    let t = |i: usize| f.get(i).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
    (t(11) + t(12)) * 10.0
}

pub(crate) fn watts(v: &[f64]) -> String {
    v.iter().map(|w| format!("{w:.2}")).collect::<Vec<_>>().join("/")
}

/// `DUMP_NET`: the network as `net::trained_net` reads it, with `input.f32`, `reference.f64` (the outputs that count) and the batch.
fn dump_net(dir: &str, n: &net::Net) {
    let dir = std::path::Path::new(dir);
    std::fs::create_dir_all(dir).unwrap();
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let dims = n.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
    let meta = format!("dims {dims}\nlast {}\noutputs {}\nbatch {}\n", if n.softmax { "softmax" } else { "none" }, n.outputs, n.batch);
    std::fs::write(dir.join("meta.txt"), meta).unwrap();
    for (l, w) in n.weights.iter().enumerate() {
        std::fs::write(dir.join(format!("w{l}.f32")), f32s(w)).unwrap();
    }
    for (l, b) in n.biases.iter().enumerate() {
        std::fs::write(dir.join(format!("b{l}.f32")), f32s(b)).unwrap();
    }
    std::fs::write(dir.join("input.f32"), f32s(&n.input)).unwrap();
    std::fs::write(dir.join("reference.f64"), n.used(&n.reference()).iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}

fn layers_of(n: &net::Net) -> Vec<Layer> {
    (0..n.layers())
        .map(|l| {
            let act = if l + 1 < n.layers() {
                Activation::Relu
            } else if n.softmax {
                Activation::Softmax
            } else {
                Activation::None
            };
            let layer = Layer::new(n.dims[l] as u32, n.dims[l + 1] as u32, act);
            if n.has_bias() {
                layer.with_bias()
            } else {
                layer
            }
        })
        .collect()
}

fn activation_bits() -> u32 {
    std::env::var("ACT_BITS").ok().map(|b| b.parse().expect("ACT_BITS")).unwrap_or(7)
}

fn system(dtype: Dtype) -> String {
    let d = if dtype == Dtype::Bf16 { "tt-zkml bf16" } else { "tt-zkml f32" };
    if activation_bits() == 7 {
        d.to_string()
    } else {
        format!("{d} {} bits", activation_bits())
    }
}

/// `eval <f32|bf16> <batch> <model directory> <data directory> [batches]`: the trained network on the test set, batch after batch on the
/// device (no proof): the accuracy, and how close the outputs are to the float network.
fn eval(args: &[String]) {
    let dtype = if args[0] == "bf16" { Dtype::Bf16 } else { Dtype::F32 };
    let batch: usize = args[1].parse().expect("batch");
    let mut n = net::trained_net(&args[2], batch);
    let data = net::Dataset::load(&args[3], n.dims[0]);
    let batches = args.get(4).map(|b| b.parse().expect("batches")).unwrap_or(usize::MAX).min(data.batches(batch));
    device::check_abi().unwrap();
    let dev = Device::open(0).unwrap();
    let mut model = Model::with_activation_bits(&dev, &layers_of(&n), dtype, activation_bits()).unwrap();
    model.load_parameters_with(&n.weights, &n.biases).unwrap();
    let mut tally = net::Tally::default();
    let mut device_ms = 0.0;
    for i in 0..batches {
        let (x, y) = data.batch(i, batch);
        n.input = x.to_vec();
        let t = Instant::now();
        let trace = model.forward(x, batch as u32).unwrap();
        if i > 0 {
            device_ms += net::ms(t); // (the first call compiles the kernels)
        }
        tally.add(&n.used(&n.reference()), &n.used(&trace.dequantized_output()), y);
    }
    let mut fields = tally.fields();
    fields.push(("execute_ms_per_batch", device_ms / (batches.max(2) - 1) as f64));
    net::report_eval(&system(dtype), &args[2], &n, &fields);
    drop(model);
    drop(dev);
}

/// `vnni <f32|bf16> <batch> <dims or @model ...>`: the forward pass of the quantized network on the CPU with 1 thread and with all
/// of them, then on the device, each in a loop of `POWER_SECS` seconds (3 by default). The integers of the two are compared.
fn vnni(args: &[String]) {
    let dtype = if args[0] == "bf16" { Dtype::Bf16 } else { Dtype::F32 };
    let n = net::net_from_args(&args[1..]);
    let layers = layers_of(&n);
    let bits = activation_bits();
    let secs: f64 = std::env::var("POWER_SECS").ok().map(|s| s.parse().expect("POWER_SECS")).unwrap_or(3.0);
    let reference = n.used(&n.reference());
    let acts: Vec<Activation> = layers.iter().map(|l| l.activation).collect();
    let t = Instant::now();
    let model = cpu::CpuModel::load(&n.dims, &acts, &n.weights, &n.biases, dtype, bits);
    let load_ms = net::ms(t);
    let all = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1);
    let mut run = None;
    for threads in [1, all] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        for _ in 0..3 {
            run = Some(model.forward(n.batch, &n.input, &pool));
        }
        let (c0, t, mut count) = (cpu_ms(), Instant::now(), 0u32);
        while t.elapsed().as_secs_f64() < secs {
            run = Some(model.forward(n.batch, &n.input, &pool));
            count += 1;
        }
        let (loop_ms, loop_cpu) = (net::ms(t) / count as f64, (cpu_ms() - c0) / count as f64);
        let p = net::precision(&reference, &n.used(&run.as_ref().unwrap().floats()), n.batch);
        net::report(&format!("CPU VNNI {threads}"), &n, &[("threads", threads as f64), ("setup_ms", load_ms), ("loop_execute_ms", loop_ms), ("loop_cpu_ms", loop_cpu)], &p);
    }
    let run = run.unwrap();

    device::check_abi().unwrap();
    let dev = Device::open(0).unwrap();
    let result = Model::with_activation_bits(&dev, &layers, dtype, bits).and_then(|mut model| {
        model.load_parameters_with(&n.weights, &n.biases)?;
        let mut trace = model.forward(&n.input, n.batch as u32)?;
        let ((), idle) = with_power(|| std::thread::sleep(std::time::Duration::from_secs_f64(3.0)));
        let c0 = cpu_ms();
        let ((count, loop_ms, loop_cpu), busy) = with_power(|| {
            let (t, mut count) = (Instant::now(), 0u32);
            while t.elapsed().as_secs_f64() < secs {
                trace = model.forward(&n.input, n.batch as u32).unwrap();
                count += 1;
            }
            (count, net::ms(t), cpu_ms() - c0)
        });
        Ok((trace, loop_ms / count as f64, loop_cpu / count as f64, idle, busy))
    });
    match result {
        Ok((trace, loop_ms, loop_cpu, idle, busy)) => {
            // the same integers: the scalers, the accumulators of every layer, the output
            let same = trace.scaler_x == 2f32.powi(run.specs[0].kx)
                && trace.layers.iter().zip(&run.specs).all(|(lt, s)| lt.scaler_w == 2f32.powi(s.kw) && lt.scaler_out == 2f32.powi(s.ko))
                && trace.layers.iter().zip(&run.acc).all(|(lt, a)| &lt.acc_values() == a)
                && trace.output_values() == run.out
                && trace.output_exponent as i64 == run.exponent;
            let p = net::precision(&reference, &n.used(&trace.dequantized_output()), n.batch);
            println!("power idle_w {}", watts(&idle));
            println!("power execute_w {}", watts(&busy));
            net::report(&system(dtype), &n, &[("loop_execute_ms", loop_ms), ("loop_cpu_ms", loop_cpu), ("same_integers", same as u32 as f64)], &p);
        }
        Err(e) => {
            // (the line of the message that says why, not the place of the assertion)
            let text = e.to_string();
            let why = text.lines().find(|l| l.contains("need") || l.contains("not supported")).or(text.lines().next()).unwrap_or("").trim().replace('"', "");
            println!("device_failed {}", why.chars().take(200).collect::<String>())
        }
    }
    drop(dev);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(|a| a == "cnn-accuracy").unwrap_or(false) {
        return cnn::accuracy(&args[1..]);
    }
    if args.first().map(|a| a == "cnn").unwrap_or(false) {
        return cnn::main(&args[1..]);
    }
    if args.first().map(|a| a == "resnet50").unwrap_or(false) {
        return vgg::main_resnet(&args[1..]);
    }
    if args.first().map(|a| a == "vgg").unwrap_or(false) {
        return vgg::main(&args[1..]);
    }
    if args.first().map(|a| a == "vnni").unwrap_or(false) && args.len() >= 4 {
        return vnni(&args[1..]);
    }
    if args.first().map(|a| a == "eval").unwrap_or(false) && args.len() >= 5 {
        return eval(&args[1..]);
    }
    if args.len() < 3 {
        eprintln!("usage: tt-zkml-bench <f32|bf16> <batch> <dims> [seed]");
        std::process::exit(2);
    }
    let dtype = if args[0] == "bf16" { Dtype::Bf16 } else { Dtype::F32 };
    let n = net::net_from_args(&args[1..]);
    if let Ok(dir) = std::env::var("DUMP_NET") {
        // (a generated network: without the padding that only tt-zkml needs)
        let plain: Vec<String> = args[1..].iter().enumerate().map(|(i, a)| if i == 2 { a.split('+').filter(|p| !p.starts_with("pad")).collect::<Vec<_>>().join("+") } else { a.clone() }).collect();
        dump_net(&dir, &net::net_from_args(&plain));
    }
    let layers = layers_of(&n);
    let model_file = ModelFile { dtype, layers, weights: n.weights.clone(), activation_bits: activation_bits(), biases: n.biases.clone() };

    device::check_abi().unwrap();
    let dev = Device::open(0).unwrap();
    let t = Instant::now();
    let mut model = Model::with_activation_bits(&dev, &model_file.layers, dtype, activation_bits()).unwrap();
    model.load_parameters_with(&model_file.weights, &model_file.biases).unwrap();
    let load_ms = net::ms(t);

    // The forward pass with the execution trace read back (what the prover needs): the first call compiles the kernels, then the median of 5.
    let t = Instant::now();
    let mut trace = model.forward(&n.input, n.batch as u32).unwrap();
    let first_ms = net::ms(t);
    let mut runs = Vec::new();
    for _ in 0..5 {
        let t = Instant::now();
        trace = model.forward(&n.input, n.batch as u32).unwrap();
        runs.push(net::ms(t));
    }
    runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let forward_ms = runs[runs.len() / 2];
    // The power: the cards at rest (the device open, nothing running), then the forward pass in a loop.
    let mut power: Vec<(&str, String)> = Vec::new();
    let mut extra: Vec<(&str, f64)> = Vec::new();
    let power_secs: f64 = std::env::var("POWER_SECS").ok().map(|s| s.parse().expect("POWER_SECS")).unwrap_or(0.0);
    if power_secs > 0.0 {
        let ((), idle) = with_power(|| std::thread::sleep(std::time::Duration::from_secs_f64(3.0)));
        let c0 = cpu_ms();
        let ((count, loop_ms, loop_cpu), busy) = with_power(|| {
            let (t, mut count) = (Instant::now(), 0u32);
            while t.elapsed().as_secs_f64() < power_secs {
                trace = model.forward(&n.input, n.batch as u32).unwrap();
                count += 1;
            }
            (count, net::ms(t), cpu_ms() - c0)
        });
        extra.push(("loop_execute_ms", loop_ms / count as f64));
        extra.push(("loop_cpu_ms", loop_cpu / count as f64));
        power.push(("idle_w", watts(&idle)));
        power.push(("execute_w", watts(&busy)));
    }

    if std::env::var("NO_PROVE").is_ok() {
        let out = trace.dequantized_output();
        let p = net::precision(&n.used(&n.reference()), &n.used(&out), n.batch);
        let mut fields = vec![("setup_ms", load_ms), ("first_run_ms", first_ms), ("execute_ms", forward_ms)];
        fields.extend(extra);
        power.iter().for_each(|(k, v)| println!("power {k} {v}"));
        net::report(&system(dtype), &n, &fields, &p);
        drop(model);
        drop(dev);
        return;
    }
    let c0 = cpu_ms();
    // (the time inside: the sampling thread ends up to 50 ms after the proof)
    let ((proof, prove_ms), prove_w) = with_power(|| {
        let t = Instant::now();
        let proof = proof::prove(&model_file, &n.input, &trace).unwrap();
        (proof, net::ms(t))
    });
    if power_secs > 0.0 {
        extra.push(("prove_cpu_ms", cpu_ms() - c0));
        power.push(("prove_w", watts(&prove_w)));
    }
    let bytes = proof.to_bytes();

    // The verifier's side: the commitment of the model (once per model), a key (once per model and batch size), then a verification.
    let t = Instant::now();
    let commitment = ModelCommitment::new(&model_file).unwrap();
    let commit_ms = net::ms(t);
    let t = Instant::now();
    proof::verify(&proof, &PublicInputs { model: commitment.clone(), input: n.input.clone() }).unwrap();
    let verify_ms = net::ms(t);
    let key = VerifyingKey::new(&commitment, n.batch).unwrap();
    let t = Instant::now();
    proof::verify_with_key(&proof, &key, &n.input).unwrap();
    let verify_key_ms = net::ms(t);

    let out = trace.dequantized_output();
    assert_eq!(out, proof.output);
    let p = net::precision(&n.used(&n.reference()), &n.used(&out), n.batch);
    let mut fields = vec![
        ("setup_ms", load_ms + commit_ms),
        ("first_run_ms", first_ms),
        ("execute_ms", forward_ms),
        ("prove_ms", prove_ms),
        ("verify_ms", verify_ms),
        ("verify_with_key_ms", verify_key_ms),
        ("proof_kib", bytes.len() as f64 / 1024.0),
    ];
    fields.extend(extra);
    power.iter().for_each(|(k, v)| println!("power {k} {v}"));
    net::report(&system(dtype), &n, &fields, &p);
    drop(model);
    drop(dev);
}
