// tt-zkml side of the comparison with LuminAIR (../README.md): the network of ../common/net.rs on the device, the proof on the CPU.
//
//     tt-zkml-bench <f32|bf16> <batch> <dims, comma separated> [relu|softmax] [seed]
//     tt-zkml-bench <f32|bf16> <batch> @<model directory> <data directory>          a trained network, the first test batch
//     tt-zkml-bench eval <f32|bf16> <batch> <model directory> <data directory> [batches]   its accuracy on the test set
//
// ACT_BITS=10 in the environment: activations of 10 bits and a sign instead of 7 (the weights stay at 7).
// NO_PROVE=1: the forward pass and the precision only, for a network whose proof does not fit the memory.

#[path = "../../common/net.rs"]
mod net;

use std::time::Instant;
use tt_zkml::modelfile::ModelFile;
use tt_zkml::proof::{self, ModelCommitment, VerifyingKey};
use tt_zkml::witness::PublicInputs;
use tt_zkml::{device, Activation, Device, Dtype, Layer, Model};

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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(|a| a == "eval").unwrap_or(false) && args.len() >= 5 {
        return eval(&args[1..]);
    }
    if args.len() < 3 {
        eprintln!("usage: tt-zkml-bench <f32|bf16> <batch> <dims> [seed]");
        std::process::exit(2);
    }
    let dtype = if args[0] == "bf16" { Dtype::Bf16 } else { Dtype::F32 };
    let n = net::net_from_args(&args[1..]);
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

    if std::env::var("NO_PROVE").is_ok() {
        let out = trace.dequantized_output();
        let p = net::precision(&n.used(&n.reference()), &n.used(&out), n.batch);
        net::report(&system(dtype), &n, &[("setup_ms", load_ms), ("first_run_ms", first_ms), ("execute_ms", forward_ms)], &p);
        drop(model);
        drop(dev);
        return;
    }
    let t = Instant::now();
    let proof = proof::prove(&model_file, &n.input, &trace).unwrap();
    let prove_ms = net::ms(t);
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
    assert_eq!(out, proof.dequantized_output());
    let p = net::precision(&n.used(&n.reference()), &n.used(&out), n.batch);
    net::report(
        &system(dtype),
        &n,
        &[
            ("setup_ms", load_ms + commit_ms),
            ("first_run_ms", first_ms),
            ("execute_ms", forward_ms),
            ("prove_ms", prove_ms),
            ("verify_ms", verify_ms),
            ("verify_with_key_ms", verify_key_ms),
            ("proof_kib", bytes.len() as f64 / 1024.0),
        ],
        &p,
    );
    drop(model);
    drop(dev);
}
