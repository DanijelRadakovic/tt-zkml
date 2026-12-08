// tt-zkml side of the comparison with LuminAIR (../README.md): the network of ../common/net.rs on the device, the proof on the CPU.
//
//     tt-zkml-bench <f32|bf16> <batch> <dims, comma separated> [relu|softmax] [seed]

#[path = "../../common/net.rs"]
mod net;

use std::time::Instant;
use tt_zkml::modelfile::ModelFile;
use tt_zkml::proof::{self, ModelCommitment, VerifyingKey};
use tt_zkml::witness::PublicInputs;
use tt_zkml::{device, Activation, Device, Dtype, Layer, Model};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: tt-zkml-bench <f32|bf16> <batch> <dims> [seed]");
        std::process::exit(2);
    }
    let dtype = if args[0] == "bf16" { Dtype::Bf16 } else { Dtype::F32 };
    let n = net::net_from_args(&args[1..]);
    let layers: Vec<Layer> = (0..n.layers())
        .map(|l| Layer::new(n.dims[l] as u32, n.dims[l + 1] as u32, if l + 1 < n.layers() {
            Activation::Relu
        } else if n.softmax {
            Activation::Softmax
        } else {
            Activation::None
        }))
        .collect();
    let model_file = ModelFile { dtype, layers, weights: n.weights.clone() };

    device::check_abi().unwrap();
    let dev = Device::open(0).unwrap();
    let t = Instant::now();
    let mut model = Model::new(&dev, &model_file.layers, dtype).unwrap();
    model.load_parameters(&model_file.weights).unwrap();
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
    let p = net::precision(&n.reference(), &out, n.batch);
    let name = if dtype == Dtype::Bf16 { "tt-zkml bf16" } else { "tt-zkml f32" };
    net::report(
        name,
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
