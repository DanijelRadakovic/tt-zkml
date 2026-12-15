// LuminAIR side of the comparison with tt-zkml (../README.md): the network of ../common/net.rs as a luminal graph, proven with LuminAIR.
//
//     luminair-bench <default|matched> <batch> <dims, comma separated> [relu|softmax] [seed]
//     luminair-bench <default|matched> <batch> @<model directory> <data directory>   a trained network, the first test batch
//     luminair-bench eval <batch> <model directory> <data directory> [batches]         its accuracy on the test set
//
// `default`: LuminAIR as it is (stwo's default parameters: blow-up 2, 3 queries, 5 bits of proof of work). `matched`: the same prover and
// verifier with the parameters of tt-zkml (blow-up 4, 118 queries, 16 bits).

#[path = "../../common/net.rs"]
mod net;
mod prove_with;
mod verify_with;

use luminair::prelude::*;
use std::time::Instant;
use stwo::core::fri::FriConfig;
use stwo::core::pcs::PcsConfig;

/// The network as a compiled luminal graph, with its input and output tensors. The graph is boxed: a luminal tensor keeps the address of
/// its graph, so the graph must not move after its tensors are made.
fn graph_of(n: &net::Net) -> (Box<Graph>, GraphTensor, GraphTensor) {
    let mut cx = Box::new(Graph::new());
    let input = cx.tensor((n.batch, n.dims[0]));
    let mut h = input;
    for l in 0..n.layers() {
        let w = cx.tensor((n.dims[l], n.dims[l + 1]));
        w.set(n.weights[l].clone());
        h = h.matmul(w);
        if let Some(bias) = n.biases.get(l) {
            let b = cx.tensor(n.dims[l + 1]);
            b.set(bias.clone());
            h = h + b.expand(0, n.batch);
        }
        if l + 1 < n.layers() {
            h = h.relu();
        } else if n.softmax {
            h = h.softmax(1);
        }
    }
    let mut out = h.retrieve();
    cx.compile((GenericCompiler::default(), StwoCompiler::default()), &mut out);
    (cx, input, out)
}

/// `eval <batch> <model directory> <data directory> [batches]`: the trained network on the test set, batch after batch (execution and trace
/// in fixed point, no proof): the accuracy, and how close the outputs are to the float network. The graph is built again for every batch.
fn eval(args: &[String]) {
    let batch: usize = args[0].parse().expect("batch");
    let mut n = net::trained_net(&args[1], batch);
    let data = net::Dataset::load(&args[2], n.dims[0]);
    let batches = args.get(3).map(|b| b.parse().expect("batches")).unwrap_or(usize::MAX).min(data.batches(batch));
    let mut tally = net::Tally::default();
    let mut ms = 0.0;
    for i in 0..batches {
        let (x, y) = data.batch(i, batch);
        n.input = x.to_vec();
        let (mut cx, input, out) = graph_of(&n);
        input.set(n.input.clone());
        let mut settings = cx.gen_circuit_settings();
        let t = Instant::now();
        let _pie = cx.gen_trace(&mut settings).expect("trace");
        ms += net::ms(t);
        tally.add(&n.used(&n.reference()), &n.used(&out.data()), y);
    }
    let mut fields = tally.fields();
    fields.push(("execute_ms_per_batch", ms / batches.max(1) as f64));
    net::report_eval("LuminAIR", &args[1], &n, &fields);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(|a| a == "eval").unwrap_or(false) && args.len() >= 4 {
        return eval(&args[1..]);
    }
    if args.len() < 3 {
        eprintln!("usage: luminair-bench <default|matched> <batch> <dims> [seed]");
        std::process::exit(2);
    }
    let matched = args[0] == "matched";
    let config = if matched { PcsConfig { pow_bits: 16, fri_config: FriConfig::new(0, 2, 118) } } else { PcsConfig::default() };
    let n = net::net_from_args(&args[1..]);

    // The graph: x [batch, K0], per layer a weight [K, N], matmul, ReLU on every layer but the last (which may have a softmax: luminal's,
    // exp(x - max) / sum, which LuminAIR proves with its exp2, reciprocal, max and sum components).
    let t = Instant::now();
    let (mut cx, input, out) = graph_of(&n);
    input.set(n.input.clone());
    let mut settings = cx.gen_circuit_settings();
    let setup_ms = net::ms(t);

    // Execution and trace are one step in LuminAIR: the graph is executed on the CPU in fixed point while the trace tables are filled.
    let t = Instant::now();
    let pie = cx.gen_trace(&mut settings).expect("trace");
    let execute_ms = net::ms(t);
    let max_log = pie.metadata.execution_resources.max_log_size;

    let t = Instant::now();
    let proof = prove_with::prove(pie, settings.clone(), config).expect("prove");
    let prove_ms = net::ms(t);
    let bytes = proof.to_bincode().expect("bincode");

    let t = Instant::now();
    verify_with::verify(proof, settings, config).expect("verify");
    let verify_ms = net::ms(t);

    let got = out.data();
    let p = net::precision(&n.used(&n.reference()), &n.used(&got), n.batch);
    net::report(
        if matched { "LuminAIR matched" } else { "LuminAIR default" },
        &n,
        &[
            ("setup_ms", setup_ms),
            ("execute_ms", execute_ms),
            ("prove_ms", prove_ms),
            ("verify_ms", verify_ms),
            ("proof_kib", bytes.len() as f64 / 1024.0),
            ("max_log_rows", max_log as f64),
        ],
        &p,
    );
}
