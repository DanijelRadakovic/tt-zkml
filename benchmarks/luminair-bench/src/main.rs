// LuminAIR side of the comparison with tt-zkml (../README.md): the network of ../common/net.rs as a luminal graph, proven with LuminAIR.
//
//     luminair-bench <default|matched> <batch> <dims, comma separated> [relu|softmax] [seed]
//
// `default`: LuminAIR as it is (stwo's default parameters: blow-up 2, 3 queries, 5 bits of proof of work). `matched`: the same prover and
// verifier with the parameters of tt-zkml (blow-up 4, 64 queries, 16 bits).

#[path = "../../common/net.rs"]
mod net;
mod prove_with;
mod verify_with;

use luminair::prelude::*;
use std::time::Instant;
use stwo::core::fri::FriConfig;
use stwo::core::pcs::PcsConfig;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: luminair-bench <default|matched> <batch> <dims> [seed]");
        std::process::exit(2);
    }
    let matched = args[0] == "matched";
    let config = if matched { PcsConfig { pow_bits: 16, fri_config: FriConfig::new(0, 2, 64) } } else { PcsConfig::default() };
    let n = net::net_from_args(&args[1..]);

    // The graph: x [batch, K0], per layer a weight [K, N], matmul, ReLU on every layer but the last (which may have a softmax: luminal's,
    // exp(x - max) / sum, which LuminAIR proves with its exp2, reciprocal, max and sum components).
    let t = Instant::now();
    let mut cx = Graph::new();
    let input = cx.tensor((n.batch, n.dims[0]));
    let mut h = input;
    for l in 0..n.layers() {
        let w = cx.tensor((n.dims[l], n.dims[l + 1]));
        w.set(n.weights[l].clone());
        h = h.matmul(w);
        if l + 1 < n.layers() {
            h = h.relu();
        } else if n.softmax {
            h = h.softmax(1);
        }
    }
    let mut out = h.retrieve();
    cx.compile((GenericCompiler::default(), StwoCompiler::default()), &mut out);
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
    let p = net::precision(&n.reference(), &got, n.batch);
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
