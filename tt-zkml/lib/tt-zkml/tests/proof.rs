// The whole path on a device: create a network, run it on the device, rebuild the witness from the device trace, generate the proof and verify it; then
// forged traces, forged inputs and forged proofs, which must all be refused.
//
// A test program without the libtest harness (`harness = false` in Cargo.toml): the device context of tt-metal is thread-affine, so everything runs on the
// main thread, and the device is opened once.
use stwo::core::fields::qm31::SecureField;
use tt_zkml::modelfile::ModelFile;
use tt_zkml::proof::{self, Proof};
use tt_zkml::witness::{effective, PublicInputs};
use tt_zkml::{device, Activation, Device, Dtype, Layer, Model, Trace};

fn main() {
    let device = Device::open(0).unwrap();
    for dtype in [Dtype::F32, Dtype::Bf16] {
        let net = Network::new(dtype, &[64, 128, 64, 32], 32, 7);
        let (trace, proof) = honest_proof(&device, &net);
        forged_traces(&net, &trace);
        forged_proofs(&net, &proof);
        println!("{dtype:?}: ok");
    }
    // a network whose first layer has no ReLU, and a single layer
    for dims in [vec![32, 64], vec![64, 32, 32]] {
        let net = Network::new(Dtype::Bf16, &dims, 32, 11);
        honest_proof(&device, &net);
    }
    // The table activations: every one of them, on networks of several depths and widths (the activation on every layer, so also on the output
    // of the network), in both float formats; then all of them in one network. The device's output must be the CPU's (the witness is rebuilt from
    // the trace and compared), the proof must verify against the commitment of this model, and forged traces and proofs must be refused.
    use Activation::*;
    for act in [Sigmoid, Tanh, Swish, Gelu, LeakyRelu(0.1), Relu6] {
        for (dims, batch, dtype) in [(vec![32, 32], 32, Dtype::F32), (vec![64, 128, 32], 32, Dtype::Bf16), (vec![96, 64, 160, 32], 64, Dtype::F32)] {
            let net = Network::with_activations(dtype, &dims, &vec![act; dims.len() - 1], batch, 21);
            let (trace, proof) = honest_proof(&device, &net);
            if dims.len() == 3 {
                forged_traces(&net, &trace);
                forged_proofs(&net, &proof);
                forged_activations(&net, &proof);
            }
            println!("{act:?} {dims:?} batch {batch} {dtype:?}: ok");
        }
    }
    let net = Network::with_activations(Dtype::Bf16, &[64, 96, 32, 128, 64, 32, 32], &[Relu, Sigmoid, Swish, LeakyRelu(0.2), Tanh, Gelu], 32, 23);
    let (trace, proof) = honest_proof(&device, &net);
    forged_traces(&net, &trace);
    forged_activations(&net, &proof);
    println!("mixed activations: ok");
    // 10-bit activations (weights of 7 bits; ReLU and no activation): the device's run is proven and verified, in both float formats and on
    // several shapes, the forgeries are refused, and a proof is of its width: it does not verify against the commitment of the 7-bit model.
    for (dims, batch, dtype, seed) in
        [(vec![64, 128, 64, 32], 32, Dtype::F32, 51), (vec![32, 96, 32], 64, Dtype::Bf16, 52), (vec![32, 64], 32, Dtype::F32, 53), (vec![2048, 32, 32], 32, Dtype::Bf16, 54)]
    {
        let net = Network::new(dtype, &dims, batch, seed).wide();
        let (trace, proof) = honest_proof(&device, &net);
        assert!(trace.output_values().iter().any(|v| v.abs() > 127), "the outputs use more than 7 bits");
        forged_traces(&net, &trace);
        if dims.len() == 4 {
            forged_proofs(&net, &proof);
        }
        let mut narrow = Network::new(dtype, &dims, batch, seed);
        narrow.input = net.input.clone();
        assert!(proof::verify(&proof, &narrow.public()).is_err(), "a 10-bit proof verifies against the 7-bit model");
        let (_, narrow_proof) = honest_proof(&device, &narrow);
        assert!(proof::verify(&narrow_proof, &net.public()).is_err(), "a 7-bit proof verifies against the 10-bit model");
        println!("10-bit activations {dims:?} batch {batch} {dtype:?}: ok ({} proof bytes, 7 bits: {})", proof.bytes.len(), narrow_proof.bytes.len());
    }
    // a deep one
    let dims: Vec<u32> = (0..=48).map(|l| if l % 2 == 0 { 32 } else { 64 }).collect();
    honest_proof_of(&device, &Network::new(Dtype::F32, &dims, 32, 55).wide(), false);
    println!("10-bit activations, 48 layers: ok");
    // every table activation and the softmax with 10-bit activations, on one core and (the larger ones) on the grid the device chooses
    for (dims, acts, batch, dtype, seed) in [
        (vec![32, 64, 32], vec![Gelu, None], 32, Dtype::F32, 56),
        (vec![64, 96, 32, 64], vec![Sigmoid, Tanh, Swish], 32, Dtype::Bf16, 57),
        (vec![32, 64, 64], vec![LeakyRelu(0.2), Softmax], 32, Dtype::F32, 58),
        (vec![64, 64, 32, 96, 32], vec![Softmax, Relu, Gelu, Softmax], 64, Dtype::Bf16, 59),
        (vec![256, 256, 256, 128], vec![Gelu, Gelu, Softmax], 128, Dtype::F32, 60),
    ] {
        let net = Network::with_activations(dtype, &dims, &acts, batch, seed).wide();
        let (trace, proof) = honest_proof(&device, &net);
        if acts.last() == Some(&Softmax) {
            assert_eq!(trace.output_exponent, 10, "a softmax output is in units of 1/1024");
        }
        forged_traces(&net, &trace);
        if dims.len() == 3 {
            forged_proofs(&net, &proof);
            forged_activations(&net, &proof);
        }
        println!("10-bit activations {acts:?} {dims:?} batch {batch} {dtype:?}: ok ({} proof bytes)", proof.bytes.len());
    }
    // Bias and skip connections: residual networks run on the device (one core, and a grid where the operation chooses one), proven and
    // verified, with 7 and with 10 bits; the dequantized output is the float network's; forgeries are refused; and the proof is of the
    // model with its biases and its connections, not of the plain one.
    {
        let no = Option::None;
        let cases: Vec<(Vec<u32>, Vec<Activation>, Vec<bool>, Vec<Option<i32>>, u32, Dtype, u64)> = vec![
            (vec![32, 64, 32], vec![Relu, None], vec![true, true], vec![no, no], 32, Dtype::F32, 71),
            (vec![64, 64, 64, 64, 64, 64, 32], vec![Relu, Relu, Relu, Relu, Relu, None], vec![true; 6], vec![no, no, Some(0), no, Some(2), no], 32, Dtype::Bf16, 72),
            (vec![64, 64, 64, 128, 64, 32], vec![None, None, Gelu, None, Softmax], vec![true, false, true, true, true], vec![no, Some(-1), no, Some(1), no], 32, Dtype::F32, 73),
            (vec![256, 256, 256, 256, 256, 128], vec![Relu, Relu, Relu, Relu, None], vec![true; 5], vec![Some(-1), no, Some(0), no, no], 128, Dtype::F32, 74),
        ];
        for (dims, acts, bias, skips, batch, dtype, seed) in cases {
            for bits in [7u32, 10] {
                let mut net = Network::with_activations(dtype, &dims, &acts, batch, seed).with_bias_and_skips(&bias, &skips, seed);
                if bits == 10 {
                    net = net.wide();
                }
                // (weights of at most 1/4: the sums of a residual chain stay in a range where the float comparison is meaningful)
                net.model.weights.iter_mut().flatten().for_each(|v| *v *= 0.25);
                let (trace, proof) = honest_proof(&device, &net);
                forged_traces(&net, &trace);
                if dims.len() == 3 {
                    forged_proofs(&net, &proof);
                }
                // not a proof of the same weights without the biases and the connections
                let mut plain = net.model.clone();
                plain.layers.iter_mut().for_each(|l| (l.bias, l.skip_from) = (false, no));
                plain.biases = Vec::new();
                assert!(proof::verify(&proof, &PublicInputs::new(&plain, &net.input).unwrap()).is_err(), "the proof verifies against the model without bias and skips");
                // nor of another bias
                let mut other = net.model.clone();
                let l = bias.iter().position(|b| *b).unwrap();
                other.biases[l][0] += 0.5;
                assert!(proof::verify(&proof, &PublicInputs::new(&other, &net.input).unwrap()).is_err(), "the proof verifies against another bias");
                assert!(proof::prove(&other, &net.input, &trace).is_err(), "a proof was generated for another bias");
                println!("bias and skip connections {dims:?} batch {batch} {dtype:?} {bits} bits: ok ({} proof bytes)", proof.bytes.len());
            }
        }
    }
    // An all-zero input in front of a bias or a skip connection (a batch of blank inputs). The scaler of an all-zero tensor is the mark
    // 2^127; in the chain of exponents an all-zero tensor of activations counts as the exponent the layer that reads it gives it (the
    // bits of the activations, or the largest below them at which the layer's bias fits: `zero_input_exponent`): on the device (where
    // the bias is quantized and the skip connection shifted; the host hands it the exponent), in the host's checks of the run, and in
    // the proof. They must agree, or the run is refused or the witness does not match the trace. Also the layers that are all zero
    // because their input is (their `ko` is the mark as well). And with LARGE biases (times 4000, times 10^6), which do not fit at the
    // bits of the activations: the blank batch then has a lower exponent, and is proven like any other.
    {
        let no = Option::None;
        let cases: Vec<(Vec<u32>, Vec<Activation>, Vec<bool>, Vec<Option<i32>>, u32, Dtype, u64)> = vec![
            (vec![64, 64, 32], vec![Relu, None], vec![true, true], vec![no, no], 32, Dtype::F32, 81),
            (vec![64, 64, 64, 32], vec![Relu, None, None], vec![false, false, true], vec![no, no, no], 32, Dtype::Bf16, 82),
            (vec![64, 64, 64, 64], vec![Relu, Relu, None], vec![false; 3], vec![no, no, Some(0)], 32, Dtype::F32, 83),
            (vec![64, 64, 64, 64], vec![Relu, Relu, None], vec![false; 3], vec![Some(-1), no, no], 32, Dtype::F32, 84),
            (vec![64, 64, 64, 64, 64], vec![Gelu, None, Tanh, Softmax], vec![true, false, true, true], vec![no, Some(-1), Some(1), no], 32, Dtype::F32, 85),
            (vec![128, 128, 128, 128], vec![Relu, Relu, None], vec![true; 3], vec![no, no, Some(0)], 128, Dtype::F32, 86),
        ];
        for (dims, acts, bias, skips, batch, dtype, seed) in cases {
          for scale in [1.0f32, 4000.0, 1.0e6] {
            // (the large biases only without skip connections: with them the shifts of the connections leave their range)
            if scale != 1.0 && skips.iter().any(|s| s.is_some()) {
                continue;
            }
            for bits in [7u32, 10] {
                let mut net = Network::with_activations(dtype, &dims, &acts, batch, seed).with_bias_and_skips(&bias, &skips, seed);
                if bits == 10 {
                    net = net.wide();
                }
                net.model.biases.iter_mut().for_each(|b| b.iter_mut().for_each(|v| *v *= scale));
                net.input.iter_mut().for_each(|v| *v = 0.0);
                let (trace, proof) = honest_proof_of(&device, &net, false);
                assert_eq!(proof.specs[0].kx, 127, "the input is all zero: its scaler is the mark");
                // the exponent of the blank tensor the first layer with a bias reads: the bits, or lower for a bias that needs it
                let first = bias.iter().position(|b| *b);
                if let Some(l) = first {
                    assert_eq!(proof.specs[l].zin < bits as i32, scale != 1.0, "{dims:?} {bits} bits, biases x {scale}: zin {}", proof.specs[l].zin);
                    assert_eq!(PublicInputs::new(&net.model, &net.input).unwrap().model.zero_exponent(l), proof.specs[l].zin);
                }
                // the exponent of the output: the host's chain is the proof's
                assert_eq!(trace.output_exponent as i64, tt_zkml::air::spec::exponents(&proof.specs).last().unwrap().1);
                // without a bias everything stays zero; with one the output is not zero (a softmax output never is)
                let nonzero = proof.output.iter().any(|&v| v != 0.0);
                assert_eq!(nonzero, bias.iter().any(|b| *b) || acts.last() == Some(&Softmax), "{dims:?} {bits} bits: output {:?}", &proof.output[..8]);
                // (not `forged_traces`: with a zero input another weight of the first layer gives the same accumulators, so a proof for
                // that model is a proof of a true statement. What must fail: a trace with another accumulator, and another bias.)
                let mut forged = trace.clone();
                let last = forged.layers.len() - 1;
                forged.layers[last].acc[0] ^= 1;
                assert!(proof::prove(&net.model, &net.input, &forged).is_err(), "a proof was generated for another accumulator");
                if let Some(l) = bias.iter().position(|b| *b) {
                    let mut other = net.model.clone();
                    // (in proportion to the biases: half a unit is nothing to a bf16 float of thousands)
                    other.biases[l][0] += 0.5 * scale;
                    assert!(proof::verify(&proof, &PublicInputs::new(&other, &net.input).unwrap()).is_err(), "the proof verifies against another bias");
                    assert!(proof::prove(&other, &net.input, &trace).is_err(), "a proof was generated for another bias");
                }
                // and it is not a proof for an input that is not zero
                let mut other_input = net.input.clone();
                other_input[0] = 1.0;
                assert!(proof::verify(&proof, &PublicInputs::new(&net.model, &other_input).unwrap()).is_err(), "the proof verifies for another input");
                if dims.len() == 3 {
                    forged_proofs(&net, &proof);
                }
                println!("all-zero input, bias {bias:?} x {scale}, skips {skips:?} {dims:?} batch {batch} {dtype:?} {bits} bits: ok");
            }
          }
        }
    }
    // The exponent of a blank tensor depends on the exponent of the layer's weights AS THE DEVICE HAS THEM: in a bf16 model the largest
    // weight here, 0.9921975, is 0.9921875 on the device, and that moves the exponent of the weights from 6 to 7 (127 / 128 is the
    // largest value that still has 7). With a large bias the exponent of the blank input is then one lower than the float as given
    // would say: the host has to compute it from the rounded weights, or the device quantizes the bias one bit too finely.
    {
        let mut net = Network::with_activations(Dtype::Bf16, &[64, 64, 32], &[Relu, None], 32, 87).with_bias_and_skips(&[true, true], &[Option::None, Option::None], 87);
        let top = net.model.weights[0].iter().fold(0.0f32, |a, v| a.max(v.abs()));
        net.model.weights[0].iter_mut().for_each(|v| *v *= 0.5 / top);
        net.model.weights[0][0] = 0.9921975;
        net.model.biases.iter_mut().for_each(|b| b.iter_mut().for_each(|v| *v *= 4000.0));
        net.input.iter_mut().for_each(|v| *v = 0.0);
        assert_eq!(tt_zkml::air::spec::pot_exponent(0.9921975), 6, "the weight as given");
        let (_, proof) = honest_proof_of(&device, &net, false);
        assert_eq!((proof.specs[0].kx, proof.specs[0].kw), (127, 7), "the weight as the device has it");
        let as_given = tt_zkml::air::spec::zero_input_exponent(&tt_zkml::witness::effective(&net.model.biases[0], Dtype::Bf16), 6, 7);
        assert_eq!(proof.specs[0].zin + 1, as_given, "the exponent of the blank input follows the rounded weights");
        println!("all-zero input, bf16 weights at the boundary of their exponent: ok");
    }
    // All-zero WEIGHTS of a layer with a bias (the mark of the weights; the input is not zero): the output of the layer is its bias at the
    // exponent of its input, which the device, the host and the proof must chain alike. Also behind a skip connection, and on a batch
    // and width for which the operation uses a grid of cores.
    {
        let no = Option::None;
        let cases: Vec<(Vec<u32>, Vec<Activation>, Vec<bool>, Vec<Option<i32>>, usize, u32, u64)> = vec![
            (vec![64, 64, 32], vec![Relu, None], vec![true, true], vec![no, no], 0, 32, 91),
            (vec![64, 64, 64, 32], vec![Relu, None, None], vec![true, true, true], vec![no, no, no], 1, 32, 92),
            (vec![64, 64, 64, 64], vec![Relu, Relu, None], vec![false, true, false], vec![no, Some(0), no], 1, 32, 93),
            (vec![64, 64, 64, 64], vec![None, Gelu, Softmax], vec![true, true, true], vec![no, no, no], 0, 32, 94),
            (vec![128, 128, 128, 128], vec![Relu, Relu, None], vec![true; 3], vec![no, Some(0), no], 1, 128, 95),
        ];
        for (dims, acts, bias, skips, zeroed, batch, seed) in cases {
            for bits in [7u32, 10] {
                let mut net = Network::with_activations(Dtype::F32, &dims, &acts, batch, seed).with_bias_and_skips(&bias, &skips, seed);
                if bits == 10 {
                    net = net.wide();
                }
                net.model.weights.iter_mut().flatten().for_each(|v| *v *= 0.25);
                net.model.weights[zeroed].iter_mut().for_each(|v| *v = 0.0);
                let (trace, proof) = honest_proof_of(&device, &net, false);
                assert_eq!(proof.specs[zeroed].kw, 127, "the weights of layer {zeroed} are all zero: their scaler is the mark");
                assert_eq!(trace.output_exponent as i64, tt_zkml::air::spec::exponents(&proof.specs).last().unwrap().1);
                assert!(proof.output.iter().any(|&v| v != 0.0));
                let mut other = net.model.clone();
                other.biases[zeroed][0] += 0.5;
                assert!(proof::verify(&proof, &PublicInputs::new(&other, &net.input).unwrap()).is_err(), "the proof verifies against another bias");
                assert!(proof::prove(&other, &net.input, &trace).is_err(), "a proof was generated for another bias");
                println!("all-zero weights of layer {zeroed}, bias {bias:?}, skips {skips:?} {dims:?} batch {batch} {bits} bits: ok");
            }
        }
    }
    // A skip connection whose source is FINER than the accumulator (a negative shift: large weights make the accumulator coarse): the
    // device adds the rounded activations, RNE(a / 2^s), and the proof is of that rounding. The same run was refused until round 13.
    // Weights scaled so that the shift is about -1, -3, -7 and far below -11 (where everything rounds to 0); the input of the network
    // and an earlier layer as the source; with a bias; on a batch and width for which the operation uses a grid.
    {
        let no = Option::None;
        let cases: Vec<(Vec<u32>, Vec<Activation>, Vec<bool>, Vec<Option<i32>>, Vec<f32>, u32, Dtype, u64)> = vec![
            (vec![64, 64], vec![None], vec![false], vec![Some(-1)], vec![256.0], 32, Dtype::F32, 101),
            (vec![64, 64], vec![Relu], vec![true], vec![Some(-1)], vec![1024.0], 32, Dtype::F32, 102),
            (vec![64, 64], vec![None], vec![true], vec![Some(-1)], vec![16384.0], 32, Dtype::Bf16, 103),
            (vec![64, 64], vec![None], vec![false], vec![Some(-1)], vec![4194304.0], 32, Dtype::F32, 104),
            (vec![64, 64, 64, 64], vec![Relu, Relu, None], vec![true, false, true], vec![no, no, Some(0)], vec![1.0, 1.0, 2048.0], 32, Dtype::F32, 105),
            (vec![64, 64, 64, 32], vec![None, Gelu, Softmax], vec![true, true, true], vec![Some(-1), no, no], vec![512.0, 1.0, 1.0], 32, Dtype::F32, 106),
            (vec![128, 128, 128], vec![Relu, None], vec![true, true], vec![Some(-1), Some(0)], vec![1024.0, 4096.0], 128, Dtype::F32, 107),
        ];
        for (dims, acts, bias, skips, scale, batch, dtype, seed) in cases {
            for bits in [7u32, 10] {
                let mut net = Network::with_activations(dtype, &dims, &acts, batch, seed).with_bias_and_skips(&bias, &skips, seed);
                if bits == 10 {
                    net = net.wide();
                }
                for (w, f) in net.model.weights.iter_mut().zip(&scale) {
                    w.iter_mut().for_each(|v| *v *= f);
                }
                let (trace, proof) = honest_proof_of(&device, &net, false);
                let shifts: Vec<i64> = (0..proof.specs.len()).filter_map(|l| tt_zkml::air::spec::skip_shift(&proof.specs, l)).collect();
                assert!(shifts.iter().any(|d| *d < 0), "{dims:?} {bits} bits: no negative shift ({shifts:?}): nothing is rounded");
                assert_eq!(trace.output_exponent as i64, tt_zkml::air::spec::exponents(&proof.specs).last().unwrap().1);
                forged_traces(&net, &trace);
                if dims.len() == 3 {
                    forged_proofs(&net, &proof); // (the helper edits the statement of two layers)
                }
                // another output is refused
                let mut other = proof.clone();
                let d = if other.output[0] > 0.0 { -1 } else { 1 };
                other.bump_output(0, d);
                assert!(proof::verify(&other, &net.public()).is_err(), "another output verifies");
                // not a proof of the same weights without the skip connection
                let mut plain = net.model.clone();
                plain.layers.iter_mut().for_each(|l| l.skip_from = no);
                assert!(proof::verify(&proof, &PublicInputs::new(&plain, &net.input).unwrap()).is_err(), "the proof verifies against the model without the skip connection");
                println!("skip connection finer than the accumulator, shifts {shifts:?} {dims:?} batch {batch} {dtype:?} {bits} bits: ok");
            }
        }
    }
    // A skip connection from a source that the run marks as all zero has the shift 0, whatever the exponents are (a zero shifted by
    // anything is zero): a network whose skip from the input needs a shift above 20 is refused by the host for an ordinary input and
    // runs, and is proven, for a blank one. And a run whose accumulators need a requantization shift above the largest (22; 20 with
    // 10-bit activations) is refused by the host with a message, not returned for the prover to refuse.
    for bits in [7u32, 10] {
        let no = Option::None;
        let build = |scale: f32, act: Activation, skips: &[Option<i32>]| {
            let mut net = Network::with_activations(Dtype::F32, &[64, 64, 64], &[act, None], 32, 97).with_bias_and_skips(&[false, false], skips, 97);
            net.model.weights[1].iter_mut().for_each(|v| *v *= scale);
            if bits == 10 { net.wide() } else { net }
        };
        let forward = |net: &Network| {
            let mut model = Model::with_activation_bits(&device, &net.model.layers, net.model.dtype, net.model.activation_bits).unwrap();
            model.load_parameters_with(&net.model.weights, &net.model.biases).unwrap();
            model.forward(&net.input, net.batch)
        };
        // weights of about 2^-26: their exponent, and so the shift of a skip from the input of the network, is far above 20
        let mut net = build(2f32.powi(-26), Relu, &[no, Some(-1)]);
        let e = forward(&net).expect_err("a skip connection with a shift above 20 ran").to_string();
        assert!(e.contains("skip connection") && e.contains("not supported"), "{e}");
        net.input.iter_mut().for_each(|v| *v = 0.0);
        let (trace, proof) = honest_proof_of(&device, &net, false);
        assert_eq!(tt_zkml::air::spec::skip_shift(&proof.specs, 1), Some(0));
        assert!(proof.output.iter().all(|&v| v == 0.0) && trace.output_values().iter().all(|&v| v == 0));
        // a skip after a sigmoid with the largest shift (every weight of layer 1 is 2^-14: their exponent is 20, and so is the shift
        // after a sigmoid, whose results have the exponent 7 or 10; layer 0 is steep, so that the sigmoid reaches its largest value).
        // The added values alone need a requantization shift of 21. With 7 bits that is supported since 2026-12-15 (the largest is
        // 22): the run is proven. With 10 bits 1023 * 2^20 plus the dot product is beyond what a proof can hold: refused.
        let mut net = build(1.0, Sigmoid, &[no, Some(0)]);
        net.model.weights[0].iter_mut().for_each(|v| *v *= 8.0);
        net.model.weights[1].iter_mut().for_each(|v| *v = 2f32.powi(-14));
        if bits == 7 {
            let (_, proof) = honest_proof_of(&device, &net, false);
            assert_eq!((tt_zkml::air::spec::skip_shift(&proof.specs, 1), proof.specs[1].ko), (Some(20), -21));
        } else {
            // (since 2026-12-18 the shift 20 of a skip connection is itself refused with 10 bits: its accumulators can pass what
            // the field of the proofs tells apart from negative numbers. The host says so before it looks at the requantization.)
            let e = forward(&net).expect_err("a 10-bit skip connection with the shift 20 ran without a message").to_string();
            assert!(e.contains("skip connection") && e.contains("at most 19"), "{e}");
        }
        println!("a skip from an all-zero source, and a requantization shift above the largest, {bits} bits: ok");
    }
    // ReLU layers whose most negative accumulator is larger in magnitude than the largest positive one: the scaler of the requantization is
    // the one of the raw accumulators (the constraints bound every raw accumulator by it), not of max(0, acc). Until 2026-12 the device used
    // max(0, acc) for a ReLU layer, and such a run could not be proven. With weights that are mostly negative the layers after the first
    // ReLU (whose inputs are not negative) have mostly negative accumulators.
    let mut dominated = 0;
    for (dims, batch, dtype, seed) in [(vec![64, 128, 64, 32], 32, Dtype::F32, 41), (vec![32, 96, 96, 64, 32], 64, Dtype::Bf16, 42), (vec![64, 64, 64], 32, Dtype::F32, 43)] {
        let mut net = Network::with_activations(dtype, &dims, &vec![Relu; dims.len() - 1], batch, seed);
        net.model.weights.iter_mut().for_each(|w| w.iter_mut().for_each(|v| *v = *v * 0.625 - 0.375)); // in [-1, 0.25)
        // (prove and verify only: the accuracy against the float network is poor here by construction, the few positive accumulators get
        // few of the 7 bits)
        let trace = net.run(&device);
        let proof = proof::prove(&net.model, &net.input, &trace).unwrap();
        assert_eq!(proof.quantized_output().as_deref(), Some(&trace.output_values()[..]));
        proof::verify(&proof, &net.public()).unwrap();
        for layer in &trace.layers {
            let acc = layer.acc_values();
            let (top, bottom) = (*acc.iter().max().unwrap() as i64, -(*acc.iter().min().unwrap() as i64));
            // the exponent of 2^k for a magnitude: the two rules give different scalers when these differ
            let k = |a: i64| tt_zkml::air::spec::choose_ko(&[a.max(0) as i32]);
            dominated += (bottom > top && k(bottom) != k(top)) as usize;
        }
    }
    assert!(dominated >= 2, "the networks do not have ReLU layers where the two rules differ ({dominated})");
    println!("ReLU layers with a dominant negative accumulator ({dominated} layers where max(0, acc) would give another scaler): ok");
    // The softmax: as the output of the network for several numbers of classes and batch sizes (one and several tiles of a row, several bands of
    // the batch), after other activations, and inside the network; in both float formats.
    for (dims, acts, batch, dtype) in [
        (vec![32, 32], vec![Softmax], 32, Dtype::F32),
        (vec![64, 128, 96], vec![Relu, Softmax], 64, Dtype::Bf16),
        (vec![64, 96, 64, 160], vec![Gelu, Tanh, Softmax], 96, Dtype::F32),
        (vec![32, 64, 32], vec![Softmax, None], 32, Dtype::Bf16),
        (vec![32, 64, 96, 32], vec![Softmax, LeakyRelu(0.2), Softmax], 64, Dtype::F32),
    ] {
        let net = Network::with_activations(dtype, &dims, &acts, batch, 31);
        let (trace, proof) = honest_proof(&device, &net);
        if acts.last() == Some(&Softmax) {
            let n = *dims.last().unwrap() as usize;
            assert_eq!(trace.output_exponent, 7);
            for row in trace.output_values().chunks(n) {
                assert!(row.iter().all(|v| (0..=127).contains(v)));
                let sum: i32 = row.iter().sum();
                assert!((128 - n as i32 / 2 - 1..=128 + n as i32 / 2 + 1).contains(&sum), "a row of probabilities sums to {sum}/128");
            }
        }
        forged_traces(&net, &trace);
        if dims.len() > 2 {
            forged_proofs(&net, &proof); // (edits the second layer of the statement)
        }
        forged_activations(&net, &proof);
        println!("softmax {acts:?} {dims:?} batch {batch} {dtype:?}: ok");
    }
    // The deepest network the device runs (584 layers, `MAX_LAYERS`): ReLU, and every activation in turn with a softmax at the end.
    {
        use Activation::*;
        let depth = tt_zkml::air::spec::MAX_LAYERS;
        let dims: Vec<u32> = (0..=depth).map(|l| if l % 2 == 0 { 32 } else { 64 }).collect();
        let t0 = std::time::Instant::now();
        // With weights in [-1, 1) the values of this network grow by about 2^2.45 a layer and leave the range of an f32 (the exponent
        // of the output is far below -121): the output is then not a tensor of floats, and since round 17 (the output of a proof is
        // the floats) such a run is refused by the prover with a message. The same network with every layer scaled by a power of two
        // (exact: the quantized weights are the same, only the exponents move) ends near the exponent 0 and is proven.
        let mut net = Network::new(Dtype::Bf16, &dims, 32, 41);
        let trace = net.run(&device);
        let grown = -(trace.output_exponent as i64);
        assert!(grown > 1000, "the unscaled network no longer leaves the range of an f32 ({grown})");
        let e = proof::prove(&net.model, &net.input, &trace).expect_err("an output outside the range of an f32 was proven").to_string();
        assert!(e.contains("exponent of the output") && e.contains("float"), "{e}");
        println!("{depth} layers, ReLU, output of about 2^{grown}: refused ({e})");
        let (g, n) = (grown as usize, depth as usize);
        for (l, w) in net.model.weights.iter_mut().enumerate() {
            let s = ((l + 1) * g / n - l * g / n) as i32;
            w.iter_mut().for_each(|v| *v *= 2f32.powi(-s));
        }
        let (trace, proof) = honest_proof_of(&device, &net, false);
        assert!(trace.output_exponent.abs() <= 8, "the scaled network ends at the exponent {}", trace.output_exponent);
        assert!(proof.output.iter().all(|v| v.is_finite()) && proof.output.iter().any(|&v| v != 0.0));
        println!("{depth} layers, ReLU: ok ({} proof bytes, {:.1} s)", proof.bytes.len(), t0.elapsed().as_secs_f32());
        let cycle = [Relu, Sigmoid, Swish, LeakyRelu(0.1), Tanh, None, Gelu, Softmax, Relu6];
        let acts: Vec<Activation> = (0..depth).map(|l| if l + 1 == depth { Softmax } else { cycle[l % cycle.len()] }).collect();
        let t0 = std::time::Instant::now();
        let net = Network::with_activations(Dtype::Bf16, &dims, &acts, 32, 43);
        let (_, proof) = honest_proof_of(&device, &net, false);
        println!("{depth} layers, every activation: ok ({} proof bytes, {:.1} s)", proof.bytes.len(), t0.elapsed().as_secs_f32());
        // one layer more: the device refuses it (an error, not a panic), and so does the statement
        let mut deeper = dims.clone();
        deeper.push(if depth % 2 == 0 { 64 } else { 32 });
        let net = Network::new(Dtype::Bf16, &deeper, 32, 41);
        let ran = Model::new(&device, &net.model.layers, Dtype::Bf16).and_then(|mut m| {
            m.load_parameters(&net.model.weights)?;
            m.forward(&net.input, net.batch)
        });
        assert!(ran.is_err(), "{} layers ran on the device", depth + 1);
        println!("{} layers: refused", depth + 1);
    }
    drop(device);
    println!("all tests passed");
}

// A small LCG: no dependency for the test data.
fn lcg(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            lo + ((s >> 40) as f32 / (1u64 << 24) as f32) * (hi - lo)
        })
        .collect()
}

/// A network with its input: the model as a verifier knows it (float weights) and the float input.
struct Network {
    model: ModelFile,
    input: Vec<f32>,
    batch: u32,
}

impl Network {
    /// ReLU on every layer but the last.
    fn new(dtype: Dtype, dims: &[u32], batch: u32, seed: u64) -> Self {
        let n = dims.len() - 1;
        let acts: Vec<Activation> = (0..n).map(|l| (l + 1 < n).into()).collect();
        Self::with_activations(dtype, dims, &acts, batch, seed)
    }

    fn with_activations(dtype: Dtype, dims: &[u32], acts: &[Activation], batch: u32, seed: u64) -> Self {
        let n = dims.len() - 1;
        let layers: Vec<Layer> = (0..n).map(|l| Layer { in_features: dims[l], out_features: dims[l + 1], activation: acts[l], bias: false, skip_from: Option::None, geo: Default::default(), input_from: Option::None }).collect();
        let weights = layers.iter().enumerate().map(|(l, ly)| lcg(seed + l as u64, (ly.in_features * ly.out_features) as usize, -1.0, 1.0)).collect();
        let input = lcg(seed + 100, (batch * dims[0]) as usize, -2.0, 2.0);
        Self { model: ModelFile { dtype, layers, weights, activation_bits: 7, biases: Vec::new() }, input, batch }
    }

    /// The same network with a bias on the layers of `bias` and the skip connections `skips` (per layer: the layer whose output it adds;
    /// -1 is the input of the network).
    fn with_bias_and_skips(mut self, bias: &[bool], skips: &[Option<i32>], seed: u64) -> Self {
        self.model.biases = Vec::new();
        for (l, layer) in self.model.layers.iter_mut().enumerate() {
            layer.bias = bias[l];
            layer.skip_from = skips[l];
            self.model.biases.push(if bias[l] { lcg(seed + 500 + l as u64, layer.out_features as usize, -1.0, 1.0) } else { Vec::new() });
        }
        self
    }

    /// The same network with 10-bit activations (the weights keep 7 bits).
    fn wide(mut self) -> Self {
        self.model.activation_bits = 10;
        self
    }

    fn public(&self) -> PublicInputs {
        PublicInputs::new(&self.model, &self.input).unwrap()
    }

    fn run(&self, device: &Device) -> Trace {
        let mut model = Model::with_activation_bits(device, &self.model.layers, self.model.dtype, self.model.activation_bits).unwrap();
        model.load_parameters_with(&self.model.weights, &self.model.biases).unwrap();
        model.forward(&self.input, self.batch).unwrap()
    }
}

/// The float network on the CPU (the floats the device sees): `activation(x @ w)` per layer.
fn float_forward(net: &Network) -> Vec<f32> {
    let mut x = effective(&net.input, net.model.dtype);
    // the outputs of the layers (index 0: the input), for the skip connections
    let mut outs = vec![x.clone()];
    for (l, layer) in net.model.layers.iter().enumerate() {
        let (k, n) = (layer.in_features as usize, layer.out_features as usize);
        let w = effective(&net.model.weights[l], net.model.dtype);
        let mut y = vec![0f32; net.batch as usize * n];
        for i in 0..net.batch as usize {
            for kk in 0..k {
                for j in 0..n {
                    y[i * n + j] += x[i * k + kk] * w[kk * n + j];
                }
            }
        }
        // the bias and the skip connection, before the activation
        if layer.bias {
            let b = effective(net.model.bias(l), net.model.dtype);
            y.iter_mut().enumerate().for_each(|(i, v)| *v += b[i % n]);
        }
        if let Some(from) = layer.skip_from {
            y.iter_mut().zip(&outs[(from + 1) as usize]).for_each(|(v, a)| *v += a);
        }
        let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
        y.iter_mut().for_each(|v| {
            *v = match layer.activation {
                Activation::None => *v,
                Activation::Relu => v.max(0.0),
                Activation::Sigmoid => sig(*v),
                Activation::Tanh => v.tanh(),
                Activation::Swish => *v * sig(*v),
                Activation::Gelu => 0.5 * *v * (1.0 + (0.797_884_6 * *v * (1.0 + 0.044715 * *v * *v)).tanh()),
                Activation::LeakyRelu(slope) => if *v >= 0.0 { *v } else { slope * *v },
                Activation::Relu6 => v.clamp(0.0, 6.0),
                Activation::Sqrt => v.max(0.0).sqrt(),
                Activation::Rsqrt => if *v > 0.0 { 1.0 / v.sqrt() } else { 0.0 },
                Activation::Exp => v.exp(),
                Activation::Pow(p) => v.powi(p as i32),
                Activation::Softmax => *v, // row-wise: below
            }
        });
        if layer.activation == Activation::Softmax {
            for row in y.chunks_mut(n) {
                let top = row.iter().fold(f32::MIN, |a, v| a.max(*v));
                let z: f32 = row.iter().map(|v| (v - top).exp()).sum();
                row.iter_mut().for_each(|v| *v = (*v - top).exp() / z);
            }
        }
        outs.push(y.clone());
        x = y;
    }
    x
}

/// Runs the network on the device, builds the proof from the trace and verifies it.
fn honest_proof(device: &Device, net: &Network) -> (Trace, Proof) {
    honest_proof_of(device, net, true)
}

/// `accurate`: also compare the dequantized output with the float network on the CPU. Not for very deep networks: every layer rounds to 8 bits
/// and the errors of hundreds of layers add up, which says nothing about the proof (the proof is about the integers).
fn honest_proof_of(device: &Device, net: &Network, accurate: bool) -> (Trace, Proof) {
    let trace = net.run(device);
    let proof = proof::prove(&net.model, &net.input, &trace).unwrap();
    // the statement is the device's: its output and its scalers
    // the statement is the device's: its output as floats (the integers at the exponent the device reports), and its scalers
    assert_eq!(proof.quantized_output().as_deref(), Some(&trace.output_values()[..]));
    assert_eq!(proof.output, trace.dequantized_output(), "the proven floats are the device's dequantized output");
    assert_eq!(proof.specs.len(), trace.layers.len());
    for (spec, lt) in proof.specs.iter().zip(&trace.layers) {
        assert_eq!(2f32.powi(spec.kw), lt.scaler_w);
        assert_eq!(2f32.powi(spec.ko), lt.scaler_out);
        assert_eq!(2f32.powi(spec.kx), trace.scaler_x);
    }
    // the CPU's choice of the scalers is the device's: pot_k of the absolute maximum of the floats the device sees
    let absmax = |v: &[f32]| effective(v, net.model.dtype).iter().fold(0.0f32, |a, x| a.max(x.abs()));
    assert_eq!(trace.activation_bits, net.model.activation_bits);
    assert_eq!(proof.specs[0].kx, device::pot_k(absmax(&net.input), net.model.activation_bits + 1).unwrap());
    for (l, spec) in proof.specs.iter().enumerate() {
        assert_eq!(spec.kw, device::pot_k(absmax(&net.model.weights[l]), 8).unwrap());
    }
    proof::verify(&proof, &net.public()).unwrap();
    // the dequantized output: the same from the trace and from the proof, and close to the float network on the CPU
    // (bit for bit: in a very deep random network the values leave the range of an f32, and both sides are then the same inf and NaN)
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    assert_eq!(bits(proof.output.clone()), bits(trace.dequantized_output()));
    assert_eq!(tt_zkml::air::spec::exponents(&proof.specs).last().unwrap().1, trace.output_exponent as i64, "the exponent of the output");
    if !accurate {
        let again = Proof::from_bytes(&proof.to_bytes()).unwrap();
        proof::verify(&again, &net.public()).unwrap();
        return (trace, proof);
    }
    let (got, want) = (trace.dequantized_output(), float_forward(net));
    let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
    let worst = got.iter().zip(&want).fold(0f32, |a, (g, w)| a.max((g - w).abs()));
    let mean = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).sum::<f32>() / got.len() as f32;
    if net.model.layers.iter().any(|l| l.activation.has_table()) {
        // 7 bits for the whole range of the accumulators in front of a table activation, and the errors of the layers add up: where a saturating
        // function is steep a single output can be far from the float network (even on the other side of zero in a deep random tanh network). Only
        // the mean is asserted; the worst element is printed.
        println!("    dequantized output: largest {scale:.3}, mean error {mean:.4}, worst error {worst:.4}");
        assert!(mean <= 0.08 * scale, "the dequantized output: mean error {mean}, worst {worst}, the largest output is {scale}");
    } else {
        assert!(worst <= 0.1 * scale, "the dequantized output is off by {worst}, the largest output is {scale}");
    }
    // the proof round-trips through its serialization
    let again = Proof::from_bytes(&proof.to_bytes()).unwrap();
    proof::verify(&again, &net.public()).unwrap();
    (trace, proof)
}

/// Forged device traces and forged inputs: the witness cannot be rebuilt, so there is no proof.
fn forged_traces(net: &Network, trace: &Trace) {
    let refused = |model: &ModelFile, input: &[f32], forged: &Trace, what: &str| {
        assert!(proof::prove(model, input, forged).is_err(), "a proof was generated for {what}");
    };
    // a wrong accumulator, in the first and in the last layer
    for l in [0, trace.layers.len() - 1] {
        let mut forged = trace.clone();
        forged.layers[l].acc[3] = forged.layers[l].acc[3].wrapping_add(1);
        refused(&net.model, &net.input, &forged, "a wrong accumulator");
    }
    // a wrong output
    let mut forged = trace.clone();
    if trace.activation_bits == 10 {
        forged.output16[0] ^= 1;
    } else {
        forged.output[0] ^= 1;
    }
    refused(&net.model, &net.input, &forged, "a wrong output");
    // the trace of a run with the other width of the activations
    let mut forged = trace.clone();
    forged.activation_bits = 17 - trace.activation_bits;
    refused(&net.model, &net.input, &forged, "another width of the activations");
    let mut model = net.model.clone();
    model.activation_bits = 17 - model.activation_bits;
    refused(&model, &net.input, trace, "a model with another width of the activations");
    // wrong scalers: every one of them
    let mut forged = trace.clone();
    forged.scaler_x *= 2.0;
    refused(&net.model, &net.input, &forged, "a wrong scaler_x");
    for l in 0..trace.layers.len() {
        let mut forged = trace.clone();
        forged.layers[l].scaler_w *= 0.5;
        refused(&net.model, &net.input, &forged, "a wrong scaler_w");
        let mut forged = trace.clone();
        forged.layers[l].scaler_out *= 2.0;
        refused(&net.model, &net.input, &forged, "a wrong scaler_out");
    }
    // a scaler that is not a power of two
    let mut forged = trace.clone();
    forged.scaler_x = 3.0;
    refused(&net.model, &net.input, &forged, "a scaler that is not a power of two");
    // the trace of this execution, but another input, or other weights, or another model
    // (a change below the resolution of the quantization would be another valid execution of the same trace, so the change is large)
    let mut input = net.input.clone();
    input[0] += 0.5;
    refused(&net.model, &input, trace, "another input");
    let mut model = net.model.clone();
    model.weights[0][0] = -model.weights[0][0] - 0.5;
    refused(&model, &net.input, trace, "other weights");
    let mut model = net.model.clone();
    model.layers[0].activation = (model.layers[0].activation != Activation::Relu).into();
    refused(&model, &net.input, trace, "another activation");
    refused(&net.model, &net.input[1..], trace, "an input of the wrong size");
}

/// Forged proofs and forged public inputs: the verifier rejects them.
fn forged_proofs(net: &Network, proof: &Proof) {
    let public = net.public();
    let rejected = |forged: &Proof, public: &PublicInputs, what: &str| assert!(proof::verify(forged, public).is_err(), "the verifier accepted {what}");

    // the proof itself
    let mut forged = proof.clone();
    let mid = forged.bytes.len() / 2;
    forged.bytes[mid] = if forged.bytes[mid] == b'1' { b'2' } else { b'1' };
    rejected(&forged, &public, "a tampered proof");
    let mut forged = proof.clone();
    forged.bytes.truncate(forged.bytes.len() / 2);
    rejected(&forged, &public, "a truncated proof");
    let mut forged = proof.clone();
    forged.claimed_sums[0] += claimed_one();
    rejected(&forged, &public, "a forged claimed sum");

    // the public statement
    let mut forged = proof.clone();
    let q = forged.quantized_output().unwrap()[1];
    forged.bump_output(1, if q == 5 { 1 } else { 5 - q });
    rejected(&forged, &public, "another output");
    for edit in [
        |p: &mut Proof| p.specs[0].ko -= 1,
        |p: &mut Proof| p.specs[1].act = (!p.specs[1].relu()).into(),
        |p: &mut Proof| p.specs[0].kw += 1,
        |p: &mut Proof| p.specs.iter_mut().for_each(|s| s.kx -= 1),
        |p: &mut Proof| p.specs[0].m *= 2,
    ] {
        let mut forged = proof.clone();
        edit(&mut forged);
        rejected(&forged, &public, "another statement");
    }
    let mut forged = proof.clone();
    forged.specs.pop();
    forged.claimed_sums.pop();
    rejected(&forged, &public, "a truncated network");

    // the verifier holds the model's commitment, not its weights: 32 bytes and the architecture
    assert_eq!(public.model, tt_zkml::proof::ModelCommitment::new(&net.model).unwrap());
    // a key prepared once for this model and batch size verifies without any work proportional to the model
    let key = tt_zkml::proof::VerifyingKey::new(&public.model, net.batch as usize).unwrap();
    proof::verify_with_key(proof, &key, &net.input).unwrap();

    // the proof is about this committed model and this input only
    let mut other = public.clone();
    other.input[7] += 0.05;
    rejected(proof, &other, "another input");
    // the commitment of a model that differs by the smallest change the device can see: the lowest mantissa bit of an f32, of a bf16
    let lowest_bit = if net.model.dtype == Dtype::Bf16 { 1 << 16 } else { 1 };
    let mut model = net.model.clone();
    model.weights[0][9] = f32::from_bits(model.weights[0][9].to_bits() ^ lowest_bit);
    rejected(proof, &PublicInputs::new(&model, &net.input).unwrap(), "the commitment of weights that differ by one bit");
    // a change below the dtype's precision is the same model for the device: the same commitment
    if net.model.dtype == Dtype::Bf16 {
        let mut model = net.model.clone();
        model.weights[0][9] = f32::from_bits(model.weights[0][9].to_bits() ^ 1);
        if effective(&model.weights[0], Dtype::Bf16) == effective(&net.model.weights[0], Dtype::Bf16) {
            let same = PublicInputs::new(&model, &net.input).unwrap();
            assert_eq!(same.model.root, public.model.root);
            proof::verify(proof, &same).unwrap();
        }
    }
    // a model with fewer layers, another activation, a made-up root
    let mut model = net.model.clone();
    model.layers.pop();
    model.weights.pop();
    rejected(proof, &PublicInputs::new(&model, &net.input).unwrap(), "the commitment of a model with fewer layers");
    let mut other = public.clone();
    other.model.layers[0].activation = (other.model.layers[0].activation != Activation::Relu).into();
    rejected(proof, &other, "a commitment with another activation");
    let mut other = public.clone();
    other.model.root[31] ^= 0x80;
    rejected(proof, &other, "a made-up commitment");
    let mut other = public;
    other.model.dtype = if net.model.dtype == Dtype::F32 { Dtype::Bf16 } else { Dtype::F32 };
    // the other dtype rounds the input differently: it does not match unless every value is exactly representable
    if effective(&other.input, other.model.dtype) != effective(&net.input, net.model.dtype) {
        rejected(proof, &other, "the input rounded as another dtype");
    }
}

/// A proof of a network with table activations is about exactly those activations: the statement and the commitment of any other activation (or
/// slope) are rejected, and so is a device trace whose output was not activated.
fn forged_activations(net: &Network, proof: &Proof) {
    let public = net.public();
    let rejected = |p: &Proof, public: &PublicInputs, what: &str| assert!(proof::verify(p, public).is_err(), "the verifier accepted {what}");
    for (l, layer) in net.model.layers.iter().enumerate() {
        if !layer.activation.has_table() {
            continue;
        }
        let others = [Activation::None, Activation::Relu, Activation::LeakyRelu(0.37), if layer.activation == Activation::Tanh { Activation::Gelu } else { Activation::Tanh }];
        for other in others {
            let mut forged = proof.clone();
            forged.specs[l].act = other;
            rejected(&forged, &public, "a statement with another activation");
            let mut model = public.clone();
            model.model.layers[l].activation = other;
            rejected(proof, &model, "the commitment of a model with another activation");
            rejected(&forged, &model, "another activation in the statement and in the commitment");
        }
    }
    // an output that is not the table entry (here: one value changed by one unit) is not the output of the proof
    let mut forged = proof.clone();
    let q = forged.quantized_output().unwrap()[1];
    forged.bump_output(1, if q < 127 { 1 } else { -1 });
    rejected(&forged, &public, "a changed output");
}

fn claimed_one() -> SecureField {
    SecureField::from_u32_unchecked(1, 0, 0, 0)
}
