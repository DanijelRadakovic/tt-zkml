// `CardPool`: independent batches on every card of the machine, a worker process each. A test program without the libtest harness,
// as the other device tests; and a program of its own, because a process that has opened a `Device` cannot start a pool afterwards:
// here every pool comes first and the device, for the comparison, last.
use tt_zkml::proof::{self, ModelCommitment};
use tt_zkml::modelfile::ModelFile;
use tt_zkml::witness::PublicInputs;
use tt_zkml::{device, Activation, CardPool, Device, Dtype, Layer, Model, Trace};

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

struct Net {
    name: &'static str,
    model: ModelFile,
    batch: u32,
    inputs: Vec<Vec<f32>>,
    traces: Vec<Trace>,
}

fn net(name: &'static str, layers: Vec<Layer>, dtype: Dtype, bits: u32, batch: u32, seed: u64) -> Net {
    let weights = layers.iter().enumerate().map(|(l, s)| lcg(seed + l as u64, (s.in_features * s.out_features) as usize, -1.0, 1.0)).collect();
    let biases = if layers.iter().any(|l| l.bias) {
        layers.iter().enumerate().map(|(l, s)| if s.bias { lcg(seed + 100 + l as u64, s.out_features as usize, -0.5, 0.5) } else { Vec::new() }).collect()
    } else {
        Vec::new()
    };
    Net { name, model: ModelFile { dtype, layers, weights, activation_bits: bits, biases }, batch, inputs: Vec::new(), traces: Vec::new() }
}

fn main() {
    device::check_abi().unwrap();
    use Activation::*;
    let mut nets = vec![
        net("ReLU, f32", vec![Layer::new(64, 64, Relu), Layer::new(64, 128, Relu), Layer::new(128, 32, None)], Dtype::F32, 7, 32, 11),
        net(
            "bias and a skip connection, bf16",
            vec![Layer::new(64, 64, Relu).with_bias(), Layer::new(64, 64, Relu), Layer::new(64, 64, Relu).with_bias().with_skip(0), Layer::new(64, 32, None).with_bias()],
            Dtype::Bf16,
            7,
            32,
            23,
        ),
        net("10-bit activations, a softmax", vec![Layer::new(64, 64, Gelu), Layer::new(64, 96, Sigmoid), Layer::new(96, 32, Softmax)], Dtype::F32, 10, 32, 37),
        net("a batch of 64, wider", vec![Layer::new(128, 256, Relu), Layer::new(256, 256, Relu), Layer::new(256, 64, None)], Dtype::F32, 7, 64, 41),
    ];

    // ---- the pools: every card, two rounds and one input more ----
    let mut cards = 0;
    for n in nets.iter_mut() {
        let mut pool = CardPool::new(&n.model.layers, n.model.dtype, n.model.activation_bits, &[]).unwrap();
        cards = pool.cards();
        assert!(cards >= 1);
        assert_eq!(pool.layers().len(), n.model.layers.len());
        pool.load_parameters_with(&n.model.weights, &n.model.biases).unwrap();
        let k = n.model.layers[0].in_features as usize;
        n.inputs = (0..2 * cards + 1).map(|i| lcg(500 + i as u64 + n.batch as u64, n.batch as usize * k, -2.0, 2.0)).collect();
        n.traces = pool.forward(&n.inputs, n.batch).unwrap();
        assert_eq!(n.traces.len(), n.inputs.len());
        // by hand, in another order: the last card first
        for card in (0..cards).rev() {
            pool.submit(card, &n.inputs[card], n.batch).unwrap();
        }
        for card in 0..cards {
            assert_eq!(pool.wait(card).unwrap(), n.traces[card], "{}: submit and wait on card {card}", n.name);
        }
        println!("{}: {} batches on {cards} cards", n.name, n.inputs.len());
    }

    // ---- what a pool refuses ----
    {
        let layers = vec![Layer::new(64, 64, Relu).with_bias(), Layer::new(64, 32, None)];
        assert!(CardPool::new(&[], Dtype::F32, 7, &[]).is_err());
        assert!(CardPool::new(&layers, Dtype::F32, 8, &[]).is_err());
        let mut pool = CardPool::new(&layers, Dtype::F32, 7, &[0]).unwrap();
        assert_eq!(pool.cards(), 1);
        let (w0, w1, b0) = (lcg(1, 64 * 64, -1.0, 1.0), lcg(2, 64 * 32, -1.0, 1.0), lcg(3, 64, -0.5, 0.5));
        let x = lcg(4, 32 * 64, -1.0, 1.0);
        assert!(pool.load_parameters(&[w0.clone(), w1.clone()]).is_err(), "the bias of layer 0 is missing");
        pool.load_parameters_with(&[w0.clone(), w1.clone()], &[b0.clone(), vec![]]).unwrap();
        assert!(pool.wait(0).is_err(), "nothing was submitted");
        assert!(pool.submit(1, &x, 32).is_err(), "there is no card 1");
        assert!(pool.submit(0, &x[1..], 32).is_err(), "the input has the wrong size");
        pool.submit(0, &x, 32).unwrap();
        assert!(pool.submit(0, &x, 32).is_err(), "the card is busy");
        let good = pool.wait(0).unwrap();
        // a run the device's host refuses comes back as an error with its message; the card goes on
        pool.load_parameters_with(&[w0.clone(), w1.clone()], &[vec![3.0e9; 64], vec![]]).unwrap();
        let e = pool.forward(&[x.clone()], 32).unwrap_err().to_string();
        assert!(e.contains("bias"), "{e}");
        pool.load_parameters_with(&[w0, w1], &[b0, vec![]]).unwrap();
        assert_eq!(pool.forward(&[x], 32).unwrap()[0], good, "after a refused run");
        println!("errors: ok");
    }

    // ---- a proof from a trace of every card, like from any other trace ----
    for n in &nets {
        for i in 0..cards.min(n.inputs.len()) {
            let proof = proof::prove(&n.model, &n.inputs[i], &n.traces[i]).unwrap();
            assert_eq!(proof.output, n.traces[i].dequantized_output());
            proof::verify(&proof, &PublicInputs { model: ModelCommitment::new(&n.model).unwrap(), input: n.inputs[i].clone() }).unwrap();
            // and not for the input of another card
            let other = &n.inputs[(i + 1) % n.inputs.len()];
            assert!(proof::verify(&proof, &PublicInputs { model: ModelCommitment::new(&n.model).unwrap(), input: other.clone() }).is_err());
        }
        println!("{}: {} traces of the pool proven and verified", n.name, cards.min(n.inputs.len()));
    }

    // ---- the same traces from one device in this process (the pools are gone) ----
    let dev = Device::open(0).unwrap();
    for n in &nets {
        let mut model = Model::with_activation_bits(&dev, &n.model.layers, n.model.dtype, n.model.activation_bits).unwrap();
        model.load_parameters_with(&n.model.weights, &n.model.biases).unwrap();
        for (i, x) in n.inputs.iter().enumerate() {
            assert_eq!(model.forward(x, n.batch).unwrap(), n.traces[i], "{}: input {i} (card {})", n.name, i % cards);
        }
        println!("{}: the traces of the pool are those of one device", n.name);
    }
    drop(dev);
    println!("all tests passed");
}
