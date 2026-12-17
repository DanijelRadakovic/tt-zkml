//! Models with convolutions on the device (`Model::forward` of a model that is not all fully connected). Needs a card.
//!
//! Every model runs both ways: as ONE program of the device, in which the cores build the windows of the convolutions and pool
//! themselves (where that program takes the model: f32, convolutions, max poolings and fully connected layers, a batch that fits
//! the memory of a core), and layer by layer, the host building the windows between the calls (`ZKML_CNN_ONE_PROGRAM=0`, and
//! whatever the one program does not take).
//!
//! For every model: the trace of the device has the integers of the CPU execution (`NetworkWitness::simulate_model`: every
//! accumulator, every output, the scalers), and `proof::prove` proves it for the verifier of the model.
//!
//!     cargo test --release --features forgery --test cnn_device

use tt_zkml::air::spec::{exponents, Geo};
use tt_zkml::modelfile::ModelFile;
use tt_zkml::proof;
use tt_zkml::witness::{NetworkWitness, PublicInputs};
use tt_zkml::{device, Activation, Device, Dtype, Layer, Model};

fn lcg(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            lo + ((s >> 40) as f32 / (1u64 << 24) as f32) * (hi - lo)
        })
        .collect()
}

fn model(layers: Vec<Layer>, seed: u64, dtype: Dtype) -> ModelFile {
    let is_avg = |l: &Layer| matches!(l.geo, Geo::Conv { depthwise: true, .. });
    let is_max = |l: &Layer| matches!(l.geo, Geo::MaxPool { .. });
    let layers: Vec<Layer> = layers.into_iter().map(|l| if is_avg(&l) || is_max(&l) { l } else { l.with_bias() }).collect();
    let weights = layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            if is_max(l) {
                Vec::new()
            } else if is_avg(l) {
                vec![1.0 / l.in_features as f32; (l.in_features * l.out_features) as usize]
            } else {
                let scale = (6.0 / l.in_features as f32).sqrt();
                lcg(seed + i as u64, (l.in_features * l.out_features) as usize, -scale, scale)
            }
        })
        .collect();
    let biases = layers.iter().enumerate().map(|(i, l)| if l.bias { lcg(seed + 500 + i as u64, l.out_features as usize, -0.1, 0.1) } else { Vec::new() }).collect();
    ModelFile { dtype, layers, weights, activation_bits: 7, biases }
}

fn run(dev: &Device, name: &str, m: &ModelFile, images: usize, seed: u64) {
    for one_program in [true, false] {
        if one_program {
            std::env::remove_var("ZKML_CNN_ONE_PROGRAM");
        } else {
            std::env::set_var("ZKML_CNN_ONE_PROGRAM", "0");
        }
        run_as(dev, &format!("{name}, {}", if one_program { "one program where it can be" } else { "layer by layer" }), m, images, seed);
    }
    std::env::remove_var("ZKML_CNN_ONE_PROGRAM");
}

fn run_as(dev: &Device, name: &str, m: &ModelFile, images: usize, seed: u64) {
    let x = lcg(seed, images * m.layers[0].input_per_image(), 0.0, 1.0);
    let wit = NetworkWitness::simulate_model(m, images, &x).unwrap();
    let mut on_device = Model::new(dev, &m.layers, m.dtype).unwrap_or_else(|e| panic!("{name}: {}", e.message.lines().next().unwrap_or("")));
    on_device.load_parameters_with(&m.weights, &m.biases).unwrap();
    let trace = on_device.forward(&x, images as u32).unwrap_or_else(|e| panic!("{name}: {}", e.message.lines().next().unwrap_or("")));
    assert_eq!(trace.layers.len(), m.layers.len(), "{name}");
    assert_eq!(trace.scaler_x, 2f32.powi(wit.specs[0].kx), "{name}: the scaler of the input");
    for (l, (lt, spec)) in trace.layers.iter().zip(&wit.specs).enumerate() {
        assert_eq!((lt.scaler_w, lt.scaler_out), (2f32.powi(spec.kw), 2f32.powi(spec.ko)), "{name}: the scalers of layer {l}");
        assert!(lt.acc_values() == wit.acc[l], "{name}: the accumulators of layer {l}");
    }
    assert!(trace.output_values() == wit.output(), "{name}: the output");
    assert_eq!(trace.output_exponent as i64, exponents(&wit.specs).last().unwrap().1 as i64, "{name}: the exponent of the output");
    // the witness of the trace is the CPU's, and the proof of the device's run verifies
    let from = NetworkWitness::from_trace(m, &x, &trace).unwrap();
    assert!(from.acc == wit.acc && from.out == wit.out && from.q_w == wit.q_w && from.b_q == wit.b_q, "{name}: the witness of the trace");
    let p = proof::prove(m, &x, &trace).unwrap();
    proof::verify(&p, &PublicInputs::new(m, &x).unwrap()).unwrap();
    assert_eq!(p.output, trace.dequantized_output(), "{name}: the proven output is the device's");
    // a second run gives the same trace
    assert!(on_device.forward(&x, images as u32).unwrap() == trace, "{name}: a second run");
    println!("ok: {name} ({} layers, {images} images): the device's trace is the CPU's, proven and verified", m.layers.len());
}

fn main() {
    use Activation::*;
    device::check_abi().unwrap();
    let dev = Device::open(0).unwrap();

    // the shape of a VGG: 3 x 3 convolutions with the padding 1, max pooling, fully connected layers behind them
    let vgg = vec![
        Layer::conv(8, 8, 3, 3, 8, Relu).with_padding(1),
        Layer::conv(8, 8, 8, 3, 8, Relu).with_padding(1),
        Layer::max_pool2(8, 8, 8),
        Layer::conv(4, 4, 8, 3, 16, Relu).with_padding(1),
        Layer::max_pool2(4, 4, 16),
        Layer::flat(2, 2, 16, 32, Relu),
        Layer::new(32, 10, None),
    ];
    run(&dev, "a small VGG", &model(vgg.clone(), 11, Dtype::F32), 2, 21);
    run(&dev, "a small VGG, one image", &model(vgg.clone(), 12, Dtype::F32), 1, 22);
    run(&dev, "a small VGG in bf16", &model(vgg, 13, Dtype::Bf16), 3, 23);

    // three layers of 64, 96 and 40 channels: three cores, which agree on the scalers and send each other their columns
    let wide_conv = vec![Layer::conv(8, 8, 3, 3, 64, Relu).with_padding(1), Layer::conv(8, 8, 64, 3, 96, Relu).with_padding(1), Layer::conv(8, 8, 96, 3, 40, None).with_padding(1)];
    run(&dev, "three convolutions on three cores", &model(wide_conv, 18, Dtype::F32), 2, 28);
    // 32 x 32 maps: 1024 output positions (32 tile rows), windows in the padding for whole tiles, a pooling across tiles
    let big = vec![
        Layer::conv(32, 32, 3, 3, 64, Relu).with_padding(1),
        Layer::conv(32, 32, 64, 3, 64, Relu).with_padding(1),
        Layer::max_pool2(32, 32, 64),
        Layer::conv(16, 16, 64, 3, 128, Relu).with_padding(1),
        Layer::max_pool2(16, 16, 128),
        Layer::flat(8, 8, 128, 10, None),
    ];
    run(&dev, "32 x 32 maps", &model(big, 19, Dtype::F32), 1, 29);
    // a stride of 2, a 5 x 5 window without padding, a map with an odd side under the pooling
    let odd = vec![
        Layer { geo: Geo::Conv { h: 14, w: 14, c: 3, kh: 5, kw: 5, stride: 1, depthwise: false, pad: 0 }, ..Layer::new(75, 12, Relu) },
        Layer { geo: Geo::Conv { h: 10, w: 10, c: 12, kh: 3, kw: 3, stride: 2, depthwise: false, pad: 1 }, ..Layer::new(108, 40, Relu) },
        Layer::max_pool2(5, 5, 40),
        Layer::flat(2, 2, 40, 16, Relu),
        Layer::new(16, 10, None),
    ];
    run(&dev, "a stride of 2 and an odd map", &model(odd, 20, Dtype::F32), 3, 30);

    // LeNet-5 on 28 x 28 with the padding 2 and max pooling (zkCNN's); three images are 2352 rows of the first convolution:
    // the layer is run in slices of its rows, and the host requantizes it
    let lenet = |max: bool| {
        let pool = |h: u32, c: u32| if max { Layer::max_pool2(h, h, c) } else { Layer::pool2(h, h, c) };
        vec![
            Layer::conv(28, 28, 1, 5, 6, Relu).with_padding(2),
            pool(28, 6),
            Layer::conv(14, 14, 6, 5, 16, Relu),
            pool(10, 16),
            Layer::flat(5, 5, 16, 120, Relu),
            Layer::new(120, 84, Relu),
            Layer::new(84, 10, None),
        ]
    };
    run(&dev, "LeNet-5 with max pooling", &model(lenet(true), 14, Dtype::F32), 3, 24);
    // the average pooling: a depthwise convolution with the weights 1/4
    run(&dev, "LeNet-5 with average pooling", &model(lenet(false), 15, Dtype::F32), 1, 25);

    // a convolution with 1152 input features: run in two parts of them, the host adds the accumulators
    let wide = vec![
        Layer::conv(4, 4, 16, 3, 128, Relu).with_padding(1),
        Layer::conv(4, 4, 128, 3, 32, Relu).with_padding(1),
        Layer::max_pool2(4, 4, 32),
        Layer::flat(2, 2, 32, 10, None),
    ];
    run(&dev, "a convolution of 1152 input features", &model(wide, 16, Dtype::F32), 2, 26);

    // Fully connected layers of more than 1024 input features with a bias, on a grid of cores (which such a network has the
    // integer requantizer for; without a bias a grid takes at most 1024): the device runs a wide convolution as one of these.
    let wide_dense = vec![Layer::new(1280, 64, Relu), Layer::new(64, 1088, Relu), Layer::new(1088, 64, None)];
    for (grid, batch) in [("1x1", 32), ("1x2", 32), ("2x1", 64), ("2x2", 64), ("", 32), ("", 64)] {
        if grid.is_empty() {
            std::env::remove_var("ZKML_NETWORK_GRID");
        } else {
            std::env::set_var("ZKML_NETWORK_GRID", grid);
        }
        run(&dev, &format!("fully connected, K = 1280 and 1088 with a bias, grid {}", if grid.is_empty() { "chosen by the operation" } else { grid }), &model(wide_dense.clone(), 17, Dtype::F32), batch, 27);
    }
    std::env::remove_var("ZKML_NETWORK_GRID");

    // The quantized weights of a model that runs as one program stay in the memory of the device: loading the same parameters
    // again quantizes and copies nothing, other parameters replace them.
    {
        let m = model(vec![Layer::conv(8, 8, 3, 3, 8, Relu).with_padding(1), Layer::max_pool2(8, 8, 8), Layer::flat(4, 4, 8, 10, None)], 40, Dtype::F32);
        let x = lcg(41, m.layers[0].input_per_image(), 0.0, 1.0);
        let mut on = Model::new(&dev, &m.layers, m.dtype).unwrap();
        assert_eq!(on.parameter_uploads(), Some(0));
        on.load_parameters_with(&m.weights, &m.biases).unwrap();
        let first = on.forward(&x, 1).unwrap();
        on.load_parameters_with(&m.weights.clone(), &m.biases.clone()).unwrap();
        assert_eq!(on.parameter_uploads(), Some(1), "the same parameters are not copied again");
        assert!(on.forward(&x, 1).unwrap() == first, "the same parameters: the same trace");
        // one weight differs in its last bit: the model has changed
        let mut other = m.clone();
        other.weights[0][5] = f32::from_bits(other.weights[0][5].to_bits() ^ 1);
        on.load_parameters_with(&other.weights, &other.biases).unwrap();
        assert_eq!(on.parameter_uploads(), Some(2), "other parameters are copied");
        // ... and a different model gives its own trace, the CPU's
        let mut changed = m.clone();
        changed.weights[2] = lcg(42, changed.weights[2].len(), -0.3, 0.3);
        on.load_parameters_with(&changed.weights, &changed.biases).unwrap();
        assert_eq!(on.parameter_uploads(), Some(3));
        let wit = NetworkWitness::simulate_model(&changed, 1, &x).unwrap();
        let t = on.forward(&x, 1).unwrap();
        assert!(t != first && t.output_values() == wit.output() && t.layers[2].acc_values() == wit.acc[2], "the new parameters are the ones that run");
        // back to the first ones
        on.load_parameters_with(&m.weights, &m.biases).unwrap();
        assert!(on.forward(&x, 1).unwrap() == first);
        // a model that runs layer by layer has no such count
        let avg = model(vec![Layer::conv(8, 8, 3, 3, 8, Relu).with_padding(1), Layer::pool2(8, 8, 8), Layer::flat(4, 4, 8, 10, None)], 43, Dtype::F32);
        assert_eq!(Model::new(&dev, &avg.layers, avg.dtype).unwrap().parameter_uploads(), Option::None);
        println!("ok: the same parameters are loaded once; changed parameters replace them");
    }

    // what such a model cannot have on the device
    let refused = |layers: Vec<Layer>, bits: u32| Model::with_activation_bits(&dev, &layers, Dtype::F32, bits).is_err();
    assert!(refused(vec![Layer::conv(8, 8, 3, 3, 8, Sigmoid)], 7), "a table activation");
    assert!(refused(vec![Layer::conv(8, 8, 3, 3, 8, Relu)], 10), "10-bit activations");
    assert!(refused(vec![Layer::max_pool2(8, 8, 3), Layer::flat(4, 4, 3, 10, None)], 7), "a pooling first");
    println!("ok: refused what a model with convolutions cannot have on the device");
}
