//! Models with convolutions on the device (`Model::forward` of a model that is not all fully connected). Needs a card.
//!
//! A model with a convolution runs as ONE program of the device: the cores build the windows of the convolutions, pool, and apply
//! the activations themselves, in f32 or bf16. (Until 2026-12-19 a model that program did not take ran layer by layer, with the
//! host between the layers; that way is gone.)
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
    run_as(dev, name, m, images, seed);
}

/// The device's trace of a model against the CPU execution, without the proof (for sizes whose proof takes minutes).
/// `one_program`: the model must have run as the one program.
fn compare(dev: &Device, name: &str, m: &ModelFile, images: usize, seed: u64, one_program: bool) {
    let x = lcg(seed, images * m.layers[0].input_per_image(), 0.0, 1.0);
    let wit = NetworkWitness::simulate_model(m, images, &x).unwrap();
    let mut on_device = Model::new(dev, &m.layers, m.dtype).unwrap_or_else(|e| panic!("{name}: {}", e.message.lines().next().unwrap_or("")));
    on_device.load_parameters_with(&m.weights, &m.biases).unwrap();
    let t = std::time::Instant::now();
    let trace = on_device.forward(&x, images as u32).unwrap_or_else(|e| panic!("{name}: {}", e.message.lines().next().unwrap_or("")));
    let first_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    assert!(on_device.forward(&x, images as u32).unwrap() == trace, "{name}: a second run");
    let ms = t.elapsed().as_secs_f64() * 1e3;
    assert_eq!(trace.scaler_x, 2f32.powi(wit.specs[0].kx), "{name}: the scaler of the input");
    for (l, (lt, spec)) in trace.layers.iter().zip(&wit.specs).enumerate() {
        assert_eq!((lt.scaler_w, lt.scaler_out), (2f32.powi(spec.kw), 2f32.powi(spec.ko)), "{name}: the scalers of layer {l}");
        assert!(lt.acc_values() == wit.acc[l], "{name}: the accumulators of layer {l}");
    }
    assert!(trace.output_values() == wit.output(), "{name}: the output");
    assert_eq!(on_device.parameter_uploads().is_some(), one_program, "{name}: the program of the convolutions");
    println!("ok: {name} ({} layers, {images} images; one program, {ms:.1} ms, the first run {first_ms:.0} ms): the device's trace is the CPU's", m.layers.len());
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
    // (`parameter_uploads` counts for the program of the convolutions only; a fully connected model has the program of its own)
    let how = if on_device.parameter_uploads().is_some() { "the one program of the convolutions" } else { "the program of the fully connected layers" };
    println!("ok: {name} ({} layers, {images} images; {how}): the device's trace is the CPU's, proven and verified", m.layers.len());
}

fn main() {
    use Activation::*;
    device::check_abi().unwrap();
    let dev = Device::open(0).unwrap();

    // the shape of a VGG: 3 x 3 convolutions with the padding 1, max pooling, fully connected layers behind them
    let vgg = vec![
        Layer::conv2d(8, 8, 3, 3, 8, Relu).with_padding(1),
        Layer::conv2d(8, 8, 8, 3, 8, Relu).with_padding(1),
        Layer::max_pool2d(8, 8, 8),
        Layer::conv2d(4, 4, 8, 3, 16, Relu).with_padding(1),
        Layer::max_pool2d(4, 4, 16),
        Layer::flat(2, 2, 16, 32, Relu),
        Layer::new(32, 10, None),
    ];
    run(&dev, "a small VGG", &model(vgg.clone(), 11, Dtype::F32), 2, 21);
    run(&dev, "a small VGG, one image", &model(vgg.clone(), 12, Dtype::F32), 1, 22);
    // sqrt, 1 / sqrt, exp and powers, whose output has an exponent of its own: on a fully connected model and behind a convolution
    for act in [Sqrt, Rsqrt, Exp, Pow(2), Pow(3)] {
        // (a fully connected model is the single program of the device: features and batch in multiples of 32)
        let dense = vec![Layer::new(64, 96, act), Layer::new(96, 64, Relu), Layer::new(64, 32, act), Layer::new(32, 32, None)];
        // (exp is for small values: of a value of 10 or more it leaves every exponent a later layer can have, and with a
        // negative largest value all its results are 0. Its models have weights of a twentieth.)
        let scaled = |mut m: ModelFile| {
            if act == Exp {
                m.weights.iter_mut().flatten().for_each(|w| *w *= 0.05);
            }
            m
        };
        run(&dev, &format!("a fully connected model with {act:?}"), &scaled(model(dense, 41, Dtype::F32)), 32, 51);
        let conv = vec![Layer::conv2d(8, 8, 3, 3, 8, act).with_padding(1), Layer::max_pool2d(8, 8, 8), Layer::flat(4, 4, 8, 16, act), Layer::new(16, 10, None)];
        run(&dev, &format!("a convolution with {act:?}"), &scaled(model(conv, 42, Dtype::Bf16)), 2, 52);
    }
    // Every table activation in the one program: between convolutions, in front of a max pooling (tanh, swish, gelu, a leaky ReLU
    // and an odd power give negative values: the pooling compares values with a sign), on a layer whose output a later layer
    // adds, and on the last layer, where the host applies it; in f32 and bf16.
    for (i, act) in [Sigmoid, Tanh, Swish, Gelu, LeakyRelu(0.2), Relu6, Pow(3), Softmax].into_iter().enumerate() {
        // (a power on every layer multiplies the exponent from layer to layer, out of the range of a float: on the first one;
        // a softmax is the activation of the last layer only)
        let inner = if matches!(act, Softmax | Pow(_)) { Tanh } else { act };
        let layers = vec![
            Layer::conv2d(8, 8, 3, 3, 8, if matches!(act, Pow(_)) { act } else { inner }).with_padding(1),
            Layer::conv2d(8, 8, 8, 3, 8, inner).with_padding(1).with_skip(0),
            Layer::max_pool2d(8, 8, 8),
            Layer::conv2d(4, 4, 8, 3, 40, inner).with_padding(1),
            Layer::flat(4, 4, 40, 32, inner),
            Layer::new(32, 10, if matches!(act, Pow(_)) { None } else { act }),
        ];
        let dtype = if i % 2 == 0 { Dtype::F32 } else { Dtype::Bf16 };
        run(&dev, &format!("convolutions with {act:?} ({dtype:?})"), &model(layers, 44 + i as u64, dtype), 2, 54 + i as u64);
    }
    // the same with ReLU6 (the activation of the MobileNets): the host cuts the requantized values of a layer at 6
    let relu6: Vec<Layer> = vgg.iter().map(|l| if l.activation == Relu { Layer { activation: Relu6, ..l.clone() } } else { l.clone() }).collect();
    run(&dev, "a small VGG with ReLU6", &model(relu6, 14, Dtype::F32), 2, 24);
    run(&dev, "a small VGG in bf16", &model(vgg, 13, Dtype::Bf16), 3, 23);

    // three layers of 64, 96 and 40 channels: three cores, which agree on the scalers and send each other their columns
    let wide_conv = vec![Layer::conv2d(8, 8, 3, 3, 64, Relu).with_padding(1), Layer::conv2d(8, 8, 64, 3, 96, Relu).with_padding(1), Layer::conv2d(8, 8, 96, 3, 40, None).with_padding(1)];
    run(&dev, "three convolutions on three cores", &model(wide_conv, 18, Dtype::F32), 2, 28);
    // 32 x 32 maps: 1024 output positions (32 tile rows), windows in the padding for whole tiles, a pooling across tiles
    let big = vec![
        Layer::conv2d(32, 32, 3, 3, 64, Relu).with_padding(1),
        Layer::conv2d(32, 32, 64, 3, 64, Relu).with_padding(1),
        Layer::max_pool2d(32, 32, 64),
        Layer::conv2d(16, 16, 64, 3, 128, Relu).with_padding(1),
        Layer::max_pool2d(16, 16, 128),
        Layer::flat(8, 8, 128, 10, None),
    ];
    run(&dev, "32 x 32 maps", &model(big, 19, Dtype::F32), 1, 29);
    // a stride of 2, a 5 x 5 window without padding, a map with an odd side under the pooling
    let odd = vec![
        Layer { geo: Geo::Conv { h: 14, w: 14, c: 3, kh: 5, kw: 5, stride: 1, depthwise: false, pad: 0 }, ..Layer::new(75, 12, Relu) },
        Layer { geo: Geo::Conv { h: 10, w: 10, c: 12, kh: 3, kw: 3, stride: 2, depthwise: false, pad: 1 }, ..Layer::new(108, 40, Relu) },
        Layer::max_pool2d(5, 5, 40),
        Layer::flat(2, 2, 40, 16, Relu),
        Layer::new(16, 10, None),
    ];
    run(&dev, "a stride of 2 and an odd map", &model(odd, 20, Dtype::F32), 3, 30);

    // Skip connections: residual blocks `relu(conv(conv(x)) + x)`, a layer that adds the layer in front of it, two saved outputs
    // at a time, and blocks behind a pooling.
    let residual = vec![
        Layer::conv2d(8, 8, 3, 3, 8, Relu).with_padding(1),              // 0
        Layer::conv2d(8, 8, 8, 3, 8, Relu).with_padding(1),              // 1
        Layer::conv2d(8, 8, 8, 3, 8, Relu).with_padding(1).with_skip(0), // 2
        Layer::conv2d(8, 8, 8, 3, 8, None).with_padding(1).with_skip(2), // 3: adds the layer in front
        Layer::conv2d(8, 8, 8, 3, 8, Relu).with_padding(1).with_skip(0), // 4: layer 0 again, while layer 3 ... is not kept: one slot
        Layer::max_pool2d(8, 8, 8),
        Layer::conv2d(4, 4, 8, 3, 40, Relu).with_padding(1),             // 6
        Layer::conv2d(4, 4, 40, 3, 40, Relu).with_padding(1),            // 7
        Layer::conv2d(4, 4, 40, 3, 40, Relu).with_padding(1).with_skip(6),
        Layer::flat(4, 4, 40, 32, Relu),
        Layer::new(32, 32, Relu).with_skip(9),
        Layer::new(32, 10, None),
    ];
    run(&dev, "residual blocks", &model(residual, 50, Dtype::F32), 2, 51);
    let two_kept = vec![
        Layer::conv2d(8, 8, 3, 3, 64, Relu).with_padding(1),              // 0: kept until layer 3
        Layer::conv2d(8, 8, 64, 3, 64, Relu).with_padding(1),             // 1: kept until layer 2
        Layer::conv2d(8, 8, 64, 3, 64, Relu).with_padding(1).with_skip(1),
        Layer::conv2d(8, 8, 64, 3, 64, Relu).with_padding(1).with_skip(0),
        Layer::flat(8, 8, 64, 10, None),
    ];
    run(&dev, "two outputs kept for skip connections, two cores", &model(two_kept, 52, Dtype::F32), 1, 53);
    let behind_pool = vec![
        Layer::conv2d(8, 8, 3, 3, 8, Relu).with_padding(1),
        Layer::max_pool2d(8, 8, 8),                                      // 1
        Layer::conv2d(4, 4, 8, 3, 8, Relu).with_padding(1).with_skip(1), // adds the output of the pooling
        Layer::flat(4, 4, 8, 10, None),
    ];
    run(&dev, "the output of a pooling added", &model(behind_pool, 54, Dtype::F32), 2, 55);
    // ResNet-20's shape at a small size: three groups of residual blocks of 16, 32 and 64 channels on 32 x 32, 16 x 16 and
    // 8 x 8 maps, a convolution with the stride 2 between the groups (no skip connection across it)
    let mut resnet = vec![Layer::conv2d(32, 32, 3, 3, 16, Relu).with_padding(1)];
    let (mut side, mut ch) = (32u32, 16u32);
    for group in 0..3 {
        if group > 0 {
            resnet.push(Layer { geo: Geo::Conv { h: side, w: side, c: ch, kh: 3, kw: 3, stride: 2, depthwise: false, pad: 1 }, ..Layer::new(ch * 9, ch * 2, Relu) });
            side /= 2;
            ch *= 2;
        }
        for _ in 0..3 {
            let x = resnet.len() as i32 - 1;
            resnet.push(Layer::conv2d(side, side, ch, 3, ch, Relu).with_padding(1));
            resnet.push(Layer::conv2d(side, side, ch, 3, ch, Relu).with_padding(1).with_skip(x));
        }
    }
    resnet.push(Layer::flat(side, side, ch, 10, None));
    run(&dev, "a ResNet-20-like network (identity blocks)", &model(resnet, 56, Dtype::F32), 1, 57);

    // A projection shortcut: `relu(conv(conv(x)) + proj(x))`, the projection a 1 x 1 convolution with the stride 2 that reads
    // what the block's first convolution reads (a branch).
    let conv = |h: u32, c: u32, k: u32, stride: u32, pad: u32, n: u32, act| Layer { geo: Geo::Conv { h, w: h, c, kh: k, kw: k, stride, depthwise: false, pad }, ..Layer::new(c * k * k, n, act) };
    let projection = vec![
        conv(8, 3, 3, 1, 1, 8, Relu),
        conv(8, 8, 1, 2, 0, 16, None),
        conv(8, 8, 3, 2, 1, 16, Relu).with_input(0),
        conv(4, 16, 3, 1, 1, 16, Relu).with_skip(1),
        conv(4, 16, 3, 1, 1, 16, Relu),
        conv(4, 16, 3, 1, 1, 16, Relu).with_skip(3),
        Layer::flat(4, 4, 16, 10, None),
    ];
    run(&dev, "a projection shortcut", &model(projection, 58, Dtype::F32), 2, 59);

    // Branches in the one program: one map with several readers.
    // A bottleneck block with a projection, as ResNet-50 has it: its input is read by a 1 x 1 convolution with the stride 1 and
    // by the projection, 1 x 1 with the stride 2 (two strides: the map has one plane, the projection reads every second line).
    let bottleneck = vec![
        conv(9, 3, 3, 1, 1, 40, Relu),               // 0: 9 x 9 x 40 (an odd map: its lines are padded to a multiple of 2)
        conv(9, 40, 1, 2, 0, 80, None),              // 1: the projection, 5 x 5 x 80
        conv(9, 40, 1, 1, 0, 16, Relu).with_input(0), // 2
        conv(9, 16, 3, 2, 1, 16, Relu),              // 3: 5 x 5 x 16
        conv(5, 16, 1, 1, 0, 80, Relu).with_skip(1), // 4
        Layer::flat(5, 5, 80, 10, None),
    ];
    run(&dev, "a bottleneck block with a projection: two strides read one map", &model(bottleneck, 70, Dtype::F32), 3, 71);
    // A map with more padding than a layer that reads it (windows of 1 and 5 on one map), a stride of 3 and a stride of 1 on one
    // map, a pooling and a convolution with a stride on one map with a padding, fully connected layers that read earlier layers.
    // (The prover counts the reads of at most two layers with a geometry per map.)
    let inception = vec![
        conv(12, 3, 3, 1, 1, 24, Relu),                             // 0: 12 x 12 x 24, read by 1 and 2
        conv(12, 24, 1, 1, 0, 24, Relu),                            // 1: no padding on a map with the padding 2
        conv(12, 24, 5, 1, 2, 24, Relu).with_input(0).with_skip(1), // 2: read by 3 and 4
        conv(12, 24, 3, 1, 1, 24, Relu).with_skip(0),               // 3: the padding 1 on a map with the padding 2
        conv(12, 24, 4, 3, 2, 24, Relu).with_input(2),              // 4: 5 x 5 x 24, the stride 3 on a map of one plane
        conv(12, 24, 3, 1, 1, 24, Relu).with_input(3),              // 5: read by the pooling and by 7
        Layer::max_pool2d(12, 12, 24),                              // 6: 6 x 6 x 24, of a map with a padding
        conv(12, 24, 3, 2, 1, 24, Relu).with_input(5),              // 7: 6 x 6 x 24
        conv(6, 24, 3, 1, 1, 24, Relu).with_input(6).with_skip(7),  // 8
        Layer::flat(5, 5, 24, 32, Relu).with_input(4),              // 9
        Layer::flat(6, 6, 24, 32, Relu).with_input(8),              // 10
        Layer::new(32, 32, Relu).with_skip(9),                      // 11
        Layer::new(32, 10, None),
    ];
    run(&dev, "branches: paddings, strides, a pooling and skip connections on shared maps", &model(inception.clone(), 72, Dtype::F32), 2, 73);
    run(&dev, "branches, one image, bf16", &model(inception, 74, Dtype::Bf16), 1, 75);

    // Strides and depthwise convolutions in the one program (maps in planes, one product per position of a depthwise window):
    // a MobileNet-like stack on an odd map, the first layer with a stride, more than one tile of channels, a depthwise
    // convolution with a skip connection, the strides 2 and 3, with and without padding.
    let dw = |h: u32, c: u32, k: u32, stride: u32, pad: u32, act| Layer { geo: Geo::Conv { h, w: h, c, kh: k, kw: k, stride, depthwise: true, pad }, ..Layer::new(k * k, c, act) };
    let mobile = vec![
        conv(33, 3, 3, 2, 1, 40, Relu),            // 0: 17 x 17 x 40
        dw(17, 40, 3, 1, 1, Relu),                 // 1
        conv(17, 40, 1, 1, 0, 40, None).with_skip(0), // 2: pointwise, adds layer 0
        dw(17, 40, 3, 1, 1, Relu).with_skip(2),    // 3: a depthwise convolution with a skip connection
        conv(17, 40, 1, 1, 0, 72, Relu),           // 4
        dw(17, 72, 3, 2, 1, Relu),                 // 5: 9 x 9 x 72
        conv(9, 72, 1, 1, 0, 96, Relu),            // 6
        dw(9, 96, 3, 3, 0, Relu),                  // 7: 3 x 3 x 96, the stride 3
        conv(3, 96, 2, 1, 0, 64, Relu),            // 8: 2 x 2 x 64
        Layer::flat(2, 2, 64, 10, None),
    ];
    run(&dev, "a MobileNet-like network: strides and depthwise convolutions", &model(mobile.clone(), 60, Dtype::F32), 3, 61);
    run(&dev, "a MobileNet-like network, one image, bf16", &model(mobile, 62, Dtype::Bf16), 1, 63);
    let strides = vec![
        conv(30, 8, 5, 3, 2, 16, Relu),  // 10 x 10 x 16: the stride 3 with a padding, a window larger than the stride
        conv(10, 16, 2, 2, 0, 48, Relu), // 5 x 5 x 48: a window as large as the stride
        conv(5, 48, 1, 2, 0, 48, Relu),  // 3 x 3 x 48: a window smaller than the stride
        Layer::max_pool2d(3, 3, 48),
        Layer::flat(1, 1, 48, 10, None),
    ];
    run(&dev, "strides 3 and 2, windows larger and smaller than the stride", &model(strides, 64, Dtype::F32), 5, 65);

    // LeNet-5 on 28 x 28 with the padding 2 and max pooling (zkCNN's); three images are 2352 rows of the first convolution:
    // the layer is run in slices of its rows, and the host requantizes it
    let lenet = |max: bool| {
        let pool = |h: u32, c: u32| if max { Layer::max_pool2d(h, h, c) } else { Layer::avg_pool2d(h, h, c) };
        vec![
            Layer::conv2d(28, 28, 1, 5, 6, Relu).with_padding(2),
            pool(28, 6),
            Layer::conv2d(14, 14, 6, 5, 16, Relu),
            pool(10, 16),
            Layer::flat(5, 5, 16, 120, Relu),
            Layer::new(120, 84, Relu),
            Layer::new(84, 10, None),
        ]
    };
    run(&dev, "LeNet-5 with max pooling", &model(lenet(true), 14, Dtype::F32), 3, 24);
    // the average pooling: a depthwise convolution with the weights 1/4
    run(&dev, "LeNet-5 with average pooling", &model(lenet(false), 15, Dtype::F32), 1, 25);
    // (the weights of an average pooling left out of the model: filled in where the model is loaded and where it is proven)
    let mut left_out = model(lenet(false), 15, Dtype::F32);
    left_out.layers.iter().zip(left_out.weights.iter_mut()).filter(|(l, _)| l.is_avg_pool2d()).for_each(|(_, w)| w.clear());
    assert!(left_out.weights.iter().filter(|w| w.is_empty()).count() == 2);
    run(&dev, "LeNet-5 with average pooling, its weights left out", &left_out, 1, 25);

    // a convolution with 1152 input features: run in two parts of them, the host adds the accumulators
    let wide = vec![
        Layer::conv2d(4, 4, 16, 3, 128, Relu).with_padding(1),
        Layer::conv2d(4, 4, 128, 3, 32, Relu).with_padding(1),
        Layer::max_pool2d(4, 4, 32),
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
        let m = model(vec![Layer::conv2d(8, 8, 3, 3, 8, Relu).with_padding(1), Layer::max_pool2d(8, 8, 8), Layer::flat(4, 4, 8, 10, None)], 40, Dtype::F32);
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
        // a fully connected model, which has the program of its own, has no such count
        let fc = vec![Layer::new(32, 32, Relu), Layer::new(32, 32, None)];
        assert_eq!(Model::new(&dev, &fc, Dtype::Bf16).unwrap().parameter_uploads(), Option::None);
        println!("ok: the same parameters are loaded once; changed parameters replace them");
    }

    // Sizes that do not fit the L1 of a core at once: the one program runs a layer in bands of its rows and chunks of its columns,
    // with the outputs and the accumulators in DRAM. Not proven here (the proofs of these sizes take minutes).
    let many = vec![
        Layer::conv2d(32, 32, 3, 3, 64, Relu).with_padding(1),
        Layer::conv2d(32, 32, 64, 3, 64, Relu).with_padding(1).with_skip(0),
        Layer::max_pool2d(32, 32, 64),
        Layer::conv2d(16, 16, 64, 3, 8, Relu).with_padding(1),
        Layer::max_pool2d(16, 16, 8),
        Layer::flat(8, 8, 8, 10, None),
    ];
    compare(&dev, "8 images of 32 x 32: bands", &model(many, 65, Dtype::F32), 8, 66, true);
    // the same with strides: the planes of a map in bands (a ResNet-like stem, a depthwise convolution with the stride 2)
    let stem = vec![
        conv(96, 3, 7, 2, 3, 64, Relu), // 48 x 48 x 64
        Layer::max_pool2d(48, 48, 64),  // 24 x 24 x 64, read by a convolution with a stride: written in planes by the pooling
        dw(24, 64, 3, 2, 1, Relu),      // 12 x 12 x 64
        conv(12, 64, 3, 2, 1, 128, Relu), // 6 x 6 x 128
        Layer::flat(6, 6, 128, 10, None),
    ];
    compare(&dev, "4 images of 96 x 96, a stem with strides: planes in bands", &model(stem, 67, Dtype::F32), 4, 68, true);
    // fully connected layers too wide for the ordinary program: the model goes to the one program, which takes their weights in
    // chunks of columns
    let wide_fc = vec![Layer::new(2048, 2048, Relu), Layer::new(2048, 2080, Relu).with_skip(0), Layer::new(2080, 32, None)];
    let wide_fc = { let mut l = wide_fc; l[1].skip_from = Option::None; l };
    compare(&dev, "fully connected, 2048 x 2048 x 2080 x 32", &model(wide_fc, 67, Dtype::F32), 64, 68, true);
    let very_wide = vec![Layer::new(4096, 4096, Relu), Layer::new(4096, 32, None)];
    compare(&dev, "fully connected, 4096 x 4096 x 32", &model(very_wide, 69, Dtype::F32), 32, 70, true);

    // what such a model cannot have on the device
    let refused = |layers: Vec<Layer>, bits: u32| Model::with_activation_bits(&dev, &layers, Dtype::F32, bits).is_err();
    assert!(refused(vec![Layer::conv2d(8, 8, 3, 3, 8, Relu)], 10), "10-bit activations");
    assert!(refused(vec![Layer::max_pool2d(8, 8, 3), Layer::flat(4, 4, 3, 10, None)], 7), "a pooling first");
    assert!(refused(vec![Layer::conv2d(8, 8, 3, 3, 8, Softmax), Layer::flat(6, 6, 8, 10, None)], 7), "a softmax that is not on the last layer");
    assert!(refused(vec![Layer::conv2d(8, 8, 3, 3, 8, Relu), Layer::max_pool2d(6, 6, 8)], 7), "a pooling as the last layer");
    println!("ok: refused what a model with convolutions cannot have on the device");
}
