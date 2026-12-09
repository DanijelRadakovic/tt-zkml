# SPDX-FileCopyrightText: © 2026 Danijel Radakovic
#
# SPDX-License-Identifier: MIT
import math
import random
import unittest

import tt_zkml


def reference_layer(x, w, m, k, n, bits=7):
    """One quantized layer on the host (no activation): the definition the device implements. `bits`: the bits of magnitude of the
    activations (the input and the output), 7 or 10; the weights have 7. With 10 bits the output is a list of integers."""

    def scale(v, b):
        return math.ldexp(1.0, tt_zkml.pot_k(max(abs(e) for e in v), b + 1))

    qmax = (1 << bits) - 1
    sx, sw = scale(x, bits), scale(w, 7)
    qx = [round(e * sx) for e in x]  # Python's round is round half to even
    qw = [round(e * sw) for e in w]
    acc = [sum(qx[i * k + kk] * qw[kk * n + j] for kk in range(k)) for i in range(m) for j in range(n)]
    amax = max(abs(a) for a in acc)
    ko = 127
    if amax:
        t = amax.bit_length()
        ko = bits - t
        if ko < 0 and amax > (qmax << -ko):
            ko -= 1
    out, values = [], []
    for a in acc:
        mag = abs(a)
        if ko >= 0:
            q = 0 if ko > 40 else mag << ko
        else:
            s = -ko
            q = (mag + (1 << (s - 1)) - 1 + ((mag >> s) & 1)) >> s
        values.append(-q if a < 0 else q)
        out.append((0x80 | q) if (a < 0 and q) else q)
    return sx, sw, math.ldexp(1.0, ko), acc, (bytes(out) if bits == 7 else values)


class Host(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(tt_zkml.abi_version(), tt_zkml.ABI_VERSION)
        self.assertRegex(tt_zkml.version(), r"^\d+\.\d+\.\d+$")

    def test_pot_k(self):
        self.assertEqual(tt_zkml.pot_k(1.0, 8), 6)
        self.assertEqual(tt_zkml.pot_k(127.0, 8), 0)
        self.assertEqual(tt_zkml.pot_k(128.0, 8), -1)
        self.assertEqual(tt_zkml.pot_k(0.0, 8), 127)
        self.assertEqual(tt_zkml.pot_k(1.0, 16), 14)
        self.assertEqual(tt_zkml.pot_k(1.0, 11), 9)  # the 10-bit activations
        self.assertEqual(tt_zkml.pot_k(1024.0, 11), -1)

    def test_errors(self):
        with self.assertRaises(tt_zkml.TtZkmlError) as c:
            tt_zkml.pot_k(1.0, 12)
        self.assertEqual(c.exception.status, tt_zkml.TTZK_ERR_INVALID_ARGUMENT)

    def test_device_count(self):
        self.assertGreaterEqual(tt_zkml.num_devices(), 0)


class OnDevice(unittest.TestCase):
    """Needs a Tenstorrent device. One device for the whole class, opened and closed on the main thread."""

    @classmethod
    def setUpClass(cls):
        cls.dev = tt_zkml.Device(0)

    @classmethod
    def tearDownClass(cls):
        cls.dev.close()

    def test_forward_against_the_reference(self):
        m, k, n = 32, 64, 32
        rng = random.Random(1)
        x = [rng.uniform(-2, 2) for _ in range(m * k)]
        w = [rng.uniform(-1, 1) for _ in range(k * n)]
        with tt_zkml.Model(self.dev, [tt_zkml.Layer(k, n)], dtype="f32") as model:
            model.load_parameters([w])
            t = model.forward(x, m)
        sx, sw, so, acc, out = reference_layer(x, w, m, k, n)
        self.assertEqual(t.scaler_x, sx)
        self.assertEqual(t.layers[0].scaler_w, sw)
        self.assertEqual(t.layers[0].scaler_out, so)
        self.assertEqual(t.layers[0].acc_values(), acc)
        self.assertEqual(t.output, out)

    def test_ten_bit_activations(self):
        m, k, n = 32, 64, 32
        rng = random.Random(7)
        x = [rng.uniform(-2, 2) for _ in range(m * k)]
        w = [rng.uniform(-1, 1) for _ in range(k * n)]
        with tt_zkml.Model(self.dev, [tt_zkml.Layer(k, n)], dtype="f32", activation_bits=10) as model:
            model.load_parameters([w])
            t = model.forward(x, m)
        sx, sw, so, acc, values = reference_layer(x, w, m, k, n, bits=10)
        self.assertEqual(t.activation_bits, 10)
        self.assertEqual(t.scaler_x, sx)
        self.assertEqual(t.layers[0].scaler_w, sw)
        self.assertEqual(t.layers[0].scaler_out, so)
        self.assertEqual(t.layers[0].acc_values(), acc)
        self.assertEqual(t.output_values(), values)
        self.assertEqual(len(t.output), 0)
        self.assertGreater(max(abs(v) for v in values), 127)
        # the default is 7 bits, and its values are the bytes'
        with tt_zkml.Model(self.dev, [tt_zkml.Layer(k, n)], dtype="f32") as model:
            model.load_parameters([w])
            t7 = model.forward(x, m)
        self.assertEqual(t7.activation_bits, 7)
        self.assertEqual(t7.output, reference_layer(x, w, m, k, n)[4])
        self.assertEqual(t7.output_values(), [-(b & 0x7F) if b & 0x80 else b for b in t7.output])
        # refused: another width, more than 2048 inputs
        for layers, bits in [([tt_zkml.Layer(k, n)], 8), ([tt_zkml.Layer(2080, 32)], 10)]:
            with self.assertRaises((tt_zkml.TtZkmlError, ValueError)):
                tt_zkml.Model(self.dev, layers, dtype="f32", activation_bits=bits)

    def test_ten_bit_table_activations_and_softmax(self):
        rng = random.Random(9)
        w0 = [rng.uniform(-1, 1) for _ in range(64 * 64)]
        w1 = [rng.uniform(-1, 1) for _ in range(64 * 32)]
        x = [rng.uniform(-2, 2) for _ in range(32 * 64)]
        layers = [tt_zkml.Layer(64, 64, activation="gelu"), tt_zkml.Layer(64, 32, activation="softmax")]
        with tt_zkml.Model(self.dev, layers, dtype="f32", activation_bits=10) as model:
            model.load_parameters([w0, w1])
            t = model.forward(x, 32)
        self.assertEqual(t.output_exponent, 10)  # probabilities in units of 1/1024
        values = t.output_values()
        self.assertEqual(len(values), 32 * 32)
        self.assertTrue(all(0 <= v <= 1023 for v in values))
        for i in range(32):
            self.assertLessEqual(abs(sum(values[i * 32:(i + 1) * 32]) - 1024), 17)  # each of the 32 values is rounded
        # against the float network: the largest probability of every row is within a few percent
        def gelu(v):
            return 0.5 * v * (1.0 + math.tanh(0.7978845608 * v * (1.0 + 0.044715 * v * v)))
        worst = 0.0
        for i in range(32):
            h = [gelu(sum(x[i * 64 + k] * w0[k * 64 + j] for k in range(64))) for j in range(64)]
            z = [sum(h[k] * w1[k * 32 + j] for k in range(64)) for j in range(32)]
            top = max(z)
            e = [math.exp(v - top) for v in z]
            p = [v / sum(e) for v in e]
            worst = max(worst, max(abs(p[j] - values[i * 32 + j] / 1024) for j in range(32)))
        self.assertLess(worst, 0.2)
        with tt_zkml.Model(self.dev, [tt_zkml.Layer(64, 64, activation="sigmoid")], dtype="f32", activation_bits=10) as model:
            model.load_parameters([w0])
            s = model.forward(x, 32)
        self.assertEqual(s.output_exponent, 10)
        self.assertTrue(all(0 <= v <= 1023 for v in s.output_values()))
        self.assertGreater(max(s.output_values()), 127)

    def test_bias_and_skip_connections(self):
        """A residual network with biases against the float network; the integer arithmetic itself is checked bit for bit in the C++ tests."""
        rng = random.Random(11)
        n, m = 64, 32
        dims = [(n, n), (n, n), (n, n), (n, 32)]
        ws = [[rng.uniform(-0.3, 0.3) for _ in range(k * o)] for k, o in dims]
        bs = [[rng.uniform(-0.5, 0.5) for _ in range(o)] for _, o in dims]
        x = [rng.uniform(-1, 1) for _ in range(m * n)]
        layers = [
            tt_zkml.Layer(n, n, relu=True, bias=True),
            tt_zkml.Layer(n, n, relu=True, bias=True),
            tt_zkml.Layer(n, n, relu=True, bias=True, skip_from=0),  # relu(F(h0) + h0)
            tt_zkml.Layer(n, 32, bias=True),
        ]
        ref = []
        for i in range(m):
            h = x[i * n:(i + 1) * n]
            outs = []
            for l, (k, o) in enumerate(dims):
                z = [sum(h[a] * ws[l][a * o + j] for a in range(k)) + bs[l][j] for j in range(o)]
                if l == 2:
                    z = [z[j] + outs[0][j] for j in range(o)]
                h = [max(v, 0.0) for v in z] if l < 3 else z
                outs.append(h)
            ref.extend(h)
        scale = max(abs(v) for v in ref)
        for bits, tolerance in ((7, 0.12), (10, 0.03)):
            with tt_zkml.Model(self.dev, layers, dtype="f32", activation_bits=bits) as model:
                model.load_parameters(ws, bs)
                t = model.forward(x, m)
                with self.assertRaises(ValueError):
                    model.load_parameters(ws)  # the biases are missing
            got = [v / 2.0 ** t.output_exponent for v in t.output_values()]
            worst = max(abs(g - r) for g, r in zip(got, ref))
            self.assertLess(worst, tolerance * scale, f"{bits} bits: off by {worst}, the largest output is {scale}")
        # without the biases and the skip the output is another one (the options reach the device)
        plain = [tt_zkml.Layer(n, n, relu=True), tt_zkml.Layer(n, n, relu=True), tt_zkml.Layer(n, n, relu=True), tt_zkml.Layer(n, 32)]
        with tt_zkml.Model(self.dev, plain, dtype="f32") as model:
            model.load_parameters(ws)
            p = model.forward(x, m)
        other = [v / 2.0 ** p.output_exponent for v in p.output_values()]
        self.assertGreater(max(abs(g - r) for g, r in zip(other, ref)), 0.2 * scale)
        # refused: a skip from a later layer, from a layer of another width
        for bad in ([tt_zkml.Layer(n, n, skip_from=0)], [tt_zkml.Layer(n, 32), tt_zkml.Layer(32, 64, skip_from=0)]):
            with self.assertRaises(tt_zkml.TtZkmlError):
                tt_zkml.Model(self.dev, bad, dtype="f32")

    def test_two_layers(self):
        rng = random.Random(2)
        w0 = [rng.uniform(-1, 1) for _ in range(64 * 128)]
        w1 = [rng.uniform(-1, 1) for _ in range(128 * 32)]
        x = [rng.uniform(-2, 2) for _ in range(64 * 64)]
        with tt_zkml.Model(self.dev, [tt_zkml.Layer(64, 128, relu=True), tt_zkml.Layer(128, 32)], dtype="bf16") as model:
            model.load_parameters([w0, w1])
            t = model.forward(x, 64)
            again = model.forward(x, 64)
            with self.assertRaises(tt_zkml.TtZkmlError):
                model.forward(x, 16)  # not a multiple of 32
        self.assertEqual(len(t.layers), 2)
        self.assertEqual(len(t.output), 64 * 32)
        self.assertEqual(len(t.acc(0)), 64 * 128)
        self.assertEqual(t.output, again.output)  # deterministic

    def test_table_activations(self):
        rng = random.Random(3)
        layers = [
            tt_zkml.Layer(64, 64, activation="gelu"),
            tt_zkml.Layer(64, 32, activation="leaky_relu", leaky_slope=0.2),
            tt_zkml.Layer(32, 32, activation="tanh"),
        ]
        ws = [[rng.uniform(-1, 1) for _ in range(l.in_features * l.out_features)] for l in layers]
        x = [rng.uniform(-2, 2) for _ in range(32 * 64)]
        with tt_zkml.Model(self.dev, layers, dtype="f32") as model:
            model.load_parameters(ws)
            t = model.forward(x, 32)
        self.assertEqual(t.output_exponent, 7)  # a tanh output is in units of 1/128
        values = t.dequantized_output()
        self.assertEqual(len(values), 32 * 32)
        self.assertTrue(all(-1.0 < v < 1.0 for v in values))
        self.assertTrue(any(v < 0 for v in values) and any(v > 0 for v in values))
        with self.assertRaises(ValueError):
            tt_zkml.Model(self.dev, [tt_zkml.Layer(32, 32, activation="hardswish")])
        with self.assertRaises(ValueError):
            tt_zkml.Model(self.dev, [tt_zkml.Layer(32, 32, relu=True, activation="tanh")])
        with self.assertRaises(TypeError):  # the third positional argument is `relu`, not the activation
            tt_zkml.Model(self.dev, [tt_zkml.Layer(32, 32, "tanh")])
        with self.assertRaises(tt_zkml.TtZkmlError):
            tt_zkml.Model(self.dev, [tt_zkml.Layer(32, 32, activation="leaky_relu", leaky_slope=2.0)])

    def test_softmax(self):
        rng = random.Random(4)
        layers = [tt_zkml.Layer(64, 64, relu=True), tt_zkml.Layer(64, 96, activation="softmax")]
        ws = [[rng.uniform(-1, 1) for _ in range(l.in_features * l.out_features)] for l in layers]
        x = [rng.uniform(-2, 2) for _ in range(64 * 64)]
        with tt_zkml.Model(self.dev, layers, dtype="bf16") as model:
            model.load_parameters(ws)
            t = model.forward(x, 64)
        self.assertEqual(t.output_exponent, 7)
        probabilities = t.dequantized_output()
        for i in range(64):
            row = probabilities[i * 96 : (i + 1) * 96]
            self.assertTrue(all(0.0 <= p < 1.0 for p in row))
            self.assertAlmostEqual(sum(row), 1.0, delta=0.4)  # 96 values rounded to 1/128 each
        with self.assertRaises(tt_zkml.TtZkmlError):  # at most 1024 classes
            tt_zkml.Model(self.dev, [tt_zkml.Layer(32, 1056, activation="softmax")])

    def test_bad_chain(self):
        with self.assertRaises(tt_zkml.TtZkmlError):
            tt_zkml.Model(self.dev, [tt_zkml.Layer(64, 128), tt_zkml.Layer(64, 32)])


if __name__ == "__main__":
    unittest.main()
