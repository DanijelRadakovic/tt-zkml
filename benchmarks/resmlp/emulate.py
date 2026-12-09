#!/usr/bin/env python3
"""What tt-zkml's arithmetic would do to a pretrained ResMLP (ImageNet, timm): an EMULATION in software, not a run on the device.

ResMLP (Touvron et al., 2021) is an all-MLP image classifier: a linear patch embedding, then blocks of (a linear layer across the 196
patches) and (a two-layer MLP with GELU on the 384 channels of every patch), each with a skip connection, a per-channel scale and shift in
place of a normalization, a mean over the patches and a linear classifier. tt-zkml cannot run it today: it has no bias, no skip
connection, no layer along the patch axis. This script answers the question that comes before building those: if they existed with
tt-zkml's number format, would the accuracy of the network survive?

The emulated arithmetic (`Scheme`): every tensor is an integer of `act` bits of magnitude (weights: `weight` bits) with a power-of-two
scale of its own, chosen from its largest value (`per_channel`: a weight tensor has a scale per output column instead, which tt-zkml does
not have); a layer is an exact integer matmul into a wide accumulator plus an integer bias, then a
requantization (round to nearest even) with the scale of that accumulator; GELU is tt-zkml's table (its tanh form, the exponent clamped to
the range of the tables); a skip connection adds two tensors at the finer of their two scales and requantizes. The scale and the shift of
the network are folded into the neighbouring linear layers; the per-channel scale after the patch-axis layer is a layer with a diagonal
matrix. The scales of the activations are found per batch of 8 images, as the device finds them per call.

Also: `q12`, fixed point with 12 fractional bits for every value and weight, which is how LuminAIR represents numbers (its operators for
GELU are not emulated: the exact GELU is rounded to 12 bits).

    python3 emulate.py [images=1000] [models=12,24,36]
Images: the validation split of Imagenette (10 of the 1000 ImageNet classes, full ImageNet labels), in data/.
"""
import glob
import math
import os
import sys

import timm
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(False)
F = torch.float64
GELU_C1, GELU_C2 = math.sqrt(2 / math.pi), 0.044715
E_MIN, E_MAX = -3, 15  # the exponents tt-zkml's activation tables are generated for


def rne(v):
    return torch.round(v)  # torch.round is round-half-to-even


class Scheme:
    """Integers with a power-of-two scale per tensor: value = q * 2^-e, |q| <= limit."""

    def __init__(self, name, act, weight, per_channel=False):
        self.name, self.act, self.weight, self.per_channel = name, 2**act - 1, 2**weight - 1, per_channel

    @staticmethod
    def exponent(absmax, limit):
        if absmax == 0:
            return 0
        k = math.floor(math.log2(limit / absmax))
        while absmax * 2.0 ** (k + 1) <= limit:  # (the logarithm may be one off at the edge)
            k += 1
        while absmax * 2.0**k > limit:
            k -= 1
        return k

    def quant(self, v, limit):
        k = self.exponent(v.abs().max().item(), limit)
        return rne(v * 2.0**k), k

    def requant(self, acc, e):
        """An accumulator at exponent e -> an activation with `act` bits."""
        k = self.exponent(acc.abs().max().item(), self.act)
        return rne(acc * 2.0**k), e + k

    def quant_columns(self, w):
        """A scale per output column of w [K, N]: (integers, exponents [N])."""
        k = torch.tensor([self.exponent(c, self.weight) for c in w.abs().amax(0).tolist()], dtype=F)
        return rne(w * 2.0**k), k

    def requant_columns(self, acc, e):
        """An accumulator whose last axis has an exponent each (e [N]) -> an activation at one exponent."""
        out = self.exponent((acc * 2.0**-e).abs().max().item(), self.act)
        return rne(acc * 2.0 ** (out - e)), out

    def channels(self, x, w, b):
        """x [..., K] (q, e) times w [K, N] plus b [N] or [P, N]."""
        q, e = x
        if self.per_channel:
            wq, kw = self.quant_columns(w)
            acc = q @ wq
            if b is not None:
                acc = acc + rne(b * 2.0 ** (e + kw))
            return self.requant_columns(acc, e + kw)
        wq, kw = self.quant(w, self.weight)
        acc = q @ wq
        if b is not None:
            acc = acc + rne(b * 2.0 ** (e + kw))
        return self.requant(acc, e + kw)

    def tokens(self, x, a):
        """x [B, P, C]: out[b, p', c] = sum_p a[p', p] x[b, p, c]."""
        q, e = x
        aq, ka = self.quant(a, self.weight)
        return self.requant(torch.einsum("qp,bpc->bqc", aq, q), e + ka)

    def scale(self, x, g, b):
        """Per channel: x * g + b (b [P, C]): a layer with a diagonal matrix."""
        q, e = x
        if self.per_channel:
            gq, kg = self.quant_columns(g[None, :])
            return self.requant_columns(q * gq[0] + rne(b * 2.0 ** (e + kg)), e + kg)
        gq, kg = self.quant(g, self.weight)
        return self.requant(q * gq + rne(b * 2.0 ** (e + kg)), e + kg)

    def gelu(self, x):
        q, e = x
        ec = min(max(e, E_MIN), E_MAX)
        v = q * 2.0**-ec
        return rne(q * (1 + torch.tanh(GELU_C1 * v * (1 + GELU_C2 * v * v))) / 2), e

    def add(self, x, y):
        (a, ea), (b, eb) = x, y
        e = max(ea, eb)
        return self.requant(a * 2.0 ** (e - ea) + b * 2.0 ** (e - eb), e)

    def input(self, v):
        q, k = self.quant(v, self.act)
        return q, k

    def value(self, x):
        return x[0] * 2.0 ** -x[1]


class Fixed:
    """Fixed point with `bits` fractional bits for every value and weight (LuminAIR's representation)."""

    def __init__(self, name, bits):
        self.name, self.s = name, 2.0**bits

    def r(self, v):
        return rne(v * self.s) / self.s

    def channels(self, x, w, b):
        acc = x @ self.r(w)
        return self.r(acc if b is None else acc + self.r(b))

    def tokens(self, x, a):
        return self.r(torch.einsum("qp,bpc->bqc", self.r(a), x))

    def scale(self, x, g, b):
        return self.r(x * self.r(g) + self.r(b))

    def gelu(self, x):
        return self.r(torch.nn.functional.gelu(x))

    def add(self, x, y):
        return x + y

    def input(self, v):
        return self.r(v)

    def value(self, x):
        return x


class Float(Fixed):
    def __init__(self):
        self.name = "float64"

    def r(self, v):
        return v


def folded(model):
    """The network as the layers the schemes run: the scales and shifts folded into the linear layers."""
    d = lambda t: t.detach().to(F)
    net = {"stem_w": d(model.stem.proj.weight).reshape(model.stem.proj.out_channels, -1).t(), "stem_b": d(model.stem.proj.bias), "blocks": []}
    for b in model.blocks:
        a1, b1, ls1 = d(b.norm1.alpha).flatten(), d(b.norm1.beta).flatten(), d(b.ls1).flatten()
        a2, b2, ls2 = d(b.norm2.alpha).flatten(), d(b.norm2.beta).flatten(), d(b.ls2).flatten()
        A, bA = d(b.linear_tokens.weight), d(b.linear_tokens.bias)
        w1, c1 = d(b.mlp_channels.fc1.weight).t(), d(b.mlp_channels.fc1.bias)
        w2, c2 = d(b.mlp_channels.fc2.weight).t(), d(b.mlp_channels.fc2.bias)
        net["blocks"].append({
            "A": A,
            "g": ls1 * a1,                                                    # per channel, after the patch-axis layer
            "gb": ls1[None, :] * (b1[None, :] * A.sum(1)[:, None] + bA[:, None]),  # [P, C]
            "w1": a2[:, None] * w1, "c1": b2 @ w1 + c1,
            "w2": w2 * ls2[None, :], "c2": c2 * ls2,
        })
    an, bn = d(model.norm.alpha).flatten(), d(model.norm.beta).flatten()
    wh, bh = d(model.head.weight).t(), d(model.head.bias)
    net["head_w"], net["head_b"] = an[:, None] * wh, bn @ wh + bh
    return net


def forward(s, net, patches):
    """patches [B, P, 768] (float) -> logits [B, 1000] (float)."""
    x = s.channels(s.input(patches), net["stem_w"], net["stem_b"])
    P = patches.shape[1]
    for b in net["blocks"]:
        x = s.add(x, s.scale(s.tokens(x, b["A"]), b["g"], b["gb"]))
        x = s.add(x, s.channels(s.gelu(s.channels(x, b["w1"], b["c1"])), b["w2"], b["c2"]))
    pooled = s.tokens(x, torch.full((1, P), 1.0 / P, dtype=F))  # the mean over the patches, as a layer
    logits = s.channels(pooled, net["head_w"], net["head_b"])
    return s.value(logits)[:, 0, :]


def main():
    n_images = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    depths = sys.argv[2].split(",") if len(sys.argv) > 2 else ["12", "24", "36"]
    wnids = timm.data.ImageNetInfo("imagenet-1k").label_names()
    files = sorted(glob.glob(os.path.join(HERE, "data", "imagenette2-320", "val", "*", "*.JPEG")))
    g = torch.Generator().manual_seed(7)
    files = [files[i] for i in torch.randperm(len(files), generator=g)[:n_images]]
    labels = torch.tensor([wnids.index(os.path.basename(os.path.dirname(f))) for f in files])
    schemes = [
        Float(),
        Scheme("8 bits, a scale per tensor (tt-zkml)", 7, 7),
        Scheme("8 bits, a scale per weight column", 7, 7, per_channel=True),
        Scheme("10-bit act., 7-bit weights, per tensor", 10, 7),
        Scheme("10-bit act., 8-bit weights, per tensor", 10, 8),
        Scheme("10-bit act., 8-bit weights, per column", 10, 8, per_channel=True),
        Fixed("fixed point, 12 fractional bits", 12),
    ]
    for depth in depths:
        name = f"resmlp_{depth}_224.fb_in1k"
        model = timm.create_model(name, pretrained=True).eval()
        tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
        net = folded(model)
        right = {s.name: 0 for s in schemes}
        same = {s.name: 0 for s in schemes}
        se = {s.name: 0.0 for s in schemes}
        sr, right_torch = 0.0, 0
        for i in range(0, len(files), 8):
            imgs = torch.stack([tf(Image.open(f).convert("RGB")) for f in files[i:i + 8]])
            y = labels[i:i + 8]
            right_torch += (model(imgs).argmax(1) == y).sum().item()
            # the patches as the stem's convolution sees them: [B, 196, 3 * 16 * 16], channel-major inside a patch
            p = imgs.to(F).unfold(2, 16, 16).unfold(3, 16, 16).permute(0, 2, 3, 1, 4, 5).reshape(imgs.shape[0], 196, 768)
            ref = None
            for s in schemes:
                out = forward(s, net, p)
                if ref is None:
                    ref = out
                    sr += (ref**2).sum().item()
                right[s.name] += (out.argmax(1) == y).sum().item()
                same[s.name] += (out.argmax(1) == ref.argmax(1)).sum().item()
                se[s.name] += ((out - ref) ** 2).sum().item()
        n = len(files)
        layers = 1 + 4 * len(model.blocks) + 2
        print(f"resmlp_{depth}: {len(model.blocks)} blocks ({layers} quantized linear layers, {2 * len(model.blocks)} skip additions), {n} images, timm float32 top-1 {100 * right_torch / n:.2f} %")
        for s in schemes:
            print(f"  {s.name:40s} top-1 {100 * right[s.name] / n:6.2f} %   same class as float {100 * same[s.name] / n:6.2f} %   "
                  f"error of the logits {100 * math.sqrt(se[s.name] / sr):7.3f} %", flush=True)


if __name__ == "__main__":
    main()
