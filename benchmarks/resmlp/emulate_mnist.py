#!/usr/bin/env python3
"""The trained MNIST networks of ../mnist (plain fully connected, no bias, ReLU) with the emulated arithmetic of emulate.py: what more bits
for the activations would give. The row "7 + 7" is what the device does today and can be compared with ../results/mnist.md.

    python3 emulate_mnist.py [models...]
"""
import os
import sys

import numpy as np
import torch

import emulate as E

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, "..", "mnist")
torch.set_grad_enabled(False)


def main():
    names = sys.argv[1:] or ["mlp_128_64", "deep_8", "deep_32", "deep_128", "deep_512", "deep_1000"]
    x = torch.from_numpy(np.fromfile(os.path.join(M, "data", "test_x.f32"), dtype="<f4").reshape(-1, 800)).to(E.F)
    y = torch.from_numpy(np.fromfile(os.path.join(M, "data", "test_y.u8"), dtype=np.uint8).astype(np.int64))
    schemes = [E.Float(), E.Scheme("7-bit activations, 7-bit weights (today)", 7, 7), E.Scheme("10-bit activations, 7-bit weights", 10, 7),
               E.Scheme("10-bit activations, 8-bit weights", 10, 8)]
    for name in names:
        d = os.path.join(M, "models", name)
        dims = [int(v) for v in open(os.path.join(d, "meta.txt")).readline().split()[1].split(",")]
        ws = [torch.from_numpy(np.fromfile(os.path.join(d, f"w{l}.f32"), dtype="<f4").reshape(dims[l], dims[l + 1])).to(E.F) for l in range(len(dims) - 1)]
        right = {s.name: 0 for s in schemes}
        for i in range(0, len(x), 32):  # batches of 32, as on the device: the scales of the activations are per batch
            for s in schemes:
                h = s.input(x[i:i + 32])
                for l, w in enumerate(ws):
                    h = s.channels(h, w, None)
                    if l + 1 < len(ws):  # ReLU
                        h = (h[0].clamp(min=0), h[1]) if isinstance(h, tuple) else h.clamp(min=0)
                right[s.name] += (s.value(h).argmax(1) == y[i:i + 32]).sum().item()
        print(f"{name}: {len(ws)} layers, {len(x)} images", flush=True)
        for s in schemes:
            print(f"  {s.name:42s} accuracy {100 * right[s.name] / len(x):6.2f} %", flush=True)


if __name__ == "__main__":
    main()
