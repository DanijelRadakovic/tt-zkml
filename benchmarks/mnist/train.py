#!/usr/bin/env python3
"""Trains the MNIST networks of the comparison (../README.md) in floats and writes them, and the test set, as raw files for the two
benchmark programs.

Fully connected layers WITHOUT bias (tt-zkml has none), ReLU on the hidden layers, a softmax over the outputs. The 784 pixels are padded
with zeros to 800 inputs and the network has 32 outputs, of which only the first 10 are ever a target (widths are multiples of 32).

    python3 train.py                 # all networks that are not there yet -> models/<name>/, data/
    python3 train.py mlp_128_64      # one

A deep network (8 layers and more) has hidden layers of one width that start as the identity plus a little noise: without bias,
normalization or skip connections that is what lets the signal and the gradients through at all. It is trained from there like the others.
"""
import os
import sys
import time

import numpy as np
import torch
import torchvision

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS, OUTPUTS, CLASSES = 800, 32, 10
# name: (hidden widths, epochs, learning rate)
NETWORKS = {
    "mlp_128_64": ([128, 64], 8, 1e-3),
    "mlp_256_128": ([256, 128], 8, 1e-3),
    "deep_8": ([64] * 7, 8, 1e-3),
    "deep_32": ([64] * 31, 8, 5e-4),
    "deep_128": ([64] * 127, 8, 2e-4),
    "deep_512": ([64] * 511, 8, 1e-4),
    "deep_1000": ([64] * 999, 8, 5e-5),
}


def load(train):
    ds = torchvision.datasets.MNIST(os.path.join(HERE, "data"), train=train, download=True)
    x = ds.data.reshape(-1, 784).float() / 255.0
    x = torch.cat([x, torch.zeros(x.shape[0], INPUTS - 784)], dim=1)
    return x, ds.targets.clone()


class Net(torch.nn.Module):
    def __init__(self, hidden):
        super().__init__()
        dims = [INPUTS] + hidden + [OUTPUTS]
        self.layers = torch.nn.ModuleList(torch.nn.Linear(a, b, bias=False) for a, b in zip(dims[:-1], dims[1:]))
        if len(hidden) >= 7:
            for layer in self.layers[1:-1]:
                with torch.no_grad():
                    layer.weight.copy_(torch.eye(layer.out_features, layer.in_features) + 0.01 * torch.randn_like(layer.weight))

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = torch.relu(layer(x))
        return self.layers[-1](x)


def accuracy(net, x, y):
    with torch.no_grad():
        return (torch.cat([net(x[i:i + 2000]).argmax(1) for i in range(0, len(x), 2000)]) == y).float().mean().item()


def main():
    torch.manual_seed(7)
    names = sys.argv[1:] or list(NETWORKS)
    xtr, ytr = load(True)
    xte, yte = load(False)
    data = os.path.join(HERE, "data")
    n = (len(xte) // 32) * 32  # whole batches of 32
    xte[:n].numpy().astype("<f4").tofile(os.path.join(data, "test_x.f32"))
    yte[:n].numpy().astype(np.uint8).tofile(os.path.join(data, "test_y.u8"))
    for name in names:
        out = os.path.join(HERE, "models", name)
        if os.path.exists(os.path.join(out, "meta.txt")) and len(sys.argv) == 1:
            print(f"{name}: already there")
            continue
        hidden, epochs, lr = NETWORKS[name]
        net = Net(hidden)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(xtr) // 128))
        t0 = time.time()
        for epoch in range(epochs):
            perm = torch.randperm(len(xtr))
            for i in range(0, len(xtr) - 127, 128):
                idx = perm[i:i + 128]
                loss = torch.nn.functional.cross_entropy(net(xtr[idx]), ytr[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
            print(f"{name}: epoch {epoch + 1}/{epochs}, loss {loss.item():.4f}, test accuracy {100 * accuracy(net, xte, yte):.2f} %, {time.time() - t0:.0f} s", flush=True)
        acc = accuracy(net, xte[:n], yte[:n])
        os.makedirs(out, exist_ok=True)
        dims = [INPUTS] + hidden + [OUTPUTS]
        for l, layer in enumerate(net.layers):
            # [in, out] row-major, as both programs take it
            layer.weight.detach().t().contiguous().numpy().astype("<f4").tofile(os.path.join(out, f"w{l}.f32"))
        with open(os.path.join(out, "meta.txt"), "w") as f:
            f.write(f"dims {','.join(map(str, dims))}\nclasses {CLASSES}\ntest_samples {n}\nfloat32_test_accuracy {acc:.6f}\nepochs {epochs}\nlr {lr}\n")
        print(f"{name}: {len(dims) - 1} layers, test accuracy {100 * acc:.2f} % on {n} images", flush=True)


if __name__ == "__main__":
    main()
