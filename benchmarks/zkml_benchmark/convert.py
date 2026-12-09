#!/usr/bin/env python3
"""The fully connected MNIST networks of ZKML-Benchmark (https://github.com/Guy1m0/ZKML-Benchmark), with their trained weights, as raw
files for the two benchmark programs (../README.md).

    python3 convert.py        # upstream/ (the repository at the revision below), models/, data_*/

The networks (PyTorch state dictionaries in upstream/models/input-dense*/<name>.pth): dense layers WITH bias, ReLU on the hidden layers.
Upstream ends them in a softmax; as in its circom circuits, what is proven here are the 10 outputs of the last layer, and the class is the
largest of them. 196 inputs are the 28 x 28 image reduced to 14 x 14 as upstream does it (bilinear, which at this factor is the mean of
every 2 x 2 block).

Every network is written twice:
    models/<name>/         for tt-zkml: every width padded with zeros to a multiple of 32 (zero weights, zero bias), which leaves the 10
                           outputs as they are in floats; `outputs 10` in meta.txt says that only they count
    models/<name>_exact/   for LuminAIR: the widths as they are
and the test set likewise (data_<inputs>/ padded, data_<inputs>_exact/ not). The weights are upstream's (GPL-3.0) and are not in git.
"""
import os
import subprocess

import numpy as np
import torch
import torchvision

HERE = os.path.dirname(os.path.abspath(__file__))
UPSTREAM = "https://github.com/Guy1m0/ZKML-Benchmark.git"
REVISION = "a525e240b2100bf903561396cfc1aff88c404455"
MODELS = {
    "196_25_10": "input-dense-dense",
    "784_56_10": "input-dense-dense",
    "196_24_14_10": "input-dense-dense-dense",
}
CLASSES = 10


def pad32(n):
    return (n + 31) // 32 * 32


def fetch():
    up = os.path.join(HERE, "upstream")
    if not os.path.isdir(os.path.join(up, ".git")):
        os.makedirs(up, exist_ok=True)
        subprocess.run(["git", "init", "-q"], cwd=up, check=True)
        subprocess.run(["git", "remote", "add", "origin", UPSTREAM], cwd=up, check=True)
    head = subprocess.run(["git", "rev-parse", "-q", "--verify", "HEAD"], cwd=up, capture_output=True, text=True).stdout.strip()
    if head != REVISION:
        subprocess.run(["git", "fetch", "-q", "--depth", "1", "origin", REVISION], cwd=up, check=True)
        subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=up, check=True)
    return up


def write_data(inputs, x, y):
    for suffix, width in (("", pad32(inputs)), ("_exact", inputs)):
        d = os.path.join(HERE, f"data_{inputs}{suffix}")
        os.makedirs(d, exist_ok=True)
        out = torch.zeros(x.shape[0], width)
        out[:, :inputs] = x
        out.numpy().astype("<f4").tofile(os.path.join(d, "test_x.f32"))
        y.numpy().astype(np.uint8).tofile(os.path.join(d, "test_y.u8"))


def write_model(name, suffix, dims, layers, acc, n):
    """`layers`: (weight [in, out], bias [out]) in floats, of the widths `dims` (padded with zeros if `dims` is wider)."""
    out = os.path.join(HERE, "models", name + suffix)
    os.makedirs(out, exist_ok=True)
    for l, (w, b) in enumerate(layers):
        wp = torch.zeros(dims[l], dims[l + 1])
        wp[: w.shape[0], : w.shape[1]] = w
        bp = torch.zeros(dims[l + 1])
        bp[: b.shape[0]] = b
        wp.numpy().astype("<f4").tofile(os.path.join(out, f"w{l}.f32"))  # [in, out] row-major, as both programs take it
        bp.numpy().astype("<f4").tofile(os.path.join(out, f"b{l}.f32"))
    with open(os.path.join(out, "meta.txt"), "w") as f:
        f.write(f"dims {','.join(map(str, dims))}\nlast none\noutputs {CLASSES}\nclasses {CLASSES}\ntest_samples {n}\n")
        f.write(f"float32_test_accuracy {acc:.6f}\nsource {UPSTREAM} {REVISION} models/{MODELS[name]}/{name}.pth\n")


def main():
    up = fetch()
    ds = torchvision.datasets.MNIST(os.path.join(HERE, "..", "mnist", "data"), train=False, download=True)
    n = (len(ds.data) // 32) * 32  # whole batches of 32
    x784 = (ds.data.reshape(-1, 784).float() / 255.0)[:n]
    y = ds.targets.clone()[:n]
    # upstream's reduction (models/mnist_dnn.ipynb)
    x196 = torch.nn.functional.interpolate(x784.view(-1, 1, 28, 28), size=(14, 14), mode="bilinear", align_corners=False).reshape(-1, 196)
    data = {784: x784, 196: x196}
    for inputs, x in data.items():
        write_data(inputs, x, y)
    for name, folder in MODELS.items():
        sd = torch.load(os.path.join(up, "models", folder, name + ".pth"), weights_only=True, map_location="cpu")
        dims = [int(d) for d in name.split("_")]
        layers = [(sd[f"fc{l + 1}.weight"].float().t().contiguous(), sd[f"fc{l + 1}.bias"].float()) for l in range(len(dims) - 1)]
        for l, (w, b) in enumerate(layers):
            assert tuple(w.shape) == (dims[l], dims[l + 1]) and tuple(b.shape) == (dims[l + 1],), (name, l, w.shape, b.shape)
        h = data[dims[0]]
        for l, (w, b) in enumerate(layers):
            h = h @ w + b
            if l + 1 < len(layers):
                h = torch.relu(h)
        acc = (h.argmax(1) == y).float().mean().item()
        write_model(name, "", [pad32(d) for d in dims], layers, acc, n)
        write_model(name, "_exact", dims, layers, acc, n)
        params = sum(w.numel() + b.numel() for w, b in layers)
        print(f"{name}: {len(layers)} layers, {params} parameters, test accuracy {100 * acc:.2f} % on {n} images")


if __name__ == "__main__":
    main()
