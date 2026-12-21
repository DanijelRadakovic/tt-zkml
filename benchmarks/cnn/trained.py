#!/usr/bin/env python3
"""Trained weights and a labelled test set for the networks of cnn/ (README.md): for `tt-zkml-bench cnn-accuracy`.

    python3 cnn/trained.py lenet5            # trains LeNet-5 on MNIST here
    python3 cnn/trained.py resnet20          # trains ResNet-20 on CIFAR-10 here (EPOCHS, default 40)
    python3 cnn/trained.py vgg16-cifar       # trains VGG16 on CIFAR-10 here (EPOCHS, default 30)
    python3 cnn/trained.py vgg16-imagenet    # torchvision's weights (IMAGENET1K_V1); also vgg11-, vgg13-, vgg19-imagenet
    python3 cnn/trained.py resnet50          # the same for a ResNet; also resnet18-, resnet34-, resnet101-, resnet152-imagenet
    IMAGENET_DIR=/data/imagenet-1k IMAGES=10000 python3 cnn/trained.py vgg16-imagenet
                                             # the test set: the validation set of ImageNet (the parquet files of the Hugging Face
                                             # dataset ILSVRC/imagenet-1k in $IMAGENET_DIR/data); without, ImageNetV2

Writes cnn/trained/<model>/: the weights and biases of every layer of the model of ../tt-zkml-bench/src/cnn.rs in its order
and layout (`w<layer>.f32`: [inputs][outputs], an input feature of a convolution is (channel, ky, kx); `b<layer>.f32`), a batch
normalization folded into the convolution in front of it; the test images as bytes (`test.u8`: [images][h][w][c]), their labels
(`labels.u16`), the outputs of the float network on them (`logits.f32`), and `meta.txt`.

The networks are built here exactly as cnn.rs builds them (the same layers in the same order): the float network of this file
is the reference the card is compared with. The datasets come from torchvision (MNIST, CIFAR-10) and from the public copy of
ImageNetV2 on Hugging Face (10,000 new test images of the classes of ImageNet; the validation set of ImageNet itself needs an account).
Environment: EPOCHS, IMAGES (how many test images are written; default: all, 2000 for ImageNetV2), THREADS.
"""
import os
import sys
import tarfile
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "trained")
DATA = os.path.join(OUT, "data")
CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MNIST_MEAN, MNIST_STD = (0.1307,), (0.3081,)


def conv_bn(c, n, k, stride=1, pad=0):
    return nn.Sequential(nn.Conv2d(c, n, k, stride, pad, bias=False), nn.BatchNorm2d(n))


class LeNet5(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(1, 6, 5, padding=2), nn.Conv2d(6, 16, 5)
        self.f1, self.f2, self.f3 = nn.Linear(400, 120), nn.Linear(120, 84), nn.Linear(84, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return self.f3(F.relu(self.f2(F.relu(self.f1(x.flatten(1))))))

    def layers(self):  # (layer of cnn.rs, module)
        return [(0, self.c1), (2, self.c2), (4, self.f1), (5, self.f2), (6, self.f3)]


class ResNet20(nn.Module):
    """As `resnet20` of cnn.rs: a block is relu(bn(conv(relu(bn(conv(x))))) + shortcut(x)); the shortcut of the first block of
    the second and the third group is a 1 x 1 convolution with the stride 2."""

    def __init__(self):
        super().__init__()
        self.stem = conv_bn(3, 16, 3, 1, 1)
        self.blocks = nn.ModuleList()
        c = 16
        for group in range(3):
            for block in range(3):
                down = block == 0 and group > 0
                n = 2 * c if down else c
                self.blocks.append(nn.ModuleDict({
                    "a": conv_bn(c, n, 3, 2 if down else 1, 1), "b": conv_bn(n, n, 3, 1, 1),
                    **({"p": conv_bn(c, n, 1, 2, 0)} if down else {})}))
                c = n
        self.fc = nn.Linear(c, 10)

    def forward(self, x):
        x = F.relu(self.stem(x))
        for blk in self.blocks:
            y = blk["b"](F.relu(blk["a"](x)))
            x = F.relu(y + (blk["p"](x) if "p" in blk else x))
        return self.fc(x.mean((2, 3)))

    def layers(self):
        out, l = [(0, self.stem)], 1
        for blk in self.blocks:
            if "p" in blk:
                out += [(l, blk["p"]), (l + 1, blk["a"]), (l + 2, blk["b"])]
                l += 3
            else:
                out += [(l, blk["a"]), (l + 1, blk["b"])]
                l += 2
        return out + [(l + 1, self.fc)]  # (layer l is the average: its weights are 1 / positions, made by cnn.rs)


VGG = {
    11: [64, 0, 128, 0, 256, 256, 0, 512, 512, 0, 512, 512, 0],
    13: [64, 64, 0, 128, 128, 0, 256, 256, 0, 512, 512, 0, 512, 512, 0],
    16: [64, 64, 0, 128, 128, 0, 256, 256, 256, 0, 512, 512, 512, 0, 512, 512, 512, 0],
    19: [64, 64, 0, 128, 128, 0, 256, 256, 256, 256, 0, 512, 512, 512, 512, 0, 512, 512, 512, 512, 0],
}


class VggCifar(nn.Module):
    def __init__(self, depth):
        super().__init__()
        self.config = VGG[depth]
        self.convs = nn.ModuleList()
        c = 3
        for ch in self.config:
            if ch:
                self.convs.append(conv_bn(c, ch, 3, 1, 1))
                c = ch
        self.f1, self.f2, self.f3 = nn.Linear(512, 512), nn.Linear(512, 512), nn.Linear(512, 10)

    def forward(self, x):
        i = 0
        for ch in self.config:
            if ch:
                x = F.relu(self.convs[i](x))
                i += 1
            else:
                x = F.max_pool2d(x, 2)
        return self.f3(F.relu(self.f2(F.relu(self.f1(x.flatten(1))))))

    def layers(self):
        out, i = [], 0
        for l, ch in enumerate(self.config):
            if ch:
                out.append((l, self.convs[i]))
                i += 1
        n = len(self.config)
        return out + [(n, self.f1), (n + 1, self.f2), (n + 2, self.f3)]


class VggImageNet(nn.Module):
    """torchvision's VGG (no batch normalization): the layers of `vgg` of cnn.rs at 224 x 224 (its adaptive average pooling is
    the identity there)."""

    def __init__(self, depth):
        super().__init__()
        self.config = VGG[depth]
        tv = torchvision.models
        weights = {11: tv.VGG11_Weights, 13: tv.VGG13_Weights, 16: tv.VGG16_Weights, 19: tv.VGG19_Weights}[depth].IMAGENET1K_V1
        self.net = {11: tv.vgg11, 13: tv.vgg13, 16: tv.vgg16, 19: tv.vgg19}[depth](weights=weights)

    def forward(self, x):
        return self.net(x)

    def layers(self):
        convs = [m for m in self.net.features if isinstance(m, nn.Conv2d)]
        fcs = [m for m in self.net.classifier if isinstance(m, nn.Linear)]
        out, i = [], 0
        for l, ch in enumerate(self.config):
            if ch:
                out.append((l, convs[i]))
                i += 1
        n = len(self.config)
        return out + [(n, fcs[0]), (n + 1, fcs[1]), (n + 2, fcs[2])]


class ResNetImageNet(nn.Module):
    """torchvision's ResNet with its weights, as `resnet_imagenet` of cnn.rs has it: the pooling behind the first convolution
    is 2 x 2 max pooling (`original`: torchvision's own, 3 x 3 with the stride 2 and a padding, to say what the change costs)."""

    def __init__(self, depth, original=False):
        super().__init__()
        tv = torchvision.models
        weights = {18: tv.ResNet18_Weights, 34: tv.ResNet34_Weights, 50: tv.ResNet50_Weights, 101: tv.ResNet101_Weights, 152: tv.ResNet152_Weights}[depth].IMAGENET1K_V1
        self.net = {18: tv.resnet18, 34: tv.resnet34, 50: tv.resnet50, 101: tv.resnet101, 152: tv.resnet152}[depth](weights=weights)
        if not original:
            self.net.maxpool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        return self.net(x)

    def layers(self):
        n = self.net
        out, l = [(0, nn.Sequential(n.conv1, n.bn1))], 2  # (layer 1: the pooling)
        for group in (n.layer1, n.layer2, n.layer3, n.layer4):
            for blk in group:
                if blk.downsample is not None:
                    out.append((l, blk.downsample))
                    l += 1
                out += [(l, nn.Sequential(blk.conv1, blk.bn1)), (l + 1, nn.Sequential(blk.conv2, blk.bn2))]
                l += 2
                if hasattr(blk, "conv3"):
                    out.append((l, nn.Sequential(blk.conv3, blk.bn3)))
                    l += 1
        return out + [(l + 1, n.fc)]  # (layer l: the average)


def folded(module):
    """The weight [outputs, ...] and the bias of a layer, a batch normalization behind a convolution folded into it."""
    if isinstance(module, nn.Sequential):
        conv, bn = module[0], module[1]
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        return conv.weight * scale.reshape(-1, 1, 1, 1), bn.bias - bn.running_mean * scale
    return module.weight, module.bias


def train(model, train_set, test_set, epochs, lr, batch=128):
    loader = torch.utils.data.DataLoader(train_set, batch_size=batch, shuffle=True, num_workers=4, drop_last=True)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader))
    for epoch in range(epochs):
        model.train()
        t, loss_sum, n = time.time(), 0.0, 0
        for x, y in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum, n = loss_sum + loss.item(), n + 1
        print(f"epoch {epoch + 1}/{epochs}: loss {loss_sum / n:.3f}, {time.time() - t:.0f} s", flush=True)
    return model


def imagenet_validation(root, count):
    """`count` images of the validation set of ImageNet (ILSVRC 2012) from the parquet files of the Hugging Face dataset
    `ILSVRC/imagenet-1k` in `root`/data, the same number of every class: bytes [n, 224, 224, 3], labels."""
    import glob
    import io

    import pyarrow.parquet as pq
    from PIL import Image
    files = sorted(glob.glob(os.path.join(root, "data", "validation-*.parquet")))
    if not files or os.path.getsize(files[0]) < 1 << 20:
        sys.exit(f"{root}/data has no validation parquet files (a clone without its large files has pointers of 134 bytes)")
    per = -(-count // 1000)
    resize = torchvision.transforms.Compose([torchvision.transforms.Resize(256), torchvision.transforms.CenterCrop(224)])
    taken, images, labels = {}, [], []
    for f in files:
        table = pq.read_table(f, columns=["image", "label"])
        for img, label in zip(table.column("image").to_pylist(), table.column("label").to_pylist()):
            if taken.get(label, 0) < per:
                taken[label] = taken.get(label, 0) + 1
                images.append((taken[label], label, np.asarray(resize(Image.open(io.BytesIO(img["bytes"])).convert("RGB")), dtype=np.uint8)))
    images.sort(key=lambda t: (t[0], t[1]))  # (image 1 of every class, image 2 of every class, ...)
    images = images[:count]
    return np.stack([i[2] for i in images]), np.array([i[1] for i in images])


def imagenet_test(count):
    """The test images of the networks of ImageNet: the validation set if IMAGENET_DIR has it, ImageNetV2 otherwise. Made once
    per number of images and kept in cnn/trained/data."""
    root = os.environ.get("IMAGENET_DIR")
    tag, dataset = ("imagenet_val", "ImageNet validation set (ILSVRC 2012)") if root else ("imagenetv2", "ImageNetV2 (matched frequency)")
    cache = os.path.join(DATA, f"{tag}_{count}")
    if not os.path.exists(cache + ".u8"):
        images, labels = imagenet_validation(root, count) if root else imagenet_v2(count)
        os.makedirs(DATA, exist_ok=True)
        images.tofile(cache + ".u8")
        labels.astype("<u2").tofile(cache + ".u16")
    labels = np.fromfile(cache + ".u16", dtype="<u2").astype(np.int64)
    return np.fromfile(cache + ".u8", dtype=np.uint8).reshape(len(labels), 224, 224, 3), labels, dataset, cache + ".u8"


def imagenet_v2(count):
    """`count` images of ImageNetV2 (matched frequency), in the order of their classes interleaved: bytes [n, 224, 224, 3], labels."""
    # (the copy of one of its authors on Hugging Face; the bucket the paper names no longer answers)
    url = "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz"
    root = os.path.join(DATA, "imagenetv2")
    archive = os.path.join(DATA, "imagenetv2-matched-frequency.tar.gz")
    if not os.path.isdir(root):
        os.makedirs(DATA, exist_ok=True)
        if not os.path.exists(archive):
            print("downloading ImageNetV2 (1.2 GB) ...", flush=True)
            urllib.request.urlretrieve(url, archive + ".part")
            os.rename(archive + ".part", archive)
        with tarfile.open(archive) as tar:
            tar.extractall(root, filter="data")  # (a downloaded archive: nothing but regular files inside `root`)
    from PIL import Image
    top = [os.path.join(root, d) for d in os.listdir(root)]
    top = top[0] if len(top) == 1 else root
    files = []
    for cls in sorted(os.listdir(top), key=int):
        names = sorted(os.listdir(os.path.join(top, cls)))
        files.append([(os.path.join(top, cls, n), int(cls)) for n in names])
    # (the same number of every class as far as `count` goes: image k of class 0, of class 1, ...)
    order = [files[c][k] for k in range(max(map(len, files))) for c in range(len(files)) if k < len(files[c])][:count]
    resize = torchvision.transforms.Compose([torchvision.transforms.Resize(256), torchvision.transforms.CenterCrop(224)])
    images = np.stack([np.asarray(resize(Image.open(p).convert("RGB")), dtype=np.uint8) for p, _ in order])
    return images, np.array([c for _, c in order])


def main():
    name = sys.argv[1]
    torch.manual_seed(1)
    torch.set_num_threads(int(os.environ.get("THREADS", "16")))
    count = os.environ.get("IMAGES")
    info = {}
    if name == "lenet5":
        norm = torchvision.transforms.Compose([torchvision.transforms.ToTensor(), torchvision.transforms.Normalize(MNIST_MEAN, MNIST_STD)])
        train_set = torchvision.datasets.MNIST(DATA, train=True, download=True, transform=norm)
        raw = torchvision.datasets.MNIST(DATA, train=False, download=True)
        images, labels = raw.data.numpy()[..., None], raw.targets.numpy()
        mean, std, dataset = MNIST_MEAN, MNIST_STD, "MNIST test set"
        epochs = int(os.environ.get("EPOCHS", "8"))
        model = train(LeNet5(), train_set, None, epochs, 0.05)
        info["trained"] = f"here, {epochs} epochs"
    elif name in ("resnet20", "vgg16-cifar", "vgg19-cifar"):
        aug = torchvision.transforms.Compose([
            torchvision.transforms.RandomCrop(32, padding=4), torchvision.transforms.RandomHorizontalFlip(),
            torchvision.transforms.ToTensor(), torchvision.transforms.Normalize(CIFAR_MEAN, CIFAR_STD)])
        train_set = torchvision.datasets.CIFAR10(DATA, train=True, download=True, transform=aug)
        raw = torchvision.datasets.CIFAR10(DATA, train=False, download=True)
        images, labels = np.asarray(raw.data), np.array(raw.targets)
        mean, std, dataset = CIFAR_MEAN, CIFAR_STD, "CIFAR-10 test set"
        epochs = int(os.environ.get("EPOCHS", "40" if name == "resnet20" else "30"))
        model = ResNet20() if name == "resnet20" else VggCifar(int(name[3:5]))
        model = train(model, train_set, None, epochs, 0.1 if name == "resnet20" else 0.05)
        info["trained"] = f"here, {epochs} epochs"
    elif name.startswith("vgg") and name.endswith("-imagenet") or name.startswith("resnet") and (name.endswith("-imagenet") or name == "resnet50"):
        depth = int("".join(ch for ch in name.split("-")[0] if ch.isdigit()))
        model = VggImageNet(depth) if name.startswith("vgg") else ResNetImageNet(depth)
        images, labels, dataset, shared = imagenet_test(int(count or 2000))
        mean, std = IMAGENET_MEAN, IMAGENET_STD
        info["trained"] = "torchvision IMAGENET1K_V1"
        info["shared"] = shared
        if name.startswith("resnet"):
            info["original"] = ResNetImageNet(depth, original=True).eval()
    else:
        sys.exit(__doc__)
    if count:
        images, labels = images[: int(count)], labels[: int(count)]
    model.eval()

    # the float network on the test images, as the card gets them: (byte / 255 - mean) / std
    m, s = np.array(mean, dtype=np.float32), np.array(std, dtype=np.float32)
    logits = []
    with torch.no_grad():
        for i in range(0, len(images), 100):
            x = (images[i:i + 100].astype(np.float32) / np.float32(255) - m) / s
            logits.append(model(torch.from_numpy(x).permute(0, 3, 1, 2)).numpy())
    logits = np.concatenate(logits).astype(np.float32)
    original = None
    if "original" in info:
        # the network as it was trained (its own pooling): what the change of the pooling costs, in floats
        right = 0
        with torch.no_grad():
            for i in range(0, len(images), 100):
                x = (images[i:i + 100].astype(np.float32) / np.float32(255) - m) / s
                right += int((info["original"](torch.from_numpy(x).permute(0, 3, 1, 2)).numpy().argmax(1) == labels[i:i + 100]).sum())
        original = right / len(images)
        print(f"{name}: the network with its original pooling: top-1 {original * 100:.2f} %")
    top1 = float((logits.argmax(1) == labels).mean())
    top5 = float((np.argsort(-logits, 1)[:, :5] == labels[:, None]).any(1).mean())
    print(f"{name}: float network on {len(images)} images of the {dataset}: top-1 {top1 * 100:.2f} %, top-5 {top5 * 100:.2f} %")

    out = os.path.join(OUT, name)
    os.makedirs(out, exist_ok=True)
    with torch.no_grad():
        for layer, module in model.layers():
            w, b = folded(module)
            w.reshape(w.shape[0], -1).T.contiguous().numpy().astype("<f4").tofile(os.path.join(out, f"w{layer}.f32"))
            b.numpy().astype("<f4").tofile(os.path.join(out, f"b{layer}.f32"))
    test = os.path.join(out, "test.u8")
    if os.path.lexists(test):
        os.remove(test)
    if "shared" in info:
        os.link(info["shared"], test)  # (the test images of ImageNet are gigabytes: one file for every network)
    else:
        images.astype(np.uint8).tofile(test)
    labels.astype("<u2").tofile(os.path.join(out, "labels.u16"))
    logits.astype("<f4").tofile(os.path.join(out, "logits.f32"))
    with open(os.path.join(out, "meta.txt"), "w") as f:
        f.write(f"dataset {dataset}\nimages {len(images)}\nheight {images.shape[1]}\nwidth {images.shape[2]}\nchannels {images.shape[3]}\n"
                f"classes {logits.shape[1]}\nmean {' '.join(map(str, mean))}\nstd {' '.join(map(str, std))}\n"
                f"float_top1 {top1}\nfloat_top5 {top5}\ntrained {info['trained']}\n" + (f"float_top1_original {original}\n" if original is not None else ""))


main()
