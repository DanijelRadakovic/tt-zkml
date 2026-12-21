#!/usr/bin/env python3
"""The ordinary float execution of a network with tt-metal (ttnn): one `bench {json}` line.

    <tt-metal>/python_env/bin/python ttnn_float.py <network directory> [seconds of the power loop]

The directory is what tt-zkml-bench writes with DUMP_NET: meta.txt (dims, last, outputs, batch), w<l>.f32 ([in, out] row-major),
b<l>.f32, input.f32, reference.f64. The network runs as ttnn.linear (bfloat16, tile layout, weights and biases on the device), ReLU
on every layer but the last, a softmax at the end if the network has one. A run is timed from the float input on the host to the
float output on the host, as `Model::forward` of tt-zkml is.

Two ways, two lines:
  "tt-metal bf16"         an operation per layer, each started from Python: the host and the device talk for every layer
  "tt-metal bf16 traced"  the same operations recorded once as a trace of tt-metal (begin_trace_capture) and replayed by ONE command
                          (execute_trace): the device runs the layers one after the other without the host, as tt-zkml runs its
                          network as one program. The input is copied into a tensor that stays on the device; the output is read.
The traced run is the fair one against tt-zkml; the other says what the calls of a layer-by-layer program cost.
"""
import glob
import json
import os
import statistics
import sys
import threading
import time

import numpy as np
import torch
import ttnn


def sensors():
    return sorted(os.path.join(d, "power1_input") for d in glob.glob("/sys/class/hwmon/hwmon*") if open(os.path.join(d, "name")).read().strip() == "blackhole")


class Power:
    """The mean of every power sensor (watts) while the block runs, sampled every 50 ms."""

    def __enter__(self):
        self.stop, self.sum, self.n = False, [0.0] * len(sensors()), 0
        self.t = threading.Thread(target=self.run)
        self.t.start()
        return self

    def run(self):
        s = sensors()
        while True:
            for i, p in enumerate(s):
                self.sum[i] += int(open(p).read()) / 1e6
            self.n += 1
            if self.stop:
                break
            time.sleep(0.05)

    def __exit__(self, *a):
        self.stop = True
        self.t.join()
        self.watts = "/".join(f"{v / self.n:.2f}" for v in self.sum)


def cpu_ms():
    t = os.times()
    return (t.user + t.system) * 1e3


d = sys.argv[1]
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
meta = dict(l.split(" ", 1) for l in open(os.path.join(d, "meta.txt")).read().splitlines() if " " in l)
dims = [int(x) for x in meta["dims"].split(",")]
layers = len(dims) - 1
softmax = meta.get("last", "softmax").strip() != "none"
outputs = int(meta.get("outputs", dims[-1]))
x = np.fromfile(os.path.join(d, "input.f32"), dtype="<f4")
batch = len(x) // dims[0]
x = torch.from_numpy(x.reshape(batch, dims[0]).copy())
ref = np.fromfile(os.path.join(d, "reference.f64"), dtype="<f8").reshape(batch, outputs)
has_bias = os.path.exists(os.path.join(d, "b0.f32"))
params = sum(dims[l] * dims[l + 1] + (dims[l + 1] if has_bias else 0) for l in range(layers))

TRACE_MB = int(os.environ.get("TRACE_MB", "64"))  # the memory of the device kept for the trace
device = ttnn.open_device(device_id=0, trace_region_size=TRACE_MB << 20)
t0 = time.perf_counter()
ws, bs = [], []
for l in range(layers):
    w = torch.from_numpy(np.fromfile(os.path.join(d, f"w{l}.f32"), dtype="<f4").reshape(dims[l], dims[l + 1]).copy())
    ws.append(ttnn.from_torch(w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device))
    if has_bias:
        b = torch.from_numpy(np.fromfile(os.path.join(d, f"b{l}.f32"), dtype="<f4").reshape(1, dims[l + 1]).copy())
        bs.append(ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device))
setup_ms = (time.perf_counter() - t0) * 1e3


def forward():
    a = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    for l in range(layers):
        y = ttnn.linear(a, ws[l], bias=bs[l] if has_bias else None, activation="relu" if l + 1 < layers else None)
        ttnn.deallocate(a)
        a = y
    if softmax:
        y = ttnn.softmax(a, dim=-1)
        ttnn.deallocate(a)
        a = y
    out = ttnn.to_torch(a)
    ttnn.deallocate(a)
    return out


def measure(system, run):
    """A way to run the network: the first run, the median of 5, a loop of `secs` seconds with the power; one line."""
    t0 = time.perf_counter()
    out = run()  # (compiles the kernels)
    first_ms = (time.perf_counter() - t0) * 1e3
    runs = []
    for _ in range(5):
        t0 = time.perf_counter()
        out = run()
        runs.append((time.perf_counter() - t0) * 1e3)
    with Power() as idle:
        time.sleep(3)
    c0, t0, count = cpu_ms(), time.perf_counter(), 0
    with Power() as busy:
        while time.perf_counter() - t0 < secs:
            out = run()
            count += 1
    loop_ms = (time.perf_counter() - t0) * 1e3 / count
    loop_cpu = (cpu_ms() - c0) / count
    got = out.to(torch.float64).numpy().reshape(batch, -1)[:, :outputs]
    err = got - ref
    res = {
        "system": system, "batch": batch, "layers": layers, "params": params, "last": "softmax" if softmax else "none",
        "setup_ms": setup_ms, "first_run_ms": first_ms, "execute_ms": statistics.median(runs), "loop_execute_ms": loop_ms, "loop_cpu_ms": loop_cpu,
        "idle_w": idle.watts, "execute_w": busy.watts,
        "ref_rms": float(np.sqrt((ref**2).mean())), "max_abs_err": float(np.abs(err).max()), "mean_abs_err": float(np.abs(err).mean()),
        "rel_rms_err": float(np.sqrt((err**2).sum() / max((ref**2).sum(), 1e-300))),
        "argmax_agree": float((got.argmax(1) == ref.argmax(1)).mean()),
    }
    print("bench " + json.dumps(res), flush=True)
    return out


by_layer = measure("tt-metal bf16", forward)

# The trace: the input is a tensor that stays on the device, the operations of the network are recorded once, and a run is a copy
# of the input, one command that replays them, and the read of the output.
try:
    host = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    kept = ttnn.allocate_tensor_on_device(host.spec, device)
    ttnn.copy_host_to_device_tensor(host, kept)
    trace = ttnn.begin_trace_capture(device, cq_id=0)
    a = kept
    for l in range(layers):
        y = ttnn.linear(a, ws[l], bias=bs[l] if has_bias else None, activation="relu" if l + 1 < layers else None)
        if a is not kept:
            ttnn.deallocate(a)
        a = y
    if softmax:
        y = ttnn.softmax(a, dim=-1)
        ttnn.deallocate(a)
        a = y
    result = a
    ttnn.end_trace_capture(device, trace, cq_id=0)

    def traced():
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), kept)
        ttnn.execute_trace(device, trace, cq_id=0, blocking=False)
        return ttnn.to_torch(result)

    replayed = measure("tt-metal bf16 traced", traced)
    if not torch.equal(replayed, by_layer):
        print("traced_differs the replayed trace does not give the output of the operations run one by one")
    ttnn.release_trace(device, trace)
except Exception as e:  # (a trace that does not fit its region, or a tt-metal without traces: the line of the first way stands)
    print("traced_failed " + str(e).splitlines()[0][:200])
ttnn.close_device(device)
