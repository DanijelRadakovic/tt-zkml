# float_vs_zk: ordinary float execution against tt-zkml

What it costs to run a model so that its result can be verified: the same networks, on the same card, once as an ordinary float
network with tt-metal and once with tt-zkml. Results: `../results/float_vs_zk.md` (from `../results/float_vs_zk_raw.txt`).

```bash
export TT_METAL_HOME=<the tt-metal checkout, built, with its python_env>
float_vs_zk/run.sh                                   # everything, about an hour
SUITES=modulus ONLY="FC_3_layers FC_5_layers" float_vs_zk/run.sh
```

## What is run

- **The networks**: the sweep of `../run.sh` (with and without a softmax), the trained MNIST networks of `mnist/` and
  `zkml_benchmark/`, and the two suites of `modulus/`. One batch of 32 (64 and 128 where the name of a sweep network says so).
- **tt-metal** (`ttnn_float.py`): `ttnn.linear` in bfloat16 with the weights on the device, ReLU on every layer but the last, a
  softmax at the end where the network has one. The widths are the network's own (no padding).
  Run two ways, two lines in the raw file. *Layer by layer* (`tt-metal bf16`): an operation per layer, each started from
  Python. *One command* (`tt-metal bf16 traced`): the same operations recorded once as a trace of tt-metal
  (`ttnn.begin_trace_capture`) and replayed by one command (`ttnn.execute_trace`), the device running the layers one after the
  other without the host; the outputs are checked to be the same. The ratios of the tables are against the second, which is the
  fair one against a network that tt-zkml runs as one program; the first says what the calls per layer cost (2 to 10 times).
- **tt-zkml** (`../tt-zkml-bench` with `POWER_SECS` and `DUMP_NET`): f32 input, 7-bit activations, `Model::forward` (the quantized
  network and its execution trace), then `proof::prove` on the CPU. The widths are padded as tt-zkml needs them (`modulus/run.sh`
  found the padding of each Modulus network); the two Modulus networks that do not run with 7 bits run with 10 and are marked.
  tt-zkml-bench also writes the network, its input and the 64-bit float reference to a directory, which `ttnn_float.py` reads: both
  sides run the same numbers.

## What is measured

- **Time.** One forward pass from the floats on the host to the result on the host: the mean of a loop of `POWER_SECS` (6) seconds,
  after the kernels are compiled. For tt-zkml also that plus the time of the proof (one run). Verification is not counted: it is the
  verifier's work.
- **Error.** Relative RMS error of the outputs against the network computed in 64-bit floats, on the batch.
- **Power, in watts**: what the chip and the CPU draw together while the work is done.
  - The chip: read from the cards' sensors (`/sys/class/hwmon`, name `blackhole`, a resolution of 1 W, sampled every 50 ms; the
    mean of the sensors) while the forward pass runs in a loop, and while the CPU proves. It is about 77 W whether a network runs or
    not, once the device is open.
  - The CPU: its busy cores (CPU time of all threads over elapsed time) at **11 W each, at most 88 W: an estimate** (the package
    limit of the Ryzen 7 9700X over its 8 cores). The container exposes no energy counter (no RAPL in `/sys/class/powercap`,
    `perf_event_open` is not permitted), so this part is not a measurement. `summarize.py` has the constants; the raw file has the
    CPU times.
  - For tt-zkml: the mean power over the forward pass and the proof.
  - The energy of a batch is this power times the time.

## Limits of the comparison

- A trace of tt-metal is still a program per layer, started by the dispatcher of the device; it is not one kernel for the whole
  network, as tt-zkml's program is. The host's share of a pass (the input, the output, and for tt-zkml the trace) is a large part.
- The power of the CPU is estimated from the processor of the run (`summarize.py` has the package limit and the cores).
- The MNIST models of the repository are stored with padded widths (800 inputs, 32 outputs); tt-metal runs them as stored.
- One run per network.
