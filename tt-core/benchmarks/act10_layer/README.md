# act10_layer

One layer with **10-bit activations**, every step on the device: the experiment before a 10-bit mode of `execute_network`.
`benchmarks/fpu_int10` showed that the FPU multiplies 10-bit by 8-bit integers exactly when the host writes them; this shows that the
device can also make them, keep them and requantize to them.

`zkml_act10_layer_bench [M K N]...`; `results/act10_layer.md` is its output.

| Step | How | New against `execute_network` |
|---|---|---|
| integers of up to +-1023 into L1 | the vector unit stores them with `SFPSTORE` in `INT8` mode, which writes the FPU's integer type (a sign and 10 bits of magnitude, laid over FP16) into the 16-bit view of DST; the packer, configured FP16 to FP16 and for a 16-bit DST, writes that view unchanged | the activation buffers are 16-bit tiles (2 KB) instead of bytes (1 KB) |
| matmul | the 16-bit tiles go to SrcB as FP16, unchanged; the weights are ordinary Int8 tiles of +-127 on SrcA, which turns the INT8 math on | nothing but the format of the activation buffer |
| requantization of the int32 accumulator to 10 bits | the integer requantizer of `layer_sfpu.hpp` with 21 fraction bits instead of 24, the sign kept in bit 31, stored in `INT8` mode | the constants, and one instruction more per row group |

Result (Blackhole p150b, 2026-12-09): shapes 32 x 32 x 32, 64 x 128 x 64, 32 x 512 x 64, 128 x 256 x 128 and 32 x 2048 x 32, three patterns
of values each (uniform, half zeros, every value at +- the limit): **every accumulator and every 10-bit output equal to the host's**, 0 wrong
of 73,728 outputs.

Why the weights stay at +-127: an emulation of the arithmetic (`benchmarks/resmlp/emulate_mnist.py`, which gives the device's accuracies to
the last digit at today's 7 bits) says that 10-bit activations with 7-bit weights are enough for the deep MNIST networks that 7 bits broke
(512 layers: 80.8 % -> 96.4 %, float 96.7 %; 1000 layers: 65.5 % -> 93.7 %, float 96.0 %), and the weights are the large part of L1.

Not here: the quantization of the float input to 10 bits (the pipelined quantizer of `quant_sfpu.hpp` with the store mode changed), the
float requantizer (exact only up to K = 128 with 10-bit activations: |acc| <= K * 1023 * 127 must be below 2^24), the table activations
(tables of 2047 entries), the grid, and everything on the proof side.
