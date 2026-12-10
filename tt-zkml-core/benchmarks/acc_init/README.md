# Can the FPU's int8 matmul start from a value that is already in the accumulator?

An experiment for bias and skip connections in `execute_network` (2026-12-09). If the matmul adds its products to what is in the
accumulator tile, a bias and the activations of a skip connection can be written there before the matmul and cost no sweep of their own.

`zkml_acc_init_bench` runs one layer with 10-bit activations (the layer of `benchmarks/act10_layer`) with the accumulator tile preloaded,
and compares every accumulator with `x @ w + (x << S)` computed on the host:

| mode | start value | result |
|---|---|---|
| 0 | none | exact (control) |
| 1 | `x << S` from Int32 sign-magnitude tiles (load, shift the magnitude, store) | exact for S = 0, 7, 16 (start values up to 2^26, both signs) |
| 2 | `x << S` from the 16-bit activation tiles | exact for S = 0, 5, 13, 16 |
| 6 | `RNE(x / 2^S)` (round half to even of the magnitude) from Int32 sign-magnitude tiles | exact for S = 1 .. 11 |
| 7 | `RNE(x / 2^S)` from the 16-bit activation tiles | exact for S = 1 .. 11 |
| 4, 5 | (no matmul) what a tile looks like in the accumulator after a copy | see below |

All shapes tried (32 x 32 x 32 to 128 x 128 x 128, random and extreme values): 0 wrong accumulators.

What a copied tile looks like in the 32-bit accumulator:

- an Int8 tile (7-bit activations, weights): the sign-magnitude int32 of the value (`-61` is `0x8000003d`);
- a 16-bit activation tile (the FPU's integer type, laid over FP16): the float `sign | 2 * (1 + mag / 1024)`, so the magnitude is the
  mantissa field shifted right by 13 (`793` is `0x40632000`).

Modes 6 and 7 (2026-12-10) are the start value of a skip connection whose source is FINER than the accumulator: the added values are
rounded to the accumulator's scale, `q = (m + 2^(S-1) - 1 + (floor(m / 2^S) & 1)) >> S` on the magnitude, the sign kept unless `q` is 0.
Run with every value from -1023 to 1023 as a start value, random and extreme values, every shift from 1 to 11, both tile formats, with
the matmul on top: 110 runs, 0 wrong accumulators. In the operation this is `acc_init_round_body`.

So the operation writes the start value with the vector unit (`acc_init_body` in `src/device/kernels/compute/layer_sfpu.hpp`) and lets
the matmul accumulate on top.

Run: `./.build/default/tt-zkml-core/zkml_acc_init_bench` (from `abi/`, after building the target).
