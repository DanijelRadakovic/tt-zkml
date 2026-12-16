# fpu_int10

Does the FPU multiply integers of more than 8 bits exactly? tt-zkml quantizes every tensor to 7 bits and a sign because that is what the
int8 matmul takes from Int8 tiles. The ISA documentation (`MVMUL.md`, `SrcASrcB.md`) says more: the FPU's integer type has a sign and **ten**
bits of magnitude, all ten are used on the SrcB side of a matmul and the low eight on the SrcA side. This benchmark measures it.

`zkml_fpu_int10_bench [--kt 1,4,16,64,128]`; `results/fpu_int10.md` is its output.

**How the wide values get in.** An unpacker makes the integer type only from Int8 (+-127) or UInt8 (0 .. 255) tiles. But the type is laid over
FP16 with a fixed raw exponent of 16, and an unpacker passes FP16 through unchanged. So the two input buffers are Float16 buffers whose
halves the host writes as `sign | exponent 16 | magnitude` (zero: all bits zero), and the compute kernel turns the INT8 math on by hand
(`_llk_math_reconfig_data_format_` with Int8 for both operands, as `execute_network` does for its UInt8 buffers). Everything else is the
matmul of the operation: `matmul_tiles`, HiFi4, the int32 accumulator, packed as Int32 (sign-magnitude). The activations are in0 (SrcB), the
weights in1 (SrcA), as in the operation.

**Result** (Blackhole p150b, 2026-12-09; 2 x 2 output tiles, K = 32, 128, 512, 2048, 4096; three patterns of values each: uniform in the
range, every value at +- the limit, every value within 2 of the limit; every output compared with the integer product on the host):

| activations (SrcB) | weights (SrcA) | outputs compared | wrong | largest accumulator |
|---|---|---|---|---|
| +-127 | +-127 | 61,440 | 0 | 65 M |
| +-255 | +-127 | 61,440 | 0 | 131 M |
| +-511 | +-127 | 61,440 | 0 | 263 M |
| +-1023 | +-127 | 61,440 | 0 | 528 M |
| +-255 | +-255 | 61,440 | 0 | 264 M |
| **+-1023** | **+-255** | 61,440 | **0** | 1,063 M |
| +-1023 | +-511 | 61,440 | 60,298 | (beyond the documentation: wrong, as it says) |
| +-1023 | +-1023 | 49,152 | 48,070 | (the same) |

* **Ten-bit activations times eight-bit weights are exact**, up to an accumulator of 2^30, as documented. The two rows beyond the
  documentation are wrong, which also shows that the comparison notices a wrong product.
* The limit is then the int32 accumulator: K * 1023 * 255 < 2^31 gives K <= 8232 (K <= 66,560 with +-127 on both sides).
* What this does **not** show: how such values would be produced and kept on the device. Here the host writes them. In the operation the
  requantization would have to produce 10-bit values and the packer would have to write them as 16-bit tiles (twice the L1 of today's
  bytes), the table activations would need tables of 2047 entries, and the circuit other range checks. The speed was not measured (the
  instructions are the same as for the int8 matmul; a 16-bit tile is twice the bytes to unpack).
