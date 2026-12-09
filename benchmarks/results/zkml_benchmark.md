# The fully connected MNIST networks of ZKML-Benchmark: tt-zkml and LuminAIR

- AMD Ryzen 7 7700X 8-Core Processor, load 1.37 0.99 0.52, 2026-12-09T11:53Z, batch 32, 312 batches, 3 repetitions
- 196_25_10: 196-25-10 (2 layers with bias), 95.40 % in 32-bit floats
- 784_56_10: 784-56-10 (2 layers with bias), 97.40 % in 32-bit floats
- 196_24_14_10: 196-24-14-10 (3 layers with bias), 95.55 % in 32-bit floats

## Accuracy on the test set

"Changed" is the share of images whose class is not the class of the float network: upstream's "accuracy loss".

| Network | System | Images | Float | Accuracy | Changed | Error of the outputs (relative RMS) |
|---|---|---|---|---|---|---|
| 196_25_10 | tt-zkml, 7 bits | 9984 | 95.40 % | 95.31 % | 0.39 % | 2.11 % |
| 196_25_10 | tt-zkml, 10 bits | 9984 | 95.40 % | 95.38 % | 0.09 % | 1.08 % |
| 196_25_10 | LuminAIR | 9984 | 95.40 % | 95.41 % | 0.01 % | 0.030 % |
| 784_56_10 | tt-zkml, 7 bits | 9984 | 97.40 % | 97.30 % | 0.29 % | 2.12 % |
| 784_56_10 | tt-zkml, 10 bits | 9984 | 97.40 % | 97.37 % | 0.07 % | 0.99 % |
| 784_56_10 | LuminAIR | 9984 | 97.40 % | 97.40 % | 0.00 % | 0.032 % |
| 196_24_14_10 | tt-zkml, 7 bits | 9984 | 95.55 % | 95.51 % | 0.87 % | 3.61 % |
| 196_24_14_10 | tt-zkml, 10 bits | 9984 | 95.55 % | 95.50 % | 0.62 % | 2.92 % |
| 196_24_14_10 | LuminAIR | 9984 | 95.55 % | 95.55 % | 0.00 % | 0.042 % |

## Forward pass, proving, verification (LuminAIR at tt-zkml's parameters)

tt-zkml runs the network padded to multiples of 32 (its multiply-adds are of the padded widths); LuminAIR the widths as they are.

| Network | System | Batch | Multiply-adds | Forward | Prove | Prove per image | Verify | Proof | Memory |
|---|---|---|---|---|---|---|---|---|---|
| 196_25_10 | tt-zkml, 7 bits | 32 | 0.262 M | 0.11 ms | 112 ms | 3.51 ms | 7.79 ms | 788 KiB | 203 MiB |
| 196_25_10 | tt-zkml, 10 bits | 32 | 0.262 M | 0.11 ms | 118 ms | 3.70 ms | 7.89 ms | 800 KiB | 207 MiB |
| 196_25_10 | LuminAIR | 32 | 0.165 M | 22 ms | 624 ms | 19 ms | 2.76 ms | 349 KiB | 940 MiB |
| 196_25_10 | LuminAIR | 1 | 0.005 M | 1.44 ms | 60 ms | 60 ms | 1.85 ms | 197 KiB | 37 MiB |
| 784_56_10 | tt-zkml, 7 bits | 32 | 1.704 M | 0.13 ms | 538 ms | 17 ms | 24 ms | 1.86 MiB | 654 MiB |
| 784_56_10 | tt-zkml, 10 bits | 32 | 1.704 M | 0.13 ms | 541 ms | 17 ms | 25 ms | 1.88 MiB | 671 MiB |
| 784_56_10 | LuminAIR | 32 | 1.423 M | 175 ms | 4.67 s | 146 ms | 3.51 ms | 466 KiB | 7.3 GiB |
| 784_56_10 | LuminAIR | 1 | 0.044 M | 6.59 ms | 283 ms | 283 ms | 2.21 ms | 279 KiB | 253 MiB |
| 196_24_14_10 | tt-zkml, 7 bits | 32 | 0.295 M | 0.11 ms | 119 ms | 3.73 ms | 8.53 ms | 931 KiB | 209 MiB |
| 196_24_14_10 | tt-zkml, 10 bits | 32 | 0.295 M | 0.11 ms | 123 ms | 3.85 ms | 8.93 ms | 946 KiB | 214 MiB |
| 196_24_14_10 | LuminAIR | 32 | 0.166 M | 24 ms | 612 ms | 19 ms | 2.73 ms | 347 KiB | 942 MiB |
| 196_24_14_10 | LuminAIR | 1 | 0.005 M | 1.93 ms | 52 ms | 52 ms | 1.87 ms | 190 KiB | 37 MiB |

## Next to the numbers ZKML-Benchmark published

Upstream's numbers are its author's, on his machine, for one image per proof; they are copied from its
`benchmarks/benchmark_results.csv` (testing size 2500) and were not run here. tt-zkml's row is a batch of 32 images in one proof.

| Network | System | Images per proof | Changed | Prove | Prove per image | Memory |
|---|---|---|---|---|---|---|
| 196_25_10 | tt-zkml, 7 bits (here) | 32 | 0.39 % | 112 ms | 3.51 ms | 203 MiB |
| 196_25_10 | tt-zkml, 10 bits (here) | 32 | 0.09 % | 118 ms | 3.70 ms | 207 MiB |
| 196_25_10 | LuminAIR (here) | 1 | 0.01 % | 60 ms | 60 ms | 37 MiB |
| 196_25_10 | circomlib-ml (Groth16) (published) | 1 | 0.00 % | 1.17 s | 1.17 s | 999 MB |
| 196_25_10 | zkml (Halo2) (published) | 1 | 0.08 % | 21.00 s | 21.00 s | 2332 MB |
| 196_25_10 | EZKL, mode accuracy (Halo2) (published) | 1 | 0.08 % | 19.10 s | 19.10 s | 2617 MB |
| 196_25_10 | EZKL, mode resources (Halo2) (published) | 1 | 4.52 % | 650 ms | 650 ms | 91 MB |
| 196_25_10 | opML (fraud proof, not a ZK proof) (published) | 1 | 0.00 % | 860 ms | 860 ms | 71 MB |
| 784_56_10 | tt-zkml, 7 bits (here) | 32 | 0.29 % | 538 ms | 17 ms | 654 MiB |
| 784_56_10 | tt-zkml, 10 bits (here) | 32 | 0.07 % | 541 ms | 17 ms | 671 MiB |
| 784_56_10 | LuminAIR (here) | 1 | 0.00 % | 283 ms | 283 ms | 253 MiB |
| 784_56_10 | circomlib-ml (Groth16) (published) | 1 | 0.04 % | 2.35 s | 2.35 s | 2328 MB |
| 784_56_10 | zkml (Halo2) (published) | 1 | 0.00 % | 21.70 s | 21.70 s | 2355 MB |
| 784_56_10 | EZKL, mode accuracy (Halo2) (published) | 1 | 0.00 % | 38.00 s | 38.00 s | 4807 MB |
| 784_56_10 | EZKL, mode resources (Halo2) (published) | 1 | 6.40 % | 2.66 s | 2.66 s | 221 MB |
| 784_56_10 | opML (fraud proof, not a ZK proof) (published) | 1 | 0.00 % | 3.60 s | 3.60 s | 87 MB |
| 196_24_14_10 | tt-zkml, 7 bits (here) | 32 | 0.87 % | 119 ms | 3.73 ms | 209 MiB |
| 196_24_14_10 | tt-zkml, 10 bits (here) | 32 | 0.62 % | 123 ms | 3.85 ms | 214 MiB |
| 196_24_14_10 | LuminAIR (here) | 1 | 0.00 % | 52 ms | 52 ms | 37 MiB |
| 196_24_14_10 | circomlib-ml (Groth16) (published) | 1 | 0.88 % | 450 ms | 450 ms | 315 MB |
| 196_24_14_10 | zkml (Halo2) (published) | 1 | 0.00 % | 22.20 s | 22.20 s | 2338 MB |
| 196_24_14_10 | EZKL, mode resources (Halo2) (published) | 1 | 17.68 % | 690 ms | 690 ms | 91 MB |
| 196_24_14_10 | opML (fraud proof, not a ZK proof) (published) | 1 | 0.04 % | 850 ms | 850 ms | 70 MB |
