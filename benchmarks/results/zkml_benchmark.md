# The fully connected MNIST networks of ZKML-Benchmark: tt-zkml and LuminAIR

- AMD Ryzen 7 7700X 8-Core Processor, load 2.40 1.70 2.39, 2026-12-15T12:41Z, batch 32, 312 batches, 3 repetitions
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
| 196_25_10 | tt-zkml, 7 bits | 32 | 0.262 M | 0.10 ms | 113 ms | 3.53 ms | 10 ms | 1.30 MiB | 203 MiB |
| 196_25_10 | tt-zkml, 10 bits | 32 | 0.262 M | 0.10 ms | 120 ms | 3.74 ms | 10 ms | 1.35 MiB | 207 MiB |
| 196_25_10 | LuminAIR | 32 | 0.165 M | 22 ms | 658 ms | 21 ms | 4.57 ms | 583 KiB | 940 MiB |
| 196_25_10 | LuminAIR | 1 | 0.005 M | 1.43 ms | 57 ms | 57 ms | 2.93 ms | 307 KiB | 37 MiB |
| 784_56_10 | tt-zkml, 7 bits | 32 | 1.704 M | 0.13 ms | 539 ms | 17 ms | 29 ms | 3.22 MiB | 654 MiB |
| 784_56_10 | tt-zkml, 10 bits | 32 | 1.704 M | 0.13 ms | 544 ms | 17 ms | 29 ms | 3.24 MiB | 669 MiB |
| 784_56_10 | LuminAIR | 32 | 1.423 M | 183 ms | 4.95 s | 155 ms | 5.68 ms | 775 KiB | 7.3 GiB |
| 784_56_10 | LuminAIR | 1 | 0.044 M | 6.36 ms | 289 ms | 289 ms | 3.58 ms | 455 KiB | 254 MiB |
| 196_24_14_10 | tt-zkml, 7 bits | 32 | 0.295 M | 0.10 ms | 137 ms | 4.27 ms | 11 ms | 1.54 MiB | 210 MiB |
| 196_24_14_10 | tt-zkml, 10 bits | 32 | 0.295 M | 0.11 ms | 133 ms | 4.14 ms | 11 ms | 1.59 MiB | 215 MiB |
| 196_24_14_10 | LuminAIR | 32 | 0.166 M | 23 ms | 650 ms | 20 ms | 4.56 ms | 577 KiB | 942 MiB |
| 196_24_14_10 | LuminAIR | 1 | 0.005 M | 1.88 ms | 50 ms | 50 ms | 2.88 ms | 289 KiB | 38 MiB |

## Next to the numbers ZKML-Benchmark published

Upstream's numbers are its author's, on his machine, for one image per proof; they are copied from its
`benchmarks/benchmark_results.csv` (testing size 2500) and were not run here. tt-zkml's row is a batch of 32 images in one proof.

| Network | System | Images per proof | Changed | Prove | Prove per image | Memory |
|---|---|---|---|---|---|---|
| 196_25_10 | tt-zkml, 7 bits (here) | 32 | 0.39 % | 113 ms | 3.53 ms | 203 MiB |
| 196_25_10 | tt-zkml, 10 bits (here) | 32 | 0.09 % | 120 ms | 3.74 ms | 207 MiB |
| 196_25_10 | LuminAIR (here) | 1 | 0.01 % | 57 ms | 57 ms | 37 MiB |
| 196_25_10 | circomlib-ml (Groth16) (published) | 1 | 0.00 % | 1.17 s | 1.17 s | 999 MB |
| 196_25_10 | zkml (Halo2) (published) | 1 | 0.08 % | 21.00 s | 21.00 s | 2332 MB |
| 196_25_10 | EZKL, mode accuracy (Halo2) (published) | 1 | 0.08 % | 19.10 s | 19.10 s | 2617 MB |
| 196_25_10 | EZKL, mode resources (Halo2) (published) | 1 | 4.52 % | 650 ms | 650 ms | 91 MB |
| 196_25_10 | opML (fraud proof, not a ZK proof) (published) | 1 | 0.00 % | 860 ms | 860 ms | 71 MB |
| 784_56_10 | tt-zkml, 7 bits (here) | 32 | 0.29 % | 539 ms | 17 ms | 654 MiB |
| 784_56_10 | tt-zkml, 10 bits (here) | 32 | 0.07 % | 544 ms | 17 ms | 669 MiB |
| 784_56_10 | LuminAIR (here) | 1 | 0.00 % | 289 ms | 289 ms | 254 MiB |
| 784_56_10 | circomlib-ml (Groth16) (published) | 1 | 0.04 % | 2.35 s | 2.35 s | 2328 MB |
| 784_56_10 | zkml (Halo2) (published) | 1 | 0.00 % | 21.70 s | 21.70 s | 2355 MB |
| 784_56_10 | EZKL, mode accuracy (Halo2) (published) | 1 | 0.00 % | 38.00 s | 38.00 s | 4807 MB |
| 784_56_10 | EZKL, mode resources (Halo2) (published) | 1 | 6.40 % | 2.66 s | 2.66 s | 221 MB |
| 784_56_10 | opML (fraud proof, not a ZK proof) (published) | 1 | 0.00 % | 3.60 s | 3.60 s | 87 MB |
| 196_24_14_10 | tt-zkml, 7 bits (here) | 32 | 0.87 % | 137 ms | 4.27 ms | 210 MiB |
| 196_24_14_10 | tt-zkml, 10 bits (here) | 32 | 0.62 % | 133 ms | 4.14 ms | 215 MiB |
| 196_24_14_10 | LuminAIR (here) | 1 | 0.00 % | 50 ms | 50 ms | 38 MiB |
| 196_24_14_10 | circomlib-ml (Groth16) (published) | 1 | 0.88 % | 450 ms | 450 ms | 315 MB |
| 196_24_14_10 | zkml (Halo2) (published) | 1 | 0.00 % | 22.20 s | 22.20 s | 2338 MB |
| 196_24_14_10 | EZKL, mode resources (Halo2) (published) | 1 | 17.68 % | 690 ms | 690 ms | 91 MB |
| 196_24_14_10 | opML (fraud proof, not a ZK proof) (published) | 1 | 0.04 % | 850 ms | 850 ms | 70 MB |
