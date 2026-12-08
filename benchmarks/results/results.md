# tt-zkml against LuminAIR: results

- AMD Ryzen 7 7700X 8-Core Processor, 8 threads, 62 GB, load 3.05 2.82 3.16
- 2026-12-08T20:33Z, REPS=3

Medians over the repetitions. `-`: did not run (see the end).

## Proving time

| Network (batch x widths) | MACs | tt-zkml f32 | tt-zkml bf16 | LuminAIR default | LuminAIR matched |
|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 30.9 ms | 52.6 ms | 84.2 ms | 153.5 ms |
| 32 x 64-64-32 | 0.20 M | 87.0 ms | 90.6 ms | 395.8 ms | 673.4 ms |
| 32 x 64-128-64-32 | 0.59 M | 178.5 ms | 172.1 ms | 1.52 s | 2.55 s |
| 32 x 64-64-64-64-64-64-64-64-64 | 1.05 M | 311.8 ms | 281.8 ms | 2.79 s | 4.68 s |
| 32 x 128-128-128-128 | 1.57 M | 370.3 ms | 364.0 ms | 2.79 s | 4.84 s |
| 32 x 256-256-256 | 4.19 M | 888.4 ms | 861.5 ms | 11.38 s | 20.32 s |
| 32 x 256-256-256-256 | 6.29 M | 1.26 s | 1.26 s | 12.14 s | 21.61 s |
| 32 x 512-512-512 | 16.78 M | 3.28 s | 3.26 s | - | - |
| 64 x 512-512-512-512 | 50.33 M | 7.89 s | 7.88 s | - | - |
| 128 x 1024-1024-1024 | 268.44 M | 46.05 s | 46.28 s | - | - |
| 32 x 64-64-32, softmax | 0.20 M | 105.8 ms | 108.8 ms | 468.5 ms | 738.0 ms |
| 32 x 64-128-64-32, softmax | 0.59 M | 191.8 ms | 177.9 ms | 1.55 s | 2.63 s |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 1.05 M | 316.3 ms | 301.8 ms | 3.21 s | 5.32 s |
| 32 x 128-128-128-128, softmax | 1.57 M | 386.8 ms | 392.3 ms | 3.00 s | 5.20 s |
| 32 x 256-256-256, softmax | 4.19 M | 943.6 ms | 906.7 ms | 12.32 s | 20.69 s |
| 32 x 256-256-256-256, softmax | 6.29 M | 1.34 s | 1.33 s | 12.51 s | 21.76 s |
| 32 x 512-512-512, softmax | 16.78 M | 3.54 s | 3.56 s | - | - |
| 64 x 512-512-512-512, softmax | 50.33 M | 7.92 s | 8.08 s | - | - |
| 128 x 1024-1024-1024, softmax | 268.44 M | 63.09 s | 59.49 s | - | - |

## Execution (tt-zkml: the forward pass on the device; LuminAIR: execution and trace on the CPU)

| Network (batch x widths) | MACs | tt-zkml f32 | tt-zkml bf16 | LuminAIR default | LuminAIR matched |
|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 0.10 ms | 0.09 ms | 4.73 ms | 4.68 ms |
| 32 x 64-64-32 | 0.20 M | 0.09 ms | 0.10 ms | 24.7 ms | 25.2 ms |
| 32 x 64-128-64-32 | 0.59 M | 0.11 ms | 0.13 ms | 72.7 ms | 73.6 ms |
| 32 x 64-64-64-64-64-64-64-64-64 | 1.05 M | 0.14 ms | 0.14 ms | 118.4 ms | 117.9 ms |
| 32 x 128-128-128-128 | 1.57 M | 0.12 ms | 0.12 ms | 183.7 ms | 182.1 ms |
| 32 x 256-256-256 | 4.19 M | 0.13 ms | 0.13 ms | 564.1 ms | 559.6 ms |
| 32 x 256-256-256-256 | 6.29 M | 0.14 ms | 0.14 ms | 848.6 ms | 837.6 ms |
| 32 x 512-512-512 | 16.78 M | 0.17 ms | 0.17 ms | - | - |
| 64 x 512-512-512-512 | 50.33 M | 0.26 ms | 0.28 ms | - | - |
| 128 x 1024-1024-1024 | 268.44 M | 0.55 ms | 0.65 ms | - | - |
| 32 x 64-64-32, softmax | 0.20 M | 0.11 ms | 0.11 ms | 25.3 ms | 25.5 ms |
| 32 x 64-128-64-32, softmax | 0.59 M | 0.14 ms | 0.12 ms | 73.1 ms | 73.3 ms |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 1.05 M | 0.18 ms | 0.17 ms | 122.0 ms | 122.1 ms |
| 32 x 128-128-128-128, softmax | 1.57 M | 0.15 ms | 0.16 ms | 179.2 ms | 181.7 ms |
| 32 x 256-256-256, softmax | 4.19 M | 0.16 ms | 0.16 ms | 546.2 ms | 564.1 ms |
| 32 x 256-256-256-256, softmax | 6.29 M | 0.17 ms | 0.17 ms | 819.6 ms | 820.2 ms |
| 32 x 512-512-512, softmax | 16.78 M | 0.26 ms | 0.21 ms | - | - |
| 64 x 512-512-512-512, softmax | 50.33 M | 0.28 ms | 0.31 ms | - | - |
| 128 x 1024-1024-1024, softmax | 268.44 M | 0.83 ms | 0.76 ms | - | - |

## Verification time

| Network (batch x widths) | MACs | tt-zkml f32 | tt-zkml bf16 | LuminAIR default | LuminAIR matched |
|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 2.37 ms | 2.42 ms | 0.23 ms | 1.85 ms |
| 32 x 64-64-32 | 0.20 M | 6.65 ms | 4.72 ms | 0.37 ms | 3.28 ms |
| 32 x 64-128-64-32 | 0.59 M | 7.93 ms | 7.45 ms | 3.56 ms | 3.23 ms |
| 32 x 64-64-64-64-64-64-64-64-64 | 1.05 M | 11.7 ms | 12.0 ms | 12.3 ms | 3.63 ms |
| 32 x 128-128-128-128 | 1.57 M | 11.3 ms | 11.0 ms | 0.42 ms | 3.50 ms |
| 32 x 256-256-256 | 4.19 M | 20.3 ms | 19.2 ms | 0.45 ms | 4.07 ms |
| 32 x 256-256-256-256 | 6.29 M | 25.8 ms | 26.8 ms | 0.45 ms | 3.97 ms |
| 32 x 512-512-512 | 16.78 M | 54.0 ms | 53.8 ms | - | - |
| 64 x 512-512-512-512 | 50.33 M | 79.1 ms | 80.6 ms | - | - |
| 128 x 1024-1024-1024 | 268.44 M | 351.2 ms | 426.8 ms | - | - |
| 32 x 64-64-32, softmax | 0.20 M | 7.63 ms | 7.65 ms | 0.43 ms | 3.19 ms |
| 32 x 64-128-64-32, softmax | 0.59 M | 9.70 ms | 9.99 ms | 0.48 ms | 3.59 ms |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 1.05 M | 17.3 ms | 17.3 ms | 0.50 ms | 3.73 ms |
| 32 x 128-128-128-128, softmax | 1.57 M | 19.6 ms | 19.3 ms | 6.80 ms | 3.68 ms |
| 32 x 256-256-256, softmax | 4.19 M | 39.0 ms | 39.0 ms | 0.51 ms | 4.38 ms |
| 32 x 256-256-256-256, softmax | 6.29 M | 41.6 ms | 41.5 ms | 14.1 ms | 18.1 ms |
| 32 x 512-512-512, softmax | 16.78 M | 98.0 ms | 97.9 ms | - | - |
| 64 x 512-512-512-512, softmax | 50.33 M | 106.1 ms | 107.6 ms | - | - |
| 128 x 1024-1024-1024, softmax | 268.44 M | 478.3 ms | 533.5 ms | - | - |

## Proof size

| Network (batch x widths) | MACs | tt-zkml f32 | tt-zkml bf16 | LuminAIR default | LuminAIR matched |
|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 219 KiB | 218 KiB | 18 KiB | 215 KiB |
| 32 x 64-64-32 | 0.20 M | 493 KiB | 488 KiB | 29 KiB | 348 KiB |
| 32 x 64-128-64-32 | 0.59 M | 791 KiB | 774 KiB | 32 KiB | 415 KiB |
| 32 x 64-64-64-64-64-64-64-64-64 | 1.05 M | 1.5 MiB | 1.5 MiB | 33 KiB | 466 KiB |
| 32 x 128-128-128-128 | 1.57 M | 1.0 MiB | 1.0 MiB | 36 KiB | 462 KiB |
| 32 x 256-256-256 | 4.19 M | 1.2 MiB | 1.2 MiB | 41 KiB | 555 KiB |
| 32 x 256-256-256-256 | 6.29 M | 1.7 MiB | 1.7 MiB | 41 KiB | 545 KiB |
| 32 x 512-512-512 | 16.78 M | 2.2 MiB | 2.2 MiB | - | - |
| 64 x 512-512-512-512 | 50.33 M | 3.2 MiB | 3.2 MiB | - | - |
| 128 x 1024-1024-1024 | 268.44 M | 4.4 MiB | 4.4 MiB | - | - |
| 32 x 64-64-32, softmax | 0.20 M | 889 KiB | 884 KiB | 33 KiB | 394 KiB |
| 32 x 64-128-64-32, softmax | 0.59 M | 1.1 MiB | 1.1 MiB | 36 KiB | 456 KiB |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 1.05 M | 2.2 MiB | 2.2 MiB | 40 KiB | 494 KiB |
| 32 x 128-128-128-128, softmax | 1.57 M | 2.5 MiB | 2.5 MiB | 40 KiB | 488 KiB |
| 32 x 256-256-256, softmax | 4.19 M | 4.1 MiB | 4.1 MiB | 44 KiB | 583 KiB |
| 32 x 256-256-256-256, softmax | 6.29 M | 4.6 MiB | 4.6 MiB | 40 KiB | 578 KiB |
| 32 x 512-512-512, softmax | 16.78 M | 8.0 MiB | 8.0 MiB | - | - |
| 64 x 512-512-512-512, softmax | 50.33 M | 8.9 MiB | 8.9 MiB | - | - |
| 128 x 1024-1024-1024, softmax | 268.44 M | 15.9 MiB | 15.9 MiB | - | - |

## Peak memory of the process

| Network (batch x widths) | MACs | tt-zkml f32 | tt-zkml bf16 | LuminAIR default | LuminAIR matched |
|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 120 MiB | 121 MiB | 70 MiB | 123 MiB |
| 32 x 64-64-32 | 0.20 M | 161 MiB | 161 MiB | 521 MiB | 945 MiB |
| 32 x 64-128-64-32 | 0.59 M | 241 MiB | 241 MiB | 2.0 GiB | 3.6 GiB |
| 32 x 64-64-64-64-64-64-64-64-64 | 1.05 M | 334 MiB | 334 MiB | 3.7 GiB | 6.9 GiB |
| 32 x 128-128-128-128 | 1.57 M | 431 MiB | 431 MiB | 4.0 GiB | 7.3 GiB |
| 32 x 256-256-256 | 4.19 M | 959 MiB | 959 MiB | 14.7 GiB | 27.3 GiB |
| 32 x 256-256-256-256 | 6.29 M | 1.3 GiB | 1.3 GiB | 15.9 GiB | 29.0 GiB |
| 32 x 512-512-512 | 16.78 M | 3.3 GiB | 3.3 GiB | - | - |
| 64 x 512-512-512-512 | 50.33 M | 7.7 GiB | 7.7 GiB | - | - |
| 128 x 1024-1024-1024 | 268.44 M | 30.8 GiB | 30.8 GiB | - | - |
| 32 x 64-64-32, softmax | 0.20 M | 173 MiB | 172 MiB | 540 MiB | 979 MiB |
| 32 x 64-128-64-32, softmax | 0.59 M | 245 MiB | 245 MiB | 2.0 GiB | 3.7 GiB |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 1.05 M | 341 MiB | 340 MiB | 4.0 GiB | 7.3 GiB |
| 32 x 128-128-128-128, softmax | 1.57 M | 441 MiB | 441 MiB | 4.0 GiB | 7.3 GiB |
| 32 x 256-256-256, softmax | 4.19 M | 982 MiB | 977 MiB | 15.6 GiB | 28.8 GiB |
| 32 x 256-256-256-256, softmax | 6.29 M | 1.3 GiB | 1.3 GiB | 15.9 GiB | 29.1 GiB |
| 32 x 512-512-512, softmax | 16.78 M | 3.3 GiB | 3.3 GiB | - | - |
| 64 x 512-512-512-512, softmax | 50.33 M | 7.7 GiB | 7.7 GiB | - | - |
| 128 x 1024-1024-1024, softmax | 268.44 M | 30.8 GiB | 30.8 GiB | - | - |

## Proving: tt-zkml against LuminAIR

| Network | tt-zkml f32 | LuminAIR at tt-zkml's parameters | LuminAIR / tt-zkml | LuminAIR as shipped | LuminAIR / tt-zkml |
|---|---|---|---|---|---|
| 32 x 32-32 | 30.9 ms | 153.5 ms | 5.0x | 84.2 ms | 2.7x |
| 32 x 64-64-32 | 87.0 ms | 673.4 ms | 7.7x | 395.8 ms | 4.5x |
| 32 x 64-128-64-32 | 178.5 ms | 2.55 s | 14.3x | 1.52 s | 8.5x |
| 32 x 64-64-64-64-64-64-64-64-64 | 311.8 ms | 4.68 s | 15.0x | 2.79 s | 8.9x |
| 32 x 128-128-128-128 | 370.3 ms | 4.84 s | 13.1x | 2.79 s | 7.5x |
| 32 x 256-256-256 | 888.4 ms | 20.32 s | 22.9x | 11.38 s | 12.8x |
| 32 x 256-256-256-256 | 1.26 s | 21.61 s | 17.1x | 12.14 s | 9.6x |
| 32 x 512-512-512 | 3.28 s | - | - | - | - |
| 64 x 512-512-512-512 | 7.89 s | - | - | - | - |
| 128 x 1024-1024-1024 | 46.05 s | - | - | - | - |
| 32 x 64-64-32, softmax | 105.8 ms | 738.0 ms | 7.0x | 468.5 ms | 4.4x |
| 32 x 64-128-64-32, softmax | 191.8 ms | 2.63 s | 13.7x | 1.55 s | 8.1x |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 316.3 ms | 5.32 s | 16.8x | 3.21 s | 10.1x |
| 32 x 128-128-128-128, softmax | 386.8 ms | 5.20 s | 13.4x | 3.00 s | 7.8x |
| 32 x 256-256-256, softmax | 943.6 ms | 20.69 s | 21.9x | 12.32 s | 13.1x |
| 32 x 256-256-256-256, softmax | 1.34 s | 21.76 s | 16.3x | 12.51 s | 9.4x |
| 32 x 512-512-512, softmax | 3.54 s | - | - | - | - |
| 64 x 512-512-512-512, softmax | 7.92 s | - | - | - | - |
| 128 x 1024-1024-1024, softmax | 63.09 s | - | - | - | - |

## Precision against the network in 64-bit floats

Relative RMS error of the output (sqrt(sum err^2 / sum ref^2)), the largest absolute error, and the share of rows whose largest output is
at the same position as in the reference. LuminAIR's output does not depend on the commitment parameters.

| Network | RMS of the reference | tt-zkml f32 | tt-zkml bf16 | LuminAIR | tt-zkml f32: max abs / argmax | LuminAIR: max abs / argmax |
|---|---|---|---|---|---|---|
| 32 x 32-32 | 0.807 | 1.407 % | 1.464 % | 0.059 % | 0.0328 / 100 % | 0.0015 / 100 % |
| 32 x 64-64-32 | 0.846 | 1.886 % | 1.931 % | 0.100 % | 0.0459 / 97 % | 0.0031 / 100 % |
| 32 x 64-128-64-32 | 0.792 | 2.304 % | 2.425 % | 0.134 % | 0.0581 / 94 % | 0.0039 / 100 % |
| 32 x 64-64-64-64-64-64-64-64-64 | 0.758 | 3.576 % | 3.994 % | 0.197 % | 0.1117 / 97 % | 0.0068 / 100 % |
| 32 x 128-128-128-128 | 0.759 | 2.332 % | 2.350 % | 0.169 % | 0.0702 / 100 % | 0.0054 / 100 % |
| 32 x 256-256-256 | 0.835 | 1.915 % | 1.980 % | 0.200 % | 0.0577 / 97 % | 0.0064 / 100 % |
| 32 x 256-256-256-256 | 0.840 | 2.247 % | 2.342 % | 0.229 % | 0.0731 / 97 % | 0.0072 / 97 % |
| 32 x 512-512-512 | 0.806 | 1.853 % | 1.908 % | - | 0.0549 / 97 % | - |
| 64 x 512-512-512-512 | 0.810 | 2.202 % | 2.265 % | - | 0.0778 / 98 % | - |
| 128 x 1024-1024-1024 | 0.825 | 1.948 % | 2.010 % | - | 0.0703 / 97 % | - |
| 32 x 64-64-32, softmax | 0.043 | 5.489 % | 5.496 % | 0.209 % | 0.0069 / 97 % | 0.0004 / 100 % |
| 32 x 64-128-64-32, softmax | 0.042 | 5.673 % | 5.732 % | 0.220 % | 0.0059 / 88 % | 0.0004 / 100 % |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 0.021 | 11.303 % | 11.678 % | 0.423 % | 0.0056 / 88 % | 0.0004 / 100 % |
| 32 x 128-128-128-128, softmax | 0.010 | 23.737 % | 23.750 % | 0.777 % | 0.0045 / 75 % | 0.0003 / 100 % |
| 32 x 256-256-256, softmax | 0.005 | 42.253 % | 42.257 % | 1.371 % | 0.0043 / 75 % | 0.0003 / 100 % |
| 32 x 256-256-256-256, softmax | 0.005 | 42.386 % | 42.376 % | 1.410 % | 0.0050 / 59 % | 0.0003 / 97 % |
| 32 x 512-512-512, softmax | 0.003 | 70.207 % | 70.210 % | - | 0.0040 / 53 % | - |
| 64 x 512-512-512-512, softmax | 0.003 | 68.471 % | 68.476 % | - | 0.0041 / 55 % | - |
| 128 x 1024-1024-1024, softmax | 0.001 | 86.620 % | 86.623 % | - | 0.0042 / 32 % | - |

## Did not run

- LuminAIR default, 32 x 512-512-512: out of memory (killed at the 31 GiB memory limit of the container)
- LuminAIR matched, 32 x 512-512-512: out of memory (killed at the 31 GiB memory limit of the container)
- LuminAIR default, 64 x 512-512-512-512: out of memory (killed at the 31 GiB memory limit of the container)
- LuminAIR matched, 64 x 512-512-512-512: out of memory (killed at the 31 GiB memory limit of the container)
- LuminAIR default, 128 x 1024-1024-1024: out of memory (killed at the 31 GiB memory limit of the container)
- LuminAIR matched, 128 x 1024-1024-1024: out of memory (killed at the 31 GiB memory limit of the container)
- LuminAIR default, 32 x 512-512-512, softmax: out of memory (killed at the 31 GiB memory limit of the container)
- LuminAIR matched, 32 x 512-512-512, softmax: out of memory (killed at the 31 GiB memory limit of the container)
- LuminAIR default, 64 x 512-512-512-512, softmax: out of memory (killed at the 31 GiB memory limit of the container)
- LuminAIR matched, 64 x 512-512-512-512, softmax: out of memory (killed at the 31 GiB memory limit of the container)
- LuminAIR default, 128 x 1024-1024-1024, softmax: out of memory (killed, exit status 134)
- LuminAIR matched, 128 x 1024-1024-1024, softmax: out of memory (killed, exit status 134)
