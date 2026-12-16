# tt-zkml against LuminAIR: results

- AMD Ryzen 7 9700X 8-Core Processor, 16 threads, 249 GB, load 1.81 4.62 4.92
- 2026-12-16T04:00Z, REPS=3
- LuminAIR, exit status 101 on 128:1024,1024,1024: an assertion of stwo (log_size <= M31_CIRCLE_LOG_ORDER): its multiplication table would have more rows than stwo can commit. Checked by hand.

Medians over the repetitions. `-`: did not run (see the end).

## Proving time

| Network (batch x widths) | MACs | tt-zkml f32 | tt-zkml bf16 | LuminAIR default | LuminAIR matched |
|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 50.0 ms | 50.5 ms | 68.3 ms | 136.3 ms |
| 32 x 64-64-32 | 0.20 M | 104.1 ms | 78.5 ms | 294.8 ms | 499.5 ms |
| 32 x 64-128-64-32 | 0.59 M | 152.9 ms | 160.6 ms | 1.07 s | 1.84 s |
| 32 x 64-64-64-64-64-64-64-64-64 | 1.05 M | 263.7 ms | 242.9 ms | 2.01 s | 3.45 s |
| 32 x 128-128-128-128 | 1.57 M | 307.9 ms | 329.9 ms | 2.07 s | 3.61 s |
| 32 x 256-256-256 | 4.19 M | 705.4 ms | 705.5 ms | 8.05 s | 13.92 s |
| 32 x 256-256-256-256 | 6.29 M | 1.04 s | 1.04 s | 8.60 s | 14.80 s |
| 32 x 512-512-512 | 16.78 M | 2.66 s | 2.66 s | 32.48 s | 56.23 s |
| 64 x 512-512-512-512 | 50.33 M | 6.27 s | 6.24 s | 68.96 s | - |
| 128 x 1024-1024-1024 | 268.44 M | 31.36 s | 31.68 s | - | - |
| 32 x 64-64-32, softmax | 0.20 M | 87.8 ms | 89.8 ms | 337.2 ms | 551.7 ms |
| 32 x 64-128-64-32, softmax | 0.59 M | 174.1 ms | 155.8 ms | 1.13 s | 1.94 s |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 1.05 M | 279.7 ms | 280.7 ms | 2.27 s | 3.85 s |
| 32 x 128-128-128-128, softmax | 1.57 M | 332.3 ms | 323.4 ms | 2.22 s | 3.75 s |
| 32 x 256-256-256, softmax | 4.19 M | 776.1 ms | 745.3 ms | 8.84 s | 15.00 s |
| 32 x 256-256-256-256, softmax | 6.29 M | 1.09 s | 1.07 s | 8.83 s | 14.99 s |
| 32 x 512-512-512, softmax | 16.78 M | 2.74 s | 2.74 s | 34.87 s | 60.03 s |
| 64 x 512-512-512-512, softmax | 50.33 M | 6.23 s | 6.23 s | 69.32 s | - |
| 128 x 1024-1024-1024, softmax | 268.44 M | 31.61 s | 31.67 s | - | - |

## Execution (tt-zkml: the forward pass on the device; LuminAIR: execution and trace on the CPU)

| Network (batch x widths) | MACs | tt-zkml f32 | tt-zkml bf16 | LuminAIR default | LuminAIR matched |
|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 0.06 ms | 0.06 ms | 3.66 ms | 3.77 ms |
| 32 x 64-64-32 | 0.20 M | 0.07 ms | 0.07 ms | 19.4 ms | 20.4 ms |
| 32 x 64-128-64-32 | 0.59 M | 0.09 ms | 0.09 ms | 57.2 ms | 60.2 ms |
| 32 x 64-64-64-64-64-64-64-64-64 | 1.05 M | 0.12 ms | 0.12 ms | 96.8 ms | 100.9 ms |
| 32 x 128-128-128-128 | 1.57 M | 0.10 ms | 0.10 ms | 147.5 ms | 151.0 ms |
| 32 x 256-256-256 | 4.19 M | 0.10 ms | 0.11 ms | 424.9 ms | 427.0 ms |
| 32 x 256-256-256-256 | 6.29 M | 0.12 ms | 0.20 ms | 625.4 ms | 623.5 ms |
| 32 x 512-512-512 | 16.78 M | 0.16 ms | 0.16 ms | 1.60 s | 1.59 s |
| 64 x 512-512-512-512 | 50.33 M | 0.26 ms | 0.26 ms | 4.72 s | - |
| 128 x 1024-1024-1024 | 268.44 M | 0.60 ms | 0.68 ms | - | - |
| 32 x 64-64-32, softmax | 0.20 M | 0.09 ms | 0.09 ms | 19.8 ms | 20.2 ms |
| 32 x 64-128-64-32, softmax | 0.59 M | 0.11 ms | 0.10 ms | 57.1 ms | 58.4 ms |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 1.05 M | 0.15 ms | 0.14 ms | 94.8 ms | 98.6 ms |
| 32 x 128-128-128-128, softmax | 1.57 M | 0.12 ms | 0.13 ms | 145.8 ms | 149.1 ms |
| 32 x 256-256-256, softmax | 4.19 M | 0.13 ms | 0.14 ms | 426.9 ms | 427.2 ms |
| 32 x 256-256-256-256, softmax | 6.29 M | 0.15 ms | 0.18 ms | 621.5 ms | 620.3 ms |
| 32 x 512-512-512, softmax | 16.78 M | 0.17 ms | 0.18 ms | 1.63 s | 1.61 s |
| 64 x 512-512-512-512, softmax | 50.33 M | 0.28 ms | 0.31 ms | 4.82 s | - |
| 128 x 1024-1024-1024, softmax | 268.44 M | 0.72 ms | 0.72 ms | - | - |

## Verification time

| Network (batch x widths) | MACs | tt-zkml f32 | tt-zkml bf16 | LuminAIR default | LuminAIR matched |
|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 2.89 ms | 2.95 ms | 0.24 ms | 2.58 ms |
| 32 x 64-64-32 | 0.20 M | 5.60 ms | 5.51 ms | 0.38 ms | 4.04 ms |
| 32 x 64-128-64-32 | 0.59 M | 8.55 ms | 8.33 ms | 0.41 ms | 4.72 ms |
| 32 x 64-64-64-64-64-64-64-64-64 | 1.05 M | 14.0 ms | 13.9 ms | 0.42 ms | 5.25 ms |
| 32 x 128-128-128-128 | 1.57 M | 12.2 ms | 12.4 ms | 0.43 ms | 4.99 ms |
| 32 x 256-256-256 | 4.19 M | 20.1 ms | 20.1 ms | 0.46 ms | 5.72 ms |
| 32 x 256-256-256-256 | 6.29 M | 26.1 ms | 26.1 ms | 0.46 ms | 5.69 ms |
| 32 x 512-512-512 | 16.78 M | 49.7 ms | 49.5 ms | 0.48 ms | 6.50 ms |
| 64 x 512-512-512-512 | 50.33 M | 72.6 ms | 73.0 ms | 0.49 ms | - |
| 128 x 1024-1024-1024 | 268.44 M | 182.5 ms | 182.6 ms | - | - |
| 32 x 64-64-32, softmax | 0.20 M | 9.12 ms | 9.12 ms | 0.44 ms | 4.51 ms |
| 32 x 64-128-64-32, softmax | 0.59 M | 11.4 ms | 11.0 ms | 0.47 ms | 5.08 ms |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 1.05 M | 19.5 ms | 19.5 ms | 0.49 ms | 5.31 ms |
| 32 x 128-128-128-128, softmax | 1.57 M | 28.5 ms | 24.1 ms | 0.51 ms | 5.29 ms |
| 32 x 256-256-256, softmax | 4.19 M | 43.4 ms | 43.4 ms | 5.51 ms | 5.90 ms |
| 32 x 256-256-256-256, softmax | 6.29 M | 46.3 ms | 46.1 ms | 0.51 ms | 6.08 ms |
| 32 x 512-512-512, softmax | 16.78 M | 100.4 ms | 99.2 ms | 6.63 ms | 6.55 ms |
| 64 x 512-512-512-512, softmax | 50.33 M | 113.9 ms | 112.6 ms | 0.57 ms | - |
| 128 x 1024-1024-1024, softmax | 268.44 M | 298.1 ms | 298.4 ms | - | - |

## Proof size

| Network (batch x widths) | MACs | tt-zkml f32 | tt-zkml bf16 | LuminAIR default | LuminAIR matched |
|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 359 KiB | 363 KiB | 18 KiB | 348 KiB |
| 32 x 64-64-32 | 0.20 M | 830 KiB | 823 KiB | 29 KiB | 569 KiB |
| 32 x 64-128-64-32 | 0.59 M | 1.3 MiB | 1.3 MiB | 32 KiB | 704 KiB |
| 32 x 64-64-64-64-64-64-64-64-64 | 1.05 M | 2.5 MiB | 2.5 MiB | 33 KiB | 782 KiB |
| 32 x 128-128-128-128 | 1.57 M | 1.8 MiB | 1.7 MiB | 36 KiB | 771 KiB |
| 32 x 256-256-256 | 4.19 M | 2.1 MiB | 2.1 MiB | 41 KiB | 925 KiB |
| 32 x 256-256-256-256 | 6.29 M | 3.0 MiB | 3.0 MiB | 41 KiB | 937 KiB |
| 32 x 512-512-512 | 16.78 M | 3.8 MiB | 3.8 MiB | 44 KiB | 1.1 MiB |
| 64 x 512-512-512-512 | 50.33 M | 5.4 MiB | 5.4 MiB | 46 KiB | - |
| 128 x 1024-1024-1024 | 268.44 M | 7.3 MiB | 7.3 MiB | - | - |
| 32 x 64-64-32, softmax | 0.20 M | 1.5 MiB | 1.5 MiB | 33 KiB | 660 KiB |
| 32 x 64-128-64-32, softmax | 0.59 M | 2.0 MiB | 1.9 MiB | 36 KiB | 770 KiB |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 1.05 M | 3.8 MiB | 3.8 MiB | 40 KiB | 838 KiB |
| 32 x 128-128-128-128, softmax | 1.57 M | 4.3 MiB | 4.3 MiB | 40 KiB | 832 KiB |
| 32 x 256-256-256, softmax | 4.19 M | 7.2 MiB | 7.2 MiB | 44 KiB | 985 KiB |
| 32 x 256-256-256-256, softmax | 6.29 M | 8.0 MiB | 8.0 MiB | 40 KiB | 1008 KiB |
| 32 x 512-512-512, softmax | 16.78 M | 13.9 MiB | 13.9 MiB | 49 KiB | 1.1 MiB |
| 64 x 512-512-512-512, softmax | 50.33 M | 15.5 MiB | 15.5 MiB | 53 KiB | - |
| 128 x 1024-1024-1024, softmax | 268.44 M | 27.5 MiB | 27.5 MiB | - | - |

## Peak memory of the process

| Network (batch x widths) | MACs | tt-zkml f32 | tt-zkml bf16 | LuminAIR default | LuminAIR matched |
|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 131 MiB | 132 MiB | 70 MiB | 123 MiB |
| 32 x 64-64-32 | 0.20 M | 173 MiB | 174 MiB | 521 MiB | 945 MiB |
| 32 x 64-128-64-32 | 0.59 M | 256 MiB | 257 MiB | 2.0 GiB | 3.6 GiB |
| 32 x 64-64-64-64-64-64-64-64-64 | 1.05 M | 347 MiB | 347 MiB | 3.7 GiB | 6.9 GiB |
| 32 x 128-128-128-128 | 1.57 M | 453 MiB | 452 MiB | 4.0 GiB | 7.3 GiB |
| 32 x 256-256-256 | 4.19 M | 985 MiB | 986 MiB | 14.7 GiB | 27.3 GiB |
| 32 x 256-256-256-256 | 6.29 M | 1.3 GiB | 1.3 GiB | 15.9 GiB | 29.0 GiB |
| 32 x 512-512-512 | 16.78 M | 3.3 GiB | 3.3 GiB | 58.7 GiB | 109.1 GiB |
| 64 x 512-512-512-512 | 50.33 M | 7.7 GiB | 7.7 GiB | 126.2 GiB | - |
| 128 x 1024-1024-1024 | 268.44 M | 35.6 GiB | 35.6 GiB | - | - |
| 32 x 64-64-32, softmax | 0.20 M | 184 MiB | 184 MiB | 541 MiB | 979 MiB |
| 32 x 64-128-64-32, softmax | 0.59 M | 260 MiB | 260 MiB | 2.0 GiB | 3.7 GiB |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 1.05 M | 352 MiB | 353 MiB | 4.0 GiB | 7.3 GiB |
| 32 x 128-128-128-128, softmax | 1.57 M | 464 MiB | 464 MiB | 4.0 GiB | 7.3 GiB |
| 32 x 256-256-256, softmax | 4.19 M | 1008 MiB | 1007 MiB | 15.6 GiB | 28.8 GiB |
| 32 x 256-256-256-256, softmax | 6.29 M | 1.3 GiB | 1.3 GiB | 15.9 GiB | 29.1 GiB |
| 32 x 512-512-512, softmax | 16.78 M | 3.4 GiB | 3.4 GiB | 62.4 GiB | 115.1 GiB |
| 64 x 512-512-512-512, softmax | 50.33 M | 7.7 GiB | 7.7 GiB | 126.2 GiB | - |
| 128 x 1024-1024-1024, softmax | 268.44 M | 35.7 GiB | 35.7 GiB | - | - |

## Proving: tt-zkml against LuminAIR

| Network | tt-zkml f32 | LuminAIR at tt-zkml's parameters | LuminAIR / tt-zkml | LuminAIR as shipped | LuminAIR / tt-zkml |
|---|---|---|---|---|---|
| 32 x 32-32 | 50.0 ms | 136.3 ms | 2.7x | 68.3 ms | 1.4x |
| 32 x 64-64-32 | 104.1 ms | 499.5 ms | 4.8x | 294.8 ms | 2.8x |
| 32 x 64-128-64-32 | 152.9 ms | 1.84 s | 12.1x | 1.07 s | 7.0x |
| 32 x 64-64-64-64-64-64-64-64-64 | 263.7 ms | 3.45 s | 13.1x | 2.01 s | 7.6x |
| 32 x 128-128-128-128 | 307.9 ms | 3.61 s | 11.7x | 2.07 s | 6.7x |
| 32 x 256-256-256 | 705.4 ms | 13.92 s | 19.7x | 8.05 s | 11.4x |
| 32 x 256-256-256-256 | 1.04 s | 14.80 s | 14.2x | 8.60 s | 8.3x |
| 32 x 512-512-512 | 2.66 s | 56.23 s | 21.1x | 32.48 s | 12.2x |
| 64 x 512-512-512-512 | 6.27 s | - | - | 68.96 s | 11.0x |
| 128 x 1024-1024-1024 | 31.36 s | - | - | - | - |
| 32 x 64-64-32, softmax | 87.8 ms | 551.7 ms | 6.3x | 337.2 ms | 3.8x |
| 32 x 64-128-64-32, softmax | 174.1 ms | 1.94 s | 11.1x | 1.13 s | 6.5x |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 279.7 ms | 3.85 s | 13.8x | 2.27 s | 8.1x |
| 32 x 128-128-128-128, softmax | 332.3 ms | 3.75 s | 11.3x | 2.22 s | 6.7x |
| 32 x 256-256-256, softmax | 776.1 ms | 15.00 s | 19.3x | 8.84 s | 11.4x |
| 32 x 256-256-256-256, softmax | 1.09 s | 14.99 s | 13.7x | 8.83 s | 8.1x |
| 32 x 512-512-512, softmax | 2.74 s | 60.03 s | 21.9x | 34.87 s | 12.7x |
| 64 x 512-512-512-512, softmax | 6.23 s | - | - | 69.32 s | 11.1x |
| 128 x 1024-1024-1024, softmax | 31.61 s | - | - | - | - |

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
| 32 x 512-512-512 | 0.806 | 1.853 % | 1.908 % | 0.290 % | 0.0549 / 97 % | 0.0089 / 100 % |
| 64 x 512-512-512-512 | 0.810 | 2.202 % | 2.265 % | 0.341 % | 0.0778 / 98 % | 0.0113 / 100 % |
| 128 x 1024-1024-1024 | 0.825 | 1.948 % | 2.010 % | - | 0.0703 / 97 % | - |
| 32 x 64-64-32, softmax | 0.043 | 5.489 % | 5.496 % | 0.209 % | 0.0069 / 97 % | 0.0004 / 100 % |
| 32 x 64-128-64-32, softmax | 0.042 | 5.673 % | 5.732 % | 0.220 % | 0.0059 / 88 % | 0.0004 / 100 % |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 0.021 | 11.303 % | 11.678 % | 0.423 % | 0.0056 / 88 % | 0.0004 / 100 % |
| 32 x 128-128-128-128, softmax | 0.010 | 23.737 % | 23.750 % | 0.777 % | 0.0045 / 75 % | 0.0003 / 100 % |
| 32 x 256-256-256, softmax | 0.005 | 42.253 % | 42.257 % | 1.371 % | 0.0043 / 75 % | 0.0003 / 100 % |
| 32 x 256-256-256-256, softmax | 0.005 | 42.386 % | 42.376 % | 1.410 % | 0.0050 / 59 % | 0.0003 / 97 % |
| 32 x 512-512-512, softmax | 0.003 | 70.207 % | 70.210 % | 2.797 % | 0.0040 / 53 % | 0.0003 / 97 % |
| 64 x 512-512-512-512, softmax | 0.003 | 68.471 % | 68.476 % | 2.756 % | 0.0041 / 55 % | 0.0003 / 94 % |
| 128 x 1024-1024-1024, softmax | 0.001 | 86.620 % | 86.623 % | - | 0.0042 / 32 % | - |

## Did not run

- LuminAIR matched, 64 x 512-512-512-512: out of memory (killed, exit status 134)
- LuminAIR default, 128 x 1024-1024-1024: exit status 101
- LuminAIR matched, 128 x 1024-1024-1024: exit status 101
- LuminAIR matched, 64 x 512-512-512-512, softmax: out of memory (killed, exit status 134)
- LuminAIR default, 128 x 1024-1024-1024, softmax: exit status 101
- LuminAIR matched, 128 x 1024-1024-1024, softmax: exit status 101
