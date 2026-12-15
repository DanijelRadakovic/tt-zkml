# tt-zkml against LuminAIR: results

- AMD Ryzen 7 7700X 8-Core Processor, 8 threads, 62 GB, load 5.18 2.31 0.92
- 2026-12-15T11:31Z, REPS=3

Medians over the repetitions. `-`: did not run (see the end).

## Proving time

| Network (batch x widths) | MACs | tt-zkml f32 | tt-zkml bf16 | LuminAIR default | LuminAIR matched |
|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 32.7 ms | 36.3 ms | 78.5 ms | 147.7 ms |
| 32 x 64-64-32 | 0.20 M | 87.8 ms | 83.6 ms | 364.3 ms | 624.7 ms |
| 32 x 64-128-64-32 | 0.59 M | 163.0 ms | 170.1 ms | 1.42 s | 2.37 s |
| 32 x 64-64-64-64-64-64-64-64-64 | 1.05 M | 298.8 ms | 275.2 ms | 2.71 s | 4.60 s |
| 32 x 128-128-128-128 | 1.57 M | 352.8 ms | 365.9 ms | 2.78 s | 4.79 s |
| 32 x 256-256-256 | 4.19 M | 831.4 ms | 833.4 ms | 11.45 s | 19.43 s |
| 32 x 256-256-256-256 | 6.29 M | 1.25 s | 1.27 s | 12.22 s | 20.60 s |
| 32 x 512-512-512 | 16.78 M | 3.24 s | 3.21 s | - | - |
| 64 x 512-512-512-512 | 50.33 M | 7.83 s | 7.81 s | - | - |
| 128 x 1024-1024-1024 | 268.44 M | 43.85 s | 43.00 s | - | - |
| 32 x 64-64-32, softmax | 0.20 M | 92.1 ms | 99.0 ms | 418.1 ms | 712.2 ms |
| 32 x 64-128-64-32, softmax | 0.59 M | 194.2 ms | 179.3 ms | 1.49 s | 2.60 s |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 1.05 M | 315.3 ms | 319.1 ms | 3.10 s | 5.17 s |
| 32 x 128-128-128-128, softmax | 1.57 M | 385.7 ms | 378.2 ms | 2.99 s | 5.08 s |
| 32 x 256-256-256, softmax | 4.19 M | 880.1 ms | 880.1 ms | 12.21 s | 20.64 s |
| 32 x 256-256-256-256, softmax | 6.29 M | 1.30 s | 1.27 s | 12.28 s | 20.72 s |
| 32 x 512-512-512, softmax | 16.78 M | 3.32 s | 3.33 s | - | - |
| 64 x 512-512-512-512, softmax | 50.33 M | 7.67 s | 7.88 s | - | - |
| 128 x 1024-1024-1024, softmax | 268.44 M | 46.94 s | 50.66 s | - | - |

## Execution (tt-zkml: the forward pass on the device; LuminAIR: execution and trace on the CPU)

| Network (batch x widths) | MACs | tt-zkml f32 | tt-zkml bf16 | LuminAIR default | LuminAIR matched |
|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 0.08 ms | 0.08 ms | 4.62 ms | 4.45 ms |
| 32 x 64-64-32 | 0.20 M | 0.09 ms | 0.09 ms | 23.6 ms | 24.2 ms |
| 32 x 64-128-64-32 | 0.59 M | 0.11 ms | 0.11 ms | 68.2 ms | 68.4 ms |
| 32 x 64-64-64-64-64-64-64-64-64 | 1.05 M | 0.13 ms | 0.13 ms | 113.0 ms | 112.1 ms |
| 32 x 128-128-128-128 | 1.57 M | 0.12 ms | 0.12 ms | 174.6 ms | 174.7 ms |
| 32 x 256-256-256 | 4.19 M | 0.12 ms | 0.13 ms | 545.2 ms | 551.7 ms |
| 32 x 256-256-256-256 | 6.29 M | 0.14 ms | 0.14 ms | 797.2 ms | 784.9 ms |
| 32 x 512-512-512 | 16.78 M | 0.17 ms | 0.17 ms | - | - |
| 64 x 512-512-512-512 | 50.33 M | 0.25 ms | 0.27 ms | - | - |
| 128 x 1024-1024-1024 | 268.44 M | 0.56 ms | 0.58 ms | - | - |
| 32 x 64-64-32, softmax | 0.20 M | 0.11 ms | 0.11 ms | 25.1 ms | 25.0 ms |
| 32 x 64-128-64-32, softmax | 0.59 M | 0.13 ms | 0.12 ms | 70.1 ms | 69.9 ms |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 1.05 M | 0.16 ms | 0.18 ms | 113.7 ms | 114.5 ms |
| 32 x 128-128-128-128, softmax | 1.57 M | 0.13 ms | 0.14 ms | 176.0 ms | 176.1 ms |
| 32 x 256-256-256, softmax | 4.19 M | 0.14 ms | 0.16 ms | 539.3 ms | 536.9 ms |
| 32 x 256-256-256-256, softmax | 6.29 M | 0.16 ms | 0.17 ms | 796.7 ms | 805.1 ms |
| 32 x 512-512-512, softmax | 16.78 M | 0.19 ms | 0.20 ms | - | - |
| 64 x 512-512-512-512, softmax | 50.33 M | 0.28 ms | 0.29 ms | - | - |
| 128 x 1024-1024-1024, softmax | 268.44 M | 0.69 ms | 0.66 ms | - | - |

## Verification time

| Network (batch x widths) | MACs | tt-zkml f32 | tt-zkml bf16 | LuminAIR default | LuminAIR matched |
|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 3.56 ms | 3.69 ms | 0.22 ms | 2.90 ms |
| 32 x 64-64-32 | 0.20 M | 6.56 ms | 6.48 ms | 0.34 ms | 4.51 ms |
| 32 x 64-128-64-32 | 0.59 M | 9.56 ms | 9.64 ms | 0.36 ms | 5.31 ms |
| 32 x 64-64-64-64-64-64-64-64-64 | 1.05 M | 15.3 ms | 15.2 ms | 8.97 ms | 5.84 ms |
| 32 x 128-128-128-128 | 1.57 M | 14.1 ms | 13.8 ms | 0.40 ms | 5.68 ms |
| 32 x 256-256-256 | 4.19 M | 22.7 ms | 23.0 ms | 0.44 ms | 6.65 ms |
| 32 x 256-256-256-256 | 6.29 M | 30.4 ms | 30.6 ms | 0.43 ms | 6.65 ms |
| 32 x 512-512-512 | 16.78 M | 59.4 ms | 58.4 ms | - | - |
| 64 x 512-512-512-512 | 50.33 M | 85.9 ms | 86.4 ms | - | - |
| 128 x 1024-1024-1024 | 268.44 M | 411.0 ms | 382.1 ms | - | - |
| 32 x 64-64-32, softmax | 0.20 M | 10.4 ms | 10.4 ms | 0.42 ms | 5.49 ms |
| 32 x 64-128-64-32, softmax | 0.59 M | 12.4 ms | 12.3 ms | 0.45 ms | 6.03 ms |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 1.05 M | 21.7 ms | 21.9 ms | 0.47 ms | 6.25 ms |
| 32 x 128-128-128-128, softmax | 1.57 M | 24.6 ms | 24.9 ms | 7.66 ms | 6.29 ms |
| 32 x 256-256-256, softmax | 4.19 M | 48.0 ms | 47.9 ms | 14.1 ms | 7.21 ms |
| 32 x 256-256-256-256, softmax | 6.29 M | 51.9 ms | 52.1 ms | 13.8 ms | 20.0 ms |
| 32 x 512-512-512, softmax | 16.78 M | 114.4 ms | 114.8 ms | - | - |
| 64 x 512-512-512-512, softmax | 50.33 M | 126.6 ms | 126.3 ms | - | - |
| 128 x 1024-1024-1024, softmax | 268.44 M | 446.5 ms | 561.7 ms | - | - |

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
| 32 x 512-512-512 | 16.78 M | 3.8 MiB | 3.8 MiB | - | - |
| 64 x 512-512-512-512 | 50.33 M | 5.4 MiB | 5.4 MiB | - | - |
| 128 x 1024-1024-1024 | 268.44 M | 7.3 MiB | 7.3 MiB | - | - |
| 32 x 64-64-32, softmax | 0.20 M | 1.5 MiB | 1.5 MiB | 33 KiB | 660 KiB |
| 32 x 64-128-64-32, softmax | 0.59 M | 2.0 MiB | 1.9 MiB | 36 KiB | 770 KiB |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 1.05 M | 3.8 MiB | 3.8 MiB | 40 KiB | 838 KiB |
| 32 x 128-128-128-128, softmax | 1.57 M | 4.3 MiB | 4.3 MiB | 40 KiB | 832 KiB |
| 32 x 256-256-256, softmax | 4.19 M | 7.2 MiB | 7.2 MiB | 44 KiB | 985 KiB |
| 32 x 256-256-256-256, softmax | 6.29 M | 8.0 MiB | 8.0 MiB | 40 KiB | 1008 KiB |
| 32 x 512-512-512, softmax | 16.78 M | 13.9 MiB | 13.9 MiB | - | - |
| 64 x 512-512-512-512, softmax | 50.33 M | 15.5 MiB | 15.5 MiB | - | - |
| 128 x 1024-1024-1024, softmax | 268.44 M | 27.5 MiB | 27.5 MiB | - | - |

## Peak memory of the process

| Network (batch x widths) | MACs | tt-zkml f32 | tt-zkml bf16 | LuminAIR default | LuminAIR matched |
|---|---|---|---|---|---|
| 32 x 32-32 | 0.03 M | 123 MiB | 123 MiB | 70 MiB | 123 MiB |
| 32 x 64-64-32 | 0.20 M | 162 MiB | 161 MiB | 521 MiB | 944 MiB |
| 32 x 64-128-64-32 | 0.59 M | 242 MiB | 241 MiB | 2.0 GiB | 3.6 GiB |
| 32 x 64-64-64-64-64-64-64-64-64 | 1.05 M | 335 MiB | 335 MiB | 3.7 GiB | 6.9 GiB |
| 32 x 128-128-128-128 | 1.57 M | 435 MiB | 435 MiB | 4.0 GiB | 7.3 GiB |
| 32 x 256-256-256 | 4.19 M | 960 MiB | 960 MiB | 14.7 GiB | 27.3 GiB |
| 32 x 256-256-256-256 | 6.29 M | 1.3 GiB | 1.3 GiB | 15.9 GiB | 29.0 GiB |
| 32 x 512-512-512 | 16.78 M | 3.3 GiB | 3.3 GiB | - | - |
| 64 x 512-512-512-512 | 50.33 M | 7.7 GiB | 7.7 GiB | - | - |
| 128 x 1024-1024-1024 | 268.44 M | 30.9 GiB | 30.9 GiB | - | - |
| 32 x 64-64-32, softmax | 0.20 M | 174 MiB | 174 MiB | 540 MiB | 979 MiB |
| 32 x 64-128-64-32, softmax | 0.59 M | 246 MiB | 248 MiB | 2.0 GiB | 3.7 GiB |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 1.05 M | 342 MiB | 342 MiB | 4.0 GiB | 7.3 GiB |
| 32 x 128-128-128-128, softmax | 1.57 M | 448 MiB | 448 MiB | 4.0 GiB | 7.3 GiB |
| 32 x 256-256-256, softmax | 4.19 M | 984 MiB | 985 MiB | 15.6 GiB | 28.8 GiB |
| 32 x 256-256-256-256, softmax | 6.29 M | 1.3 GiB | 1.3 GiB | 15.9 GiB | 29.1 GiB |
| 32 x 512-512-512, softmax | 16.78 M | 3.3 GiB | 3.3 GiB | - | - |
| 64 x 512-512-512-512, softmax | 50.33 M | 7.7 GiB | 7.7 GiB | - | - |
| 128 x 1024-1024-1024, softmax | 268.44 M | 30.9 GiB | 30.9 GiB | - | - |

## Proving: tt-zkml against LuminAIR

| Network | tt-zkml f32 | LuminAIR at tt-zkml's parameters | LuminAIR / tt-zkml | LuminAIR as shipped | LuminAIR / tt-zkml |
|---|---|---|---|---|---|
| 32 x 32-32 | 32.7 ms | 147.7 ms | 4.5x | 78.5 ms | 2.4x |
| 32 x 64-64-32 | 87.8 ms | 624.7 ms | 7.1x | 364.3 ms | 4.1x |
| 32 x 64-128-64-32 | 163.0 ms | 2.37 s | 14.5x | 1.42 s | 8.7x |
| 32 x 64-64-64-64-64-64-64-64-64 | 298.8 ms | 4.60 s | 15.4x | 2.71 s | 9.1x |
| 32 x 128-128-128-128 | 352.8 ms | 4.79 s | 13.6x | 2.78 s | 7.9x |
| 32 x 256-256-256 | 831.4 ms | 19.43 s | 23.4x | 11.45 s | 13.8x |
| 32 x 256-256-256-256 | 1.25 s | 20.60 s | 16.5x | 12.22 s | 9.8x |
| 32 x 512-512-512 | 3.24 s | - | - | - | - |
| 64 x 512-512-512-512 | 7.83 s | - | - | - | - |
| 128 x 1024-1024-1024 | 43.85 s | - | - | - | - |
| 32 x 64-64-32, softmax | 92.1 ms | 712.2 ms | 7.7x | 418.1 ms | 4.5x |
| 32 x 64-128-64-32, softmax | 194.2 ms | 2.60 s | 13.4x | 1.49 s | 7.7x |
| 32 x 64-64-64-64-64-64-64-64-64, softmax | 315.3 ms | 5.17 s | 16.4x | 3.10 s | 9.8x |
| 32 x 128-128-128-128, softmax | 385.7 ms | 5.08 s | 13.2x | 2.99 s | 7.7x |
| 32 x 256-256-256, softmax | 880.1 ms | 20.64 s | 23.4x | 12.21 s | 13.9x |
| 32 x 256-256-256-256, softmax | 1.30 s | 20.72 s | 16.0x | 12.28 s | 9.5x |
| 32 x 512-512-512, softmax | 3.32 s | - | - | - | - |
| 64 x 512-512-512-512, softmax | 7.67 s | - | - | - | - |
| 128 x 1024-1024-1024, softmax | 46.94 s | - | - | - | - |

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

- LuminAIR default, 32 x 512-512-512: out of memory (killed, exit status 137)
- LuminAIR matched, 32 x 512-512-512: out of memory (killed, exit status 137)
- LuminAIR default, 64 x 512-512-512-512: out of memory (killed, exit status 137)
- LuminAIR matched, 64 x 512-512-512-512: out of memory (killed, exit status 137)
- LuminAIR default, 128 x 1024-1024-1024: out of memory (killed, exit status 134)
- LuminAIR matched, 128 x 1024-1024-1024: out of memory (killed, exit status 134)
- LuminAIR default, 32 x 512-512-512, softmax: out of memory (killed, exit status 137)
- LuminAIR matched, 32 x 512-512-512, softmax: out of memory (killed, exit status 137)
- LuminAIR default, 64 x 512-512-512-512, softmax: out of memory (killed, exit status 137)
- LuminAIR matched, 64 x 512-512-512-512, softmax: out of memory (killed, exit status 137)
- LuminAIR default, 128 x 1024-1024-1024, softmax: out of memory (killed, exit status 134)
- LuminAIR matched, 128 x 1024-1024-1024, softmax: out of memory (killed, exit status 134)
