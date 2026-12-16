# Trained MNIST networks: tt-zkml against LuminAIR

- AMD Ryzen 7 9700X 8-Core Processor, load 7.09 7.80 8.31, 2026-12-16T05:14Z, batch 32, 312 batches
- mlp_128_64: 800-128-64-32 (3 layers), 97.24 % in 32-bit floats
- mlp_256_128: 800-256-128-32 (3 layers), 97.95 % in 32-bit floats
- deep_8: 800, 7 x 64, 32 (8 layers), 97.56 % in 32-bit floats
- deep_32: 800, 31 x 64, 32 (32 layers), 97.75 % in 32-bit floats
- deep_128: 800, 127 x 64, 32 (128 layers), 97.19 % in 32-bit floats
- deep_512: 800, 511 x 64, 32 (512 layers), 96.71 % in 32-bit floats
- deep_1000: 800, 999 x 64, 32 (1000 layers), 96.00 % in 32-bit floats

## Accuracy on the test set

| Network | Layers | Float | tt-zkml f32 | tt-zkml bf16 | LuminAIR | Same class as float: tt-zkml f32 | tt-zkml bf16 | LuminAIR |
|---|---|---|---|---|---|---|---|---|
| mlp_128_64 | 3 | 97.24 % | 97.18 % | 97.20 % | 97.23 % | 99.71 % | 99.69 % | 99.99 % |
| mlp_256_128 | 3 | 97.95 % | 97.92 % | 97.95 % | 97.94 % | 99.85 % | 99.87 % | 99.99 % |
| deep_8 | 8 | 97.56 % | 97.51 % | 97.57 % | 97.56 % | 99.67 % | 99.69 % | 99.99 % |
| deep_32 | 32 | 97.75 % | 97.73 % | 97.70 % | 97.75 % | 99.51 % | 99.57 % | 100.00 % |
| deep_128 | 128 | 97.19 % | 96.79 % | 96.84 % | 97.19 % | 98.79 % | 98.96 % | 99.98 % |
| deep_512 | 512 | 96.71 % | 80.80 % | 80.38 % | - | 81.42 % | 81.01 % | - |
| deep_1000 | 1000 | 96.00 % | 65.50 % | 72.22 % | - | 65.91 % | 72.90 % | - |

## Error of the output probabilities against the float network (relative RMS; largest absolute)

| Network | tt-zkml f32 | tt-zkml bf16 | LuminAIR | tt-zkml f32: largest | LuminAIR: largest |
|---|---|---|---|---|---|
| mlp_128_64 | 1.60 % | 1.64 % | 0.035 % | 0.173 | 0.003 |
| mlp_256_128 | 1.23 % | 1.26 % | 0.033 % | 0.117 | 0.005 |
| deep_8 | 2.47 % | 2.60 % | 0.070 % | 0.366 | 0.009 |
| deep_32 | 4.10 % | 4.07 % | 0.165 % | 0.537 | 0.028 |
| deep_128 | 10.80 % | 11.19 % | 0.437 % | 0.990 | 0.117 |
| deep_512 | 43.70 % | 45.68 % | - | 0.992 | - |
| deep_1000 | 62.95 % | 60.38 % | - | 1.000 | - |

## One batch of 32: forward pass, proving, verification (LuminAIR at tt-zkml's parameters)

| Network | Multiply-adds | tt-zkml: forward | LuminAIR: forward | tt-zkml: prove | LuminAIR: prove | LuminAIR / tt-zkml | tt-zkml: verify | tt-zkml: proof | tt-zkml: memory | LuminAIR: memory |
|---|---|---|---|---|---|---|---|---|---|---|
| mlp_128_64 | 3.60 M | 0.15 ms | 333 ms | 796 ms | 7.47 s | 9.4x | 35 ms | 4.3 MiB | 1.2 GiB | 14.7 GiB |
| mlp_256_128 | 7.73 M | 0.21 ms | 732 ms | 1.55 s | 15.25 s | 9.8x | 48 ms | 4.9 MiB | 2.1 GiB | 29.4 GiB |
| deep_8 | 2.49 M | 0.20 ms | 226 ms | 621 ms | 7.59 s | 12.2x | 35 ms | 5.4 MiB | 0.8 GiB | 14.7 GiB |
| deep_32 | 5.64 M | 0.35 ms | 490 ms | 1.24 s | 15.40 s | 12.4x | 95 ms | 12.2 MiB | 1.5 GiB | 29.5 GiB |
| deep_128 | 18.22 M | 0.99 ms | 1.53 s | 3.77 s | 59.86 s | 15.9x | 218 ms | 39.3 MiB | 3.9 GiB | 116.0 GiB |
| deep_512 | 68.55 M | 3.91 ms | - | 13.59 s | - | - | 923 ms | 147.6 MiB | 14.0 GiB | - |
| deep_1000 | 132.51 M | 9.60 ms | - | 26.20 s | - | - | 1.89 s | 285.1 MiB | 26.8 GiB | - |
