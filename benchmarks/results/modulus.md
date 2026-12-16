# The MLP suites of Modulus Labs' "The Cost of Intelligence": tt-zkml and LuminAIR

- AMD Ryzen 7 9700X 8-Core Processor, 16 threads, memory limit 249 GiB, load 2.49 2.10 2.44, 2026-12-16T05:49Z, 3 repetitions, systems: tt luminair
- The architectures are the paper's (modulus/architectures.txt); the weights are generated here (the paper's are not published).
- tt-zkml proves a batch of 32 inputs, the widths padded with zeros to multiples of "Padding": 32 on one core; a layer whose
  weights do not fit one core needs a grid of cores, whose columns every width has to divide over, hence 64 to 512 (the smallest
  with which the network runs). LuminAIR runs the widths as they are, at tt-zkml's proof parameters.
- "per input" is the time of the batch divided by 32. Multiply-adds are those of what is run: padded and times 32 for tt-zkml.
- "out of memory": the prover was killed at the memory limit above. "does not run": the device refuses the network (reasons at
  the end). "not tried": more multiply-adds than LuminAIR fits here.

## Parameter count suite: proving

| Network | Parameters | Layers | Padding (7 / 10 bits) | tt-zkml: multiply-adds | tt-zkml: forward (32) | tt-zkml: prove (32) | per input | 10 bits: prove (32) | tt-zkml: memory | LuminAIR: prove (32) | LuminAIR: prove (1) | LuminAIR: memory (1) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FC_48564_params | 49,473 | 20 | 32 / 32 | 2.6 M | 0.29 ms | 642 ms | 20 ms | 665 ms | 771 MiB | 3.72 s | 266 ms | 264 MiB |
| FC_87771_params | 88,988 | 20 | 32 / 32 | 4.1 M | 0.33 ms | 874 ms | 27 ms | 879 ms | 1.0 GiB | 7.49 s | 304 ms | 513 MiB |
| FC_177522_params | 179,249 | 20 | 32 / 32 | 7.8 M | 0.44 ms | 1.72 s | 54 ms | 1.76 s | 2.1 GiB | 14.93 s | 550 ms | 1008 MiB |
| FC_517529_params | 520,892 | 30 | 64 / 64 | 24.5 M | 0.69 ms | 4.49 s | 140 ms | 4.59 s | 5.4 GiB | 56.45 s | 1.79 s | 3.6 GiB |
| FC_676836_params | 680,646 | 30 | 64 / 64 | 30.4 M | 0.74 ms | 6.03 s | 188 ms | 6.08 s | 7.3 GiB | 60.18 s | 1.99 s | 3.9 GiB |
| FC_1195804_params | 1,200,801 | 30 | 128 / 128 | 66.1 M | 0.79 ms | 11.51 s | 360 ms | 11.67 s | 14.0 GiB | out of memory | 3.96 s | 7.7 GiB |
| FC_2236477_params | 2,243,260 | 30 | 128 / 128 | 100.1 M | 0.99 ms | 18.80 s | 587 ms | 18.99 s | 22.6 GiB | not tried | 8.20 s | 15.3 GiB |
| FC_4107399_params | 4,116,558 | 30 | 256 / 256 | 224.4 M | 1.21 ms | 39.32 s | 1.23 s | 40.78 s | 46.3 GiB | not tried | 8.43 s | 15.6 GiB |
| FC_7770136_params | 7,782,715 | 30 | - / 256 | 352.3 M | 1.64 ms | does not run | - | 68.85 s | 76.9 GiB | not tried | 17.09 s | 31.1 GiB |
| FC_11216646_params | 11,231,754 | 30 | - / 512 | 704.6 M | 1.96 ms | does not run | - | 138.28 s | 148.8 GiB | not tried | 34.88 s | 61.5 GiB |
| FC_14773663_params | 14,790,999 | 30 | - / - | - | - | does not run | - | does not run | - | not tried | 33.90 s | 62.1 GiB |
| FC_18252933_params | 18,272,201 | 30 | - / - | - | - | does not run | - | does not run | - | not tried | 66.61 s | 122.4 GiB |

## Parameter count suite: verification, proof size, and the error of the outputs against the float network (relative RMS)

| Network | tt-zkml: verify | tt-zkml: proof | LuminAIR (1): verify | LuminAIR (1): proof | Error: tt-zkml 7 bits | 10 bits | LuminAIR | Same largest output: 7 bits | 10 bits |
|---|---|---|---|---|---|---|---|---|---|
| FC_48564_params | 35 ms | 6.6 MiB | 3.26 ms | 463 KiB | 7.30 % | 3.16 % | 0.30 % | 84 % | 97 % |
| FC_87771_params | 40 ms | 7.5 MiB | 3.52 ms | 515 KiB | 5.41 % | 1.96 % | 0.29 % | 100 % | 100 % |
| FC_177522_params | 57 ms | 9.2 MiB | 3.79 ms | 558 KiB | 6.29 % | 2.44 % | 0.31 % | 94 % | 97 % |
| FC_517529_params | 128 ms | 17.3 MiB | 7.90 ms | 706 KiB | 9.14 % | 3.38 % | 0.71 % | 81 % | 91 % |
| FC_676836_params | 158 ms | 18.4 MiB | 4.40 ms | 697 KiB | 10.2 % | 3.85 % | 1.14 % | 81 % | 100 % |
| FC_1195804_params | 223 ms | 25.3 MiB | 4.64 ms | 759 KiB | 8.52 % | 2.88 % | 0.77 % | 69 % | 84 % |
| FC_2236477_params | 317 ms | 29.8 MiB | 5.06 ms | 838 KiB | 8.48 % | 3.04 % | 1.11 % | 100 % | 100 % |
| FC_4107399_params | 524 ms | 43.1 MiB | 5.12 ms | 842 KiB | 9.78 % | 3.66 % | 1.21 % | 97 % | 100 % |
| FC_7770136_params | does not run | does not run | 5.56 ms | 925 KiB | does not run | 3.45 % | 0.88 % | does not run | 100 % |
| FC_11216646_params | does not run | does not run | 5.70 ms | 984 KiB | does not run | 3.46 % | 1.12 % | does not run | 94 % |
| FC_14773663_params | does not run | does not run | 5.73 ms | 987 KiB | does not run | does not run | 1.76 % | does not run | does not run |
| FC_18252933_params | does not run | does not run | 6.30 ms | 1.1 MiB | does not run | does not run | 0.92 % | does not run | does not run |

## Depth suite: proving

| Network | Parameters | Layers | Padding (7 / 10 bits) | tt-zkml: multiply-adds | tt-zkml: forward (32) | tt-zkml: prove (32) | per input | 10 bits: prove (32) | tt-zkml: memory | LuminAIR: prove (32) | LuminAIR: prove (1) | LuminAIR: memory (1) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FC_3_layers | 43,600 | 3 | 32 / 32 | 2.0 M | 0.14 ms | 397 ms | 12 ms | 400 ms | 569 MiB | 3.70 s | 259 ms | 255 MiB |
| FC_5_layers | 83,900 | 5 | 32 / 32 | 3.8 M | 0.21 ms | 734 ms | 23 ms | 773 ms | 940 MiB | 7.51 s | 288 ms | 504 MiB |
| FC_10_layers | 174,600 | 10 | 32 / 32 | 8.0 M | 0.35 ms | 1.44 s | 45 ms | 1.45 s | 1.8 GiB | 15.02 s | 543 ms | 1003 MiB |
| FC_15_layers | 285,400 | 15 | 32 / 32 | 13.0 M | 0.53 ms | 2.28 s | 71 ms | 2.30 s | 2.8 GiB | 30.15 s | 1.02 s | 1.9 GiB |
| FC_20_layers | 376,100 | 20 | 32 / 32 | 17.2 M | 0.68 ms | 2.98 s | 93 ms | 3.03 s | 3.6 GiB | 30.07 s | 1.03 s | 2.0 GiB |
| FC_30_layers | 577,600 | 30 | 32 / 32 | 26.3 M | 1.00 ms | 4.57 s | 143 ms | 4.60 s | 5.4 GiB | 60.31 s | 2.00 s | 3.9 GiB |
| FC_40_layers | 779,100 | 40 | 32 / 32 | 35.5 M | 1.32 ms | 6.12 s | 191 ms | 6.12 s | 7.3 GiB | 60.31 s | 2.05 s | 3.9 GiB |
| FC_50_layers | 1,146,700 | 50 | 32 / 32 | 51.5 M | 1.87 ms | 8.72 s | 272 ms | 8.76 s | 10.6 GiB | out of memory | 4.05 s | 7.7 GiB |
| FC_75_layers | 1,750,500 | 75 | 64 / 64 | 88.3 M | 1.44 ms | 13.82 s | 432 ms | 14.01 s | 16.5 GiB | out of memory | 4.07 s | 7.8 GiB |
| FC_100_layers | 2,154,200 | 100 | 32 / 32 | 97.4 M | 3.47 ms | 16.47 s | 515 ms | 16.66 s | 19.8 GiB | not tried | 8.26 s | 15.4 GiB |
| FC_150_layers | 3,161,700 | 150 | 32 / 32 | 143.3 M | 5.22 ms | 24.41 s | 763 ms | 25.08 s | 29.0 GiB | not tried | 8.38 s | 15.6 GiB |
| FC_200_layers | 4,169,200 | 200 | 32 / 32 | 189.1 M | 7.40 ms | 32.98 s | 1.03 s | 33.79 s | 38.2 GiB | not tried | 15.35 s | 28.4 GiB |
| FC_350_layers | 7,191,700 | 350 | 32 / 32 | 326.8 M | 13 ms | 58.78 s | 1.84 s | 60.55 s | 66.0 GiB | not tried | 17.57 s | 31.3 GiB |
| FC_500_layers | 10,214,200 | 500 | 32 / 32 | 464.4 M | 19 ms | 85.77 s | 2.68 s | 88.30 s | 93.7 GiB | not tried | 35.07 s | 61.8 GiB |

## Depth suite: verification, proof size, and the error of the outputs against the float network (relative RMS)

| Network | tt-zkml: verify | tt-zkml: proof | LuminAIR (1): verify | LuminAIR (1): proof | Error: tt-zkml 7 bits | 10 bits | LuminAIR | Same largest output: 7 bits | 10 bits |
|---|---|---|---|---|---|---|---|---|---|
| FC_3_layers | 15 ms | 2.0 MiB | 3.26 ms | 455 KiB | 2.33 % | 0.91 % | 0.15 % | 94 % | 100 % |
| FC_5_layers | 22 ms | 3.3 MiB | 3.58 ms | 515 KiB | 2.93 % | 1.15 % | 0.21 % | 97 % | 100 % |
| FC_10_layers | 40 ms | 6.5 MiB | 3.86 ms | 571 KiB | 4.33 % | 1.54 % | 0.28 % | 94 % | 97 % |
| FC_15_layers | 62 ms | 9.9 MiB | 4.17 ms | 633 KiB | 6.48 % | 2.55 % | 0.45 % | 75 % | 94 % |
| FC_20_layers | 79 ms | 13.1 MiB | 4.11 ms | 628 KiB | 8.15 % | 3.05 % | 0.60 % | 78 % | 88 % |
| FC_30_layers | 119 ms | 19.7 MiB | 4.40 ms | 704 KiB | 7.67 % | 2.74 % | 0.62 % | 94 % | 100 % |
| FC_40_layers | 157 ms | 26.3 MiB | 4.40 ms | 700 KiB | 7.71 % | 2.75 % | 0.62 % | 100 % | 100 % |
| FC_50_layers | 227 ms | 35.4 MiB | 4.73 ms | 771 KiB | 7.27 % | 2.48 % | 0.63 % | 97 % | 97 % |
| FC_75_layers | 368 ms | 55.6 MiB | 4.78 ms | 775 KiB | 12.3 % | 4.89 % | 1.44 % | 81 % | 97 % |
| FC_100_layers | 457 ms | 68.4 MiB | 5.14 ms | 842 KiB | 7.92 % | 3.60 % | 1.04 % | 100 % | 100 % |
| FC_150_layers | 702 ms | 101.5 MiB | 5.23 ms | 845 KiB | 4.93 % | 2.14 % | 0.57 % | 41 % | 94 % |
| FC_200_layers | 958 ms | 134.6 MiB | 5.66 ms | 927 KiB | 8.40 % | 3.70 % | 0.95 % | 62 % | 62 % |
| FC_350_layers | 1.74 s | 233.9 MiB | 5.49 ms | 922 KiB | 11.4 % | 2.80 % | 0.82 % | 84 % | 100 % |
| FC_500_layers | 2.58 s | 333.1 MiB | 5.91 ms | 1017 KiB | 10.4 % | 4.85 % | 2.89 % | 100 % | 100 % |

## What did not run

- LuminAIR: FC_1195804_params, FC_50_layers, FC_75_layers: prover: out of memory
- tt-zkml, 7 bits: FC_7770136_params: device: The circular buffers need 8765440 B of L1 (with every padding up to 512)
- tt-zkml, 7 bits: FC_11216646_params: device: The circular buffers need 12697600 B of L1 (with every padding up to 512)
- tt-zkml, 7 bits: FC_14773663_params: device: The circular buffers need 16875520 B of L1 (with every padding up to 512)
- tt-zkml, 10 bits: FC_14773663_params: device: The circular buffers need 17014784 B of L1 (with every padding up to 512)
- tt-zkml, 7 bits: FC_18252933_params: device: The circular buffers need 22118400 B of L1 (with every padding up to 512)
- tt-zkml, 10 bits: FC_18252933_params: device: The circular buffers need 22257664 B of L1 (with every padding up to 512)
