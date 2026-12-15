# The MLP suites of Modulus Labs' "The Cost of Intelligence": tt-zkml and LuminAIR

- AMD Ryzen 7 7700X 8-Core Processor, 8 threads, memory limit 31 GiB, load 1.94 3.16 3.56, 2026-12-15T13:47Z, 3 repetitions, tt-zkml lines of this run (after a reset of the card, see README.md); LuminAIR lines of the run of 12:44Z the same day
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
| FC_48564_params | 49,473 | 20 | 32 / 32 | 2.6 M | 0.29 ms | 740 ms | 23 ms | 764 ms | 762 MiB | 5.06 s | 306 ms | 264 MiB |
| FC_87771_params | 88,988 | 20 | 32 / 32 | 4.1 M | 0.34 ms | 1.03 s | 32 ms | 1.05 s | 1.0 GiB | 10.32 s | 369 ms | 511 MiB |
| FC_177522_params | 179,249 | 20 | 32 / 32 | 7.8 M | 0.43 ms | 2.07 s | 65 ms | 2.12 s | 2.1 GiB | 20.48 s | 694 ms | 1008 MiB |
| FC_517529_params | 520,892 | 30 | 64 / 64 | 24.5 M | 0.66 ms | 5.43 s | 170 ms | 5.54 s | 5.3 GiB | not tried | 2.43 s | 3.6 GiB |
| FC_676836_params | 680,646 | 30 | 64 / 64 | 30.4 M | 0.73 ms | 7.39 s | 231 ms | 7.45 s | 7.3 GiB | not tried | 2.64 s | 3.9 GiB |
| FC_1195804_params | 1,200,801 | 30 | 128 / 128 | 66.1 M | 0.75 ms | 14.05 s | 439 ms | 14.17 s | 13.9 GiB | not tried | 5.36 s | 7.7 GiB |
| FC_2236477_params | 2,243,260 | 30 | 128 / 128 | 100.1 M | 0.95 ms | 22.92 s | 716 ms | 22.97 s | 22.5 GiB | not tried | 11.05 s | 15.3 GiB |
| FC_4107399_params | 4,116,558 | 30 | 256 / 256 | 224.4 M | 1.17 ms | out of memory | - | out of memory | - | not tried | 11.15 s | 15.6 GiB |
| FC_7770136_params | 7,782,715 | 30 | - / 256 | 352.3 M | 1.51 ms | does not run | - | out of memory | - | not tried | 24.47 s | 30.9 GiB |
| FC_11216646_params | 11,231,754 | 30 | - / 512 | 704.6 M | 1.71 ms | does not run | - | out of memory | - | not tried | not tried | not tried |
| FC_14773663_params | 14,790,999 | 30 | - / - | - | - | does not run | - | does not run | - | not tried | not tried | not tried |
| FC_18252933_params | 18,272,201 | 30 | - / - | - | - | does not run | - | does not run | - | not tried | not tried | not tried |

## Parameter count suite: verification, proof size, and the error of the outputs against the float network (relative RMS)

| Network | tt-zkml: verify | tt-zkml: proof | LuminAIR (1): verify | LuminAIR (1): proof | Error: tt-zkml 7 bits | 10 bits | LuminAIR | Same largest output: 7 bits | 10 bits |
|---|---|---|---|---|---|---|---|---|---|
| FC_48564_params | 39 ms | 6.5 MiB | 3.74 ms | 463 KiB | 7.30 % | 3.16 % | 0.30 % | 84 % | 97 % |
| FC_87771_params | 44 ms | 7.4 MiB | 4.07 ms | 515 KiB | 5.41 % | 1.96 % | 0.29 % | 100 % | 100 % |
| FC_177522_params | 63 ms | 9.1 MiB | 4.31 ms | 558 KiB | 6.29 % | 2.44 % | 0.31 % | 94 % | 97 % |
| FC_517529_params | 144 ms | 17.1 MiB | 5.30 ms | 706 KiB | 9.14 % | 3.38 % | 0.40 % | 81 % | 91 % |
| FC_676836_params | 182 ms | 18.3 MiB | 5.12 ms | 697 KiB | 10.2 % | 3.85 % | 1.07 % | 81 % | 100 % |
| FC_1195804_params | 266 ms | 25.1 MiB | 5.42 ms | 759 KiB | 8.52 % | 2.88 % | 0.77 % | 69 % | 84 % |
| FC_2236477_params | 372 ms | 29.6 MiB | 5.94 ms | 838 KiB | 8.48 % | 3.04 % | 1.11 % | 100 % | 100 % |
| FC_4107399_params | out of memory | out of memory | 5.97 ms | 842 KiB | 9.78 % | 3.66 % | 1.21 % | 97 % | 100 % |
| FC_7770136_params | does not run | does not run | 8.07 ms | 925 KiB | does not run | 3.45 % | 0.88 % | does not run | 100 % |
| FC_11216646_params | does not run | does not run | not tried | not tried | does not run | 3.46 % | not tried | does not run | 94 % |
| FC_14773663_params | does not run | does not run | not tried | not tried | does not run | does not run | not tried | does not run | does not run |
| FC_18252933_params | does not run | does not run | not tried | not tried | does not run | does not run | not tried | does not run | does not run |

## Depth suite: proving

| Network | Parameters | Layers | Padding (7 / 10 bits) | tt-zkml: multiply-adds | tt-zkml: forward (32) | tt-zkml: prove (32) | per input | 10 bits: prove (32) | tt-zkml: memory | LuminAIR: prove (32) | LuminAIR: prove (1) | LuminAIR: memory (1) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FC_3_layers | 43,600 | 3 | 32 / 32 | 2.0 M | 0.16 ms | 466 ms | 15 ms | 475 ms | 555 MiB | 5.12 s | 295 ms | 255 MiB |
| FC_5_layers | 83,900 | 5 | 32 / 32 | 3.8 M | 0.22 ms | 878 ms | 27 ms | 865 ms | 926 MiB | 10.34 s | 360 ms | 504 MiB |
| FC_10_layers | 174,600 | 10 | 32 / 32 | 8.0 M | 0.36 ms | 1.74 s | 54 ms | 1.77 s | 1.7 GiB | 20.68 s | 686 ms | 1001 MiB |
| FC_15_layers | 285,400 | 15 | 32 / 32 | 13.0 M | 0.54 ms | 2.76 s | 86 ms | 2.81 s | 2.7 GiB | not tried | 1.35 s | 1.9 GiB |
| FC_20_layers | 376,100 | 20 | 32 / 32 | 17.2 M | 0.67 ms | 3.63 s | 113 ms | 3.67 s | 3.6 GiB | not tried | 1.36 s | 2.0 GiB |
| FC_30_layers | 577,600 | 30 | 32 / 32 | 26.3 M | 0.97 ms | 5.54 s | 173 ms | 5.43 s | 5.4 GiB | not tried | 2.70 s | 3.9 GiB |
| FC_40_layers | 779,100 | 40 | 32 / 32 | 35.5 M | 1.28 ms | 7.40 s | 231 ms | 7.51 s | 7.3 GiB | not tried | 2.71 s | 3.9 GiB |
| FC_50_layers | 1,146,700 | 50 | 32 / 32 | 51.5 M | 1.79 ms | 10.61 s | 332 ms | 10.58 s | 10.5 GiB | not tried | 5.52 s | 7.7 GiB |
| FC_75_layers | 1,750,500 | 75 | 64 / 64 | 88.3 M | 1.28 ms | 16.65 s | 520 ms | 16.77 s | 16.5 GiB | not tried | 5.49 s | 7.8 GiB |
| FC_100_layers | 2,154,200 | 100 | 32 / 32 | 97.4 M | 3.38 ms | 19.98 s | 624 ms | 19.90 s | 19.7 GiB | not tried | 11.23 s | 15.4 GiB |
| FC_150_layers | 3,161,700 | 150 | 32 / 32 | 143.3 M | 4.89 ms | 28.99 s | 906 ms | 29.48 s | 28.9 GiB | not tried | 11.25 s | 15.6 GiB |
| FC_200_layers | 4,169,200 | 200 | 32 / 32 | 189.1 M | 7.02 ms | out of memory | - | out of memory | - | not tried | 20.48 s | 28.4 GiB |
| FC_350_layers | 7,191,700 | 350 | 32 / 32 | 326.8 M | 13 ms | out of memory | - | out of memory | - | not tried | 24.36 s | 30.9 GiB |
| FC_500_layers | 10,214,200 | 500 | 32 / 32 | 464.4 M | 18 ms | out of memory | - | out of memory | - | not tried | not tried | not tried |

## Depth suite: verification, proof size, and the error of the outputs against the float network (relative RMS)

| Network | tt-zkml: verify | tt-zkml: proof | LuminAIR (1): verify | LuminAIR (1): proof | Error: tt-zkml 7 bits | 10 bits | LuminAIR | Same largest output: 7 bits | 10 bits |
|---|---|---|---|---|---|---|---|---|---|
| FC_3_layers | 17 ms | 1.9 MiB | 3.70 ms | 455 KiB | 2.33 % | 0.91 % | 0.15 % | 94 % | 100 % |
| FC_5_layers | 25 ms | 3.3 MiB | 4.09 ms | 515 KiB | 2.93 % | 1.15 % | 0.21 % | 97 % | 100 % |
| FC_10_layers | 46 ms | 6.4 MiB | 4.40 ms | 571 KiB | 4.33 % | 1.54 % | 0.28 % | 94 % | 97 % |
| FC_15_layers | 67 ms | 9.8 MiB | 4.78 ms | 633 KiB | 6.48 % | 2.55 % | 0.41 % | 75 % | 94 % |
| FC_20_layers | 88 ms | 13.0 MiB | 4.80 ms | 628 KiB | 8.15 % | 3.05 % | 0.49 % | 78 % | 88 % |
| FC_30_layers | 133 ms | 19.5 MiB | 5.21 ms | 704 KiB | 7.67 % | 2.74 % | 0.47 % | 94 % | 100 % |
| FC_40_layers | 176 ms | 26.1 MiB | 5.18 ms | 700 KiB | 7.71 % | 2.75 % | 0.58 % | 100 % | 100 % |
| FC_50_layers | 258 ms | 35.1 MiB | 5.59 ms | 771 KiB | 7.27 % | 2.48 % | 0.63 % | 97 % | 97 % |
| FC_75_layers | 416 ms | 55.2 MiB | 5.65 ms | 775 KiB | 12.3 % | 4.89 % | 1.44 % | 81 % | 97 % |
| FC_100_layers | 509 ms | 67.9 MiB | 5.97 ms | 842 KiB | 7.92 % | 3.60 % | 1.04 % | 100 % | 100 % |
| FC_150_layers | 777 ms | 100.7 MiB | 6.00 ms | 845 KiB | 4.93 % | 2.14 % | 0.57 % | 41 % | 94 % |
| FC_200_layers | out of memory | out of memory | 6.52 ms | 927 KiB | 8.40 % | 3.70 % | 0.95 % | 62 % | 62 % |
| FC_350_layers | out of memory | out of memory | 7.46 ms | 922 KiB | 11.4 % | 2.80 % | 0.82 % | 84 % | 100 % |
| FC_500_layers | out of memory | out of memory | not tried | not tried | 10.4 % | 4.85 % | not tried | 100 % | 100 % |

## What did not run

- tt-zkml, 7 bits: FC_4107399_params, FC_200_layers, FC_350_layers, FC_500_layers: prover: out of memory
- tt-zkml, 10 bits: FC_4107399_params, FC_7770136_params, FC_11216646_params, FC_200_layers, FC_350_layers, FC_500_layers: prover: out of memory
- tt-zkml, 7 bits: FC_7770136_params: device: The circular buffers need 8765440 B of L1 (with every padding up to 512)
- tt-zkml, 7 bits: FC_11216646_params: device: The circular buffers need 12697600 B of L1 (with every padding up to 512)
- tt-zkml, 7 bits: FC_14773663_params: device: The circular buffers need 16875520 B of L1 (with every padding up to 512)
- tt-zkml, 10 bits: FC_14773663_params: device: The circular buffers need 17014784 B of L1 (with every padding up to 512)
- tt-zkml, 7 bits: FC_18252933_params: device: The circular buffers need 22118400 B of L1 (with every padding up to 512)
- tt-zkml, 10 bits: FC_18252933_params: device: The circular buffers need 22257664 B of L1 (with every padding up to 512)
