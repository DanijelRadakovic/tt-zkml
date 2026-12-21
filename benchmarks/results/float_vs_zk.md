# Ordinary float execution with tt-metal against tt-zkml

- AMD EPYC 9124 16-Core Processor, 8 threads, load 7.56 7.72 5.77, 2026-12-21T03:25Z, POWER_SECS=6
- tt-metal: ttnn.linear in bfloat16 (ReLU, a softmax at the end where the network has one), run two ways. "Layer by layer": an
  operation per layer, each started from Python, so the host and the device talk for every layer. "One command": the same
  operations recorded once as a trace of tt-metal and replayed by one command, the device running the layers one after the
  other without the host, as tt-zkml runs its network as one program. The ratios are against the second (the fair one).
- tt-zkml: f32 input, 7-bit activations (10 where marked), the forward pass with its trace, then the proof on the CPU.
  Batch 32 unless the name says otherwise.
- Time: one forward pass from the floats on the host to the result on the host (the mean of a loop of some seconds), and for
  tt-zkml also that plus the proof (one run). Verification is the verifier's work and is not counted.
- Error: relative RMS error of the outputs against the network in 64-bit floats, on the batch.
- Power, in watts: what the chip and the CPU draw together while the work is done. The chip: read from the sensors of the cards
  (the mean of the sensors) during the loop of forward passes, and during the proof. The CPU: an ESTIMATE, its busy cores at
  12 W each, at most 100 W (CPU time over elapsed time; this machine exposes no energy counter). For tt-zkml: the mean over the forward
  pass and the proof. The energy of a batch is this power times the time.
- Ratios are tt-zkml over tt-metal; the error difference is in percentage points (negative: tt-zkml is closer).

## The sweep of run.sh (batch:widths)

| Model | Parameters | tt-metal, layer by layer: time | tt-metal, one command: time | error | power | tt-zkml: execute | execute + prove | error | power | Diff: execute | with proof | error | power |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32:32,32 | 1,024 | 144 us | 69 us | 0.51 % | 61 W | 115 us | 53 ms | 1.41 % | 79 W | 1.66x | 763x | +0.90 | 1.31x |
| 32:64,64,32 | 6,144 | 204 us | 67 us | 0.70 % | 62 W | 123 us | 89 ms | 1.89 % | 92 W | 1.83x | 1,329x | +1.18 | 1.49x |
| 32:64,128,64,32 | 18,432 | 259 us | 74 us | 0.97 % | 61 W | 130 us | 140 ms | 2.30 % | 96 W | 1.77x | 1,900x | +1.34 | 1.57x |
| 32:64,64,64,64,64,64,64,64,64 | 32,768 | 498 us | 100 us | 1.48 % | 62 W | 163 us | 194 ms | 3.58 % | 97 W | 1.64x | 1,951x | +2.09 | 1.56x |
| 32:128,128,128,128 | 49,152 | 262 us | 83 us | 1.11 % | 61 W | 172 us | 247 ms | 2.33 % | 99 W | 2.06x | 2,961x | +1.22 | 1.63x |
| 32:256,256,256 | 131,072 | 220 us | 90 us | 1.03 % | 59 W | 159 us | 518 ms | 1.91 % | 108 W | 1.76x | 5,732x | +0.89 | 1.84x |
| 32:256,256,256,256 | 196,608 | 270 us | 98 us | 1.26 % | 59 W | 164 us | 697 ms | 2.25 % | 106 W | 1.68x | 7,148x | +0.99 | 1.79x |
| 32:512,512,512 | 524,288 | 243 us | 123 us | 1.10 % | 56 W | 191 us | 1.77 s | 1.85 % | 115 W | 1.56x | 14,000x | +0.76 | 2.04x |
| 64:512,512,512,512 | 786,432 | 328 us | 189 us | 1.25 % | 55 W | 257 us | 2.35 s | 2.20 % | 120 W | 1.36x | 12,000x | +0.95 | 2.16x |
| 128:1024,1024,1024 | 2,097,152 | 544 us | 434 us | 1.23 % | 52 W | 507 us | 7.31 s | 1.95 % | 118 W | 1.17x | 17,000x | +0.72 | 2.28x |
| 32:64,64,32:softmax | 6,144 | 237 us | 71 us | 2.16 % | 62 W | 140 us | 107 ms | 5.49 % | 92 W | 1.97x | 1,515x | +3.33 | 1.47x |
| 32:64,128,64,32:softmax | 18,432 | 288 us | 77 us | 2.13 % | 62 W | 151 us | 165 ms | 5.67 % | 92 W | 1.95x | 2,134x | +3.54 | 1.48x |
| 32:64,64,64,64,64,64,64,64,64:softmax | 32,768 | 530 us | 103 us | 2.52 % | 62 W | 192 us | 209 ms | 11.30 % | 96 W | 1.87x | 2,040x | +8.79 | 1.54x |
| 32:128,128,128,128:softmax | 49,152 | 289 us | 86 us | 2.10 % | 61 W | 168 us | 290 ms | 23.74 % | 97 W | 1.95x | 3,375x | +21.64 | 1.59x |
| 32:256,256,256:softmax | 131,072 | 250 us | 97 us | 2.14 % | 59 W | 175 us | 561 ms | 42.25 % | 104 W | 1.81x | 5,803x | +40.12 | 1.77x |
| 32:256,256,256,256:softmax | 196,608 | 298 us | 102 us | 2.19 % | 60 W | 195 us | 732 ms | 42.39 % | 105 W | 1.91x | 7,181x | +40.19 | 1.76x |
| 32:512,512,512:softmax | 524,288 | 269 us | 134 us | 2.17 % | 57 W | 216 us | 1.91 s | 70.21 % | 112 W | 1.62x | 14,000x | +68.03 | 1.96x |
| 64:512,512,512,512:softmax | 786,432 | 360 us | 199 us | 2.28 % | 56 W | 302 us | 2.64 s | 68.47 % | 115 W | 1.52x | 13,000x | +66.19 | 2.05x |
| 128:1024,1024,1024:softmax | 2,097,152 | 573 us | 449 us | 2.33 % | 52 W | 604 us | 7.62 s | 86.62 % | 116 W | 1.35x | 17,000x | +84.29 | 2.23x |

## MNIST, trained (mnist/)

| Model | Parameters | tt-metal, layer by layer: time | tt-metal, one command: time | error | power | tt-zkml: execute | execute + prove | error | power | Diff: execute | with proof | error | power |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp_128_64 | 112,640 | 341 us | 141 us | 0.29 % | 56 W | 213 us | 733 ms | 0.81 % | 109 W | 1.51x | 5,196x | +0.52 | 1.95x |
| mlp_256_128 | 241,664 | 341 us | 145 us | 0.13 % | 55 W | 267 us | 1.43 s | 0.82 % | 108 W | 1.84x | 9,852x | +0.69 | 1.95x |
| deep_8 | 77,824 | 581 us | 159 us | 0.17 % | 56 W | 220 us | 533 ms | 0.88 % | 104 W | 1.38x | 3,347x | +0.72 | 1.86x |
| deep_32 | 176,128 | 1.77 ms | 266 us | 0.29 % | 61 W | 363 us | 980 ms | 0.79 % | 100 W | 1.37x | 3,687x | +0.50 | 1.65x |
| deep_128 | 569,344 | 6.30 ms | 704 us | 1.29 % | 66 W | 948 us | 2.29 s | 1.75 % | 106 W | 1.35x | 3,259x | +0.45 | 1.61x |
| deep_512 | 2,142,208 | 24 ms | 2.51 ms | 17.88 % | 67 W | 3.93 ms | 8.18 s | 37.30 % | 106 W | 1.57x | 3,262x | +19.42 | 1.58x |
| deep_1000 | 4,141,056 | 47 ms | 4.72 ms | 73.48 % | 68 W | 7.75 ms | 15.8 s | 69.66 % | 106 W | 1.64x | 3,339x | -3.82 | 1.57x |

## MNIST of ZKML-Benchmark, with bias

| Model | Parameters | tt-metal, layer by layer: time | tt-metal, one command: time | error | power | tt-zkml: execute | execute + prove | error | power | Diff: execute | with proof | error | power |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 196_25_10 | 8,256 | 226 us | 79 us | 0.75 % | 60 W | 126 us | 118 ms | 2.45 % | 91 W | 1.59x | 1,483x | +1.70 | 1.51x |
| 784_56_10 | 53,344 | 261 us | 135 us | 0.71 % | 56 W | 164 us | 395 ms | 1.83 % | 109 W | 1.22x | 2,932x | +1.12 | 1.97x |
| 196_24_14_10 | 9,312 | 274 us | 85 us | 0.89 % | 60 W | 134 us | 117 ms | 3.90 % | 96 W | 1.57x | 1,370x | +3.01 | 1.60x |

## Modulus, parameter count suite

| Model | Parameters | tt-metal, layer by layer: time | tt-metal, one command: time | error | power | tt-zkml: execute | execute + prove | error | power | Diff: execute | with proof | error | power |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FC_48564_params | 49,473 | 1.26 ms | 163 us | 2.79 % | 65 W | 316 us | 480 ms | 7.30 % | 100 W | 1.94x | 2,943x | +4.51 | 1.55x |
| FC_87771_params | 88,988 | 1.26 ms | 167 us | 2.88 % | 65 W | 359 us | 566 ms | 5.41 % | 106 W | 2.14x | 3,384x | +2.53 | 1.63x |
| FC_177522_params | 179,249 | 1.26 ms | 180 us | 3.27 % | 65 W | 448 us | 1.08 s | 6.29 % | 111 W | 2.49x | 5,990x | +3.01 | 1.71x |
| FC_517529_params | 520,892 | 1.88 ms | 299 us | 3.45 % | 61 W | 760 us | 2.92 s | 9.14 % | 114 W | 2.54x | 9,784x | +5.69 | 1.86x |
| FC_676836_params | 680,646 | 1.92 ms | 312 us | 4.29 % | 61 W | 715 us | 4.38 s | 10.20 % | 115 W | 2.29x | 14,000x | +5.91 | 1.87x |
| FC_1195804_params | 1,200,801 | 1.87 ms | 338 us | 4.05 % | 62 W | 753 us | 6.75 s | 8.52 % | 120 W | 2.22x | 20,000x | +4.48 | 1.93x |
| FC_2236477_params | 2,243,260 | 1.92 ms | 379 us | 3.70 % | 62 W | 928 us | 11.8 s | 8.48 % | 120 W | 2.45x | 31,000x | +4.78 | 1.94x |
| FC_4107399_params | 4,116,558 | 1.90 ms | 441 us | 4.70 % | 62 W | 1.14 ms | 20.5 s | 9.78 % | 123 W | 2.58x | 47,000x | +5.08 | 1.98x |
| FC_7770136_params (10 bits) | 7,782,715 | 1.91 ms | 489 us | 4.25 % | 63 W | 2.09 ms | 37.0 s | 3.45 % | 120 W | 4.28x | 76,000x | -0.80 | 1.91x |
| FC_11216646_params (10 bits) | 11,231,754 | 1.90 ms | 583 us | 4.08 % | 64 W | 1.76 ms | 69.5 s | 3.46 % | 123 W | 3.03x | 119,000x | -0.62 | 1.93x |
| FC_14773663_params | 14,790,999 | 1.92 ms | 579 us | 4.21 % | 63 W | does not run | does not run | does not run | does not run | - | - | - | - |
| FC_18252933_params | 18,272,201 | 1.94 ms | 637 us | 3.50 % | 63 W | does not run | does not run | does not run | does not run | - | - | - | - |

## Modulus, depth suite

| Model | Parameters | tt-metal, layer by layer: time | tt-metal, one command: time | error | power | tt-zkml: execute | execute + prove | error | power | Diff: execute | with proof | error | power |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FC_3_layers | 43,600 | 282 us | 83 us | 1.01 % | 61 W | 186 us | 348 ms | 2.33 % | 101 W | 2.23x | 4,168x | +1.32 | 1.65x |
| FC_5_layers | 83,900 | 399 us | 99 us | 1.33 % | 62 W | 299 us | 503 ms | 2.93 % | 104 W | 3.03x | 5,103x | +1.60 | 1.69x |
| FC_10_layers | 174,600 | 683 us | 133 us | 1.95 % | 64 W | 386 us | 829 ms | 4.33 % | 112 W | 2.90x | 6,216x | +2.38 | 1.75x |
| FC_15_layers | 285,400 | 971 us | 170 us | 2.87 % | 65 W | 542 us | 1.24 s | 6.48 % | 113 W | 3.19x | 7,263x | +3.60 | 1.76x |
| FC_20_layers | 376,100 | 1.24 ms | 202 us | 3.79 % | 65 W | 867 us | 1.59 s | 8.15 % | 114 W | 4.29x | 7,893x | +4.37 | 1.74x |
| FC_30_layers | 577,600 | 1.83 ms | 275 us | 4.42 % | 66 W | 966 us | 2.36 s | 7.67 % | 115 W | 3.51x | 8,568x | +3.26 | 1.74x |
| FC_40_layers | 779,100 | 2.41 ms | 344 us | 4.92 % | 66 W | 1.27 ms | 3.07 s | 7.71 % | 116 W | 3.68x | 8,905x | +2.80 | 1.76x |
| FC_50_layers | 1,146,700 | 3.02 ms | 507 us | 4.93 % | 63 W | 1.94 ms | 4.60 s | 7.27 % | 117 W | 3.82x | 9,086x | +2.35 | 1.86x |
| FC_75_layers | 1,750,500 | 4.46 ms | 680 us | 8.48 % | 65 W | 1.30 ms | 7.22 s | 12.25 % | 116 W | 1.91x | 11,000x | +3.77 | 1.80x |
| FC_100_layers | 2,154,200 | 5.91 ms | 858 us | 6.59 % | 65 W | 3.32 ms | 8.38 s | 7.92 % | 118 W | 3.87x | 9,766x | +1.33 | 1.81x |
| FC_150_layers | 3,161,700 | 8.69 ms | 1.21 ms | 3.94 % | 66 W | 5.03 ms | 12.2 s | 4.93 % | 119 W | 4.15x | 10,000x | +0.98 | 1.80x |
| FC_200_layers | 4,169,200 | 12 ms | 1.58 ms | 5.12 % | 66 W | 6.95 ms | 15.9 s | 8.40 % | 119 W | 4.39x | 10,000x | +3.28 | 1.80x |
| FC_350_layers | 7,191,700 | 20 ms | 2.70 ms | 14.59 % | 66 W | 14 ms | 27.8 s | 11.36 % | 119 W | 5.04x | 10,000x | -3.24 | 1.79x |
| FC_500_layers | 10,214,200 | 28 ms | 3.72 ms | 8.28 % | 67 W | 22 ms | 38.6 s | 10.38 % | 119 W | 5.93x | 10,000x | +2.10 | 1.78x |

- tt-zkml over tt-metal (one command), execution alone: 1.17x to 5.93x, median 1.94x (53 networks)
- tt-zkml over tt-metal (one command), execution and proof: 763x to 119,000x, median 7,148x (53 networks)
- tt-zkml over tt-metal (one command), power: 1.31x to 2.28x, median 1.77x (53 networks)
- tt-metal layer by layer over tt-metal as one command: 1.25x to 9.98x, median 3.91x (55 networks); 9.98x for the deepest (deep_1000, 1000 layers)
- The power of a chip (the mean of the sensors of the cards): 34.3 to 34.8 W at rest with the device open, 34.3 to 35.5 W while a network runs.

## What did not run

- FC_14773663_params, tt-zkml: The circular buffers need 17014784 B of L1
- FC_18252933_params, tt-zkml: The circular buffers need 22257664 B of L1
