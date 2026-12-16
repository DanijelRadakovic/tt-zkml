# Ordinary float execution with tt-metal against tt-zkml

- AMD Ryzen 7 9700X 8-Core Processor, 16 threads, load 2.91 4.57 4.09, 2026-12-16T14:43Z, POWER_SECS=6
- tt-metal: ttnn.linear in bfloat16 (ReLU, a softmax at the end where the network has one). tt-zkml: f32 input, 7-bit activations
  (10 where marked), the forward pass with its trace, then the proof on the CPU. Batch 32 unless the name says otherwise.
- Time: one forward pass from the floats on the host to the result on the host (the mean of a loop of some seconds), and for
  tt-zkml also that plus the proof (one run). Verification is the verifier's work and is not counted.
- Error: relative RMS error of the outputs against the network in 64-bit floats, on the batch.
- Power, in watts: what the chip and the CPU draw together while the work is done. The chip: read from the sensors of the cards
  (the mean of the sensors) during the loop of forward passes, and during the proof. The CPU: an ESTIMATE, its busy cores at
  11 W each, at most 88 W (CPU time over elapsed time; this machine exposes no energy counter). For tt-zkml: the mean over the forward
  pass and the proof. The energy of a batch is this power times the time.
- Ratios are tt-zkml over tt-metal; the error difference is in percentage points (negative: tt-zkml is closer).

## The sweep of run.sh (batch:widths)

| Model | Parameters | tt-metal: time | error | power | tt-zkml: execute | execute + prove | error | power | Diff: execute | with proof | error | power |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32:32,32 | 1,024 | 49 us | 0.51 % | 96 W | 57 us | 38 ms | 1.41 % | 146 W | 1.17x | 787x | +0.90 | 1.53x |
| 32:64,64,32 | 6,144 | 78 us | 0.70 % | 96 W | 66 us | 95 ms | 1.89 % | 143 W | 0.85x | 1,230x | +1.18 | 1.50x |
| 32:64,128,64,32 | 18,432 | 97 us | 0.97 % | 97 W | 80 us | 174 ms | 2.30 % | 156 W | 0.83x | 1,798x | +1.34 | 1.62x |
| 32:64,64,64,64,64,64,64,64,64 | 32,768 | 201 us | 1.48 % | 98 W | 117 us | 269 ms | 3.58 % | 155 W | 0.58x | 1,338x | +2.09 | 1.58x |
| 32:128,128,128,128 | 49,152 | 101 us | 1.11 % | 96 W | 102 us | 342 ms | 2.33 % | 161 W | 1.01x | 3,398x | +1.22 | 1.67x |
| 32:256,256,256 | 131,072 | 91 us | 1.03 % | 95 W | 104 us | 776 ms | 1.91 % | 165 W | 1.15x | 8,566x | +0.89 | 1.74x |
| 32:256,256,256,256 | 196,608 | 112 us | 1.26 % | 96 W | 117 us | 1.15 s | 2.25 % | 165 W | 1.04x | 10,000x | +0.99 | 1.72x |
| 32:512,512,512 | 524,288 | 123 us | 1.10 % | 94 W | 151 us | 2.93 s | 1.85 % | 165 W | 1.23x | 24,000x | +0.76 | 1.75x |
| 64:512,512,512,512 | 786,432 | 174 us | 1.25 % | 94 W | 250 us | 6.88 s | 2.20 % | 165 W | 1.44x | 40,000x | +0.95 | 1.76x |
| 128:1024,1024,1024 | 2,097,152 | 384 us | 1.23 % | 91 W | 590 us | 34.3 s | 1.95 % | 165 W | 1.54x | 89,000x | +0.72 | 1.82x |
| 32:64,64,32:softmax | 6,144 | 99 us | 2.16 % | 96 W | 88 us | 96 ms | 5.49 % | 147 W | 0.89x | 971x | +3.33 | 1.53x |
| 32:64,128,64,32:softmax | 18,432 | 119 us | 2.13 % | 97 W | 101 us | 182 ms | 5.67 % | 152 W | 0.85x | 1,536x | +3.54 | 1.57x |
| 32:64,64,64,64,64,64,64,64,64:softmax | 32,768 | 210 us | 2.52 % | 98 W | 144 us | 290 ms | 11.30 % | 155 W | 0.68x | 1,377x | +8.79 | 1.58x |
| 32:128,128,128,128:softmax | 49,152 | 122 us | 2.10 % | 96 W | 117 us | 382 ms | 23.74 % | 156 W | 0.96x | 3,136x | +21.64 | 1.62x |
| 32:256,256,256:softmax | 131,072 | 108 us | 2.14 % | 95 W | 129 us | 825 ms | 42.25 % | 164 W | 1.19x | 7,636x | +40.12 | 1.72x |
| 32:256,256,256,256:softmax | 196,608 | 137 us | 2.19 % | 96 W | 146 us | 1.14 s | 42.39 % | 165 W | 1.06x | 8,328x | +40.19 | 1.72x |
| 32:512,512,512:softmax | 524,288 | 133 us | 2.17 % | 95 W | 173 us | 2.98 s | 70.21 % | 165 W | 1.30x | 22,000x | +68.03 | 1.74x |
| 64:512,512,512,512:softmax | 786,432 | 184 us | 2.28 % | 94 W | 280 us | 7.04 s | 68.47 % | 165 W | 1.52x | 38,000x | +66.19 | 1.75x |
| 128:1024,1024,1024:softmax | 2,097,152 | 382 us | 2.33 % | 91 W | 665 us | 34.1 s | 86.62 % | 165 W | 1.74x | 89,000x | +84.29 | 1.81x |

## MNIST, trained (mnist/)

| Model | Parameters | tt-metal: time | error | power | tt-zkml: execute | execute + prove | error | power | Diff: execute | with proof | error | power |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp_128_64 | 112,640 | 151 us | 0.29 % | 94 W | 157 us | 888 ms | 0.81 % | 165 W | 1.04x | 5,888x | +0.52 | 1.75x |
| mlp_256_128 | 241,664 | 148 us | 0.13 % | 94 W | 216 us | 1.67 s | 0.82 % | 165 W | 1.46x | 11,000x | +0.69 | 1.75x |
| deep_8 | 77,824 | 238 us | 0.17 % | 96 W | 171 us | 658 ms | 0.88 % | 165 W | 0.72x | 2,760x | +0.72 | 1.71x |
| deep_32 | 176,128 | 688 us | 0.29 % | 99 W | 340 us | 1.36 s | 0.79 % | 163 W | 0.49x | 1,984x | +0.50 | 1.65x |
| deep_128 | 569,344 | 2.45 ms | 1.29 % | 100 W | 1.01 ms | 4.11 s | 1.75 % | 162 W | 0.41x | 1,675x | +0.45 | 1.63x |
| deep_512 | 2,142,208 | 9.43 ms | 17.88 % | 100 W | 3.91 ms | 15.0 s | 37.30 % | 163 W | 0.41x | 1,592x | +19.42 | 1.63x |
| deep_1000 | 4,141,056 | 19 ms | 73.48 % | 100 W | 8.83 ms | 28.9 s | 69.66 % | 164 W | 0.47x | 1,545x | -3.82 | 1.64x |

## MNIST of ZKML-Benchmark, with bias

| Model | Parameters | tt-metal: time | error | power | tt-zkml: execute | execute + prove | error | power | Diff: execute | with proof | error | power |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 196_25_10 | 8,256 | 89 us | 0.75 % | 95 W | 73 us | 112 ms | 2.45 % | 157 W | 0.82x | 1,264x | +1.70 | 1.65x |
| 784_56_10 | 53,344 | 123 us | 0.71 % | 92 W | 109 us | 504 ms | 1.83 % | 165 W | 0.89x | 4,107x | +1.12 | 1.79x |
| 196_24_14_10 | 9,312 | 108 us | 0.89 % | 96 W | 79 us | 134 ms | 3.90 % | 153 W | 0.73x | 1,235x | +3.01 | 1.60x |

## Modulus, parameter count suite

| Model | Parameters | tt-metal: time | error | power | tt-zkml: execute | execute + prove | error | power | Diff: execute | with proof | error | power |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FC_48564_params | 49,473 | 506 us | 2.79 % | 99 W | 280 us | 697 ms | 7.30 % | 160 W | 0.55x | 1,376x | +4.51 | 1.62x |
| FC_87771_params | 88,988 | 473 us | 2.88 % | 99 W | 328 us | 940 ms | 5.41 % | 161 W | 0.69x | 1,989x | +2.53 | 1.63x |
| FC_177522_params | 179,249 | 494 us | 3.27 % | 99 W | 431 us | 1.89 s | 6.29 % | 165 W | 0.87x | 3,820x | +3.01 | 1.67x |
| FC_517529_params | 520,892 | 793 us | 3.45 % | 99 W | 676 us | 4.93 s | 9.14 % | 165 W | 0.85x | 6,209x | +5.69 | 1.67x |
| FC_676836_params | 680,646 | 769 us | 4.29 % | 98 W | 737 us | 6.58 s | 10.20 % | 165 W | 0.96x | 8,548x | +5.91 | 1.67x |
| FC_1195804_params | 1,200,801 | 771 us | 4.05 % | 98 W | 797 us | 12.6 s | 8.52 % | 165 W | 1.03x | 16,000x | +4.48 | 1.67x |
| FC_2236477_params | 2,243,260 | 774 us | 3.70 % | 98 W | 997 us | 20.5 s | 8.48 % | 165 W | 1.29x | 27,000x | +4.78 | 1.67x |
| FC_4107399_params | 4,116,558 | 778 us | 4.70 % | 99 W | 1.23 ms | 42.2 s | 9.78 % | 165 W | 1.58x | 54,000x | +5.08 | 1.67x |
| FC_7770136_params (10 bits) | 7,782,715 | 784 us | 4.25 % | 99 W | 1.65 ms | 71.6 s | 3.45 % | 165 W | 2.11x | 91,000x | -0.80 | 1.67x |
| FC_11216646_params (10 bits) | 11,231,754 | 823 us | 4.08 % | 100 W | 1.93 ms | 141.1 s | 3.46 % | 165 W | 2.35x | 171,000x | -0.62 | 1.66x |
| FC_14773663_params | 14,790,999 | 832 us | 4.21 % | 99 W | does not run | does not run | does not run | does not run | - | - | - | - |
| FC_18252933_params | 18,272,201 | 849 us | 3.50 % | 99 W | does not run | does not run | does not run | does not run | - | - | - | - |

## Modulus, depth suite

| Model | Parameters | tt-metal: time | error | power | tt-zkml: execute | execute + prove | error | power | Diff: execute | with proof | error | power |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FC_3_layers | 43,600 | 115 us | 1.01 % | 96 W | 142 us | 438 ms | 2.33 % | 165 W | 1.24x | 3,814x | +1.32 | 1.72x |
| FC_5_layers | 83,900 | 158 us | 1.33 % | 97 W | 208 us | 790 ms | 2.93 % | 164 W | 1.32x | 5,004x | +1.60 | 1.69x |
| FC_10_layers | 174,600 | 260 us | 1.95 % | 98 W | 365 us | 1.56 s | 4.33 % | 165 W | 1.40x | 5,982x | +2.38 | 1.68x |
| FC_15_layers | 285,400 | 377 us | 2.87 % | 99 W | 534 us | 2.47 s | 6.48 % | 165 W | 1.42x | 6,542x | +3.60 | 1.67x |
| FC_20_layers | 376,100 | 509 us | 3.79 % | 99 W | 751 us | 3.69 s | 8.15 % | 159 W | 1.48x | 7,253x | +4.37 | 1.61x |
| FC_30_layers | 577,600 | 706 us | 4.42 % | 99 W | 1.01 ms | 4.94 s | 7.67 % | 165 W | 1.43x | 6,995x | +3.26 | 1.66x |
| FC_40_layers | 779,100 | 909 us | 4.92 % | 99 W | 1.32 ms | 6.56 s | 7.71 % | 165 W | 1.45x | 7,214x | +2.80 | 1.66x |
| FC_50_layers | 1,146,700 | 1.21 ms | 4.93 % | 99 W | 1.95 ms | 9.59 s | 7.27 % | 164 W | 1.60x | 7,904x | +2.35 | 1.67x |
| FC_75_layers | 1,750,500 | 1.72 ms | 8.48 % | 99 W | 1.42 ms | 15.1 s | 12.25 % | 164 W | 0.82x | 8,786x | +3.77 | 1.66x |
| FC_100_layers | 2,154,200 | 2.24 ms | 6.59 % | 99 W | 3.61 ms | 17.8 s | 7.92 % | 164 W | 1.61x | 7,945x | +1.33 | 1.66x |
| FC_150_layers | 3,161,700 | 3.27 ms | 3.94 % | 99 W | 5.20 ms | 26.7 s | 4.93 % | 164 W | 1.59x | 8,178x | +0.98 | 1.65x |
| FC_200_layers | 4,169,200 | 4.40 ms | 5.12 % | 99 W | 7.40 ms | 35.0 s | 8.40 % | 164 W | 1.68x | 7,945x | +3.28 | 1.65x |
| FC_350_layers | 7,191,700 | 7.44 ms | 14.59 % | 100 W | 15 ms | 61.2 s | 11.36 % | 164 W | 1.97x | 8,231x | -3.24 | 1.65x |
| FC_500_layers | 10,214,200 | 11 ms | 8.28 % | 100 W | 21 ms | 86.1 s | 10.38 % | 165 W | 1.96x | 7,956x | +2.10 | 1.65x |

- tt-zkml over tt-metal, execution alone: 0.41x to 2.35x, median 1.15x (53 networks)
- tt-zkml over tt-metal, execution and proof: 787x to 171,000x, median 6,995x (53 networks)
- tt-zkml over tt-metal, power: 1.50x to 1.82x, median 1.67x (53 networks)
- The power of a chip (the mean of the sensors of the cards): 76.0 to 77.2 W at rest with the device open, 76.4 to 78.3 W while a network runs.

## What did not run

- FC_14773663_params, tt-zkml: The circular buffers need 17014784 B of L1
- FC_18252933_params, tt-zkml: The circular buffers need 22257664 B of L1
