# The quantized network on the CPU (AVX-512 VNNI) against tt-zkml on the card

- AMD Ryzen 7 9700X 8-Core Processor, 16 threads, load 1.67 1.27 0.65, 2026-12-16T16:32Z, POWER_SECS=4
- Both execute the SAME quantized network: the CPU side (tt-zkml-bench/src/cpu.rs) computes the integers the device computes (the
  quantized input, the int32 accumulators of every layer, the scalers, the output), and every run compares them ("integers").
  So the error against the float network is the same, and either execution can be proven: the proof is the same work on the CPU.
- CPU: the matrix products with VPDPBUSD (VPDPWSSD with 10-bit activations), weights quantized once; 1 thread and all threads.
- Time: one forward pass from the floats to the result with the accumulators of every layer (the mean of a loop of some seconds).
  The ratio is tt-zkml over the faster of the two CPU runs: below 1, the card is faster.
- Power, in watts. CPU: an ESTIMATE, its busy cores at 11 W each, at most 88 W (this machine exposes no energy counter). tt-zkml:
  the chip, read from the sensors of the cards, plus the host's CPU at the same estimate.

## The sweep of run.sh (batch:widths)

| Model | Parameters | CPU: 1 thread | CPU: 16 threads | error | power | tt-zkml: time | error | power | tt-zkml / CPU: time | integers | power |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32:32,32 | 1,024 | 9 us | 27 us | 1.41 % | 15 W | 54 us | 1.41 % | 84 W | 6.00x | the same | 5.74x |
| 32:64,64,32 | 6,144 | 22 us | 45 us | 1.89 % | 15 W | 63 us | 1.89 % | 83 W | 2.86x | the same | 5.55x |
| 32:64,128,64,32 | 18,432 | 41 us | 64 us | 2.30 % | 14 W | 77 us | 2.30 % | 82 W | 1.88x | the same | 5.69x |
| 32:64,64,64,64,64,64,64,64,64 | 32,768 | 88 us | 143 us | 3.58 % | 15 W | 113 us | 3.58 % | 81 W | 1.28x | the same | 5.41x |
| 32:128,128,128,128 | 49,152 | 66 us | 75 us | 2.33 % | 14 W | 100 us | 2.33 % | 81 W | 1.52x | the same | 5.89x |
| 32:256,256,256 | 131,072 | 98 us | 76 us | 1.91 % | 88 W | 101 us | 1.91 % | 82 W | 1.33x | the same | 0.93x |
| 32:256,256,256,256 | 196,608 | 140 us | 102 us | 2.25 % | 88 W | 115 us | 2.25 % | 81 W | 1.13x | the same | 0.93x |
| 32:512,512,512 | 524,288 | 291 us | 138 us | 1.85 % | 88 W | 149 us | 1.85 % | 81 W | 1.08x | the same | 0.92x |
| 64:512,512,512,512 | 786,432 | 852 us | 300 us | 2.20 % | 88 W | 246 us | 2.20 % | 80 W | 0.82x | the same | 0.91x |
| 128:1024,1024,1024 | 2,097,152 | 3.69 ms | 803 us | 1.95 % | 88 W | 574 us | 1.95 % | 80 W | 0.71x | the same | 0.90x |
| 32:64,64,32:softmax | 6,144 | 26 us | 46 us | 5.49 % | 14 W | 86 us | 5.49 % | 83 W | 3.31x | the same | 5.76x |
| 32:64,128,64,32:softmax | 18,432 | 46 us | 65 us | 5.67 % | 14 W | 101 us | 5.67 % | 82 W | 2.20x | the same | 5.83x |
| 32:64,64,64,64,64,64,64,64,64:softmax | 32,768 | 99 us | 145 us | 11.30 % | 15 W | 140 us | 11.30 % | 81 W | 1.41x | the same | 5.50x |
| 32:128,128,128,128:softmax | 49,152 | 75 us | 77 us | 23.74 % | 13 W | 115 us | 23.74 % | 82 W | 1.53x | the same | 6.15x |
| 32:256,256,256:softmax | 131,072 | 123 us | 79 us | 42.25 % | 88 W | 125 us | 42.25 % | 82 W | 1.58x | the same | 0.93x |
| 32:256,256,256,256:softmax | 196,608 | 166 us | 106 us | 42.39 % | 88 W | 143 us | 42.39 % | 82 W | 1.35x | the same | 0.93x |
| 32:512,512,512:softmax | 524,288 | 339 us | 145 us | 70.21 % | 88 W | 170 us | 70.21 % | 81 W | 1.17x | the same | 0.92x |
| 64:512,512,512,512:softmax | 786,432 | 945 us | 313 us | 68.47 % | 88 W | 267 us | 68.47 % | 81 W | 0.85x | the same | 0.92x |
| 128:1024,1024,1024:softmax | 2,097,152 | 4.01 ms | 847 us | 86.62 % | 88 W | 651 us | 86.62 % | 80 W | 0.77x | the same | 0.91x |

## MNIST, trained (mnist/)

| Model | Parameters | CPU: 1 thread | CPU: 16 threads | error | power | tt-zkml: time | error | power | tt-zkml / CPU: time | integers | power |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp_128_64 | 112,640 | 115 us | 91 us | 0.81 % | 88 W | 152 us | 0.81 % | 82 W | 1.67x | the same | 0.93x |
| mlp_256_128 | 241,664 | 159 us | 103 us | 0.82 % | 88 W | 215 us | 0.82 % | 81 W | 2.09x | the same | 0.92x |
| deep_8 | 77,824 | 149 us | 168 us | 0.88 % | 14 W | 165 us | 0.88 % | 82 W | 1.11x | the same | 6.04x |
| deep_32 | 176,128 | 418 us | 558 us | 0.79 % | 14 W | 334 us | 0.79 % | 81 W | 0.80x | the same | 5.57x |
| deep_128 | 569,344 | 1.42 ms | 2.13 ms | 1.75 % | 15 W | 986 us | 1.75 % | 80 W | 0.69x | the same | 5.33x |
| deep_512 | 2,142,208 | 5.66 ms | 8.40 ms | 37.30 % | 15 W | 3.98 ms | 37.30 % | 79 W | 0.70x | the same | 5.36x |
| deep_1000 | 4,141,056 | 11 ms | 16 ms | 69.66 % | 15 W | 8.84 ms | 69.66 % | 79 W | 0.82x | the same | 5.28x |

## MNIST of ZKML-Benchmark, with bias

| Model | Parameters | CPU: 1 thread | CPU: 16 threads | error | power | tt-zkml: time | error | power | tt-zkml / CPU: time | integers | power |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 196_25_10 | 8,256 | 32 us | 52 us | 2.45 % | 14 W | 72 us | 2.45 % | 85 W | 2.25x | the same | 6.02x |
| 784_56_10 | 53,344 | 82 us | 70 us | 1.83 % | 88 W | 109 us | 1.83 % | 83 W | 1.56x | the same | 0.95x |
| 196_24_14_10 | 9,312 | 39 us | 67 us | 3.90 % | 15 W | 78 us | 3.90 % | 85 W | 2.00x | the same | 5.77x |

## Modulus, parameter count suite

| Model | Parameters | CPU: 1 thread | CPU: 16 threads | error | power | tt-zkml: time | error | power | tt-zkml / CPU: time | integers | power |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FC_48564_params | 49,473 | 220 us | 346 us | 7.30 % | 15 W | 274 us | 7.30 % | 81 W | 1.25x | the same | 5.45x |
| FC_87771_params | 88,988 | 260 us | 362 us | 5.41 % | 15 W | 321 us | 5.41 % | 81 W | 1.23x | the same | 5.57x |
| FC_177522_params | 179,249 | 334 us | 396 us | 6.29 % | 14 W | 424 us | 6.29 % | 81 W | 1.27x | the same | 5.78x |
| FC_517529_params | 520,892 | 836 us | 738 us | 9.14 % | 88 W | 663 us | 9.14 % | 80 W | 0.90x | the same | 0.91x |
| FC_676836_params | 680,646 | 888 us | 732 us | 10.20 % | 88 W | 724 us | 10.20 % | 80 W | 0.99x | the same | 0.91x |
| FC_1195804_params | 1,200,801 | 1.41 ms | 920 us | 8.52 % | 88 W | 779 us | 8.52 % | 80 W | 0.85x | the same | 0.91x |
| FC_2236477_params | 2,243,260 | 1.68 ms | 1.06 ms | 8.48 % | 88 W | 971 us | 8.48 % | 80 W | 0.92x | the same | 0.91x |
| FC_4107399_params | 4,116,558 | 2.95 ms | 1.43 ms | 9.78 % | 88 W | 1.21 ms | 9.78 % | 81 W | 0.85x | the same | 0.92x |
| FC_7770136_params (10 bits) | 7,782,715 | 7.02 ms | 2.32 ms | 3.45 % | 88 W | 1.62 ms | 3.45 % | 81 W | 0.70x | the same | 0.92x |
| FC_11216646_params (10 bits) | 11,231,754 | 14 ms | 4.97 ms | 3.46 % | 88 W | 1.91 ms | 3.46 % | 81 W | 0.38x | the same | 0.92x |
| FC_14773663_params (10 bits) | 14,790,999 | 15 ms | 5.65 ms | 3.57 % | 88 W | does not run | - | - | - | - | - |
| FC_18252933_params (10 bits) | 18,272,201 | 19 ms | 6.63 ms | 2.86 % | 88 W | does not run | - | - | - | - | - |

## Modulus, depth suite

| Model | Parameters | CPU: 1 thread | CPU: 16 threads | error | power | tt-zkml: time | error | power | tt-zkml / CPU: time | integers | power |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FC_3_layers | 43,600 | 75 us | 80 us | 2.33 % | 13 W | 138 us | 2.33 % | 83 W | 1.84x | the same | 6.21x |
| FC_5_layers | 83,900 | 130 us | 126 us | 2.93 % | 88 W | 205 us | 2.93 % | 82 W | 1.63x | the same | 0.93x |
| FC_10_layers | 174,600 | 263 us | 240 us | 4.33 % | 88 W | 358 us | 4.33 % | 81 W | 1.49x | the same | 0.92x |
| FC_15_layers | 285,400 | 397 us | 359 us | 6.48 % | 88 W | 524 us | 6.48 % | 81 W | 1.46x | the same | 0.92x |
| FC_20_layers | 376,100 | 525 us | 473 us | 8.15 % | 88 W | 670 us | 8.15 % | 81 W | 1.42x | the same | 0.92x |
| FC_30_layers | 577,600 | 800 us | 704 us | 7.67 % | 88 W | 985 us | 7.67 % | 80 W | 1.40x | the same | 0.91x |
| FC_40_layers | 779,100 | 1.08 ms | 939 us | 7.71 % | 88 W | 1.30 ms | 7.71 % | 80 W | 1.39x | the same | 0.91x |
| FC_50_layers | 1,146,700 | 1.56 ms | 1.27 ms | 7.27 % | 88 W | 1.89 ms | 7.27 % | 80 W | 1.48x | the same | 0.91x |
| FC_75_layers | 1,750,500 | 2.38 ms | 1.94 ms | 12.25 % | 88 W | 1.39 ms | 12.25 % | 81 W | 0.72x | the same | 0.92x |
| FC_100_layers | 2,154,200 | 2.90 ms | 2.44 ms | 7.92 % | 88 W | 3.53 ms | 7.92 % | 80 W | 1.45x | the same | 0.91x |
| FC_150_layers | 3,161,700 | 4.25 ms | 3.63 ms | 4.93 % | 88 W | 5.20 ms | 4.93 % | 80 W | 1.43x | the same | 0.91x |
| FC_200_layers | 4,169,200 | 5.57 ms | 4.82 ms | 8.40 % | 88 W | 7.30 ms | 8.40 % | 80 W | 1.52x | the same | 0.91x |
| FC_350_layers | 7,191,700 | 9.67 ms | 8.39 ms | 11.36 % | 88 W | 14 ms | 11.36 % | 80 W | 1.72x | the same | 0.91x |
| FC_500_layers | 10,214,200 | 14 ms | 12 ms | 10.38 % | 88 W | 20 ms | 10.38 % | 80 W | 1.68x | the same | 0.91x |

- tt-zkml over the best CPU run, time: 0.38x to 6.00x, median 1.39x (53 networks); the card is faster on 16 of them
- the same with the proof added to both (the proving times of float_vs_zk): 1.000x to 1.001x
- the integers of the CPU and of the card are the same on 53 of 53 networks

## What did not run

- FC_14773663_params, tt-zkml: The circular buffers need 17014784 B of L1
- FC_18252933_params, tt-zkml: The circular buffers need 22257664 B of L1
