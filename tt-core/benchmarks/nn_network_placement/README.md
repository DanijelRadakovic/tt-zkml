# nn_network_placement

Where the cores of an R x C grid of `execute_network` sit on the chip. The operation puts a grid row into whole columns of cores, so it
needs `R * ceil(C / 10) <= 11` on a Blackhole p100a and refuses e.g. 16 x 4 or 6 x 16. This benchmark builds the MultiCore program
itself (the kernels of the operation, unchanged) with the placement as a parameter: `rect` (the operation's), `linear` (core (r, c) is
number r * C + c down the chip columns), `lineart` (c * R + r), `opt3` (rect where it fits, else linear). Nothing of it is in the
operation. `run.sh` runs the sweep; `results/place.txt` has every run (each checked bit for bit against the operation).

Results (2026-12-04, bf16, ReLU, 32 layers unless said; time of a run on the chip plus enqueue, median of 30):

| Network (M x width) | best grid the operation can place | best grid it refuses (linear) | |
|---|---|---|---|
| 512 x 512 | 8 x 8: 619 us | 16 x 4: 1015 us | slower |
| 512 x 256 | 8 x 8: 321 us | 16 x 4: 337 us | slower |
| 512 x 1024 | 4 x 16: 1517 us | 16 x 4: 3572 us | slower |
| 512 x 768 | 4 x 12: 1075 us | 8 x 12: 1104 us | slower |
| 384 x 512 | 6 x 8: 567 us | 6 x 16: 530 us | 7 % faster |
| 1024 x 512 | 8 x 8: 933 us | 16 x 4: 1159 us | slower |
| 512 x 512, 200 layers | 8 x 8: 3432 us | 16 x 4: 5994 us | slower |

* More grid rows with fewer grid columns does not pay: only the column split divides the quantization of the weights, so 16 x 4 loses
  to 8 x 8 everywhere. A refused grid wins only when it has more cores at the same number of columns (6 x 16 against 4 x 16).
* The placement itself is worth up to 9 %: the same grid packed linearly is 0 to 9 % slower than in the operation's rectangle
  (4 x 12: 1075 -> 1176 us; 4 x 16 at M = 128: 331 -> 350 us), and with the cores of a grid column next to each other usually slower still.
