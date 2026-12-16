# multi_card

Several cards (here: four Blackhole chips, 110 worker cores each, each on its own PCIe link) for **independent
batches**: every card runs whole forward passes of its own. Nothing is split over the cards: a batch has its own scalers and is its own
statement to prove, exactly as on one card. (One batch over several cards would need the cards to agree on a scaler at every layer; they
do not talk to each other.)

* `zkml_cards_probe` lists the devices tt-metal sees.
* `zkml::CardPool` (`src/api/card_pool.hpp`): one worker process per card (`zkml_card_worker`), started by the pool; the input goes to a
  worker and the trace comes back through POSIX shared memory (RAM, nothing on a disk), as views, without a copy on the caller's side.
  `zkml_cards_pool_bench <M> <widths> <L> <relu|none> <inputs> <reps>` measures it and checks every trace against `Model::forward` on one
  device. Results: `results/pool.txt`.
* `zkml::Devices` / `zkml::ModelGroup` (`src/api/model.hpp`): all cards in ONE process. `zkml_cards_bench` measures it; with
  `CARDS_WINDOW` it is the process of `run_processes.sh`, which starts one process per card by hand (results: `results/processes.txt`).

## A process must be told to see one chip

A process that opens a device with tt-metal takes every chip of the machine and their locks, whatever device id it asks for: a second
process on "another" device waits until the first has ended. Four processes started together on devices 0 to 3 took 87 s for what one does
in 21.7 s. (The rate each process measures for itself is the same as alone; added up they look like four times the throughput. They are
not: only the wall clock, or a common window, shows it.) A process sees one chip only with

    TT_VISIBLE_DEVICES=<id> TT_MESH_GRAPH_DESC_PATH=$TT_METAL_HOME/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto

(the chip is then device 0 of the process). The pool sets both for its workers; `run_processes.sh` does it by hand. Four workers then
open their cards at the same time: 2.5 to 3 s for all.

## Results (2026-12-16, bf16, ReLU, the trace read back every pass; every check: 0 traces differ)

Four Blackhole chips (p300c), a Ryzen 7 9700X (8 cores). Forward passes per second with `CardPool`:

| Network | trace | 1 card | 2 | 3 | 4 | 4 cards against 1 | 4 cards before the fix |
|---|---|---|---|---|---|---|---|
| 64 x 64, 4 layers | 0.07 MB | 10445 | 18907 | 26656 | 26994 | 2.6x | 31926 |
| 64 x 64, 32 layers | 0.5 MB | 3049 | 5690 | 7216 | 9190 | 3.0x | 7821 |
| 128 x 128, 8 layers | 0.5 MB | 4258 | 7756 | 9660 | 12130 | 2.8x | 9680 |
| 128 x 512, 32 layers | 8.4 MB | 476 | 905 | 1110 | 1306 | 2.7x | 363 |
| 512 x 512, 32 layers | 33.5 MB | 134 | 257 | 240 | 348 | 2.6x | 81 |
| 128 x 512, 200 layers | 52 MB | 83 | 162 | 153 | 227 | 2.7x | 53 |

(Three cards with 4 inputs run a round of three and a round of one: that column is low for the last two networks for that reason.)

## What limited several cards: the memory of the host (found and fixed 2026-12-16)

Until 2026-12-16 large traces gained 1.6 to 2.1 times from four cards (363, 81 and 53 passes per second in the table above, against
221, 38 and 26 on one card), and the cause was not known. It was the host's memory bandwidth:

* A worker spent its pass on three steps, all on the host: read the accumulators from the card (`Tensor::cpu`, 2.1 ms for 8.4 MB),
  convert the tiles to rows (`to_layout`, 1.6 ms), copy the rows of every layer into the shared memory (0.3 ms). All three became
  slower when other workers ran, also the two that do not touch a card.
* A plain copy of 8.4 MB runs at 26 GB/s in one process on this machine and at 7.7 GB/s in each of four: the memory is shared, and
  every value of a trace went through it several times (three buffers of the size of the trace, two of them allocated anew on
  every pass, so with page faults and zeroing on top).
* Now (`NetworkResult::acc_raw_into`, execute_network.cpp) the accumulators are read from the card a piece of 768 KiB at a time
  into a buffer that stays in the cache of the core, and every piece is written once, to its place in the shared memory, past the
  cache (non-temporal stores). The memory sees every value of a trace once.

One card became 2.2 to 3.5 times faster on large traces (the same code runs in `Model::forward`), four cards 3.6 to 4.3 times, and
four cards now give 2.6 to 2.7 times one card on them. What is left to four times: a worker's pass still takes about a third longer
when all four run (2.2 ms alone, 3.0 ms with four, for 128 x 512 with 32 layers); the 8 threads of the four workers and the
caller share the 8 cores of this host. The smallest network (0.07 MB) is limited by the caller's one thread, which submits and
collects 27000 passes per second, and did not gain.

A pool must be started by a process that has not opened a device itself: tt-metal keeps the lock of a chip until the process ends,
also after the device is closed, and a worker would wait for it. The pool gives up with a message after 120 s
(`ZKML_CARD_OPEN_TIMEOUT`).

The pool has the whole model since 2026-12-16 (bias, skip connections, 10-bit activations) and is in the C ABI (`ttzk_pool_*`) and
in Rust (`tt_zkml::CardPool`); `tests/cpp/api/test_card_pool.cpp`, `tt-abi/tests/test_abi.cpp` and `tt-zkml/lib/tt-zkml/tests/pool.rs`
compare its traces with those of one device.

* The device computes for a small part of a pass with a large trace: what limits the passes per second is getting the accumulators
  of every layer to the host, not the cards.
* **Proving is slower than all of this**: `tt-zkml prove` of a 256-512-256-64 model with batch 128 takes 4 s for the proof on the 16
  threads of this host, against milliseconds for the pass.
