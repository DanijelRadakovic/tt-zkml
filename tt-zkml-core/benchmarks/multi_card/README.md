# multi_card

Several cards (here: the four Blackhole chips of two p300c cards, 110 worker cores each, each on its own PCIe link) for **independent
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

## Results (2026-12-05, bf16, ReLU, the trace read back every pass; every check: 0 traces differ)

Forward passes per second with `CardPool`:

| Network | trace | 1 card | 2 | 3 | 4 | 4 cards against 1 |
|---|---|---|---|---|---|---|
| 64 x 64, 4 layers | 0.07 MB | 10022 | 19083 | 26483 | 31926 | 3.2x |
| 64 x 64, 32 layers | 0.5 MB | 2254 | 4407 | 5677 | 7821 | 3.5x |
| 128 x 128, 8 layers | 0.5 MB | 2863 | 5522 | 7040 | 9680 | 3.4x |
| 128 x 512, 32 layers | 8.4 MB | 221 | 308 | 328 | 363 | 1.6x |
| 512 x 512, 32 layers | 33.5 MB | 38 | 63 | 60 | 81 | 2.1x |
| 128 x 512, 200 layers | 52 MB | 26 | 42 | 40 | 53 | 2.0x |

One process per card started by hand, counted in a common window (`run_processes.sh`): 10592 -> 35865 (64 x 64, 4 layers), 2881 -> 10037
(128 x 128, 8 layers), 310 -> 458 (128 x 512, 32 layers), 44.5 -> 70.9 (200 layers), 48.2 -> 95.5 (512 x 512). All cards in one process
(`ModelGroup`): 310 -> 250 to 370 for 128 x 512, 32 layers.

* **Small traces scale with the cards** (3.2 to 3.5 times on four). **Large traces do not** (1.6 to 2.1 times): together the cards
  deliver about 3 to 4 GB of trace per second, whatever their number. A worker's own time for a pass grows when the others run (128 x 512,
  32 layers: 4.5 ms alone, 10.9 ms with four), with most of the host's CPUs idle. What the workers share there was not found: it is not
  the number of copies the host makes (the trace is read straight into the shared memory: no difference), not the PCIe links (every chip
  has its own, 16 GT/s x4), not CPU time.
* With a large trace one card through the pool is slower than one card in the caller's process (221 against 310 passes per second for
  128 x 512, 32 layers). Not explained either.
* The device computes for a small part of a pass with a large trace (128 x 512, 32 layers: 0.36 ms of 3.2 ms): what limits the passes
  per second is getting the accumulators of every layer to the host, not the cards.
* **Proving is slower than all of this**: `tt-zkml prove` of a 256-512-256-64 model with batch 128 takes 4 s for the proof on the 16
  threads of this host, against milliseconds for the pass.
