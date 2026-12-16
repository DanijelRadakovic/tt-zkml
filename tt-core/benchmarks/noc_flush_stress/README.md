# noc_flush_stress

One question: may the source of a `noc_async_write` be overwritten (or its circular-buffer page popped) as soon as
`noc_async_writes_flushed()` returns?

`zkml_noc_flush_stress <mode> <far|N> <senders> <bytes> <K> <dram> <iterations> [risc]` runs `kernels/stress.cpp` on the cores of a
group. Each iteration fills a source, issues the writes, waits as the mode says (0 nothing: the control; 1 flushed; 2 barrier),
overwrites the source at once and reads every destination back. `run.sh` runs the set of configurations in `results/stress.txt`.

Result on the Blackhole p100a (2026-12-04): with "flushed" 0 wrong words in about 20 million iterations (up to 64 senders to 64
cores, L1 and DRAM, both NoCs); the control finds the overwrite in every configuration of 4 KB and more (for 1 KB and less it finds
nothing, so those rows say nothing). The multi-core writer of `execute_network` uses the barrier before it pops a page anyway
(at most 1 % slower): the test shows what the hardware did, not what it promises.
