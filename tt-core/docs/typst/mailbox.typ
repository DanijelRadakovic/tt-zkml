#set page(paper: "a4", margin: (x: 1.7cm, y: 1.8cm), numbering: "1")
#set text(size: 10pt)
#set par(justify: true)
#set heading(numbering: "1.")
#show raw: set text(size: 8.5pt)
#show raw.where(block: true): it => block(fill: luma(247), stroke: 0.4pt + luma(200), inset: 6pt, radius: 3pt, width: 100%, it)

#let note(t) = block(fill: rgb("#fff7e0"), stroke: 0.5pt + rgb("#d9b44a"), inset: 7pt, radius: 3pt, width: 100%, t)
#let warn(t) = block(fill: rgb("#fdecec"), stroke: 0.5pt + rgb("#d98a8a"), inset: 7pt, radius: 3pt, width: 100%, t)
#let good(t) = block(fill: rgb("#eef7ee"), stroke: 0.5pt + rgb("#8ab98a"), inset: 7pt, radius: 3pt, width: 100%, t)
#let tbl(cols, ..args) = table(columns: cols, inset: 4pt, stroke: 0.4pt + luma(170), ..args)
#let cell(w, fill, label) = box(width: w, height: 18pt, fill: fill, stroke: 0.4pt, align(center + horizon, text(size: 7pt, label)))

#let c_slot = rgb("#cfe2f3")
#let c_tx = rgb("#fce5cd")
#let c_store = rgb("#d9ead3")
#let c_bad = rgb("#f4cccc")
#let c_idle = luma(240)

#align(center)[
  #text(size: 17pt, weight: "bold")[The mailbox of the multi-core `execute_network`]
  #v(2pt)
  #text(size: 10pt)[What it is, how a message travels, and the cases that are easy to get wrong]
]

#v(6pt)

This document explains one piece of the multi-core program: the *mailbox*, the few kilobytes of L1 through which the cores of a grid tell each other small things. The rest of the program (the splits, the exchange of the activations, the costs) is in `multicore.pdf`. The code is in `multi_core_layout.hpp` (the layout, plain constants) and `kernels/dataflow/multi_core_writer.cpp` (the only kernel that uses it). Numbers marked _measured_ were measured on this card (Blackhole p100a) on 2026-12-04.

#outline(depth: 2, indent: 1em)

= Why there is a mailbox

A grid of R x C cores runs one network: a grid row holds a slice of the batch, a grid column a slice of the output columns of every layer. Two things cannot be decided by a core alone.

+ *The scaler of a tensor.* It is one power of two for the whole tensor, chosen from the largest absolute value. A core sees only its slice and computes a _local_ scaler. The scaler of the whole tensor is the *minimum* of the local ones (a larger maximum gives a smaller scaler). So every core must learn the local scaler of every core that holds another part of the same tensor.
+ *"My slice has arrived."* With a column split every core writes its slice of a layer's output into the activation buffer of every core of its grid row. A core may start the next layer only when all the slices are in its buffer, and only the senders know when that is.

Both are tiny: one 32-bit value, or just "done". They are sent often: three or four per layer and core. The mailbox is the place they are written to.

#note[The compute kernel cannot use the NoC. Only the dataflow processors can, so the *writer* kernel does all of it: it takes the local scaler from compute through a circular buffer, talks to the other cores, and hands the result back to compute through another circular buffer (`c_gscale`).]

= What it is

== A piece of L1 that is never pushed

The mailbox is the memory of circular buffer `c_20` (`c_mail`). The buffer is allocated like any other, but nothing is ever pushed to it or popped from it: the writer takes its address once (`get_write_ptr(c_mail)`) and uses it as a plain array of 32-bit words.

Every core of the grid runs the same program with the same buffers, so *the mailbox is at the same L1 address on every core*. A core that wants to write into a peer's mailbox needs only the peer's NoC coordinates (run-time arguments of the writer) and its own mailbox address.

== Layout

Everything in it is 16 words (64 bytes) apart, because a NoC transfer needs the same alignment at both ends. Only the first one or two words of each 64 bytes are used.

#align(center)[
  #cell(7.5cm, c_slot)[*slots*: 4 kinds x 2 banks x 16 senders = 128 x 64 B = 8192 B]#cell(3.2cm, c_tx)[*transmit*: 4 x 2 x 64 B = 512 B]#cell(5.2cm, c_store)[*stored scalers*: (1 + 2 L) x 64 B]
]

#tbl((auto, 5.6cm, 1fr),
  [*Part*], [*Word index*], [*What is in it*],
  [Slots], [`mail_slot(kind, bank, sender)` = `((kind*2 + bank)*16 + sender)*16`], [What _other_ cores wrote to this core: word 0 the value, word 1 the tag. One slot per kind of message, per bank (@banks) and per sender, so two senders never write the same words.],
  [Transmit], [`mail_tx_word(kind, bank)` = `2048 + (kind*2 + bank)*16`], [The message this core is sending: the NoC reads the 8 bytes from here and writes them into the slot of every peer.],
  [Stored scalers], [`mail_store_word + page*16`, with `mail_store_word` = 2176], [Only used by the first core of the grid: the agreed scalers on their way to the scalers tensor in DRAM, one word each.],
)

The size is `mail_bytes(L)` = 8704 + 64 (1 + 2 L) bytes: 12.9 KB for 32 layers, 41.5 KB for 256 layers, 139.8 KB for 1024 layers (the deepest network the operation accepts).

== A message

A message is two words:

```
word 0   value   the local scaler (the bits of a float), or 1 for "done"
word 1   tag     nonce << 14 | kind << 12 | (round + 1)
```

#tbl((auto, auto, 1fr),
  [*Field of the tag*], [*Bits*], [*Meaning*],
  [round + 1], [0 to 11], [Which message of this kind it is. The round is the layer (see the table below); + 1 so that the field is never 0. At most 1025 for 1024 layers.],
  [kind], [12, 13], [`w_row`, `q_row`, `q_col` or `done`.],
  [nonce], [14 to 31], [A number of this _launch_ (18 bits, never 0), the same on every core. See @nonce.],
)

A slot is *valid when its tag is exactly the tag the receiver is waiting for*. There is no other flag, no counter and no acknowledgement. This is what makes the mailbox cheap, and it is also what every tricky case below is about: a slot is believed because of 32 bits found in L1.

#tbl((auto, auto, auto, 1fr),
  [*Kind*], [*Among*], [*Round*], [*Value*],
  [`w_row` (0)], [the C cores of a grid row], [layer l], [local scaler of the weights of layer l (the cores of a row hold different columns of the weights)],
  [`q_row` (1)], [the C cores of a grid row], [layer l], [local scaler of the requantization of layer l],
  [`q_col` (2)], [the R cores of a grid column], [0 for x, l + 1 for layer l], [scaler of x; then the row minimum of the requantization scaler, to get the minimum over the whole grid],
  [`done` (3)], [the C cores of a grid row], [layer l], [1: "my slice of the output of layer l is in your activation buffer"],
)

= How a message travels

== Sending

```cpp
void mail_send(kind, round, to_row, n, me, value) {
    tx = mail_tx_word(kind, round & 1);
    mail[tx]     = value;
    mail[tx + 1] = mail_tag(nonce, kind, round);
    settled = mail[tx] + mail[tx + 1];            // read back, see section 4.5
    for (p in the n cores of the group, p != me)
        noc_async_write(&mail[tx], peer p, &mail[mail_slot(kind, round & 1, me)], 8 bytes);
    noc_async_writes_flushed();
}
```

The sender puts the message into its own transmit words and asks the NoC to copy those 8 bytes into slot `[kind][bank][me]` of every other core of the group. The slot index contains the sender, so on the receiver every sender has its own place.

== Receiving

```cpp
uint32_t mail_min(kind, round, n, me, value) {
    tag = mail_tag(nonce, kind, round);
    for (p in the n cores of the group, p != me) {
        slot = &mail[mail_slot(kind, round & 1, p)];
        do { invalidate_l1_cache(); } while (slot[1] != tag);     // section 4.1
        value = min(value, slot[0]);
    }
    return value;
}
```

The receiver does not get an interrupt. It *polls*: it reads the tag word of the slot of each peer until it is the expected tag, then takes the value. `agree()` is `mail_send` followed by `mail_min`: every core sends its value, waits for all the others, and all of them end with the same minimum.

#note[The minimum is taken on the bit patterns as unsigned integers. That is right because the scalers are positive floats, and for positive floats the order of the bits is the order of the values.]

== One agreement, with numbers

Grid 1 x 2, layer 0, the scaler of the weights. Core 0 holds the left half of the weight columns with largest |w| = 0.9, core 1 the right half with largest |w| = 3.1. The scaler is the largest power of two that keeps the maximum within 127: 2#super[7] = 128 for core 0 (0.9 x 128 = 115), 2#super[5] = 32 for core 1 (3.1 x 32 = 99).

#tbl((auto, 1fr, 1fr),
  [*Step*], [*Core 0*], [*Core 1*],
  [1], [compute pushes local scaler 128], [compute pushes local scaler 32],
  [2], [writes `{128, tag}` to its transmit words, NoC copies it to core 1, slot `[w_row][0][0]`], [writes `{32, tag}`, NoC copies it to core 0, slot `[w_row][0][1]`],
  [3], [polls its slot `[w_row][0][1]` until the tag is there, reads 32], [polls its slot `[w_row][0][0]`, reads 128],
  [4], [min(128, 32) = *32*, hands 32 to compute], [min(32, 128) = *32*, hands 32 to compute],
)

Both cores quantize their half of the weights with 32, exactly what one core would have done on the whole tensor. If core 0 had used its own 128 the bytes of its half would be four times too large and the result would not be the one the circuit proves.

== One layer on one core

In order, for layer l (C > 1 and R > 1):

#tbl((auto, 1fr, auto),
  [*Step*], [*What the writer does*], [*Mailbox*],
  [1], [take the local scaler of the weights from compute; agree along the row; give the result to compute], [`w_row`, round l],
  [2], [wait until every core of the row has delivered its slice of layer l - 1; push the activation buffer to compute], [wait for `done`, round l - 1],
  [3], [take the local scaler of the requantization; agree along the row, then along the column; give the result to compute], [`q_row` round l, `q_col` round l + 1],
  [4], [copy the requantized slice from the ring `c_out` into the next activation buffer of every core of the row], [none (plain NoC writes)],
  [5], [write the accumulator to DRAM], [none],
  [6], [`noc_async_write_barrier()`, then tell the row that the slice has arrived], [send `done`, round l],
)

The barrier in step 6 matters: `done` must not overtake the bytes of the slice. It waits for the acknowledgement of every write of step 4, so when a peer sees `done` the slice is really in its buffer.

== Two banks <banks>

A slot is addressed by the parity of the round (the _bank_). Without it this can happen on a grid 1 x 2:

#tbl((auto, 1fr, 1fr),
  [*Time*], [*Core 0 (fast)*], [*Core 1 (slow)*],
  [t1], [sends `w_row` round 0, value a], [sends `w_row` round 0, value b],
  [t2], [reads b: round 0 is finished for core 0], [has not read its slot yet (busy)],
  [t3], [runs layer 0, sends `w_row` round 1, value c, *into the same slot of core 1*], [],
  [t4], [], [now looks for the tag of round 0: it is gone. It waits for ever.],
)

With two banks the message of round 1 goes to the other slot. Round 2 uses the first slot again, but core 0 cannot send round 2 before it has received round 1 from core 1, and core 1 sends round 1 only after it has finished (read) round 0. So one spare slot is enough.

= The tricky cases

== The L1 data cache: why the poll flushes, and what it costs <cache>

The RISC-V cores of Blackhole have a small data cache in front of L1 (four lines of 16 bytes, write-through). It knows about the reads and writes of its own processor only. A write that arrives *over the NoC goes straight into L1 and the cache does not notice*.

#warn[
  *Example.* The writer polls the slot of core 1. The first read puts the 16-byte line of the slot (value and tag are in the same line) into the cache: tag = 0. Core 1's message arrives over the NoC and L1 now holds the tag. The next read of the writer can be answered from the cache: still 0. Two outcomes are possible: the loop never ends, or it ends later when the line happens to be evicted, and nothing guarantees which.
]

The same holds for the value: the kernel reads the tag and then the value, and both must come from L1, not from a line cached before the message arrived.

So the poll invalidates the cache before *every* read (`invalidate_l1_cache()`, a `fence` instruction). Before audit round 7 the loop was a bare `while (slot[1] != tag) {}`. It worked in every run that was observed, and it rested on the cache line being evicted by chance.

*What it costs.* The flush is in the wait loop, so it runs many times per message, and after it every read goes to L1. _Measured_, the whole network, with the flush and the read-back of @readback against the loop as it was before (30 runs each, two series):

#tbl((1fr, auto, auto, auto),
  [*Network, grid*], [*with*], [*without*], [*difference*],
  [128 x 512, 32 layers, 4 x 16 (64 cores)], [366.7 us], [354.4 us], [\+3.5 %],
  [128 x 512, 32 layers, 1 x 16], [557.5 us], [554.6 us], [\+0.5 %],
  [256 x 256, 32 layers, 8 x 1], [664.5 us], [662.7 us], [\+0.3 %],
  [128 x 128, 200 layers, 2 x 2], [1242.8 us], [1231.1 us], [\+1.0 %],
)

The cost grows with the number of peers a core waits for (4 x 16: fifteen row peers and three column peers, three agreements and a `done` per layer). It is the price of reading memory that another core writes. It is not a periodic flush on a timer: it happens only while the writer waits, and the compute kernel is not slowed by it.

#note[The same rule is why `take_local_scaler` invalidates once before it reads the scaler tile that compute's packer wrote: another processor wrote an address this processor has read before (the same buffer position, two layers earlier).]

== A stale word: what an earlier program left in L1 <stale>

*L1 is not cleared between programs.* Not when a program ends, not when the device is closed, not when a new process opens it. Whatever a kernel wrote stays until something overwrites it. And where the mailbox is depends on the program: it comes after the other circular buffers, so a network with other shapes has its mailbox at another address.

A _stale word_ is a word in the mailbox area of the current program that was not written by the current run, but looks like a message of it.

Before audit round 7 the tag was `0x5CA10000 | kind << 12 | (round + 1)`: the same for every run of every network. And when a kernel ended it zeroed only the tags of its slots, not its transmit words. So after any grid run each core still held, in its transmit words, a complete valid-looking message: the last one it had sent.

#warn[
  *Example (the regression test; on the device 25 of 25 runs are wrong when the nonce of @nonce is switched off).*

  - Program A: batch 32, one layer 32 → 768, grid 1 x 2. Its weights are large, so its weight scaler is small, say 2#super[4].
  - Program B: batch 32, one layer 64 → 512, grid 1 x 2. Its buffers are 8192 bytes larger in total, so its mailbox starts 8192 bytes after A's.

  8192 bytes is the size of the slots. So slot `[w_row][0][sender 0]` of B, the first slot, is at the address where A had its transmit word, and A left `{2^4, tag(w_row, round 0)}` there. (With the single transmit word of the old layout the word left behind was A's last message, a `q_row` or `done`; the reviewers' pairs below hit those.)

  #align(center)[
    #grid(columns: 2, row-gutter: 4pt, column-gutter: 6pt, align: (right + horizon, left),
      text(size: 8pt)[A's mailbox], [#cell(6cm, c_slot)[slots of A (tags zeroed at the end)]#cell(2.4cm, c_bad)[A's transmit: {2#super[4], tag}]],
      text(size: 8pt)[B's mailbox], [#cell(6cm, c_idle)[other buffers of B]#cell(2.4cm, c_bad)[slot \[w\]\[0\]\[0\]]#cell(3.6cm, c_slot)[other slots of B ...]],
    )
  ]

  Now B runs. Core 1 of B sends its local weight scaler and polls slot `[w_row][0][0]` for the message of core 0. The tag is *already there*, from A. Core 1 reads 2#super[4], which is smaller than every real scaler of B, and quantizes its half of the weights with it. Core 0 reads the real message of core 1 and uses the right scaler.

  Result: no error, no hang, a complete output, and half of the columns computed with the scaler of another network. The message of core 0 arrives a moment later and overwrites the slot, which removes the evidence.
]

Two more ways to the same result, both reproduced:

- *Along the column* (2 x 1 grids, kind `q_col`): the same mechanism for the scaler of the requantization, 13 of 20 runs wrong.
- *Plain data that looks like a tag.* The earlier program does not have to be a grid program. If any tensor that passed through L1 contained the 32-bit pattern of a tag at the right place, it was accepted. The reviewer filled the input of program A with the constant 3.625398e17, whose float bits are `0x5CA10001`, and made B's mailbox overlap A's input buffer: 10 of 10 runs wrong.

In the first experiments 15 of 20 runs were wrong, not 20 of 20: when the real message wins the race and arrives before the receiver's first look, the stale word is overwritten in time. That is what made it dangerous, a shape-dependent, timing-dependent wrong answer.

== A run that was aborted <aborted>

The kernel clears its tags in its last lines. A run whose kernels do not get there leaves everything in place. Killing the host process alone does not stop the kernels (they run to their end on the card); what stops them is the next device open, which restarts the processors while the run is still going. (Whether L1 survives a full board reset, `tt-smi -r`, was not checked.) What is left is not one transmit word but *every slot filled with the valid messages of that run*, for the rounds it reached.

#warn[
  *Example.* Run 1 of a network on 2 x 2 is cut off while its cores are in layer 1 (the user pressed Ctrl-C and started the program again at once, and the new device open restarted the processors). In the mailbox of every core, from every peer: `w_row` of rounds 0 and 1 (the two banks), `q_row` and `done` of round 0, `q_col` of rounds 0 and 1, all with correct tags.

  Run 2 is the *same network on the same grid* (the usual case: the user starts the program again). Same buffers, same mailbox address, same slots. In layer 0 a core sends its weight scaler and polls for `tag(w_row, round 0)` from its peer. With the old tag that is *exactly what run 1 left in the slot*. If the core looks before the new message of the peer has landed, it takes the scaler that the peer had in run 1.

  For `done` it is worse than a wrong scaler: the core believes the slices of its peers have arrived, pushes the activation buffer, and compute multiplies a buffer in which some slices are still those of run 1.
]

Three remarks:

- With the same inputs run 1 and run 2 have the same scalers and nobody notices. With other inputs the scalers differ and the output is wrong.
- A run that was killed later, say in layer 5, leaves rounds 4 and 5 in the slots. The same network started again overwrites both banks with rounds 0 and 1 before it ever asks for round 4, so it is safe, by luck. A *different* network, whose mailbox is at another address, is not: for it the old slots are more than a hundred valid-looking stale words (@stale) instead of one.
- This case was not reproduced separately on the device. It is the mechanism of @stale with more words left behind, and the same fix covers it.

== The nonce <nonce>

The fix for @stale and @aborted is one idea: *a message must say which run it belongs to.*

- The host draws a *nonce* for every launch: a counter that starts at a random value per process, reduced to 1 .. 2#super[18] - 1 (never 0). It is run-time argument 6 of the writer, the same on every core of the grid.
- It is written again on every call, also when the program comes from the program cache (`override_runtime_arguments`). Two runs of the same cached program have different nonces.
- It is the upper 18 bits of every tag. The receiver waits for `tag(nonce, kind, round)` and nothing else passes.
- At the end the kernel now zeroes the tags of the slots *and* of its transmit words.

#good[
  The examples again. *Stale transmit word of A:* its tag has A's nonce, B waits for B's nonce, the poll keeps waiting until the real message arrives. *Aborted run 1:* all its messages carry nonce n, run 2 has n + 1. *Data that looks like a tag:* it would have to contain this launch's 18-bit nonce, the right kind and the right round at the right address.

  After the fix: 0 wrong runs in all three constructions, and 0 in a fourth where the earlier program ran in another process on a freshly opened device.
]

What the nonce is *not*:

- It is not secret and not cryptographic. It protects against leftovers, not against someone who writes to L1 on purpose. That is consistent with the rest of the system: the host trusts the device, and the proof does not depend on how the device computed the trace.
- It is not unique for ever. 18 bits repeat after 262,143 launches of one process, and two processes start at unrelated random values, so a leftover of another process has the same nonce with probability about 1 in 262,143, and it would still need the same kind, round and address, and a run that did not clear its tags.

== Store, then send: the read-back <readback>

`noc_async_write(src, dst, 8)` does not take the data from the processor: it tells the NoC to *read 8 bytes out of L1 at `src`*. The message was stored there one instruction earlier. A store of the RISC-V may still be on its way to L1 when the request reaches the NoC, and then the NoC would send the previous content of the transmit word.

The kernel therefore reads the two words back before the request (`settled = mail[tx] + mail[tx + 1]`): a load of an address cannot complete before the store to it has. The same is done for the stored scalers.

#note[This one was *not* reproduced. It was reported by the reviewer of the kernels from the hardware's rules, and a read-back costs two loads per message. It is in the measured cost of @cache.]

== One transmit word per kind and bank

`noc_async_writes_flushed()` returns when the requests have left the core's NoC interface. The documentation does not promise that the source bytes have been read at that moment. Before the audit there was *one* transmit word for everything:

#warn[
  *Example (possible, not reproduced).* The writer sends `q_row` of layer l to 15 peers and returns from "flushed". Immediately it writes the next message, `q_col`, into the same two words and sends it to the column. If the NoC is still reading the words for the last `q_row` transfers, some row peers receive the value or the tag of the `q_col` message. A wrong tag only delays (the poll keeps waiting, for ever). A right tag with the wrong value is a wrong scaler.
]

Now each kind and bank has its own transmit words, and that makes the question disappear, whatever "flushed" means. The words of kind k and bank b are written again for round r + 2. A core gets to round r + 2 only after it has received round r + 1 from every peer, and a peer sends round r + 1 only after it has *read* round r from this core. So when a transmit word is rewritten, its previous content has arrived everywhere. This is the same argument as for the two banks (@banks).

#note[
  *"Flushed" and the barrier.* `noc_async_writes_flushed()` waits until the requests were sent, `noc_async_write_barrier()` until every destination has acknowledged. For the *pages* the writer frees (the ring `c_out`, the accumulator) the kernel now uses the barrier before the pop: safe by definition, _measured_ cost at most 1 %. A stress test (`benchmarks/noc_flush_stress`) found "flushed" sufficient in about 20 million attempts on this card, but that is an observation, not a guarantee. For the mailbox the barrier is not needed (the argument above) and would cost 2.5 to 4.5 %, so `mail_send` keeps "flushed".
]

== A peer that never answers

The poll has no timeout. If one core of the group dies, hangs or was never started, every other core of its row and column waits for ever in `mail_min`, and the host call does not return.

Practical consequences:

- A wrong grid placement or a kernel that crashed on one core shows up as a *hang of the whole operation*, not as an error message.
- When a test is killed while the kernels wait (for example by `timeout`), the cores stay in the loop. The next program cannot start: tt-metal reports "failed to initialize FW" for those cores. The cure is a board reset (`tt-smi -r`).

== Limits built into the layout

#tbl((auto, 1fr),
  [*Limit*], [*Where it comes from*],
  [R, C ≤ 16], [16 sender places per kind and bank (`max_group`).],
  [At most 4 kinds], [Two bits of the tag.],
  [Rounds ≤ 4095], [Twelve bits of the tag; 1024 layers use 1025.],
  [8 bytes per message], [One 16-byte cache line holds value and tag; nothing larger is sent this way. The slices of the activations do not go through the mailbox: they are written directly into the activation buffers.],
  [The same program on every core], [The slot address is computed by the sender from its own mailbox address.],
)

= What to remember

+ The mailbox is L1 memory at the same address on every core; a message is `{value, tag}` written over the NoC into a slot that belongs to one kind, one bank and one sender.
+ A message is accepted because its tag matches. So the tag must be unique to the run (the nonce), and anything read from a slot must really come from L1 (the cache flush).
+ L1 keeps everything. Never assume memory is zero or that an earlier run cleaned up.
+ The NoC reads its source from L1 later than the instruction that asked for it: do not change or free a source while a transfer may be reading it (wait for the barrier, or have the protocol guarantee it), and make sure it is in L1 first.
+ All of this costs between 0.3 % and 3.5 % of the run time, more with more peers.
+ A failure of this kind does not announce itself: before the fix the result was a complete, plausible, wrong output in a fraction of the runs. The tests that guard it are `AnEarlierGridRunDoesNotLeakIntoTheNext` and the comparison of every grid with one core.
