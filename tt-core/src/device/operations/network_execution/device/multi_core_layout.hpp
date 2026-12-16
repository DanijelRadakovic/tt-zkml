// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// Circular buffers and the mailbox of the MultiCore program of execute_network (plain constants: included on the host and in the three
// kernels). The network runs on a grid of R x C cores: the grid row selects a slice of the batch (tile rows), the grid column a slice of
// the output columns of every layer (tile columns). R x 1 is a batch split, 1 x C a column split.
//
//   c_0   x          the core's rows of the input (fp32 or bf16), layer 0 only
//   c_1   w          the core's columns of the weights of the layer being run, reused for every layer
//   c_2   q_w        the same, quantized
//   c_3   acc        the core's rows and columns of the int32 accumulator
//   c_4/5 act_a/b    the core's rows of the quantized activations, all columns (ping-pong); column-major tile order
//   c_6   lut        the lookup tables of the table activations, resident; only when a layer has one
//   c_7   gscale     the global scaler of a tensor, from the writer to compute (one fp32 tile; only its first four rows are filled)
//   c_8   done       tokens from compute to the writer: the accumulator of a layer has been requantized
//   c_9   smx_out    the softmax of a layer on a grid: what the pack RISC-V of compute hands to the writer (see "The softmax" below)
//   c_16  out        ring: the requantized bytes of the core's slice, on their way to the cores of the grid row (or to DRAM)
//   c_17..19         the core's local scalers of x, of the weights, of the requantization
//   c_20  mail       raw L1 memory of the writer (never pushed): the mailbox the other cores write into, see below
//   c_21  smx        raw L1 memory (never pushed): the slots of the softmax the other cores write into, see "The softmax" below

#pragma once

#include <cstdint>

namespace zkml::network::mc {

constexpr uint32_t c_x = 0;
constexpr uint32_t c_w = 1;
constexpr uint32_t c_qw = 2;
constexpr uint32_t c_acc = 3;
constexpr uint32_t c_act_a = 4;
constexpr uint32_t c_act_b = 5;
constexpr uint32_t c_lut = 6;
constexpr uint32_t c_gscale = 7;
constexpr uint32_t c_done = 8;
constexpr uint32_t c_smx_out = 9;
constexpr uint32_t c_out = 16;
constexpr uint32_t c_scale_x = 17;
constexpr uint32_t c_scale_w = 18;
constexpr uint32_t c_scale_out = 19;
constexpr uint32_t c_mail = 20;
constexpr uint32_t c_smx = 21;

constexpr uint32_t out_ring_pages = 8;  // two DST halves of four tiles
constexpr uint32_t max_group = 16;      // cores of one grid row, and of one grid column

// The mailbox. A message is two words {value, tag} that a core writes into the slot [kind][bank][sender] of every core of the group. The
// tag names the round, so a slot is valid when its tag is the one the receiver waits for; the bank is the parity of the round, so the
// message of round r + 1 never lands on a slot of round r that has not been read (round r + 2 cannot be sent before every core of the
// group has finished round r). Every core zeroes the tags of its mailbox when its kernel ends.
//
// The tag also carries a nonce of the launch (a run-time argument of the writer, the same on every core, new for every call). L1 is not
// cleared between programs, device opens or processes, and a mailbox is wherever the buffers of the program put it: without the nonce a word
// that an earlier program left there (its own "message being sent", or plain tensor data that happens to look like a tag) was taken for a
// message of this run, and a core requantized with another program's scaler (audit round 7; reproduced on the device).
enum MailKind : uint32_t {
    mail_w_row = 0,  // the scaler of a layer's weights, among the cores of a grid row
    mail_q_row = 1,  // the scaler of a requantization, among the cores of a grid row ...
    mail_q_col = 2,  // ... then among the cores of a grid column (also the scaler of x)
    mail_done = 3,   // "my slice of this layer's output is in your activation buffer", among the cores of a grid row
    mail_kinds = 4,
};
// A NoC transfer needs the same alignment at both ends, so a slot, the message being sent and every stored value are 64 bytes apart.
constexpr uint32_t mail_slot_words = 16;
constexpr uint32_t mail_words = mail_kinds * 2 * max_group * mail_slot_words;  // 8 KB
// The message being sent: one word pair per kind and bank, so that a message is never rewritten while the NoC may still be reading the
// previous one of another kind out of the same words.
constexpr uint32_t mail_tx_word(uint32_t kind, uint32_t bank) { return mail_words + (kind * 2 + bank) * mail_slot_words; }
constexpr uint32_t mail_store_word = mail_words + mail_kinds * 2 * mail_slot_words;  // the scalers the first core writes to DRAM, 16 words apart
// The tag of a message: the nonce of the launch (18 bits, never 0), the kind and the round + 1 (at most 1025 for 1024 layers; 12 bits).
constexpr uint32_t mail_nonce_bits = 18;
constexpr uint32_t mail_tag(uint32_t nonce, uint32_t kind, uint32_t round) { return (nonce << 14) | (kind << 12) | (round + 1); }
/// Bytes of the mailbox buffer for a network of `layers` layers: the slots, the messages being sent and 1 + 2 * layers stored scalers.
constexpr uint32_t mail_bytes(uint32_t layers) { return 4 * (mail_store_word + (1 + 2 * layers) * mail_slot_words); }

constexpr uint32_t mail_slot(uint32_t kind, uint32_t bank, uint32_t sender) {
    return ((kind * 2 + bank) * max_group + sender) * mail_slot_words;
}

// The softmax of a layer on a grid. A softmax needs whole rows of the batch, and a column split spreads a row over the C cores of a grid row.
// Every core computes the softmax of its own slice; what it needs of the rest of a row are two numbers, which the cores of the grid row
// exchange in two rounds (the definition is in integers on a rounded table of exp, so the sums must be taken against the largest value of
// the whole row, which has to be known first):
//
//   round 1   the largest value of every row of the slice  ->  the row's largest value m is the largest of the C values
//   round 2   the sum of exp[m - r_j] over the slice       ->  the row's sum S is the sum of the C values
//
// The values travel like the messages of the mailbox: the pack RISC-V of compute pushes a page to `c_smx_out`, the writer writes it into
// slot [round][sender] of `c_smx` on every core of the grid row (its own included), and the pack RISC-V of every core reads the slots
// directly. `c_smx` (same address on every core):
//
//   word 0                       the tag "the core's own slice of this layer is in its activation buffer" (stored by the core's writer)
//   64 + p * slot1               round 1 of sender p: 16 bits per row of the core (32 * mt rows), the tag in the LAST word of the slot
//   64 + C * slot1 + p * slot2   round 2 of sender p: one word per row, the tag in the last word
//   then                         the row maxima and the row sums of the core, after each round (scratch of the pack RISC-V)
//
// The tag is `mail_tag(nonce, kind, layer)` in the last word of a slot. The writer sends a slot in two parts: everything but its last 16
// bytes, and, when every core of the row has acknowledged that (the write barrier), the last 16 bytes with the tag. So a core that sees the
// tag has the values: nothing is assumed about the order in which the words of a transfer reach L1. A slot is written again only by a
// later softmax layer, which a core reaches only after every core of the row has finished this one (the `done` message), so no value is
// overwritten before it is read.
enum SmxKind : uint32_t { smx_landed = 0, smx_max = 1, smx_sum = 2 };
constexpr uint32_t smx_slot_bytes(uint32_t round, uint32_t mt) { return ((round == 0 ? 64 : 128) * mt + 4 + 63) & ~63u; }
constexpr uint32_t smx_slot(uint32_t round, uint32_t sender, uint32_t mt, uint32_t C) {
    return 64 + (round == 0 ? 0 : C * smx_slot_bytes(0, mt)) + sender * smx_slot_bytes(round, mt);
}
constexpr uint32_t smx_scratch(uint32_t round, uint32_t mt, uint32_t C) {
    return 64 + C * (smx_slot_bytes(0, mt) + smx_slot_bytes(1, mt)) + (round == 0 ? 0 : smx_slot_bytes(0, mt));
}
// A slice of `smx_counts_tiles` tiles (256 features) or more is not done with three passes per row but with the table of results per row
// that complete rows use (act_lut.hpp): the byte values of a row are counted once, in the first step, and the 256 counts of every row
// (16 bits each) are kept at `smx_counts(mt, C)` in `c_smx` for the two later steps, 512 bytes per row of the core. Measured
// (benchmarks/softmax_split, "option 3"): faster than the three passes from about 150 features per slice on; the buffer has the counts
// only when a softmax layer of the network has such slices and the larger buffer fits L1 (`MultiCorePlan::smx_counts`).
constexpr uint32_t smx_counts_tiles = 8;
constexpr uint32_t smx_counts(uint32_t mt, uint32_t C) { return 64 + (C + 1) * (smx_slot_bytes(0, mt) + smx_slot_bytes(1, mt)); }
/// Bytes of `c_smx` for a grid row of C cores with mt tile rows each, with or without the counts of the rows.
constexpr uint32_t smx_bytes(uint32_t mt, uint32_t C, bool counts) { return smx_counts(mt, C) + (counts ? 32 * mt * 512 : 0); }
/// Bytes of a page of `c_smx_out`: a slot of round 2, the larger one.
constexpr uint32_t smx_out_page(uint32_t mt) { return smx_slot_bytes(1, mt); }

}  // namespace zkml::network::mc
