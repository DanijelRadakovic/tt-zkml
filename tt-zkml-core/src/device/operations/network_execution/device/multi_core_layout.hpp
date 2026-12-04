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
//   c_8   done       tokens from compute to the writer: the accumulator of a layer has been requantized; the softmax of the last layer is done
//   c_9   sync       tokens from the pack RISC-V of compute to its unpack RISC-V: the softmax of the input of a layer is done
//   c_16  out        ring: the requantized bytes of the core's slice, on their way to the cores of the grid row (or to DRAM)
//   c_17..19         the core's local scalers of x, of the weights, of the requantization
//   c_20  mail       raw L1 memory of the writer (never pushed): the mailbox the other cores write into, see below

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
constexpr uint32_t c_sync = 9;
constexpr uint32_t c_out = 16;
constexpr uint32_t c_scale_x = 17;
constexpr uint32_t c_scale_w = 18;
constexpr uint32_t c_scale_out = 19;
constexpr uint32_t c_mail = 20;

constexpr uint32_t out_ring_pages = 8;  // two DST halves of four tiles
constexpr uint32_t max_group = 16;      // cores of one grid row, and of one grid column

// The mailbox. A message is two words {value, tag} that a core writes into the slot [kind][bank][sender] of every core of the group. The
// tag names the round, so a slot is valid when its tag is the one the receiver waits for; the bank is the parity of the round, so the
// message of round r + 1 never lands on a slot of round r that has not been read (round r + 2 cannot be sent before every core of the
// group has finished round r). Every core zeroes its mailbox when its kernel ends.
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
constexpr uint32_t mail_tx_word = mail_words;                                  // the message being sent
constexpr uint32_t mail_store_word = mail_words + mail_slot_words;             // the scalers the first core writes to DRAM, 16 words apart
constexpr uint32_t mail_tag = 0x5CA10000u;
/// Bytes of the mailbox buffer for a network of `layers` layers: the slots, the message being sent and 1 + 2 * layers stored scalers.
constexpr uint32_t mail_bytes(uint32_t layers) { return 4 * (mail_store_word + (1 + 2 * layers) * mail_slot_words); }

constexpr uint32_t mail_slot(uint32_t kind, uint32_t bank, uint32_t sender) {
    return ((kind * 2 + bank) * max_group + sender) * mail_slot_words;
}

}  // namespace zkml::network::mc
