// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The stages of one quantized layer, shared by the compute kernels of execute_layer and execute_network (include after
// the kernel API headers: api/compute/*.h, api/dataflow/circular_buffer.h):
//
//   scale_pass<cb_in, cb_scaler>(tiles)               pass 1 of the quantizer over resident tiles: absmax, the scaler
//   2^k in LReg7,
//                                                     packed to cb_scaler
//   quant_pass<cb_in, cb_out, ...>(tiles, pages)      pass 2: quantize with the scaler in LReg7 into sign-magnitude
//   bytes, or (acc_in)
//                                                     requantize the raw accumulator
//   matmul_stage<cb_a, cb_b, cb_acc, relu, ..>()      the FPU int8 matmul into the int32 accumulator, with the integer
//   absmax of the
//                                                     activated accumulator folded into LReg7
//   pack_requant_scaler<cb_scaler>()                  the scaler 2^k' of the requantization, packed (not pushed) to
//   cb_scaler
//
// Between scale_pass and the last quant_pass of a tensor, and between matmul_stage and the end of the requantization,
// nothing may use LReg7 (the stage functions of one layer follow each other without anything in between).

#pragma once

#include <cstdint>

#include "device/kernels/block_processing.hpp"
#include "device/kernels/compute/act_lut.hpp"
#include "device/kernels/compute/layer_sfpu.hpp"
#include "device/kernels/compute/pot_scale_sfpu.hpp"
#include "device/kernels/compute/quant_sfpu.hpp"

// Profiler-only fine zones (what each of the three TRISCs does inside a stage). Off unless the program is built with ZKML_FINE_ZONES (the program
// factory sets it when the environment variable ZKML_FINE_ZONES is set): they fill the profiler buffer of a RISC after about 6 layers.
#if defined(ZKML_FINE_ZONES)
#define ZKML_FZONE(name) DeviceZoneScopedN(name)
#else
#define ZKML_FZONE(name)
#endif

namespace zkml::stages {

constexpr uint32_t DST_TILES = 4;  // fp32 DST, half sync
constexpr uint32_t dst_scale = DST_TILES - 1;
constexpr uint32_t magnitude_bits = 7;  // Q = 127

// Pass 1 over `tiles` resident tiles of `cb_in`: absmax, the scaler 2^k in LReg7, and packed to `cb_scaler`. The `_rt` functions
// take the circular buffers (and sizes) as run-time values, so that one copy of the code serves every layer of execute_network; the
// functions without the suffix are the same with the buffers as template arguments (execute_layer): once inlined with constants they
// are the same code. `note`: the pack RISC-V reads the exponent of the scaler back (act_lut.hpp), for the table activations of execute_network.
// `MAG`: the bits of magnitude of the quantized values: 7, or 10 for the input of a network with wide activations.
template <bool note = false, uint32_t MAG = magnitude_bits>
ALWI void scale_pass_rt(uint32_t cb_in, uint32_t cb_scaler, uint32_t tiles) {
    CircularBuffer in(cb_in), scaler(cb_scaler);
    reconfig_data_format_srca(cb_in);
    MATH(zkml::sfpu::absmax_init());
    copy_init(cb_in);
    scaler.reserve_back(1);
    // One DST half per block, released without packing: the unpacker fills the other half while the SFPU folds this
    // one.
    for (uint32_t done = 0; done < tiles;) {
        const uint32_t n = tiles - done < DST_TILES ? tiles - done : DST_TILES;
        in.wait_front(done + n);
        tile_regs_acquire();
        {
            ZKML_FZONE("SP_COPY");  // profiler-only fine zones: what each of the three TRISCs does in this block
            for (uint32_t i = 0; i < n; i++) {
                copy_tile(cb_in, done + i, i);
            }
        }
        {
            ZKML_FZONE("SP_SFPU");
            for (uint32_t i = 0; i < n; i++) {
                MATH(zkml::sfpu::absmax_tile(i));
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
        done += n;
    }
    {
        ZKML_FZONE("SP_SCALER");
        tile_regs_acquire();
        MATH(zkml::sfpu::absmax_to_scaler<MAG>(dst_scale));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_scaler);
        pack_tile(dst_scale, cb_scaler);
        tile_regs_release();
        if constexpr (note) {
            PACK((zkml::act::note_scaler(cb_scaler)));
        }
        scaler.push_back(1);
    }
}
template <uint32_t cb_in, uint32_t cb_scaler>
ALWI void scale_pass(uint32_t tiles) {
    scale_pass_rt(cb_in, cb_scaler, tiles);
}

// A circular buffer that holds the quantized bytes is a UInt8 buffer when an Int8 one cannot share the program with the
// input buffer (bf16 input), or when the program uses UInt8 buffers throughout (execute_network). The packer writes a
// UInt8 buffer as plain bytes and saturates outside [0, 255], but the quantizer produces sign-magnitude int32, which
// the Int8 packer turns into sign + 7 magnitude bits (the FPU's Int8 format). So the packer is configured for Int8 by
// hand, with the geometry of the buffer: the registers `pack_reconfig_data_format` writes for an Int8 buffer.
ALWI void pack_reconfig_int8_view(uint32_t cb_out) {
    constexpr uint32_t i8 = static_cast<uint32_t>(DataFormat::Int8);
    PACK(({
        const uint32_t id = get_output_id(cb_out);
        _llk_pack_reconfig_data_format_<DST_ACCUM_MODE>(
            i8,
            i8,
            get_local_cb_interface(id).fifo_page_size,
            get_output_tile_c_dim(id),
            get_output_num_faces(id),
            false);
    }));
}

// Wide (10-bit) activations: the vector unit has stored the FPU's integer type (a sign and 10 bits of magnitude, laid over FP16) in the
// 16-bit view of DST (SFPSTORE in INT8 mode), and `cb_out` is a UInt16 buffer (as exempt from the JIT's exponent-family check as UInt8).
// The packer is configured by hand to write that view unchanged: FP16 to FP16, reading a 16-bit DST.
ALWI void pack_reconfig_wide_view(uint32_t cb_out) {
    constexpr uint32_t f16 = static_cast<uint32_t>(DataFormat::Float16);
    PACK(({
        const uint32_t id = get_output_id(cb_out);
        _llk_pack_reconfig_data_format_<false>(
            f16, f16, get_local_cb_interface(id).fifo_page_size, get_output_tile_c_dim(id), get_output_num_faces(id), false);
    }));
}

// Pass 2: quantize the `tiles` resident tiles of `cb_in` with the scaler in LReg7 into sign-magnitude bytes in
// `cb_out`, a ring of `out_pages` pages (the whole tensor for the quantized tensors). With `acc_in` the tiles are the
// raw sign-magnitude int32 accumulator and the integer requantizer runs instead (k in LReg7, max(0, .) when `relu`);
// its bytes go through the UInt8 packer. `int8_pack_view`: cb_out is a UInt8 buffer written with the Int8 packer (see
// pack_reconfig_int8_view); false: cb_out is an Int8 buffer. `lut`: the table activation selected on the pack RISC-V (act_lut.hpp), if any, is
// applied to every packed block before it is pushed, by the three RISC-Vs, a third of the block each.
// `out_start`: the page of the ring `cb_out` the pass starts at (its write pointer), when earlier passes have pushed to the ring and it is not
// back at its start: a block must not run across the end of the ring, and only the caller knows where the ring is.
// `wide`: the results are 10-bit values in the 16-bit tiles of `cb_out` (pack_reconfig_wide_view): the quantizer stores in INT8 mode, the
// accumulator goes through the wide integer requantizer (`acc_float` is not possible: K * 1023 * 127 is not below 2^24).
// `cb_save`: a second buffer of the format of `cb_out` that gets the same tiles (every tile is packed twice), pushed block by block: the
// saved copy of the activations for a skip connection (`no_save`: none). Not with `lut`: the table is applied to `cb_out` only.
constexpr uint32_t no_save = 0xFFFFFFFFu;
template <bool acc_in = false, bool relu = false, bool int8_pack_view = false, bool acc_float = false, bool lut = false, bool wide = false>
ALWI void quant_pass_rt(uint32_t cb_in, uint32_t cb_out, uint32_t tiles, uint32_t out_pages, uint32_t out_start = 0, uint32_t cb_save = no_save) {
    static_assert(!(wide && acc_float), "the float requantizer is not exact for wide activations");
    CircularBuffer in(cb_in), out(cb_out);
    const bool save = cb_save != no_save;
    reconfig_data_format_srca(cb_in);
    if constexpr (acc_in && acc_float) {
        MATH((zkml::sfpu::requant_lm_init()));
    } else if constexpr (acc_in && wide) {
        MATH((zkml::sfpu::requant_wide_init()));
    } else if constexpr (acc_in) {
        MATH((zkml::sfpu::requant_init<relu>()));
    } else if constexpr (wide) {
        MATH((zkml::sfpu::quant_sm8_lm_init(InstrModLoadStore::INT8)));
    } else {
        MATH((zkml::sfpu::quant_sm8_lm_init()));
    }
    copy_init(cb_in);
    pack_reconfig_data_format(cb_out);
    if constexpr (wide) {
        pack_reconfig_wide_view(cb_out);
    } else if constexpr ((!acc_in || acc_float) && int8_pack_view) {
        pack_reconfig_int8_view(cb_out);
    }
    if constexpr (acc_in && acc_float && relu) {
        pack_relu_config(ReluConfig::zero());  // the packer zeroes negative (sign-magnitude sign bit) values: the ReLU is free
    }
    if constexpr (lut) {
        // the bytes of every block are divided among the three RISC-Vs (act_lut.hpp): the other two get the table of the layer, if any
        PACK((zkml::act::apply_begin()));
        UNPACK((zkml::act::apply_peer_begin()));
        MATH((zkml::act::apply_peer_begin()));
    }
    zkml::common::RingCursor in_ring(tiles), out_ring(out_pages);
    if (out_start != 0) {
        out_ring.advance(out_start);
    }
    zkml::common::DstBlockMediator blocks(DST_TILES, tiles, in_ring, out_ring);
    while (const uint32_t n = blocks.next()) {
        in.wait_front(blocks.done() + n);
        out.reserve_back(n);
        if (save) {
            CircularBuffer(cb_save).reserve_back(n);
        }
        tile_regs_acquire();
        {
            ZKML_FZONE("QP_COPY");
            for (uint32_t i = 0; i < n; i++) {
                copy_tile(cb_in, blocks.done() + i, i);
            }
        }
        {
            ZKML_FZONE("QP_SFPU");
            for (uint32_t i = 0; i < n; i++) {
                if constexpr (acc_in && acc_float) {
                    MATH((zkml::sfpu::requant_lm_tile(i)));
                } else if constexpr (acc_in && wide) {
                    MATH((zkml::sfpu::requant_wide_tile<relu>(i)));
                } else if constexpr (acc_in) {
                    MATH((zkml::sfpu::requant_tile<relu>(i)));
                } else {
                    MATH((zkml::sfpu::quant_sm8_lm_tile(i)));
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        {
            ZKML_FZONE("QP_PACK");
            for (uint32_t i = 0; i < n; i++) {
                pack_tile(i, cb_out);
            }
            if (save) {
                for (uint32_t i = 0; i < n; i++) {
                    pack_tile(i, cb_save);
                }
            }
        }
        tile_regs_release();
        if (save) {
            CircularBuffer(cb_save).push_back(n);
        }
        if constexpr (lut) {
            ZKML_FZONE("QP_LUT");
            PACK((zkml::act::apply(cb_out, n)));
            UNPACK((zkml::act::apply_peer(n, 1)));
            MATH((zkml::act::apply_peer(n, 2)));
        }
        out.push_back(n);
        blocks.commit(n);
    }
    if constexpr (acc_in && acc_float && relu) {
        pack_relu_config(ReluConfig::none());
    }
}
template <uint32_t cb_in, uint32_t cb_out, bool acc_in = false, bool relu = false, bool int8_pack_view = false>
ALWI void quant_pass(uint32_t tiles, uint32_t out_pages) {
    quant_pass_rt<acc_in, relu, int8_pack_view>(cb_in, cb_out, tiles, out_pages);
}

// The requantization of a softmax layer: as `quant_pass_rt` with `acc_in` and no ReLU, but a band of the batch (the `Nt` tiles of 32 rows) is packed
// completely before anything is pushed, the three RISC-Vs compute the softmax of its 32 rows in place (act_lut.hpp: the pack RISC-V leads, the
// other two take a third of the rows each), and the band is pushed as one.
// `cb_out` must hold a whole number of bands from its current position (an activation buffer at its start, or an output ring sized for it).
// `wide`: 10-bit values in 16-bit tiles, through the wide integer requantizer (as in quant_pass_rt).
template <bool acc_float, bool wide = false>
ALWI void requant_softmax_pass_rt(uint32_t cb_in, uint32_t cb_out, uint32_t Mt, uint32_t Nt) {
    static_assert(!(wide && acc_float), "the float requantizer is not exact for wide activations");
    CircularBuffer in(cb_in), out(cb_out);
    reconfig_data_format_srca(cb_in);
    if constexpr (acc_float) {
        MATH((zkml::sfpu::requant_lm_init()));
    } else if constexpr (wide) {
        MATH((zkml::sfpu::requant_wide_init()));
    } else {
        MATH((zkml::sfpu::requant_init<false>()));
    }
    copy_init(cb_in);
    pack_reconfig_data_format(cb_out);
    if constexpr (wide) {
        pack_reconfig_wide_view(cb_out);
    } else if constexpr (acc_float) {
        pack_reconfig_int8_view(cb_out);
    }
    // the rows of every band are divided among the three RISC-Vs (act_lut.hpp): the other two get the table of the layer
    PACK((zkml::act::softmax_layer_begin()));
    UNPACK((zkml::act::softmax_peer_layer()));
    MATH((zkml::act::softmax_peer_layer()));
    for (uint32_t mt = 0; mt < Mt; mt++) {
        out.reserve_back(Nt);
        for (uint32_t done = 0; done < Nt;) {
            const uint32_t n = Nt - done < DST_TILES ? Nt - done : DST_TILES;
            const uint32_t first = mt * Nt + done;
            in.wait_front(first + n);
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; i++) {
                copy_tile(cb_in, first + i, i);
            }
            for (uint32_t i = 0; i < n; i++) {
                if constexpr (acc_float) {
                    MATH((zkml::sfpu::requant_lm_tile(i)));
                } else if constexpr (wide) {
                    MATH((zkml::sfpu::requant_wide_tile<false>(i)));
                } else {
                    MATH((zkml::sfpu::requant_tile<false>(i)));
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; i++) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            done += n;
        }
        {
            ZKML_FZONE("QP_SOFTMAX");
            PACK((zkml::act::softmax(cb_out, Nt)));
            UNPACK((zkml::act::softmax_peer_band(Nt, 1)));
            MATH((zkml::act::softmax_peer_band(Nt, 2)));
        }
        out.push_back(Nt);
    }
}

// A buffer whose pages the unpack RISC-V reads but another RISC-V pops (the accumulator: the writer pops it) never advances this RISC-V's
// count of popped pages, so `wait_front(n)` compares `n` with every page ever pushed: from the second layer on it does not wait at all, and
// once the 16-bit count of pushed pages wraps it waits for ever (a hang at layer 256 with a 256-page buffer; audit round 7). Before the
// sweeps of a layer the kernel says how many pages had been pushed before the layer (`pushed`, the layers so far times the capacity of the
// buffer): the waits of the layer then count from there, modulo 2^16.
ALWI void rebase_front(uint32_t cb, uint32_t pushed) {
    UNPACK((get_local_cb_interface(cb).tiles_acked = static_cast<uint16_t>(pushed)));
}

// The unpacker treats a UInt8 buffer as unsigned (SrcAUnsigned) and the data as plain bytes, but the quantizer wrote
// sign-magnitude bytes, which is what the FPU's Int8 format is. So srcA and srcB are configured for Int8 by hand, with
// the geometry of the buffers: the same registers `reconfig_data_format` writes for an Int8 buffer, which also enables
// the INT8 math.
ALWI void reconfig_int8_view(uint32_t cb_srca, uint32_t cb_srcb) {
    constexpr uint32_t i8 = static_cast<uint32_t>(DataFormat::Int8);
    UNPACK(({
        const uint32_t a = get_operand_id(cb_srca), b = get_operand_id(cb_srcb);
        _llk_unpack_reconfig_data_format_srca_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE, false>(
            i8, i8, get_local_cb_interface(a).fifo_page_size, get_operand_face_r_dim(a), get_operand_num_faces(a));
        _llk_unpack_reconfig_data_format_srcb_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE, false>(
            i8, i8, get_local_cb_interface(b).fifo_page_size, get_operand_face_r_dim(b), get_operand_num_faces(b));
    }));
    MATH((_llk_math_reconfig_data_format_<DST_ACCUM_MODE, false>(i8, i8)));
}

// Wide (10-bit) activations: the weights (`cb_srca`) are sign-magnitude bytes as above; the activations (`cb_srcb`) are 16-bit tiles that
// hold the FPU's integer type, which an unpacker passes through unchanged as FP16. The math is told that srcA is Int8, which turns the INT8
// math on; with it the FPU reads the FP16 datums of srcB as integers (10 bits of magnitude, all used on the srcB side).
ALWI void reconfig_wide_view(uint32_t cb_srca, uint32_t cb_srcb) {
    constexpr uint32_t i8 = static_cast<uint32_t>(DataFormat::Int8), f16 = static_cast<uint32_t>(DataFormat::Float16);
    UNPACK(({
        const uint32_t a = get_operand_id(cb_srca), b = get_operand_id(cb_srcb);
        _llk_unpack_reconfig_data_format_srca_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE, false>(
            i8, i8, get_local_cb_interface(a).fifo_page_size, get_operand_face_r_dim(a), get_operand_num_faces(a));
        _llk_unpack_reconfig_data_format_srcb_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE, false>(
            f16, f16, get_local_cb_interface(b).fifo_page_size, get_operand_face_r_dim(b), get_operand_num_faces(b));
    }));
    MATH((_llk_math_reconfig_data_format_<DST_ACCUM_MODE, false>(i8, f16)));
}

// A tile of `cb` into DST tile `dst` as data of the format `fmt` (not the format the buffer was created with: the activation buffers are
// UInt8 / UInt16 buffers that hold the FPU's Int8 type / its integer type laid over Float16). After `reconfig_srca_view(cb, fmt)` and
// `copy_init(cb)`.
ALWI void copy_tile_as(uint32_t cb, uint32_t tile, uint32_t dst, uint32_t fmt) {
    UNPACK(({
        const uint32_t id = get_operand_id(cb);
        const uint32_t address = get_local_cb_interface(id).fifo_rd_ptr - 1 + get_local_cb_interface(id).fifo_page_size * tile;
        llk_unpack_A_impl<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, false>(address, fmt, fmt);
    }));
    MATH((llk_math_eltwise_unary_datacopy_impl<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, false>(dst, fmt, fmt)));
}
// `copy_init` for `copy_tile_as`: with the format the data has, not the one the buffer was created with (the datacopy of an integer
// format leaves other bits in DST: seen on the device with the 16-bit activation tiles).
ALWI void copy_init_as(uint32_t cb, uint32_t fmt) {
    UNPACK((llk_unpack_A_init_impl<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, false>(
        0, 0, get_operand_tensor_shape(get_operand_id(cb)), fmt, fmt)));
    MATH((llk_math_eltwise_unary_datacopy_init_impl<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, false>(4u, fmt)));
}
ALWI void reconfig_srca_view(uint32_t cb, uint32_t fmt) {
    UNPACK(({
        const uint32_t a = get_operand_id(cb);
        _llk_unpack_reconfig_data_format_srca_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE, false>(
            fmt, fmt, get_local_cb_interface(a).fifo_page_size, get_operand_face_r_dim(a), get_operand_num_faces(a));
    }));
    MATH((_llk_math_reconfig_data_format_<DST_ACCUM_MODE, false>(fmt, fmt)));
}

// Bias and skip connections of a layer: the start value of its accumulator tiles (layer_sfpu.hpp, `acc_init_body`).
struct AccInit {
    uint32_t skip = 0;        // network_layout.hpp: skip_none, or where the added activations are
    uint32_t cb_skip = 0;     // their buffer ...
    uint32_t skip_first = 0;  // ... and the tile of it that belongs to output tile 0 of the layer (the tiles follow in the order of the output)
    bool bias = false;        // the quantized bias is in `cb_bias` (the pack RISC-V put it there: act_lut.hpp, `quantize_bias`)
    uint32_t cb_bias = 0;
    // With a bias: the weight buffer of the layer and its capacity. It is popped here, when the quantized bias has been pushed: the pack
    // RISC-V reads the floats of the bias out of the weight buffer, and the unpack RISC-V, which pops, runs ahead of it (it popped the
    // buffer of a small weight tensor, and the reader filled it with the next layer's weights, before the bias had been read: seen on
    // the device).
    uint32_t cb_w = 0;
    uint32_t cap_w = 0;
    bool active() const { return skip != 0 || bias; }
    /// The output tiles of a block: one DST tile is the bias's.
    uint32_t block() const { return bias ? zkml::sfpu_bias_block : 4; }
};
#ifdef TRISC_MATH
inline uint32_t acc_init_shift;  // the shift of the skip connection of the layer (no initializer: set before it is read)
#endif

// Once per layer, before its matmul: the math RISC-V gets the shift of the skip connection from the pack RISC-V.
ALWI void acc_init_begin(const AccInit& a) {
    if (a.skip != 0) {
        PACK((zkml::act::skip_shift_to_math(a.skip)));
        MATH((acc_init_shift = ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)));
    }
    if (a.bias) {
        CircularBuffer(a.cb_bias).wait_front(1);  // pushed whole
        CircularBuffer(a.cb_w).pop_front(a.cap_w);
    }
}

// In a block of the matmul, after `tile_regs_acquire`: the start values of its `n` output tiles, `o0` the first of them, `bias_tile(i)`
// the column tile of block tile i. The caller configures the matmul afterwards (this uses the unpacker and the datacopy).
template <bool wide, typename F>
ALWI void acc_init_block(const AccInit& a, uint32_t o0, uint32_t n, F&& bias_tile) {
    constexpr uint32_t fmt = static_cast<uint32_t>(wide ? DataFormat::Float16 : DataFormat::Int8);
    MATH(({
        ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>();
        zkml::sfpu::acc_init_constants<wide>();
    }));
    if (a.skip != 0) {
        reconfig_srca_view(a.cb_skip, fmt);
        copy_init_as(a.cb_skip, fmt);
        for (uint32_t i = 0; i < n; i++) {
            copy_tile_as(a.cb_skip, a.skip_first + o0 + i, i, fmt);
        }
    }
    if (a.bias) {
        reconfig_data_format_srca(a.cb_bias);
        copy_init(a.cb_bias);
    }
    // The bias of block tile i goes to a DST tile of its own, `sfpu_bias_tile + i`: the unpacker writes a tile as soon as the math RISC-V
    // asks for it, not behind the sweeps already issued, so a DST tile shared by the tiles of a block would be overwritten while the
    // vector unit is still reading it.
    for (uint32_t i = 0; i < n && a.bias; i++) {
        copy_tile(a.cb_bias, bias_tile(i), zkml::sfpu_bias_tile + i);
    }
    for (uint32_t i = 0; i < n; i++) {
        MATH((zkml::sfpu::acc_init_tile<wide>(i, a.skip != 0, a.bias, acc_init_shift)));
    }
}

// The int8 matmul: x [Mt, Kt] times w [Kt, Nt] tiles, both resident quantized buffers, into the int32 accumulator
// `cb_acc` (blocks of up to DST_TILES output tiles; pushed to cb_acc as they are packed). The SFPU sweep after each
// block folds the integer absmax of the raw accumulator (also under a ReLU) into LReg7 (the tile itself is untouched: the raw
// sign-magnitude bits are packed). `int8_view`: the buffers are UInt8 buffers, so the source registers are configured
// for Int8 by hand; false: Int8 buffers.
// `wide`: the activations in `cb_a` are 10-bit values in 16-bit tiles (reconfig_wide_view).
// `init`: the bias and the skip connection of the layer, the start value of every accumulator tile (`AccInit`).
template <bool relu, bool int8_view, bool wide = false>
ALWI void matmul_stage_rt(uint32_t cb_a, uint32_t cb_b, uint32_t cb_acc, uint32_t Mt, uint32_t Kt, uint32_t Nt, const AccInit& init = AccInit{}) {
    CircularBuffer a(cb_a), b(cb_b), acc(cb_acc);
    a.wait_front(Mt * Kt);
    b.wait_front(Kt * Nt);
    acc_init_begin(init);
    const uint32_t BLOCK = init.block();
    if constexpr (wide) {
        reconfig_wide_view(cb_b, cb_a);  // srcA = b (w), srcB = a (x)
    } else if constexpr (int8_view) {
        reconfig_int8_view(cb_b, cb_a);  // srcA = b (w), srcB = a (x)
    } else {
        reconfig_data_format<SrcOrder::Reverse>(cb_a, cb_b);  // in0 -> SrcB, in1 -> SrcA; turns the INT8 math on
    }
    pack_reconfig_data_format(cb_acc);
    MATH(zkml::sfpu::absmax_init());  // LReg7 = 0
    matmul_init(cb_a, cb_b);          // once per layer: the absmax sweep between the blocks does not touch the matmul configuration
    const uint32_t out_tiles = Mt * Nt;
    for (uint32_t o0 = 0; o0 < out_tiles; o0 += BLOCK) {
        const uint32_t n = out_tiles - o0 < BLOCK ? out_tiles - o0 : BLOCK;
        acc.reserve_back(n);
        tile_regs_acquire();
        // (mt, nt) of the first output tile of the block: one division per block, not per tile
        const uint32_t mt0 = o0 / Nt, nt0 = o0 - mt0 * Nt;
        if (init.active()) {
            // the start values, then the configuration of the matmul again (the copies changed it)
            acc_init_block<wide>(init, o0, n, [&](uint32_t i) { return (nt0 + i) % Nt; });
            if constexpr (wide) {
                reconfig_wide_view(cb_b, cb_a);
            } else if constexpr (int8_view) {
                reconfig_int8_view(cb_b, cb_a);
            } else {
                reconfig_data_format<SrcOrder::Reverse>(cb_a, cb_b);
            }
            matmul_init(cb_a, cb_b);
        }
        {
            ZKML_FZONE("MM_FPU");
            for (uint32_t kt = 0; kt < Kt; kt++) {
                uint32_t mt = mt0, nt = nt0;
                for (uint32_t i = 0; i < n; i++) {
                    matmul_tiles(cb_a, cb_b, mt * Kt + kt, kt * Nt + nt, i);
                    if (++nt == Nt) {
                        nt = 0;
                        mt++;
                    }
                }
            }
        }
        {
            ZKML_FZONE("MM_SWEEP");
            for (uint32_t i = 0; i < n; i++) {
                MATH((zkml::sfpu::acc_absmax_tile<relu>(i)));
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        {
            ZKML_FZONE("MM_PACK");
            for (uint32_t i = 0; i < n; i++) {
                pack_tile(i, cb_acc);
            }
        }
        tile_regs_release();
        acc.push_back(n);
    }
}
template <
    uint32_t cb_a,
    uint32_t cb_b,
    uint32_t cb_acc,
    bool relu,
    bool int8_view,
    uint32_t Mt,
    uint32_t Kt,
    uint32_t Nt>
ALWI void matmul_stage() {
    matmul_stage_rt<relu, int8_view, false>(cb_a, cb_b, cb_acc, Mt, Kt, Nt);
}

// The scaler 2^k' of the requantization from the integer absmax in LReg7 (left there as k' + 24 for the requantizer),
// packed to `cb_scaler`; the caller pushes it. The accumulator buffer is the one the matmul packed into: both source
// registers go back to its format first (the FPU is done).
// `BITS`: the bits of magnitude of the requantized values (7, or 10 for wide activations; the float requantizer is for 7 only).
template <bool acc_float = false, bool note = false, int BITS = 7>
ALWI void pack_requant_scaler_rt(uint32_t cb_acc, uint32_t cb_scaler) {
    reconfig_data_format(cb_acc, cb_acc);
    CircularBuffer scaler(cb_scaler);
    ZKML_FZONE("RQ_SCALER");
    scaler.reserve_back(1);
    tile_regs_acquire();
    if constexpr (acc_float) {
        MATH(zkml::sfpu::acc_absmax_to_scaler_float(dst_scale));  // LReg7 = 2^k for the float requantizer
    } else {
        MATH(zkml::sfpu::acc_absmax_to_scaler<BITS>(dst_scale));  // LReg7 = k + 24 (wide: k + 21) for the integer requantizer
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_scaler);
    pack_tile(dst_scale, cb_scaler);
    tile_regs_release();
    if constexpr (note) {
        PACK((zkml::act::note_scaler(cb_scaler)));
    }
}
template <uint32_t cb_acc, uint32_t cb_scaler>
ALWI void pack_requant_scaler() {
    pack_requant_scaler_rt(cb_acc, cb_scaler);
}

}  // namespace zkml::stages
