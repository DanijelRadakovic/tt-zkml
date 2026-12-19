/* SPDX-FileCopyrightText: © 2026 Danijel Radakovic
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * @file tt_zkml.h
 * @brief The C ABI of tt-core: the interface the Rust crate (tt-zkml-sys) binds to.
 *
 * Rules of this interface:
 *  - plain C types only: no C++ types, no exceptions cross it; every function returns a `ttzk_status`, and `ttzk_last_error()` describes
 *    the last failure of the calling thread;
 *  - objects are opaque handles with explicit create / destroy functions (none yet);
 *  - `TTZK_ABI_VERSION` changes when an existing function changes; new functions do not change it.
 *
 * Objects: a `ttzk_device` (an open device), a `ttzk_model` (a chain of quantized layers on a device, with its parameters) and a `ttzk_trace`
 * (the result of a forward pass copied to the host). Create with `ttzk_*_open/create/forward`, release with the matching `*_close/destroy`.
 *
 * Threads: tt-metal's device context is thread-affine. Open a device, create models on it, run them and destroy them all on ONE thread, and
 * destroy them before the process exits (a trace is plain host memory and may be used anywhere).
 */
#ifndef TT_ZKML_H
#define TT_ZKML_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TTZK_API __declspec(dllexport)
#else
#define TTZK_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** Version of this ABI (not of the library). */
#define TTZK_ABI_VERSION 2u

typedef enum ttzk_status {
    TTZK_OK = 0,
    TTZK_ERR_INVALID_ARGUMENT = 1, /**< a pointer is null or a value is out of range */
    TTZK_ERR_DEVICE = 2,           /**< the Tenstorrent runtime failed or no device is available */
    TTZK_ERR_INTERNAL = 3,         /**< any other exception inside the library */
    TTZK_ERR_UNSUPPORTED = 4       /**< `ttzk_conv_model_*`: a model or a batch the one-program path does not take (run it layer by layer) */
} ttzk_status;

/** The ABI version the library was built with: compare with `TTZK_ABI_VERSION` of the header you compiled against. */
TTZK_API uint32_t ttzk_abi_version(void);

/** The library version, "major.minor.patch". The string is static. */
TTZK_API const char* ttzk_version(void);

/** A description of the last error of the calling thread ("" if none). The string stays valid until the next call on this thread. */
TTZK_API const char* ttzk_last_error(void);

/**
 * Number of Tenstorrent devices on the PCIe bus. It does not open a device.
 *
 * Note for the functions that will: tt-metal's device context is thread-affine (its chip lock is a mutex owned by the thread that created the
 * context, and it is released when the context is destroyed). A device handle must therefore be created, used and destroyed on one thread, and
 * destroyed before the process exits.
 */
TTZK_API ttzk_status ttzk_num_devices(uint32_t* out_count);

typedef struct ttzk_device ttzk_device;
typedef struct ttzk_model ttzk_model;
typedef struct ttzk_trace ttzk_trace;

typedef enum ttzk_dtype {
    TTZK_FLOAT32 = 0,
    TTZK_BFLOAT16 = 1 /**< the input and the weights are stored as bf16 on the device (rounded to nearest even) */
} ttzk_dtype;

/**
 * The activation of a layer. ReLU is exact on the integer accumulator (before the requantization). The others are lookup tables on the requantized
 * int8 output `r` of the layer, which stands for the real `x = r * 2^-e`: `out = round_half_even(f(x) * 2^e_out)`, with `e_out = 7` for the sigmoid
 * and the tanh and `e_out = e` for the others.
 */
typedef enum ttzk_activation {
    TTZK_ACT_NONE = 0,
    TTZK_ACT_RELU = 1,
    TTZK_ACT_SIGMOID = 2,
    TTZK_ACT_TANH = 3,
    TTZK_ACT_SWISH = 4,     /**< x * sigmoid(x) (SiLU) */
    TTZK_ACT_GELU = 5,      /**< 0.5 x (1 + tanh(0.7978845608 x (1 + 0.044715 x^2))) */
    TTZK_ACT_LEAKY_RELU = 6, /**< x for x >= 0, leaky_slope * x otherwise */
    TTZK_ACT_SOFTMAX = 7,    /**< exp(x_j) / sum_k exp(x_k) over the output features of every row; at most 1024 features; e_out = 7 */
    TTZK_ACT_RELU6 = 8,      /**< min(max(x, 0), 6): the table min(max(r, 0), RNE(6 * 2^e)) on the requantized value */
    TTZK_ACT_SQRT = 9,       /**< sqrt(x), 0 for a negative x; the exponent of the output is half that of the input */
    TTZK_ACT_RSQRT = 10,     /**< 1 / sqrt(x): the largest value for 0, 0 for a negative x */
    TTZK_ACT_EXP = 11,       /**< exp(x); for values below about 10 */
    TTZK_ACT_POW2 = 12,      /**< x^2 */
    TTZK_ACT_POW3 = 13,      /**< x^3 */
    TTZK_ACT_POW4 = 14,      /**< x^4 */
    TTZK_ACT_POW5 = 15       /**< x^5 */
} ttzk_activation;

/** A fully connected layer `y = activation(x @ W)` with `W` of shape `[in_features, out_features]`. Sizes are multiples of 32. */
typedef struct ttzk_layer {
    uint32_t in_features;
    uint32_t out_features;
    uint32_t activation; /**< a `ttzk_activation` */
    float leaky_slope;   /**< the slope of TTZK_ACT_LEAKY_RELU, in [0, 1]; ignored for the other activations */
} ttzk_layer;

/** Opens device `id` (0 for the first). */
TTZK_API ttzk_status ttzk_device_open(uint32_t id, ttzk_device** out_device);
/** Closes the device; `NULL` is allowed. Destroy the models of the device first. */
TTZK_API void ttzk_device_close(ttzk_device* device);

/** A model of `n_layers` layers; they must chain (`in_features` = `out_features` of the previous). Parameters are loaded separately. */
TTZK_API ttzk_status ttzk_model_create(ttzk_device* device, const ttzk_layer* layers, size_t n_layers, ttzk_dtype dtype, ttzk_model** out_model);
/** `NULL` is allowed. */
TTZK_API void ttzk_model_destroy(ttzk_model* model);

/**
 * Copies the weights to the device: the `W` of every layer, row-major `[in_features, out_features]`, one after the other in layer order.
 * `count` is the number of floats and must be the sum of `in_features * out_features`. A layer with a bias (`ttzk_layer_options`) has
 * its `out_features` bias values right after its weights.
 */
TTZK_API ttzk_status ttzk_model_load_parameters(ttzk_model* model, const float* weights, size_t count);

/**
 * Runs the forward pass on `x` (`[batch, in_features]` row-major, `count = batch * in_features` floats, `batch` a multiple of 32) and returns
 * the execution trace. The device runs the whole network as one program.
 */
TTZK_API ttzk_status ttzk_model_forward(ttzk_model* model, const float* x, size_t count, uint32_t batch, ttzk_trace** out_trace);

/**
 * `ttzk_model_forward` without the output of the last layer: the trace has the scalers and the accumulators, and
 * `ttzk_trace_get_output` gives no bytes (a model with 10-bit activations has its 16-bit output all the same). One read of the device
 * less, for a caller that requantizes the accumulators itself.
 */
TTZK_API ttzk_status ttzk_model_forward_accumulators(ttzk_model* model, const float* x, size_t count, uint32_t batch, ttzk_trace** out_trace);

/* ---- a model with convolutions as ONE program of the device ---- */

/** `ttzk_conv_layer::kind` */
#define TTZK_LAYER_DENSE 0u    /**< fully connected on the `in_features` values of every image */
#define TTZK_LAYER_CONV 1u     /**< `kh x kw` windows, `stride`, `pad` zeros around the map; weight row `(ci * kh + ky) * kw + kx` */
#define TTZK_LAYER_FLAT 2u     /**< fully connected on a feature map: feature `ci * h * w + position` */
#define TTZK_LAYER_MAX_POOL 3u /**< 2 x 2, stride 2; no weights */

/** One layer of a `ttzk_conv_model`. The feature map a layer reads is `[images, h, w, c]`. */
typedef struct ttzk_conv_layer {
    uint32_t kind;
    uint32_t in_features;  /**< `c * kh * kw`, `h * w * c`, or the features of a fully connected layer */
    uint32_t out_features; /**< output channels (a pooling: `c`) */
    uint32_t activation;   /**< a `ttzk_activation` (0: none, 1: ReLU, ...); a softmax only on the last layer */
    uint32_t bias;         /**< 1: the layer has a bias of `out_features` values */
    uint32_t h, w, c, kh, kw, stride, pad;
    int32_t skip_from;     /**< the earlier layer whose output is added before the activation, or `TTZK_NO_SKIP` */
    int32_t input_from;    /**< the earlier layer whose output the layer reads, if not the layer in front of it; else `TTZK_NO_SKIP` */
    uint32_t depthwise;    /**< 1: a convolution whose output channel j reads input channel j only (`in_features` is `kh * kw`) */
    float leaky_slope;     /**< the slope of TTZK_ACT_LEAKY_RELU, in [0, 1]; ignored for the other activations */
} ttzk_conv_layer;

typedef struct ttzk_conv_model ttzk_conv_model;

/**
 * A network of convolutions, 2 x 2 max poolings and fully connected layers that the device runs as one program: the cores build the
 * windows of the convolutions, pool between the layers and apply the activations themselves. `TTZK_ERR_UNSUPPORTED` (here, or from
 * `ttzk_conv_model_forward` for a number of images) if the program does not take the model: there is no other way to run it.
 */
TTZK_API ttzk_status ttzk_conv_model_create(ttzk_device* device, const ttzk_conv_layer* layers, size_t n_layers, ttzk_dtype dtype, ttzk_conv_model** out_model);
TTZK_API void ttzk_conv_model_destroy(ttzk_conv_model* model);
/** Per layer: its `in_features * out_features` weights (none for a pooling), then its bias if it has one. */
TTZK_API ttzk_status ttzk_conv_model_load_parameters(ttzk_conv_model* model, const float* weights, size_t count);
/**
 * `x`: `[images, h, w, c]` row-major. The trace has an entry per layer of the model: its accumulators `[images * output positions,
 * out_features]`; a pooling has the scalers 1 and its output where a layer has its accumulators.
 */
TTZK_API ttzk_status ttzk_conv_model_forward(ttzk_conv_model* model, const float* x, size_t count, uint32_t images, ttzk_trace** out_trace);
/**
 * Where the time of the last forward pass of the model went, in milliseconds: the input (quantized, laid out, sent to the device),
 * the program on the device (started, and waited for), the accumulators read from the device, their copy out of the tiles into
 * the trace, and what the host computes itself (the poolings, the output).
 */
typedef struct ttzk_conv_timing {
    double input_ms;
    double program_ms;
    double read_ms;
    double copy_ms;
    double host_ms;
    uint32_t cores; /* the cores of the card the program ran on */
} ttzk_conv_timing;
TTZK_API ttzk_status ttzk_conv_model_last_timing(const ttzk_conv_model* model, ttzk_conv_timing* out_timing);
/** The words of the accumulators of every layer in the trace of `images` images, into `out_words[layers]` (`layers`: of the model). */
TTZK_API ttzk_status ttzk_conv_model_trace_sizes(ttzk_conv_model* model, uint32_t images, size_t* out_words, size_t layers);
/**
 * `ttzk_conv_model_forward` with the accumulators written into memory of the caller: `acc[l]` takes the `acc_words[l]` words of
 * layer `l` (the numbers of `ttzk_conv_model_trace_sizes`); on success every one of these words has been written (the memory need
 * not be initialized). They are copied out of the tiles of the device once, to where they stay;
 * the trace that is returned has everything else (`ttzk_trace_get_layer` gives no accumulators: `acc_len` 0).
 */
TTZK_API ttzk_status ttzk_conv_model_forward_into(
    ttzk_conv_model* model, const float* x, size_t count, uint32_t images, uint32_t* const* acc, const size_t* acc_words, size_t layers, ttzk_trace** out_trace);

/** What a trace is about. */
typedef struct ttzk_trace_info {
    uint32_t batch;
    uint32_t in_features;
    uint32_t layers;
    float scaler_x;          /**< 2^kx, the quantization scaler of the input */
    int32_t output_exponent; /**< an output value v stands for the real v * 2^-output_exponent */
} ttzk_trace_info;

/** The values of one layer of a trace. The pointer stays valid until the trace is destroyed. */
typedef struct ttzk_trace_layer {
    uint32_t out_features;
    float scaler_w;           /**< 2^kw, the quantization scaler of the weights */
    float scaler_out;         /**< 2^k of the requantization; its output is the quantized input of the next layer */
    const uint32_t* acc;      /**< `[batch, out_features]` row-major: the raw sign-magnitude bits of the int32 accumulator (bit 31 = sign) */
    size_t acc_len;
} ttzk_trace_layer;

TTZK_API ttzk_status ttzk_trace_get_info(const ttzk_trace* trace, ttzk_trace_info* out_info);
TTZK_API ttzk_status ttzk_trace_get_layer(const ttzk_trace* trace, uint32_t layer, ttzk_trace_layer* out_layer);
/** The output of the last layer: `[batch, out_features of the last layer]` sign-magnitude int8 bytes (bit 7 = sign). */
TTZK_API ttzk_status ttzk_trace_get_output(const ttzk_trace* trace, const uint8_t** out_data, size_t* out_len);

/**
 * A model with a chosen width of the quantized activations: `activation_bits` is 7 (what `ttzk_model_create` gives: values in [-127, 127])
 * or 10 (values in [-1023, 1023]; the weights stay at [-127, 127]). Ten bits give 8 times finer steps, which deep networks need, for more
 * device memory (the activations, and 4 KB per table of a table activation). Every activation is supported; sigmoid, tanh and softmax
 * results are then in units of 1/1024 (output exponent 10). At most 2048 input features per layer.
 */
TTZK_API ttzk_status ttzk_model_create_ex(
    ttzk_device* device, const ttzk_layer* layers, size_t n_layers, ttzk_dtype dtype, uint32_t activation_bits, ttzk_model** out_model);

/** `ttzk_layer_options::skip_from` of a layer without a skip connection. */
#define TTZK_NO_SKIP (-2)
/**
 * What a layer has besides `ttzk_layer`: `y = activation(x @ W + b + skip)`.
 *
 * `bias != 0`: the layer has a bias of `out_features` floats, which `ttzk_model_load_parameters` then expects right after the layer's
 * weights. It is added to the accumulator at the accumulator's scale; a run where it is not below 2^23 at that scale fails
 * (`ttzk_model_forward` returns an error).
 *
 * `skip_from`: the layer whose output (after its activation) is added before this layer's activation; -1 is the input of the network,
 * `TTZK_NO_SKIP` none. It must be an earlier layer with as many output features as this one; a layer that is added by a layer other than
 * the next one may have TTZK_ACT_RELU or TTZK_ACT_NONE only; at most two such outputs are kept at a time. Added values that are finer
 * than the accumulator are rounded to it (round half to even); a run where they are more than 20 bits coarser fails.
 */
typedef struct ttzk_layer_options {
    uint32_t bias;
    int32_t skip_from;
} ttzk_layer_options;
/** `ttzk_model_create_ex` with the options of every layer (`options` has `n_layers` entries; NULL: no layer has a bias or a skip connection). */
TTZK_API ttzk_status ttzk_model_create_with(
    ttzk_device* device,
    const ttzk_layer* layers,
    const ttzk_layer_options* options,
    size_t n_layers,
    ttzk_dtype dtype,
    uint32_t activation_bits,
    ttzk_model** out_model);
/** The bits of magnitude of the activations of the model that made the trace: 7 or 10. */
TTZK_API ttzk_status ttzk_trace_get_activation_bits(const ttzk_trace* trace, uint32_t* out_bits);
/**
 * The output of a trace with 10-bit activations, `[batch, out_features of the last layer]` row-major: sign-magnitude 16-bit values (bit 15
 * = sign, bits 0..9 = magnitude). `ttzk_trace_get_output` gives an empty array for such a trace, and this one for a 7-bit trace.
 */
TTZK_API ttzk_status ttzk_trace_get_output16(const ttzk_trace* trace, const uint16_t** out_data, size_t* out_len);
/** `NULL` is allowed. */
TTZK_API void ttzk_trace_destroy(ttzk_trace* trace);

/**
 * The power-of-two quantization exponent: the largest `k` with `absmax * 2^k <= Q`, `Q = 2^(bits - 1) - 1`, at most 127
 * (the same definition the device computes and the host reference uses). `bits` is 8, 11, 16 or 32 (8: the weights and the 7-bit
 * activations; 11: the 10-bit activations, `Q = 1023`).
 */
TTZK_API ttzk_status ttzk_pot_k(float absmax, uint32_t bits, int32_t* out_k);

/*
 * A pool of cards: independent batches on several cards at once, one worker process per card (started by the library; the executable
 * is `zkml_card_worker`, or `$ZKML_CARD_WORKER`). Every card runs whole forward passes of its own, as `ttzk_model_forward` does on one;
 * the traces come back through memory shared with the workers.
 *
 * The caller must NOT have a device open (`ttzk_device_open`): a card belongs to one process, and the workers open them. One thread uses
 * a pool.
 */
typedef struct ttzk_pool ttzk_pool;

/**
 * Starts a worker for each of `device_ids` (every device on the PCIe bus if `n_device_ids` is 0) and creates the model on each. The
 * arguments are those of `ttzk_model_create_with`. Returns when every worker has its card open (some seconds).
 */
TTZK_API ttzk_status ttzk_pool_create(
    const ttzk_layer* layers,
    const ttzk_layer_options* options,
    size_t n_layers,
    ttzk_dtype dtype,
    uint32_t activation_bits,
    const uint32_t* device_ids,
    size_t n_device_ids,
    ttzk_pool** out_pool);
/** Stops the workers; `NULL` is allowed. */
TTZK_API void ttzk_pool_destroy(ttzk_pool* pool);
/** The number of cards of the pool. */
TTZK_API ttzk_status ttzk_pool_cards(const ttzk_pool* pool, uint32_t* out_cards);
/** The parameters of the model, to every card: the layout of `ttzk_model_load_parameters`. */
TTZK_API ttzk_status ttzk_pool_load_parameters(ttzk_pool* pool, const float* weights, size_t count);
/**
 * Gives card `card` (0 .. cards - 1) a batch and returns at once: `x` is `[batch, in_features]` row-major, `count = batch * in_features`.
 * A card takes one batch at a time: `ttzk_pool_wait` before the next.
 */
TTZK_API ttzk_status ttzk_pool_submit(ttzk_pool* pool, uint32_t card, const float* x, size_t count, uint32_t batch);

/**
 * The trace of the pass of one card, in the memory the worker shares with the caller. Every pointer is valid until the next
 * `ttzk_pool_submit` to the same card (and until the pool is destroyed): copy what is to be kept.
 */
typedef struct ttzk_pool_trace {
    uint32_t batch;
    uint32_t in_features;
    uint32_t layers;
    uint32_t activation_bits;  /**< 7 or 10 */
    float scaler_x;
    int32_t output_exponent;
    const uint32_t* widths;    /**< `layers` values: the output features of every layer */
    const float* scaler_w;     /**< `layers` values */
    const float* scaler_out;   /**< `layers` values */
    const uint8_t* output;     /**< as `ttzk_trace_get_output`; `output_len` is 0 with 10-bit activations */
    size_t output_len;
    const uint16_t* output16;  /**< as `ttzk_trace_get_output16`; `output16_len` is 0 with 7-bit activations */
    size_t output16_len;
    const uint32_t* const* acc; /**< `layers` pointers: `acc[l]` is `[batch, widths[l]]` row-major, as `ttzk_trace_layer::acc` */
    double worker_us;          /**< what the worker spent on the pass, in microseconds */
} ttzk_pool_trace;

/** Waits for the pass submitted to `card` and describes its trace. An error of the pass (a run the device refuses) is returned here. */
TTZK_API ttzk_status ttzk_pool_wait(ttzk_pool* pool, uint32_t card, ttzk_pool_trace* out_trace);

#ifdef __cplusplus
}
#endif

#endif /* TT_ZKML_H */
