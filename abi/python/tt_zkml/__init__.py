# SPDX-FileCopyrightText: © 2026 Danijel Radakovic
#
# SPDX-License-Identifier: MIT
"""Python bindings of tt-zkml: a thin layer over the C ABI (abi/include/tt_zkml/tt_zkml.h) with ctypes.

    import tt_zkml
    with tt_zkml.Device(0) as dev:
        model = tt_zkml.Model(dev, [tt_zkml.Layer(64, 128, relu=True), tt_zkml.Layer(128, 32)], dtype="bf16")
        model.load_parameters([w0, w1])           # flat sequences of floats, [in, out] row-major
        trace = model.forward(x, batch=32)         # x: [batch, in] row-major
        trace.output, trace.acc(0), trace.scaler_x ...

The shared library is found through the environment variable TT_ZKML_ABI_LIB (the file) or, in a development checkout, in abi/.build/default/lib. Its
dependencies (the tt-metal libraries) must be loadable: put <TT_METAL_HOME>/build/lib on LD_LIBRARY_PATH if the library has no RPATH to it.

Threads: the device context of tt-metal is thread-affine: open the Device, create and run the Models and close everything on ONE thread, before the
process exits (use the `with` blocks).
"""
import ctypes
import math
import os
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

ABI_VERSION = 2
#: `ttzk_layer_options.skip_from` of a layer without a skip connection
NO_SKIP = -2

TTZK_OK, TTZK_ERR_INVALID_ARGUMENT, TTZK_ERR_DEVICE, TTZK_ERR_INTERNAL = 0, 1, 2, 3
_DTYPES = {"f32": 0, "float32": 0, "bf16": 1, "bfloat16": 1}


class TtZkmlError(RuntimeError):
    """A call into the library failed; the message is `ttzk_last_error()`."""

    def __init__(self, status, message):
        super().__init__(f"{message} (status {status})")
        self.status = status


class _Layer(ctypes.Structure):
    _fields_ = [("in_features", ctypes.c_uint32), ("out_features", ctypes.c_uint32), ("activation", ctypes.c_uint32), ("leaky_slope", ctypes.c_float)]


class _LayerOptions(ctypes.Structure):
    _fields_ = [("bias", ctypes.c_uint32), ("skip_from", ctypes.c_int32)]


class _TraceInfo(ctypes.Structure):
    _fields_ = [
        ("batch", ctypes.c_uint32),
        ("in_features", ctypes.c_uint32),
        ("layers", ctypes.c_uint32),
        ("scaler_x", ctypes.c_float),
        ("output_exponent", ctypes.c_int32),
    ]


class _TraceLayer(ctypes.Structure):
    _fields_ = [
        ("out_features", ctypes.c_uint32),
        ("scaler_w", ctypes.c_float),
        ("scaler_out", ctypes.c_float),
        ("acc", ctypes.POINTER(ctypes.c_uint32)),
        ("acc_len", ctypes.c_size_t),
    ]


def _find_library():
    env = os.environ.get("TT_ZKML_ABI_LIB")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    # <repo>/abi/python/tt_zkml/__init__.py: the abi project's own build, else the repository root build
    for base in (here.parents[2],):
        p = base / ".build" / "default" / "lib" / "libtt_zkml_abi.so"
        if p.exists():
            return p
    raise FileNotFoundError("libtt_zkml_abi.so not found: build abi/ (cmake --preset default && cmake --build .build/default) or set TT_ZKML_ABI_LIB")


def _load():
    lib = ctypes.CDLL(str(_find_library()))
    P = ctypes.POINTER
    lib.ttzk_abi_version.restype = ctypes.c_uint32
    lib.ttzk_version.restype = ctypes.c_char_p
    lib.ttzk_last_error.restype = ctypes.c_char_p
    lib.ttzk_num_devices.argtypes = [P(ctypes.c_uint32)]
    lib.ttzk_pot_k.argtypes = [ctypes.c_float, ctypes.c_uint32, P(ctypes.c_int32)]
    lib.ttzk_device_open.argtypes = [ctypes.c_uint32, P(ctypes.c_void_p)]
    lib.ttzk_device_close.argtypes = [ctypes.c_void_p]
    lib.ttzk_device_close.restype = None
    lib.ttzk_model_create.argtypes = [ctypes.c_void_p, P(_Layer), ctypes.c_size_t, ctypes.c_int, P(ctypes.c_void_p)]
    lib.ttzk_model_destroy.argtypes = [ctypes.c_void_p]
    lib.ttzk_model_destroy.restype = None
    lib.ttzk_model_load_parameters.argtypes = [ctypes.c_void_p, P(ctypes.c_float), ctypes.c_size_t]
    lib.ttzk_model_forward.argtypes = [ctypes.c_void_p, P(ctypes.c_float), ctypes.c_size_t, ctypes.c_uint32, P(ctypes.c_void_p)]
    lib.ttzk_trace_get_info.argtypes = [ctypes.c_void_p, P(_TraceInfo)]
    lib.ttzk_trace_get_layer.argtypes = [ctypes.c_void_p, ctypes.c_uint32, P(_TraceLayer)]
    lib.ttzk_trace_get_output.argtypes = [ctypes.c_void_p, P(P(ctypes.c_uint8)), P(ctypes.c_size_t)]
    lib.ttzk_model_create_ex.argtypes = [ctypes.c_void_p, P(_Layer), ctypes.c_size_t, ctypes.c_int, ctypes.c_uint32, P(ctypes.c_void_p)]
    lib.ttzk_model_create_with.argtypes = [
        ctypes.c_void_p, P(_Layer), P(_LayerOptions), ctypes.c_size_t, ctypes.c_int, ctypes.c_uint32, P(ctypes.c_void_p)]
    lib.ttzk_trace_get_activation_bits.argtypes = [ctypes.c_void_p, P(ctypes.c_uint32)]
    lib.ttzk_trace_get_output16.argtypes = [ctypes.c_void_p, P(P(ctypes.c_uint16)), P(ctypes.c_size_t)]
    lib.ttzk_trace_destroy.argtypes = [ctypes.c_void_p]
    lib.ttzk_trace_destroy.restype = None
    if lib.ttzk_abi_version() != ABI_VERSION:
        raise RuntimeError(f"ABI mismatch: the library has {lib.ttzk_abi_version()}, these bindings expect {ABI_VERSION}")
    return lib


_lib = _load()


def _check(status):
    if status != TTZK_OK:
        raise TtZkmlError(status, _lib.ttzk_last_error().decode())


def abi_version() -> int:
    return _lib.ttzk_abi_version()


def version() -> str:
    return _lib.ttzk_version().decode()


def num_devices() -> int:
    n = ctypes.c_uint32()
    _check(_lib.ttzk_num_devices(ctypes.byref(n)))
    return n.value


def pot_k(absmax: float, bits: int = 8) -> int:
    """The power-of-two quantization exponent: the largest k with absmax * 2^k <= 2^(bits - 1) - 1 (at most 127). `bits`: 8, 11 (the
    10-bit activations), 16 or 32."""
    k = ctypes.c_int32()
    _check(_lib.ttzk_pot_k(absmax, bits, ctypes.byref(k)))
    return k.value


def _floats(values: Sequence[float]) -> "array":
    return values if isinstance(values, array) and values.typecode == "f" else array("f", values)


def _ptr(a: "array"):
    addr, _ = a.buffer_info()
    return ctypes.cast(addr, ctypes.POINTER(ctypes.c_float))


#: The activations of a layer (`ttzk_activation`). "relu" is exact on the integer accumulator; "softmax" works on every row of the batch (at most
#: 1024 features; probabilities in units of 1/128, so anything below 1/256 is 0); the others are lookup tables on the requantized int8 output.
ACTIVATIONS = {"none": 0, "relu": 1, "sigmoid": 2, "tanh": 3, "swish": 4, "gelu": 5, "leaky_relu": 6, "softmax": 7}


@dataclass
class Layer:
    in_features: int
    out_features: int
    relu: bool = False  # shorthand for activation="relu"
    activation: str = "none"
    leaky_slope: float = 0.01  # the slope of "leaky_relu", in [0, 1]
    #: the layer has a bias of `out_features` values (`Model.load_parameters(weights, biases)`): y = activation(x @ W + b)
    bias: bool = False
    #: a skip connection: the index of the layer whose output is added before this layer's activation (-1: the input of the network);
    #: an earlier layer with as many output features. `relu(F(x) + x)` is a ReLU layer with it, `F(x) + x` one without activation.
    skip_from: Optional[int] = None

    def _activation_id(self) -> int:
        # `relu` is the third field: Layer(64, 64, "tanh") would otherwise set relu="tanh" (true) and mean a ReLU
        if not isinstance(self.relu, bool):
            raise TypeError("relu must be a bool; name the activation with activation=...")
        if not isinstance(self.activation, str) or self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}")
        if self.relu and self.activation not in ("none", "relu"):
            raise ValueError("relu=True cannot be combined with another activation")
        return ACTIVATIONS["relu"] if self.relu else ACTIVATIONS[self.activation]


@dataclass
class LayerTrace:
    out_features: int
    scaler_w: float
    scaler_out: float
    acc: list  # raw sign-magnitude bits, [batch, out_features] row-major (bit 31 = sign)

    def acc_values(self) -> list:
        """The accumulator as signed integers."""
        return [-(a & 0x7FFFFFFF) if a >> 31 else a for a in self.acc]


@dataclass
class Trace:
    """The execution trace of one forward pass, copied out of the library."""

    batch: int
    in_features: int
    scaler_x: float
    layers: list  # of LayerTrace
    output: bytes  # [batch, out_features of the last layer], sign-magnitude int8 (bit 7 = sign); empty with 10-bit activations
    output_exponent: int = 0  # an output value v stands for the real v * 2^-output_exponent
    activation_bits: int = 7  # the bits of magnitude of the activations: 7 or 10
    output16: tuple = ()  # with 10-bit activations: the output as sign-magnitude 16-bit values (bit 15 = sign, bits 0..9 = magnitude)

    def dequantized_output(self) -> list:
        """The output as floats: approximately what the unquantized network computes."""
        return [math.ldexp(v, -self.output_exponent) for v in self.output_values()]

    def acc(self, layer: int) -> list:
        return self.layers[layer].acc

    def output_values(self) -> list:
        """The output as signed integers (in [-127, 127], or [-1023, 1023] with 10-bit activations)."""
        if self.activation_bits == 10:
            return [-(h & 0x3FF) if h & 0x8000 else h & 0x3FF for h in self.output16]
        return [-(b & 0x7F) if b & 0x80 else b for b in self.output]


class Device:
    """An open device. Use as a context manager."""

    def __init__(self, device_id: int = 0):
        self._h = ctypes.c_void_p()
        _check(_lib.ttzk_device_open(device_id, ctypes.byref(self._h)))

    def close(self):
        if self._h:
            _lib.ttzk_device_close(self._h)
            self._h = ctypes.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


class Model:
    """A chain of quantized fully connected layers on a device."""

    def __init__(self, device: Device, layers: Sequence[Layer], dtype: str = "bf16", activation_bits: int = 7):
        """`activation_bits`: 7 (activations in [-127, 127]) or 10 ([-1023, 1023]: 8 times finer steps, which deep networks need, for more
        device memory; every activation is supported, sigmoid, tanh and softmax results are then in units of 1/1024; at most 2048 inputs per
        layer)."""
        self._h = None  # (so that a constructor that raises leaves an object that can be destroyed)
        if dtype not in _DTYPES:
            raise ValueError(f"dtype must be one of {sorted(_DTYPES)}")
        if activation_bits not in (7, 10):
            raise ValueError("activation_bits must be 7 or 10")
        self._layers = list(layers)
        arr = (_Layer * len(self._layers))(*[_Layer(l.in_features, l.out_features, l._activation_id(), l.leaky_slope) for l in self._layers])
        self._h = ctypes.c_void_p()
        self._device = device  # keeps the device alive
        opts = (_LayerOptions * len(self._layers))(
            *[_LayerOptions(1 if l.bias else 0, NO_SKIP if l.skip_from is None else int(l.skip_from)) for l in self._layers])
        _check(_lib.ttzk_model_create_with(device._h, arr, opts, len(self._layers), _DTYPES[dtype], activation_bits, ctypes.byref(self._h)))

    def load_parameters(self, weights: Sequence[Sequence[float]], biases: Optional[Sequence[Optional[Sequence[float]]]] = None):
        """`weights[l]`: the W of layer l, [in, out] row-major. `biases[l]`: the bias of layer l (`out_features` values) if the layer has
        one (`Layer(bias=True)`), None or empty otherwise; `biases` may be left out if no layer has one."""
        if len(weights) != len(self._layers):
            raise ValueError(f"{len(weights)} weight tensors for {len(self._layers)} layers")
        if biases is not None and len(biases) != len(self._layers):
            raise ValueError(f"{len(biases)} biases for {len(self._layers)} layers")
        flat = array("f")
        for l, w in enumerate(weights):
            flat.extend(_floats(w))
            b = biases[l] if biases is not None and biases[l] is not None else ()
            if len(b) != (self._layers[l].out_features if self._layers[l].bias else 0):
                raise ValueError(f"layer {l}: " + (f"a bias of {self._layers[l].out_features} values is needed" if self._layers[l].bias else "the layer has no bias"))
            flat.extend(_floats(b))
        _check(_lib.ttzk_model_load_parameters(self._h, _ptr(flat), len(flat)))

    def forward(self, x: Sequence[float], batch: int) -> Trace:
        xs = _floats(x)
        t = ctypes.c_void_p()
        _check(_lib.ttzk_model_forward(self._h, _ptr(xs), len(xs), batch, ctypes.byref(t)))
        try:
            info = _TraceInfo()
            _check(_lib.ttzk_trace_get_info(t, ctypes.byref(info)))
            layers = []
            for l in range(info.layers):
                v = _TraceLayer()
                _check(_lib.ttzk_trace_get_layer(t, l, ctypes.byref(v)))
                layers.append(LayerTrace(v.out_features, v.scaler_w, v.scaler_out, list(v.acc[: v.acc_len])))
            data = ctypes.POINTER(ctypes.c_uint8)()
            n = ctypes.c_size_t()
            _check(_lib.ttzk_trace_get_output(t, ctypes.byref(data), ctypes.byref(n)))
            bits = ctypes.c_uint32()
            _check(_lib.ttzk_trace_get_activation_bits(t, ctypes.byref(bits)))
            data16 = ctypes.POINTER(ctypes.c_uint16)()
            n16 = ctypes.c_size_t()
            _check(_lib.ttzk_trace_get_output16(t, ctypes.byref(data16), ctypes.byref(n16)))
            return Trace(
                info.batch, info.in_features, info.scaler_x, layers, bytes(data[: n.value]), info.output_exponent, bits.value, tuple(data16[: n16.value])
            )
        finally:
            _lib.ttzk_trace_destroy(t)

    def destroy(self):
        if self._h:
            _lib.ttzk_model_destroy(self._h)
            self._h = ctypes.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.destroy()

    def __del__(self):
        self.destroy()
