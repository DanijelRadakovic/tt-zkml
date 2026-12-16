# abi: the C ABI of tt-zkml

`include/tt_zkml/tt_zkml.h` is the interface of the C++ core for the Rust crates (it exists for them: there are no other bindings). Rules: plain C types, opaque handles (`ttzk_device`,
`ttzk_model`, `ttzk_trace`) with explicit create / destroy, every call returns a `ttzk_status` and `ttzk_last_error()` says what failed, no C++
exception crosses the boundary, `TTZK_ABI_VERSION` changes only when an existing function changes.

```
ttzk_device_open / ttzk_device_close
ttzk_model_create(device, layers, n, dtype) / ttzk_model_load_parameters(model, weights) / ttzk_model_forward(model, x, batch) -> ttzk_trace
ttzk_trace_get_info / ttzk_trace_get_layer / ttzk_trace_get_output / ttzk_trace_destroy
ttzk_version, ttzk_abi_version, ttzk_num_devices, ttzk_pot_k
ttzk_pool_create(layers, options, n, dtype, activation_bits, device_ids, n_ids) / ttzk_pool_load_parameters / ttzk_pool_destroy
ttzk_pool_submit(pool, card, x, count, batch) / ttzk_pool_wait(pool, card) -> ttzk_pool_trace (views, until the next submit to the card)
```

A pool (`ttzk_pool_*`) runs independent batches on several cards at once, one worker process per card (`zkml::CardPool`). The process
that uses it must not have opened a device itself.

- `src/tt_zkml.cpp` implements it on top of the C++ API (`zkml::Device`, `zkml::Model`, `zkml::Trace` of `tt-core/src/api`) and builds
  `libtt_zkml_abi.so` (CMake target `tt_zkml_abi`, output `.build/default/lib/`).
- The Rust bindings are the crate `tt-zkml-sys` of the Rust workspace (`tt-zkml/lib/tt-zkml-sys`), declared by hand from this header; the library
  checks `ttzk_abi_version()` at start-up.
- `tests/test_abi.cpp`: the C ABI, including a forward pass compared bit for bit with a host reference.

Threads: tt-metal's device context is thread-affine. Open the device, create models, run and destroy them on one thread, before the process exits.
