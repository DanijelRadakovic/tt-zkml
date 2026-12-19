# tt-core
The C++ core of tt-zkml: the kernels for executing quantized networks on Tenstorrent hardware, the device operations and planner, and the
public C++ API (`src/api/`: `zkml::Device`, `zkml::Model`, `zkml::Trace`, umbrella header `api/tt_zkml.hpp`). The C ABI for Rust is the
`tt-abi/` project of the repository root. All commands in this file and in the benchmark READMEs run from this directory (`tt-core/`); see the
README of the repository root for the whole layout.


## Setup

```bash
git clone tt-metal ...
export TT_METAL_HOME=$(pwd)/tt-metal

# PUT THIS into the script bin/setup.sh
cd $TT_METAL_HOME
git submodule update --init --recursive
# TODO add steps for configuring TT_METAL 
./build_metal.sh -c --release --build-all
# for developent:
./build_metal.sh -c -e --enable-fake-kernels-target --release --build-all
```


## Host execution

```bash
rm -rf build
cmake --preset default
cmake --build .build/default
./build/zkml_quant
```

## Running Tets

```bash
ctest --test-dir .build/default --output-on-failure
```

## The tables of the activations

`src/common/activation_tables.hpp` and `activation_tables_wide.hpp` (the lookup tables of sigmoid, tanh, swish, gelu and of exp for
the softmax, for 7-bit and 10-bit activations) are generated and committed. To write them again:

```bash
bin/gen_activation_tables.sh      # builds bin/gen_activation_tables (C++) in its own directory and runs it: about 35 s
```

The generator is a small project of its own (`bin/gen_activation_tables/`: it needs neither tt-metal nor a card): MPFR computes the
entries with 1400 bits, and the layout of the three headers (`activation_tables.hpp`, `activation_tables_wide.hpp`, and
`activation_tables_exp.hpp` for the activation exp) is in inja templates (`templates/*.inja`; inja is fetched by CMake). It needs
`libmpfr-dev`. It writes the C++ headers only: the circuit's copy of the tables in Rust has its own generator, `tt-zkml/bin/gen-act-tables`,
and a test of the Rust crate (`tests/r11_tables.rs`) compares the two results entry for entry.

## API documentation

The doc comments in `src/` are turned into HTML by Doxygen (Graphviz adds the include graphs):

```bash
cmake --build .build/default --target docs
xdg-open .build/default/docs/html/index.html
```

The `docs` target exists only when `doxygen` is installed. 


## Debuging

```bash
TT_METAL_DPRINT_CORES=0,0 \
TT_METAL_DPRINT_ONE_FILE_PER_RISC=1 \
.build/default/zkml_pot_quant_per_tensor 8
```
