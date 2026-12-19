#!/usr/bin/env bash
# Writes src/common/activation_tables.hpp, activation_tables_wide.hpp and activation_tables_exp.hpp again (the lookup tables of the
# activations for the device).
# Builds the generator (bin/gen_activation_tables: C++, MPFR, inja) in a directory of its own and runs it. About two minutes.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
build="${GEN_BUILD_DIR:-$here/gen_activation_tables/.build}"
cmake -S "$here/gen_activation_tables" -B "$build" -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build "$build" --parallel > /dev/null
"$build/gen_activation_tables"
