cmake_minimum_required(VERSION 3.22...4.2)

project(tt_zkml_core VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(TtMetal)  # TT_METAL_HOME, TT::Metalium, TTNN::TTNN, GTest

# Editor setup: generate .clangd from .clangd.in with this machine's absolute paths. 
# Kernels need -I<repo>/src, which clangd cannot take as a relative path (see .clangd.in).
if(PROJECT_IS_TOP_LEVEL)
    set(ZKML_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/.clangd.in ${CMAKE_CURRENT_SOURCE_DIR}/.clangd @ONLY)
endif()

# Device operations. Kernels are JIT-compiled by tt-metal at runtime from their source files;
# the factories locate them relative to their own __FILE__ (see src/common/kernel_path.hpp).
add_library(
    zkml_ops
    src/device/operations/pot_quantization/per_tensor/pot_quantize/pot_quantize_per_tensor.cpp
    src/device/operations/pot_quantization/per_tensor/pot_quantize/device/pot_quantize_per_tensor_device_operation.cpp
    src/device/operations/pot_quantization/per_tensor/pot_quantize/device/pot_quantize_per_tensor_program_factory.cpp
    src/device/operations/pot_quantization/per_tensor/pot_quantize_m31/pot_quant_m31.cpp
    src/device/operations/pot_quantization/per_tensor/pot_quantize_m31/device/pot_quant_m31_device_operation.cpp
    src/device/operations/pot_quantization/per_tensor/pot_quantize_m31/device/pot_quant_m31_program_factory.cpp
    src/device/operations/layer_execution/execute_layer.cpp
    src/device/operations/layer_execution/device/execute_layer_device_operation.cpp
    src/device/operations/layer_execution/device/execute_layer_program_factory.cpp
    src/device/operations/network_execution/execute_network.cpp
    src/device/operations/network_execution/device/execute_network_device_operation.cpp
    src/device/operations/network_execution/device/execute_network_single_core_program.cpp
    src/device/operations/network_execution/device/execute_network_multi_core_program.cpp
    src/device/operations/conv_network_execution/execute_conv_network.cpp
    src/device/operations/conv_network_execution/device/execute_conv_network_device_operation.cpp
    src/device/operations/conv_view_execution/execute_conv_view.cpp
    src/device/operations/conv_view_execution/device/execute_conv_view_device_operation.cpp
)
target_include_directories(zkml_ops PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_ops PUBLIC TTNN::TTNN)

# The public C++ API (src/api): zkml::Device, zkml::Model, zkml::Trace on top of the operations. The C ABI of the repository's tt-abi/ project wraps it.
add_library(zkml_api STATIC src/api/model.cpp src/api/card_pool.cpp src/api/conv_model.cpp)
add_library(tt_zkml::core ALIAS zkml_api)
target_link_libraries(zkml_api PUBLIC zkml_ops)
target_compile_definitions(zkml_api PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# The worker process of zkml::CardPool (one per card; api/card_pool.hpp). The library starts the one built here unless
# $ZKML_CARD_WORKER names another.
add_executable(zkml_card_worker src/api/card_worker.cpp)
target_link_libraries(zkml_card_worker PRIVATE zkml_api)
set_target_properties(zkml_card_worker PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_definitions(zkml_api PRIVATE ZKML_CARD_WORKER_PATH="${CMAKE_CURRENT_BINARY_DIR}/zkml_card_worker")

# Tests (GoogleTest; every one needs a Tenstorrent device).
# tt-metal builds GoogleTest but installs no CMake config for it, so use its build products directly.
enable_testing()

# zkml_add_test(<name> <source> <libs...>): one gtest binary, run as a single ctest test. Run the binary
# directly with --gtest_filter to pick cases. Not gtest_discover_tests, which would run it at build time.
function(zkml_add_test name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE ${ARGN} GTest::gtest_main)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp)
    # Default value for TT_METAL_RUNTIME_ROOT when the binary is run directly
    target_compile_definitions(${name} PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES ENVIRONMENT "TT_METAL_RUNTIME_ROOT=${TT_METAL_HOME}")
endfunction()

zkml_add_test(test_pot_quantize_per_tensor tests/cpp/operations/pot_quantization/test_pot_quantize_per_tensor.cpp zkml_ops)
# check_if_cbs_can_fit_in_l1 on its own; deliberately not part of the op tests
zkml_add_test(test_pot_quant_m31 tests/cpp/operations/pot_quantization/test_pot_quant_m31.cpp zkml_ops)
zkml_add_test(test_execute_layer tests/cpp/operations/layer_execution/test_execute_layer.cpp zkml_ops)
zkml_add_test(test_model_api tests/cpp/api/test_model_api.cpp zkml_api)
zkml_add_test(test_card_pool tests/cpp/api/test_card_pool.cpp zkml_api)
zkml_add_test(test_execute_network tests/cpp/operations/network_execution/test_execute_network.cpp zkml_ops)
zkml_add_test(test_sequential tests/cpp/nn/test_sequential.cpp zkml_ops)
zkml_add_test(test_l1_check tests/cpp/common/test_l1_check.cpp TT::Metalium)

# Does keeping the tensor in L1 between the two passes help? Profiler-based bench; see
# benchmarks/quant_tensor_fit_in_l1_bench/README.md
add_executable(zkml_quant_l1_bench benchmarks/quant_tensor_fit_in_l1_bench/bench.cpp)
target_include_directories(zkml_quant_l1_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_quant_l1_bench PRIVATE TT::Metalium)
target_compile_definitions(zkml_quant_l1_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# SFPU against FPU multiply in pot_quantize_per_tensor: cycles, wall time, power. See
# Wall-clock benchmark of the execution-trace operations (pot_quant_m31); see benchmarks/quant_tensor_trace_bench/
add_executable(zkml_quant_trace_bench benchmarks/quant_tensor_trace_bench/bench.cpp)
target_link_libraries(zkml_quant_trace_bench PRIVATE zkml_ops)
target_compile_definitions(zkml_quant_trace_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# benchmarks/quant_tensor_fpu_vs_sfpu/README.md
add_executable(zkml_quant_fpu_vs_sfpu_bench benchmarks/quant_tensor_fpu_vs_sfpu/bench.cpp)
target_include_directories(
    zkml_quant_fpu_vs_sfpu_bench
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp
)
target_link_libraries(zkml_quant_fpu_vs_sfpu_bench PRIVATE TT::Metalium)
target_compile_definitions(zkml_quant_fpu_vs_sfpu_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# Probe for the FPU primitives (max pool, mul_tiles) used to explain the benchmark above; see
# benchmarks/quant_tensor_fpu_vs_sfpu/probe/
add_executable(zkml_fpu_probe benchmarks/quant_tensor_fpu_vs_sfpu/probe/probe.cpp)
target_include_directories(zkml_fpu_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_fpu_probe PRIVATE TT::Metalium)
target_compile_definitions(zkml_fpu_probe PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# int8 against bf16 matmul on the FPU (throughput and exactness); see benchmarks/fpu_int8_vs_bf16/README.md
add_executable(zkml_fpu_int8_vs_bf16_bench benchmarks/fpu_int8_vs_bf16/bench.cpp)
target_include_directories(zkml_fpu_int8_vs_bf16_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_fpu_int8_vs_bf16_bench PRIVATE TT::Metalium)
target_compile_definitions(zkml_fpu_int8_vs_bf16_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# Two's complement against sign-magnitude int8 output of the SFPU quantizer: cycles and time; see
# benchmarks/sign_mag_fpu_compatibillity/README.md
add_executable(zkml_sign_mag_fpu_compat_bench benchmarks/sign_mag_fpu_compatibillity/bench.cpp)
target_include_directories(zkml_sign_mag_fpu_compat_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_sign_mag_fpu_compat_bench PRIVATE TT::Metalium)
target_compile_definitions(zkml_sign_mag_fpu_compat_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# Cycles and wall time of execute_layer; see benchmarks/execute_layer/README.md
add_executable(zkml_execute_layer_bench benchmarks/execute_layer/bench.cpp)
target_link_libraries(zkml_execute_layer_bench PRIVATE zkml_ops)
target_compile_definitions(zkml_execute_layer_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# Two's-complement against sign-magnitude accumulator of execute_layer; see benchmarks/execute_layer_2s_vs_sm_acc/README.md
add_executable(zkml_execute_layer_2s_vs_sm_acc_bench benchmarks/execute_layer_2s_vs_sm_acc/bench.cpp)
target_include_directories(zkml_execute_layer_2s_vs_sm_acc_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_execute_layer_2s_vs_sm_acc_bench PRIVATE TT::Metalium)
target_compile_definitions(zkml_execute_layer_2s_vs_sm_acc_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# NoC / DRAM microbenchmark (latency per bank and per core distance, bandwidth); see benchmarks/noc_bench/
add_executable(zkml_noc_bench benchmarks/noc_bench/noc_bench.cpp)
target_include_directories(zkml_noc_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_noc_bench PRIVATE TT::Metalium)
target_compile_definitions(zkml_noc_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# Stress test: may the source of a NoC write be overwritten after noc_async_writes_flushed()? See benchmarks/noc_flush_stress/
add_executable(zkml_noc_flush_stress benchmarks/noc_flush_stress/stress.cpp)
target_include_directories(zkml_noc_flush_stress PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_noc_flush_stress PRIVATE TT::Metalium)
target_compile_definitions(zkml_noc_flush_stress PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# A network of identical quantized layers: CPU (1 and N threads) against the device; see benchmarks/nn_layers/README.md
find_package(Threads REQUIRED)
add_executable(zkml_nn_bench benchmarks/nn_layers/bench.cpp)
target_link_libraries(zkml_nn_bench PRIVATE zkml_ops Threads::Threads)
target_compile_options(zkml_nn_bench PRIVATE -O3 -march=native -fno-math-errno)
target_compile_definitions(zkml_nn_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# A chained network (execute_network) on the CPU and on the device; see benchmarks/nn_network/README.md
add_executable(zkml_nn_network_bench benchmarks/nn_network/bench.cpp)
target_link_libraries(zkml_nn_network_bench PRIVATE zkml_ops Threads::Threads)
target_compile_options(zkml_nn_network_bench PRIVATE -O3 -march=native -fno-math-errno)
target_compile_definitions(zkml_nn_network_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# The chained network on a CPU with hand-written SIMD on all threads, against the device; see benchmarks/nn_network_multicore/README.md
add_executable(zkml_nn_network_multicore_bench benchmarks/nn_network_multicore/bench.cpp)
target_link_libraries(zkml_nn_network_multicore_bench PRIVATE zkml_ops Threads::Threads)
target_compile_options(zkml_nn_network_multicore_bench PRIVATE -O3 -march=native -fno-math-errno)
target_compile_definitions(zkml_nn_network_multicore_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# Deep networks of any shape and activation: the best CPU setup of an AVX-512 VNNI machine against the device on the grid the operation
# chooses; see benchmarks/nn_network_deep/README.md. Only built where the compiler targets such a CPU (-march=native).
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS "-march=native")
check_cxx_source_compiles("
#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512VNNI__) || !defined(__AVX512VBMI__)
#error no
#endif
int main() { return 0; }" ZKML_HOST_HAS_AVX512_VNNI)
unset(CMAKE_REQUIRED_FLAGS)
if(ZKML_HOST_HAS_AVX512_VNNI)
    add_executable(zkml_nn_deep_bench benchmarks/nn_network_deep/bench.cpp)
    target_include_directories(zkml_nn_deep_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(zkml_nn_deep_bench PRIVATE zkml_ops Threads::Threads)
    target_compile_options(zkml_nn_deep_bench PRIVATE -O3 -march=native -fno-math-errno)
    target_compile_definitions(zkml_nn_deep_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")
endif()

# Placement of a grid of cores on the chip, with the kernels of execute_network; see benchmarks/nn_network_placement/bench.cpp
add_executable(zkml_nn_placement_bench benchmarks/nn_network_placement/bench.cpp)
target_include_directories(zkml_nn_placement_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_nn_placement_bench PRIVATE zkml_ops)
target_compile_definitions(zkml_nn_placement_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# The integer softmax on a baby RISC-V, three ways; see benchmarks/softmax_riscv/bench.cpp
add_executable(zkml_softmax_riscv_bench benchmarks/softmax_riscv/bench.cpp)
target_include_directories(zkml_softmax_riscv_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_softmax_riscv_bench PRIVATE TT::Metalium)
target_compile_definitions(zkml_softmax_riscv_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# The softmax on a grid: every core the complete rows (as built) against every core its slice ("option B"); see benchmarks/softmax_split/
add_executable(zkml_softmax_split_bench benchmarks/softmax_split/bench.cpp)
target_include_directories(zkml_softmax_split_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_softmax_split_bench PRIVATE TT::Metalium)
target_compile_definitions(zkml_softmax_split_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# The softmax inside the requantization sweep: pack RISC-V, the rows over the three TRISCs, the row maximum on the vector unit; see
# benchmarks/softmax_trisc/
add_executable(zkml_softmax_trisc_bench benchmarks/softmax_trisc/bench.cpp)
target_include_directories(zkml_softmax_trisc_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_softmax_trisc_bench PRIVATE TT::Metalium)
target_compile_definitions(zkml_softmax_trisc_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# Does the FPU multiply integers of more than 8 bits exactly? See benchmarks/fpu_int10/bench.cpp
add_executable(zkml_fpu_int10_bench benchmarks/fpu_int10/bench.cpp)
target_include_directories(zkml_fpu_int10_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_fpu_int10_bench PRIVATE TT::Metalium)
target_compile_definitions(zkml_fpu_int10_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# One layer with 10-bit activations made, multiplied and requantized on the device; see benchmarks/act10_layer/bench.cpp
add_executable(zkml_act10_layer_bench benchmarks/act10_layer/bench.cpp)
target_include_directories(zkml_act10_layer_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_act10_layer_bench PRIVATE TT::Metalium)
target_compile_definitions(zkml_act10_layer_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# Can a convolution read its windows in place (unpacker 1 in tileize mode)? see benchmarks/conv_view/bench.cpp
add_executable(zkml_conv_view_bench benchmarks/conv_view/bench.cpp)
target_include_directories(zkml_conv_view_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_conv_view_bench PRIVATE TT::Metalium)
target_compile_definitions(zkml_conv_view_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")
# ... and how that scales over a grid of cores (rows x columns of a layer): benchmarks/conv_view/grid.cpp
add_executable(zkml_conv_view_grid_bench benchmarks/conv_view/grid.cpp)
target_include_directories(zkml_conv_view_grid_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_conv_view_grid_bench PRIVATE TT::Metalium)
target_compile_definitions(zkml_conv_view_grid_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# How fast does the host get a DRAM buffer (the accumulators of a pass)? plain against pinned memory: benchmarks/device_read/bench.cpp
add_executable(zkml_device_read_bench benchmarks/device_read/bench.cpp)
target_link_libraries(zkml_device_read_bench PRIVATE TT::Metalium)

# Can the FPU's int8 matmul accumulate on a preloaded accumulator tile (for bias and skip connections)? see benchmarks/acc_init/bench.cpp
add_executable(zkml_acc_init_bench benchmarks/acc_init/bench.cpp)
target_include_directories(zkml_acc_init_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zkml_acc_init_bench PRIVATE TT::Metalium)
target_compile_definitions(zkml_acc_init_bench PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")

# Several cards: what the machine has (benchmarks/multi_card/)
add_executable(zkml_cards_probe benchmarks/multi_card/probe.cpp)
target_link_libraries(zkml_cards_probe PRIVATE TT::Metalium)
target_compile_definitions(zkml_cards_probe PRIVATE ZKML_TT_METAL_HOME="${TT_METAL_HOME}")
add_executable(zkml_cards_bench benchmarks/multi_card/bench.cpp)
target_link_libraries(zkml_cards_bench PRIVATE zkml_api)
add_executable(zkml_cards_pool_bench benchmarks/multi_card/pool_bench.cpp)
target_link_libraries(zkml_cards_pool_bench PRIVATE zkml_api)

# API documentation from the Doxygen comments in src/: `cmake --build .build/default --target docs`,
# output in <build dir>/docs/html/index.html. Optional: the target exists only if Doxygen is installed.
# Graphviz (dot) adds include and call graphs when it is installed.
find_package(Doxygen OPTIONAL_COMPONENTS dot)
if(DOXYGEN_FOUND)
    set(DOXYGEN_PROJECT_NAME "tt-zkml")
    set(DOXYGEN_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/docs")
    set(DOXYGEN_RECURSIVE YES)
    set(DOXYGEN_FILE_PATTERNS *.hpp *.cpp *.md)
    set(DOXYGEN_USE_MDFILE_AS_MAINPAGE "${CMAKE_CURRENT_SOURCE_DIR}/README.md")
    set(DOXYGEN_STRIP_FROM_PATH "${CMAKE_CURRENT_SOURCE_DIR}")
    set(DOXYGEN_EXTRACT_ALL YES)  # also list entities that have no doc comment yet
    set(DOXYGEN_JAVADOC_AUTOBRIEF YES)
    set(DOXYGEN_SOURCE_BROWSER YES)
    set(DOXYGEN_GENERATE_LATEX NO)
    set(DOXYGEN_QUIET YES)
    set(DOXYGEN_WARN_IF_UNDOCUMENTED NO)
    if(DOXYGEN_DOT_FOUND)
        set(DOXYGEN_HAVE_DOT YES)
    endif()
    doxygen_add_docs(
        docs
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/README.md
        COMMENT "Generating API documentation with Doxygen"
    )
endif()

# Formatting with the repo's .clang-format: `cmake --build .build/default --target format` rewrites every tracked
# C++ file in place, `--target format-check` only reports (non-zero exit if a file would change).
# Optional: the targets exist only if clang-format is installed.
find_program(CLANG_FORMAT_EXE NAMES clang-format-20 clang-format)
if(CLANG_FORMAT_EXE)
    set(ZKML_FORMAT_FILES "git ls-files -z '*.cpp' '*.hpp' '*.h' '*.cc'")
    add_custom_target(
        format
        COMMAND sh -c "${ZKML_FORMAT_FILES} | xargs -0 ${CLANG_FORMAT_EXE} -i"
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Formatting C++ sources with clang-format"
        VERBATIM
    )
    add_custom_target(
        format-check
        COMMAND sh -c "${ZKML_FORMAT_FILES} | xargs -0 ${CLANG_FORMAT_EXE} --dry-run -Werror"
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Checking C++ formatting with clang-format"
        VERBATIM
    )
endif()
