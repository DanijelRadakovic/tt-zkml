# The generator of src/common/activation_tables.hpp and activation_tables_wide.hpp. A project of its own: it needs neither tt-metal
# nor a card, and the library does not need it (the headers it writes are committed). Run it with ../gen_activation_tables.sh.
#   MPFR (and GMP)   the arithmetic: 1400 bits                       (Debian/Ubuntu: libmpfr-dev)
#   inja             the templates of the two headers (templates/)   (fetched here, with the JSON library it uses)
cmake_minimum_required(VERSION 3.22)
project(zkml_gen_activation_tables LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)
set(INJA_USE_EMBEDDED_JSON ON CACHE BOOL "" FORCE)
set(INJA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)
set(INJA_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(inja GIT_REPOSITORY https://github.com/pantor/inja.git GIT_TAG v3.4.0 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(inja)

find_library(MPFR_LIBRARY mpfr REQUIRED)
find_library(GMP_LIBRARY gmp REQUIRED)
find_path(MPFR_INCLUDE_DIR mpfr.h REQUIRED)

add_executable(gen_activation_tables main.cpp)
target_include_directories(gen_activation_tables PRIVATE ${MPFR_INCLUDE_DIR})
target_link_libraries(gen_activation_tables PRIVATE pantor::inja ${MPFR_LIBRARY} ${GMP_LIBRARY})
target_compile_definitions(
    gen_activation_tables
    PRIVATE GEN_TEMPLATES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/templates" GEN_OUTPUT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../src/common")
