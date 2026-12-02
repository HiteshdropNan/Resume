cmake_minimum_required(VERSION 3.20)
project(quant_cpp_engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(QUANT_CPP_BUILD_TESTS "Build pure C++20 unit tests" ON)
option(QUANT_CPP_BUILD_BENCHMARKS "Build pure C++20 microbenchmarks" ON)
option(QUANT_CPP_BUILD_PYTHON "Build nanobind Python bindings" ON)
option(QUANT_CPP_ENABLE_AVX2 "Enable AVX2/FMA vectorization flags on x86_64" ON)

add_library(quant_cpp_core STATIC
    core/src/order_book.cpp
    core/src/risk_gate.cpp
    core/src/bsm.cpp
    core/src/heston_mc.cpp
    core/src/sobol.cpp
    core/src/optimal_hedging.cpp
    core/src/cds_copula.cpp
)
target_include_directories(quant_cpp_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/core/include
)
target_compile_features(quant_cpp_core PUBLIC cxx_std_20)

function(quant_apply_strict_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /WX)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
endfunction()

quant_apply_strict_warnings(quant_cpp_core)
if(MSVC)
    target_compile_options(quant_cpp_core PRIVATE /O2)
    if(QUANT_CPP_ENABLE_AVX2)
        target_compile_options(quant_cpp_core PRIVATE /arch:AVX2)
    endif()
else()
    if(QUANT_CPP_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        target_compile_options(quant_cpp_core PRIVATE -mavx2 -mfma)
    endif()
endif()

if(QUANT_CPP_BUILD_TESTS)
    enable_testing()

    add_executable(test_lob_risk tests/test_lob_risk.cpp)
    target_link_libraries(test_lob_risk PRIVATE quant_cpp_core)
    quant_apply_strict_warnings(test_lob_risk)
    if(MINGW)
        target_link_options(test_lob_risk PRIVATE -static)
    endif()
    add_test(NAME lob_risk_unit_tests COMMAND test_lob_risk)

    add_executable(test_mc_pricer tests/test_mc_pricer.cpp)
    target_link_libraries(test_mc_pricer PRIVATE quant_cpp_core)
    quant_apply_strict_warnings(test_mc_pricer)
    if(MINGW)
        target_link_options(test_mc_pricer PRIVATE -static)
    endif()
    add_test(NAME mc_pricer_unit_tests COMMAND test_mc_pricer)

    add_executable(test_cr_dh tests/test_cr_dh.cpp)
    target_link_libraries(test_cr_dh PRIVATE quant_cpp_core)
    quant_apply_strict_warnings(test_cr_dh)
    if(MINGW)
        target_link_options(test_cr_dh PRIVATE -static)
    endif()
    add_test(NAME cr_dh_unit_tests COMMAND test_cr_dh)
endif()

if(QUANT_CPP_BUILD_BENCHMARKS)
    add_executable(bench_lob_risk benchmarks/bench_lob_risk.cpp)
    target_link_libraries(bench_lob_risk PRIVATE quant_cpp_core)
    quant_apply_strict_warnings(bench_lob_risk)
    if(MINGW)
        target_link_options(bench_lob_risk PRIVATE -static)
    endif()

    add_executable(bench_mc_pricer benchmarks/bench_mc_pricer.cpp)
    target_link_libraries(bench_mc_pricer PRIVATE quant_cpp_core)
    quant_apply_strict_warnings(bench_mc_pricer)
    if(MINGW)
        target_link_options(bench_mc_pricer PRIVATE -static)
    endif()

    add_executable(bench_cr_dh benchmarks/bench_cr_dh.cpp)
    target_link_libraries(bench_cr_dh PRIVATE quant_cpp_core)
    quant_apply_strict_warnings(bench_cr_dh)
    if(MINGW)
        target_link_options(bench_cr_dh PRIVATE -static)
    endif()
endif()

if(QUANT_CPP_BUILD_PYTHON)
    find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_ROOT
    )
    list(APPEND CMAKE_PREFIX_PATH "${nanobind_ROOT}")
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_quant_cpp NB_STATIC bindings/module.cpp)
    target_link_libraries(_quant_cpp PRIVATE quant_cpp_core)
    if(MINGW)
        # Bundle MinGW C++/winpthread runtime statically so .pyd imports cleanly under stock Windows CPython.
        target_link_options(_quant_cpp PRIVATE -static)
    endif()
    install(TARGETS _quant_cpp LIBRARY DESTINATION quant_cpp)
endif()
