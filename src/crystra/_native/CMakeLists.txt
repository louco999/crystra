cmake_minimum_required(VERSION 3.20)
project(crystra_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(CRYSTRA_ENABLE_AVX2 "Enable AVX2 instructions on x86_64 hosts" ON)
option(CRYSTRA_ENABLE_OPENMP "Enable OpenMP multi-threading when available" ON)

find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)
find_package(Eigen3 REQUIRED)

if(CRYSTRA_ENABLE_OPENMP)
    if(APPLE)
        foreach(_omp_prefix "/opt/homebrew/opt/libomp" "/usr/local/opt/libomp")
            if(EXISTS "${_omp_prefix}/include/omp.h")
                list(PREPEND CMAKE_PREFIX_PATH "${_omp_prefix}")
                set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp -I${_omp_prefix}/include")
                set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${_omp_prefix}/include")
                set(OpenMP_C_LIB_NAMES "omp")
                set(OpenMP_CXX_LIB_NAMES "omp")
                set(OpenMP_omp_LIBRARY "${_omp_prefix}/lib/libomp.dylib")
                break()
            endif()
        endforeach()
    endif()
    find_package(OpenMP)
endif()

nanobind_add_module(
    _core
    NB_STATIC
    NOMINSIZE
    src/module.cpp
    src/physics_kernels.cpp
    src/domain_kernels.cpp
    src/vm.cpp
    src/jacobian.cpp
    src/lm_solver.cpp
)

target_compile_features(_core PRIVATE cxx_std_20)
target_include_directories(_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(_core PRIVATE Eigen3::Eigen)

if(OpenMP_CXX_FOUND)
    target_link_libraries(_core PRIVATE OpenMP::OpenMP_CXX)
else()
    message(STATUS "OpenMP not found — building Crystra native core in single-threaded mode.")
endif()

set(_is_x86 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$")
    set(_is_x86 TRUE)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(_core PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:Release>:-fno-math-errno>
        -ffp-contract=off
        -Wall
        -Wextra
        -Wno-unused-parameter
    )
    if(CRYSTRA_ENABLE_AVX2 AND _is_x86)
        target_compile_options(_core PRIVATE $<$<CONFIG:Release>:-mavx2>)
    endif()
elseif(MSVC)
    target_compile_options(_core PRIVATE
        $<$<CONFIG:Release>:/O2>
        /fp:precise
    )
endif()
