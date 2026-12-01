cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures")
endif()
project(DeformSolidGPU LANGUAGES CXX CUDA)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
include(CTest)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

option(DEFORMSOLID_ADAPTIVE "Build the adaptive experiment and contour demo" ON)
add_subdirectory(native)
if(DEFORMSOLID_ADAPTIVE)
    add_subdirectory(adaptive)
    if(BUILD_TESTING)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c "import numpy, contourpy, matplotlib"
            RESULT_VARIABLE python_geometry_modules
            OUTPUT_QUIET ERROR_QUIET)
        if(python_geometry_modules EQUAL 0)
            add_test(NAME adaptive_parity
                COMMAND Python3::Interpreter -B "${PROJECT_SOURCE_DIR}/tests/smoke.py" "$<TARGET_FILE:e4>")
            set_tests_properties(adaptive_parity PROPERTIES
                ENVIRONMENT "OMP_WAIT_POLICY=PASSIVE;MPLBACKEND=Agg")
        else()
            message(STATUS "Install requirements.txt and rerun CMake to enable adaptive_parity")
        endif()
    endif()
endif()
