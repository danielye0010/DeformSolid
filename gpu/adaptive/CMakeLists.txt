find_package(OpenMP REQUIRED COMPONENTS CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
add_library(e4 SHARED experiment.cpp qualify.cu)
target_link_libraries(e4 PRIVATE deform_cuda e1_cpu OpenMP::OpenMP_CXX)
target_compile_options(e4 PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off;-fno-fast-math>"
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true;-Xcompiler=-ffp-contract=off,-fno-fast-math>")
