cmake_minimum_required(VERSION 3.20)
project(vitlib_fast LANGUAGES CXX)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP)

pybind11_add_module(_native MODULE src/native/module.cpp)
target_compile_features(_native PRIVATE cxx_std_20)
target_compile_options(_native PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-O3;-march=native;-mtune=native;-fno-math-errno>
)
if(OpenMP_CXX_FOUND)
  target_link_libraries(_native PRIVATE OpenMP::OpenMP_CXX)
  target_compile_definitions(_native PRIVATE VITLIB_FAST_OPENMP=1)
endif()
set_target_properties(_native PROPERTIES INTERPROCEDURAL_OPTIMIZATION TRUE)
install(TARGETS _native LIBRARY DESTINATION vitlib_fast)
