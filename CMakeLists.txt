cmake_minimum_required(VERSION 3.18)
project(singular VERSION 0.1.0 LANGUAGES C CXX)

set(SINGULAR_CUDA "AUTO" CACHE STRING "Build the CUDA GPU backend: ON, OFF or AUTO (if a CUDA compiler is found)")
set_property(CACHE SINGULAR_CUDA PROPERTY STRINGS ON OFF AUTO)
option(SINGULAR_WITH_HDF5 "Support .h5 / .h5ad files (needs the HDF5 C library)" ON)
option(SINGULAR_WITH_ZLIB "Read gzipped 10x files" ON)
option(SINGULAR_WITH_OPENMP "Multithreading with OpenMP" ON)
option(SINGULAR_WITH_BLAS "Use a system BLAS for CPU matrix products when found" OFF)
option(SINGULAR_NATIVE "Optimise for the build machine (-march=native)" ON)
option(SINGULAR_BUILD_TESTS "Build unit tests" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---------------------------------------------------------------- CUDA detection
set(SINGULAR_USE_CUDA OFF)
if(SINGULAR_CUDA STREQUAL "ON" OR SINGULAR_CUDA STREQUAL "AUTO")
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86 89 90)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(SINGULAR_USE_CUDA ON)
  elseif(SINGULAR_CUDA STREQUAL "ON")
    message(FATAL_ERROR "SINGULAR_CUDA=ON but no CUDA compiler was found")
  endif()
endif()

set(SINGULAR_SOURCES
  src/core/matrix.cpp
  src/core/dataset.cpp
  src/core/context.cpp
  src/linalg/gemm.cpp
  src/linalg/small.cpp
  src/backend_cpu.cpp
  src/preprocessing.cpp
  src/embedding.cpp
  src/cluster.cpp
  src/markers.cpp
  src/pipeline.cpp
  src/io/io_text.cpp
  src/io/io_h5.cpp
)
if(SINGULAR_USE_CUDA)
  list(APPEND SINGULAR_SOURCES cuda/backend_cuda.cu)
else()
  list(APPEND SINGULAR_SOURCES src/cuda_stub.cpp)
endif()

add_library(singular_lib STATIC ${SINGULAR_SOURCES})
set_target_properties(singular_lib PROPERTIES OUTPUT_NAME singular POSITION_INDEPENDENT_CODE ON)
target_include_directories(singular_lib PUBLIC include PRIVATE src)

if(MSVC)
  target_compile_options(singular_lib PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2>)
else()
  target_compile_options(singular_lib PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter -Wno-unknown-pragmas>)
  if(SINGULAR_NATIVE)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(-march=native HAS_MARCH_NATIVE)
    if(HAS_MARCH_NATIVE)
      target_compile_options(singular_lib PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
    endif()
  endif()
endif()

if(SINGULAR_WITH_OPENMP)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(singular_lib PUBLIC OpenMP::OpenMP_CXX)
    if(SINGULAR_USE_CUDA)
      target_compile_options(singular_lib PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>)
    endif()
  endif()
endif()

if(SINGULAR_WITH_HDF5)
  find_package(HDF5 COMPONENTS C)
  if(HDF5_FOUND)
    target_include_directories(singular_lib PRIVATE ${HDF5_INCLUDE_DIRS})
    target_link_libraries(singular_lib PUBLIC ${HDF5_C_LIBRARIES})
    target_compile_definitions(singular_lib PRIVATE SINGULAR_HAVE_HDF5 ${HDF5_DEFINITIONS})
  else()
    message(WARNING "HDF5 not found: .h5/.h5ad support disabled")
  endif()
endif()

if(SINGULAR_WITH_ZLIB)
  find_package(ZLIB)
  if(ZLIB_FOUND)
    target_link_libraries(singular_lib PUBLIC ZLIB::ZLIB)
    target_compile_definitions(singular_lib PRIVATE SINGULAR_HAVE_ZLIB)
  else()
    message(WARNING "zlib not found: gzipped 10x files must be decompressed first")
  endif()
endif()

if(SINGULAR_WITH_BLAS)
  find_package(BLAS)
  if(BLAS_FOUND)
    target_link_libraries(singular_lib PUBLIC ${BLAS_LIBRARIES})
    target_compile_definitions(singular_lib PRIVATE SINGULAR_HAVE_BLAS)
  endif()
endif()

if(SINGULAR_USE_CUDA)
  target_link_libraries(singular_lib PUBLIC CUDA::cudart CUDA::cublas)
  target_compile_definitions(singular_lib PUBLIC SINGULAR_HAVE_CUDA)
  target_compile_options(singular_lib PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda --expt-relaxed-constexpr -O3>)
  set_target_properties(singular_lib PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
endif()

add_executable(singular tools/singular_cli.cpp)
target_link_libraries(singular PRIVATE singular_lib)
target_include_directories(singular PRIVATE src)

if(SINGULAR_BUILD_TESTS)
  enable_testing()
  add_executable(singular_tests tests/test_main.cpp)
  target_link_libraries(singular_tests PRIVATE singular_lib)
  target_include_directories(singular_tests PRIVATE src)
  add_test(NAME unit COMMAND singular_tests)
endif()

include(GNUInstallDirs)
install(TARGETS singular RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

message(STATUS "SINGULAR: CUDA=${SINGULAR_USE_CUDA} HDF5=${HDF5_FOUND} zlib=${ZLIB_FOUND} OpenMP=${OpenMP_CXX_FOUND}")
