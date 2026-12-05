cmake_minimum_required(VERSION 3.16)
project(aiomfac_cpp VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(AIOMFAC_BUILD_TESTS "Build the tests" ON)
option(AIOMFAC_BUILD_BENCH "Build the benchmark" ON)

# --- vendored MINPACK (cminpack subset: hybrd, lmdif) ----------------------------------------------------------
add_library(aiomfac_minpack STATIC
  third_party/cminpack/hybrd.c third_party/cminpack/dogleg.c third_party/cminpack/dpmpar.c
  third_party/cminpack/enorm.c third_party/cminpack/fdjac1.c third_party/cminpack/fdjac2.c
  third_party/cminpack/lmdif.c third_party/cminpack/lmpar.c third_party/cminpack/qform.c
  third_party/cminpack/qrfac.c third_party/cminpack/qrsolv.c third_party/cminpack/r1mpyq.c
  third_party/cminpack/r1updt.c)
target_include_directories(aiomfac_minpack PUBLIC third_party/cminpack)
target_compile_definitions(aiomfac_minpack PUBLIC CMINPACK_NO_DLL)
# no FMA contraction, so floating-point results follow the plain IEEE operations (as numpy/scipy builds do)
if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(aiomfac_minpack PRIVATE -ffp-contract=off)
endif()

# --- core library ---------------------------------------------------------------------------------------------
add_library(aiomfac
  src/params_data.cpp src/system.cpp src/terms.cpp src/composition.cpp src/dissociation.cpp src/model.cpp
  src/io.cpp src/c_api.cpp src/species_model.cpp)
target_include_directories(aiomfac PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(aiomfac PRIVATE aiomfac_minpack)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(aiomfac PRIVATE -Wall -Wextra -ffp-contract=off)
endif()

if(AIOMFAC_BUILD_TESTS)
  enable_testing()
  find_package(nlohmann_json 3 QUIET)
  if(NOT nlohmann_json_FOUND)
    include(FetchContent)
    FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
    FetchContent_MakeAvailable(json)
  endif()
  add_executable(aiomfac_tests tests/test_main.cpp)
  target_link_libraries(aiomfac_tests PRIVATE aiomfac nlohmann_json::nlohmann_json)
  target_compile_definitions(aiomfac_tests PRIVATE AIOMFAC_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden")
  add_test(NAME aiomfac_tests COMMAND aiomfac_tests)
  add_executable(aiomfac_c_api_test tests/test_c_api.c)
  target_link_libraries(aiomfac_c_api_test PRIVATE aiomfac)
  set_target_properties(aiomfac_c_api_test PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME aiomfac_c_api_test COMMAND aiomfac_c_api_test)
endif()

if(AIOMFAC_BUILD_BENCH)
  add_executable(aiomfac_bench bench/bench_activity.cpp)
  target_link_libraries(aiomfac_bench PRIVATE aiomfac)
  target_compile_definitions(aiomfac_bench PRIVATE AIOMFAC_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden")
endif()

# --- Python module (aiomfac_cpp._core; built by scikit-build-core, see pyproject.toml) ----------------------------
option(AIOMFAC_BUILD_PYTHON "Build the Python module" OFF)
if(AIOMFAC_BUILD_PYTHON)
  find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core python/src/bindings.cpp)
  target_link_libraries(_core PRIVATE aiomfac)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(_core PRIVATE -ffp-contract=off)
  endif()
  install(TARGETS _core DESTINATION aiomfac_cpp)
endif()
