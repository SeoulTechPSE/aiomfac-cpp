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

# --- Eigen (header-only linear algebra, MPL-2.0): an installed Eigen 3.4, else fetched -----------------------------
find_package(Eigen3 3.4 QUIET NO_MODULE)
if(NOT TARGET Eigen3::Eigen)
  include(FetchContent)
  FetchContent_Declare(eigen URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
                       URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
                       DOWNLOAD_EXTRACT_TIMESTAMP TRUE SOURCE_SUBDIR do-not-configure)
  FetchContent_MakeAvailable(eigen)
  add_library(aiomfac_eigen INTERFACE)
  target_include_directories(aiomfac_eigen SYSTEM INTERFACE $<BUILD_INTERFACE:${eigen_SOURCE_DIR}>)
  add_library(Eigen3::Eigen ALIAS aiomfac_eigen)
endif()

# --- HiGHS 1.8.0 (LP solver, MIT): pinned to the version SciPy 1.15 vendors, so that linprog(method="highs") of the
# Python solvers is reproduced (same vertex, same dual values). Static, without tests, examples, zlib or install rules.
include(FetchContent)
set(_aiomfac_excl)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
  set(_aiomfac_excl EXCLUDE_FROM_ALL)
endif()
FetchContent_Declare(highs URL https://github.com/ERGO-Code/HiGHS/archive/refs/tags/v1.8.0.tar.gz
                     URL_HASH SHA256=e184e63101cf19688a02102f58447acc7c021d77eef0d3475ceaceb61f035539
                     DOWNLOAD_EXTRACT_TIMESTAMP TRUE ${_aiomfac_excl})
set(_aiomfac_shared ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF)
set(BUILD_TESTING OFF)
set(BUILD_EXAMPLES OFF)
set(ZLIB OFF)
set(FAST_BUILD ON)
FetchContent_MakeAvailable(highs)
set(BUILD_SHARED_LIBS ${_aiomfac_shared})
set_target_properties(highs PROPERTIES POSITION_INDEPENDENT_CODE ON)

# --- core library ---------------------------------------------------------------------------------------------
add_library(aiomfac
  src/params_data.cpp src/system.cpp src/terms.cpp src/composition.cpp src/dissociation.cpp src/model.cpp
  src/io.cpp src/c_api.cpp src/c_api_solvers.cpp src/species_model.cpp src/lle.cpp src/spinodal.cpp src/optimize.cpp src/gp_partition.cpp src/solids.cpp src/solids_data.cpp
  src/linprog.cpp src/sle.cpp src/pe_liquid.cpp src/phase_equilibrium.cpp)
target_include_directories(aiomfac PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(aiomfac PRIVATE aiomfac_minpack Eigen3::Eigen highs::highs)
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
  add_executable(aiomfac_lle_tests tests/test_lle.cpp)
  target_link_libraries(aiomfac_lle_tests PRIVATE aiomfac nlohmann_json::nlohmann_json)
  target_compile_definitions(aiomfac_lle_tests PRIVATE AIOMFAC_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden")
  add_test(NAME aiomfac_lle_tests COMMAND aiomfac_lle_tests)
  add_executable(aiomfac_optimize_tests tests/test_optimize.cpp)
  target_link_libraries(aiomfac_optimize_tests PRIVATE aiomfac nlohmann_json::nlohmann_json)
  target_compile_definitions(aiomfac_optimize_tests PRIVATE AIOMFAC_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden")
  add_test(NAME aiomfac_optimize_tests COMMAND aiomfac_optimize_tests)
  add_executable(aiomfac_gp_tests tests/test_gp.cpp)
  target_link_libraries(aiomfac_gp_tests PRIVATE aiomfac nlohmann_json::nlohmann_json)
  target_compile_definitions(aiomfac_gp_tests PRIVATE AIOMFAC_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden")
  add_test(NAME aiomfac_gp_tests COMMAND aiomfac_gp_tests)
  add_executable(aiomfac_sle_tests tests/test_sle.cpp)
  target_link_libraries(aiomfac_sle_tests PRIVATE aiomfac nlohmann_json::nlohmann_json)
  target_compile_definitions(aiomfac_sle_tests PRIVATE AIOMFAC_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden")
  add_test(NAME aiomfac_sle_tests COMMAND aiomfac_sle_tests)
  add_executable(aiomfac_pe_tests tests/test_pe.cpp)
  target_link_libraries(aiomfac_pe_tests PRIVATE aiomfac nlohmann_json::nlohmann_json)
  target_compile_definitions(aiomfac_pe_tests PRIVATE AIOMFAC_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden")
  add_test(NAME aiomfac_pe_tests COMMAND aiomfac_pe_tests)
  # the test-side model functions must evaluate like their numpy twins (no FMA contraction)
  foreach(t aiomfac_tests aiomfac_lle_tests aiomfac_optimize_tests aiomfac_gp_tests aiomfac_sle_tests aiomfac_pe_tests)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
      target_compile_options(${t} PRIVATE -ffp-contract=off)
    endif()
  endforeach()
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
