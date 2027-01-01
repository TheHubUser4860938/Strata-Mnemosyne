# engine/src/nemochonk/CMakeLists.txt - Native Strata engine for Mistral 5 NemoChonk (Nano-95B & Flash-422B).
# No third-party tensor-library dependency. Reuses Strata native sk_codecs.cpp + safetensors_lite.hpp + dp4a.hpp.
# Supports CUDA 11.8 / 12.x / 13.x across Turing (sm_75), Ampere (sm_80/86), Ada (sm_89), Hopper (sm_90), Blackwell (sm_100/120), plus Pascal (sm_61) on CUDA 11.8/12.x.
cmake_minimum_required(VERSION 3.24)

# Standalone vs parent Strata engine/CMakeLists.txt detection
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_nc_standalone ON)
  project(strata_nemochonk LANGUAGES CXX)
else()
  set(_nc_standalone OFF)
endif()

# Shared engine version from engine/CMakeLists.txt (single source of truth)
set(NEMOCHONK_VERSION "" CACHE STRING "override engine version")
if(NOT NEMOCHONK_VERSION)
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../../CMakeLists.txt" _shared_cmake)
  string(REGEX MATCH "project\\(strata VERSION ([0-9]+(\\.[0-9]+)*)" _ "${_shared_cmake}")
  set(NEMOCHONK_VERSION "${CMAKE_MATCH_1}")
endif()
if(NOT NEMOCHONK_VERSION)
  set(NEMOCHONK_VERSION "0.1.83")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Strata #585: link shared CUDA runtime on MSVC to prevent LNK2005 duplicate cudart symbols in CUDA 12/13
if(MSVC AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
endif()

# Strata #4023: remember whether the caller explicitly supplied CMAKE_CUDA_ARCHITECTURES or ENV{CUDAARCHS}
# BEFORE enable_language(CUDA), because CMake fills an unset variable with nvcc's default.
set(_nc_arch_user_set OFF)
if((DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "") OR DEFINED ENV{CUDAARCHS})
  set(_nc_arch_user_set ON)
endif()

# AMD wave32 (RDNA3 gfx1100 and later): the .cu sources compile as HIP through engine/include/strata/hip_compat,
# which maps the CUDA runtime, cuBLAS and bfloat16 names onto HIP and hipBLAS.  Standalone builds only.
option(NEMOCHONK_HIP "Build strata-nemochonk for AMD GPUs through HIP (standalone build)" OFF)
if(NEMOCHONK_HIP AND NOT _nc_standalone)
  message(FATAL_ERROR "NEMOCHONK_HIP needs the standalone build: cmake -S engine/src/nemochonk -DNEMOCHONK_HIP=ON")
endif()

if(NEMOCHONK_HIP)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
    set(CMAKE_HIP_ARCHITECTURES "gfx1100" CACHE STRING "AMD GPU targets")
  endif()
  set(CMAKE_HIP_STANDARD 17)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  enable_language(HIP)
  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
elseif(_nc_standalone)
  if(NOT _nc_arch_user_set)
    # Seed with baseline sm_75..89 before enable_language(CUDA), then upgrade to full version-matched list below
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89" CACHE STRING "CUDA SM architectures")
  endif()
  enable_language(CUDA)
endif()

find_package(Threads REQUIRED)
if(NOT NEMOCHONK_HIP)
  find_package(CUDAToolkit REQUIRED)
endif()

# Compute target CUDA architecture list when standalone and caller did not override
set(_nc_target_cuda_archs "")
if(NEMOCHONK_HIP)
  message(STATUS "strata-nemochonk: HIP ${hip_VERSION} targets = ${CMAKE_HIP_ARCHITECTURES}")
elseif(_nc_standalone AND NOT _nc_arch_user_set)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
    set(_nc_target_cuda_archs "75;80;86;89;90;120a")
  elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.0")
    set(_nc_target_cuda_archs "75;80;86;89;90")
  elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "11.8")
    set(_nc_target_cuda_archs "75;80;86;89")
  else()
    set(_nc_target_cuda_archs "75;80;86")
  endif()
  message(STATUS "strata-nemochonk: CUDA ${CMAKE_CUDA_COMPILER_VERSION} auto multi-SM architectures = ${_nc_target_cuda_archs}")
else()
  message(STATUS "strata-nemochonk: CUDA ${CMAKE_CUDA_COMPILER_VERSION} using CMAKE_CUDA_ARCHITECTURES = ${CMAKE_CUDA_ARCHITECTURES}")
endif()

get_filename_component(_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

set(_nc_is_x86 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i686)$")
  set(_nc_is_x86 ON)
endif()

set(_nc_core_srcs
  nc_cpu_mxfp4.cpp
  nc_kernels.cu
  nc_kquant_kernels.cu
  nc_engine.cu
)
# .strata pack reader (vendored from upstream ncx; used for the DMTP-5 drafter shard).
find_library(_nc_zstd_lib NAMES zstd)
if(_nc_zstd_lib)
  list(APPEND _nc_core_srcs ncx_pack.cpp nc_dmtp5_load.cpp)
endif()
if(_nc_is_x86)
  # Isolate AVX2+FMA+F16C strictly to runtime-dispatched x86 TUs (never compile baseline TUs or sk_codecs.cpp unconditionally with AVX2)
  list(APPEND _nc_core_srcs
    nc_cpu_mxfp4_avx2.cpp
    nc_cpu_mxfp4_avx512.cpp
    nc_sk_dispatch.cpp
    ${_engine_root}/src/quant/sk_codecs_base.cpp
    ${_engine_root}/src/quant/x86/sk_codecs_avx2.cpp
    ${_engine_root}/src/quant/x86/sk_codecs_avx512.cpp
  )
else()
  list(APPEND _nc_core_srcs ${_engine_root}/src/quant/sk_codecs.cpp)
endif()

list(APPEND _nc_core_srcs ${_engine_root}/src/spec/suffix_drafter.cpp)
add_library(nemochonk_core STATIC ${_nc_core_srcs})
if(NOT NEMOCHONK_HIP AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND _nc_is_x86
   AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.6)
  # Runtime checks still require one sm_89 device and the native Nano layout.
  target_sources(nemochonk_core PRIVATE nc_k23.cu)
  target_compile_definitions(nemochonk_core PRIVATE NC_K23=1)
endif()
set(_nc_full_default OFF)
if(NOT NEMOCHONK_HIP AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND _nc_is_x86 AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.6
   AND CMAKE_CUDA_ARCHITECTURES MATCHES "^89(-real)?$")
  set(_nc_full_default ON)
endif()
option(NEMOCHONK_FULL "Native Ada Nano drafting and explicit snapshot slots" ${_nc_full_default})
if(NEMOCHONK_FULL)
  if(NOT _nc_full_default)
    message(FATAL_ERROR "NEMOCHONK_FULL requires Linux x86-64, CUDA 12.6+ and -DCMAKE_CUDA_ARCHITECTURES=89")
  endif()
  target_compile_definitions(nemochonk_core PUBLIC NEMOCHONK_FULL=1)
  target_link_libraries(nemochonk_core PRIVATE ncx_zstd)
endif()
target_include_directories(nemochonk_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_engine_root}/include
  ${_engine_root}
  PRIVATE
  ${_engine_root}/src/quant
)
if(_nc_zstd_lib)
  target_link_libraries(nemochonk_core PUBLIC ${_nc_zstd_lib})
  target_compile_definitions(nemochonk_core PUBLIC NC_HAVE_ZSTD=1)
endif()
if(NEMOCHONK_HIP)
  set(_nc_hip_compat "${_engine_root}/include/strata/hip_compat")
  set_source_files_properties(nc_kernels.cu nc_kquant_kernels.cu nc_engine.cu nc_main.cpp nc_unit_test.cpp PROPERTIES LANGUAGE HIP)
  target_include_directories(nemochonk_core BEFORE PUBLIC "${_nc_hip_compat}")
  target_compile_definitions(nemochonk_core PUBLIC STRATA_USE_HIP=1)
  # The shim renames the CUDA runtime to HIP; force-include it into every host and device source, as the main engine does.
  target_compile_options(nemochonk_core PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX,HIP>:SHELL:-include ${_nc_hip_compat}/cuda_runtime.h>")
  target_link_libraries(nemochonk_core PUBLIC hip::host roc::hipblas Threads::Threads)
else()
  target_link_libraries(nemochonk_core PUBLIC
    CUDA::cudart
    CUDA::cublas
    Threads::Threads
  )
endif()

# Per-TU SIMD flags: baseline ISA on nc_cpu_mxfp4.cpp, nc_sk_dispatch.cpp, sk_codecs_base.cpp; AVX2+FMA+F16C isolated in AVX2 TUs only
if(_nc_is_x86)
  target_compile_definitions(nemochonk_core PRIVATE NC_HAVE_AVX2_TU=1 STRATA_SK_X86_TIERS=1)
  if(MSVC)
    set_source_files_properties(nc_cpu_mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(${_engine_root}/src/quant/x86/sk_codecs_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(${_engine_root}/src/quant/x86/sk_codecs_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(nc_cpu_mxfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    set_source_files_properties(nc_cpu_mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
    set_source_files_properties(${_engine_root}/src/quant/sk_codecs_base.cpp PROPERTIES
                                COMPILE_OPTIONS "-O3;-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
    set_source_files_properties(${_engine_root}/src/quant/x86/sk_codecs_avx2.cpp PROPERTIES
                                COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c;-ffp-contract=off")
    # AVX-512 SK tier (same flags as the main quant layer): dispatched only behind nc_cpu_has_avx512()
    set_source_files_properties(${_engine_root}/src/quant/x86/sk_codecs_avx512.cpp PROPERTIES
                                COMPILE_OPTIONS "-O3;-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
    # Phase 3.7 MXFP4 AVX-512 TU (opt-in dispatch; see nc_cpu_mxfp4.cpp wrapper)
    set_source_files_properties(nc_cpu_mxfp4_avx512.cpp PROPERTIES
                                COMPILE_OPTIONS "-O3;-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mfma;-ffp-contract=off")
  endif()
endif()

option(NEMOCHONK_PTXAS_VERBOSE "Pass --ptxas-options=-v to nvcc to inspect register usage and spills" OFF)
## DLTO tested Phase 9 (2026-12-19) and NOT adopted: -dlto conflicts with
## CMake -gencode sm_89 (needs code=lto_89), forces PTX JIT at load, and
## device code is dominated by nc_kernels.cu so cross-TU inlining upside is
## minimal on sm_89. Do not re-add without a profiled cross-TU bottleneck.
set(_nc_cuda_extra_flags "")
if(CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)(61)([-;]|$)")
  list(APPEND _nc_cuda_extra_flags -Wno-deprecated-gpu-targets)
endif()
target_compile_options(nemochonk_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr ${_nc_cuda_extra_flags}>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${NEMOCHONK_PTXAS_VERBOSE}>>:--ptxas-options=-v>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>
  # nvcc --use_fast_math minus its finite-math assumption (softmax masks use -inf): the fused Q8_1 epilogues are bit-exact
  # with the standalone quantizer only when x / 127.0f becomes x * (1 / 127.0f), as it does under nvcc.
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -freciprocal-math -ffp-contract=fast -fno-math-errno -fgpu-flush-denormals-to-zero>
)

if(_nc_target_cuda_archs)
  set_target_properties(nemochonk_core PROPERTIES CUDA_ARCHITECTURES "${_nc_target_cuda_archs}")
endif()
if(MSVC)
  set_target_properties(nemochonk_core PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()

add_executable(strata-nemochonk nc_main.cpp)
target_compile_definitions(strata-nemochonk PRIVATE NEMOCHONK_VERSION="${NEMOCHONK_VERSION}")
target_link_libraries(strata-nemochonk PRIVATE nemochonk_core)
if(WIN32)
  target_link_libraries(strata-nemochonk PRIVATE ws2_32)
endif()
if(_nc_target_cuda_archs)
  set_target_properties(strata-nemochonk PROPERTIES CUDA_ARCHITECTURES "${_nc_target_cuda_archs}")
endif()
if(MSVC)
  set_target_properties(strata-nemochonk PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()
if(COMMAND strata_utf8_manifest)
  strata_utf8_manifest(strata-nemochonk)
endif()

add_executable(nc_unit_test nc_unit_test.cpp)
target_link_libraries(nc_unit_test PRIVATE nemochonk_core)
if(_nc_target_cuda_archs)
  set_target_properties(nc_unit_test PROPERTIES CUDA_ARCHITECTURES "${_nc_target_cuda_archs}")
endif()
if(MSVC)
  set_target_properties(nc_unit_test PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()
if(_nc_standalone)
  enable_testing()
endif()
if(_nc_standalone OR STRATA_BUILD_TESTS)
  if(NEMOCHONK_FULL)
    foreach(_test draft store http_keepalive)
      add_executable(nc_full_${_test}_test tests/test_full_${_test}.cpp)
      add_test(NAME nc_full_${_test} COMMAND nc_full_${_test}_test)
    endforeach()
    target_link_libraries(nc_full_draft_test PRIVATE nemochonk_core)
    target_link_libraries(nc_full_http_keepalive_test PRIVATE nemochonk_core)
  endif()

  add_test(NAME nc_unit_test COMMAND nc_unit_test)
  add_executable(test_edit_pp8 tests/test_edit_pp8.cpp)
  add_test(NAME test_edit_pp8 COMMAND test_edit_pp8)
  add_executable(test_k23 tests/test_k23.cpp)
  add_test(NAME test_k23 COMMAND test_k23)
  add_executable(test_ram_cache tests/test_ram_cache.cpp)
  add_test(NAME test_ram_cache COMMAND test_ram_cache)
  add_executable(test_spec_commit tests/test_spec_commit.cpp)
  add_test(NAME test_spec_commit COMMAND test_spec_commit)
  add_executable(test_sampling_filtered tests/test_sampling_filtered.cpp)
  add_test(NAME test_sampling_filtered COMMAND test_sampling_filtered)
endif()

# Phase 2 standalone sm_89 sandbox tests (not linked into the engine; the
# winning kernels are integrated in Phase 3 behind STRATA_NC_SM89_FAST).
if(_nc_standalone AND NOT NEMOCHONK_HIP)
  add_executable(test_sm89_kernels tests/test_sm89_kernels.cu)
  target_link_libraries(test_sm89_kernels PRIVATE CUDA::cudart)
  target_compile_options(test_sm89_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${NEMOCHONK_PTXAS_VERBOSE}>>:--ptxas-options=-v>
  )
  add_executable(test_cpu_avx512 tests/test_cpu_avx512.cpp nc_cpu_mxfp4_avx512.cpp nc_cpu_mxfp4_avx2.cpp)
  set_source_files_properties(nc_cpu_mxfp4_avx2.cpp PROPERTIES
    COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c;-ffp-contract=off")
  target_include_directories(test_cpu_avx512 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR} ${_engine_root}/include ${_engine_root})
  target_compile_definitions(test_cpu_avx512 PRIVATE NC_HAVE_AVX2_TU=1)
  set_source_files_properties(nc_cpu_mxfp4_avx512.cpp PROPERTIES
    COMPILE_OPTIONS "-O3;-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mfma;-ffp-contract=off")
  add_test(NAME test_sm89_kernels COMMAND test_sm89_kernels correct)
  add_test(NAME test_cpu_avx512 COMMAND test_cpu_avx512)
  # Part A1: toggle-parser regression cases (one process per case; the binary
  # unsets all STRATA_NC_SM89_* keys itself before applying the case env).
  add_executable(test_sm89_toggles tests/test_sm89_toggles.cpp)
  foreach(_tc defaults fast0 fast_false fast_prefix vram_empty vram_garbage
               vram_partial vram_valid vram_zero fp8gemm_1 fp8gemm_2 fp8gemm_3
               fp8gemm_w1w2 fp8gemm_fast0_explicit fp8gemm_garbage prefix_det
               splitk_garbage splitk_2 pin_prefix pin_sync
               gdpq8_full gdpq8_wo gdpq8_garbage kcopy_on bf16splitk_2 bf16splitk_garbage l2scratch_on cmeasure_on spare2_on legacy_alias)
    add_test(NAME test_sm89_toggles_${_tc} COMMAND test_sm89_toggles ${_tc})
  endforeach()
# ---- ncx: .strata v3.1 pack runtime (nc-cuda lane): PR kernels + codec-aware routed experts ----
enable_language(C)
set(_ncx_zd "${_engine_root}/third_party/zstd-dec")
add_library(ncx_zstd STATIC
  ${_ncx_zd}/common/debug.c ${_ncx_zd}/common/entropy_common.c ${_ncx_zd}/common/error_private.c
  ${_ncx_zd}/common/fse_decompress.c ${_ncx_zd}/common/xxhash.c ${_ncx_zd}/common/zstd_common.c
  ${_ncx_zd}/decompress/huf_decompress.c ${_ncx_zd}/decompress/zstd_ddict.c
  ${_ncx_zd}/decompress/zstd_decompress.c ${_ncx_zd}/decompress/zstd_decompress_block.c)
target_include_directories(ncx_zstd PUBLIC ${_ncx_zd} ${_ncx_zd}/common ${_ncx_zd}/decompress)
target_compile_definitions(ncx_zstd PRIVATE ZSTD_DISABLE_ASM=1)
add_executable(ncx ncx/ncx_main.cu ncx/ncx_peer.cu ncx/ncx_kernels.cu ncx/ncx_pack.cpp ncx/ncx_vision.cu ncx/ncx_vision_cpu.cpp ncx/ncx_vision_img.cpp
  ${_engine_root}/src/platform/vram_guard.cpp)
target_include_directories(ncx PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${_engine_root}/third_party/stb ${_engine_root}/include)
target_link_libraries(ncx PRIVATE nemochonk_core ncx_zstd)
if(NOT NEMOCHONK_HIP)
  target_link_libraries(ncx PRIVATE CUDA::cublasLt)
endif()
target_compile_options(ncx PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${NEMOCHONK_PTXAS_VERBOSE}>>:--ptxas-options=-v>)
# `--version` prints the shared engine version (engine/CMakeLists.txt), as build.py and verify_pkg.py check
target_compile_definitions(ncx PRIVATE NCX_VERSION="${NEMOCHONK_VERSION}")
# NCX_FLEET_RPATH: the fleet tarball layout (CUDA libs in lib/ next to the binary, DT_RPATH $ORIGIN:$ORIGIN/lib).  Off for release packages:
# tools/packaging/nemochonk/build.py sets CMAKE_INSTALL_RPATH / CMAKE_BUILD_WITH_INSTALL_RPATH, so the program gets RUNPATH $ORIGIN only.
option(NCX_FLEET_RPATH "ncx: DT_RPATH $ORIGIN:$ORIGIN/lib for the fleet tarball layout (release packages leave it off)" ON)
if(UNIX AND NOT APPLE AND NCX_FLEET_RPATH)
  target_link_options(ncx PRIVATE "LINKER:--disable-new-dtags" "LINKER:-rpath,$ORIGIN:$ORIGIN/lib")
endif()
if(_nc_target_cuda_archs)
  set_target_properties(ncx PROPERTIES CUDA_ARCHITECTURES "${_nc_target_cuda_archs}")
endif()

# ---- ncx_vision: Pixtral vision encoder of the NemoChonk Vision pack (GPU via cuBLAS, CPU via AVX2 threads) ----
add_library(ncx_vision STATIC ncx/ncx_vision.cu ncx/ncx_vision_cpu.cpp ncx/ncx_vision_img.cpp ncx/ncx_kernels.cu ncx/ncx_pack.cpp)
target_include_directories(ncx_vision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${CMAKE_CURRENT_SOURCE_DIR} ${_engine_root}/include PRIVATE ${_engine_root}/third_party/stb)
target_link_libraries(ncx_vision PUBLIC CUDA::cudart CUDA::cublas Threads::Threads ncx_zstd)
target_compile_options(ncx_vision PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>)
add_executable(ncx_vision_test ncx/ncx_vision_test.cpp)
target_link_libraries(ncx_vision_test PRIVATE ncx_vision)
if(_nc_standalone OR STRATA_BUILD_TESTS)
  add_test(NAME ncx_image_cap COMMAND ncx_vision_test --cap-test)
  add_test(NAME ncx_mtp_proxy_rescore COMMAND ncx_vision_test --mtp-proxy-test)
  set_tests_properties(ncx_mtp_proxy_rescore PROPERTIES SKIP_RETURN_CODE 77)
endif()
if(UNIX AND NOT APPLE)
  target_link_options(ncx_vision_test PRIVATE "LINKER:--disable-new-dtags" "LINKER:-rpath,$ORIGIN:$ORIGIN/lib")
endif()
if(_nc_target_cuda_archs)
  set_target_properties(ncx_vision PROPERTIES CUDA_ARCHITECTURES "${_nc_target_cuda_archs}")
  set_target_properties(ncx_vision_test PROPERTIES CUDA_ARCHITECTURES "${_nc_target_cuda_archs}")
endif()

# ---- ncx CPU routed experts (nc-cuda lane): compute VRAM-pool misses in place on the CPU from RAM slabs ----
# Baseline TU (pool, scalar kernels, dispatch) + AVX2 / AVX-512 TUs with per-file flags, chosen at runtime.
set(_ncx_cpuexp_srcs ncx/ncx_cpu_expert.cpp)
if(_nc_is_x86)
  list(APPEND _ncx_cpuexp_srcs ncx/ncx_cpu_expert_avx2.cpp ncx/ncx_cpu_expert_avx2q.cpp ncx/ncx_cpu_expert_avx512.cpp
       ncx/ncx_cpu_expert_avx512vnni.cpp ncx/ncx_cpu_expert_iq_avx2.cpp ncx/ncx_cpu_expert_iq_r4_avx2.cpp ncx/ncx_cpu_expert_iq_avx512.cpp)
endif()
add_library(ncx_cpuexp STATIC ${_ncx_cpuexp_srcs})
target_include_directories(ncx_cpuexp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${_engine_root}/include)
target_compile_features(ncx_cpuexp PUBLIC cxx_std_20)
target_link_libraries(ncx_cpuexp PUBLIC Threads::Threads)
if(_nc_is_x86)
  target_compile_definitions(ncx_cpuexp PRIVATE NCX_CPUX_HAVE_X86=1)
  include(CheckCXXSourceCompiles)
  set(_ncx_saved_req_flags "${CMAKE_REQUIRED_FLAGS}")
  if(MSVC)
    set(CMAKE_REQUIRED_FLAGS "/arch:AVX2")
  else()
    set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c")
  endif()
  check_cxx_source_compiles([=[
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
static __m256i ncx_dot(__m256i a, __m256i b) {
    return _mm256_dpwssd_avx_epi32(_mm256_dpbusd_avx_epi32(a, a, b), a, b);
}
int main() {
    volatile int x = 1;
    return _mm256_extract_epi32(ncx_dot(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
}
]=] NCX_CPUX_AVXVNNI_INTRINSICS)
  set(CMAKE_REQUIRED_FLAGS "${_ncx_saved_req_flags}")
  if(NCX_CPUX_AVXVNNI_INTRINSICS)
    target_compile_definitions(ncx_cpuexp PRIVATE NCX_CPUX_HAVE_AVXVNNI=1)
  endif()
  if(MSVC)
    set_source_files_properties(ncx/ncx_cpu_expert_avx2.cpp ncx/ncx_cpu_expert_avx2q.cpp ncx/ncx_cpu_expert_iq_avx2.cpp ncx/ncx_cpu_expert_iq_r4_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(ncx/ncx_cpu_expert_avx512.cpp ncx/ncx_cpu_expert_avx512vnni.cpp ncx/ncx_cpu_expert_iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    set_source_files_properties(ncx/ncx_cpu_expert_avx512vnni.cpp PROPERTIES
                                COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c;-mbmi2")
    target_compile_options(ncx_cpuexp PRIVATE -O3)
    set_source_files_properties(ncx/ncx_cpu_expert_avx2.cpp ncx/ncx_cpu_expert_avx2q.cpp ncx/ncx_cpu_expert_iq_avx2.cpp ncx/ncx_cpu_expert_iq_r4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(ncx/ncx_cpu_expert_avx512.cpp ncx/ncx_cpu_expert_iq_avx512.cpp PROPERTIES
                                COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c;-mbmi2")
  endif()
elseif(NOT MSVC)
  target_compile_options(ncx_cpuexp PRIVATE -O3)
endif()
target_link_libraries(ncx PRIVATE ncx_cpuexp)

# ---- ncx_sm120: Blackwell sm_120a Wave-2 routed experts + Task 19 zero-skip (isolated sm_120a TU) ----
set(_ncx_has_sm120 OFF)
if(NOT NEMOCHONK_HIP AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
  if(_nc_target_cuda_archs MATCHES "120" OR CMAKE_CUDA_ARCHITECTURES MATCHES "120")
    set(_ncx_has_sm120 ON)
  endif()
endif()
if(_ncx_has_sm120)
  add_library(ncx_sm120 STATIC ncx/ncx_sm120.cu ncx/ncx_sm120_v3.cu)
  target_include_directories(ncx_sm120 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${_engine_root}/include)
  target_link_libraries(ncx_sm120 PUBLIC CUDA::cudart)
  target_compile_options(ncx_sm120 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo>)
  set_target_properties(ncx_sm120 PROPERTIES CUDA_ARCHITECTURES "120a")
  if(MSVC)
    set_target_properties(ncx_sm120 PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  endif()
  message(STATUS "strata-nemochonk: ncx_sm120 Blackwell Wave-2 + Wave-3 Decode (sm120_v3) ENABLED (sm_120a)")
else()
  add_library(ncx_sm120 STATIC ncx/ncx_sm120_stub.cpp)
  target_include_directories(ncx_sm120 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${_engine_root}/include)
  if(NEMOCHONK_HIP)
    target_include_directories(ncx_sm120 BEFORE PRIVATE "${_engine_root}/include/strata/hip_compat")
    target_compile_definitions(ncx_sm120 PRIVATE STRATA_USE_HIP=1)
    target_compile_options(ncx_sm120 PRIVATE "SHELL:-include ${_engine_root}/include/strata/hip_compat/cuda_runtime.h")
  else()
    target_link_libraries(ncx_sm120 PUBLIC CUDA::cudart)
  endif()
endif()
target_link_libraries(ncx PRIVATE ncx_sm120)

add_executable(ncx_cpu_expert_test ncx/ncx_cpu_expert_test.cpp ncx/ncx_kernels.cu ncx/ncx_pack.cpp)
target_include_directories(ncx_cpu_expert_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ncx_cpu_expert_test PRIVATE ncx_cpuexp ncx_zstd CUDA::cudart)
target_compile_options(ncx_cpu_expert_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
                       $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O2>)
if(_nc_target_cuda_archs)
  set_target_properties(ncx_cpu_expert_test PROPERTIES CUDA_ARCHITECTURES "${_nc_target_cuda_archs}")
endif()
if(_nc_standalone)
  if(EXISTS "${_engine_root}/tests/nemochonk/test_ncx_cpu_grouping.cpp")
    add_executable(ncx_cpu_grouping_test ${_engine_root}/tests/nemochonk/test_ncx_cpu_grouping.cpp ncx/ncx_cpu_expert.cpp)
    target_include_directories(ncx_cpu_grouping_test PRIVATE ${_engine_root}/include ${CMAKE_CURRENT_SOURCE_DIR}/ncx)
    target_link_libraries(ncx_cpu_grouping_test PRIVATE Threads::Threads)
    add_test(NAME ncx_cpu_grouping_test COMMAND ncx_cpu_grouping_test)
  endif()
  if(EXISTS "${_engine_root}/tests/nemochonk/test_ncx_ram_policy.cpp")
    add_executable(ncx_ram_policy_test ${_engine_root}/tests/nemochonk/test_ncx_ram_policy.cpp)
    target_include_directories(ncx_ram_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx)
    target_compile_features(ncx_ram_policy_test PRIVATE cxx_std_20)
    add_test(NAME ncx_ram_policy_test COMMAND ncx_ram_policy_test)
  endif()
endif()
endif()
