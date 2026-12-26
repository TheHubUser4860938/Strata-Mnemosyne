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
if(_nc_is_x86)
  # Isolate AVX2+FMA+F16C strictly to runtime-dispatched x86 TUs (never compile baseline TUs or sk_codecs.cpp unconditionally with AVX2)
  list(APPEND _nc_core_srcs
    nc_cpu_mxfp4_avx2.cpp
    nc_sk_dispatch.cpp
    ${_engine_root}/src/quant/sk_codecs_base.cpp
    ${_engine_root}/src/quant/x86/sk_codecs_avx2.cpp
  )
else()
  list(APPEND _nc_core_srcs ${_engine_root}/src/quant/sk_codecs.cpp)
endif()

list(APPEND _nc_core_srcs ${_engine_root}/src/spec/suffix_drafter.cpp)
add_library(nemochonk_core STATIC ${_nc_core_srcs})
option(NEMOCHONK_ADA "Experimental Linux x86-64 CUDA Nano scheduling and kernels (sm_89 only)" OFF)
option(NEMOCHONK_FULL "Native Nano drafting, snapshot slots and SSE (requires ADA)" ${NEMOCHONK_ADA})
option(NEMOCHONK_NANO_DIAGNOSTICS "Build the experimental Nano target-only diagnostic and host checks" OFF)
option(NEMOCHONK_NANO_SHARED "Enable the opt-in --nano-shared text service in strata-nemochonk" OFF)
if(NEMOCHONK_NANO_SHARED AND (NOT NEMOCHONK_ADA OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8))
  message(FATAL_ERROR "NEMOCHONK_NANO_SHARED requires the 64-bit NEMOCHONK_ADA build")
endif()
if(NEMOCHONK_NANO_DIAGNOSTICS AND (NOT NEMOCHONK_ADA OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8))
  message(FATAL_ERROR "NEMOCHONK_NANO_DIAGNOSTICS requires the 64-bit NEMOCHONK_ADA build")
endif()
if(NEMOCHONK_FULL)
  if(NOT NEMOCHONK_ADA)
    message(FATAL_ERROR "NEMOCHONK_FULL requires NEMOCHONK_ADA=ON")
  endif()
  target_sources(nemochonk_core PRIVATE nc_dmtp5_load.cpp)
  target_compile_definitions(nemochonk_core PUBLIC NEMOCHONK_FULL=1)
  # The draft loader needs the host reader; the GPU selector remains in ncx_vision.
  target_link_libraries(nemochonk_core PRIVATE ncx_pack ncx_vision)
endif()
if(NEMOCHONK_ADA)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT _nc_is_x86 OR NEMOCHONK_HIP
     OR NOT CMAKE_CUDA_ARCHITECTURES MATCHES "^89(-real)?$"
     OR CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.6)
    message(FATAL_ERROR "NEMOCHONK_ADA requires Linux x86-64, CUDA 12.6+ and -DCMAKE_CUDA_ARCHITECTURES=89")
  endif()
  # The core, its executables and ncx must agree on the shared kernel ABI.
  target_compile_definitions(nemochonk_core PUBLIC NC_ADA=1)
  target_sources(nemochonk_core PRIVATE nc_k23.cu)
endif()
target_include_directories(nemochonk_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_engine_root}/include
  ${_engine_root}
  PRIVATE
  ${_engine_root}/src/quant
)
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
  if(NOT NEMOCHONK_HIP)
    target_sources(nemochonk_core PRIVATE nc_cpu_mxfp4_avx512.cpp
      ${_engine_root}/src/quant/x86/sk_codecs_avx512.cpp)
    target_compile_definitions(nemochonk_core PRIVATE NC_HAVE_AVX512_TU=1)
    if(MSVC)
      set(_nc_avx512 "/arch:AVX512")
    else()
      set(_nc_avx512 "-O3;-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
    endif()
    set_source_files_properties(nc_cpu_mxfp4_avx512.cpp ${_engine_root}/src/quant/x86/sk_codecs_avx512.cpp
      PROPERTIES COMPILE_OPTIONS "${_nc_avx512}")
    target_sources(nemochonk_core PRIVATE nc_cpu_mxfp4_signed.cpp)
    set_property(SOURCE nc_cpu_mxfp4.cpp APPEND PROPERTY COMPILE_DEFINITIONS NC_HAVE_SIGNED_W1=1)
    if(MSVC)
      set_source_files_properties(nc_cpu_mxfp4_signed.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    else()
      set_source_files_properties(nc_cpu_mxfp4_signed.cpp PROPERTIES
        COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mfma")
    endif()
  endif()
  if(MSVC)
    set_source_files_properties(nc_cpu_mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(${_engine_root}/src/quant/x86/sk_codecs_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(nc_cpu_mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
    set_source_files_properties(${_engine_root}/src/quant/sk_codecs_base.cpp PROPERTIES
                                COMPILE_OPTIONS "-O3;-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
    set_source_files_properties(${_engine_root}/src/quant/x86/sk_codecs_avx2.cpp PROPERTIES
                                COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c;-ffp-contract=off")
  endif()
endif()

option(NEMOCHONK_PTXAS_VERBOSE "Pass --ptxas-options=-v to nvcc to inspect register usage and spills" OFF)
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

# Explicit diagnostic target only. Never change the executable defaults or
# generate a stale profile when rebuilding with a different expert seed.
if(_nc_standalone AND NEMOCHONK_ADA AND CMAKE_BUILD_TYPE STREQUAL "Release" AND NOT CMAKE_CONFIGURATION_TYPES)
  add_custom_target(nc_native_carry
    COMMAND "${CMAKE_COMMAND}" "-DENGINE=$<TARGET_FILE:strata-nemochonk>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/profiles/native-carry.cmake"
    DEPENDS strata-nemochonk
    BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/native-carry.json"
    VERBATIM)
  add_custom_target(nc_native_trio
    COMMAND "${CMAKE_COMMAND}" "-DENGINE=$<TARGET_FILE:strata-nemochonk>" -DTRIO=ON
            -P "${CMAKE_CURRENT_SOURCE_DIR}/profiles/native-carry.cmake"
    DEPENDS strata-nemochonk
    BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/native-trio.json"
    VERBATIM)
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
  if(TARGET nc_native_carry)
    add_test(NAME nc_native_carry_profile COMMAND "${CMAKE_COMMAND}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_native_carry.cmake")
  endif()
  add_executable(nc_edit_pp8_test tests/test_edit_pp8.cpp)
  add_test(NAME nc_edit_pp8 COMMAND nc_edit_pp8_test)
  add_executable(nc_spec_commit_test tests/test_spec_commit.cpp)
  add_test(NAME nc_spec_commit COMMAND nc_spec_commit_test)
  add_executable(nc_sampling_filtered_test tests/test_sampling_filtered.cpp)
  add_test(NAME nc_sampling_filtered COMMAND nc_sampling_filtered_test)
  add_executable(nc_ram_cache_test tests/test_ram_cache.cpp)
  add_test(NAME nc_ram_cache COMMAND nc_ram_cache_test)
  if(NEMOCHONK_FULL)
    foreach(_test draft store http_keepalive)
      add_executable(nc_full_${_test}_test tests/test_full_${_test}.cpp)
      add_test(NAME nc_full_${_test} COMMAND nc_full_${_test}_test)
    endforeach()
    target_link_libraries(nc_full_draft_test PRIVATE nemochonk_core)
    target_link_libraries(nc_full_http_keepalive_test PRIVATE nemochonk_core)
  endif()
  if(NEMOCHONK_ADA)
    add_executable(nc_k23_test tests/test_k23.cpp)
    add_test(NAME nc_k23 COMMAND nc_k23_test)
    add_executable(nc_sm89_toggles_test tests/test_sm89_toggles.cpp)
    foreach(_case defaults limits fast0 fast_false fast_prefix vram_empty vram_garbage
        vram_partial vram_valid vram_zero fp8gemm_1 fp8gemm_2 fp8gemm_3
        fp8gemm_w1w2 fp8gemm_fast0_explicit fp8gemm_garbage prefix_det
        splitk_garbage splitk_2 pin_prefix pin_sync gdpq8_full gdpq8_wo
        gdpq8_garbage kcopy_on bf16splitk_2 bf16splitk_garbage l2scratch_on
        cmeasure_on spare2_on legacy_alias)
      add_test(NAME nc_sm89_${_case} COMMAND nc_sm89_toggles_test ${_case})
    endforeach()
  endif()
  add_test(NAME nc_unit_test COMMAND nc_unit_test)
  if(NOT NEMOCHONK_HIP AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.6)
    # Requires a device and driver with host VMM support. Run explicitly.
    add_executable(ncx_kv_split_test EXCLUDE_FROM_ALL tests/test_ncx_kv_split.cu)
    target_link_libraries(ncx_kv_split_test PRIVATE nemochonk_core)
  endif()
  if(_nc_is_x86 AND NOT NEMOCHONK_HIP)
    add_executable(nc_cpu_avx512_test tests/test_cpu_avx512.cpp)
    target_compile_definitions(nc_cpu_avx512_test PRIVATE NC_HAVE_AVX2_TU=1)
    target_link_libraries(nc_cpu_avx512_test PRIVATE nemochonk_core)
    add_test(NAME nc_cpu_avx512 COMMAND nc_cpu_avx512_test)
    set_tests_properties(nc_cpu_avx512 PROPERTIES ENVIRONMENT "STRATA_NC_CPU_AVX512=1" SKIP_RETURN_CODE 77)
    add_executable(nc_signed_w1_test tests/test_signed_w1.cpp)
    target_link_libraries(nc_signed_w1_test PRIVATE nemochonk_core)
    add_test(NAME nc_signed_w1 COMMAND nc_signed_w1_test signed)
    set_tests_properties(nc_signed_w1 PROPERTIES ENVIRONMENT "STRATA_NC_SIGNED_W1=1" SKIP_RETURN_CODE 77)
    add_test(NAME nc_signed_w1_off COMMAND nc_signed_w1_test stock)
    set_tests_properties(nc_signed_w1_off PROPERTIES ENVIRONMENT "STRATA_NC_SIGNED_W1=10")
  endif()
endif()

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

# One host reader for all pack consumers, independent of vision and draft policy.
add_library(ncx_pack STATIC ncx/ncx_pack.cpp)
target_link_libraries(ncx_pack PRIVATE ncx_zstd Threads::Threads)

if(NOT NEMOCHONK_HIP)
  # Shared host reader. Not required by the legacy paths.
  add_library(nc_weight_plan STATIC EXCLUDE_FROM_ALL nc_load_plan.cpp)
  target_include_directories(nc_weight_plan PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_features(nc_weight_plan PUBLIC cxx_std_17)
  target_link_libraries(nc_weight_plan PRIVATE ncx_pack)
  if(NEMOCHONK_ADA)
    target_compile_definitions(nc_weight_plan PUBLIC NC_ADA=1)
  endif()
endif()

if(NEMOCHONK_NANO_SHARED)
  target_sources(strata-nemochonk PRIVATE nc_nano_serve.cpp)
  target_compile_definitions(strata-nemochonk PRIVATE NC_NANO_SHARED=1)
  target_link_libraries(strata-nemochonk PRIVATE ncx_vision nc_weight_plan)
  # Focused GPU checks are explicit selections of the existing fixtures.
  target_compile_definitions(nc_unit_test PRIVATE NC_NANO_SHARED=1)
  target_link_libraries(nc_unit_test PRIVATE ncx_vision)
  if(TARGET ncx_kv_split_test)
    target_compile_definitions(ncx_kv_split_test PRIVATE NC_NANO_SHARED=1)
  endif()
endif()

if(NEMOCHONK_NANO_DIAGNOSTICS)
  # One host object for both contracts. Pull the native fast-math and
  # standard NCX CUDA leaves from their own archives, never either main.
  add_library(nc_nano_client OBJECT nc_nano_probe.cpp)
  target_link_libraries(nc_nano_client PUBLIC nemochonk_core ncx_vision nc_weight_plan)
  add_executable(nc_nano_probe)
  target_link_libraries(nc_nano_probe PRIVATE nc_nano_client)
endif()

if((NEMOCHONK_NANO_DIAGNOSTICS OR NEMOCHONK_NANO_SHARED) AND (_nc_standalone OR STRATA_BUILD_TESTS))
  find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
  foreach(_case serve_args input backing seed mapped batches overlap index kv)
    add_executable(nc_nano_${_case}_test tests/test_nano_${_case}.cpp)
    target_include_directories(nc_nano_${_case}_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(nc_nano_${_case}_test PRIVATE Threads::Threads)
    add_test(NAME nc_nano_${_case} COMMAND nc_nano_${_case}_test)
  endforeach()
  target_include_directories(nc_nano_backing_test PRIVATE ${_engine_root}/include)
  target_compile_features(nc_nano_backing_test PRIVATE cxx_std_17)
  target_compile_features(nc_nano_seed_test PRIVATE cxx_std_17)
  target_compile_features(nc_nano_mapped_test PRIVATE cxx_std_17)
  foreach(_case batches overlap index)
    target_include_directories(nc_nano_${_case}_test PRIVATE ${_engine_root}/include)
    target_compile_features(nc_nano_${_case}_test PRIVATE cxx_std_17)
  endforeach()
  add_executable(nc_expert_profile_test tests/test_expert_profile.cpp)
  target_compile_features(nc_expert_profile_test PRIVATE cxx_std_17)
  add_test(NAME nc_expert_profile COMMAND nc_expert_profile_test)
  add_test(NAME nc_nano_serve_cli COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nano_serve_cli.py" $<TARGET_FILE:strata-nemochonk>
    $<IF:$<BOOL:${NEMOCHONK_NANO_SHARED}>,on,off>)
  add_executable(nc_nano_schedule_test tests/test_nano_schedule.cpp)
  target_include_directories(nc_nano_schedule_test PRIVATE ${_engine_root}/include)
  target_link_libraries(nc_nano_schedule_test PRIVATE nc_weight_plan)
  add_test(NAME nc_nano_schedule COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_nano_schedule.py" $<TARGET_FILE:nc_nano_schedule_test>)
  add_executable(nc_nano_slots_test tests/test_nano_slots.cpp)
  target_include_directories(nc_nano_slots_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_features(nc_nano_slots_test PRIVATE cxx_std_17)
  add_test(NAME nc_nano_slots COMMAND nc_nano_slots_test)
  add_executable(nc_nano_staging_test tests/test_nano_staging.cpp)
  target_include_directories(nc_nano_staging_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_features(nc_nano_staging_test PRIVATE cxx_std_17)
  add_test(NAME nc_nano_staging COMMAND nc_nano_staging_test)
  add_executable(nc_nano_order_test tests/test_nano_order.cpp)
  target_link_libraries(nc_nano_order_test PRIVATE nemochonk_core)
  add_test(NAME nc_nano_order COMMAND nc_nano_order_test)
endif()

if(NEMOCHONK_NANO_DIAGNOSTICS AND (_nc_standalone OR STRATA_BUILD_TESTS))
  add_test(NAME nc_nano_link COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_nano_link.py" "${CMAKE_NM}"
    $<TARGET_OBJECTS:nc_nano_client> $<TARGET_FILE:nc_nano_probe>)
  add_test(NAME nc_nano_args COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nano_args.py" $<TARGET_FILE:nc_nano_probe>)
endif()

add_executable(ncx ncx/ncx_main.cu ncx/ncx_peer.cu ncx/ncx_kernels.cu ncx/ncx_vision.cu ncx/ncx_vision_cpu.cpp ncx/ncx_vision_img.cpp)
target_include_directories(ncx PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${_engine_root}/third_party/stb)
target_link_libraries(ncx PRIVATE nemochonk_core ncx_pack)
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
add_library(ncx_vision STATIC ncx/ncx_vision.cu ncx/ncx_vision_cpu.cpp ncx/ncx_vision_img.cpp ncx/ncx_kernels.cu)
target_include_directories(ncx_vision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${CMAKE_CURRENT_SOURCE_DIR} ${_engine_root}/include PRIVATE ${_engine_root}/third_party/stb)
target_link_libraries(ncx_vision PUBLIC CUDA::cudart CUDA::cublas Threads::Threads ncx_pack)
target_compile_options(ncx_vision PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>)
add_executable(ncx_vision_test ncx/ncx_vision_test.cpp)
target_link_libraries(ncx_vision_test PRIVATE ncx_vision)
if(_nc_standalone OR STRATA_BUILD_TESTS)
  add_test(NAME ncx_image_cap COMMAND ncx_vision_test --cap-test)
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
       ncx/ncx_cpu_expert_avx512vnni.cpp ncx/ncx_cpu_expert_iq_avx2.cpp ncx/ncx_cpu_expert_iq_avx512.cpp)
endif()
add_library(ncx_cpuexp STATIC ${_ncx_cpuexp_srcs})
target_include_directories(ncx_cpuexp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${_engine_root}/include)
target_compile_features(ncx_cpuexp PUBLIC cxx_std_20)
target_link_libraries(ncx_cpuexp PUBLIC Threads::Threads)
if(_nc_is_x86)
  target_compile_definitions(ncx_cpuexp PRIVATE NCX_CPUX_HAVE_X86=1)
  if(MSVC)
    set_source_files_properties(ncx/ncx_cpu_expert_avx2.cpp ncx/ncx_cpu_expert_avx2q.cpp ncx/ncx_cpu_expert_iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(ncx/ncx_cpu_expert_avx512.cpp ncx/ncx_cpu_expert_avx512vnni.cpp ncx/ncx_cpu_expert_iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    set_source_files_properties(ncx/ncx_cpu_expert_avx512vnni.cpp PROPERTIES
                                COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c;-mbmi2")
    target_compile_options(ncx_cpuexp PRIVATE -O3)
    set_source_files_properties(ncx/ncx_cpu_expert_avx2.cpp ncx/ncx_cpu_expert_avx2q.cpp ncx/ncx_cpu_expert_iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(ncx/ncx_cpu_expert_avx512.cpp ncx/ncx_cpu_expert_iq_avx512.cpp PROPERTIES
                                COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c;-mbmi2")
  endif()
elseif(NOT MSVC)
  target_compile_options(ncx_cpuexp PRIVATE -O3)
endif()
target_link_libraries(ncx PRIVATE ncx_cpuexp)

add_executable(ncx_cpu_expert_test ncx/ncx_cpu_expert_test.cpp ncx/ncx_kernels.cu)
target_include_directories(ncx_cpu_expert_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ncx_cpu_expert_test PRIVATE ncx_cpuexp ncx_pack CUDA::cudart)
target_compile_options(ncx_cpu_expert_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
                       $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O2>)
if(_nc_target_cuda_archs)
  set_target_properties(ncx_cpu_expert_test PROPERTIES CUDA_ARCHITECTURES "${_nc_target_cuda_archs}")
endif()
