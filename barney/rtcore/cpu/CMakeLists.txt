# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
# CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if (APPLE AND ${CMAKE_SYSTEM_PROCESSOR} STREQUAL "arm64")
  set(COMPILE_FOR_ARM ON)
elseif (UNIX AND ${CMAKE_SYSTEM_PROCESSOR} STREQUAL "aarch64")
  set(COMPILE_FOR_ARM ON)
else()
  set(COMPILE_FOR_ARM OFF)
endif()

if (BARNEY_USE_SYSTEM_EMBREE)
  find_package(embree 4.4.0 REQUIRED)
  message("#barney: using system embree, version ${EMBREE_VERSION}")
else()

set(EMBREE_GEOMETRY_CURVE OFF)
set(EMBREE_GEOMETRY_POINT OFF)
option(EMBREE_GEOMETRY_CURVE          "" OFF)
option(EMBREE_GEOMETRY_GRID           "" OFF)
option(EMBREE_GEOMETRY_INSTANCE       "" ON)
option(EMBREE_GEOMETRY_INSTANCE_ARRAY "" ON)
#option(EMBREE_GEOMETRY_POINT          "" ON)
option(EMBREE_GEOMETRY_QUAD           "" ON)
option(EMBREE_GEOMETRY_SUBDIVISION    "" OFF)
option(EMBREE_GEOMETRY_TRIANGLE       "" ON)
option(EMBREE_GEOMETRY_USER           "" ON)
if (COMPILE_FOR_ARM)
  option(EMBREE_ISA_NEON           "" OFF)
  option(EMBREE_ISA_NEON2X         "" ON)
else()
  option(EMBREE_ISA_AVX            "" OFF)
  option(EMBREE_ISA_AVX2           "" OFF)
  option(EMBREE_ISA_AVX512         "" OFF)
  option(EMBREE_ISA_SSE42          "" ON)
  option(EMBREE_ISA_SSE2           "" OFF)
endif()
option(EMBREE_ISPC_SUPPORT             "" OFF)
option(EMBREE_STATIC_LIB               "" ON)
option(EMBREE_STAT_COUNTERS            "" OFF)
option(EMBREE_SYCL_SUPPORT             "" OFF)
option(EMBREE_TUTORIALS                "" OFF)
option(EMBREE_TUTORIALS_GLFW           "" OFF)
set(EMBREE_TASKING_SYSTEM "INTERNAL" CACHE STRING "" FORCE)
set(EMBREE_MAX_INSTANCE_LEVEL_COUNT "1" CACHE STRING "" FORCE)
set(EMBREE_API_NAMESPACE embree_for_barney CACHE STRING "" FORCE)
# embree's CMakeLists configures several files (kernels/config.h,
# kernels/hash.h, include/embree4/rtcore_config.h, kernels/export.*.map)
# into its *source* tree. To keep the submodule untouched (and allow
# building from a read-only source tree) we build embree from a copy
# of its sources inside our build dir. file(COPY) only re-copies files
# whose timestamps changed, so re-configuring does not trigger
# rebuilds. Note the copy is refreshed only when cmake re-runs.
set(BARNEY_EMBREE_SOURCE_DIR ${CMAKE_CURRENT_BINARY_DIR}/embree-src)
file(COPY ${PROJECT_SOURCE_DIR}/submodules/embree/
  DESTINATION ${BARNEY_EMBREE_SOURCE_DIR}
  # don't inherit permissions: a read-only source would otherwise give
  # a read-only copy that embree cannot write into, either
  FILE_PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ
  DIRECTORY_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
                        GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE
  # (regexes match full paths; anchor at the embree root so that,
  # e.g., kernels/bvh/builders is not caught by '/build')
  REGEX "/submodules/embree/(\\.git|build[^/]*|doc|tutorials)$" EXCLUDE
  REGEX "/submodules/embree/tests/(models|primitives)$" EXCLUDE
  # files embree generates; may exist in checkouts configured in-source
  REGEX "/submodules/embree/kernels/(config\\.h|hash\\.h|export\\.(linux|macosx)\\.map)$" EXCLUDE
  REGEX "/submodules/embree/include/embree4/rtcore_config\\.h$" EXCLUDE
)
add_subdirectory(${BARNEY_EMBREE_SOURCE_DIR}
  builddir_rtc_embree EXCLUDE_FROM_ALL)
add_library(embree_local INTERFACE)
target_link_libraries(embree_local INTERFACE embree tasking)
rtc_library_properties(embree)
rtc_library_properties(tasking)
rtc_library_properties(sys)
target_compile_definitions(embree_local INTERFACE TASKING_INTERNAL)
target_include_directories(embree_local INTERFACE
  ${BARNEY_EMBREE_SOURCE_DIR}/
  ${BARNEY_EMBREE_SOURCE_DIR}/common
)
target_include_directories(embree PRIVATE
  ${BARNEY_EMBREE_SOURCE_DIR}/
  ${BARNEY_EMBREE_SOURCE_DIR}/common
)
target_include_directories(tasking PRIVATE
  ${BARNEY_EMBREE_SOURCE_DIR}/
  ${BARNEY_EMBREE_SOURCE_DIR}/common
)
if (WIN32)
  # (C++ only: these propagate to everything linking barney, and nvcc
  # would take '/D...' for input files)
  target_compile_options(embree_local
    INTERFACE
    "$<$<COMPILE_LANGUAGE:CXX>:/D__SSE__;/D__SSE2__;/D__SSE3__;/D__SSSE3__;/D__SSE4_1__;/D__SSE4_2__>"
  )
  rtc_library_properties(embree_local)
elseif(COMPILE_FOR_ARM)
  target_compile_options(embree_local
    INTERFACE
    -flax-vector-conversions -fsigned-char
  )
endif()
endif()

add_library(barney_rtc_cpu STATIC
  Float16.cpp
  Compute.cpp
  Device.cpp
  Buffer.cpp
  Texture.cpp
  GeomType.cpp
  Geom.cpp
  Triangles.cpp
  UserGeom.cpp
  Group.cpp
  Denoiser.cpp
)
if (BARNEY_USE_SYSTEM_EMBREE)
  target_compile_definitions(barney_rtc_cpu PUBLIC
    -DBARNEY_EXTERNAL_EMBREE=1
  )
  target_link_libraries(barney_rtc_cpu PUBLIC
    embree
    barney_config_cpu
  )
else()
  target_link_libraries(barney_rtc_cpu PUBLIC
    embree_local
    barney_config_cpu
  )
endif()

# add current list dir so barney native can find/include barney_rtc.h
# without having to know which rtc directory is being used.
target_include_directories(barney_rtc_cpu PUBLIC
  ${CMAKE_CURRENT_LIST_DIR}
)
rtc_library_properties(barney_rtc_cpu)
if (BARNEY_OIDN_EMBREE)
  target_link_libraries(barney_rtc_cpu PUBLIC OpenImageDenoise)
endif()
target_link_libraries(barney_rtc_cpu PUBLIC
  $<BUILD_INTERFACE:cuBQL_cpu_float3_static>
)

# macro(rtc_configure_source)
#   foreach(src ${ARGN})
#     get_filename_component(ext "${src}" EXT)
#     if (ext STREQUAL ".cu")
#       set_source_files_properties(${src} PROPERTIES
#         LANGUAGE CXX
#       )
#     endif()
#   endforeach()
# endmacro()

