# Cross-platform build (Windows and Linux). The Makefile stays the reference
# Linux build; this produces the same layout: <build>/engine[.exe] next to
# <build>/spv/*.spv.
#
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build
#
# Needs a C++20 compiler and the Vulkan SDK (headers, loader and glslc).
cmake_minimum_required(VERSION 3.20)
project(shifter780m LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(SHIFTER_BUILD_BENCH "Build the kernel microbenchmarks" ON)
option(SHIFTER_BUILD_CONVERTERS "Build the SHI4 checkpoint converters" OFF)

find_package(Vulkan REQUIRED)
find_package(Threads REQUIRED)
find_program(GLSLC glslc HINTS "${Vulkan_GLSLC_EXECUTABLE}" "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
             REQUIRED)

# Executables go to the top of the build tree for every configuration, so
# serve.py finds build/engine.exe and the engine finds spv/ beside itself.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${cfg} "${CMAKE_BINARY_DIR}")
endforeach()

if(MSVC)
  add_compile_options(/W3 /EHsc /utf-8 /bigobj)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  add_compile_options(-Wall -Wextra -Wshadow -Wno-missing-field-initializers)
endif()
if(MINGW)
  # No libstdc++/winpthread DLLs to ship next to engine.exe.
  add_link_options(-static)
endif()

# ---- Vulkan + OS layer shared by the engine, benchmarks and converters ----
add_library(shifter_vk STATIC src/vk.cpp src/platform.cpp)
target_include_directories(shifter_vk PUBLIC src)
target_link_libraries(shifter_vk PUBLIC Vulkan::Vulkan Threads::Threads)

# ---- Engine ----
add_executable(engine
  src/checkpoint.cpp src/exl3_loader.cpp src/model.cpp src/prefill.cpp src/inkling.cpp
  src/qwen4.cpp src/vision.cpp src/dspark.cpp src/spec.cpp src/sampler.cpp src/serve.cpp
  src/main.cpp)
target_include_directories(engine PRIVATE third_party)
target_link_libraries(engine PRIVATE shifter_vk)
if(WIN32)
  # UTF-8 code page (model paths with non-ASCII characters) and long paths.
  target_sources(engine PRIVATE platform/windows/engine.rc)
  if(MSVC)
    target_link_options(engine PRIVATE /MANIFEST:NO)
  endif()
endif()

# ---- Shaders: same glslc flags as src/shaders/build.sh ----
# Windows builds add SHIFTER_LLPC: source-level workarounds for AMD's Windows
# shader compiler. Without it the SPIR-V is identical to the Makefile build.
option(SHIFTER_LLPC_WORKAROUNDS "Compile shaders with workarounds for AMD's Windows driver" ${WIN32})
set(SHADER_DEFINES)
if(SHIFTER_LLPC_WORKAROUNDS)
  list(APPEND SHADER_DEFINES -DSHIFTER_LLPC=1)
endif()
file(GLOB SHADER_SOURCES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/shaders/*.comp")
file(GLOB SHADER_INCLUDES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/shaders/*.glsl")
set(SPV_DIR "${CMAKE_BINARY_DIR}/spv")
set(SPV_FILES)
foreach(src ${SHADER_SOURCES})
  get_filename_component(name "${src}" NAME_WE)
  set(out "${SPV_DIR}/${name}.spv")
  add_custom_command(
    OUTPUT "${out}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${SPV_DIR}"
    COMMAND "${GLSLC}" --target-env=vulkan1.3 -O ${SHADER_DEFINES} "-I${CMAKE_SOURCE_DIR}/src/shaders" "${src}" -o "${out}"
    DEPENDS "${src}" ${SHADER_INCLUDES}
    VERBATIM)
  list(APPEND SPV_FILES "${out}")
endforeach()
add_custom_target(shaders ALL DEPENDS ${SPV_FILES})

# ---- Kernel microbenchmarks ----
if(SHIFTER_BUILD_BENCH)
  foreach(b bench_attn bench_fa bench_gemm_vk bench_moe_vk bench_fold bench_mem bench_barrier bench_gemv)
    add_executable(${b} bench/${b}.cpp)
    target_link_libraries(${b} PRIVATE shifter_vk)
  endforeach()
endif()

# ---- Checkpoint converters (GGUF -> SHI4) ----
if(SHIFTER_BUILD_CONVERTERS)
  foreach(t convert_inkling_shi4 convert_qwen4_shi4)
    add_executable(${t} tools/${t}.cpp src/vk_fit.cpp)
    target_include_directories(${t} PRIVATE third_party)
    target_link_libraries(${t} PRIVATE shifter_vk)
  endforeach()
endif()
