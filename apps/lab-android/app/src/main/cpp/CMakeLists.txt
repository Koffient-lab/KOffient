cmake_minimum_required(VERSION 3.22)
project(koffient_lab C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT LLAMA_DIR)
    message(FATAL_ERROR "LLAMA_DIR is not set (llama.cpp source tree, tag b12199)")
endif()

# Same engine build as the phone measurements (docs/models/METHODOLOGY.md): dotprod + fp16, no i8mm,
# no KleidiAI, no OpenMP, CPU repack on. Only the library and common utils are built.
set(BUILD_SHARED_LIBS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON    ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES  OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP       OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL         OFF CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS      OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL            OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE           OFF CACHE BOOL "" FORCE)
set(GGML_CPU_ARM_ARCH     "armv8.2-a+dotprod+fp16" CACHE STRING "" FORCE)
set(GGML_OPENMP           OFF CACHE BOOL "" FORCE)
set(GGML_CPU_KLEIDIAI     OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE        OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL       OFF CACHE BOOL "" FORCE)

# The app is always built optimised (the release variant); keep the engine optimised in any case.
if(NOT CMAKE_BUILD_TYPE OR CMAKE_BUILD_TYPE STREQUAL "Debug")
    add_compile_options(-O2)
endif()

add_subdirectory(${LLAMA_DIR} llama-build)

add_library(koffient_lab SHARED lab_jni.cpp)
if(NOT KOFFIENT_CORE_LIBRARY OR NOT KOFFIENT_CORE_INCLUDE_DIR)
    message(FATAL_ERROR "Rust Core library/include paths are required; build through Gradle or provide both")
endif()
add_library(koffient_core STATIC IMPORTED)
set_target_properties(koffient_core PROPERTIES IMPORTED_LOCATION "${KOFFIENT_CORE_LIBRARY}")
target_include_directories(koffient_lab PRIVATE "${KOFFIENT_CORE_INCLUDE_DIR}")
target_compile_definitions(koffient_lab PRIVATE KOFFIENT_USE_CORE=1)
target_link_libraries(koffient_lab PRIVATE koffient_core)
target_link_libraries(koffient_lab PRIVATE llama llama-common android log)
