cmake_minimum_required(VERSION 3.14)
project(quillan.cpp VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Optimization and Architecture flags
if(MSVC)
    add_compile_options(/W3 /arch:AVX2 /MP)
    if(CMAKE_BUILD_TYPE STREQUAL "Release" OR NOT CMAKE_BUILD_TYPE)
        add_compile_options(/O2)
    endif()
else()
    add_compile_options(-O3 -Wall -Wextra -mavx2 -mfma -ffp-contract=off)
endif()

# Include directories
include_directories(include)

# Core Static Library
add_library(quillan STATIC
    src/quillan.cpp
)

target_include_directories(quillan PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Core Shared Library (quillan_shared.dll for Python Ctypes)
add_library(quillan_shared SHARED
    src/quillan.cpp
)
set_target_properties(quillan_shared PROPERTIES
    OUTPUT_NAME "quillan_shared"
    DEFINE_SYMBOL "QUILLAN_BUILD_DLL"
)
target_include_directories(quillan_shared PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# CLI Application
add_executable(quillan-cli
    src/main.cpp
)
target_link_libraries(quillan-cli PRIVATE quillan)

# Diagnostic tools
add_executable(safetensors_to_qbin
    tools/safetensors_to_qbin.cpp
)
target_include_directories(safetensors_to_qbin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(qbin_inspect
    tools/qbin_inspect.cpp
)
target_include_directories(qbin_inspect PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Test Suite
add_executable(test_engine
    tests/test_engine.cpp
)
target_link_libraries(test_engine PRIVATE quillan)

enable_testing()
add_test(NAME engine_parity_test COMMAND test_engine)

# Install targets
install(TARGETS quillan quillan-cli
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)
install(DIRECTORY include/ DESTINATION include)
