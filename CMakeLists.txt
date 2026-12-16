cmake_minimum_required(VERSION 3.25)
project(einsum VERSION 0.0.1 LANGUAGES CXX)

# The header as a target: linking einsum::einsum adds the directory of ein.h to
# the include path and requires C++26. The target itself is einsum_header, as
# einsum is the name of a test.
add_library(einsum_header INTERFACE)
add_library(einsum::einsum ALIAS einsum_header)
target_include_directories(einsum_header INTERFACE ${PROJECT_SOURCE_DIR})
target_compile_features(einsum_header INTERFACE cxx_std_26)

# The tests are built only when einsum is the top-level project, not when
# another project adds it with add_subdirectory or FetchContent.
if(PROJECT_IS_TOP_LEVEL)
  enable_testing()
  add_subdirectory(test)
endif()
