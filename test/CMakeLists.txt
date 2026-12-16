# ein: the demo program, printing examples.
# einsum, einadd, eintra: tests for ein::sum, ein::add and ein::tra; they fail
# on a wrong result.
# einkernel: ein::sum_kernel sending matrix products to BLAS; built only when
# CMake finds a BLAS library.
set(tests ein einsum einadd eintra)

find_package(BLAS)
if(BLAS_FOUND)
  list(APPEND tests einkernel)
endif()

foreach(name ${tests})
  add_executable(${name} ${name}.cpp)
  target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(${name} PRIVATE -Wall -Wextra -Wconversion
                                         -Wsign-conversion)
  add_test(NAME ${name} COMMAND ${name})
endforeach()

if(BLAS_FOUND)
  target_link_libraries(einkernel PRIVATE BLAS::BLAS)
endif()
