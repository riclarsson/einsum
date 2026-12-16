# ein: the demo program, printing examples.
# einsum, einadd, eintra: tests for ein::sum, ein::add and ein::tra; they fail
# on a wrong result.
foreach(name ein einsum einadd eintra)
  add_executable(${name} ${name}.cpp)
  target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(${name} PRIVATE -Wall -Wextra -Wconversion
                                         -Wsign-conversion)
  add_test(NAME ${name} COMMAND ${name})
endforeach()
