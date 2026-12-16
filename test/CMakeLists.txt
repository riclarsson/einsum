# ein: the demo program, printing examples.
# einsum, eintra: tests for ein::sum and ein::tra; they fail on a wrong result.
foreach(name ein einsum eintra)
  add_executable(${name} ${name}.cpp)
  target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(${name} PRIVATE -Wall -Wextra)
  add_test(NAME ${name} COMMAND ${name})
endforeach()
