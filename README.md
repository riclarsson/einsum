# einsum
Header-file only [Einstein notation](https://en.wikipedia.org/wiki/Einstein_notation)
for std::mdspan and std::ranges.  Beyond the standard summation, it also supports transformations.

The header requires C++26 or later.  The required features are an implementation of
`std::mdspan` complete with `std::submdspan` (see below if your standard library lacks it).

# Interface

| API | Form | What it does |
|---|---|---|
| `ein::sum` | `ein::sum<"out", "in"...>(out, in...)`<br>`ein::sum<T, "in"...>(in...)` | Stores in `out` the product of the inputs, summed over the indices `out` lacks.  The second form has no output index and returns the result as a `T`. |
| `ein::add` | `ein::add<"out", "in"...>(out, in...)`<br>`ein::add<"out", "in"...>(out, b, in...)` | As `ein::sum`, but adds the result to `out`.  The second form scales `out` by `b` first. |
| `ein::tra` | `ein::tra<"out", "in"...>(out, f, in...)` | Stores in each element of `out` what `f` returns for what is left of the inputs. |
| `ein::sum_kernel` | `template <> struct ein::sum_kernel<{add, "out", "in"...}>` | Specialize it, with `value` set to `true` and a `static operator()`, to send a pattern to your own code, such as BLAS. |
| `ein::reorder_kernel` | `ein::reorder_kernel<Impl, add, "out", "in"...>` | A base for a `sum_kernel` specialization whose `Impl` takes the inputs in another order. |
| `ein::uses_kernel` | `ein::uses_kernel<add, "out", "in"...>()` | `true` at compile time when a kernel takes the pattern, or what the loops leave of it. |

`"out"` and `"in"...` are index strings, one letter per index, such as `"ij"`.  The inputs can come in any order,
except in the braces of a `sum_kernel` specialization, which take them in canonical order.  `add` says whether a
kernel adds to the output, as `ein::add` does, or overwrites it, as `ein::sum` does (see Kernels).

# How to use

There are multiple ways to use this library.  Below are some examples ranging from trivial to useful.
In all these examples, `x` is a `double`, `a` and `b` and `c` are `std::vector<double>`,
`A` and `B` and `C` are `std::mdspan` of a `double` with rank 2,
and `S` and `T` and `U` are `std::mdspan` of a `double` with rank 3.

Note that the size and shapes of the sized parameters are set before the call to the methods.

## Summing

```cpp
ein::sum<"", "i">(x, a);  // x is sum(a)
```

With a type in place of the output string, the result is returned as that type:

```cpp
auto d = ein::sum<double, "i", "i">(a, b);  // d is the dot product of a and b
```

## Copying

```cpp
ein::sum<"i", "i">(b, a);  // b = a;
```

## Transform

```cpp
ein::sum<"i", "i">(b, a | std::views::transform([](auto x) {
  return std::exp(-x);
}));  // b = exp(-a);
```

## Matrix-Vector multiplication

```cpp
ein::sum<"i", "ij", "j">(b, A, a);  // b = A * a;
```

## Matrix-Vector multiplication transform

```cpp
ein::sum<"i", "ij", "j">(b, A, a | std::views::transform([](auto x) {
  return std::exp(-x);
}));  // b = A * exp(-a);
```

## Matrix-Matrix multiplication

```cpp
ein::sum<"ik", "ij", "jk">(C, A, B);  // C = A * B;
```

## Tensors

Any rank works the same way: one index letter per dimension.

```cpp
ein::sum<"bik", "bij", "bjk">(U, S, T);  // U[b] = S[b] * T[b], a matrix product for each b
ein::sum<"il", "ijk", "jkl">(C, S, T);   // C[i, l] = sum over j and k of S[i, j, k] * T[j, k, l]
```

## Accumulating

`ein::add` takes the same arguments as `ein::sum` but adds to the output instead of overwriting it.
A value right after the output scales the output first.
With a scalar operand (index string `""`) as a factor, this covers BLAS-style `alpha` and `beta`:

```cpp
ein::add<"ik", "ij", "jk">(C, A, B);                    // C += A * B;
ein::add<"ik", "ij", "jk">(C, beta, A, B);              // C = beta * C + A * B;
ein::add<"ik", "", "ij", "jk">(C, beta, alpha, A, B);   // C = beta * C + alpha * A * B;
```

The scale has no index string of its own, so only the `""` tells `ein::add<"i", "ij", "j">(y, b, C, x)`
(`y = b * y + C * x`) apart from `ein::add<"i", "", "ij", "j">(y, a, C, x)` (`y += a * C * x`).
The scale's type joins the common type like an input's (see Mixed types).
Unlike BLAS, a `beta` of zero still reads the output, so a NaN already there stays NaN.

## Mixed types

Products are computed and summed in the common type of the output and the inputs (`std::common_type`),
and converted to the output's type once, when stored:

```cpp
auto n = ein::sum<int, "i">(std::vector{0.5, 0.5, 0.5, 0.5});  // n is 2: summed as double, then converted
```

Complex inputs into a real output do not compile, so an imaginary part is never dropped silently.

## What an operand can be

Each operand must fit its index string:

- `""`: a value, such as a `double` or a `std::complex<double>`, that is not a range or a `std::mdspan`.
- One index, such as `"i"`: a random-access range, such as a `std::vector` or a view of one, or a `std::mdspan` of rank 1.
- More indices: a `std::mdspan` with that many dimensions.

The output must also be writable: not `const`, and not a range or `std::mdspan` of `const` elements.
`ein::sum`, `ein::add` and `ein::tra` check this in their constraints, so a call that breaks it fails to compile
at the call, and the error says whether an input or the output failed, with the types and index strings involved.

## The order of the inputs

`ein::sum`, `ein::add` and `ein::tra` take their inputs in any order, so these two calls do the same:

```cpp
ein::sum<"j", "ij", "i">(c, A, a);  // c = A.T * a;
ein::sum<"j", "i", "ij">(c, a, A);  // c = A.T * a;
```

The function of `ein::tra` takes the inputs in the order the call writes them.  Kernels take them in one fixed order
for each pattern (see Kernels).

## Loop order and in-place use

`ein::sum`, `ein::add` and `ein::tra` choose the loop order at compile time from the `std::mdspan` layouts
(`std::layout_right` or `std::layout_left`), so that the innermost loop runs along contiguous memory.
Other layouts, such as `std::layout_stride`, keep the order the indices are written in.  `ein::tra` loops over the
output's indices only, in the same order, so its function is called in the order the output lies in memory.

When that order puts a summed index outside an output index, `ein::sum` sets the output to zero first
and then adds to it, unless a kernel takes the whole pattern (see Kernels).  An output can therefore also be an input only when nothing is summed, as in
`ein::sum<"i", "i", "i">(b, b, b)`.

## Complicated equation

```cpp
ein::tra<"i", "i", "i", "ji">(c, [](auto ai, auto bi, auto ATi) {
  double sumATi{};
  ein::sum<"", "j">(sumATi, ATi);
  return ai * sumATi + bi / sumATi;
}, a, b, A);  // c[i] = a[i] * sum(A.T[i]) + b[i] / sum(A.T[i]);
```

`ein::tra` loops over the output's indices only and calls the transform with what is
left of each operand: a single element of a vector, a smaller `std::mdspan` (index it,
it is not a range), or the whole operand if it lacks the index.  Above, `ATi` is the
column `A[:, i]`.

A transform that cannot take these fails to compile with a message that shows what each operand has left.

# Fixes that might be required before using the header

The header includes `<mdspan>` and uses several names from it, such as `std::submdspan`.
It is tested with GCC 16.  Apple clang 21's libc++ lacks `std::submdspan`.

The header was first written against the [reference implementation by the Kokkos team](https://github.com/kokkos/mdspan),
which puts these names in `std::experimental`.  To use that instead, include `<experimental/mdspan>` in place of
`<mdspan>` and change those names to their `std::experimental` versions.

# Using it from CMake

The header is the INTERFACE target `einsum::einsum`.  Linking it adds the directory of `ein.h` to the include path
and requires C++26:

```cmake
add_subdirectory(einsum)  # or FetchContent_MakeAvailable
target_link_libraries(app PRIVATE einsum::einsum)
```

Then `#include <ein.h>`.  The tests are built only when einsum is the top-level project.  It needs CMake 3.25.

# Tests

The `test/` folder holds the tests, which double as examples:

- `test/einsum.cpp` covers `ein::sum`: reductions, element-wise products, matrix products,
  traces and diagonals, outer products, rank-3 contractions, column-major layouts, and more.
- `test/einadd.cpp` covers `ein::add`, including BLAS-style `alpha` and `beta`.
- `test/eintra.cpp` covers `ein::tra`.
- `test/einkernel.cpp` covers `ein::sum_kernel`, `ein::reorder_kernel` and `ein::uses_kernel`, sending matrix
  products to BLAS and timing them against the loops.  It is built only when CMake finds a BLAS library.
- `test/ein.cpp` is a demo that prints its results.

```sh
cmake -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

CI (`.github/workflows/ci.yml`) does the same on every push and pull request, with GCC 16 and OpenBLAS in Debug and
Release, and fails on any warning.

# Origin and differences

This library is mostly based on the [numpy.einsum](https://numpy.org/devdocs/reference/generated/numpy.einsum.html) operations.
There are a few changes in notation and two severe limitations.

## Notation change

The change is in the way the notation is expressed.
For instance, the way matrix multiplication is written in `numpy` is:

```python
from numpy import einsum
...
c = einsum('ij,jh->ih', A, B)
```

This library writes the same operations as

```cpp
#include <ein.h>
...
ein::sum<"ih", "ij", "jh">(C, A, B);
```

## No type conversion or creation - sizes must be pre-set

The first limitation is that the `numpy` approach accepts any numpy-compatible type and creates the output,
while this header accepts `std::mdspan` for multi-dimensional arrays and random-access ranges with a size,
such as `std::vector` or a `std::views::transform` of one, for vectors.  It writes into an output you provide,
already sized.  The exception is a scalar result, which can be returned (see Summing).

Unbounded ranges, such as `std::views::iota(0)`, work when an operand before them in the call has the same
index and a size.

## No extension to all dimensions

The second limitation is that the `numpy` approach allows `...` notation to indicate that the operation is repeated.
The C++ header requires the indices for all dimensions to be set.

# How to optimize

`ein::sum` runs one loop nest over every index, so a product of three or more operands can cost far more than
the same product done in steps.  For n×n matrices, `ein::sum<"il", "ij", "jk", "kl">(D, A, B, C)` costs n⁴
multiplications, while two calls through a temporary n×n matrix `W` cost 2n³:

```cpp
ein::sum<"ik", "ij", "jk">(W, A, B);  // W = A * B
ein::sum<"il", "ik", "kl">(D, W, C);  // D = W * C
```

To find a good order of steps, give the same equation and the real shapes to
[`numpy.einsum_path`](https://numpy.org/doc/stable/reference/generated/numpy.einsum_path.html):

```python
import numpy as np
n = 100
A, B, C = np.empty((n, n)), np.empty((n, n)), np.empty((n, n))
path, info = np.einsum_path("ij,jk,kl->il", A, B, C, optimize="optimal")
print(info)
```

Each line under `current` in what it prints is one `ein::sum` call, with the output moved first:

```
scaling                  current                                remaining
--------------------------------------------------------------------------
   3                   jk,ij->ik                                kl,ik->il
   3                   ik,kl->il                                   il->il
```

Here `jk,ij->ik` is `ein::sum<"ik", "jk", "ij">(W, B, A)`, and `ik,kl->il` is `ein::sum<"il", "ik", "kl">(D, W, C)`.

To send common patterns, such as matrix-matrix and matrix-vector multiplication, to routines like BLAS,
specialize `ein::sum_kernel` (below).
You can see [my original implementation here](https://github.com/atmtools/arts/blob/main/src/core/matpack/matpack_einsum.h),
which makes use of such optimizations (and have extended the type system to also support `Eigen3`, among other things).

## Kernels: `ein::sum_kernel`

At each level of its loops, `ein::sum` looks at what is left of the pattern.  When `ein::sum_kernel` is specialized
for it with `value` set to `true`, the specialization's `operator()` does the rest at runtime in place of the loops.
`test/einkernel.cpp` sends matrix-vector and matrix-matrix products to BLAS (`dgemv` and `dgemm`) this way.

```cpp
template <>
struct ein::sum_kernel<{false, "i", "ij", "j"}> {
  static constexpr bool value = true;
  static void operator()(auto &&y, double beta, const auto &C, const auto &x) {
    // y = beta * y + C * x, for instance with dgemv
  }
};
```

The braces hold `add` and the pattern, `{add, out, in...}`, which `ein` keeps in its canonical form (below).  The
canonical form is the same for every renaming of the indices, so this specialization also takes
`ein::sum<"k", "kj", "j">(y, C, x)`.  A transpose, `"j", "i", "ij"`, is a different pattern.  It is also reached
inside larger patterns: `ein::sum<"mi", "mij", "mj">` calls it once for each `m` when the loops peel `m`
first, as they do for row-major operands.

The whole pattern is offered as the call gave it, before anything else is done, so `add` is `false` for `ein::sum`
and `true` for `ein::add`, with or without a scale.  Deeper in the loops, an `ein::sum` that has set its output to
zero first (see Loop order and in-place use) offers what is left with `add` set to `true`, as it does for each `b` of
a row-major `"bik", "bij", "bjk"`.  To catch both, specialize both.

`value` is read directly, so a specialization without it fails to compile.

`operator()` must be `static`.  `ein` calls it as `ein::sum_kernel<...>::operator()(...)` and never makes a kernel
object, so a kernel needs no constructor, and there is no kernel object to keep state in.  A call that reaches a kernel
whose `operator()` is not `static` fails to compile with a message that says so.

### The arguments of `operator()`

The kernel is called as `operator()(out, beta, inputs...)`:

- `out` is the output, or what is left of it at that level of the loops.
- `beta` is in the type the call sums in (see Mixed types): `0` from `ein::sum`, where the output must not be read,
  `1` from `ein::add` and from an `ein::sum` that has zeroed its output, and the scale from a scaled `ein::add`.
- `inputs` come in canonical order, whatever order the call gives them in, and so does what is left of a pattern
  deeper in the loops.  The specialization must write its inputs in canonical order, or it fails to compile, so
  `operator()` takes them in the order the specialization writes them.  To take them in another order, see
  `ein::reorder_kernel` below.

The canonical order is found like this: rename the indices `a`, `b`, `c`, ... in the order they first appear,
output first, and join the index strings with `,`.  Of all the orders of the inputs, the canonical one is the one whose
joined string sorts first.  As `,` sorts before any letter, scalar inputs (`""`) come first:

| Pattern | Canonical form | `operator()` gets |
|---|---|---|
| `"i", "ij", "j"` | `a,ab,b` | `(y, beta, C, x)` |
| `"j", "i", "ij"` | `a,b,ba` | `(y, beta, x, C)`: the vector first |
| `"i", "", "ij", "j"` | `a,,ab,b` | `(y, beta, alpha, C, x)` |
| `"ik", "ij", "jk"` | `ab,ac,cb` | `(C, beta, A, B)` |

A specialization with its inputs in another order, such as `{false, "i", "j", "ij"}`, fails to compile with a
message that says how to write it.  The braces are turned into the canonical form at compile time, so the compiler
reports the message as an uncaught exception.  Built without exceptions, the error only says that the inputs
are not in canonical order.

Inputs with the same role, such as the two inputs of `"i", "i", "i"`, keep the order of the call, so `operator()`
must take their types in either order.

### Another order: `ein::reorder_kernel`

When an implementation takes its inputs in another order, such as a BLAS-style routine that wants the matrix before
the vector, `ein::reorder_kernel<Impl, add, out, in...>` adapts it.  Write `in...` in the order `Impl`'s
`operator()` takes them, and inherit from `ein::reorder_kernel` in the specialization, whose braces stay in canonical
order:

```cpp
struct gemv_transposed {
  static void operator()(auto &&y, double beta, const auto &C, const auto &x) {
    // y = beta * y + C.T * x, for instance with dgemv
  }
};

template <>
struct ein::sum_kernel<{false, "j", "i", "ij"}>
    : ein::reorder_kernel<gemv_transposed, false, "j", "ij", "i"> {};
```

`ein::reorder_kernel` provides `value` and an `operator()` that gets the inputs in canonical order,
`(y, beta, x, C)`, and calls `Impl` with them in the order written, `(y, beta, C, x)`.  The order is fixed at compile
time, so this costs nothing at runtime.  `Impl`'s `operator()` must be `static` too.  A call that reaches the kernel
fails to compile if the pattern given to `ein::reorder_kernel` is not that of the specialization, if `Impl`'s
`operator()` is not `static`, or if `Impl` cannot take the operands.

### What `operator()` must accept

- The operands as they are at that level: what the call was given (a `std::vector`, a `std::mdspan`, a value) when
  the kernel takes the whole pattern, or `std::submdspan`s of it deeper in the loops, with whatever layout
  (`std::layout_right`, `std::layout_left`, padded or strided) and element type the call has.  Constrain `operator()`
  to what it handles: a call that reaches the pattern with anything else fails to compile, with a message that names
  the kernel.  The compiler's notes above it give the operands' types.
- The kernel only runs at runtime.  In a constant evaluation the loops run, as routines like BLAS are not `constexpr`.
- What `operator()` returns is ignored.
- Patterns with no output index, such as the dot product `"", "i", "i"`, reach a kernel too, with `out` a reference to
  the one result.  Below the level where no output index is left, the loops sum the rest without looking for kernels.

A specialization must be declared before the first call that reaches its pattern, in every file.  Otherwise the
same call does different things in different files.  Put the specializations in a header that includes `ein.h`,
and include that header instead.

### Several `operator()`s

The loops can hand a kernel slices whose layout no operand of the call has.  In `ein::sum<"mi", "mij", "j">` with a
column-major `y` and a row-major `C`, the loops fix `i` first, and the kernel for `"i", "ij", "j"` gets `C[:, i, :]`,
a padded matrix.  A kernel that only takes row- or column-major matrices then makes that call fail to compile.  To
take such operands too, give the kernel several `operator()`s, each constrained to what it handles.  Separate structs
can be combined into one:

```cpp
template <class M>
concept rowcol = std::same_as<typename M::layout_type, std::layout_right> or
                 std::same_as<typename M::layout_type, std::layout_left>;

struct blas_gemv {
  static void operator()(auto &&y, double beta, const rowcol auto &C, const auto &x) {
    // y = beta * y + C * x with dgemv
  }
};

struct loop_gemv {
  static void operator()(auto &&y, double beta, const auto &C, const auto &x) {
    // y = beta * y + C * x with loops, for padded or strided C
  }
};

struct gemv : blas_gemv, loop_gemv {
  using blas_gemv::operator();
  using loop_gemv::operator();
};

template <>
struct ein::sum_kernel<{false, "i", "ij", "j"}> : gemv {
  static constexpr bool value = true;
};
```

Where both fit, C++ calls the more constrained one, `blas_gemv`.  A combined struct can also be the `Impl` of
`ein::reorder_kernel`.

Write every `operator()` in the same form: `auto` parameters, with the concept in front of `auto` where there is one.
C++ prefers the more constrained of two templates only when they are written alike.  Written as
`template <rowcol M> static void operator()(auto &&y, double beta, const M &C, const auto &x)`, `blas_gemv` and
`loop_gemv` fit a row-major `C` equally well, so the call is ambiguous and fails to compile, as if no `operator()`
could take the operands.

## Checking for a kernel: `ein::uses_kernel`

```cpp
static_assert(ein::uses_kernel<false, "mi", "mij", "mj">());
```

`ein::uses_kernel<add, out, in...>()` is `true` when a specialization with that `add` takes the pattern itself, or what
is left of it once the loops have peeled some set of its indices.  It does not see the operands, so it tells
whether a kernel can be reached, not that a call reaches it: which indices the loops peel first follows the operands'
layouts, so with column-major operands the loops above peel `m` last and never call the kernel for `"i", "ij", "j"`.
Give the `add` that the call reaches the kernel with (see above).
