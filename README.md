# einsum
Header-file only [Einstein notation](https://en.wikipedia.org/wiki/Einstein_notation)
for std::mdspan and std::ranges.  Beyond the standard summation, it also supports transformations.

The header requires C++26 or later.  The required features are an implementation of
`std::mdspan` complete with `std::submdspan` (see below if your standard library lacks it).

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

## Loop order and in-place use

`ein::sum` and `ein::add` choose the loop order at compile time from the `std::mdspan` layouts
(`std::layout_right` or `std::layout_left`), so that the innermost loop runs along contiguous memory.
Other layouts, such as `std::layout_stride`, keep the order the indices are written in.

When that order puts a summed index outside an output index, `ein::sum` sets the output to zero first
and then adds to it.  An output can therefore also be an input only when nothing is summed, as in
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

# Fixes that might be required before using the header

The header includes `<mdspan>` and uses several names from it, such as `std::submdspan`.
It is tested with GCC 16.  Apple clang 21's libc++ lacks `std::submdspan`.

The header was first written against the [reference implementation by the Kokkos team](https://github.com/kokkos/mdspan),
which puts these names in `std::experimental`.  To use that instead, include `<experimental/mdspan>` in place of
`<mdspan>` and change those names to their `std::experimental` versions.

# Tests

The `test/` folder holds the tests, which double as examples:

- `test/einsum.cpp` covers `ein::sum`: reductions, element-wise products, matrix products,
  traces and diagonals, outer products, rank-3 contractions, column-major layouts, and more.
- `test/einadd.cpp` covers `ein::add`, including BLAS-style `alpha` and `beta`.
- `test/eintra.cpp` covers `ein::tra`.
- `test/ein.cpp` is a demo that prints its results.

```sh
cmake -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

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

Here `jk,ij->ik` is `ein::sum<"ik", "jk", "ij">(W, B, A)` and `ik,kl->il` is `ein::sum<"il", "ik", "kl">(D, W, C)`.

It is recommended to have a look at the `sum_` internal method if you need optimizations of some common patterns.
It is quite trivial to add things like matrix-matrix and matrix-vector multiplication routines that use Lapack in there.
You can see [my original implementation here](https://github.com/atmtools/arts/blob/main/src/core/matpack/matpack_einsum.h),
which makes use of such optimizations (and have extended the type system to also support `Eigen3`, among other things).
