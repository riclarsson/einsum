// Tests and examples for ein::sum_kernel.
//
// Specializing ein::sum_kernel for a pattern hands that pattern to the
// specialization at runtime, wherever the loops of ein::sum and ein::add meet
// it: "i", "ij", "j" as the whole call, or once per m inside "mi", "mij", "mj".
// Here the matrix-vector and matrix-matrix products go to BLAS (dgemv and
// dgemm) for double mdspans with layout_right or layout_left, and dot products
// to ddot.
//
// The kernel is called as operator()(out, beta, inputs...), with beta 0 to
// overwrite, 1 to add, or the scale of ein::add, and the inputs in the order of
// the pattern's canonical form, which is the order written here.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <mdspan>
#include <print>
#include <type_traits>
#include <vector>

#include "check.h"
#include "ein.h"

// The Fortran BLAS interface: every argument by pointer, matrices column-major.
extern "C" {
void   dgemv_(const char   *trans,
              const int    *m,
              const int    *n,
              const double *alpha,
              const double *a,
              const int    *lda,
              const double *x,
              const int    *incx,
              const double *beta,
              double       *y,
              const int    *incy);
void   dgemm_(const char   *transa,
              const char   *transb,
              const int    *m,
              const int    *n,
              const int    *k,
              const double *alpha,
              const double *a,
              const int    *lda,
              const double *b,
              const int    *ldb,
              const double *beta,
              double       *c,
              const int    *ldc);
double ddot_(const int *n, const double *x, const int *incx, const double *y, const int *incy);
}

namespace {
// How often each kernel ran, so the tests can tell BLAS from the loops, and
// the beta of the last BLAS call: 0 when the output was not zeroed first.
int    gemv_calls = 0;
int    gemm_calls = 0;
int    dot_calls  = 0;
double last_beta  = -1;

// The same for the axpy kernel, with the scalar of its last call.
int    axpy_calls  = 0;
double last_scalar = 0;

// The mdspans the kernels take: double elements of rank r, and for matrices a
// layout BLAS reads directly.
template <class X, std::size_t r>
concept dspan = ein::detail::mdspan_<X, r> and
                std::same_as<std::remove_const_t<typename std::remove_cvref_t<X>::element_type>, double>;

template <class X> constexpr bool row_major =
    std::same_as<typename std::remove_cvref_t<X>::layout_type, std::layout_right>;

template <class X>
concept matrix =
    dspan<X, 2> and (row_major<X> or std::same_as<typename std::remove_cvref_t<X>::layout_type, std::layout_left>);

// BLAS takes its sizes as int.
int int_(std::size_t n) { return static_cast<int>(n); }

// BLAS reads matrices column-major, so to it a row-major X is X^T. The flag
// that makes BLAS use X, or X^T with transpose, and X's leading dimension.
template <class X> char trans_(bool transpose) { return row_major<X> != transpose ? 'T' : 'N'; }
template <class X> int  ld_(const X &x) { return std::max(1, int_(row_major<X> ? x.stride(0) : x.stride(1))); }

// y = beta y + alpha C x by dgemv.
void gemv(auto &&y, double beta, double alpha, const auto &C, const auto &x) {
  using M = std::remove_cvref_t<decltype(C)>;
  ++gemv_calls;
  last_beta      = beta;
  const char t   = trans_<M>(false);
  const int  m   = int_(row_major<M> ? C.extent(1) : C.extent(0));
  const int  n   = int_(row_major<M> ? C.extent(0) : C.extent(1));
  const int  lda = ld_(C), incx = int_(x.stride(0)), incy = int_(y.stride(0));
  dgemv_(&t, &m, &n, &alpha, C.data_handle(), &lda, x.data_handle(), &incx, &beta, y.data_handle(), &incy);
}

// C = beta C + alpha A B by dgemm. For a row-major C, BLAS computes the
// column-major C^T = B^T A^T instead.
void gemm(auto &&C, double beta, double alpha, const auto &A, const auto &B) {
  using MC = std::remove_cvref_t<decltype(C)>;
  using MA = std::remove_cvref_t<decltype(A)>;
  using MB = std::remove_cvref_t<decltype(B)>;
  ++gemm_calls;
  last_beta   = beta;
  const int k = int_(A.extent(1)), ldc = ld_(C);
  if constexpr (row_major<MC>) {
    const char ta = trans_<MB>(true), tb = trans_<MA>(true);
    const int  m = int_(C.extent(1)), n = int_(C.extent(0));
    const int  lda = ld_(B), ldb = ld_(A);
    dgemm_(&ta, &tb, &m, &n, &k, &alpha, B.data_handle(), &lda, A.data_handle(), &ldb, &beta, C.data_handle(), &ldc);
  } else {
    const char ta = trans_<MA>(false), tb = trans_<MB>(false);
    const int  m = int_(C.extent(0)), n = int_(C.extent(1));
    const int  lda = ld_(A), ldb = ld_(B);
    dgemm_(&ta, &tb, &m, &n, &k, &alpha, A.data_handle(), &lda, B.data_handle(), &ldb, &beta, C.data_handle(), &ldc);
  }
}

// The kernels: without and with a scalar factor alpha (index string "").
// Operands outside these mdspans fail to compile when they reach the pattern.
struct gemv_kernel {
  static constexpr bool value = true;
  static void           operator()(dspan<1> auto &&y, double beta, const matrix auto &C, const dspan<1> auto &x) {
    gemv(y, beta, 1.0, C, x);
  }
  static void operator()(dspan<1> auto &&y, double beta, double alpha, const matrix auto &C, const dspan<1> auto &x) {
    gemv(y, beta, alpha, C, x);
  }
};

struct gemm_kernel {
  static constexpr bool value = true;
  static void           operator()(matrix auto &&C, double beta, const matrix auto &A, const matrix auto &B) {
    gemm(C, beta, 1.0, A, B);
  }
  static void operator()(matrix auto &&C, double beta, double alpha, const matrix auto &A, const matrix auto &B) {
    gemm(C, beta, alpha, A, B);
  }
};

// A matrix's transpose on the same memory: row-major becomes column-major.
template <class M> auto transposed(const M &C) {
  using T = typename M::element_type;
  using E = std::dextents<std::size_t, 2>;
  if constexpr (row_major<M>)
    return std::mdspan<T, E, std::layout_left>(C.data_handle(), C.extent(1), C.extent(0));
  else
    return std::mdspan<T, E, std::layout_right>(C.data_handle(), C.extent(1), C.extent(0));
}

// y = beta y + C^T x by dgemv, written for "j", "ij", "i": the matrix before
// the vector, as BLAS takes them. The canonical order "j", "i", "ij" puts the
// vector first, so this goes through ein::reorder_kernel.
struct gemv_transposed {
  static void operator()(dspan<1> auto &&y, double beta, const matrix auto &C, const dspan<1> auto &x) {
    gemv(y, beta, 1.0, transposed(C), x);
  }
};

// y = beta y + s x by plain loops: what is left of an outer product once its
// loops have peeled a row or a column. The scalar comes before the vector, so
// a call that gave them the other way round would not compile.
struct axpy_kernel {
  static constexpr bool value = true;
  static void           operator()(auto &&y, double beta, double s, const auto &x) {
    ++axpy_calls;
    last_scalar = s;
    for (std::size_t i = 0; i < y.extent(0); ++i) y[i] = s * x[i] + (beta == 0.0 ? 0.0 : beta * y[i]);
  }
};

// out = beta out + x . y by ddot. The pattern has no output index, so out is
// a reference to the one result.
struct dot_kernel {
  static constexpr bool value = true;
  static void           operator()(double &out, double beta, const dspan<1> auto &x, const dspan<1> auto &y) {
    ++dot_calls;
    last_beta      = beta;
    const int    n = int_(x.extent(0)), incx = int_(x.stride(0)), incy = int_(y.stride(0));
    const double d = ddot_(&n, x.data_handle(), &incx, y.data_handle(), &incy);
    out            = d + (beta == 0.0 ? 0.0 : beta * out);
  }
};

// form_ is the canonical form of a pattern. Other index names give the same
// canonical form, and so the same kernel. The specializations below must
// write their inputs in canonical order, or they fail to compile, so their
// operator()s take the inputs in the order written.
static_assert(ein::detail::form_(ein::detail::pattern_{false, "k", "kj", "j"}) == "a,ab,b");
static_assert(std::same_as<ein::sum_kernel<{false, "k", "kj", "j"}>, ein::sum_kernel<{false, "i", "ij", "j"}>>);

// Print the canonical forms of the patterns the kernels take.
void print_patterns() {
  std::println("einkernel: gemv takes {} and {}, gemm takes {} and {}",
               ein::detail::form_(ein::detail::pattern_{true, "i", "ij", "j"}),
               ein::detail::form_(ein::detail::pattern_{true, "i", "", "ij", "j"}),
               ein::detail::form_(ein::detail::pattern_{true, "ik", "ij", "jk"}),
               ein::detail::form_(ein::detail::pattern_{true, "ik", "", "ij", "jk"}));
}
}  // namespace

// add is false when ein::sum overwrites the output, and true for ein::add or
// deeper in the loops of an ein::sum that has zeroed the output first, so
// both are specialized.
template <> struct ein::sum_kernel<{false, "i", "ij", "j"}> : gemv_kernel {};
template <> struct ein::sum_kernel<{true, "i", "ij", "j"}> : gemv_kernel {};
template <> struct ein::sum_kernel<{false, "i", "", "ij", "j"}> : gemv_kernel {};
template <> struct ein::sum_kernel<{true, "i", "", "ij", "j"}> : gemv_kernel {};
template <> struct ein::sum_kernel<{false, "ik", "ij", "jk"}> : gemm_kernel {};
template <> struct ein::sum_kernel<{true, "ik", "ij", "jk"}> : gemm_kernel {};
template <> struct ein::sum_kernel<{false, "ik", "", "ij", "jk"}> : gemm_kernel {};
template <> struct ein::sum_kernel<{true, "ik", "", "ij", "jk"}> : gemm_kernel {};
template <> struct ein::sum_kernel<{false, "i", "", "i"}> : axpy_kernel {};
template <> struct ein::sum_kernel<{false, "", "i", "i"}> : dot_kernel {};

// The transposed product: the specialization is in canonical order, and
// ein::reorder_kernel hands its inputs to gemv_transposed in the order written there.
template <> struct ein::sum_kernel<{false, "j", "i", "ij"}>
    : ein::reorder_kernel<gemv_transposed, false, "j", "ij", "i"> {};

namespace {
using vec   = std::vector<double>;
using rvec  = std::mdspan<double, std::dextents<std::size_t, 1>>;
using crvec = std::mdspan<const double, std::dextents<std::size_t, 1>>;
using rmat  = std::mdspan<double, std::dextents<std::size_t, 2>>;
using crmat = std::mdspan<const double, std::dextents<std::size_t, 2>>;
using lmat  = std::mdspan<double, std::dextents<std::size_t, 2>,
                          std::layout_left>;  // column-major
using clmat = std::mdspan<const double, std::dextents<std::size_t, 2>, std::layout_left>;

// Deterministic data with no symmetry, so mixed-up indices change the result.
vec data(std::size_t n, double seed) {
  vec v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = std::cos(seed + 0.7 * static_cast<double>(i));
  return v;
}

// C x by plain loops.
vec matvec(const auto &C, const auto &x) {
  vec y(C.extent(0));
  for (std::size_t i = 0; i < C.extent(0); ++i)
    for (std::size_t j = 0; j < C.extent(1); ++j) y[i] += C[i, j] * x[j];
  return y;
}

// A B by plain loops, stored row by row.
vec matmul(const auto &A, const auto &B) {
  vec AB(A.extent(0) * B.extent(1));
  for (std::size_t i = 0; i < A.extent(0); ++i)
    for (std::size_t j = 0; j < A.extent(1); ++j)
      for (std::size_t k = 0; k < B.extent(1); ++k) AB[i * B.extent(1) + k] += A[i, j] * B[j, k];
  return AB;
}

// The elements of a matrix row by row, whatever its layout.
vec rows(const auto &M) {
  vec out;
  for (std::size_t i = 0; i < M.extent(0); ++i)
    for (std::size_t j = 0; j < M.extent(1); ++j) out.push_back(M[i, j]);
  return out;
}

// A row-major matrix times a vector is one dgemv, which overwrites y (beta 0),
// whatever the indices are called.
void gemv_row_major() {
  constexpr std::size_t m = 3, n = 4;
  const vec             Cs = data(m * n, 0.3), xs = data(n, 1.7);
  const crmat           C(Cs.data(), m, n);
  const crvec           x(xs.data(), n);
  const vec             want = matvec(C, x);

  gemv_calls = 0;
  vec ys(m, 99.0);
  ein::sum<"i", "ij", "j">(rvec(ys.data(), m), C, x);
  check::near(gemv_calls, 1);
  check::near(ys, want);

  ys.assign(m, 99.0);
  ein::sum<"k", "kj", "j">(rvec(ys.data(), m), C, x);
  check::near(gemv_calls, 2);
  check::near(ys, want);

  // A call may give the inputs in any order; the kernel gets C before x.
  ys.assign(m, 99.0);
  ein::sum<"i", "j", "ij">(rvec(ys.data(), m), x, C);
  check::near(gemv_calls, 3);
  check::near(ys, want);
}

// With a column-major matrix the loops would run j outside i, so ein::sum
// would zero y first. The kernel takes the whole pattern before that, so it
// overwrites y (beta 0): one dgemv and no zeroing.
void gemv_column_major() {
  constexpr std::size_t m = 3, n = 4;
  const vec             Cs = data(m * n, 0.3), xs = data(n, 1.7);
  const clmat           C(Cs.data(), m, n);
  const crvec           x(xs.data(), n);

  gemv_calls = 0;
  vec ys(m, 99.0);
  ein::sum<"i", "ij", "j">(rvec(ys.data(), m), C, x);
  check::near(gemv_calls, 1);
  check::near(last_beta, 0.0);
  check::near(ys, matvec(C, x));
}

// y = beta y + alpha C x in one call is one dgemv with that alpha and beta.
void gemv_scaled() {
  constexpr std::size_t m = 3, n = 4;
  const vec             Cs = data(m * n, 0.3), xs = data(n, 1.7), y0 = data(m, 2.1);
  const crmat           C(Cs.data(), m, n);
  const crvec           x(xs.data(), n);
  const vec             Cx    = matvec(C, x);
  constexpr double      alpha = 2.0, beta = -0.5;

  gemv_calls = 0;
  vec ys     = y0, want(m);
  ein::add<"i", "", "ij", "j">(rvec(ys.data(), m), beta, alpha, C, x);
  for (std::size_t i = 0; i < m; ++i) want[i] = beta * y0[i] + alpha * Cx[i];
  check::near(gemv_calls, 1);
  check::near(ys, want);

  // Without alpha, and without beta.
  ys = y0;
  ein::add<"i", "ij", "j">(rvec(ys.data(), m), beta, C, x);
  for (std::size_t i = 0; i < m; ++i) want[i] = beta * y0[i] + Cx[i];
  check::near(gemv_calls, 2);
  check::near(ys, want);

  ys = y0;
  ein::add<"i", "ij", "j">(rvec(ys.data(), m), C, x);
  for (std::size_t i = 0; i < m; ++i) want[i] = y0[i] + Cx[i];
  check::near(gemv_calls, 3);
  check::near(ys, want);
}

// Inside a larger pattern: "mi", "mij", "mj" is one dgemv for each m.
void gemv_batched() {
  constexpr std::size_t b = 3, m = 2, n = 4;
  const vec             Cs = data(b * m * n, 0.3), xs = data(b * n, 1.7);
  const std::mdspan     C(Cs.data(), b, m, n);
  const std::mdspan     X(xs.data(), b, n);

  gemv_calls = 0;
  vec ys(b * m), want(b * m);
  ein::sum<"mi", "mij", "mj">(std::mdspan(ys.data(), b, m), C, X);
  for (std::size_t s = 0; s < b; ++s)
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t j = 0; j < n; ++j) want[s * m + i] += C[s, i, j] * X[s, j];
  check::near(gemv_calls, int_(b));
  check::near(ys, want);
}

// A matrix product is one dgemm, for any mix of row- and column-major. The
// row-major loops would sum j outside k and zero C first, but the kernel
// takes the whole pattern before that and overwrites C (beta 0).
void gemm_layouts() {
  constexpr std::size_t m = 2, p = 3, n = 4;
  const vec             As = data(m * p, 0.2), Bs = data(p * n, 0.9);

  gemm_calls = 0;
  const crmat A(As.data(), m, p), B(Bs.data(), p, n);
  vec         Cs(m * n, 99.0);
  ein::sum<"ik", "ij", "jk">(rmat(Cs.data(), m, n), A, B);
  check::near(gemm_calls, 1);
  check::near(last_beta, 0.0);
  check::near(Cs, matmul(A, B));

  const clmat lA(As.data(), m, p);
  const lmat  lC(Cs.data(), m, n);
  ein::sum<"ik", "ij", "jk">(lC, lA, B);
  check::near(gemm_calls, 2);
  check::near(rows(lC), matmul(lA, B));

  const clmat lB(Bs.data(), p, n);
  ein::sum<"ik", "ij", "jk">(rmat(Cs.data(), m, n), A, lB);
  check::near(gemm_calls, 3);
  check::near(Cs, matmul(A, lB));
}

// C = beta C + alpha A B in one call is one dgemm with that alpha and beta.
void gemm_scaled() {
  constexpr std::size_t m = 2, p = 3, n = 4;
  const vec             As = data(m * p, 0.2), Bs = data(p * n, 0.9), C0 = data(m * n, 3.3);
  const crmat           A(As.data(), m, p), B(Bs.data(), p, n);
  const vec             AB    = matmul(A, B);
  constexpr double      alpha = 2.0, beta = -0.5;

  gemm_calls = 0;
  vec Cs     = C0, want(m * n);
  ein::add<"ik", "", "ij", "jk">(rmat(Cs.data(), m, n), beta, alpha, A, B);
  for (std::size_t i = 0; i < m * n; ++i) want[i] = beta * C0[i] + alpha * AB[i];
  check::near(gemm_calls, 1);
  check::near(Cs, want);
}

// Inside a larger pattern: "bik", "bij", "bjk" is one dgemm for each b. No
// kernel takes the whole pattern, whose loops sum j outside k, so ein::sum
// zeroes C first and each dgemm adds to it (beta 1).
void gemm_batched() {
  constexpr std::size_t b = 3, m = 2, p = 3, n = 4;
  const vec             As = data(b * m * p, 0.2), Bs = data(b * p * n, 0.9);
  const std::mdspan     A(As.data(), b, m, p);
  const std::mdspan     B(Bs.data(), b, p, n);

  gemm_calls = 0;
  vec Cs(b * m * n), want(b * m * n);
  ein::sum<"bik", "bij", "bjk">(std::mdspan(Cs.data(), b, m, n), A, B);
  for (std::size_t s = 0; s < b; ++s)
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t j = 0; j < p; ++j)
        for (std::size_t k = 0; k < n; ++k) want[(s * m + i) * n + k] += A[s, i, j] * B[s, j, k];
  check::near(gemm_calls, int_(b));
  check::near(last_beta, 1.0);
  check::near(Cs, want);
}

// C^T x is one dgemv through ein::reorder_kernel, which gets x before C, as the
// canonical order has them, and passes C before x to gemv_transposed.
static_assert(ein::reorder_kernel<gemv_transposed, false, "j", "ij", "i">::from == std::array<std::size_t, 2>{1, 0});
static_assert(ein::uses_kernel<false, "j", "i", "ij">());

void gemv_reordered() {
  constexpr std::size_t m = 3, n = 4;
  const vec             Cs = data(m * n, 0.3), xs = data(m, 1.7);
  const crvec           x(xs.data(), m);
  const crmat           C(Cs.data(), m, n);
  vec                   want(n);
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) want[j] += C[i, j] * xs[i];

  gemv_calls = 0;
  last_beta  = -1;
  vec ys(n, 99.0);
  ein::sum<"j", "i", "ij">(rvec(ys.data(), n), x, C);
  check::near(gemv_calls, 1);
  check::near(last_beta, 0.0);
  check::near(ys, want);

  const clmat lC(Cs.data(), m, n);
  ein::sum<"k", "i", "ik">(rvec(ys.data(), n), x, lC);
  check::near(gemv_calls, 2);
  vec lwant(n);
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) lwant[j] += lC[i, j] * xs[i];
  check::near(ys, lwant);
}

// A pattern without a specialization runs the loops.
void other_patterns() {
  const vec As = data(6, 0.2);
  vec       Bs(6);

  gemv_calls = gemm_calls = 0;
  ein::sum<"ij", "ij">(rmat(Bs.data(), 2, 3), crmat(As.data(), 2, 3));
  check::near(gemv_calls + gemm_calls, 0);
  check::near(Bs, As);
}

// The outer product "ab", "a", "b" has no kernel, but what is left of it once
// a row or a column is peeled does. Row-major, the loops peel a, which leaves
// "b", "", "b": a[i] times b, already in canonical order. Column-major, they
// peel b, which leaves "a", "a", "": a times b[j], which is not, so the kernel
// gets the inputs swapped, as "a", "", "a".
static_assert(ein::uses_kernel<false, "ab", "a", "b">());
using peeled_b = ein::detail::kernel_help_<false, std::array{'a'}, std::array{'a'}, std::array<char, 0>{}>;
static_assert(peeled_b::order() == "a,,a");
static_assert(peeled_b::perm == std::array<std::size_t, 2>{1, 0});

void outer_product() {
  constexpr std::size_t m = 3, n = 4;
  const vec             a = data(m, 0.4), b = data(n, 1.1);
  vec                   want(m * n);
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) want[i * n + j] = a[i] * b[j];

  vec Cs(m * n, 99.0);
  axpy_calls = 0;
  ein::sum<"ab", "a", "b">(rmat(Cs.data(), m, n), a, b);
  check::near(axpy_calls, int_(m));  // one per row
  check::near(last_scalar, a[m - 1]);
  check::near(Cs, want);

  Cs.assign(m * n, 99.0);
  const lmat lC(Cs.data(), m, n);
  axpy_calls = 0;
  ein::sum<"ab", "a", "b">(lC, a, b);
  check::near(axpy_calls, int_(n));  // one per column
  check::near(last_scalar, b[n - 1]);
  check::near(rows(lC), want);
}

// A dot product has no output index, but a kernel still takes it: one ddot,
// which overwrites the result (beta 0). In "m", "mi", "mi" it is one ddot for
// each m, once the loops have peeled m.
void dot_products() {
  constexpr std::size_t m = 3, n = 5;
  const vec             xs = data(n, 0.6), ys = data(n, 2.3);
  const crvec           x(xs.data(), n), y(ys.data(), n);
  double                want = 0;
  for (std::size_t i = 0; i < n; ++i) want += xs[i] * ys[i];

  dot_calls = 0;
  last_beta = -1;
  check::near(ein::sum<double, "i", "i">(x, y), want);
  check::near(dot_calls, 1);
  check::near(last_beta, 0.0);

  const vec   As = data(m * n, 0.1), Bs = data(m * n, 1.9);
  const crmat A(As.data(), m, n), B(Bs.data(), m, n);
  vec         wants(m), out(m, 99.0);
  for (std::size_t r = 0; r < m; ++r)
    for (std::size_t i = 0; i < n; ++i) wants[r] += As[r * n + i] * Bs[r * n + i];

  ein::sum<"m", "mi", "mi">(rvec(out.data(), m), A, B);
  check::near(dot_calls, 1 + int_(m));
  check::near(last_beta, 0.0);
  check::near(out, wants);
}

// ein::uses_kernel tells at compile time whether a kernel takes a pattern, or
// what is left of it once the loops have peeled some of its indices.
static_assert(ein::uses_kernel<false, "i", "ij", "j">());
static_assert(ein::uses_kernel<false, "k", "kj", "j">());
static_assert(ein::uses_kernel<false, "i", "j", "ij">());
static_assert(ein::uses_kernel<true, "i", "", "ij", "j">());
static_assert(ein::uses_kernel<true, "ik", "ij", "jk">());

// Deeper in the loops: once m, or b, is peeled.
static_assert(ein::uses_kernel<false, "mi", "mij", "mj">());
static_assert(ein::uses_kernel<true, "bik", "bij", "bjk">());

// A pattern with no output index reaches a kernel too: the dot product
// itself, or once m is peeled.
static_assert(ein::uses_kernel<false, "", "i", "i">());
static_assert(ein::uses_kernel<false, "m", "mi", "mi">());

// No specialization at any level, or none with that add.
static_assert(not ein::uses_kernel<false, "ij", "ij">());
static_assert(not ein::uses_kernel<false, "ik", "", "", "ij", "jk">());
static_assert(not ein::uses_kernel<true, "", "i", "i">());

// The kernel against the loops on the same product. A second scalar factor
// makes a pattern with no specialization, so there ein::sum runs its loops.
// Each is timed as the best of a few runs.
void faster() {
  constexpr std::size_t n    = 200;
  constexpr int         runs = 3;
  const vec             As = data(n * n, 0.2), Bs = data(n * n, 0.9);
  const crmat           A(As.data(), n, n), B(Bs.data(), n, n);
  constexpr double      alpha = 2.0;
  vec                   blas(n * n), loops(n * n);
  const rmat            Cb(blas.data(), n, n), Cl(loops.data(), n, n);
  static_assert(ein::uses_kernel<false, "ik", "", "ij", "jk">());
  static_assert(not ein::uses_kernel<false, "ik", "", "", "ij", "jk">());

  using clock     = std::chrono::steady_clock;
  const auto best = [](auto f) {
    auto t = clock::duration::max();
    for (int r = 0; r < runs; ++r) {
      const auto t0 = clock::now();
      f();
      t = std::min(t, clock::now() - t0);
    }
    return std::chrono::duration<double, std::milli>(t).count();
  };

  gemm_calls           = 0;
  const double t_blas  = best([&] { ein::sum<"ik", "", "ij", "jk">(Cb, alpha, A, B); });
  const double t_loops = best([&] { ein::sum<"ik", "", "", "ij", "jk">(Cl, alpha, 1.0, A, B); });

  check::near(gemm_calls, runs);  // only the one-scalar pattern reached dgemm
  check::near(blas, loops);
  check::near(t_blas < t_loops, true);
  std::println(
      "einkernel: {}x{} product: dgemm {:.3f} ms, loops {:.3f} ms "
      "({:.0f} times faster)",
      n,
      n,
      t_blas,
      t_loops,
      t_loops / t_blas);
}

// At compile time the loops run even for a pattern with a kernel: BLAS is
// not constexpr.
constexpr std::array<double, 2> constexpr_gemv() {
  const std::array Cs{1.0, 2.0, 3.0, 4.0};
  const std::array xs{1.0, 10.0};
  std::array       ys{0.0, 0.0};
  ein::sum<"i", "ij", "j">(std::mdspan(ys.data(), 2), std::mdspan(Cs.data(), 2, 2), std::mdspan(xs.data(), 2));
  return ys;
}
static_assert(constexpr_gemv() == std::array{21.0, 43.0});
}  // namespace

int main() {
  print_patterns();
  gemv_row_major();
  gemv_column_major();
  gemv_scaled();
  gemv_batched();
  gemm_layouts();
  gemm_scaled();
  gemm_batched();
  other_patterns();
  gemv_reordered();
  outer_product();
  dot_products();
  faster();
  return check::result("einkernel");
}
