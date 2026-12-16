// Tests and examples for ein::add.
//
// ein::add<"out", "in1", ...>(out, in1, ...) takes the same arguments as
// ein::sum but adds the result to the output instead of overwriting it:
//   out[out-indices] += sum over all other indices of in1[...] * ...
//
// ein::add<"out", "in1", ...>(out, b, in1, ...) also scales the output first:
//   out[out-indices] = b * out[out-indices] + sum ...

#include <array>
#include <cmath>
#include <cstddef>
#include <mdspan>
#include <vector>

#include "check.h"
#include "ein.h"

namespace {
using vec   = std::vector<double>;
using mat   = std::mdspan<double, std::dextents<std::size_t, 2>>;
using cmat  = std::mdspan<const double, std::dextents<std::size_t, 2>>;
using lmat  = std::mdspan<double, std::dextents<std::size_t, 2>,
                          std::layout_left>;  // column-major
using clmat = std::mdspan<const double, std::dextents<std::size_t, 2>, std::layout_left>;

// Deterministic data with no symmetry, so mixed-up indices change the result.
vec data(std::size_t n, double seed) {
  vec v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = std::cos(seed + 0.7 * static_cast<double>(i));
  return v;
}

// A B by plain loops, stored row by row.
vec product(const auto &A, const auto &B) {
  vec       ABs(A.extent(0) * B.extent(1));
  const mat AB(ABs.data(), A.extent(0), B.extent(1));
  for (std::size_t i = 0; i < A.extent(0); ++i)
    for (std::size_t j = 0; j < A.extent(1); ++j)
      for (std::size_t k = 0; k < B.extent(1); ++k) AB[i, k] += A[i, j] * B[j, k];
  return ABs;
}

// The output's values are kept: x = 1 + 10 + 10, and b_i += a_i a_i.
void keeps_output() {
  const vec a{1, 2, 3, 4};

  double x = 1;
  ein::add<"", "i">(x, a);
  ein::add<"", "i">(x, a);
  check::near(x, 21.0);

  vec b{1, 1, 1, 1};
  ein::add<"i", "i", "i">(b, a, a);
  check::near(b, vec{2, 5, 10, 17});
}

// Only the diagonal is added to: D_ii += d_i.
void diagonal() {
  vec Ds{1, 1, 1, 1};

  ein::add<"ii", "i">(mat(Ds.data(), 2, 2), vec{10, 20});
  check::near(Ds, vec{11, 1, 1, 21});
}

// C_ik += sum_j A_ij B_jk with non-square shapes.
void matmul() {
  constexpr std::size_t m = 2, p = 3, n = 4;
  const vec             As = data(m * p, 0.2), Bs = data(p * n, 0.9);
  const cmat            A(As.data(), m, p), B(Bs.data(), p, n);
  const vec             C0 = data(m * n, 3.3), AB = product(A, B);

  vec Cs = C0, want(m * n);
  ein::add<"ik", "ij", "jk">(mat(Cs.data(), m, n), A, B);
  for (std::size_t i = 0; i < m * n; ++i) want[i] = C0[i] + AB[i];
  check::near(Cs, want);
}

// The BLAS gemm C = alpha A B + beta C, as a scaling followed by an add.
void gemm() {
  constexpr std::size_t m = 2, p = 3, n = 4;
  const vec             As = data(m * p, 0.2), Bs = data(p * n, 0.9);
  const cmat            A(As.data(), m, p), B(Bs.data(), p, n);
  const vec             C0 = data(m * n, 3.3), AB = product(A, B);
  constexpr double      alpha = 2.0, beta = -0.5;

  vec       Cs = C0, want(m * n);
  const mat C(Cs.data(), m, n);
  ein::sum<"ij", "", "ij">(C, beta, C);            // C = beta C
  ein::add<"ik", "", "ij", "jk">(C, alpha, A, B);  // C += alpha A B
  for (std::size_t i = 0; i < m * n; ++i) want[i] = alpha * AB[i] + beta * C0[i];
  check::near(Cs, want);
}

// Column-major operands make the loops run in another order (outermost k);
// the output's old values must still be kept.
void column_major() {
  constexpr std::size_t m = 2, p = 3, n = 4;
  const vec             As = data(m * p, 0.2), Bs = data(p * n, 0.9);
  const clmat           A(As.data(), m, p), B(Bs.data(), p, n);
  const vec             AB = product(A, B);

  vec        Cs = data(m * n, 3.3), want(m * n);
  const lmat C(Cs.data(), m, n);
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t k = 0; k < n; ++k) want[i * n + k] = C[i, k] + AB[i * n + k];

  ein::add<"ik", "ij", "jk">(C, A, B);
  vec got;
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t k = 0; k < n; ++k) got.push_back(C[i, k]);
  check::near(got, want);
}

// With mixed types, the output's old value and the sum are added in their
// common type, then converted to the output's type once.
void mixed_types() {
  // 1 + 0.5 * 4 = 3: no 0.5 is cut to 0 on the way.
  int n = 1;
  ein::add<"", "i">(n, vec{0.5, 0.5, 0.5, 0.5});
  check::near(n, 3);

  // Column-major into an int: the sum is kept in a double, then added.
  const vec        As{0.5, 0.5, 0.5, 0.5};
  std::vector<int> b{10, 20};
  ein::add<"i", "ij", "j">(b, clmat(As.data(), 2, 2), vec{1, 1});
  check::near(b, std::vector<int>{11, 21});
}

// ein::add is constexpr: this runs at compile time.
constexpr std::array<double, 2> constexpr_add() {
  const std::array As{1.0, 2.0, 3.0, 4.0};
  const std::array x{1.0, 10.0};
  std::array       b{100.0, 200.0};
  ein::add<"i", "ij", "j">(b, std::mdspan(As.data(), 2, 2), x);
  return b;
}
static_assert(constexpr_add() == std::array{121.0, 243.0});

// The BLAS gemv y = alpha C x + beta y in one call: the scale beta comes
// right after the output, and alpha is an operand with the index string "".
// Row-major C puts the output's index outermost, so each y_i is scaled and
// added to in the same pass.
void scaled_gemv() {
  constexpr std::size_t m = 2, n = 3;
  const vec             Cs = data(m * n, 0.4), x = data(n, 1.1), y0 = data(m, 2.5);
  const cmat            C(Cs.data(), m, n);
  constexpr double      alpha = 2.0, beta = -0.5;

  vec y = y0, want(m);
  ein::add<"i", "", "ij", "j">(y, beta, alpha, C, x);
  for (std::size_t i = 0; i < m; ++i) {
    want[i] = beta * y0[i];
    for (std::size_t j = 0; j < n; ++j) want[i] += alpha * C[i, j] * x[j];
  }
  check::near(y, want);

  // Without alpha: y = beta y + C x.
  y = y0;
  ein::add<"i", "ij", "j">(y, beta, C, x);
  for (std::size_t i = 0; i < m; ++i) {
    want[i] = beta * y0[i];
    for (std::size_t j = 0; j < n; ++j) want[i] += C[i, j] * x[j];
  }
  check::near(y, want);
}

// The BLAS gemm C = alpha A B + beta C in one call, as gemm() does in two.
// Row-major operands sum j outside k, so C is scaled in a pass of its own
// before the products are added.
void scaled_gemm() {
  constexpr std::size_t m = 2, p = 3, n = 4;
  const vec             As = data(m * p, 0.2), Bs = data(p * n, 0.9);
  const cmat            A(As.data(), m, p), B(Bs.data(), p, n);
  const vec             C0 = data(m * n, 3.3), AB = product(A, B);
  constexpr double      alpha = 2.0, beta = -0.5;

  vec Cs = C0, want(m * n);
  ein::add<"ik", "", "ij", "jk">(mat(Cs.data(), m, n), beta, alpha, A, B);
  for (std::size_t i = 0; i < m * n; ++i) want[i] = alpha * AB[i] + beta * C0[i];
  check::near(Cs, want);
}

// The scale joins the common type like an input: here everything is summed
// as double and converted to int once, so 0.5 is never cut to 0.
void scaled_mixed_types() {
  // 0.5 * 1 + 0.25 + 0.25 = 1.
  int n = 1;
  ein::add<"", "i">(n, 0.5, vec{0.25, 0.25});
  check::near(n, 1);

  // Column-major into an int: 0.5 * 10 + 1 = 6 and 0.5 * 20 + 1 = 11.
  const vec        As{0.5, 0.5, 0.5, 0.5};
  std::vector<int> b{10, 20};
  ein::add<"i", "ij", "j">(b, 0.5, clmat(As.data(), 2, 2), vec{1, 1});
  check::near(b, std::vector<int>{6, 11});
}

// The scaled ein::add is constexpr too: b = 0.5 b + A x.
constexpr std::array<double, 2> constexpr_scaled_add() {
  const std::array As{1.0, 2.0, 3.0, 4.0};
  const std::array x{1.0, 10.0};
  std::array       b{100.0, 200.0};
  ein::add<"i", "ij", "j">(b, 0.5, std::mdspan(As.data(), 2, 2), x);
  return b;
}
static_assert(constexpr_scaled_add() == std::array{71.0, 143.0});

// The scale must be a value: a range in its place fails the constraints.
template <class R, class B, class X>
concept scales = requires(R &r, const B &b, const X &x) { ein::add<"i", "i">(r, b, x); };
static_assert(scales<vec, double, vec>);
static_assert(not scales<vec, vec, vec>);
}  // namespace

int main() {
  keeps_output();
  diagonal();
  matmul();
  gemm();
  column_major();
  mixed_types();
  scaled_gemv();
  scaled_gemm();
  scaled_mixed_types();
  return check::result("einadd");
}
