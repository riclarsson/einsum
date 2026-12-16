// Tests and examples for ein::sum.
//
// ein::sum<"out", "in1", "in2", ...>(out, in1, in2, ...) computes
//   out[out-indices] = sum over all other indices of in1[...] * in2[...] * ...
// An index in the output is looped over; an index only in the inputs is
// summed over. The output must already have its final size.

#include "ein.h"
#include "ein.h" // a second include is harmless

#include "check.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <mdspan>
#include <ranges>
#include <vector>

namespace {
using vec = std::vector<double>;
using mat = std::mdspan<double, std::dextents<std::size_t, 2>>;
using cmat = std::mdspan<const double, std::dextents<std::size_t, 2>>;
using cten = std::mdspan<const double, std::dextents<std::size_t, 3>>;

// Deterministic data with no symmetry, so mixed-up indices change the result.
vec data(std::size_t n, double seed) {
  vec v(n);
  for (std::size_t i = 0; i < n; ++i)
    v[i] = std::cos(seed + 0.7 * static_cast<double>(i));
  return v;
}

// x = sum_i a_i, and the dot products sum_i a_i a_i and sum_i a_i a_i a_i.
void reductions() {
  const vec a{1, 2, 3, 4};
  double x{};

  ein::sum<"", "i">(x, a);
  check::near(x, 10.0);

  ein::sum<"", "i", "i">(x, a, a);
  check::near(x, 30.0);

  ein::sum<"", "i", "i", "i">(x, a, a, a);
  check::near(x, 100.0);
}

// With the index in the output, nothing is summed: element-wise operations.
void elementwise() {
  const vec a{1, 2, 3, 4};
  vec b(4);

  ein::sum<"i", "i">(b, a); // copy
  check::near(b, a);

  ein::sum<"i", "i", "i">(b, a, a); // b_i = a_i a_i
  check::near(b, vec{1, 4, 9, 16});

  ein::sum<"i", "i", "i">(b, b, b); // b_i = b_i b_i, in place
  check::near(b, vec{1, 16, 81, 256});
}

// An operand with the index string "" is a scalar factor.
void scalar_operand() {
  const vec a{1, 2, 3, 4};
  vec b(4);

  ein::sum<"i", "", "i">(b, 2.5, a);
  check::near(b, vec{2.5, 5, 7.5, 10});
}

// Any random-access range is an operand, including lazy views.
void range_views() {
  const vec a{1, 2, 3, 4};
  vec b(4);

  ein::sum<"i", "i">(b, a | std::views::transform([](double v) {
                          return v * v;
                        }));
  check::near(b, vec{1, 4, 9, 16});

  // An unbounded view works when an earlier operand with the same index has a
  // size: here x = sum_i a_i * i.
  double x{};
  ein::sum<"", "i", "i">(x, a, std::views::iota(0));
  check::near(x, 20.0);
}

// b_i = sum_j A_ij x_j, and c_j = sum_i A_ij y_i (the transpose of A).
void matvec() {
  constexpr std::size_t m = 3, n = 4;
  const vec As = data(m * n, 0.1);
  const cmat A(As.data(), m, n);
  const vec x = data(n, 1.3), y = data(m, 2.1);

  vec b(m), want_b(m);
  ein::sum<"i", "ij", "j">(b, A, x);
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j)
      want_b[i] += A[i, j] * x[j];
  check::near(b, want_b);

  vec c(n), want_c(n);
  ein::sum<"j", "ij", "i">(c, A, y);
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j)
      want_c[j] += A[i, j] * y[i];
  check::near(c, want_c);
}

// C_ik = sum_j A_ij B_jk with non-square shapes; "ki" stores the transpose.
void matmul() {
  constexpr std::size_t m = 2, p = 3, n = 4;
  const vec As = data(m * p, 0.2), Bs = data(p * n, 0.9);
  const cmat A(As.data(), m, p), B(Bs.data(), p, n);

  vec want(m * n);
  const mat W(want.data(), m, n);
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < p; ++j)
      for (std::size_t k = 0; k < n; ++k)
        W[i, k] += A[i, j] * B[j, k];

  vec Cs(m * n);
  ein::sum<"ik", "ij", "jk">(mat(Cs.data(), m, n), A, B);
  check::near(Cs, want);

  vec Ts(n * m), want_T(n * m);
  ein::sum<"ki", "ij", "jk">(mat(Ts.data(), n, m), A, B);
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t k = 0; k < n; ++k)
      want_T[k * m + i] = W[i, k];
  check::near(Ts, want_T);
}

// Any number of operands: D_il = sum_jk A_ij B_jk C_kl, i.e. D = A B C.
void chained_product() {
  constexpr std::size_t n = 3;
  const vec As = data(n * n, 0.4), Bs = data(n * n, 1.1), Cs = data(n * n, 2.3);
  const cmat A(As.data(), n, n), B(Bs.data(), n, n), C(Cs.data(), n, n);

  vec ABs(n * n), want(n * n);
  const mat AB(ABs.data(), n, n), W(want.data(), n, n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      for (std::size_t k = 0; k < n; ++k)
        AB[i, k] += A[i, j] * B[j, k];
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t k = 0; k < n; ++k)
      for (std::size_t l = 0; l < n; ++l)
        W[i, l] += AB[i, k] * C[k, l];

  vec Ds(n * n);
  ein::sum<"il", "ij", "jk", "kl">(mat(Ds.data(), n, n), A, B, C);
  check::near(Ds, want);
}

// P_ij = a_i b_j: no index is summed.
void outer_product() {
  const vec a{1, 2}, b{3, 4, 5};
  vec Ps(6);

  ein::sum<"ij", "i", "j">(mat(Ps.data(), 2, 3), a, b);
  check::near(Ps, vec{3, 4, 5, 6, 8, 10});
}

// T_ji = A_ij.
void transpose() {
  const vec As{1, 2, 3, 4, 5, 6};
  const cmat A(As.data(), 2, 3);
  vec Ts(6);

  ein::sum<"ji", "ij">(mat(Ts.data(), 3, 2), A);
  check::near(Ts, vec{1, 4, 2, 5, 3, 6});
}

// A repeated index walks a diagonal: the trace, the diagonal, and writing
// to the diagonal only.
void diagonals() {
  const vec As{1, 2, 3, 4, 5, 6, 7, 8, 9};
  const cmat A(As.data(), 3, 3);

  double trace{};
  ein::sum<"", "ii">(trace, A);
  check::near(trace, 15.0);

  vec d(3);
  ein::sum<"i", "ii">(d, A);
  check::near(d, vec{1, 5, 9});

  vec Ds(9, 0.0);
  ein::sum<"ii", "i">(mat(Ds.data(), 3, 3), vec{1, 2, 3});
  check::near(Ds, vec{1, 0, 0, 0, 2, 0, 0, 0, 3});
}

// An output index that no input has repeats the input along it.
void broadcast() {
  vec Bs(6);

  ein::sum<"ij", "i">(mat(Bs.data(), 2, 3), vec{1, 2});
  check::near(Bs, vec{1, 1, 1, 2, 2, 2});
}

// Rank 3: a batched matrix-vector product, Y_bi = sum_j T_bij x_j, and a
// contraction over two indices at once, R_il = sum_jk T_ijk U_jkl.
void rank3() {
  constexpr std::size_t nb = 2, ni = 3, nj = 4;
  const vec Ts = data(nb * ni * nj, 0.3);
  const cten T(Ts.data(), nb, ni, nj);
  const vec x = data(nj, 1.7);

  vec Ys(nb * ni), want_Y(nb * ni);
  const mat WY(want_Y.data(), nb, ni);
  for (std::size_t b = 0; b < nb; ++b)
    for (std::size_t i = 0; i < ni; ++i)
      for (std::size_t j = 0; j < nj; ++j)
        WY[b, i] += T[b, i, j] * x[j];
  ein::sum<"bi", "bij", "j">(mat(Ys.data(), nb, ni), T, x);
  check::near(Ys, want_Y);

  constexpr std::size_t nl = 2;
  const vec Us = data(ni * nj * nl, 2.9);
  const cten U(Us.data(), ni, nj, nl);

  vec Rs(nb * nl), want_R(nb * nl);
  const mat WR(want_R.data(), nb, nl);
  for (std::size_t i = 0; i < nb; ++i)
    for (std::size_t j = 0; j < ni; ++j)
      for (std::size_t k = 0; k < nj; ++k)
        for (std::size_t l = 0; l < nl; ++l)
          WR[i, l] += T[i, j, k] * U[j, k, l];
  ein::sum<"il", "ijk", "jkl">(mat(Rs.data(), nb, nl), T, U);
  check::near(Rs, want_R);
}

// Column-major storage: only the mdspan's layout changes.
void column_major() {
  const vec As{1, 4, 2, 5, 3, 6}; // [[1, 2, 3], [4, 5, 6]] by columns
  const std::mdspan<const double, std::dextents<std::size_t, 2>,
                    std::layout_left>
      A(As.data(), 2, 3);
  vec b(2);

  ein::sum<"i", "ij", "j">(b, A, vec{1, 10, 100});
  check::near(b, vec{321, 654});
}

// The output's type is the accumulator: integers and complex numbers work.
void value_types() {
  const std::vector<int> a{1, 2, 3, 4};
  int n{};
  ein::sum<"", "i", "i">(n, a, a);
  check::near(n, 30);

  using cd = std::complex<double>;
  const std::vector<cd> z{{1, 1}, {2, -1}};
  cd w{};
  ein::sum<"", "i", "i">(w, z, z); // (1+i)^2 + (2-i)^2
  check::near(w, cd{3, -2});
}

// ein::sum is constexpr: these run at compile time.
constexpr double constexpr_dot() {
  const std::array a{1.0, 2.0, 3.0, 4.0};
  double x{};
  ein::sum<"", "i", "i">(x, a, a);
  return x;
}
static_assert(constexpr_dot() == 30.0);

constexpr std::array<double, 2> constexpr_matvec() {
  const std::array As{1.0, 2.0, 3.0, 4.0};
  const std::array x{1.0, 10.0};
  std::array<double, 2> b{};
  ein::sum<"i", "ij", "j">(b, std::mdspan(As.data(), 2, 2), x);
  return b;
}
static_assert(constexpr_matvec() == std::array{21.0, 43.0});
} // namespace

int main() {
  reductions();
  elementwise();
  scalar_operand();
  range_views();
  matvec();
  matmul();
  chained_product();
  outer_product();
  transpose();
  diagonals();
  broadcast();
  rank3();
  column_major();
  value_types();
  return check::result("einsum");
}
