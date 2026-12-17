// Tests and examples for ein::tra.
//
// ein::tra<"out", "in1", ...>(out, f, in1, ...) loops over the output's
// indices only. For each output element it calls f with what is left of each
// operand once those indices are fixed, and stores the return value:
//   - a std::vector with its index fixed is a single element;
//   - an std::mdspan with some indices fixed is a smaller std::mdspan
//     (index it with [] and .extent(), it is not a range);
//   - an operand that lacks the index is passed whole.
// As for ein::sum, the loops follow the layouts. f takes the inputs in the
// order they are written.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <mdspan>
#include <numbers>
#include <vector>

#include "check.h"
#include "ein.h"

namespace {
using vec  = std::vector<double>;
using mat  = std::mdspan<double, std::dextents<std::size_t, 2>>;
using cmat = std::mdspan<const double, std::dextents<std::size_t, 2>>;

// Largest value of a rank-1 std::mdspan.
constexpr double max_of(const auto &v) {
  double m = v[0];
  for (std::size_t i = 1; i < v.extent(0); ++i) m = std::max(m, v[i]);
  return m;
}

// With an empty output, f is called once with the whole operands.
void whole_operands() {
  const vec a{3, 1, 4, 1, 5};
  double    x{};

  ein::tra<"", "i">(x, [](const vec &v) { return std::ranges::max(v); }, a);
  check::near(x, 5.0);
}

// With every index in the output, f maps one element at a time.
void elementwise_map() {
  const vec        As{0, 1, 2, 3};
  vec              Bs(4);
  constexpr double e = std::numbers::e;

  ein::tra<"ij", "ij">(mat(Bs.data(), 2, 2), [](double v) { return std::exp(v); }, cmat(As.data(), 2, 2));
  check::near(Bs, vec{1, e, e * e, e * e * e});
}

// f gets a row or a column, depending on which index the output keeps.
void row_and_column() {
  const vec  As{1, 5, 2, 7, 3, 4};  // [[1, 5, 2], [7, 3, 4]]
  const cmat A(As.data(), 2, 3);

  vec row_max(2);
  ein::tra<"i", "ij">(row_max, [](const auto &row) { return max_of(row); }, A);
  check::near(row_max, vec{5, 7});

  vec col_max(3);
  ein::tra<"j", "ij">(col_max, [](const auto &col) { return max_of(col); }, A);
  check::near(col_max, vec{7, 5, 4});
}

// An operand without the output's index is passed whole to every call:
// c_i = max_j A_ij x_j.
void whole_and_sliced() {
  const vec  As{1, 5, 2, 7, 3, 4};
  const vec  x{2, 1, -1};
  vec        c(2);
  const auto f = [](const auto &row, const vec &w) {
    double m = row[0] * w[0];
    for (std::size_t j = 1; j < row.extent(0); ++j) m = std::max(m, row[j] * w[j]);
    return m;
  };

  ein::tra<"i", "ij", "j">(c, f, cmat(As.data(), 2, 3), x);
  check::near(c, vec{5, 14});

  // With the inputs the other way round, f takes them the other way round.
  vec d(2);
  ein::tra<"i", "j", "ij">(d, [&](const vec &w, const auto &row) { return f(row, w); }, x, cmat(As.data(), 2, 3));
  check::near(d, vec{5, 14});
}

// f can call ein::sum on its slices:
// c_i = a_i * sum_j A_ji + b_i / sum_j A_ji.
void nested_sum() {
  const vec a{1, 2}, b{3, 4};
  const vec As{1, 2, 3, 4};  // column sums: 4, 6
  vec       c(2);

  ein::tra<"i", "i", "i", "ji">(
      c,
      [](double ai, double bi, const auto &column) {
        double s{};
        ein::sum<"", "j">(s, column);
        return ai * s + bi / s;
      },
      a,
      b,
      cmat(As.data(), 2, 2));
  check::near(c, vec{1 * 4 + 3.0 / 4, 2 * 6 + 4.0 / 6});
}

// The same f object is used for every call, in loop order, so a mutable
// lambda keeps its state.
void stateful_transform() {
  vec b(4);

  ein::tra<"i", "i">(b, [n = 0](double) mutable { return ++n; }, vec(4));
  check::near(b, vec{1, 2, 3, 4});
}

// The loops follow the output's layout, as for ein::sum, so f is called in
// the order the elements lie in memory, row-major or column-major.
void layout_order() {
  using lmat       = std::mdspan<double, std::dextents<std::size_t, 2>, std::layout_left>;
  const auto count = [n = 0](double) mutable { return ++n; };
  vec        Bs(6);

  ein::tra<"ij", "">(mat(Bs.data(), 2, 3), count, 0.0);
  check::near(Bs, vec{1, 2, 3, 4, 5, 6});

  ein::tra<"ij", "">(lmat(Bs.data(), 2, 3), count, 0.0);
  check::near(Bs, vec{1, 2, 3, 4, 5, 6});
}

// ein::tra is constexpr: this runs at compile time.
constexpr std::array<double, 2> constexpr_row_max() {
  const std::array      As{1.0, 5.0, 2.0, 7.0, 3.0, 4.0};
  std::array<double, 2> b{};
  ein::tra<"i", "ij">(b, [](const auto &row) { return max_of(row); }, std::mdspan(As.data(), 2, 3));
  return b;
}
static_assert(constexpr_row_max() == std::array{5.0, 7.0});
}  // namespace

int main() {
  whole_operands();
  elementwise_map();
  row_and_column();
  whole_and_sliced();
  nested_sum();
  stateful_transform();
  layout_order();
  return check::result("eintra");
}
