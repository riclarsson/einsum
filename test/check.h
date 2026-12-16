#pragma once

// Minimal checking helpers for the tests: no external test framework.
// Each test executable calls check::near(...) and returns check::result().

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <format>
#include <print>
#include <ranges>
#include <source_location>
#include <string>

namespace check {
inline int failures = 0;
inline int passes   = 0;

template <typename T> std::string show(const T &x) {
  if constexpr (std::formattable<T, char>) {
    return std::format("{}", x);
  } else if constexpr (requires { x.real(), x.imag(); }) {
    return std::format("({}, {})", x.real(), x.imag());
  } else {
    return "<unprintable>";
  }
}

inline bool close(double got, double want, double tol) {
  return std::abs(got - want) <= tol * std::max(1.0, std::abs(want));
}

inline bool close(std::complex<double> got, std::complex<double> want, double tol) {
  return std::abs(got - want) <= tol * std::max(1.0, std::abs(want));
}

// Compare two scalars, or two sized ranges element by element.
template <typename G, typename W>
void near(const G &got, const W &want, std::source_location loc = std::source_location::current()) {
  constexpr double tol = 1e-12;
  bool             ok  = true;

  if constexpr (std::ranges::sized_range<G>) {
    ok = std::ranges::size(got) == std::ranges::size(want);
    for (auto &&[g, w] : std::views::zip(got, want)) ok = ok and close(g, w, tol);
  } else {
    ok = close(got, want, tol);
  }

  if (ok) {
    ++passes;
  } else {
    ++failures;
    std::println(stderr,
                 "{}:{}: FAILED in {}\n  got:  {}\n  want: {}",
                 loc.file_name(),
                 loc.line(),
                 loc.function_name(),
                 show(got),
                 show(want));
  }
}

inline int result(const char *name) {
  std::println("{}: {} passed, {} failed", name, passes, failures);
  return failures == 0 ? 0 : 1;
}
}  // namespace check
